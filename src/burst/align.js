// Alignment providers and warp operators shared by all merges and the
// inspector (REFACTOR-COMPOSABLE-MERGE.md phase 2). Extracted verbatim from
// pipeline.js (pyramid search + materialized warps) and merge_lkreloaded.js
// (grid -> affine/local seeds); the SR Lucas-Kanade refinement chain and the
// LKR grid-refinement pass are factored here as reusable providers.
// pipeline.js / merge_lkreloaded.js re-export the public names.

import { packUniforms } from '../gpu.js';
import { Plane, groups, prepareFrame, avgPool, blurPlane } from './planes.js';
import { fitAffine, noiseSigma } from '../lkr_host.js';
import { alignmentGridGeometry, deriveAlignmentSetup, affineSeedLevel, srGuideBlock, frameCfa, black3 } from './setup.js';
import { tileEdgeWeights, tileCenterFractions, gridGeomFrom, SEG_PRIOR_CAP_FRAC } from '../segment_prior.js';
import { probLKRefine, PROB_LK_MAX_LEVEL, chainPriorMean } from './probLK.js';
import { buildTemporalPriorLevels, priorSigmaL0, temporalRefSigmaL0, priorSlopeGradients, predictTemporalPrior, levelPriorWeights, computeTileValidity, validComponentMedians, resamplePriorLevel, TILE_VALID_MIN_AREA_FRAC, TEMPORAL_PRIOR_WEIGHT, TEMPORAL_PRIOR_SIGMA0, TEMPORAL_SMOOTH_SIGMA, TEMPORAL_SMOOTH_SWEEPS, TEMPORAL_SPATIAL_PRIOR_SHARE, TEMPORAL_FOLD_PENALTY_K } from './temporalPrior.js';
import { estimateGlobalAffine, estimateCoarseTranslation, invertAffine, applyAffine, sampleAffineFlow, IDENTITY_AFFINE, solveLinear } from './globalAffine.js';

// Port of build_pyramid(): level 0 is avg_pool(scale = downscale_list[0], black_level_mean),
// level i is avg_pool(blur(level i-1, kernel 2, mosaic 1), scale = downscale_list[i]).
// downscale_list[0] is the mosaic pattern width (2 Bayer / 6 X-Trans), so the pyramid
// BASE is the padded resolution divided by it — tile grids and the warp are defined on
// that base.
export function buildPyramid(gpu, basePadded, downscaleFactorArray, blackMean) {
  const pyramid = [avgPool(gpu, basePadded, downscaleFactorArray[0], blackMean)];
  let cur = pyramid[0];
  for (let i = 1; i < downscaleFactorArray.length; i++) {
    const scale = downscaleFactorArray[i];
    const b1 = blurPlane(gpu, cur, 2, 1);
    const pooled = avgPool(gpu, b1, scale, 0.0);
    b1.buf.destroy();
    pyramid.push(pooled);
    cur = pooled;
  }
  return pyramid;
}

/**
 * Resample an embedding field (token-major {data, width, height, channels},
 * unit-normalized vectors) onto one pyramid level's pixel grid by bilinear
 * interpolation, re-normalizing every sample. A level pixel (x, y) sits at
 * padded-sensor ((x+0.5)·cumDownscale, (y+0.5)·cumDownscale); subtracting the
 * alignment padding and dividing by the frame size gives its frame fraction,
 * which maps linearly onto the field's valid token region (the processor's
 * top-left non-padding area — see extractEmbeddingTokens in slimsam_align.js).
 * Fractions outside [0,1] (the padded border) clamp to the edge tokens.
 * Returns a token-major Float32Array(outW·outH·channels).
 */
export function resampleEmbeddingField(field, outW, outH, { cumDownscale = 1, padX = 0, padY = 0, frameW = null, frameH = null } = {}) {
  const { data, width: fw, height: fh, channels } = field ?? {};
  if (!data || !fw || !fh || !channels || data.length < fw * fh * channels) {
    throw new Error('resampleEmbeddingField: malformed embedding field');
  }
  const W = frameW ?? outW * cumDownscale;
  const H = frameH ?? outH * cumDownscale;
  const clamp01 = (v) => Math.min(1, Math.max(0, v));
  const out = new Float32Array(outW * outH * channels);
  for (let y = 0; y < outH; y++) {
    const fy = clamp01(((y + 0.5) * cumDownscale - padY) / H);
    const gy = fy * (fh - 1);
    const y0 = Math.floor(gy), y1 = Math.min(fh - 1, y0 + 1), ty = gy - y0;
    for (let x = 0; x < outW; x++) {
      const fx = clamp01(((x + 0.5) * cumDownscale - padX) / W);
      const gx = fx * (fw - 1);
      const x0 = Math.floor(gx), x1 = Math.min(fw - 1, x0 + 1), tx = gx - x0;
      const i00 = (y0 * fw + x0) * channels, i10 = (y0 * fw + x1) * channels;
      const i01 = (y1 * fw + x0) * channels, i11 = (y1 * fw + x1) * channels;
      const o = (y * outW + x) * channels;
      let norm = 0;
      for (let c = 0; c < channels; c++) {
        const v = (data[i00 + c] * (1 - tx) + data[i10 + c] * tx) * (1 - ty)
          + (data[i01 + c] * (1 - tx) + data[i11 + c] * tx) * ty;
        out[o + c] = v;
        norm += v * v;
      }
      norm = Math.sqrt(norm);
      if (norm > 1e-12) for (let c = 0; c < channels; c++) out[o + c] /= norm;
    }
  }
  return out;
}

function upsampleNearest(gpu, align, outW, outH) {
  const out = new Plane(gpu.zeros('align-up', outW * outH * 8), outW, outH); // vec2<i32>
  gpu.dispatch('upsample_nearest_i32',
    [{ buffer: align.buf }, { buffer: out.buf },
     { buffer: packUniforms(['i32', 'i32', 'i32', 'i32', 'f32', 'f32'], [align.w, align.h, outW, outH, outW / align.w, outH / align.h]) }], groups(outW, outH));
  return out;
}

// Port of align_texture_ex(): coarse-to-fine pyramid alignment that also returns the final
// alignment grid (the port of the rg16Sint alignment texture): a GPU buffer of
// array<vec2<i32>> with one (dx, dy) texel per tile, shifts in pyramid level-0 pixels.
// Multiply by `downscale` to get sensor-pixel shifts. The caller owns alignment.buf and must
// destroy it (the plain alignTexture wrapper below does).
// The returned tile geometry describes the level-0 grid: tiles of `tileSize` level-0 px with
// 50% overlap, grid pitch = tileSize/2, tile (ix, iy) centered at level-0 (ix+1, iy+1)*tileSize/2
// (see the warp kernel).
export function alignTextureEx(gpu, refPyramid, compPadded, { nLevels, downscaleFactorArray, tileSizeArray, compBlackMean, skipWarp = false, edgePrior = null, slimSamEmb = null, embeddingFrame = null, compPyramid: prebuiltComp = null, seed = null, ncc = false, captureStages = false, temporalPrior = null, spatialSmooth = null }) {
  // prebuiltComp: a caller-owned comparison pyramid (the reference trial aligns
  // one comparison frame against many candidates, so its pyramid is built once
  // and shared) — no rebuild here and no internal destruction of its levels.
  const compPyramid = prebuiltComp ?? buildPyramid(gpu, compPadded, downscaleFactorArray, compBlackMean);

  // Initial alignment: 1x1 zeros (plain pyramid), or a caller-supplied
  // seed grid at `seed.level` (affine-seeded pyramid: per-tile integer
  // displacements in that level's px, e.g. the global affine sampled at
  // tile centers). With a seed, levels coarser than seed.level never run
  // — that shallowness is the point (see affineSeedLevel) — and the seed
  // level's search is centered on the seed grid itself, which the
  // kernels express as downscale factor 1 (prev already in level px)
  // instead of the usual parent-level factor (0 at the coarsest level,
  // which would zero the seed).
  let prevAlign;
  let startLevel = nLevels - 1;
  if (seed) {
    const tile = tileSizeArray[seed.level];
    const expectX = Math.floor(refPyramid[seed.level].w / (tile / 2)) - 1;
    const expectY = Math.floor(refPyramid[seed.level].h / (tile / 2)) - 1;
    if (seed.w !== expectX || seed.h !== expectY || seed.texels.length !== expectX * expectY * 2) {
      throw new Error(`alignTextureEx: seed grid ${seed.w}x${seed.h} does not match level ${seed.level} tile grid ${expectX}x${expectY}`);
    }
    prevAlign = new Plane(gpu.storageFromData('align-seed', Int32Array.from(seed.texels)), seed.w, seed.h);
    startLevel = seed.level;
  } else {
    prevAlign = new Plane(gpu.zeros('align-0', 16), 1, 1);
  }

  // SlimSAM-embedding levels ('pyramid+slimsamEmb'): the coarsest `levels`
  // pyramid levels (never the finest) score candidates by mean cosine distance
  // of the frames' embedding fields resampled onto the level grid, instead of
  // intensity differences; finer levels run the plain search, seeded by the
  // embedding levels' field. A channel mismatch silently disables the
  // embedding levels (the caller validates fields, so this is only a guard).
  const cumDownscales = [];
  {
    let acc = 1;
    for (const ds of downscaleFactorArray) { acc *= ds; cumDownscales.push(acc); }
  }
  const embLevels = slimSamEmb && embeddingFrame && slimSamEmb.refField?.channels
    && slimSamEmb.refField.channels === slimSamEmb.compField?.channels
    ? Math.max(0, Math.floor(slimSamEmb.levels ?? 3))
    : 0;
  const isEmbLevel = (i) => embLevels > 0 && i > 0 && (nLevels - 1 - i) < embLevels;

  // Optional per-level stage capture (inspector Alignment stage slider):
  // when on, the corrected-upsample and candidate-pick grid buffers of each
  // level are RETAINED (not destroyed) and returned in alignment.stages for
  // the caller to read back after the search (readbackAlignmentStages).
  // The plain coarsest level's corrected grid is just upsampled zeros — not
  // recorded. No extra GPU work either way; off (default) is bit-identical.
  const stages = captureStages ? [] : null;

  let tileDiff = null;
  for (let i = startLevel; i >= 0; i--) {
    const tile = tileSizeArray[i];
    const scale = downscaleFactorArray[i];
    const refLayer = refPyramid[i];
    const compLayer = compPyramid[i];
    const nTilesX = Math.floor(refLayer.w / (tile / 2)) - 1;
    const nTilesY = Math.floor(refLayer.h / (tile / 2)) - 1;
    const nPos1d = 2 * 2 + 1; // search_dist is always 2 per level in the spatial pipeline
    const nPos2d = nPos1d * nPos1d;
    const downscale = seed && i === seed.level ? 1 : (i < nLevels - 1 ? downscaleFactorArray[i + 1] : 0);
    const useSsd = i !== 0 ? 1 : 0; // L2 on coarse levels, L1 on the finest level

    const prevUpRaw = upsampleNearest(gpu, prevAlign, nTilesX, nTilesY);

    // correct_upsampling_error: re-test each tile's upsampled vector against a neighbor's
    // (see the kernel comment) — rescues tiles stranded on the wrong side of a motion
    // boundary, where the true alignment lies outside compute_tile_differences' ±2 radius
    const prevUp = new Plane(gpu.zeros('align-corrected', nTilesX * nTilesY * 8), nTilesX, nTilesY);

    // Embedding level: resample both frames' fields onto this level's grid
    // (host-side bilinear + renormalize; destroyed after the level's picks).
    const useEmb = isEmbLevel(i);
    let embRefBuf = null, embCompBuf = null, embChannels = 0;
    if (useEmb) {
      const { refField, compField } = slimSamEmb;
      embChannels = refField.channels;
      const map = { cumDownscale: cumDownscales[i], padX: embeddingFrame.padX, padY: embeddingFrame.padY, frameW: embeddingFrame.frameW, frameH: embeddingFrame.frameH };
      embRefBuf = gpu.storageFromData('slim-ref-emb', resampleEmbeddingField(refField, refLayer.w, refLayer.h, map));
      embCompBuf = gpu.storageFromData('slim-comp-emb', resampleEmbeddingField(compField, compLayer.w, compLayer.h, map));
    }

    // Edge-prior weights for this level (shared by the upsampling correction
    // and the candidate pick below): same-side weight per tile pair, sampled
    // from the reference edge map between tile centers. The prior enters
    // both cost functions directly (one pass, no ICM loop): borrowing a
    // parent vector across a strong edge is penalized in the correction,
    // and candidate flows are penalized against the corrected parent field.
    // (An embedding level replaces the intensity data term wholesale, so the
    // edge prior does not apply there.) The temporal prior
    // ('pyramid+temporalPrior': per-level prior grids from the temporal
    // chain, see temporalPrior.js) REPLACES the edge prior for this call —
    // one prior per pick, so the same evidence is never spent twice in the
    // same cost function. Its penalty is applied in the find-best dispatch
    // below; the upsampling correction stays stock either way.
    const tpLevel = (!useEmb && temporalPrior?.levels?.[i]) || null;
    const useTemporalPrior = !!tpLevel && tpLevel.weight > 0;
    const useEdgePrior = !useEmb && !useTemporalPrior && !!(edgePrior?.edgeMap && edgePrior.frame);
    let hwBuf = null, vwBuf = null;
    let pairK = 0, sigma2 = 2 * 1.25 * 1.25;
    if (useEmb) {
      gpu.dispatch('correct_upsampling_error_emb',
        [{ buffer: embRefBuf }, { buffer: embCompBuf }, { buffer: prevUpRaw.buf }, { buffer: prevUp.buf },
         { buffer: packUniforms(['i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'i32'],
           [compLayer.w, compLayer.h, nTilesX, nTilesY, tile, downscale, embChannels]) }],
        groups(nTilesX, nTilesY));
    } else if (useEdgePrior) {
      const { frameW, frameH, padX, padY, downscale: ds0 } = edgePrior.frame;
      const scaleX = refPyramid[0].w / refLayer.w, scaleY = refPyramid[0].h / refLayer.h;
      const clamp01 = (v) => Math.min(1, Math.max(0, v));
      const fx = new Float32Array(nTilesX), fy = new Float32Array(nTilesY);
      for (let tx = 0; tx < nTilesX; tx++) fx[tx] = clamp01((((tx + 1) * tile / 2) * scaleX * ds0 - padX) / frameW);
      for (let ty = 0; ty < nTilesY; ty++) fy[ty] = clamp01((((ty + 1) * tile / 2) * scaleY * ds0 - padY) / frameH);
      const { hW, vW } = tileEdgeWeights(edgePrior.edgeMap, nTilesX, nTilesY, fx, fy);
      const strength = edgePrior.strength ?? 3;
      const sigma = edgePrior.sigma ?? 1.25;
      pairK = strength * SEG_PRIOR_CAP_FRAC * 0.5;
      sigma2 = 2 * sigma * sigma;
      hwBuf = gpu.storageFromData('edge-hw', hW);
      vwBuf = gpu.storageFromData('edge-vw', vW);
      gpu.dispatch('correct_upsampling_error_prior',
        [{ buffer: refLayer.buf }, { buffer: compLayer.buf }, { buffer: prevUpRaw.buf }, { buffer: prevUp.buf },
         { buffer: hwBuf }, { buffer: vwBuf },
         { buffer: packUniforms(['i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'f32', 'f32'],
           [compLayer.w, compLayer.h, nTilesX, nTilesY, tile, downscale, useSsd, pairK, sigma2]) }],
        groups(nTilesX, nTilesY));
    } else {
      gpu.dispatch('correct_upsampling_error',
        [{ buffer: refLayer.buf }, { buffer: compLayer.buf }, { buffer: prevUpRaw.buf }, { buffer: prevUp.buf },
         { buffer: packUniforms(['i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'i32'],
           [compLayer.w, compLayer.h, nTilesX, nTilesY, tile, downscale, useSsd, ncc ? 1 : 0]) }], groups(nTilesX, nTilesY));
    }
    // unitCum = cumulative downscale of the pixels these texels are
    // expressed in. Corrected texels are the PARENT level's vectors copied
    // verbatim by the upsampler (rescaled only later, inside
    // compute_tile_differences) — except at a seed level, where the parent
    // IS this level (downscale factor 1 there).
    if (captureStages && (seed || i !== startLevel)) stages.push({ kind: 'corrected', level: i, buf: prevUp.buf, w: nTilesX, h: nTilesY, unitCum: (seed && i === startLevel) ? cumDownscales[i] : cumDownscales[i + 1] });
    prevUpRaw.buf.destroy();

    tileDiff = new Plane(gpu.zeros('tile-diff', nTilesX * nTilesY * nPos2d * 4), nTilesX * nPos2d, nTilesY);
    const ctdResources = [
      { buffer: refLayer.buf }, { buffer: compLayer.buf }, { buffer: prevUp.buf }, { buffer: tileDiff.buf },
      { buffer: packUniforms(['i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'i32'],
        [compLayer.w, compLayer.h, nTilesX, nTilesY, tile, 2, downscale, useSsd, ncc ? 1 : 0]) },
    ];
    if (useEmb) {
      gpu.dispatch('compute_tile_differences_emb',
        [{ buffer: embRefBuf }, { buffer: embCompBuf }, { buffer: prevUp.buf }, { buffer: tileDiff.buf },
         { buffer: packUniforms(['i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'i32'],
           [compLayer.w, compLayer.h, nTilesX, nTilesY, tile, 2, downscale, embChannels]) }],
        [Math.ceil(nTilesX / 8), Math.ceil(nTilesY / 8), nPos2d]);
    } else if (tile <= 32) {
      // 25-candidate fast path (one workgroup per tile, shared union loads);
      // the generic kernel stays for larger tiles / other search distances
      gpu.dispatch('compute_tile_differences25', ctdResources, [nTilesX, nTilesY, 1]);
    } else {
      gpu.dispatch('compute_tile_differences', ctdResources,
        [Math.ceil(nTilesX / 8), Math.ceil(nTilesY / 8), nPos2d]);
    }

    let curAlign = new Plane(gpu.zeros('align-cur', nTilesX * nTilesY * 8), nTilesX, nTilesY);
    // ICM keeps the remainder of this level's smoothness share when the
    // in-search spatial prior spends its share (see below).
    let spatialIcmShare = 1;
    if (useTemporalPrior) {
      // one-pass temporal-prior pick: data cost + capped saturating penalty
      // vs this tile's prior flow at this level (weight/sigma2 pre-split by
      // the host across active levels — see temporalPrior.js).
      if (tpLevel.w !== nTilesX || tpLevel.h !== nTilesY) {
        throw new Error(`alignTextureEx: temporal prior grid ${tpLevel.w}x${tpLevel.h} does not match level ${i} tile grid ${nTilesX}x${nTilesY}`);
      }
      const tpBuf = gpu.storageFromData('temporal-prior', tpLevel.texels);
      // In-search spatial prior: active when this level's smoothness
      // share is on AND per-level validity from the prior grid exists.
      // Spends TEMPORAL_SPATIAL_PRIOR_SHARE of the share here; the ICM
      // block below spends the remainder (total unchanged).
      const spLevel = spatialSmooth?.levels?.[i];
      const spValidArr = spatialSmooth?.validityLevels?.[i] ?? null;
      const spatialActive = !!spLevel && spLevel.weight > 0 && !!spValidArr && spatialSmooth.spatialPrior !== false;
      let spValidBuf = gpu.storageFromData('ftp-valid', spatialActive ? Uint32Array.from(spValidArr) : new Uint32Array([1]));
      let spHwBuf = gpu.storageFromData('ftp-hw', new Float32Array([1]));
      let spVwBuf = gpu.storageFromData('ftp-vw', new Float32Array([1]));
      let spHasEdge = 0;
      if (spatialActive) {
        spatialIcmShare = spatialSmooth.spatialAdditive ? 1 : 1 - TEMPORAL_SPATIAL_PRIOR_SHARE;
        if (spatialSmooth.edgeMap && spatialSmooth.frame) {
          const { frameW: spFrameW, frameH: spFrameH, padX: spPadX, padY: spPadY, downscale: spDs0 } = spatialSmooth.frame;
          const spScaleX = refPyramid[0].w / refLayer.w, spScaleY = refPyramid[0].h / refLayer.h;
          const clamp01 = (v) => Math.min(1, Math.max(0, v));
          const spFx = new Float32Array(nTilesX), spFy = new Float32Array(nTilesY);
          for (let tx = 0; tx < nTilesX; tx++) spFx[tx] = clamp01((((tx + 1) * tile / 2) * spScaleX * spDs0 - spPadX) / spFrameW);
          for (let ty = 0; ty < nTilesY; ty++) spFy[ty] = clamp01((((ty + 1) * tile / 2) * spScaleY * spDs0 - spPadY) / spFrameH);
          const { hW: spHW, vW: spVW } = tileEdgeWeights(spatialSmooth.edgeMap, nTilesX, nTilesY, spFx, spFy);
          spHwBuf.destroy(); spVwBuf.destroy();
          spHwBuf = gpu.storageFromData('ftp-hw', spHW.length ? spHW : new Float32Array([1]));
          spVwBuf = gpu.storageFromData('ftp-vw', spVW.length ? spVW : new Float32Array([1]));
          spHasEdge = 1;
        }
      }
      gpu.dispatch('find_best_tile_alignment_temporal',
        [{ buffer: tileDiff.buf }, { buffer: prevUp.buf }, { buffer: tpBuf }, { buffer: curAlign.buf },
         { buffer: packUniforms(['i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'f32', 'f32', 'f32', 'f32', 'f32', 'f32'],
           [nTilesX, nTilesY, nPos1d, 2, downscale, spatialActive ? 1 : 0, spHasEdge, tpLevel.weight, tpLevel.sigma2,
            spatialActive ? spLevel.weight * TEMPORAL_SPATIAL_PRIOR_SHARE : 0,
            2 * TEMPORAL_SMOOTH_SIGMA * TEMPORAL_SMOOTH_SIGMA,
            (spatialActive && spatialSmooth.foldInSearch) ? TEMPORAL_FOLD_PENALTY_K : 0, tile / 2]) },
         { buffer: spValidBuf }, { buffer: spHwBuf }, { buffer: spVwBuf }],
        groups(nTilesX, nTilesY));
      tpBuf.destroy(); spValidBuf.destroy(); spHwBuf.destroy(); spVwBuf.destroy(); // safe: dispatch submits synchronously
    } else if (useEdgePrior && (i < nLevels - 1 || seed)) {
      // one-pass prior pick: candidates scored against the corrected parent
      // field (prevUp bound as both the candidate center and the neighbor
      // reference). Skipped at the coarsest level, where the parent field
      // is the trivial 1x1 zero grid and would only shrink flows to zero.
      gpu.dispatch('find_best_tile_alignment_prior',
        [{ buffer: tileDiff.buf }, { buffer: prevUp.buf }, { buffer: prevUp.buf }, { buffer: curAlign.buf },
         { buffer: hwBuf }, { buffer: vwBuf },
         { buffer: packUniforms(['i32', 'i32', 'i32', 'i32', 'i32', 'f32', 'f32'],
           [nTilesX, nTilesY, nPos1d, 2, downscale, pairK, sigma2]) }],
        groups(nTilesX, nTilesY));
    } else {
      gpu.dispatch('find_best_tile_alignment',
        [{ buffer: tileDiff.buf }, { buffer: prevUp.buf }, { buffer: curAlign.buf },
         { buffer: packUniforms(['i32', 'i32', 'i32', 'i32', 'i32'], [nTilesX, nTilesY, nPos1d, 2, downscale]) }], groups(nTilesX, nTilesY));
    }
    hwBuf?.destroy(); vwBuf?.destroy();
    embRefBuf?.destroy(); embCompBuf?.destroy();

    // Spatial-smoothness ICM (spatialSmooth, pyramid+temporalPrior only):
    // checkerboard sweeps re-picking each tile from {own, neighbors,
    // temporal prior, neighbor median} against recomputed data cost +
    // saturating pairwise penalty (innovation form when a temporal prior
    // grid is active this level). Coarse levels first (loop order), so
    // nonsense patches can be overrun by coherent neighbors with moves
    // far larger than this level's ±2 search extent; the budget share
    // per level was split host-side. In-place on curAlign before the
    // stage capture below, so the captured pick is the ICM result.
    const smLevel = spatialSmooth?.levels?.[i];
    if (smLevel && smLevel.weight > 0 && !useEmb) {
      let smHw = null, smVw = null, smTp = null;
      if (spatialSmooth.edgeMap && spatialSmooth.frame) {
        const { frameW, frameH, padX, padY, downscale: ds0 } = spatialSmooth.frame;
        const scaleX = refPyramid[0].w / refLayer.w, scaleY = refPyramid[0].h / refLayer.h;
        const clamp01 = (v) => Math.min(1, Math.max(0, v));
        const fx = new Float32Array(nTilesX), fy = new Float32Array(nTilesY);
        for (let tx = 0; tx < nTilesX; tx++) fx[tx] = clamp01((((tx + 1) * tile / 2) * scaleX * ds0 - padX) / frameW);
        for (let ty = 0; ty < nTilesY; ty++) fy[ty] = clamp01((((ty + 1) * tile / 2) * scaleY * ds0 - padY) / frameH);
        const { hW, vW } = tileEdgeWeights(spatialSmooth.edgeMap, nTilesX, nTilesY, fx, fy);
        smHw = gpu.storageFromData('icm-hw', hW.length ? hW : new Float32Array([1]));
        smVw = gpu.storageFromData('icm-vw', vW.length ? vW : new Float32Array([1]));
      } else {
        smHw = gpu.storageFromData('icm-hw', new Float32Array(Math.max(1, (nTilesX - 1) * nTilesY)).fill(1));
        smVw = gpu.storageFromData('icm-vw', new Float32Array(Math.max(1, nTilesX * Math.max(0, nTilesY - 1))).fill(1));
      }
      const hasPrior = useTemporalPrior ? 1 : 0;
      smTp = gpu.storageFromData('icm-tp', hasPrior ? tpLevel.texels : new Int32Array(nTilesX * nTilesY * 2));
      // Validity exclusion: per-level tile validity from this level's
      // temporal-prior grid (window-at-prior-flow in-bounds test). When
      // no prior grid is active this level there is no validity signal
      // and ICM runs exactly as before (has_validity=0).
      const smValidArr = spatialSmooth.validityLevels?.[i] ?? null;
      const smValid = gpu.storageFromData('icm-valid', smValidArr ? Uint32Array.from(smValidArr) : new Uint32Array([1]));
      const sweeps = spatialSmooth.sweeps ?? TEMPORAL_SMOOTH_SWEEPS;
      const sigma2 = 2 * TEMPORAL_SMOOTH_SIGMA * TEMPORAL_SMOOTH_SIGMA;
      if (spatialSmooth.distIcm && hasPrior) {
        // Distribution ICM (mean-field/BP over 5x5 candidate residuals):
        // replaces the candidate-adoption ICM sweeps at this level.
        // Temperature anchored to the noise model: sigma_l = sigma0/cum_l
        // (plane texels average cum_l^2 sensor samples), expected cost
        // scale T = tempScale * (SSD: 2 sigma_l^2 * tile^2; L1:
        // 1.128 sigma_l * tile^2) — see temporalPrior.js.
        const cumL = cumDownscales[i];
        const sigmaL = (spatialSmooth.distSigma0 ?? 0) / cumL;
        const nSamp = tile * tile;
        const tempBase = useSsd ? 2 * sigmaL * sigmaL * nSamp : 1.128 * sigmaL * nSamp;
        const temp = Math.max((spatialSmooth.distTempScale ?? 1) * tempBase, 1e-6);
        const pairK = smLevel.weight * spatialIcmShare;
        const distBytes = nTilesX * nTilesY * 25 * 4;
        const costsBuf = gpu.zeros('dist-costs', distBytes);
        let pCur = gpu.zeros('dist-p', distBytes);
        let pNext = gpu.zeros('dist-p2', distBytes);
        gpu.dispatch('dist_costs',
          [{ buffer: refLayer.buf }, { buffer: compLayer.buf }, { buffer: curAlign.buf },
           { buffer: costsBuf }, { buffer: pCur },
           { buffer: packUniforms(['i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'f32'],
             [refLayer.w, refLayer.h, nTilesX, nTilesY, tile, useSsd, ncc ? 1 : 0, temp]) }],
          groups(nTilesX, nTilesY));
        if (spatialSmooth.distUnion) {
          // Union support (35 fixed slots from the initial distributions:
          // own 5x5 + neighbor MAP/mean-implied by direction + prior +
          // neighbor median), costs evaluated at all slots, BP over the
          // neighbor's full 35-slot support.
          const supBuf = gpu.zeros('dist-sup', nTilesX * nTilesY * 35 * 8);
          gpu.dispatch('dist_support',
            [{ buffer: curAlign.buf }, { buffer: pCur }, { buffer: smTp }, { buffer: smValid }, { buffer: supBuf },
             { buffer: packUniforms(['i32', 'i32', 'i32'], [nTilesX, nTilesY, smValidArr ? 1 : 0]) }],
            groups(nTilesX, nTilesY));
          const costs35 = gpu.zeros('dist-costs35', nTilesX * nTilesY * 35 * 4);
          let p35Cur = gpu.zeros('dist-p35', nTilesX * nTilesY * 35 * 4);
          let p35Next = gpu.zeros('dist-p35b', nTilesX * nTilesY * 35 * 4);
          gpu.dispatch('dist_costs35',
            [{ buffer: refLayer.buf }, { buffer: compLayer.buf }, { buffer: supBuf }, { buffer: costsBuf },
             { buffer: costs35 }, { buffer: p35Cur },
             { buffer: packUniforms(['i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'f32'],
               [refLayer.w, refLayer.h, nTilesX, nTilesY, tile, useSsd, ncc ? 1 : 0, temp]) }],
            groups(nTilesX, nTilesY));
          for (let s = 0; s < sweeps; s++) {
            gpu.dispatch('dist_bp_sweep35',
              [{ buffer: costs35 }, { buffer: supBuf }, { buffer: smTp }, { buffer: smHw }, { buffer: smVw },
               { buffer: smValid }, { buffer: p35Cur }, { buffer: p35Next },
               { buffer: packUniforms(['i32', 'i32', 'i32', 'f32', 'f32', 'f32', 'f32', 'f32', 'f32'],
                 [nTilesX, nTilesY, smValidArr ? 1 : 0, pairK, sigma2, spatialSmooth.foldK ?? 0, tile / 2, temp,
                  spatialSmooth.distDamping ?? 0.5]) }],
              groups(nTilesX, nTilesY));
            [p35Cur, p35Next] = [p35Next, p35Cur];
          }
          const outBuf35 = gpu.zeros('dist-out35', nTilesX * nTilesY * 8);
          gpu.dispatch('dist_output35',
            [{ buffer: supBuf }, { buffer: p35Cur }, { buffer: outBuf35 },
             { buffer: packUniforms(['i32', 'i32', 'i32'], [nTilesX, nTilesY, spatialSmooth.distOutput ?? 0]) }],
            groups(nTilesX, nTilesY));
          const oldAlignBufU = curAlign.buf;
          curAlign.buf = outBuf35;
          oldAlignBufU.destroy();
          supBuf.destroy(); costs35.destroy(); p35Cur.destroy(); p35Next.destroy();
          costsBuf.destroy(); pCur.destroy(); pNext.destroy();
          if (spatialSmooth.distThenIcm) {
            for (let s = 0; s < sweeps; s++) {
              for (let parity = 0; parity < 2; parity++) {
                gpu.dispatch('icm_refine_tile',
                  [{ buffer: refLayer.buf }, { buffer: compLayer.buf }, { buffer: curAlign.buf },
                   { buffer: smTp }, { buffer: smHw }, { buffer: smVw },
                   { buffer: packUniforms(['i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'f32', 'f32', 'f32'],
                     [refLayer.w, refLayer.h, nTilesX, nTilesY, tile, useSsd, ncc ? 1 : 0, parity, hasPrior, hasPrior,
                      Math.max(4, Math.round(64 * downscaleFactorArray[0] / cumDownscales[i])),
                      smValidArr ? 1 : 0,
                      smLevel.weight * spatialIcmShare, sigma2, spatialSmooth.foldK ?? 0]) },
                   { buffer: smValid }],
                  groups(nTilesX, nTilesY));
              }
            }
          }
        } else {
          for (let s = 0; s < sweeps; s++) {
            gpu.dispatch('dist_bp_sweep',
              [{ buffer: costsBuf }, { buffer: curAlign.buf }, { buffer: smTp }, { buffer: smHw }, { buffer: smVw },
               { buffer: smValid }, { buffer: pCur }, { buffer: pNext },
               { buffer: packUniforms(['i32', 'i32', 'i32', 'f32', 'f32', 'f32', 'f32', 'f32', 'f32'],
                 [nTilesX, nTilesY, smValidArr ? 1 : 0, pairK, sigma2, spatialSmooth.foldK ?? 0, tile / 2, temp,
                  spatialSmooth.distDamping ?? 0.5]) }],
              groups(nTilesX, nTilesY));
            [pCur, pNext] = [pNext, pCur];
          }
          const outBuf = gpu.zeros('dist-out', nTilesX * nTilesY * 8);
          gpu.dispatch('dist_output',
            [{ buffer: curAlign.buf }, { buffer: pCur }, { buffer: outBuf },
             { buffer: packUniforms(['i32', 'i32', 'i32'], [nTilesX, nTilesY, spatialSmooth.distOutput ?? 0]) }],
            groups(nTilesX, nTilesY));
          const oldAlignBuf = curAlign.buf;
          curAlign.buf = outBuf;
          oldAlignBuf.destroy();
          costsBuf.destroy(); pCur.destroy(); pNext.destroy();
        }
      } else {
        for (let s = 0; s < sweeps; s++) {
          for (let parity = 0; parity < 2; parity++) {
            gpu.dispatch('icm_refine_tile',
              [{ buffer: refLayer.buf }, { buffer: compLayer.buf }, { buffer: curAlign.buf },
               { buffer: smTp }, { buffer: smHw }, { buffer: smVw },
               { buffer: packUniforms(['i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'f32', 'f32', 'f32'],
                 [refLayer.w, refLayer.h, nTilesX, nTilesY, tile, useSsd, ncc ? 1 : 0, parity, hasPrior, hasPrior,
                  Math.max(4, Math.round(64 * downscaleFactorArray[0] / cumDownscales[i])),
                  smValidArr ? 1 : 0,
                  smLevel.weight * spatialIcmShare, sigma2, spatialSmooth.foldK ?? 0]) },
               { buffer: smValid }],
              groups(nTilesX, nTilesY));
          }
        }
      }
      smHw.destroy(); smVw.destroy(); smTp.destroy(); smValid.destroy();
    }

    // with capture on, a captured pick buffer stays alive for readback
    // (it is this level's stage entry, destroyed by the caller afterwards)
    const prevCaptured = captureStages && stages.some((s) => s.buf === prevAlign.buf);
    if (prevAlign !== curAlign && !prevCaptured) prevAlign.buf.destroy();
    if (captureStages) stages.push({ kind: 'pick', level: i, buf: curAlign.buf, w: nTilesX, h: nTilesY, unitCum: cumDownscales[i] });
    prevAlign = curAlign;
    if (!captureStages || !stages.some((s) => s.buf === prevUp.buf)) prevUp.buf.destroy();
    tileDiff.buf.destroy();
  }

  // warp the full-resolution comparison frame with the final alignment grid.
  // Metal passes half_tile_size = (downscale==2 ? 1 : downscale) * tile_size,
  // i.e. tile_size for Bayer, and the level-0 tile grid (computed on the
  // half-resolution pyramid base).
  // skipWarp: the LK-Reloaded fresh-align path only consumes the grid (its
  // solver refines motion itself) — skipping the full-resolution warp saves
  // a 24 MP resample + ~100 MB write per comparison frame.
  const nTilesX = Math.floor(refPyramid[0].w / (tileSizeArray[0] / 2)) - 1;
  const nTilesY = Math.floor(refPyramid[0].h / (tileSizeArray[0] / 2)) - 1;

  const out = skipWarp ? null : warpWithGrid(gpu, refPyramid, compPadded, prevAlign, { downscaleFactorArray, tileSizeArray });

  if (!prebuiltComp) {
    for (const p of compPyramid.slice(1)) p.buf.destroy();
    // level 0 of the comparison pyramid is dead after the search loop (the
    // warp reads the padded plane) — no caller ever consumes it, and waiting
    // for GC left a ~24 MB GPU buffer per comparison frame in flight
    compPyramid[0].buf.destroy();
  }
  return {
    warped: out,
    alignment: {
      buf: prevAlign.buf,
      w: nTilesX,
      h: nTilesY,
      tileSize: tileSizeArray[0],
      downscale: downscaleFactorArray[0],
      // captureStages only: [{kind:'corrected'|'pick', level, buf, w, h}] in
      // coarse→fine order; the last pick's buf IS alignment.buf (destroy it
      // once, via the stages). Caller owns all stage buffers.
      ...(captureStages ? { stages } : {}),
    },
  };
}

/**
 * Read back (and destroy) the stage buffers captured by alignTextureEx
 * (captureStages) — sequential readbacks after the search, so only the
 * first drains the queue. Returns {texels (the final level-0 pick,
 * Int32Array), stages: [{kind, level, w, h, texels:Int32Array}]} with
 * texels in each stage's own level pixels. Consumes alignment.buf (the
 * final pick stage) — do not destroy it separately afterwards.
 */
export async function readbackAlignmentStages(gpu, alignment) {
  const stages = [];
  for (const s of alignment.stages ?? []) {
    const texels = new Int32Array(await gpu.readBack(s.buf, s.w * s.h * 8));
    stages.push({ kind: s.kind, level: s.level, w: s.w, h: s.h, texels, unitCum: s.unitCum });
  }
  for (const s of alignment.stages ?? []) s.buf.destroy();
  return { texels: stages[stages.length - 1]?.texels ?? null, stages };
}

/**
 * Warp a padded comparison frame with an existing level-0 alignment grid (a Plane of
 * nTilesX×nTilesY vec2<i32> shifts — e.g. the freshly computed grid of alignTextureEx,
 * or a grid uploaded from an inspection session's retained texels). Shared by the
 * align+merge pipeline and the alignment-reuse path so the warp is defined in one place.
 */
export function warpWithGrid(gpu, refPyramid, compPadded, align, { downscaleFactorArray, tileSizeArray, block = null }) {
  return warpPlane(gpu, compPadded, align,
    { ...alignmentGridGeometry(refPyramid[0].w, refPyramid[0].h, downscaleFactorArray, tileSizeArray), block });
}

/** Warp with an explicit geometry (see alignmentGridGeometry) — used by the spatial
 *  pipeline and the frequency-domain merge (which warps on the alignment padding, then
 *  re-places the result into the per-iteration merge canvases). Bayer (downscale 2)
 *  uses the bilinear warp_bayer kernel; any other mosaic width (X-Trans 6) uses
 *  warp_xtrans — the same choice warp_texture() makes in Swift. */
export function warpPlane(gpu, compPadded, align, { halfTile, nTilesX, nTilesY, downscale, block = null }) {
  if (align.w !== nTilesX || align.h !== nTilesY) {
    throw new Error(`alignment grid ${align.w}×${align.h} does not match the derived tile grid ${nTilesX}×${nTilesY}`);
  }
  const out = new Plane(gpu.zeros('warped', compPadded.size), compPadded.w, compPadded.h);
  // block window (padded coords) — only the window's pixels are computed;
  // comp/grid reads use absolute coords, so inside the window the result
  // is bit-identical to a full warp. Null = the full padded plane.
  const bx0 = block ? Math.max(0, block.x0) : 0;
  const by0 = block ? Math.max(0, block.y0) : 0;
  const bx1 = block ? Math.min(compPadded.w, block.x1) : compPadded.w;
  const by1 = block ? Math.min(compPadded.h, block.y1) : compPadded.h;
  gpu.dispatch(downscale === 2 ? 'warp_bayer' : 'warp_xtrans',
    [{ buffer: compPadded.buf }, { buffer: out.buf }, { buffer: align.buf },
     { buffer: packUniforms(['i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'i32'],
       [compPadded.w, compPadded.h, halfTile, nTilesX, nTilesY, downscale, bx0, by0, bx1, by1]) }],
    groups(Math.max(1, bx1 - bx0), Math.max(1, by1 - by0)));
  return out;
}

// Plain align_texture(): only the warped texture is needed; the alignment grid is discarded.
export function alignTexture(gpu, refPyramid, compPadded, opts) {
  const result = alignTextureEx(gpu, refPyramid, compPadded, opts);
  result.alignment.buf.destroy();
  return result.warped;
}


// ---- coarse-seed helpers (unit-tested in test/lkr.mjs) --------------------
// Conventions (all positions in sensor px, flows from the level-0 alignment
// grid in half-res texels):
//  * The warp kernel's grid-node pitch is `halfTile` sensor px (= tileSize for
//    Bayer); node (tx,ty) covers [tx·halfTile, (tx+1)·halfTile) with center
//    (tx+1)·halfTile − 0.5 (warp_bayer's x_grid = (x + 0.5)/halfTile − 1).
//  * The grid flow d satisfies warped(ref) = comp(ref + d), i.e. the content
//    at ref position x appears in the comparison frame at x + d. The solver's
//    forward model samples the HR estimate at q = A·u + dloc(u) for the
//    comparison sample u, which needs q = u − d, so the local-field seed is
//    the comp→ref residual −(d − p) with p = (A − I)u the affine prediction.

/**
 * Grid-node geometry shared by the seed helpers — the placement of node g's
 * center in PADDED sensor px, matching the warp kernel that consumes the
 * grid (warp_bayer vs warp_xtrans, chosen by `xtrans` = downscale !== 2):
 *  * Bayer: node g sits at (g+1)·halfTile − 0.5 (warp_bayer's bilinear grid,
 *    pitch halfTile = tileSize sensor px).
 *  * X-Trans: tile g's CENTER sits at floor(ths + g/(n−1)·(W − tw − 1)) on a
 *    normalized span (tw = halfTile = 6·tileSize sensor px, ths = tw/2) — a
 *    pitch of ≈ halfTile/2, NOT halfTile: seed samples pinned at the Bayer
 *    pitch would attribute flows measured near the frame center to positions
 *    up to 2× farther out and inflate any rotation/scale in the affine.
 * `locate` is the inverse: nearest node for a padded sensor position.
 */
function gridNodes(nTiles, halfTile, paddedLen, xtrans) {
  const n = Math.max(1, nTiles);
  const centers = new Float64Array(n);
  let locate;
  if (!xtrans) {
    for (let g = 0; g < n; g++) centers[g] = (g + 1) * halfTile - 0.5;
    locate = (x) => Math.round((x + 0.5) / halfTile - 1);
  } else {
    const ths = halfTile / 2;
    // padded frames are multiples of the tile factor, so span ≥ 0 whenever the
    // grid exists at all; guard anyway (degenerate single-node grids)
    const span = Math.max(1, paddedLen - halfTile - 1);
    for (let g = 0; g < n; g++) {
      centers[g] = Math.floor(ths + (n > 1 ? (g * span) / (n - 1) : 0));
    }
    locate = (x) => Math.round(((x - ths) * (n - 1)) / span);
  }
  const clamp = (g) => Math.min(n - 1, Math.max(0, g));
  return { centers, locate: (x) => clamp(locate(x)) };
}

/**
 * Robust LS affine (comp→ref, 6 params) over the grid's per-node flows.
 * RANSAC over node triplets first (deterministic PRNG): the pyramid's integer
 * argmin flips ±1-2 texels on a sizable fraction of nodes under noise — too
 * many for median/MAD gates to hold — while the dominant rigid motion still
 * gathers a large consensus. The winning inlier set gets a least-squares fit,
 * then one tightening round. Small grids fall back to plain LS + gates.
 */
export function gridAffineSeed(tex, { nTilesX, nTilesY, halfTile, downscale, paddedW, paddedH }, padX, padY) {
  const nx = gridNodes(nTilesX, halfTile, paddedW ?? (nTilesX + 1) * halfTile / 2, downscale !== 2);
  const ny = gridNodes(nTilesY, halfTile, paddedH ?? (nTilesY + 1) * halfTile / 2, downscale !== 2);
  const samples = [];
  for (let ty = 0; ty < nTilesY; ty++)
    for (let tx = 0; tx < nTilesX; tx++) {
      const o = (ty * nTilesX + tx) * 2;
      const fx = tex[o], fy = tex[o + 1];
      if (Math.abs(fx) > 1e6 || Math.abs(fy) > 1e6) continue;   // unset texel
      const ux = nx.centers[tx] - padX;
      const uy = ny.centers[ty] - padY;
      samples.push([[ux, uy], [ux - fx * downscale, uy - fy * downscale]]);
    }
  const inliers = (A, gate) => {
    const keep = [];
    for (const [u, q] of samples) {
      const qx = A[0] * u[0] + A[1] * u[1] + A[2];
      const qy = A[3] * u[0] + A[4] * u[1] + A[5];
      if (Math.hypot(qx - q[0], qy - q[1]) < gate) keep.push([u, q]);
    }
    return keep;
  };

  let A;
  if (samples.length >= 12) {
    // deterministic PRNG (mulberry32) so the same grid gives the same seed
    let st = (0x9E3779B9 ^ samples.length) >>> 0;
    const rnd = () => {
      st |= 0; st = (st + 0x6D2B79F5) | 0;
      let t = Math.imul(st ^ (st >>> 15), 1 | st);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
    const affineFrom3 = (i, j, k) => {
      const [p1, q1] = samples[i], [p2, q2] = samples[j], [p3, q3] = samples[k];
      // exact 6-param solve: two 3×3 systems sharing one design matrix
      const det = p1[0] * (p2[1] - p3[1]) - p1[1] * (p2[0] - p3[0]) + (p2[0] * p3[1] - p3[0] * p2[1]);
      if (Math.abs(det) < 1e-6) return null;   // collinear triplet
      const solve = (b1, b2, b3) => [
        (b1 * (p2[1] - p3[1]) - p1[1] * (b2 - b3) + (b2 * p3[1] - b3 * p2[1])) / det,
        (p1[0] * (b2 - b3) - b1 * (p2[0] - p3[0]) + (p2[0] * b3 - p3[0] * b2)) / det,
        (p1[0] * (p2[1] * b3 - p3[1] * b2) - p1[1] * (p2[0] * b3 - p3[0] * b2) + b1 * (p2[0] * p3[1] - p3[0] * p2[1])) / det,
      ];
      const ax = solve(q1[0], q2[0], q3[0]);
      const ay = solve(q1[1], q2[1], q3[1]);
      return [ax[0], ax[1], ax[2], ay[0], ay[1], ay[2]];
    };
    let best = null, bestN = 0;
    for (let iter = 0; iter < 64; iter++) {
      const i = (rnd() * samples.length) | 0;
      let j = (rnd() * samples.length) | 0, k = (rnd() * samples.length) | 0;
      if (i === j || j === k || i === k) continue;
      const cand = affineFrom3(i, j, k);
      if (!cand) continue;
      const n = inliers(cand, 1.5).length;
      if (n > bestN) { bestN = n; best = cand; }
    }
    A = bestN >= 6 ? fitAffine(inliers(best, 1.5)) : fitAffine(samples);
  } else {
    A = fitAffine(samples);
  }
  // two tightening rounds on the consensus set
  for (const gate of [2.5, 1.5]) {
    const keep = inliers(A, gate);
    if (keep.length >= 6) A = fitAffine(keep);
  }
  return A;
}

/**
 * Per-block local translation field seed for one solve tile: for each BxB
 * block, the grid flow at the nearest node minus the tile affine's predicted
 * displacement, in solver sign convention (−(d − p), see above). Clamped to
 * ±localSeedMax — the full alignment range, not the GN convergence radius:
 * the pyramid matcher is what carries large motion into the solver.
 */
export function localFieldSeed(tex, A, { nTilesX, nTilesY, halfTile, downscale, paddedW, paddedH },
  { gx, gy, tileEdge, block, padX, padY, localSeedMax, nblocks }) {
  const nx = gridNodes(nTilesX, halfTile, paddedW ?? (nTilesX + 1) * halfTile / 2, downscale !== 2);
  const ny = gridNodes(nTilesY, halfTile, paddedH ?? (nTilesY + 1) * halfTile / 2, downscale !== 2);
  const out = new Float32Array(nblocks * nblocks * 2);
  for (let by = 0; by < nblocks; by++)
    for (let bx = 0; bx < nblocks; bx++) {
      const ulx = (bx + 0.5) * block, uly = (by + 0.5) * block;
      const usx = ulx + gx, usy = uly + gy;
      // predicted displacement of this block under the tile affine (LR px)
      const px_ = (A[0] - 1) * ulx + A[1] * uly + (A[0] * gx + A[1] * gy + A[2] - gx);
      const py_ = A[3] * ulx + (A[4] - 1) * uly + (A[3] * gx + A[4] * gy + A[5] - gy);
      // nearest grid node at this position (padded sensor coords)
      const cx = nx.locate(usx + padX);
      const cy = ny.locate(usy + padY);
      const o = (cy * nTilesX + cx) * 2;
      let dx = -(tex[o] * downscale) - px_;
      let dy = -(tex[o + 1] * downscale) - py_;
      dx = Math.min(localSeedMax, Math.max(-localSeedMax, dx));
      dy = Math.min(localSeedMax, Math.max(-localSeedMax, dy));
      const bi = (by * nblocks + bx) * 2;
      out[bi] = dx;
      out[bi + 1] = dy;
    }
  return out;
}

// ---- sub-pixel grid refinement providers ----------------------------------
// Formerly open-coded in merge_superres.js (per frame) and duplicated in
// inspect.js (mask path), and as a closure inside alignMergeLkr. Dispatch
// sequences and parameters are unchanged; ownership: helpers that take a
// flow plane consume it (and destroy intermediates), callers keep owning
// planes they pass by reference (compL0, gridsInt planes).

// Reference gradients + per-tile LK Hessian for the SR refinement, from the
// reference's LK plane (refL0). Returns owned planes {refGrad, hess}; the
// residual plane is the caller's own refL0.
export function buildLKGradHess(gpu, refL0, { nTilesX, nTilesY, lkTile }) {
  const lkRefPlane = refL0;
  const refGrad = new Plane(gpu.zeros('sr-ref-grad', refL0.w * refL0.h * 16), refL0.w, refL0.h, 'vec4f');
  gpu.dispatch('sr_grad',
    [{ buffer: lkRefPlane.buf }, { buffer: refGrad.buf },
     { buffer: packUniforms(['i32', 'i32'], [refL0.w, refL0.h]) }],
    groups(refL0.w, refL0.h));
  const hess = new Plane(gpu.zeros('sr-hess', nTilesX * nTilesY * 16), nTilesX, nTilesY, 'vec4f');
  gpu.dispatch('sr_hessian',
    [{ buffer: refGrad.buf }, { buffer: hess.buf },
     { buffer: packUniforms(['i32', 'i32', 'i32', 'i32', 'i32'],
       [refL0.w, refL0.h, nTilesX, nTilesY, lkTile]) }],
    groups(nTilesX, nTilesY));
  return { refGrad, hess, refL0: lkRefPlane };
}

// Integer alignment grid plane (vec2<i32>, level-0 px) -> float flow plane
// (vec2<f32>, LK-plane px via lkRatio). Caller owns/keeps the source plane.
export function intGridPlaneToFloatFlow(gpu, src, lkRatio, label = 'sr-grid') {
  const grid = new Plane(gpu.zeros(label, src.w * src.h * 8), src.w, src.h, 'vec2f');
  gpu.dispatch('sr_grid_i32_to_f32', [{ buffer: src.buf }, { buffer: grid.buf },
    { buffer: packUniforms(['u32', 'f32'], [src.w * src.h, lkRatio]) }],
    [Math.ceil(src.w * src.h / 64), 1, 1]);
  return grid;
}

// Retained inspection texels -> float flow plane. Int32Array texels go
// through intGridPlaneToFloatFlow; Float32Array texels (mesh-warped grids
// with sub-texel precision) keep their fractions via sr_grid_f32_to_f32.
export function texelsToFloatFlow(gpu, texels, w, h, lkRatio, label = 'sr-grid') {
  const inBuf = gpu.storageFromData(`${label}-in`, texels);
  let grid;
  if (texels instanceof Float32Array) {
    grid = new Plane(gpu.zeros(label, w * h * 8), w, h, 'vec2f');
    gpu.dispatch('sr_grid_f32_to_f32', [{ buffer: inBuf }, { buffer: grid.buf },
      { buffer: packUniforms(['u32', 'f32'], [w * h, lkRatio]) }],
      [Math.ceil(w * h / 64), 1, 1]);
  } else {
    grid = intGridPlaneToFloatFlow(gpu, new Plane(inBuf, w, h, 'vec2i'), lkRatio, label);
  }
  inBuf.destroy(); // dispatch submits synchronously
  return grid;
}

// 3 Lucas-Kanade iterations (paper §3.2) refining a float flow grid against
// the reference LK state. Consumes `flow` (destroyed); caller owns compL0
// and lkRef. Returns the refined flow plane.
//
export function refineFlowLK(gpu, lkRef, compL0, flow, {
  lkTile, lkRatio, iterations = 3, label = 'sr-lk', stagesOut = null, priorGrad = null,
} = {}) {
  const { refL0, refGrad, hess } = lkRef;
  const compPlane = compL0;
  // priorGrad (temporalPrior.js priorSlopeGradients output, vec4/tile in
  // LK-plane px): switches every iteration to the slope-adjusted kernel,
  // whose warp model is flow + G·(x−center). The prior contributes its
  // deformation shape only — no value penalty anywhere in the LK objective.
  const gradPlane = priorGrad
    ? new Plane(gpu.storageFromData(`${label}-prior-grad`, priorGrad), flow.w, flow.h, 'vec4f')
    : null;
  for (let it = 0; it < iterations; it++) {
    const next = new Plane(gpu.zeros(`${label}-${it}`, flow.w * flow.h * 8), flow.w, flow.h, 'vec2f');
    const uni = { buffer: packUniforms(['i32', 'i32', 'i32', 'i32', 'i32', 'f32'],
      [refL0.w, refL0.h, flow.w, flow.h, lkTile, lkRatio]) };
    gpu.dispatch(gradPlane ? 'sr_lk_prior_slope' : 'sr_lk',
      gradPlane
        ? [{ buffer: refL0.buf }, { buffer: compPlane.buf }, { buffer: refGrad.buf }, { buffer: hess.buf },
           { buffer: gradPlane.buf }, { buffer: flow.buf }, { buffer: next.buf }, uni]
        : [{ buffer: refL0.buf }, { buffer: compPlane.buf }, { buffer: refGrad.buf }, { buffer: hess.buf },
           { buffer: flow.buf }, { buffer: next.buf }, uni],
      groups(flow.w, flow.h));
    // stagesOut (inspector Alignment stage slider): retain each iteration's
    // output buffer for the caller to read back — the last entry's buf IS
    // the returned flow (destroy it once, through the stages).
    if (stagesOut) stagesOut.push({ buf: next.buf, w: next.w, h: next.h });
    if (!stagesOut?.some((s) => s.buf === flow.buf)) flow.buf.destroy(); // safe after submit — keep only the latest ping alive
    flow = next;
  }
  gradPlane?.buf.destroy();
  return flow;
}

/**
 * Blend refined flow values back toward the seed (pre-refinement) texels
 * by per-node mesh alpha: out = refined + α·(seed·scale − refined). α=1
 * keeps the seed exactly (no refinement effect inside a mesh-warp mask),
 * α=0 keeps the refinement. `values` is a flat [dx0, dy0, ...] array in
 * flow units; `seedTexels` are level-0 alignment texels (int or float);
 * `alphaGrid` is per-node [0,1] at the same grid dims. Mutates/returns
 * `values`.
 */
export function blendFlowArrayTowardSeed(values, seedTexels, alphaGrid, seedScale = 1) {
  if (!values || !seedTexels || !alphaGrid) return values;
  const n = Math.min(alphaGrid.length, seedTexels.length / 2, values.length / 2);
  for (let i = 0; i < n; i++) {
    const a = Math.min(1, Math.max(0, alphaGrid[i] || 0));
    if (!(a > 0)) continue;
    values[2 * i] += a * (seedTexels[2 * i] * seedScale - values[2 * i]);
    values[2 * i + 1] += a * (seedTexels[2 * i + 1] * seedScale - values[2 * i + 1]);
  }
  return values;
}

/** GPU-plane twin of blendFlowArrayTowardSeed (flow plane in LK-plane px,
 *  seed texels level-0 px scaled by lkRatio — the texelsToFloatFlow
 *  conversion). Consumes `flow`; returns the blended plane. */
export async function blendFlowPlaneTowardSeed(gpu, flow, seedTexels, alphaGrid, lkRatio, label = 'sr-meshblend') {
  if (!flow || !seedTexels || !alphaGrid) return flow;
  const tex = new Float32Array(await gpu.readBack(flow.buf, flow.w * flow.h * 8));
  blendFlowArrayTowardSeed(tex, seedTexels, alphaGrid, lkRatio);
  flow.buf.destroy();
  return new Plane(gpu.storageFromData(label, tex), flow.w, flow.h, 'vec2f');
}

// Sub-pixel refinement of one frame's integer grid by Gauss-Newton
// translation steps against the reference level-0 plane (lk_grid_refine),
// with a 3x3 component-wise median prefilter for integer texels. Returns
// Float32Array texels (level-0 units). If `preparedPadded` is supplied the
// caller keeps owning it; otherwise the frame is prepared (and the padded
// plane destroyed) here. (Extracted from alignMergeLkr's refineGrid closure.)
export async function refineGridSubpixel(gpu, tex, { frame, refL0, downscale, tileSize0, nTilesX, nTilesY, padX, padY, huber, preparedPadded = null, stagesOut = null }) {
  const w = nTilesX, h = nTilesY;
  const median3 = (v) => v.sort((a, b) => a - b)[4];
  // The lk_grid_refine seed is vec2<i32>: float seeds (mesh-warped grids)
  // round here — the GN iterations then re-derive the sub-pixel part from
  // image data, clamped to ±3 texels of this seed.
  const med = tex instanceof Float32Array
    ? Int32Array.from(tex, (v) => Math.round(v))
    : new Int32Array(tex.length);
  if (!(tex instanceof Float32Array)) {
    for (let ty = 0; ty < h; ty++)
      for (let tx = 0; tx < w; tx++) {
        const o = (ty * w + tx) * 2;
        for (let c = 0; c < 2; c++) {
          const v = [];
          for (let dy = -1; dy <= 1; dy++)
            for (let dx = -1; dx <= 1; dx++) {
              const yy = Math.min(h - 1, Math.max(0, ty + dy));
              const xx = Math.min(w - 1, Math.max(0, tx + dx));
              v.push(tex[(yy * w + xx) * 2 + c]);
            }
          med[o + c] = median3(v);
        }
      }
  }
  const compBlackMean = frame.blackLevel.reduce((p, q) => p + q, 0) / frame.blackLevel.length;
  const ownCp = !preparedPadded;
  const cp = preparedPadded ?? await prepareFrame(gpu, frame, padX, padY);
  const compL0 = avgPool(gpu, cp, downscale, compBlackMean);
  if (ownCp) cp.buf.destroy();
  const gridBuf = gpu.storageFromData('lkr-grid-int', med);
  const out = new Plane(gpu.zeros('lkr-grid-sp', nTilesX * nTilesY * 8), nTilesX, nTilesY, 'vec2f');
  // per-iteration stage capture (inspector Alignment stage slider): the
  // kernel records each GN iteration's flow when stage_iters > 0
  const GN_ITERS = 3;
  const stageBuf = gpu.zeros('lkr-grid-stages', stagesOut ? GN_ITERS * nTilesX * nTilesY * 8 : 16);
  gpu.dispatch('lk_grid_refine',
    [{ buffer: refL0.buf }, { buffer: compL0.buf }, { buffer: gridBuf }, { buffer: out.buf },
     { buffer: packUniforms(['i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'f32', 'i32'],
       [refL0.w, refL0.h, nTilesX, nTilesY, tileSize0, GN_ITERS, huber, stagesOut ? GN_ITERS : 0]) },
     { buffer: stageBuf }],
    [nTilesX, nTilesY, 1]);
  const f = new Float32Array(await gpu.readBack(out.buf, nTilesX * nTilesY * 8));
  out.buf.destroy();
  if (stagesOut) {
    const all = new Float32Array(await gpu.readBack(stageBuf, GN_ITERS * nTilesX * nTilesY * 8));
    for (let it = 0; it < GN_ITERS; it++) {
      stagesOut.push({
        texels: all.slice(it * nTilesX * nTilesY * 2, (it + 1) * nTilesX * nTilesY * 2),
        w: nTilesX, h: nTilesY,
      });
    }
  }
  stageBuf.destroy();
  compL0.buf.destroy();
  gridBuf.destroy();
  return f;
}

// ---- rounded float grids (float aligners -> integer spatial/freq merges) --

// Run a float refinement (srLK or the GN grid refine) and round the result
// back to the nearest integer level-0 grid, for operators that materialize
// warps from integer grids (spatial-pairwise, freq-wiener). Rounding to
// level-0 texels keeps every shift a mosaic multiple (CFA-phase safe; the
// frequency kernel then re-finds the sub-pixel residual per tile). Quality
// note: the discarded residual is ≤ mosaic/2 sensor px — ≤1 px on Bayer
// (fine) but up to 3 px on X-Trans, where this is no better than the
// matcher's own quantization; that's accepted for these operators.
//
// Returns prealigned-style grids parallel to `frames` (entry 0 = null):
// [{texels: Int32Array, w, h} | null]. `prealigned` (inspection grids)
// seeds the refinement when supplied; otherwise a fresh pyramid search runs.
// Huber scale for the GN grid refine (LKR's rule: a few x the burst noise,
// clamped) from the reference frame's own MAD sigma when a CFA table is
// around; 0.01 fallback otherwise.
function gridRefineHuber(frame) {
  const mosaic = frame.mosaic ?? 2;
  const cfa = frameCfa(frame);
  if (!cfa) return 0.01;
  const W = frame.width, H = frame.height;
  const blk3 = black3(frame);
  const white = frame.whiteLevel > 0 ? frame.whiteLevel : 65535;
  const loadBlack = Array.from({ length: mosaic * mosaic }, (_, cell) =>
    blk3[Math.min(2, Math.max(0, cfa[cell] | 0))]);
  const ws = Array.from({ length: mosaic * mosaic }, (_, cell) =>
    Math.max(1, white - blk3[Math.min(2, Math.max(0, cfa[cell] | 0))]));
  const refNorm = new Float32Array(W * H);
  const data = frame.data;
  for (let y = 0; y < H; y++) {
    const row = y * W, ry = (y % mosaic) * mosaic;
    for (let xx = 0; xx < W; xx++) {
      const cell = ry + (xx % mosaic);
      refNorm[row + xx] = (data[row + xx] - loadBlack[cell]) / ws[cell];
    }
  }
  const sigma = Math.max(noiseSigma(refNorm, H, W, cfa, mosaic), 1e-6);
  return Math.min(0.05, Math.max(0.004, 4 * sigma));
}

// Per-frame global-affine flow grids (level-0 px) for the temporalPrior
// affineFirst innovation form: one coarse-seeded global affine fit per
// frame (GPU kernels, CPU estimator fallback — the same estimator pair
// computeAffineSeededPyramidGrids uses), sampled at level-0 tile centers.
// Entry 0 (the reference — frames[0] by contract) and rejected/fallback
// fits yield null: that frame takes the plain (non-affine) temporalPrior
// path, while the chain state carries both total flow and innovation so
// neighbors in either form predict correctly (see the store below).
async function computeAffineFlowGridsLevel0(gpu, frames, { tileSize, searchDistance, padX, padY, downscale0, tileSize0, nTilesX, nTilesY }) {
  let transforms;
  try {
    transforms = await computeGlobalAffineTransformsGPU(gpu, frames, { tileSize, searchDistance, seedMode: 'coarse' });
  } catch (err) {
    console.warn('temporalPrior affineFirst: GPU global affine failed, falling back to the CPU estimator:', err?.stack ?? err);
    transforms = await computeGlobalAffineTransforms(gpu, frames, { tileSize, searchDistance, seedMode: 'coarse' });
  }
  const cum = downscale0;
  return transforms.map((t, f) => {
    if (f === 0 || !t?.affine || t.seedFallback) return null;
    const grid = new Float32Array(nTilesX * nTilesY * 2);
    for (let ty = 0; ty < nTilesY; ty++) {
      const cy = cum * ((ty + 1) * tileSize0 / 2) + cum / 2 - 0.5 - padY;
      for (let tx = 0; tx < nTilesX; tx++) {
        const cx = cum * ((tx + 1) * tileSize0 / 2) + cum / 2 - 0.5 - padX;
        const [qx, qy] = applyAffine(t.affine, cx, cy);
        const o = (ty * nTilesX + tx) * 2;
        grid[o] = (qx - cx) / cum;
        grid[o + 1] = (qy - cy) / cum;
      }
    }
    return grid;
  });
}

export async function computeRoundedRefinedGrids(gpu, frames, { align, tileSize, searchDistance, prealigned = null, meshAlphaGrid = null, floatGrids = false, onProgress = null, edgePrior = null, slimSamEmb = null, pyramidNcc = false, captureStages = false, probLKOptions = null, edgeMap = null, temporalIndices = null, temporalPriorOptions = null, affineFirst = false }) {
  if (align === 'pyramid+affineLocal' || align === 'pyramid+globalAffine' || align === 'pyramid+affineSeed' || align === 'pyramid+affineSeedGPU') {
    // affineSeed grids come back integer already; the sampled shape below
    // (mesh blend + optional float) treats them the same. Its prealigned
    // input is NOT an affine seed (that would defeat the aligner) — it
    // only feeds the mesh blend.
    // captureStages (inspector Alignment stage slider): each returned grid
    // gains `stages` — the sampled affine/local fit (pre-blend), or for the
    // affineSeed aligners the seeded compute's full stage chain (affine
    // seed + pyramid levels). Pyramid stages proper come from the
    // inspection session's captured stages (see there).
    let sampled;
    let seededStages = null;
    if (align === 'pyramid+affineLocal') {
      sampled = await sampleAffineLocalGrids(gpu, frames, { tileSize, searchDistance, prealigned, onProgress });
    } else if (align === 'pyramid+globalAffine') {
      sampled = await sampleGlobalAffineGrids(gpu, frames, { tileSize, searchDistance, prealigned, onProgress });
    } else {
      const sg = await computeAffineSeededPyramidGrids(gpu, frames, {
        tileSize, searchDistance, onProgress, gpuAffine: align === 'pyramid+affineSeedGPU',
        edgePrior, slimSamEmb, ncc: pyramidNcc, captureStages,
      });
      if (captureStages) seededStages = sg.map((g) => g?.stages ?? null);
      sampled = sg.map((g) => (g ? Float32Array.from(g.texels) : null));
    }
    const mosaic0 = frames[0].mosaic ?? 2;
    const st = deriveAlignmentSetup(frames[0].width, frames[0].height, tileSize, searchDistance, mosaic0);
    const gg = alignmentGridGeometry(
      Math.floor((frames[0].width + 2 * st.padX) / mosaic0),
      Math.floor((frames[0].height + 2 * st.padY) / mosaic0),
      st.downscaleFactorArray, st.tileSizeArray);
    return sampled.map((tex, f) => {
      if (!tex) return null;
      // Mesh override: blend the sampled refinement back toward the
      // prealigned (mesh-warped) seed inside the mask.
      const blend = (prealigned?.[f]?.texels && meshAlphaGrid?.length === tex.length / 2)
        ? blendFlowArrayTowardSeed(Float32Array.from(tex), prealigned[f].texels, meshAlphaGrid, 1)
        : tex;
      const refineStages = captureStages
        ? (seededStages ? seededStages[f] : [{ kind: align, w: gg.nTilesX, h: gg.nTilesY, texels: Float32Array.from(tex) }])
        : null;
      return { texels: floatGrids ? Float32Array.from(blend) : Int32Array.from(blend, (v) => Math.round(v)), w: gg.nTilesX, h: gg.nTilesY, ...(refineStages ? { stages: refineStages } : {}) };
    });
  }
  if (align !== 'pyramid+srLK' && align !== 'pyramid+gnRefine' && align !== 'pyramid+probLK' && align !== 'pyramid+temporalPrior') {
    throw new Error(`computeRoundedRefinedGrids: unsupported aligner '${align}'`);
  }
  const mosaic = frames[0].mosaic ?? 2;
  const W = frames[0].width, H = frames[0].height;
  const setup = deriveAlignmentSetup(W, H, tileSize, searchDistance, mosaic);
  const { downscaleFactorArray, tileSizeArray, nLevels, padX, padY } = setup;
  const downscale0 = downscaleFactorArray[0];
  const geom = alignmentGridGeometry(
    Math.floor((W + 2 * padX) / mosaic), Math.floor((H + 2 * padY) / mosaic),
    downscaleFactorArray, tileSizeArray);
  const { nTilesX, nTilesY } = geom;
  const guideBlock = srGuideBlock(mosaic);
  const lkRatio = downscale0 / guideBlock;
  const lkTile = tileSizeArray[0] * lkRatio;
  const meanBlack = (f) => Math.max(0, f.blackLevel.reduce((a, b) => a + b, 0) / f.blackLevel.length);

  const refPadded = await prepareFrame(gpu, frames[0], padX, padY);
  const refPyramid = buildPyramid(gpu, refPadded, downscaleFactorArray, meanBlack(frames[0]));

  // srLK reference state (LK planes at guideBlock px, as in merge_superres);
  // the temporal-prior aligner's optional slope-LK stage consumes the same.
  const tpLK = align === 'pyramid+temporalPrior' && (temporalPriorOptions?.lk ?? true);
  let lkRef = null;
  if (align === 'pyramid+srLK' || tpLK) {
    const refL0 = avgPool(gpu, refPadded, guideBlock, meanBlack(frames[0]));
    lkRef = { refL0, ...buildLKGradHess(gpu, refL0, { nTilesX, nTilesY, lkTile }) };
  }
  refPadded.buf.destroy();

  const huber = align === 'pyramid+gnRefine' || align === 'pyramid+probLK' ? gridRefineHuber(frames[0]) : 0.01;
  // probLK: read back the guide pyramid planes once (normalized), the CPU
  // IEKF core (probLK.js) refines each frame coarse -> fine. Sigma is the
  // residual std in normalized units (huber = 4*sigma by construction).
  let probRefLevels = null;
  // SlimSAM edge-map conditioning of the probLK prior (see probLK.js):
  // same-side tile-pair weights from the reference edge map, computed
  // once per grid geometry. No map / strength 0 => plain probLK.
  let probEdgeWeights = null;
  if (align === 'pyramid+probLK' && edgeMap && (probLKOptions?.edgeStrength ?? 1) > 0) {
    const geom = gridGeomFrom({ gridW: nTilesX, gridH: nTilesY, tileSize: tileSizeArray[0], downscale: downscale0, frameW: W, frameH: H, padX, padY });
    const { fx, fy } = tileCenterFractions(geom);
    probEdgeWeights = tileEdgeWeights(edgeMap, nTilesX, nTilesY, fx, fy);
    let gated = 0, total = 0;
    for (const arr of [probEdgeWeights.hW, probEdgeWeights.vW]) {
      for (const w of arr) { total++; if (w < 0.5) gated++; }
    }
    console.log(`probLK edge conditioning active: ${gated}/${total} tile pairs gated (same-side w<0.5), strength ${probLKOptions?.edgeStrength ?? 1}`);
  } else if (align === 'pyramid+probLK' && (probLKOptions?.edgeStrength ?? 1) > 0) {
    console.log('probLK edge conditioning inactive: no edge map (plain probLK)');
  }
  if (align === 'pyramid+probLK') {
    const white = frames[0].whiteLevel > 0 ? frames[0].whiteLevel : 65535;
    const norm = Math.max(1, white - meanBlack(frames[0]));
    probRefLevels = [];
    const maxLevel = Math.min(nLevels - 1, probLKOptions?.maxLevel ?? PROB_LK_MAX_LEVEL);
    for (let l = maxLevel; l >= 0; l--) {
      const plane = refPyramid[l];
      const raw = new Float32Array(await gpu.readBack(plane.buf, plane.w * plane.h * 4));
      for (let i = 0; i < raw.length; i++) raw[i] /= norm;
      let scale = 1;
      for (let i = 1; i <= l; i++) scale /= downscaleFactorArray[i];
      probRefLevels.push({ ref: raw, w: plane.w, h: plane.h, scale, tile: tileSizeArray[l], level: l });
    }
  }

  const grids = new Array(frames.length).fill(null);
  // Chain prior (probLKOptions.chainQ > 0): process frames outward from the
  // reference in temporal order; prior from temporal neighbor posterior.
  // temporalIndices[f] = burst index of frames[f] (frames[0] reference);
  // without it assume frames[1..] temporal order one side (ref 0).
  const chainQ = align === 'pyramid+probLK' ? (probLKOptions?.chainQ ?? 0) : 0;
  const chainVelocity = probLKOptions?.chainVelocity ?? true;
  const tIdx = temporalIndices ?? frames.map((_, i) => i);
  const frameOrder = Array.from({ length: frames.length - 1 }, (_, k) => k + 1);
  // Both chain consumers (probLK chain prior, pyramid+temporalPrior) process
  // frames outward from the reference in temporal order.
  if (chainQ > 0 || align === 'pyramid+temporalPrior') frameOrder.sort((a, b) =>
    Math.abs(tIdx[a] - tIdx[0]) - Math.abs(tIdx[b] - tIdx[0]));
  const chainState = new Map();
  if (chainQ > 0) console.log(`probLK chain prior active: Q=${chainQ} velocity=${chainVelocity}`);
  if (chainQ > 0) chainState.set(tIdx[0], {
    flow: new Float32Array(nTilesX * nTilesY * 2),
    cov: new Float32Array(nTilesX * nTilesY * 3), velocity: null });
  // temporalPrior chain state: temporal index -> {flow (level-0 px posterior),
  // velocity (per single step, outward sign convention), isRef}. The
  // reference seeds the chain with a zero flow; frames whose nearest
  // processed neighbor IS the reference get the zero-centered scoring
  // prior with process-noise sigma (no seed — see the branch below) and
  // still record velocity for the next hop.
  const tpChainState = new Map();
  let tpGeom0 = null;
  // Validity levers (temporalPriorOptions overrides; defaults — the
  // TILE_VALID_MIN_AREA_FRAC constant and overwrite on — are the owlet
  // sweep winners, see temporalPrior.js):
  // validMinAreaFrac = in-bounds window-area threshold for tile validity;
  // validOverwrite = replace invalid tiles' flow with the re-init prior
  // at chain-store (before velocity/innovation computation and before
  // the mesh blend, so the chain posterior and the returned grid agree
  // outside mesh masks; inside a mesh mask the mesh seed still wins on
  // the returned grid only, as with the pre-existing posterior store).
  const tpValidMinAreaFrac = temporalPriorOptions?.validMinAreaFrac ?? TILE_VALID_MIN_AREA_FRAC;
  const tpValidOverwrite = temporalPriorOptions?.validOverwrite ?? true;
  // validAtAffine (default on, measured decisive win on owlet): evaluate
  // tile validity at the affine flow A_f (plain mode: at the cleaned
  // prior grid, else the median flow) instead of the chosen flow —
  // right-edge tiles whose true match is OOB pick in-bounds garbage
  // flows that pass chosen-flow validity and fold.
  const tpValidAtAffine = temporalPriorOptions?.validAtAffine ?? true;
  // Overwrite source + spatial-prior budget levers (measured separately
  // on owlet; defaults below are the sweep winners: pure-affine overwrite
  // + additive spatial budget — best combined det<0 at hops 20/51):
  // overwritePureAffine: invalid tiles take pure A_f (not A_f+innovation);
  //   plain mode (no affine grid) keeps the valid-median fallback either way.
  // spatialPrior: enable the in-search spatial prior (needs smoothness>0).
  // spatialAdditive: spatial prior spends its share ON TOP of full ICM
  //   instead of splitting the level smoothness share with ICM.
  const tpOverwritePureAffine = temporalPriorOptions?.overwritePureAffine ?? true;
  const tpSpatialPriorEnabled = temporalPriorOptions?.spatialPrior ?? true;
  const tpSpatialAdditive = temporalPriorOptions?.spatialAdditive ?? true;
  // Fold barrier: ICM term on by default (foldPenalty option), in-search
  // find-best term opt-in (foldInSearch) — measured separately on owlet
  // (ICM-only F1 vs ICM+search F2 tied within noise on det; F1 kept).
  const tpFoldK = (temporalPriorOptions?.foldPenalty ?? true) ? TEMPORAL_FOLD_PENALTY_K : 0;
  const tpFoldInSearch = !!temporalPriorOptions?.foldInSearch;
  // Distribution ICM (mean-field/BP) options; distSigma0 anchors the
  // temperature: huber noise sigma (normalized units) scaled to DN.
  // Measured on owlet (TP+affine s1): 25-slot BP (MAP/mean) lost to
  // candidate-adoption ICM on det<0 (its +/-2 window cannot make the
  // larger neighbor-adoption jumps ICM can), but the UNION support
  // (own 5x5 + neighbor MAP/mean-implied + prior + median, distUnion)
  // with MEAN output won on det/slope/NE-region at hops 20/51 — hence
  // distIcm/distUnion/mean are the defaults; all remain option-togglable.
  const tpDistIcm = temporalPriorOptions?.distIcm ?? true;
  const tpDistSigma0 = tpDistIcm
    ? gridRefineHuber(frames[0]) * Math.max(1, (frames[0].whiteLevel > 0 ? frames[0].whiteLevel : 65535) - meanBlack(frames[0]))
    : 0;
  // affineFirst innovation form (temporalPrior only): per-frame global
  // affine flow grids A_f. The chain state then stores the INNOVATION
  // I = flow - A_f (and its velocity) instead of the raw flow, and the
  // prior prediction for a frame is A_f + predicted innovation — the
  // affine carries the global motion, the temporal prior only penalizes/
  // predicts the residual, so the same global-motion evidence is not
  // spent twice (once as affine seed, once as chain prior). The
  // reference's innovation is flow_ref - A_ref = 0 - 0, so the seeded
  // zero state is unchanged. With affineFirst off none of this runs and
  // the chain below is exactly the pre-affineFirst behavior.
  let tpAffineGrids = null;
  if (align === 'pyramid+temporalPrior') {
    const tpZeroGrid = new Float32Array(nTilesX * nTilesY * 2);
    tpChainState.set(tIdx[0], {
      flow: tpZeroGrid, velocity: null,
      innov: tpZeroGrid, innovVelocity: null, frameIdx: 0, isRef: true,
      valid: computeTileValidity(tpZeroGrid, nTilesX, nTilesY, {
        tileLevelPx: tileSizeArray[0], cumDownscale: downscale0, padX, padY, frameW: W, frameH: H,
        minAreaFrac: tpValidMinAreaFrac,
      }) });
    tpGeom0 = gridGeomFrom({ gridW: nTilesX, gridH: nTilesY, tileSize: tileSizeArray[0], downscale: downscale0, frameW: W, frameH: H, padX, padY });
    if (affineFirst) {
      tpAffineGrids = await computeAffineFlowGridsLevel0(gpu, frames, {
        tileSize, searchDistance, padX, padY, downscale0,
        tileSize0: tileSizeArray[0], nTilesX, nTilesY,
      });
    }
    console.log(`temporalPrior chain active: weight=${temporalPriorOptions?.weight ?? TEMPORAL_PRIOR_WEIGHT} sigma=${temporalPriorOptions?.sigma ?? TEMPORAL_PRIOR_SIGMA0} lk=${tpLK} velocity=${temporalPriorOptions?.velocity ?? true} smoothness=${temporalPriorOptions?.smoothness ?? 0} affineFirst=${!!affineFirst}`);
  }
  for (const f of frameOrder) {
    onProgress?.({ stage: 'refined-align', frame: f, total: frames.length - 1 });
    const comp = frames[f];
    const pre = prealigned ? prealigned[f] : null;
    if (pre && (pre.w !== nTilesX || pre.h !== nTilesY)) {
      throw new Error(`rounded float alignment: prealigned grid ${pre.w}×${pre.h} does not match the derived tile grid ${nTilesX}×${nTilesY}`);
    }
    let texInt = pre?.texels ?? null;
    let compPadded = null;
    // pyramid+temporalPrior always runs its own chain search below (the
    // pyramid is the primary search, seeded/scored by the temporal prior);
    // a supplied prealigned grid only feeds the mesh blend there.
    if (!texInt && align !== 'pyramid+temporalPrior') {
      compPadded = await prepareFrame(gpu, comp, padX, padY);
      const { alignment } = alignTextureEx(gpu, refPyramid, compPadded, {
        nLevels, downscaleFactorArray, tileSizeArray,
        compBlackMean: meanBlack(comp), skipWarp: true,
      });
      texInt = new Int32Array(await gpu.readBack(alignment.buf, nTilesX * nTilesY * 8));
      alignment.buf.destroy();
    }
    let rounded;
    let refineStages = null;
    if (align === 'pyramid+srLK') {
      const flow0 = texelsToFloatFlow(gpu, texInt, nTilesX, nTilesY, lkRatio, `round-grid-${f}`);
      compPadded ??= await prepareFrame(gpu, comp, padX, padY);
      const compL0 = avgPool(gpu, compPadded, guideBlock, meanBlack(comp));
      const lkStages = captureStages ? [] : null;
      const flow = refineFlowLK(gpu, lkRef, compL0, flow0,
        { lkTile, lkRatio, label: `round-lk-${f}`, ...(lkStages ? { stagesOut: lkStages } : {}) });
      compL0.buf.destroy();
      compPadded.buf.destroy();
      // captureStages: read back the retained iteration buffers (the last
      // one IS flow.buf — destroyed once through the stages, not again)
      let tex;
      if (lkStages) {
        const rawStages = [];
        for (const s of lkStages) rawStages.push(new Float32Array(await gpu.readBack(s.buf, s.w * s.h * 8)));
        for (const s of lkStages) s.buf.destroy();
        tex = rawStages[rawStages.length - 1];
        refineStages = rawStages.map((raw, it) => ({
          kind: 'srLK', iter: it + 1, w: nTilesX, h: nTilesY,
          texels: Float32Array.from(raw, (v) => v / lkRatio),
        }));
      } else {
        tex = new Float32Array(await gpu.readBack(flow.buf, nTilesX * nTilesY * 8));
        flow.buf.destroy();
      }
      // Mesh override: inside the mask the seed (mesh) flow wins over the
      // LK refinement (texInt is the prealigned seed in LK px via lkRatio).
      if (meshAlphaGrid?.length === nTilesX * nTilesY) blendFlowArrayTowardSeed(tex, texInt, meshAlphaGrid, lkRatio);
      // LK-plane px -> level-0 px (divide by lkRatio), then round (unless
      // floatGrids — the subpixel warped view consumes the float texels)
      rounded = floatGrids
        ? Float32Array.from(tex, (v) => v / lkRatio)
        : Int32Array.from(tex, (v) => Math.round(v / lkRatio));
    } else if (align === 'pyramid+probLK') {
      compPadded ??= await prepareFrame(gpu, comp, padX, padY);
      const compPyramid = buildPyramid(gpu, compPadded, downscaleFactorArray, meanBlack(comp));
      compPadded.buf.destroy(); compPadded = null;
      const white = comp.whiteLevel > 0 ? comp.whiteLevel : 65535;
      const norm = Math.max(1, white - meanBlack(comp));
      const levels = [];
      for (const rl of probRefLevels) {
        const plane = compPyramid[rl.level];
        const raw = new Float32Array(await gpu.readBack(plane.buf, plane.w * plane.h * 4));
        for (let i = 0; i < raw.length; i++) raw[i] /= norm;
        levels.push({ ...rl, comp: raw });
      }
      for (const plane of compPyramid) plane.buf.destroy();
      const seed = Float32Array.from(texInt);
      const probStages = captureStages ? [] : null;
      let chainPrior = null;
      if (chainQ > 0) {
        const dir = Math.sign(tIdx[f] - tIdx[0]) || 1;
        let nb = null, gap = Infinity;
        for (const [ti, st] of chainState) {
          const g = Math.abs(tIdx[f] - ti);
          if (Math.sign(tIdx[f] - ti) === dir && g < gap) { gap = g; nb = st; }
        }
        if (nb) {
          const pitch = tileSizeArray[0] / 2;
          const vel = chainVelocity && nb.velocity
            ? Float32Array.from(nb.velocity, (v) => v * gap * dir) : null;
          const priorMeanTiles = chainPriorMean(nb.flow, vel, nTilesX, nTilesY, pitch, 12 * gap);
          const priorCovTiles = new Float32Array(nTilesX * nTilesY * 3);
          for (let i = 0; i < nTilesX * nTilesY; i++) {
            priorCovTiles[i * 3] = nb.cov[i * 3] + chainQ * gap;
            priorCovTiles[i * 3 + 1] = nb.cov[i * 3 + 1];
            priorCovTiles[i * 3 + 2] = nb.cov[i * 3 + 2] + chainQ * gap;
          }
          chainPrior = { priorMeanTiles, priorCovTiles, nbFlow: nb.flow, gap, dir };
        }
      }
      const { flow, cov, conf, edgeE, priorVarTiles, debugData } = probLKRefine(levels, seed, {
        ...(probStages ? { onStage: (desc, texels) => probStages.push({ ...desc, w: nTilesX, h: nTilesY, texels }) } : {}),
        // Data-term diagnostic for the tile-influence hover readout;
        // inspector capture only, merges never pay for it.
        debugDataTerm: captureStages,
        nTilesX, nTilesY,
        sigma: Math.max(huber / 4, 1e-4) * (probLKOptions?.sigmaScale ?? 1),
        ...(probLKOptions ? {
          processNoise: probLKOptions.processNoise,
          priorVar: probLKOptions.priorVar,
          residualK: probLKOptions.residualK,
          iterations: probLKOptions.iterations,
          windowSamples: probLKOptions.windowSamples,
          confTrace0: probLKOptions.confTrace0,
          seedAlpha: probLKOptions.seedAlpha,
          seedIterations: probLKOptions.seedIterations,
          clampPx: probLKOptions.clampPx,
          edgeStrength: probLKOptions.edgeStrength ?? 1,
          gainBias: probLKOptions.gainBias ?? 0,
        } : {}),
        edgeWeights: probEdgeWeights,
        ...(chainPrior ? { priorMeanTiles: chainPrior.priorMeanTiles, priorCovTiles: chainPrior.priorCovTiles } : {}),
      });
      if (chainQ > 0) {
        let velocity = null;
        if (chainPrior) {
          velocity = new Float32Array(flow.length);
          const inv = 1 / (chainPrior.gap * chainPrior.dir);
          for (let i = 0; i < flow.length; i++) velocity[i] = (flow[i] - chainPrior.nbFlow[i]) * inv;
        }
        chainState.set(tIdx[f], { flow: Float32Array.from(flow), cov, velocity });
      }
      if (captureStages) {
        refineStages = probStages;
        // Scalar debug grids for inspector overlays (tile resolution).
        const uncertainty = new Float32Array(nTilesX * nTilesY);
        for (let i = 0; i < uncertainty.length; i++) {
          uncertainty[i] = Math.sqrt(Math.max(0, cov[i * 3] + cov[i * 3 + 2]));
        }
        refineStages.probDebug = {
          w: nTilesX, h: nTilesY, uncertainty, conf, edgeE,
          // Tile-influence hover: diffusion operator inputs + readout data.
          flow: Float32Array.from(flow), cov, priorVarTiles,
          seedAlpha: probLKOptions?.seedAlpha ?? 0.45,
          seedIterations: probLKOptions?.seedIterations ?? 256,
          edgeStrength: probLKOptions?.edgeStrength ?? 1,
          edgeWeights: probEdgeWeights,
          // Per-tile data-term capture (trajectory / cost-vs-dy /
          // window halves / gain-bias counterfactual), see probLK.js.
          dataTerm: debugData,
        };
      }
      if (meshAlphaGrid?.length === nTilesX * nTilesY) blendFlowArrayTowardSeed(flow, texInt, meshAlphaGrid, 1);
      rounded = floatGrids ? Float32Array.from(flow) : Int32Array.from(flow, (v) => Math.round(v));
    } else if (align === 'pyramid+temporalPrior') {
      // Temporal-chain pyramid search (temporalPrior.js): frames run outward
      // from the reference; the nearest processed same-side neighbor's
      // posterior (velocity-predicted) seeds the search at the residual-
      // capture level and supplies the budget-split saturating scoring
      // penalty at every active level. Reference-adjacent frames get the
      // chain prior in proper form — the reference delta at zero flow
      // propagated one step: zero-centered scoring prior with large
      // process-noise sigma (temporalRefSigmaL0), but NO seed (centering
      // stays stock full-depth, which starts at zero at the coarsest
      // level; a shallow seed at zero would cap first-hop capture).
      // With affineFirst the reference hop instead seeds at the affine
      // residual level centered on A_f (the affine, not a zero seed, is
      // what bounds the residual capture), and the chain state carries
      // innovations I = flow - A_f throughout (see tpAffineGrids above).
      const totalWeight = temporalPriorOptions?.weight ?? TEMPORAL_PRIOR_WEIGHT;
      const sigma0 = temporalPriorOptions?.sigma ?? TEMPORAL_PRIOR_SIGMA0;
      compPadded = await prepareFrame(gpu, comp, padX, padY);
      const dir = Math.sign(tIdx[f] - tIdx[0]) || 1;
      let nb = null, gap = Infinity;
      for (const [ti, st] of tpChainState) {
        const g = Math.abs(tIdx[f] - ti);
        if (Math.sign(tIdx[f] - ti) === dir && g < gap) { gap = g; nb = st; }
      }
      let seed = null, tpLevels = null, predicted = null;
      let priorGridForOverwrite = null;
      let topLevel = nLevels - 1;
      // affineFirst: this frame's global-affine flow grid (L0 px; null
      // when affineFirst is off or this frame's fit was rejected). When
      // present, nb.innov is the neighbor's INNOVATION (flow - A_nb), the
      // predicted prior is A_f + predicted innovation, the search seeds
      // at the affine residual level even on the reference hop, and the
      // scoring sigma is the innovation scale (priorSigmaL0) on every
      // hop — the first hop's unknown is likewise the post-affine
      // residual, not the full inter-frame motion. The slope-LK slope
      // source is the affine-inclusive prior grid on every hop (its
      // affine gradient is real deformation shape, unlike the zero
      // reference prior's null slope). With no affine grid (affineFirst
      // off, or a rejected affine fit) every choice below is the
      // pre-affineFirst behavior verbatim.
      const affineGridF = tpAffineGrids ? tpAffineGrids[f] : null;
      if (nb && (totalWeight > 0 || affineGridF)) {
        const fromRef = nb.isRef;
        // Reference hop: prior grid is the reference's zero flow (nb.flow);
        // `predicted` stays null so the slope-LK falls back to this frame's
        // own grid slope (a zero slope would just disable the adjustment) —
        // unless affineFirst supplies a non-trivial affine prior grid.
        // Validity exclusion at prediction: tiles invalid in the
        // NEIGHBOR frame (window majority-OOB at the neighbor's chosen
        // flow) never contribute innovation/flow or velocity to the
        // prediction. Their predicted prior is re-initialized — affine
        // A_f (+ zero innovation) when present, else the neighbor's
        // valid-tile median flow — with no stale velocity, so a tile
        // that becomes valid again after invalid hops restarts from
        // that clean prior instead of extrapolating stored garbage.
        // Inputs are pre-cleaned copies (invalid -> reinit value /
        // velocity 0) so chainPriorMean's medians/smoothing cannot
        // smear border garbage into valid tiles either; the predicted
        // grid is overwritten at invalid tiles again afterwards.
        const nbValid = nb.valid ?? null;
        const nbHasInvalid = !!nbValid && nbValid.includes(0);
        const overwriteInvalid = (grid, mx, my) => {
          for (let i = 0; i < nTilesX * nTilesY; i++) {
            if (!nbValid[i]) { grid[i * 2] = mx; grid[i * 2 + 1] = my; }
          }
        };
        let priorGrid;
        if (affineGridF) {
          const nbInnov0 = nb.innov ?? nb.flow;
          let predInnov;
          if (fromRef) {
            predInnov = Float32Array.from(nbInnov0);
          } else {
            let srcFlow = nbInnov0, srcVel = nb.innovVelocity ?? nb.velocity;
            if (nbHasInvalid) {
              srcFlow = Float32Array.from(nbInnov0);
              if (srcVel) srcVel = Float32Array.from(srcVel);
              overwriteInvalid(srcFlow, 0, 0);
              if (srcVel) overwriteInvalid(srcVel, 0, 0);
            }
            predInnov = predictTemporalPrior(srcFlow, srcVel, gap, dir,
              nTilesX, nTilesY, tileSizeArray[0] / 2, temporalPriorOptions?.velocity ?? true);
          }
          if (nbHasInvalid) overwriteInvalid(predInnov, 0, 0);
          priorGrid = Float32Array.from(affineGridF, (v, i) => v + predInnov[i]);
          predicted = priorGrid;
        } else if (fromRef) {
          priorGrid = nb.flow;
        } else {
          let srcFlow = nb.flow, srcVel = nb.velocity, medValid = null;
          if (nbHasInvalid) {
            medValid = validComponentMedians(nb.flow, nbValid);
            srcFlow = Float32Array.from(nb.flow);
            if (srcVel) srcVel = Float32Array.from(srcVel);
            overwriteInvalid(srcFlow, medValid[0], medValid[1]);
            if (srcVel) overwriteInvalid(srcVel, 0, 0);
          }
          priorGrid = predictTemporalPrior(srcFlow, srcVel, gap, dir,
            nTilesX, nTilesY, tileSizeArray[0] / 2, temporalPriorOptions?.velocity ?? true);
          if (nbHasInvalid) overwriteInvalid(priorGrid, medValid[0], medValid[1]);
          predicted = priorGrid;
        }
        priorGridForOverwrite = priorGrid;
        topLevel = (fromRef && !affineGridF) ? nLevels - 1 : affineSeedLevel(setup, searchDistance).level;
        const cumDownscales = [];
        { let acc = 1; for (const ds of downscaleFactorArray) { acc *= ds; cumDownscales.push(acc); } }
        const levelGeoms = [];
        for (let l = 0; l <= topLevel; l++) {
          levelGeoms[l] = {
            level: l,
            gridW: Math.floor(refPyramid[l].w / (tileSizeArray[l] / 2)) - 1,
            gridH: Math.floor(refPyramid[l].h / (tileSizeArray[l] / 2)) - 1,
            tileSize: tileSizeArray[l], cumDownscale: cumDownscales[l],
            frameW: W, frameH: H, padX, padY,
          };
        }
        tpLevels = buildTemporalPriorLevels(priorGrid, tpGeom0, levelGeoms,
          topLevel, totalWeight,
          (fromRef && !affineGridF) ? temporalRefSigmaL0(sigma0, gap) : priorSigmaL0(sigma0, gap)).levels;
        if (!fromRef || affineGridF) {
          const sl = tpLevels[topLevel];
          seed = { texels: sl.texels, w: sl.w, h: sl.h, level: topLevel };
        }
      }
      // Spatial smoothness ICM (temporalPriorOptions.smoothness, total
      // budget split geometrically across the active levels exactly like
      // the temporal scoring budget): per-level shares for
      // alignTextureEx's icm_refine_tile hook. Edge gating uses the
      // caller's edgeMap when supplied (inspector session map / merges
      // that resolved one), else uniform weights in the kernel.
      const smoothWeight = temporalPriorOptions?.smoothness ?? 0;
      let spatialSmooth = null;
      if (smoothWeight > 0) {
        const shares = levelPriorWeights(smoothWeight, topLevel + 1);
        const smoothLevels = {};
        for (let l = 0; l <= topLevel; l++) smoothLevels[l] = { weight: shares[topLevel - l] };
        // ICM validity exclusion: per-level validity from this frame's
        // prior grids (window-at-prior-flow; the prior is the cleaned,
        // re-initialized prediction above). Invalid neighbors are
        // dropped from ICM candidates/median/pairwise in the kernel.
        // No prior levels (weight 0 without affine) -> no validity
        // signal this frame, ICM runs as before.
        let validityLevels = null;
        if (tpLevels) {
          validityLevels = {};
          let accCum = 1;
          for (let l = 0; l <= topLevel; l++) {
            accCum *= downscaleFactorArray[l];
            const lv = tpLevels[l];
            if (lv) {
              // validAtAffine: validity from the pure affine flow
              // resampled to this level, not the innovation-inclusive prior.
              const srcTex = (tpValidAtAffine && affineGridF)
                ? resamplePriorLevel(affineGridF, tpGeom0, {
                    gridW: lv.w, gridH: lv.h, tileSize: tileSizeArray[l], cumDownscale: accCum,
                    frameW: W, frameH: H, padX, padY,
                  })
                : lv.texels;
              validityLevels[l] = computeTileValidity(srcTex, lv.w, lv.h, {
                tileLevelPx: tileSizeArray[l], cumDownscale: accCum, padX, padY, frameW: W, frameH: H,
                minAreaFrac: tpValidMinAreaFrac,
              });
            }
          }
        }
        spatialSmooth = {
          levels: smoothLevels, sweeps: TEMPORAL_SMOOTH_SWEEPS,
          edgeMap: edgeMap ?? null, validityLevels,
          spatialPrior: tpSpatialPriorEnabled, spatialAdditive: tpSpatialAdditive,
          foldK: tpFoldK, foldInSearch: tpFoldInSearch,
          distIcm: tpDistIcm, distSigma0: tpDistSigma0, distUnion: temporalPriorOptions?.distUnion ?? true,
          distThenIcm: temporalPriorOptions?.distThenIcm ?? true,
          distTempScale: temporalPriorOptions?.distTempScale ?? 1,
          distDamping: temporalPriorOptions?.distDamping ?? 0.5,
          distOutput: temporalPriorOptions?.distOutput === 'map' ? 0 : 1,
          frame: { frameW: W, frameH: H, padX, padY, downscale: downscale0 },
        };
      }
      const { alignment } = alignTextureEx(gpu, refPyramid, compPadded, {
        nLevels, downscaleFactorArray, tileSizeArray,
        compBlackMean: meanBlack(comp), skipWarp: true, ncc: pyramidNcc,
        ...(seed ? { seed } : {}),
        ...(tpLevels ? { temporalPrior: { levels: tpLevels } } : {}),
        ...(spatialSmooth ? { spatialSmooth } : {}),
        captureStages,
      });
      let pyramidTexInt, pyramidStages = null;
      if (captureStages) {
        const rb = await readbackAlignmentStages(gpu, alignment);
        pyramidTexInt = new Int32Array(rb.texels);
        pyramidStages = rb.stages.map((s) => ({
          ...s,
          kind: s.kind === 'pick' ? 'temporalPick' : s.kind === 'corrected' ? 'temporalCorrected' : s.kind,
        }));
      } else {
        pyramidTexInt = new Int32Array(await gpu.readBack(alignment.buf, nTilesX * nTilesY * 8));
        alignment.buf.destroy();
      }
      let flowFloat = Float32Array.from(pyramidTexInt);
      let lkStageObjs = null;
      if (tpLK && lkRef) {
        // Optional SR-LK refinement with the prior's SLOPE in the warp model
        // (sr_lk_prior_slope): slope source is the temporal prediction when
        // present, else this frame's own pyramid grid. No prior value term.
        const compL0 = avgPool(gpu, compPadded, guideBlock, meanBlack(comp));
        const slopeLK = Float32Array.from(predicted ?? flowFloat, (v) => v * lkRatio);
        const grads = priorSlopeGradients(slopeLK, nTilesX, nTilesY, lkTile / 2);
        const flow0 = texelsToFloatFlow(gpu, pyramidTexInt, nTilesX, nTilesY, lkRatio, `round-tp-grid-${f}`);
        const lkStages = captureStages ? [] : null;
        const flow = refineFlowLK(gpu, lkRef, compL0, flow0, {
          lkTile, lkRatio, label: `round-tp-lk-${f}`, priorGrad: grads,
          ...(lkStages ? { stagesOut: lkStages } : {}),
        });
        compL0.buf.destroy();
        let tex;
        if (lkStages) {
          const rawStages = [];
          for (const s of lkStages) rawStages.push(new Float32Array(await gpu.readBack(s.buf, s.w * s.h * 8)));
          for (const s of lkStages) s.buf.destroy();
          tex = rawStages[rawStages.length - 1];
          lkStageObjs = rawStages.map((raw, it) => ({
            kind: 'srLK', iter: it + 1, w: nTilesX, h: nTilesY,
            texels: Float32Array.from(raw, (v) => v / lkRatio),
          }));
        } else {
          tex = new Float32Array(await gpu.readBack(flow.buf, nTilesX * nTilesY * 8));
          flow.buf.destroy();
        }
        flowFloat = Float32Array.from(tex, (v) => v / lkRatio);
      }
      compPadded.buf.destroy();
      compPadded = null;
      // Flow clamp at chain-state store: border tiles' windows sample
      // out of frame at large motions, where the sentinel data cost
      // ties and picks run away (measured: ±600px flows at frame edges
      // by distance 51, black wedges creeping inward hop by hop as
      // garbage posteriors seed the next search). Clamp every tile to
      // the field median ±limit per component (outer 6 rings ±32
      // level-0 px — legit border flow is within a few tens of the
      // median for handheld bursts, rotation included; interior
      // ±192px leaves parallax untouched).
      {
        const medOf = (c) => {
          const vals = new Float32Array(nTilesX * nTilesY);
          for (let i = 0; i < vals.length; i++) vals[i] = flowFloat[i * 2 + c];
          vals.sort();
          return vals[vals.length >> 1];
        };
        const medFx = medOf(0), medFy = medOf(1);
        for (let ty = 0; ty < nTilesY; ty++) for (let tx = 0; tx < nTilesX; tx++) {
          const db = Math.min(tx, ty, nTilesX - 1 - tx, nTilesY - 1 - ty);
          const lim = 32 + 160 * Math.min(1, Math.max(0, (db - 2) / 8)); // ramp 32 -> 192 over rings 2..10
          const o = (ty * nTilesX + tx) * 2;
          flowFloat[o] = Math.min(medFx + lim, Math.max(medFx - lim, flowFloat[o]));
          flowFloat[o + 1] = Math.min(medFy + lim, Math.max(medFy - lim, flowFloat[o + 1]));
        }
      }
      // Chain posterior (pre-mesh-blend, like probLK): velocity from the
      // neighbor actually used (reference included — first hop's velocity
      // is the full ref→frame motion, which seeds the extrapolation).
      // With affineFirst the stored posterior is the INNOVATION
      // (flow - A_f) and the velocity is the innovation's per-step
      // velocity, so the next hop predicts A_next + predicted innovation
      // instead of extrapolating raw flow (which would re-spend the
      // affine's global motion as chain evidence).
      // Validity of THIS frame's tiles (computeTileValidity; evaluation
      // flow selected below). Stored with the posterior; invalid tiles
      // contribute no velocity to the next prediction.
      // Validity evaluation flow: chosen flow by default; with
      // validAtAffine, the pure affine A_f (plain mode: the cleaned
      // prior grid, else the constant median-flow grid) — chosen-flow
      // validity passes exactly the right-edge garbage tiles whose
      // in-bounds picks fold, since their true (affine) match is OOB.
      let validMask;
      {
        const vGeom = {
          tileLevelPx: tileSizeArray[0], cumDownscale: downscale0, padX, padY, frameW: W, frameH: H,
          minAreaFrac: tpValidMinAreaFrac,
        };
        if (tpValidAtAffine && affineGridF) {
          validMask = computeTileValidity(affineGridF, nTilesX, nTilesY, vGeom);
        } else if (tpValidAtAffine && priorGridForOverwrite) {
          validMask = computeTileValidity(priorGridForOverwrite, nTilesX, nTilesY, vGeom);
        } else if (tpValidAtAffine) {
          const medOfC = (c) => {
            const vals = new Float32Array(nTilesX * nTilesY);
            for (let i = 0; i < vals.length; i++) vals[i] = flowFloat[i * 2 + c];
            vals.sort();
            return vals[vals.length >> 1];
          };
          const medGrid = new Float32Array(flowFloat.length);
          const mmx = medOfC(0), mmy = medOfC(1);
          for (let i = 0; i < nTilesX * nTilesY; i++) { medGrid[i * 2] = mmx; medGrid[i * 2 + 1] = mmy; }
          validMask = computeTileValidity(medGrid, nTilesX, nTilesY, vGeom);
        } else {
          validMask = computeTileValidity(flowFloat, nTilesX, nTilesY, vGeom);
        }
      }
      // validOverwrite: invalid tiles' returned flow <- re-init prior
      // (this frame's cleaned prior grid; else the affine grid; else the
      // valid-tile median flow). Applied HERE — after the clamp, before
      // velocity/innovation computation (so chain inputs inherit the
      // overwritten flow; velocities at invalid tiles are zeroed below
      // regardless) and before the mesh blend (mesh seed still wins on
      // the returned grid inside a mask, chain posterior stays the
      // overwritten flow — the same pre-mesh store convention as before).
      // The mask itself was computed from the pre-overwrite flow.
      if (tpValidOverwrite) {
        // Pure-affine overwrite: A_f alone (no predicted innovation —
        // the innovation part is exactly what creeps); plain mode (no
        // affine grid) falls through to the valid-median below either way.
        const owGrid = tpOverwritePureAffine
          ? (affineGridF ?? null)
          : (priorGridForOverwrite ?? affineGridF ?? null);
        const owMed = owGrid ? null : validComponentMedians(flowFloat, validMask);
        for (let i = 0; i < nTilesX * nTilesY; i++) {
          if (validMask[i]) continue;
          const o = i * 2;
          flowFloat[o] = owGrid ? owGrid[o] : owMed[0];
          flowFloat[o + 1] = owGrid ? owGrid[o + 1] : owMed[1];
        }
        // Stage-slider invariant (last captured stage == final grid):
        // patch the last stage's invalid texels to the overwritten flow.
        if (captureStages) {
          const lastStage = lkStageObjs?.at(-1) ?? pyramidStages?.at(-1) ?? null;
          if (lastStage) {
            const isInt = lastStage.texels instanceof Int32Array;
            for (let i = 0; i < nTilesX * nTilesY; i++) {
              if (validMask[i]) continue;
              const o = i * 2;
              lastStage.texels[o] = isInt ? Math.round(flowFloat[o]) : flowFloat[o];
              lastStage.texels[o + 1] = isInt ? Math.round(flowFloat[o + 1]) : flowFloat[o + 1];
            }
          }
        }
      }
      let velocity = null;
      if (nb) {
        velocity = new Float32Array(flowFloat.length);
        const inv = 1 / (gap * dir);
        for (let i = 0; i < flowFloat.length; i++) velocity[i] = validMask[i >> 1] ? (flowFloat[i] - nb.flow[i]) * inv : 0;
      }
      // Innovation posterior alongside the total flow (affineFirst mode
      // only): a frame whose affine fit was rejected (affineGridF null)
      // takes the plain path above but still records its innovation
      // against a zero affine, so an affine successor predicts from a
      // consistent innovation definition whichever form the neighbor took.
      let innov = null, innovVelocity = null;
      if (tpAffineGrids) {
        innov = new Float32Array(flowFloat.length);
        for (let i = 0; i < innov.length; i++) innov[i] = flowFloat[i] - (affineGridF ? affineGridF[i] : 0);
        if (nb) {
          const nbInnov = nb.innov ?? nb.flow;
          innovVelocity = new Float32Array(flowFloat.length);
          const inv = 1 / (gap * dir);
          for (let i = 0; i < flowFloat.length; i++) innovVelocity[i] = validMask[i >> 1] ? (innov[i] - nbInnov[i]) * inv : 0;
        }
      }
      tpChainState.set(tIdx[f], { flow: Float32Array.from(flowFloat), velocity, innov, innovVelocity, frameIdx: f, valid: validMask, isRef: false });
      if (captureStages) refineStages = [...(pyramidStages ?? []), ...(lkStageObjs ?? [])];
      // Mesh override: inside the mask the prealigned (mesh) seed wins over
      // the chain result — blend toward the supplied grid when there is one,
      // else toward this frame's own pyramid grid (pre-LK), mirroring srLK.
      const meshSeed = pre?.texels ?? pyramidTexInt;
      if (meshAlphaGrid?.length === nTilesX * nTilesY) blendFlowArrayTowardSeed(flowFloat, meshSeed, meshAlphaGrid, 1);
      rounded = floatGrids ? Float32Array.from(flowFloat) : Int32Array.from(flowFloat, (v) => Math.round(v));
    } else {
      const gnStages = captureStages ? [] : null;
      const floatTex = await refineGridSubpixel(gpu, texInt, {
        frame: comp, refL0: refPyramid[0], downscale: downscale0,
        tileSize0: tileSizeArray[0], nTilesX, nTilesY, padX, padY, huber,
        preparedPadded: compPadded, ...(gnStages ? { stagesOut: gnStages } : {}),
      });
      if (gnStages) {
        refineStages = gnStages.map((s, it) => ({ kind: 'gnRefine', iter: it + 1, w: s.w, h: s.h, texels: s.texels }));
      }
      compPadded?.buf.destroy();
      if (meshAlphaGrid?.length === nTilesX * nTilesY) blendFlowArrayTowardSeed(floatTex, texInt, meshAlphaGrid, 1);
      rounded = floatGrids ? Float32Array.from(floatTex) : Int32Array.from(floatTex, (v) => Math.round(v));
    }
    grids[f] = { texels: rounded, w: nTilesX, h: nTilesY, ...(refineStages ? { stages: refineStages } : {}) };
  }

  for (const p of refPyramid) p.buf.destroy();
  if (lkRef) { lkRef.refL0.buf.destroy(); lkRef.refGrad.buf.destroy(); lkRef.hess.buf.destroy(); }
  return grids;
}

/**
 * Fresh pyramid alignment with the dense edge prior active at every level
 * (the 'pyramid+edgePrior' aligner): returns prealigned-style integer grids
 * parallel to `frames` (entry 0 = null) — the edge map's frame fractions
 * must describe frames[0] (the operators' reference). Every merge operator
 * consumes these through its existing prealigned path.
 */
export async function computeEdgePriorGrids(gpu, frames, { tileSize, searchDistance, edgeMap, strength = 3, sigma = null, onProgress = null }) {
  if (!edgeMap) throw new Error("computeEdgePriorGrids: an edge map is required (options.edgeMap)");
  const mosaic = frames[0].mosaic ?? 2;
  const W = frames[0].width, H = frames[0].height;
  const setup = deriveAlignmentSetup(W, H, tileSize, searchDistance, mosaic);
  const { downscaleFactorArray, tileSizeArray, nLevels, padX, padY } = setup;
  const geom = alignmentGridGeometry(
    Math.floor((W + 2 * padX) / mosaic), Math.floor((H + 2 * padY) / mosaic),
    downscaleFactorArray, tileSizeArray);
  const { nTilesX, nTilesY } = geom;
  const meanBlack = (f) => Math.max(0, f.blackLevel.reduce((a, b) => a + b, 0) / f.blackLevel.length);
  const edgePrior = {
    edgeMap, strength,
    ...(sigma != null ? { sigma } : {}),
    frame: { frameW: W, frameH: H, padX, padY, downscale: downscaleFactorArray[0] },
  };
  const refPadded = await prepareFrame(gpu, frames[0], padX, padY);
  const refPyramid = buildPyramid(gpu, refPadded, downscaleFactorArray, meanBlack(frames[0]));
  refPadded.buf.destroy();
  const grids = new Array(frames.length).fill(null);
  for (let f = 1; f < frames.length; f++) {
    const compPadded = await prepareFrame(gpu, frames[f], padX, padY);
    const { alignment } = alignTextureEx(gpu, refPyramid, compPadded, {
      nLevels, downscaleFactorArray, tileSizeArray,
      compBlackMean: meanBlack(frames[f]), skipWarp: true, edgePrior,
    });
    const texels = new Int32Array(await gpu.readBack(alignment.buf, nTilesX * nTilesY * 8));
    alignment.buf.destroy();
    compPadded.buf.destroy();
    grids[f] = { texels, w: nTilesX, h: nTilesY };
    onProgress?.({ stage: 'edge-prior-align', frame: f, total: frames.length - 1 });
  }
  for (const p of refPyramid) p.buf.destroy();
  return grids;
}

// ---- affine-local seed field sampling --------------------------------------

// Sample the LKR seed field (global grid->affine fit + per-16px-block local
// residuals, solver convention) back onto the alignment grid in grid
// convention (d in level-0 px, warped(x) = comp(x + d)). The solver field
// maps comp -> ref (q = u + total(u)); sampling at a ref node x inverts it
// by fixed-point iteration (u <- x - total(u)), seeded with the node's own
// grid displacement. Returns Float32Array level-0 texels per comparison
// frame (entry 0 = null). This lets materialized/gather merges consume the
// affine-local seed as an ordinary grid field; at the nodes themselves it
// differs from the raw grid only where the local residual was clamped
// (±localSeedMax around the affine prediction).
export async function sampleAffineLocalGrids(gpu, frames, { tileSize, searchDistance, prealigned = null, localSeedMax: localSeedMaxOpt = null, onProgress = null }) {
  const mosaic = frames[0].mosaic ?? 2;
  const W = frames[0].width, H = frames[0].height;
  const setup = deriveAlignmentSetup(W, H, tileSize, searchDistance, mosaic);
  const { downscaleFactorArray, tileSizeArray, nLevels, padX, padY } = setup;
  const downscale0 = downscaleFactorArray[0];
  const geom = alignmentGridGeometry(
    Math.floor((W + 2 * padX) / mosaic), Math.floor((H + 2 * padY) / mosaic),
    downscaleFactorArray, tileSizeArray);
  const { nTilesX, nTilesY, halfTile } = geom;
  // seed helpers need PADDED SENSOR dims for node centers (see LKR)
  const geomForSeeds = { ...geom, paddedW: W + 2 * padX, paddedH: H + 2 * padY };
  const xtrans = downscale0 !== 2;
  const centersX = gridNodes(nTilesX, halfTile, geomForSeeds.paddedW, xtrans).centers;
  const centersY = gridNodes(nTilesY, halfTile, geomForSeeds.paddedH, xtrans).centers;
  const localSeedMax = Math.max(4, Math.min(searchDistance,
    Number.isFinite(localSeedMaxOpt) ? localSeedMaxOpt : 32));
  const meanBlack = (f) => Math.max(0, f.blackLevel.reduce((a, b) => a + b, 0) / f.blackLevel.length);

  // LKR solve-tile schedule (512 px tiles, 32 px overlap; seed-only sampling
  // uses the ~1 alignment like the plain solve)
  const tileEdge = Math.min(512, W, H) & ~1;
  const ov = Math.min(32, tileEdge >> 2) & ~1;
  const step = tileEdge - ov;
  const starts = (len) => {
    const v = [];
    if (len <= tileEdge) { v.push(0); return v; }
    for (let q = 0; q + tileEdge < len; q += step) v.push(q);
    v.push(len - tileEdge);
    return v;
  };
  const jobs = [];
  for (const gy of starts(H)) for (const gx of starts(W)) jobs.push({ gx, gy });
  const BLOCK = 16;
  const nblocks = Math.ceil(tileEdge / BLOCK);

  const refPadded = await prepareFrame(gpu, frames[0], padX, padY);
  const refPyramid = buildPyramid(gpu, refPadded, downscaleFactorArray, meanBlack(frames[0]));
  refPadded.buf.destroy();
  const huber = gridRefineHuber(frames[0]);

  const grids = new Array(frames.length).fill(null);
  for (let f = 1; f < frames.length; f++) {
    const comp = frames[f];
    const pre = prealigned ? prealigned[f] : null;
    let texInt = pre?.texels ?? null;
    let compPadded = null;
    if (!texInt) {
      compPadded = await prepareFrame(gpu, comp, padX, padY);
      const { alignment } = alignTextureEx(gpu, refPyramid, compPadded, {
        nLevels, downscaleFactorArray, tileSizeArray,
        compBlackMean: meanBlack(comp), skipWarp: true,
      });
      texInt = new Int32Array(await gpu.readBack(alignment.buf, nTilesX * nTilesY * 8));
      alignment.buf.destroy();
    }
    // LKR seed pipeline: GN-refine the grid first, then decompose it.
    const texFloat = await refineGridSubpixel(gpu, texInt, {
      frame: comp, refL0: refPyramid[0], downscale: downscale0,
      tileSize0: tileSizeArray[0], nTilesX, nTilesY, padX, padY, huber,
      preparedPadded: compPadded,
    });
    compPadded?.buf.destroy();
    const A = gridAffineSeed(texFloat, geomForSeeds, padX, padY);
    const dlocCache = new Map();
    const dlocForTile = (ji) => {
      if (!dlocCache.has(ji)) {
        const { gx, gy } = jobs[ji];
        dlocCache.set(ji, localFieldSeed(texFloat, A, geomForSeeds, {
          gx, gy, tileEdge, block: BLOCK, padX, padY, localSeedMax, nblocks,
        }));
      }
      return dlocCache.get(ji);
    };
    const totalAt = (ux, uy) => {
      // nearest tile center (Voronoi, mirroring lkrMotionAt)
      let ji = 0, best = Infinity;
      for (let j = 0; j < jobs.length; j++) {
        const dx = jobs[j].gx + tileEdge / 2 - ux, dy = jobs[j].gy + tileEdge / 2 - uy;
        const d = dx * dx + dy * dy;
        if (d < best) { best = d; ji = j; }
      }
      const { gx, gy } = jobs[ji];
      const ulx = ux - gx, uly = uy - gy;
      const bx = Math.min(nblocks - 1, Math.max(0, Math.floor(ulx / BLOCK)));
      const by = Math.min(nblocks - 1, Math.max(0, Math.floor(uly / BLOCK)));
      const dl = dlocForTile(ji);
      const o = (by * nblocks + bx) * 2;
      const tx = A[0] * gx + A[1] * gy + A[2] - gx;
      const ty = A[3] * gx + A[4] * gy + A[5] - gy;
      return [
        (A[0] - 1) * ulx + A[1] * uly + tx + dl[o],
        A[3] * ulx + (A[4] - 1) * uly + ty + dl[o + 1],
      ];
    };
    const out = new Float32Array(nTilesX * nTilesY * 2);
    for (let ny = 0; ny < nTilesY; ny++) {
      for (let nx = 0; nx < nTilesX; nx++) {
        const x = centersX[nx] - padX, y = centersY[ny] - padY;
        const gi = (ny * nTilesX + nx) * 2;
        let ux = x + texFloat[gi] * downscale0, uy = y + texFloat[gi + 1] * downscale0;
        for (let it = 0; it < 3; it++) {
          const [tx, ty] = totalAt(ux, uy);
          ux = x - tx; uy = y - ty;
        }
        out[gi] = (ux - x) / downscale0;
        out[gi + 1] = (uy - y) / downscale0;
      }
    }
    grids[f] = out;
    onProgress?.({ stage: 'affine-local', frame: f, total: frames.length - 1 });
  }
  for (const p of refPyramid) p.buf.destroy();
  return grids;
}

// ---- global affine alignment (one transform per frame) -------------------
//
// The 'pyramid+globalAffine' aligner: the pyramid grid search (or a
// supplied prealigned grid) provides a robust affine seed via
// gridAffineSeed, then estimateGlobalAffine (globalAffine.js) refines that
// ONE transform directly against guide-plane intensities with a
// coarse-to-fine robust Gauss-Newton solve. Unlike affineLocal there is
// no per-block local residual field: every grid node sampled from the
// result lies exactly on the single affine, so moving subjects and
// parallax are treated as outliers by the robust loss instead of being
// followed. That makes it the right model for rigid camera motion
// (tripod / distant scenes) and a clean baseline against the local
// aligners. Materialized merges consume it rounded to integer grids,
// weighted-average as a packed float warp, SR/LKR as a seed — the same
// adapters as affineLocal.

/**
 * Per-frame global affines (ref->comp, sensor px), parallel to `frames`
 * (entry 0 = null): [{affine, bias, rms, inlierFraction, samples} | null].
 * `prealigned` grids seed the fit when supplied; otherwise a fresh
 * pyramid search runs per comparison frame.
 */
export async function computeGlobalAffineTransforms(gpu, frames, {
  tileSize, searchDistance, prealigned = null, maxGuideDim = 1600, onProgress = null,
  seedMode = 'pyramid',
} = {}) {
  // seedMode 'pyramid' (default): the pyramid grid search (or prealigned
  // grid) seeds the affine fit. 'coarse': no pyramid search at all — an
  // exhaustive translation search on a tiny guide seeds the estimator,
  // which is what affine-seeded pyramid alignment needs (seeding the
  // affine from the deep pyramid would reintroduce exactly the coarse
  // levels it exists to avoid, and cannot handle shifts beyond the
  // pyramid's capture in the first place).
  const mosaic = frames[0].mosaic ?? 2;
  const W = frames[0].width, H = frames[0].height;
  const setup = deriveAlignmentSetup(W, H, tileSize, searchDistance, mosaic);
  const { downscaleFactorArray, tileSizeArray, nLevels, padX, padY } = setup;
  const geom = alignmentGridGeometry(
    Math.floor((W + 2 * padX) / mosaic), Math.floor((H + 2 * padY) / mosaic),
    downscaleFactorArray, tileSizeArray);
  const { nTilesX, nTilesY } = geom;
  const geomForSeeds = { ...geom, paddedW: W + 2 * padX, paddedH: H + 2 * padY };
  const meanBlack = (f) => Math.max(0, f.blackLevel.reduce((a, b) => a + b, 0) / f.blackLevel.length);

  const refPadded = await prepareFrame(gpu, frames[0], padX, padY);
  const refPyramid = buildPyramid(gpu, refPadded, downscaleFactorArray, meanBlack(frames[0]));
  refPadded.buf.destroy();

  // Guide level: the finest pyramid level whose plane fits maxGuideDim —
  // pooled enough for a fast CPU solve, fine enough that the affine is
  // constrained well below a sensor pixel.
  const cumDownscales = [];
  { let acc = 1; for (const ds of downscaleFactorArray) { acc *= ds; cumDownscales.push(acc); } }
  let guideLevel = refPyramid.length - 1;
  for (let i = 0; i < refPyramid.length; i++) {
    if (Math.max(refPyramid[i].w, refPyramid[i].h) <= maxGuideDim) { guideLevel = i; break; }
  }
  const cum = cumDownscales[guideLevel];
  const guidePlane = refPyramid[guideLevel];
  const white = frames[0].whiteLevel > 0 ? frames[0].whiteLevel : 65535;
  const norm = 1 / Math.max(1, white - meanBlack(frames[0]));
  const readGuide = async (plane) => {
    const raw = new Float32Array(await gpu.readBack(plane.buf, plane.w * plane.h * 4));
    const data = new Float32Array(raw.length);
    for (let i = 0; i < raw.length; i++) data[i] = raw[i] * norm;
    return { data, width: plane.w, height: plane.h };
  };
  const refGuide = await readGuide(guidePlane);

  // Guide-index <-> unpadded-sensor coordinate offsets: guide texel i
  // averages the padded-sensor block [i*cum, (i+1)*cum), whose center in
  // unpadded sensor px is cum*i + b with b = cum/2 - 0.5 - pad.
  const bx = cum / 2 - 0.5 - padX, by = cum / 2 - 0.5 - padY;
  const sensorToGuideAffine = (A) => [
    A[0], A[1], (A[0] * bx + A[1] * by + A[2] - bx) / cum,
    A[3], A[4], (A[3] * bx + A[4] * by + A[5] - by) / cum,
  ];
  const guideToSensorAffine = (G) => [
    G[0], G[1], cum * G[2] - G[0] * bx - G[1] * by + bx,
    G[3], G[4], cum * G[5] - G[3] * bx - G[4] * by + by,
  ];
  // Sample only the unpadded frame interior (padding is zeros), with a
  // small margin so guide texels straddling the frame edge stay out.
  const margin = cum;
  const validRect = {
    x0: (margin - bx) / cum, y0: (margin - by) / cum,
    x1: (W - margin - bx) / cum, y1: (H - margin - by) / cum,
  };

  const transforms = new Array(frames.length).fill(null);
  for (let f = 1; f < frames.length; f++) {
    const comp = frames[f];
    const pre = prealigned ? prealigned[f] : null;
    if (pre && (pre.w !== nTilesX || pre.h !== nTilesY)) {
      throw new Error(`global affine alignment: prealigned grid ${pre.w}×${pre.h} does not match the derived tile grid ${nTilesX}×${nTilesY}`);
    }
    const compPadded = await prepareFrame(gpu, comp, padX, padY);
    const compPyramid = buildPyramid(gpu, compPadded, downscaleFactorArray, meanBlack(comp));
    const compGuide = await readGuide(compPyramid[guideLevel]);
    let seed;
    if (seedMode === 'coarse' && !pre) {
      // Exhaustive translation on the guide (guide px -> sensor px),
      // then the robust affine refinement below absorbs rotation/scale.
      const coarse = estimateCoarseTranslation(refGuide, compGuide, {
        maxShiftFrac: 0.4,
      });
      seed = coarse
        ? [1, 0, coarse.dx * cum, 0, 1, coarse.dy * cum]
        : [...IDENTITY_AFFINE];
    } else {
      let texInt = pre?.texels ?? null;
      if (!texInt) {
        const { alignment } = alignTextureEx(gpu, refPyramid, compPadded, {
          nLevels, downscaleFactorArray, tileSizeArray,
          compBlackMean: meanBlack(comp), skipWarp: true, compPyramid,
        });
        texInt = new Int32Array(await gpu.readBack(alignment.buf, nTilesX * nTilesY * 8));
        alignment.buf.destroy();
      }
      // gridAffineSeed is comp->ref; the estimator works ref->comp.
      seed = invertAffine(gridAffineSeed(texInt, geomForSeeds, padX, padY))
        ?? [...IDENTITY_AFFINE];
    }
    for (const p of compPyramid) p.buf.destroy();
    compPadded.buf.destroy();

    let result;
    try {
      const est = estimateGlobalAffine(refGuide, compGuide, {
        initial: sensorToGuideAffine(seed),
        validRect,
        saturation: 0.999,
      });
      result = {
        affine: guideToSensorAffine(est.affine),
        bias: est.bias, rms: est.rms,
        inlierFraction: est.inlierFraction, samples: est.samples,
      };
      // Sanity gate: a fit that wandered far from the pyramid seed or
      // explains almost nothing is worse than the seed itself.
      const cornerDrift = Math.max(...[[0, 0], [W, 0], [0, H], [W, H]].map(([x, y]) => {
        const ax = result.affine[0] * x + result.affine[1] * y + result.affine[2];
        const ay = result.affine[3] * x + result.affine[4] * y + result.affine[5];
        const sx = seed[0] * x + seed[1] * y + seed[2];
        const sy = seed[3] * x + seed[4] * y + seed[5];
        return Math.hypot(ax - sx, ay - sy);
      }));
      const driftOk = seedMode === 'coarse' || cornerDrift <= Math.max(64, searchDistance);
      if (!driftOk || est.inlierFraction < 0.05) {
        console.warn(`global affine fit rejected for frame ${f} (drift ${cornerDrift.toFixed(1)}px, inliers ${est.inlierFraction.toFixed(3)}); using pyramid seed`);
        result = { affine: seed, bias: 0, rms: est.rms, inlierFraction: est.inlierFraction, samples: est.samples, seedFallback: true };
      }
    } catch (err) {
      console.warn(`global affine estimation failed for frame ${f} (using pyramid seed):`, err?.stack ?? err);
      result = { affine: seed, bias: 0, rms: Infinity, inlierFraction: 0, samples: 0, seedFallback: true };
    }
    transforms[f] = result;
    onProgress?.({ stage: 'global-affine-align', frame: f, total: frames.length - 1 });
  }
  for (const p of refPyramid) p.buf.destroy();
  return transforms;
}

/**
 * Sample each frame's global affine onto the alignment grid: Float32Array
 * level-0 texels per comparison frame (entry 0 = null), the same shape
 * sampleAffineLocalGrids returns.
 */
export async function sampleGlobalAffineGrids(gpu, frames, options) {
  const { tileSize, searchDistance } = options;
  const mosaic = frames[0].mosaic ?? 2;
  const W = frames[0].width, H = frames[0].height;
  const setup = deriveAlignmentSetup(W, H, tileSize, searchDistance, mosaic);
  const geom = alignmentGridGeometry(
    Math.floor((W + 2 * setup.padX) / mosaic), Math.floor((H + 2 * setup.padY) / mosaic),
    setup.downscaleFactorArray, setup.tileSizeArray);
  const xtrans = geom.downscale !== 2;
  const centersX = gridNodes(geom.nTilesX, geom.halfTile, W + 2 * setup.padX, xtrans).centers
    .map((c) => c - setup.padX);
  const centersY = gridNodes(geom.nTilesY, geom.halfTile, H + 2 * setup.padY, xtrans).centers
    .map((c) => c - setup.padY);
  const transforms = await computeGlobalAffineTransforms(gpu, frames, options);
  return transforms.map((t) => (t
    ? sampleAffineFlow(t.affine, centersX, centersY, geom.downscale)
    : null));
}

// ---- global affine alignment, batched GPU kernels ('pyramid+affineSeedGPU') --
//
// Same model and seeding as computeGlobalAffineTransforms (pyramid seed ->
// robust coarse-to-fine LM refine), but the per-iteration evaluate() runs in
// the ga_eval/ga_normal WGSL kernels over a CHUNK of frames at once: one
// lockstep LM round per chunk instead of a sequential CPU solve per frame.
// The 7x7 damped solve, LM accept/reject and level conversions stay on the
// host (identical formulas to estimateGlobalAffine); the robust scale comes
// from the kernels' sqrt-binned |r| histograms (approximate median) instead
// of a sort. Guide planes stay GPU-resident (packed side-by-side per chunk);
// per round the host reads back only two small buffers (histograms, normal-
// equation partials). Numerics differ slightly from the CPU estimator
// (f32 accumulation, binned median) — this is a separate aligner so the two
// can be A/B'd on real images; any GPU failure falls back to the CPU estimator.
const GA_GPU_CHUNK = 16;         // frames per batched lockstep fit
const GA_GPU_MAX_SAMPLES = 50000;
const GA_HIST_BINS = 512;
const GA_SAMPLES_PER_WG = 8192;
const GA_PARTIAL_FLOATS = 60;    // 49 H + 7 g + costSum/sumsq/inliers/valid

function gaDownsample2(plane) {
  const w = Math.floor(plane.width / 2), h = Math.floor(plane.height / 2);
  const data = new Float32Array(w * h);
  const src = plane.data, sw = plane.width;
  for (let y = 0; y < h; y++) {
    const r0 = (2 * y) * sw, r1 = (2 * y + 1) * sw;
    for (let x = 0; x < w; x++) {
      const i = 2 * x;
      data[y * w + x] = 0.25 * (src[r0 + i] + src[r0 + i + 1] + src[r1 + i] + src[r1 + i + 1]);
    }
  }
  return { data, width: w, height: h };
}

// Approximate upper median of |residuals| from ga_eval's sqrt-binned
// histogram (bin b covers sqrt(|r|) in [b/511, (b+1)/511)); linear
// interpolation inside the crossing bin. `valid` = total histogram count.
function gaMedianFromHist(hist, valid) {
  if (!valid) return 0;
  const k = valid >> 1;
  let cum = 0;
  for (let b = 0; b < GA_HIST_BINS; b++) {
    const c = hist[b];
    if (c && cum + c > k) {
      const frac = (k - cum) / c;
      const s = (b + frac) / (GA_HIST_BINS - 1);
      return s * s;
    }
    cum += c;
  }
  return 1;
}

/**
 * Per-frame global affines (ref->comp, sensor px) — GPU twin of
 * computeGlobalAffineTransforms with seedMode 'pyramid' (prealigned grids
 * seed when supplied, else a fresh pyramid search per frame). Same result
 * shape: [{affine, bias, rms, inlierFraction, samples} | null], entry 0 null.
 */
export async function computeGlobalAffineTransformsGPU(gpu, frames, {
  tileSize, searchDistance, prealigned = null, maxGuideDim = 1600, onProgress = null,
  maxSamples = GA_GPU_MAX_SAMPLES, seedMode = 'pyramid',
} = {}) {
  const mosaic = frames[0].mosaic ?? 2;
  const W = frames[0].width, H = frames[0].height;
  const setup = deriveAlignmentSetup(W, H, tileSize, searchDistance, mosaic);
  const { downscaleFactorArray, tileSizeArray, nLevels, padX, padY } = setup;
  const geom = alignmentGridGeometry(
    Math.floor((W + 2 * padX) / mosaic), Math.floor((H + 2 * padY) / mosaic),
    downscaleFactorArray, tileSizeArray);
  const { nTilesX, nTilesY } = geom;
  const geomForSeeds = { ...geom, paddedW: W + 2 * padX, paddedH: H + 2 * padY };
  const meanBlack = (f) => Math.max(0, f.blackLevel.reduce((a, b) => a + b, 0) / f.blackLevel.length);
  const saturation = 0.999;

  const refPadded = await prepareFrame(gpu, frames[0], padX, padY);
  const refPyramid = buildPyramid(gpu, refPadded, downscaleFactorArray, meanBlack(frames[0]));
  refPadded.buf.destroy();

  const cumDownscales = [];
  { let acc = 1; for (const ds of downscaleFactorArray) { acc *= ds; cumDownscales.push(acc); } }
  let guideLevel = refPyramid.length - 1;
  for (let i = 0; i < refPyramid.length; i++) {
    if (Math.max(refPyramid[i].w, refPyramid[i].h) <= maxGuideDim) { guideLevel = i; break; }
  }
  const cum = cumDownscales[guideLevel];
  const white = frames[0].whiteLevel > 0 ? frames[0].whiteLevel : 65535;
  const norm = 1 / Math.max(1, white - meanBlack(frames[0]));
  const readGuide = async (plane) => {
    const raw = new Float32Array(await gpu.readBack(plane.buf, plane.w * plane.h * 4));
    const data = new Float32Array(raw.length);
    for (let i = 0; i < raw.length; i++) data[i] = raw[i] * norm;
    return { data, width: plane.w, height: plane.h };
  };
  const refGuide = await readGuide(refPyramid[guideLevel]);
  const bx = cum / 2 - 0.5 - padX, by = cum / 2 - 0.5 - padY;
  const sensorToGuideAffine = (A) => [
    A[0], A[1], (A[0] * bx + A[1] * by + A[2] - bx) / cum,
    A[3], A[4], (A[3] * bx + A[4] * by + A[5] - by) / cum,
  ];
  const guideToSensorAffine = (G) => [
    G[0], G[1], cum * G[2] - G[0] * bx - G[1] * by + bx,
    G[3], G[4], cum * G[5] - G[3] * bx - G[4] * by + by,
  ];
  const margin = cum;
  const validRect = {
    x0: (margin - bx) / cum, y0: (margin - by) / cum,
    x1: (W - margin - bx) / cum, y1: (H - margin - by) / cum,
  };

  // Guide-space estimator levels, finest first (the CPU estimator's pyramid).
  const buildLevels = (guide) => {
    const levels = [guide];
    while (Math.min(levels.at(-1).width, levels.at(-1).height) > 128 && levels.length < 7) {
      levels.push(gaDownsample2(levels.at(-1)));
    }
    return levels;
  };
  const refLevels = buildLevels(refGuide);
  const levelDims = refLevels.map((lv) => ({ w: lv.width, h: lv.height }));

  // Centered/scaled LM parameterization conversions (mirror estimateGlobalAffine).
  const toParams = (A, bias, w, h, scale) => {
    const s = Math.max(w, h) / 2, cx = (w - 1) / 2, cy = (h - 1) / 2;
    return [s * A[0], s * A[1], A[0] * cx + A[1] * cy + A[2] / scale,
      s * A[3], s * A[4], A[3] * cx + A[4] * cy + A[5] / scale, bias];
  };
  const toAffine = (p, w, h, scale) => {
    const s = Math.max(w, h) / 2, cx = (w - 1) / 2, cy = (h - 1) / 2;
    const a = p[0] / s, b = p[1] / s, c = p[3] / s, d = p[4] / s;
    return [a, b, scale * (p[2] - a * cx - b * cy), c, d, scale * (p[5] - c * cx - d * cy)];
  };

  const transforms = new Array(frames.length).fill(null);
  try {
    for (let chunkStart = 1; chunkStart < frames.length; chunkStart += GA_GPU_CHUNK) {
      const chunkIdx = [];
      for (let f = chunkStart; f < Math.min(frames.length, chunkStart + GA_GPU_CHUNK); f++) chunkIdx.push(f);
      const nChunk = chunkIdx.length;

      // Guides + pyramid seeds for this chunk (the CPU version's per-frame
      // prep, one frame at a time; the fit below is what batches).
      const seedsSensor = [];
      const compLevels = []; // per chunk frame: level planes (finest first)
      for (const f of chunkIdx) {
        const comp = frames[f];
        const pre = prealigned ? prealigned[f] : null;
        if (pre && (pre.w !== nTilesX || pre.h !== nTilesY)) {
          throw new Error(`global affine (GPU): prealigned grid ${pre.w}×${pre.h} does not match the derived tile grid ${nTilesX}×${nTilesY}`);
        }
        const compPadded = await prepareFrame(gpu, comp, padX, padY);
        const compPyramid = buildPyramid(gpu, compPadded, downscaleFactorArray, meanBlack(comp));
        const compGuide = await readGuide(compPyramid[guideLevel]);
        let seed;
        if (seedMode === 'coarse' && !pre) {
          // Exhaustive translation on the guide (guide px -> sensor px),
          // exactly as the CPU estimator's coarse seed for affine-seeded
          // pyramid alignment (the GPU fit then absorbs rotation/scale).
          const coarse = estimateCoarseTranslation(refGuide, compGuide, { maxShiftFrac: 0.4 });
          seed = coarse
            ? [1, 0, coarse.dx * cum, 0, 1, coarse.dy * cum]
            : [...IDENTITY_AFFINE];
        } else if (pre) {
          seed = invertAffine(gridAffineSeed(pre.texels, geomForSeeds, padX, padY)) ?? [...IDENTITY_AFFINE];
        } else {
          const { alignment } = alignTextureEx(gpu, refPyramid, compPadded, {
            nLevels, downscaleFactorArray, tileSizeArray,
            compBlackMean: meanBlack(comp), skipWarp: true, compPyramid,
          });
          const texInt = new Int32Array(await gpu.readBack(alignment.buf, nTilesX * nTilesY * 8));
          alignment.buf.destroy();
          seed = invertAffine(gridAffineSeed(texInt, geomForSeeds, padX, padY)) ?? [...IDENTITY_AFFINE];
        }
        for (const p of compPyramid) p.buf.destroy();
        compPadded.buf.destroy();
        seedsSensor.push(seed);
        compLevels.push(buildLevels(compGuide));
      }

      // Packed comp level buffers (wide-image layout: frame f at x = f*w).
      const packedBufs = levelDims.map(({ w, h }, li) => {
        const packedW = w * nChunk;
        const data = new Float32Array(packedW * h);
        for (let ci = 0; ci < nChunk; ci++) {
          const lv = compLevels[ci][li].data;
          for (let y = 0; y < h; y++) {
            data.set(lv.subarray(y * w, y * w + w), y * packedW + ci * w);
          }
        }
        return gpu.storageFromData('ga-comp-guide', data);
      });

      const states = chunkIdx.map((f, ci) => ({
        f, seedSensor: seedsSensor[ci], A: sensorToGuideAffine(seedsSensor[ci]), bias: 0,
        failed: false, done: false, lambda: 1e-3, p: null, trialP: null, delta: null,
        sigma: 1e-6, k: 2.5e-6, curCost: Infinity, curStats: null, H: null, g: null,
      }));

      try {
        for (let li = refLevels.length - 1; li >= 0; li--) {
          const { w, h } = levelDims[li];
          const scale = 2 ** li;
          const packedW = w * nChunk;
          const refLv = refLevels[li];
          // Sample table for this level (shared by the chunk; mirror the CPU
          // estimator's rect/step/saturation filtering).
          const cx = (w - 1) / 2, cy = (h - 1) / 2, sMax = Math.max(w, h) / 2;
          const rect = {
            x0: Math.max(1, Math.ceil(validRect.x0 / scale)),
            y0: Math.max(1, Math.ceil(validRect.y0 / scale)),
            x1: Math.min(w - 1, Math.floor(validRect.x1 / scale)),
            y1: Math.min(h - 1, Math.floor(validRect.y1 / scale)),
          };
          const step = Math.max(1, Math.ceil(Math.sqrt(((rect.x1 - rect.x0) * (rect.y1 - rect.y0)) / maxSamples)));
          const sampleData = [];
          for (let y = rect.y0; y < rect.y1; y += step) {
            for (let x = rect.x0; x < rect.x1; x += step) {
              const refVal = refLv.data[y * w + x];
              if (refVal >= saturation) continue;
              sampleData.push((x - cx) / sMax, (y - cy) / sMax, refVal, 0);
            }
          }
          const nS = Math.round(sampleData.length / 4);
          const nWg = Math.max(1, Math.ceil(nS / GA_SAMPLES_PER_WG));
          const samplesBuf = gpu.storageFromData('ga-samples', new Float32Array(sampleData));
          const residualsBuf = gpu.zeros('ga-residuals', Math.max(16, nChunk * nS * 4));
          const compBuf = packedBufs[li];
          // (the ref plane itself is not bound: samples carry refVal)

          const writeParams = (getP) => {
            const arr = new Float32Array(nChunk * 8);
            states.forEach((st, ci) => {
              const p = getP(st) ?? st.p;
              for (let i = 0; i < 7; i++) arr[ci * 8 + i] = p[i];
            });
            return arr;
          };
          const uploadSmall = (label, arr) => gpu.storageFromData(label, arr);

          // ga_eval for the given per-frame params + active flags; returns
          // per-frame {valid, sigma, k} from the |r| histograms.
          const runEval = async (getP, flagsArr) => {
            const paramsBuf = uploadSmall('ga-params', writeParams(getP));
            const flagsBuf = uploadSmall('ga-flags', flagsArr);
            const histBuf = gpu.zeros('ga-hist', nChunk * GA_HIST_BINS * 4);
            gpu.dispatch('ga_eval',
              [{ buffer: compBuf }, { buffer: samplesBuf }, { buffer: paramsBuf }, { buffer: flagsBuf },
               { buffer: residualsBuf }, { buffer: histBuf },
               { buffer: packUniforms(['i32', 'i32', 'i32', 'u32', 'f32'], [packedW, w, h, nS, saturation]) }],
              [Math.max(1, Math.ceil(nS / 256)), nChunk, 1]);
            const hist = new Uint32Array(await gpu.readBack(histBuf, nChunk * GA_HIST_BINS * 4));
            paramsBuf.destroy(); flagsBuf.destroy(); histBuf.destroy();
            return states.map((_, ci) => {
              const hf = hist.subarray(ci * GA_HIST_BINS, (ci + 1) * GA_HIST_BINS);
              let valid = 0;
              for (let b = 0; b < GA_HIST_BINS; b++) valid += hf[b];
              const med = gaMedianFromHist(hf, valid);
              const sigma = Math.max(1.4826 * med, 1e-6);
              return { valid, sigma, k: 2.5 * sigma };
            });
          };

          // ga_normal (mode 1 = collect H/g, mode 0 = cost only) for the
          // flagged frames at their current sigma/k; returns per-frame
          // {H (49), g (7), stats} summed from the workgroup partials.
          const runNormal = async (mode, flagsArr) => {
            const paramsBuf = uploadSmall('ga-params', writeParams((st) => st.p));
            const sigBuf = uploadSmall('ga-sigmas', Float32Array.from(states.flatMap((st) => [st.sigma, st.k])));
            const flagsBuf = uploadSmall('ga-flags', flagsArr);
            const partBuf = gpu.zeros('ga-partials', nChunk * nWg * GA_PARTIAL_FLOATS * 4);
            gpu.dispatch('ga_normal',
              [{ buffer: compBuf }, { buffer: samplesBuf }, { buffer: residualsBuf }, { buffer: paramsBuf },
               { buffer: sigBuf }, { buffer: flagsBuf }, { buffer: partBuf },
               { buffer: packUniforms(['i32', 'i32', 'i32', 'u32', 'u32', 'u32', 'u32'],
                 [packedW, w, h, nS, GA_SAMPLES_PER_WG, mode, nWg]) }],
              [nWg, nChunk, 1]);
            const part = new Float32Array(await gpu.readBack(partBuf, nChunk * nWg * GA_PARTIAL_FLOATS * 4));
            paramsBuf.destroy(); sigBuf.destroy(); flagsBuf.destroy(); partBuf.destroy();
            return states.map((_, ci) => {
              const H49 = new Float64Array(49);
              const g7 = new Float64Array(7);
              let costSum = 0, sumsq = 0, inliers = 0, valid = 0;
              for (let wg = 0; wg < nWg; wg++) {
                const o = (ci * nWg + wg) * GA_PARTIAL_FLOATS;
                for (let i = 0; i < 49; i++) H49[i] += part[o + i];
                for (let i = 0; i < 7; i++) g7[i] += part[o + 49 + i];
                costSum += part[o + 56]; sumsq += part[o + 57];
                inliers += part[o + 58]; valid += part[o + 59];
              }
              return {
                H: H49, g: g7,
                stats: {
                  cost: valid ? costSum / valid : Infinity,
                  rms: valid ? Math.sqrt(sumsq / valid) : Infinity,
                  inlierFraction: valid ? inliers / valid : 0,
                  samples: valid,
                },
              };
            });
          };

          try {
            for (const st of states) {
              st.p = toParams(st.A, st.bias, w, h, scale);
              st.lambda = 1e-3;
              st.done = st.failed;
              st.curCost = Infinity;
              st.trialP = null;
            }
            if (states.some((st) => !st.done)) {
              // Initial collect: residuals + robust scale + H/g + stats.
              let flags = Float32Array.from(states.map((st) => (st.done ? 0 : 1)));
              let ev = await runEval((st) => st.p, flags);
              states.forEach((st, ci) => {
                if (st.done) return;
                if (ev[ci].valid < 32) {
                  st.failed = true; st.done = true;
                  console.warn(`global affine (GPU) estimation failed for frame ${st.f} (only ${ev[ci].valid} usable samples at level ${li}); using pyramid seed`);
                  return;
                }
                st.sigma = ev[ci].sigma; st.k = ev[ci].k;
              });
              flags = Float32Array.from(states.map((st) => (st.done ? 0 : 1)));
              if (flags.some((v) => v > 0)) {
                const nm = await runNormal(1, flags);
                states.forEach((st, ci) => {
                  if (st.done) return;
                  st.H = nm[ci].H; st.g = nm[ci].g;
                  st.curCost = nm[ci].stats.cost; st.curStats = nm[ci].stats;
                });
              }

              for (let iter = 0; iter < 40; iter++) {
                const active = states.filter((st) => !st.done);
                if (!active.length) break;
                // Host-side damped solves (with lambda retries on degenerate
                // geometry — no GPU work involved).
                for (const st of active) {
                  st.trialP = null;
                  for (let attempt = 0; attempt < 12; attempt++) {
                    const damped = Array.from({ length: 7 }, (_, i) =>
                      Array.from({ length: 7 }, (_, j) =>
                        st.H[i * 7 + j] + (i === j ? st.lambda * (st.H[i * 7 + i] || 1) : 0)));
                    const delta = solveLinear(damped, st.g.map((v) => -v));
                    if (!delta || !delta.every(Number.isFinite)) { st.lambda *= 10; continue; }
                    const next = st.p.map((v, i) => v + delta[i]);
                    const det = (next[0] * next[4] - next[1] * next[3]) / (sMax * sMax);
                    const frob2 = (next[0] ** 2 + next[1] ** 2 + next[3] ** 2 + next[4] ** 2) / (sMax * sMax);
                    if (!(det > 0.2 && det < 5) || frob2 > 10 * Math.max(det, 1e-9)) { st.lambda *= 10; continue; }
                    st.trialP = next; st.delta = delta;
                    break;
                  }
                  if (!st.trialP || st.lambda > 1e9) st.done = true;
                }
                const trialing = states.filter((st) => !st.done && st.trialP);
                if (!trialing.length) break;
                // Trial evaluations (cost only) for frames with a step.
                flags = Float32Array.from(states.map((st) => (st.trialP && !st.done ? 1 : 0)));
                const evT = await runEval((st) => st.trialP ?? st.p, flags);
                const trialIdx = new Set(trialing.map((st) => states.indexOf(st)));
                states.forEach((st, ci) => { if (trialIdx.has(ci)) { st.sigma = evT[ci].sigma; st.k = evT[ci].k; } });
                const nmT = await runNormal(0, flags);
                const needCollect = new Set();
                const needNormal = new Set();
                for (const st of trialing) {
                  const ci = states.indexOf(st);
                  const tStats = nmT[ci].stats;
                  if (tStats.samples >= 32 && tStats.cost < st.curCost) {
                    const stepPx = Math.hypot(st.delta[2], st.delta[5]);
                    st.p = st.trialP;
                    st.curCost = tStats.cost; st.curStats = tStats;
                    st.lambda = Math.max(st.lambda / 5, 1e-9);
                    if (stepPx < 1e-4 && Math.abs(st.delta[0]) / sMax < 1e-7 && Math.abs(st.delta[4]) / sMax < 1e-7) {
                      st.done = true;
                    } else {
                      needNormal.add(ci); // residuals buffer already holds the accepted trial
                    }
                  } else {
                    st.lambda *= 10;
                    if (st.lambda > 1e9) st.done = true;
                    else needCollect.add(ci);
                  }
                  st.trialP = null;
                }
                if (needCollect.size) {
                  const cf = Float32Array.from(states.map((_, ci) => (needCollect.has(ci) ? 1 : 0)));
                  const evC = await runEval((st) => st.p, cf);
                  for (const ci of needCollect) {
                    states[ci].sigma = evC[ci].sigma; states[ci].k = evC[ci].k;
                  }
                }
                const normalSet = new Set([...needNormal, ...needCollect]);
                if (normalSet.size) {
                  const nf = Float32Array.from(states.map((_, ci) => (normalSet.has(ci) ? 1 : 0)));
                  const nm = await runNormal(1, nf);
                  for (const ci of normalSet) {
                    states[ci].H = nm[ci].H; states[ci].g = nm[ci].g;
                  }
                }
              }
            }
            for (const st of states) {
              if (st.failed) continue;
              st.A = toAffine(st.p, w, h, scale);
              st.bias = st.p[6];
            }
          } finally {
            samplesBuf.destroy();
            residualsBuf.destroy();
          }
        }
      } finally {
        for (const b of packedBufs) b.destroy();
      }

      for (const st of states) {
        const f = st.f;
        if (st.failed || !st.curStats) {
          transforms[f] = { affine: st.seedSensor, bias: 0, rms: Infinity, inlierFraction: 0, samples: 0, seedFallback: true };
          continue;
        }
        let result = {
          affine: guideToSensorAffine(st.A),
          bias: st.bias, rms: st.curStats.rms,
          inlierFraction: st.curStats.inlierFraction, samples: st.curStats.samples,
        };
        const cornerDrift = Math.max(...[[0, 0], [W, 0], [0, H], [W, H]].map(([x, y]) => {
          const ax = result.affine[0] * x + result.affine[1] * y + result.affine[2];
          const ay = result.affine[3] * x + result.affine[4] * y + result.affine[5];
          const sx = st.seedSensor[0] * x + st.seedSensor[1] * y + st.seedSensor[2];
          const sy = st.seedSensor[3] * x + st.seedSensor[4] * y + st.seedSensor[5];
          return Math.hypot(ax - sx, ay - sy);
        }));
        const driftOk = seedMode === 'coarse' || cornerDrift <= Math.max(64, searchDistance);
        if (!driftOk || st.curStats.inlierFraction < 0.05) {
          console.warn(`global affine (GPU) fit rejected for frame ${f} (drift ${cornerDrift.toFixed(1)}px, inliers ${st.curStats.inlierFraction.toFixed(3)}); using pyramid seed`);
          result = { affine: st.seedSensor, bias: 0, rms: st.curStats.rms, inlierFraction: st.curStats.inlierFraction, samples: st.curStats.samples, seedFallback: true };
        }
        transforms[f] = result;
      }
      onProgress?.({ stage: 'global-affine-align', frame: chunkIdx.at(-1), total: frames.length - 1 });
    }
  } finally {
    for (const p of refPyramid) p.buf.destroy();
  }
  return transforms;
}


// ---- affine-seeded pyramid alignment --------------------------------------
//
// The 'pyramid+affineSeed' aligner: find the single global affine first
// (coarse exhaustive translation seed + robust Gauss-Newton refine, no
// pyramid search), then run the pyramid tile search SEEDED with the
// affine's displacement at each tile center, starting at a shallow level
// (affineSeedLevel) so searchDistance becomes residual capture on top of
// the affine. For rigid camera motion with minimal subject movement the
// residual is small, so a shallow search is both sufficient and more
// accurate: the deep coarse levels of the plain pyramid (huge tile
// footprints, candidates >100px apart, ~11x7 tiles per frame) are where
// it gets fooled into silly alignments finer levels cannot undo, and
// the affine prior makes that capture range unnecessary. Tiles still
// translate only (no per-tile rotation/shear) and comparisons stay
// pixel-to-pixel integer taps — within-tile affine mismatch is
// |(A-I)r| over the tile, subpixel for plausible handheld rotation at
// these tile sizes, and the merge warp's bilinear grid interpolation
// approximates the affine between nodes either way. Frames whose affine
// fit fails its gate fall back to the plain full-depth pyramid search.

/**
 * Integer level-0 alignment grids from affine-seeded pyramid search,
 * parallel to `frames` (entry 0 = null): [{texels, w, h} | null], the
 * same shape computeEdgePriorGrids returns, so every merge operator
 * consumes them through its prealigned path.
 */
export async function computeAffineSeededPyramidGrids(gpu, frames, {
  tileSize, searchDistance, onProgress = null, gpuAffine = false,
  edgePrior = null, slimSamEmb = null, ncc = false, captureStages = false,
} = {}) {
  const mosaic = frames[0].mosaic ?? 2;
  const W = frames[0].width, H = frames[0].height;
  const setup = deriveAlignmentSetup(W, H, tileSize, searchDistance, mosaic);
  const { downscaleFactorArray, tileSizeArray, nLevels, padX, padY } = setup;
  const geom = alignmentGridGeometry(
    Math.floor((W + 2 * padX) / mosaic), Math.floor((H + 2 * padY) / mosaic),
    downscaleFactorArray, tileSizeArray);
  const { nTilesX, nTilesY } = geom;
  const { level: seedLevel, cumDownscale: seedCum } = affineSeedLevel(setup, searchDistance);
  const seedTile = tileSizeArray[seedLevel];
  const meanBlack = (f) => Math.max(0, f.blackLevel.reduce((a, b) => a + b, 0) / f.blackLevel.length);

  // Two per-frame phases (affine fit, then seeded pyramid search): report
  // progress over both so frame/total stays monotonic for progress UIs.
  // gpuAffine swaps the CPU estimator for the batched GPU kernels (same
  // coarse seed + gate semantics; the seeded pyramid search is unchanged).
  const nComp = frames.length - 1;
  const affineOnProgress = onProgress ? (p) => onProgress({ ...p, total: 2 * nComp }) : null;
  let transforms;
  if (gpuAffine) {
    try {
      transforms = await computeGlobalAffineTransformsGPU(gpu, frames, {
        tileSize, searchDistance, seedMode: 'coarse', onProgress: affineOnProgress,
      });
    } catch (err) {
      console.warn('GPU global affine failed, falling back to the CPU estimator:', err?.stack ?? err);
      transforms = await computeGlobalAffineTransforms(gpu, frames, {
        tileSize, searchDistance, seedMode: 'coarse', onProgress: affineOnProgress,
      });
    }
  } else {
    transforms = await computeGlobalAffineTransforms(gpu, frames, {
      tileSize, searchDistance, seedMode: 'coarse', onProgress: affineOnProgress,
    });
  }

  const refPadded = await prepareFrame(gpu, frames[0], padX, padY);
  const refPyramid = buildPyramid(gpu, refPadded, downscaleFactorArray, meanBlack(frames[0]));
  refPadded.buf.destroy();
  const seedTilesX = Math.floor(refPyramid[seedLevel].w / (seedTile / 2)) - 1;
  const seedTilesY = Math.floor(refPyramid[seedLevel].h / (seedTile / 2)) - 1;

  const grids = new Array(frames.length).fill(null);
  for (let f = 1; f < frames.length; f++) {
    const compPadded = await prepareFrame(gpu, frames[f], padX, padY);
    const t = transforms[f];
    let seed = null;
    if (t && !t.seedFallback) {
      // Per-tile affine displacement at the seed level's tile centers,
      // rounded to seed-level px. Tile (tx,ty) center in level px is
      // ((tx+1)*tile/2, (ty+1)*tile/2); in unpadded sensor px that is
      // cum*center + cum/2 - 0.5 - pad (level texel i averages the padded
      // block [i*cum, (i+1)*cum)).
      const texels = new Int32Array(seedTilesX * seedTilesY * 2);
      for (let ty = 0; ty < seedTilesY; ty++) {
        const cy = seedCum * ((ty + 1) * seedTile / 2) + seedCum / 2 - 0.5 - padY;
        for (let tx = 0; tx < seedTilesX; tx++) {
          const cx = seedCum * ((tx + 1) * seedTile / 2) + seedCum / 2 - 0.5 - padX;
          const [qx, qy] = applyAffine(t.affine, cx, cy);
          const o = (ty * seedTilesX + tx) * 2;
          texels[o] = Math.round((qx - cx) / seedCum);
          texels[o + 1] = Math.round((qy - cy) / seedCum);
        }
      }
      seed = { texels, w: seedTilesX, h: seedTilesY, level: seedLevel };
    } else if (t) {
      console.warn(`affine-seeded pyramid: affine fit rejected for frame ${f}; falling back to plain pyramid search`);
    }
    const { alignment } = alignTextureEx(gpu, refPyramid, compPadded, {
      nLevels, downscaleFactorArray, tileSizeArray,
      compBlackMean: meanBlack(frames[f]), skipWarp: true, seed, ncc, captureStages,
      // Optional pyramid-stage extras (the 'pyramid+edgePrior' /
      // 'pyramid+slimsamEmb' aligners under a global-affine-first plan):
      // scoring at the searched levels (seedLevel down) is unchanged.
      ...(edgePrior ? { edgePrior } : {}),
      ...(slimSamEmb ? {
        slimSamEmb: { refField: slimSamEmb.fields[0], compField: slimSamEmb.fields[f], levels: slimSamEmb.levels },
        embeddingFrame: { frameW: W, frameH: H, padX, padY },
      } : {}),
    });
    let texels;
    let stages = null;
    if (captureStages) {
      // stage 0 = the global-affine seed grid itself (host-side texels,
      // retained verbatim — zero extra cost), then the pyramid levels
      const rb = await readbackAlignmentStages(gpu, alignment);
      texels = rb.texels;
      stages = [
        ...(seed ? [{ kind: 'affine', level: seedLevel, w: seed.w, h: seed.h, texels: seed.texels, unitCum: seedCum }] : []),
        ...rb.stages,
      ];
    } else {
      texels = new Int32Array(await gpu.readBack(alignment.buf, nTilesX * nTilesY * 8));
      alignment.buf.destroy();
    }
    compPadded.buf.destroy();
    grids[f] = {
      texels, w: nTilesX, h: nTilesY,
      ...(stages ? { stages, affine: (t && !t.seedFallback) ? t.affine : undefined } : {}),
    };
    onProgress?.({ stage: 'affine-seeded-align', frame: nComp + f, total: 2 * nComp });
  }
  for (const p of refPyramid) p.buf.destroy();
  return grids;
}
