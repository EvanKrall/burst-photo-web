// WebGPU port of Burst Photo's spatial-domain align+merge pipeline
// (burstphoto/merge/spatial.swift + burstphoto/align/align.swift).
//
// Scope (proof of concept, uniform-exposure bursts):
//  - Bayer (2x2) and Fujifilm X-Trans (6x6) CFA mosaics — the CFA repeat-cell width
//    (frames[0].mosaic, Swift's mosaic_pattern_width) scales the pyramid base, the
//    same-color blur stride, the robustness cells and the per-position black levels;
//    X-Trans warps go through warp_texture_xtrans's kernel (warp_xtrans)
//  - pyramid tile alignment (generic tile-difference kernel, no N=25 fast path,
//    includes the correct_upsampling_error boundary fix)
//  - no hot-pixel suppression
//  - robust merge in the spatial domain (color_difference + compute_merge_weight)
//  - no bracketed-exposure handling, no frequency-domain merge (see merge_frequency.js)
//
// frames: [{ width, height, mosaic, data: Uint16Array (CFA mosaic),
//            blackLevel: number[mosaic²], whiteLevel: number }] — all frames must share
//          dimensions. options: { tileSize: 8|16|32|64, searchDistance: 32|64|128,
//          noiseReduction: 0..23 }
//
// returns { width, height, pixels: Uint16Array, timings: {...} }

import { packUniforms } from './gpu.js';

const WORKGROUP = 8;

function groups(d1, d2, d3) {
  return [Math.ceil(d1 / WORKGROUP), Math.max(1, Math.ceil(d2 / WORKGROUP)), d3 || 1];
}

// Layer of the pyramid / intermediate plane: {buf, w, h}
export class Plane {
  constructor(buf, w, h) {
    this.buf = buf;
    this.w = w;
    this.h = h;
  }
  get size() {
    return this.w * this.h * 4;
  }
}

export { groups, WORKGROUP };

// Derivation of the pyramid/padding parameters shared verbatim by the merge pipeline
// (alignMergeSpatial), the frequency-domain merge and the alignment inspector
// (src/inspect.js) — all must use exactly the same alignment setup so the visualization
// shows what the merge would use. `mosaic` is the CFA repeat-cell width (2 Bayer,
// 6 X-Trans): the pyramid BASE is the frame downscaled by it (Swift's
// downscale_factor_array[0] = mosaic_pattern_width), so tile grids and warps are
// defined on that base.
// Returns { downscaleFactorArray, searchDistArray, tileSizeArray, nLevels, padX, padY }.
export function deriveAlignmentSetup(width, height, tileSize, searchDistance, mosaic = 2) {
  const minImageDim = Math.min(width, height);
  const downscaleFactorArray = [mosaic];
  const searchDistArray = [2];
  const tileSizeArray = [tileSize];
  let res = minImageDim / downscaleFactorArray[0];
  while (res > searchDistance) {
    downscaleFactorArray.push(2);
    searchDistArray.push(2);
    tileSizeArray.push(Math.max(tileSizeArray[tileSizeArray.length - 1] / 2, 8));
    res /= 2;
  }
  const nLevels = downscaleFactorArray.length;

  // padding so every pyramid level is a multiple of its tile size
  const tileFactor = tileSizeArray[nLevels - 1] * downscaleFactorArray.reduce((a, b) => a * b, 1);
  const padAlignX = Math.ceil(width / tileFactor);
  const padX = Math.trunc((padAlignX * tileFactor - width) / 2);
  const padAlignY = Math.ceil(height / tileFactor);
  const padY = Math.trunc((padAlignY * tileFactor - height) / 2);
  return { downscaleFactorArray, searchDistArray, tileSizeArray, nLevels, padX, padY };
}

export async function alignMergeSpatial(gpu, frames, options, onProgress) {
  const t0 = performance.now();
  const { device } = gpu;
  const nImages = frames.length;
  // CFA repeat-cell width: 2 (Bayer) or 6 (X-Trans). It is the pyramid base downscale
  // (Swift's mosaic_pattern_width), the same-color blur stride and the robustness-cell
  // size. Frames are accepted from decodeRaw (which sets `mosaic`) or synthesized by
  // tests (default 2).
  const mosaic = frames[0].mosaic ?? 2;

  const { width: W, height: H } = frames[0];
  const { tileSize, searchDistance, noiseReduction } = options;

  // ---- port of align_merge_spatial_domain parameter derivation -------------
  // robustness: 4 steps in noise_reduction => factor 2 in the robustness norm
  const robustnessRev = 0.5 * (36.0 - Math.round(noiseReduction));
  const robustness = 0.12 * Math.pow(1.3, robustnessRev) - 0.4529822;
  const blurKernelSize = 16; // binomial filter kernel for the merge stage

  const { downscaleFactorArray, searchDistArray, tileSizeArray, nLevels, padX, padY } =
    deriveAlignmentSetup(W, H, tileSize, searchDistance, mosaic);

  // ---- output accumulator ---------------------------------------------------
  const outPlane = new Plane(gpu.zeros('out-accumulator', W * H * 4), W, H);

  // ---- reference frame ------------------------------------------------------
  onProgress?.({ stage: 'prepare', frame: 0, total: nImages });
  const ref = frames[0]; // caller passes frames already ordered with ref first
  const refBlack4 = gpu.storageFromData('ref-black4', new Float32Array(ref.blackLevel)); // mosaic² per-position levels
  const refBlackMean = Math.max(0, ref.blackLevel.reduce((a, b) => a + b, 0) / ref.blackLevel.length);
  const refPadded = await prepareFrame(gpu, ref, padX, padY);
  const refCropped = crop(gpu, refPadded, padX, padY);

  // reference pyramid (port of build_pyramid; see note on buildPyramid below)
  const refPyramid = buildPyramid(gpu, refPadded, downscaleFactorArray, refBlackMean);

  // noise estimate: mean color difference between ref and ref_blurred
  const refBlurred = blurPlane(gpu, refCropped, blurKernelSize, mosaic);
  const noiseDiff = colorDifference(gpu, refCropped, refBlurred, mosaic);
  const noiseSd = await sumToScalar(gpu, noiseDiff) / (noiseDiff.w * noiseDiff.h);

  // ---- comparison frames ----------------------------------------------------
  // optional precomputed alignment grids (e.g. from an inspection session): entries
  // parallel to frames, {texels, w, h} or null; entry 0 (the reference) is null. The
  // texels are exactly what alignTextureEx produces, so the warp below yields
  // bit-identical results — only the pyramid search is skipped.
  const prealigned = options.prealigned ?? null;
  const tAlign = performance.now();
  const frameTimings = []; // per-frame wall-clock of the three sub-stages (GPU-drained)
  for (let f = 1; f < nImages; f++) {
    const tf0 = performance.now();
    const comp = frames[f];
    const compPadded = await prepareFrame(gpu, comp, padX, padY);
    await device.queue.onSubmittedWorkDone();
    const tPrepared = performance.now();

    let alignedPadded, preBuf = null;
    const pre = prealigned ? prealigned[f] : null;
    if (pre) {
      preBuf = gpu.storageFromData(`align-reuse-${f}`, pre.texels);
      alignedPadded = warpWithGrid(gpu, refPyramid, compPadded, new Plane(preBuf, pre.w, pre.h),
        { downscaleFactorArray, tileSizeArray });
    } else {
      alignedPadded = alignTexture(gpu, refPyramid, compPadded, {
        nLevels, downscaleFactorArray, tileSizeArray,
        compBlackMean: Math.max(0, comp.blackLevel.reduce((a, b) => a + b, 0) / comp.blackLevel.length),
      });
    }
    const aligned = crop(gpu, alignedPadded, padX, padY);
    await device.queue.onSubmittedWorkDone();
    const tAligned = performance.now();

    // robust spatial merge (port of robust_merge)
    const compBlurred = blurPlane(gpu, aligned, blurKernelSize, mosaic);
    const texDiff = colorDifference(gpu, refBlurred, compBlurred, mosaic);
    const weight = new Plane(gpu.zeros('merge-weight', texDiff.size), texDiff.w, texDiff.h);
    gpu.dispatch('compute_merge_weight',
      [{ buffer: texDiff.buf }, { buffer: weight.buf }, { buffer: packUniforms(['i32', 'i32', 'f32', 'f32'], [texDiff.w, texDiff.h, noiseSd, robustness]) }], groups(texDiff.w, texDiff.h));

    const weightUp = upsampleBilinear(gpu, weight, W, H);
    const merged = addWeighted(gpu, refCropped, aligned, weightUp);
    accumulate(gpu, outPlane, merged, nImages);

    // free per-frame intermediates
    for (const b of [compPadded.buf, alignedPadded.buf, aligned.buf,
                     compBlurred.buf, texDiff.buf, weight.buf, weightUp.buf, merged.buf]) {
      b.destroy();
    }
    if (preBuf) preBuf.destroy();

    // Wait for the GPU to actually finish frame f before starting frame f+1.
    // dispatch() only enqueues work, and a setTimeout(0) yield (~1-4 ms) is far
    // shorter than a vsync — so without this await the loop outruns both the
    // GPU and the compositor: all onProgress messages fire within a few tens
    // of ms, most updates coalesce away unpainted, and the bar freezes at an
    // early value for the entire multi-second GPU drain. Awaiting
    // onSubmittedWorkDone makes each message mean "frame f is done" and gives
    // the browser hundreds of ms of idle main thread to paint between updates.
    // Cost: the GPU idles a few ms per frame boundary — negligible here.
    await device.queue.onSubmittedWorkDone();
    const timings = {
      frame: f,
      reused: !!pre,
      prepareMs: tPrepared - tf0,       // upload + raw→linear-plane kernels, incl. GPU drain
      alignMs: tAligned - tPrepared,    // pyramid search (or grid warp on reuse) + crop
      mergeMs: performance.now() - tAligned, // blur, robust weights, accumulate
      totalMs: performance.now() - tf0,
    };
    frameTimings.push(timings);
    onProgress?.({ stage: pre ? 'warp+merge' : 'align+merge', frame: f, total: nImages, timings });
  }

  // add reference frame contribution — the last work unit, so report the
  // frame counter at its end value: caller-side frame/total progress then
  // lands on 1 instead of jumping back to the start of the stage
  onProgress?.({ stage: 'accumulate-ref', frame: nImages, total: nImages });
  accumulate(gpu, outPlane, refCropped, nImages);

  const tMerge = performance.now();

  // ---- finalize: float -> uint16 --------------------------------------------
  const whiteLevel = ref.whiteLevel > 0 ? ref.whiteLevel : 65535;
  const u16Plane = new Plane(gpu.zeros('out-u16', W * H * 4), W, H);
  gpu.dispatch('convert_to_u16',
    [{ buffer: outPlane.buf }, { buffer: refBlack4 }, { buffer: u16Plane.buf },
     { buffer: packUniforms(['i32', 'i32', 'i32', 'i32', 'i32'], [W, H, whiteLevel, 1, mosaic]) }], groups(W, H));

  const raw = await gpu.readBack(u16Plane.buf, W * H * 4);
  const u32 = new Uint32Array(raw);
  const pixels = new Uint16Array(W * H);
  for (let i = 0; i < pixels.length; i++) pixels[i] = u32[i];
  u16Plane.buf.destroy();
  outPlane.buf.destroy();

  const timings = {
    prepareMs: tAlign - t0,
    alignMergeMs: tMerge - tAlign,
    finalizeMs: performance.now() - tMerge,
    totalMs: performance.now() - t0,
    frames: frameTimings,
  };
  return { width: W, height: H, pixels, timings, noiseSd, robustness };
}

// ---------------------------------------------------------------------------
// stage helpers (also used by the alignment inspector — see src/inspect.js)

export async function prepareFrame(gpu, frame, padX, padY) {
  // prepare_bayer is a plain black-level-neutral copy + zero-pad — identical to Swift's
  // prepare_texture_bayer/_xtrans for uniform exposure without hot-pixel suppression,
  // so it is CFA-agnostic (the kernel name is historical)
  const { width: W, height: H } = frame;
  // pack two 16-bit samples per u32 (zero-copy view over the Uint16Array)
  const packed = new Uint32Array(frame.data.buffer, frame.data.byteOffset, Math.floor((W * H) / 2));
  const rawBuf = gpu.storageFromData('raw-in', packed);
  const out = new Plane(gpu.zeros(`prepared-${frame.name ?? ''}`, (W + 2 * padX) * (H + 2 * padY) * 4), W + 2 * padX, H + 2 * padY);
  gpu.dispatch('prepare_bayer',
    [{ buffer: rawBuf }, { buffer: out.buf },
     { buffer: packUniforms(['i32', 'i32', 'i32', 'i32'], [W, H, padX, padY]) }], groups(W, H));
  // rawBuf: queue.writeBuffer already ran; destroy after the work is enqueued is fine,
  // but keep it alive until submit — dispatch submits synchronously, so destroy now.
  rawBuf.destroy();
  return out;
}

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

export function blurPlane(gpu, plane, kernelSize, mosaicPatternWidth) {
  const tmp = new Plane(gpu.zeros('blur-tmp', plane.size), plane.w, plane.h);
  const out = new Plane(gpu.zeros('blur-out', plane.size), plane.w, plane.h);
  const mkParams = (size, dir) =>
    packUniforms(['i32', 'i32', 'i32', 'i32', 'i32', 'i32'], [plane.w, plane.h, size, kernelSize, mosaicPatternWidth, dir]);
  gpu.dispatch('blur', [{ buffer: plane.buf }, { buffer: tmp.buf }, { buffer: mkParams(plane.w, 0) }], groups(plane.w, plane.h));
  gpu.dispatch('blur', [{ buffer: tmp.buf }, { buffer: out.buf }, { buffer: mkParams(plane.h, 1) }], groups(plane.w, plane.h));
  tmp.buf.destroy();
  return out;
}

export function avgPool(gpu, plane, scale, blackLevel) {
  const outW = Math.floor(plane.w / scale);
  const outH = Math.floor(plane.h / scale);
  const out = new Plane(gpu.zeros('pool-out', outW * outH * 4), outW, outH);
  gpu.dispatch('avg_pool',
    [{ buffer: plane.buf }, { buffer: out.buf },
     { buffer: packUniforms(['i32', 'i32', 'i32', 'i32', 'f32'], [plane.w, outW, outH, scale, blackLevel]) }], groups(outW, outH));
  return out;
}

export function crop(gpu, plane, padX, padY) {
  const outW = plane.w - 2 * padX;
  const outH = plane.h - 2 * padY;
  const out = new Plane(gpu.zeros('crop-out', outW * outH * 4), outW, outH);
  gpu.dispatch('crop',
    [{ buffer: plane.buf }, { buffer: out.buf },
     { buffer: packUniforms(['i32', 'i32', 'i32', 'i32', 'i32'], [plane.w, outW, outH, padX, padY]) }], groups(outW, outH));
  return out;
}

// Asymmetric crop (out_w × out_h at offset (x0, y0)) — used by the frequency-domain
// merge for the per-iteration canvas crop and the mismatch-mean tile rectangle.
export function cropRectFn(gpu, plane, outW, outH, x0, y0) {
  const out = new Plane(gpu.zeros('crop-rect', outW * outH * 4), outW, outH);
  gpu.dispatch('crop_rect',
    [{ buffer: plane.buf }, { buffer: out.buf },
     { buffer: packUniforms(['i32', 'i32', 'i32', 'i32', 'i32'], [plane.w, outW, outH, x0, y0]) }], groups(outW, outH));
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
export function alignTextureEx(gpu, refPyramid, compPadded, { nLevels, downscaleFactorArray, tileSizeArray, compBlackMean, skipWarp = false }) {
  const compPyramid = buildPyramid(gpu, compPadded, downscaleFactorArray, compBlackMean);

  // 1x1 initial alignment (all zeros)
  let prevAlign = new Plane(gpu.zeros('align-0', 16), 1, 1);

  let tileDiff = null;
  for (let i = nLevels - 1; i >= 0; i--) {
    const tile = tileSizeArray[i];
    const scale = downscaleFactorArray[i];
    const refLayer = refPyramid[i];
    const compLayer = compPyramid[i];
    const nTilesX = Math.floor(refLayer.w / (tile / 2)) - 1;
    const nTilesY = Math.floor(refLayer.h / (tile / 2)) - 1;
    const nPos1d = 2 * 2 + 1; // search_dist is always 2 per level in the spatial pipeline
    const nPos2d = nPos1d * nPos1d;
    const downscale = i < nLevels - 1 ? downscaleFactorArray[i + 1] : 0;
    const useSsd = i !== 0 ? 1 : 0; // L2 on coarse levels, L1 on the finest level

    const prevUpRaw = upsampleNearest(gpu, prevAlign, nTilesX, nTilesY);

    // correct_upsampling_error: re-test each tile's upsampled vector against a neighbor's
    // (see the kernel comment) — rescues tiles stranded on the wrong side of a motion
    // boundary, where the true alignment lies outside compute_tile_differences' ±2 radius
    const prevUp = new Plane(gpu.zeros('align-corrected', nTilesX * nTilesY * 8), nTilesX, nTilesY);
    gpu.dispatch('correct_upsampling_error',
      [{ buffer: refLayer.buf }, { buffer: compLayer.buf }, { buffer: prevUpRaw.buf }, { buffer: prevUp.buf },
       { buffer: packUniforms(['i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'i32'],
         [compLayer.w, compLayer.h, nTilesX, nTilesY, tile, downscale, useSsd]) }], groups(nTilesX, nTilesY));
    prevUpRaw.buf.destroy();

    tileDiff = new Plane(gpu.zeros('tile-diff', nTilesX * nTilesY * nPos2d * 4), nTilesX * nPos2d, nTilesY);
    const ctdResources = [
      { buffer: refLayer.buf }, { buffer: compLayer.buf }, { buffer: prevUp.buf }, { buffer: tileDiff.buf },
      { buffer: packUniforms(['i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'i32'],
        [compLayer.w, compLayer.h, nTilesX, nTilesY, tile, 2, downscale, useSsd]) },
    ];
    if (tile <= 32) {
      // 25-candidate fast path (one workgroup per tile, shared union loads);
      // the generic kernel stays for larger tiles / other search distances
      gpu.dispatch('compute_tile_differences25', ctdResources, [nTilesX, nTilesY, 1]);
    } else {
      gpu.dispatch('compute_tile_differences', ctdResources,
        [Math.ceil(nTilesX / 8), Math.ceil(nTilesY / 8), nPos2d]);
    }

    const curAlign = new Plane(gpu.zeros('align-cur', nTilesX * nTilesY * 8), nTilesX, nTilesY);
    gpu.dispatch('find_best_tile_alignment',
      [{ buffer: tileDiff.buf }, { buffer: prevUp.buf }, { buffer: curAlign.buf },
       { buffer: packUniforms(['i32', 'i32', 'i32', 'i32', 'i32'], [nTilesX, nTilesY, nPos1d, 2, downscale]) }], groups(nTilesX, nTilesY));

    if (prevAlign !== curAlign) prevAlign.buf.destroy();
    prevAlign = curAlign;
    prevUp.buf.destroy();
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

  for (const p of compPyramid.slice(1)) p.buf.destroy();
  // level 0 of the comparison pyramid is dead after the search loop (the
  // warp reads the padded plane) — no caller ever consumes it, and waiting
  // for GC left a ~24 MB GPU buffer per comparison frame in flight
  compPyramid[0].buf.destroy();
  return {
    warped: out,
    alignment: {
      buf: prevAlign.buf,
      w: nTilesX,
      h: nTilesY,
      tileSize: tileSizeArray[0],
      downscale: downscaleFactorArray[0],
    },
  };
}

/**
 * Warp a padded comparison frame with an existing level-0 alignment grid (a Plane of
 * nTilesX×nTilesY vec2<i32> shifts — e.g. the freshly computed grid of alignTextureEx,
 * or a grid uploaded from an inspection session's retained texels). Shared by the
 * align+merge pipeline and the alignment-reuse path so the warp is defined in one place.
 */
export function warpWithGrid(gpu, refPyramid, compPadded, align, { downscaleFactorArray, tileSizeArray }) {
  return warpPlane(gpu, compPadded, align,
    alignmentGridGeometry(refPyramid[0].w, refPyramid[0].h, downscaleFactorArray, tileSizeArray));
}

/**
 * Tile geometry of the level-0 alignment grid for a padded frame: tiles of `tileSize`
 * level-0 px with 50% overlap (grid pitch = tileSize/2), tile (ix, iy) centered at
 * level-0 (ix+1, iy+1)*tileSize/2 (Bayer). `halfTile` is what the warp kernel receives —
 * Metal passes (downscale==2 ? 1 : downscale) * tile_size: for Bayer the grid PITCH in
 * sensor px (tile_size), for X-Trans the tile WIDTH in sensor px (downscale*tile_size,
 * named tile_width by the warp_xtrans kernel).
 */
export function alignmentGridGeometry(paddedW, paddedH, downscaleFactorArray, tileSizeArray) {
  const downscale = downscaleFactorArray[0];
  return {
    nTilesX: Math.floor(paddedW / (tileSizeArray[0] / 2)) - 1,
    nTilesY: Math.floor(paddedH / (tileSizeArray[0] / 2)) - 1,
    halfTile: (downscale === 2 ? 1 : downscale) * tileSizeArray[0],
    downscale,
    paddedW,   // whatever the caller passed — the LKR seed helpers require the
    paddedH,   // PADDED SENSOR dims (the warp's node centers live in sensor px)
  };
}

/** Warp with an explicit geometry (see alignmentGridGeometry) — used by the spatial
 *  pipeline and the frequency-domain merge (which warps on the alignment padding, then
 *  re-places the result into the per-iteration merge canvases). Bayer (downscale 2)
 *  uses the bilinear warp_bayer kernel; any other mosaic width (X-Trans 6) uses
 *  warp_xtrans — the same choice warp_texture() makes in Swift. */
export function warpPlane(gpu, compPadded, align, { halfTile, nTilesX, nTilesY, downscale }) {
  if (align.w !== nTilesX || align.h !== nTilesY) {
    throw new Error(`alignment grid ${align.w}×${align.h} does not match the derived tile grid ${nTilesX}×${nTilesY}`);
  }
  const out = new Plane(gpu.zeros('warped', compPadded.size), compPadded.w, compPadded.h);
  gpu.dispatch(downscale === 2 ? 'warp_bayer' : 'warp_xtrans',
    [{ buffer: compPadded.buf }, { buffer: out.buf }, { buffer: align.buf },
     { buffer: packUniforms(['i32', 'i32', 'i32', 'i32', 'i32', 'i32'],
       [compPadded.w, compPadded.h, halfTile, nTilesX, nTilesY, downscale]) }], groups(compPadded.w, compPadded.h));
  return out;
}

// Plain align_texture(): only the warped texture is needed; the alignment grid is discarded.
function alignTexture(gpu, refPyramid, compPadded, opts) {
  const result = alignTextureEx(gpu, refPyramid, compPadded, opts);
  result.alignment.buf.destroy();
  return result.warped;
}

export function colorDifference(gpu, plane1, plane2, mosaic) {
  const outW = Math.floor(plane1.w / mosaic);
  const outH = Math.floor(plane1.h / mosaic);
  const out = new Plane(gpu.zeros('color-diff', outW * outH * 4), outW, outH);
  gpu.dispatch('color_difference',
    [{ buffer: plane1.buf }, { buffer: plane2.buf }, { buffer: out.buf },
     { buffer: packUniforms(['i32', 'i32', 'i32'], [plane1.w, outH, mosaic]) }], groups(outW, outH));
  return out;
}

function upsampleBilinear(gpu, plane, outW, outH) {
  const out = new Plane(gpu.zeros('ups-bl', outW * outH * 4), outW, outH);
  gpu.dispatch('upsample_bilinear',
    [{ buffer: plane.buf }, { buffer: out.buf },
     { buffer: packUniforms(['i32', 'i32', 'i32', 'i32', 'f32', 'f32'],
       [plane.w, plane.h, outW, outH, outW / plane.w, outH / plane.h]) }], groups(outW, outH));
  return out;
}

function addWeighted(gpu, plane1, plane2, weight) {
  const out = new Plane(gpu.zeros('add-weighted', plane1.size), plane1.w, plane1.h);
  gpu.dispatch('add_texture_weighted',
    [{ buffer: plane1.buf }, { buffer: plane2.buf }, { buffer: weight.buf }, { buffer: out.buf },
     { buffer: packUniforms(['i32', 'i32'], [plane1.w, plane1.h]) }], groups(plane1.w, plane1.h));
  return out;
}

function accumulate(gpu, outPlane, plane, nImages) {
  gpu.dispatch('accumulate',
    [{ buffer: plane.buf }, { buffer: outPlane.buf },
     { buffer: packUniforms(['i32', 'i32', 'f32'], [plane.w, plane.h, nImages]) }], groups(plane.w, plane.h));
}

export async function sumToScalar(gpu, plane) {
  const n = plane.w * plane.h;
  const nPartials = Math.max(1, Math.ceil(n / 8192));
  const partials = new Plane(gpu.zeros('sum-partials', nPartials * 4), nPartials, 1);
  gpu.dispatch('sum_partials',
    [{ buffer: plane.buf }, { buffer: partials.buf }, { buffer: packUniforms(['u32'], [n]) }], [nPartials, 1, 1]);
  const scalar = new Plane(gpu.zeros('sum-final', 16), 1, 1);
  gpu.dispatch('sum_final',
    [{ buffer: partials.buf }, { buffer: scalar.buf }, { buffer: packUniforms(['u32'], [nPartials]) }], [1, 1, 1]);
  partials.buf.destroy();
  const data = await gpu.readBack(scalar.buf, 4);
  scalar.buf.destroy();
  return new Float32Array(data)[0];
}
