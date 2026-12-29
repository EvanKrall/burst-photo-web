// Alignment inspection: aligns every comparison frame of a burst against the reference frame
// and exposes the alignment field and per-frame textures for visualization, without merging.
// Port of the Swift visualize branch's inspect/inspect.swift + viz/visualize.swift
// (GPU-side halves), on top of the existing WebGPU merge pipeline.
//
// Data layout notes:
// - The alignment result of each frame is an Int32Array [dx0, dy0, dx1, dy1, ...] with one
//   (dx, dy) texel per tile, storing the tile shift in *pyramid level-0 pixels* (level 0 =
//   image downscaled by the mosaic pattern width). Multiply by `downscale` (2 for Bayer) to
//   get sensor-pixel shifts.
// - Only small artifacts (alignment texels, stats) are retained for every frame. The
//   full-resolution reference plane is retained on the GPU; warped candidate and difference
//   planes are re-rendered on demand from the raw frames (which stay in CPU memory anyway).

import {
  prepareFrame, buildPyramid, crop, alignTextureEx, avgPool, sumToScalar,
  Plane, groups, deriveAlignmentSetup,
  alignmentGridGeometry, warpPlane,
} from './pipeline.js';
import { packUniforms } from './gpu.js';
import {
  TILE_MERGE, ITERATION_SHIFTS, deriveFrequencySetup,
  placeF32, convertToRGBA,
} from './merge_frequency.js';
import { ROBUSTNESS as SR_ROBUSTNESS, buildSrReferenceDiagnostics, srMergeDispatch, srGuideBlock, SR_AREA_MIN, SR_AREA_MAX, srHfPlane, srHfBoxPlane, srHfParamsOf } from './merge_superres.js';
import { buildLKGradHess, intGridPlaneToFloatFlow, refineFlowLK, computeRoundedRefinedGrids, computeAffineSeededPyramidGrids, readbackAlignmentStages } from './burst/align.js';
import {
  buildSpatialRefState, computeSpatialWeight, buildFrequencyMaskState,
  computeFrequencyMismatch, frequencyMismatchWeight, buildSrMaskRefState, computeSrTrust, srRobustTFromNR,
} from './burst/trust.js';
import {
  alignmentStats, alignmentRoughness, alignmentVariationInRoi, alignmentVariationInMask, diffScoreInMask, normalizeRoi,
  subjectMedoidShiftInRoi, subjectMedoidShiftInMask, subjectSampleFractions, medoidShift, maskAt,
  brightnessMatchValues, robustBrightnessMatchValues, medianOfSorted,
  downsampleValues, grayBitmapFromValues, rgbaFromPackedU32, downsampleU16, downsampleRGBA, downsampleRGBAWindow, warpRgbaWindow,
  renderLkrMotionField, renderLkrWeights, lkrMotionAt as lkrMotionAtWrap,
  srDiagRGBBitmap, srFlowBitmap, srFlowWhite,
} from './viz.js';
import { developBayer, cropBayerFrame } from './raw.js';
import { applyRobustnessToWeights } from './robustness.js';
import {
  SEG_PRIOR_CAP_FRAC, gridGeomFrom, subjectCoverageGrid, priorAlphaGrid,
  fitMotionModel, evalMotionModel, localMedianPrediction, relaxRegion,
  tileEdgeWeights, tileCenterFractions, edgeMapData, sampleGridBilinear,
} from './segment_prior.js';
import {
  fractionToL0, sampleGridShift, meshAlphaGrid, applyMeshWarpTexels, roundTexels,
} from './mesh_warp.js';

const WORKGROUP = 8;

// Mirror of main.js's constrained-device heuristic (iPhone/iPad/iPod UA, or
// Macintosh UA with touch points — iPadOS desktop mode): those tabs cannot
// hold a deep full-res develop cache or neighbour prefetches.
function isConstrainedBrowser() {
  const ua = typeof navigator !== 'undefined' ? (navigator.userAgent ?? '') : '';
  return /iPhone|iPad|iPod/.test(ua) || (ua.includes('Macintosh') && (navigator.maxTouchPoints ?? 0) > 1);
}

// Cap on the visible-region window (in output px) the super-res diagnostics views
// recompute at FULL resolution: the merge's per-frame gather is re-run for exactly
// the visible band and read back at output resolution (num+den = 32 B per output
// px per frame) — past this area the views fall back to the ÷D overview planes
// collected by the merge (the user zooms in to inspect per-pixel weight structure,
// which the overview planes average away).
const SR_DIAG_HIRES_MAX_PX = 4_000_000;

// Segment-aware manual alignment refinement (inspector refinement panel):
// the click seeds a data-driven flow on the clicked tile, then the CURRENT
// SUBJECT (mask or box — set independently via Mask subject / dragging a box)
// is re-solved coherently: per-tile level-0 cost surfaces around the current
// flow and both segment-mode predictions, scored host-side with the bimodal
// segmentation prior (src/segment_prior.js) in ICM relaxation sweeps. Defaults
// mirror the inspector sliders; radii are in pyramid level-0 px, like the grids.
export const SEG_REFINE_DEFAULTS = { strength: 1, radius: 3, band: 1, sigma: 1 };
// Auto-seed (multi-hypothesis) parameters: strong core tiles are seed-searched
// over ±AUTO_SEED_RADIUS level-0 px and their winning flows voted into motion
// modes; hypotheses are scored by summed best data cost over core tiles.
export const AUTO_SEED_RADIUS = 8;
export const AUTO_SEED_SAMPLES = 64;
export const AUTO_SEED_SCORE_TILES = 256;

const blackLevelMean = (f) => Math.max(0, f.blackLevel.reduce((a, b) => a + b, 0) / f.blackLevel.length);

// Reference trial: a challenger must beat the baseline (center) candidate's
// field roughness by BOTH margins to displace it — 10% relative AND 0.02
// level-0 px absolute. The absolute floor keeps near-perfect fields (both
// candidates ≈ 0, e.g. synthetic/sharp bursts) on the center frame instead
// of switching on rounding noise; the baseline is Burst Photo's default and
// minimizes max pose drift, so ties go to it.
export const REF_TRIAL_REL_MARGIN = 0.10;
export const REF_TRIAL_ABS_MARGIN = 0.02;
export const REF_TRIAL_MIN_BASELINE = 0.02;

/**
 * Probe frames for a reference trial: up to `count` non-candidate frames
 * spread over the burst (first / center / last, then quarter points, then
 * sequentially) — the candidate pyramids are judged on the SAME probes, so
 * the comparison is paired. Deterministic.
 */
export function pickTrialProbes(nFrames, candidateIdxs, count = 3) {
  const cand = new Set(candidateIdxs);
  const probes = [];
  const wish = [0, Math.floor(nFrames / 2), nFrames - 1,
    Math.floor(nFrames / 4), Math.ceil((3 * nFrames) / 4), 1, nFrames - 2];
  for (const i of wish) {
    if (probes.length >= count) break;
    if (i >= 0 && i < nFrames && !cand.has(i) && !probes.includes(i)) probes.push(i);
  }
  for (let i = 0; i < nFrames && probes.length < count; i++) {
    if (!cand.has(i) && !probes.includes(i)) probes.push(i);
  }
  return probes;
}

/**
 * Host-side scoring of one aligned pair of the bbox-align trial: per-tile
 * mean |ref − comp(+grid shift)| over the level-0 planes (mosaic-cell means,
 * black-subtracted) for every tile whose window lies fully inside the guarded
 * interior window `win` (level-0 px, padded-plane coords; out-of-plane shifted
 * reads are skipped), then the TRIMMED MEAN over tiles (lowest 75%). The trim
 * matters: a few tiles whose ±2 level-0 search window missed the true shift
 * (padding-adjacent grid nodes, upsampling-correction pulls) misalign hugely
 * and would swamp a plain mean, while the systematic signals a good reference
 * minimizes — blur mismatch, sub-pixel residual, parallax strain — raise MOST
 * tiles a little and survive the trim. Returns { score, median, tiles }, or
 * null when no tile qualifies (degenerate window).
 */
export function bboxTrialPairScore(refL0, compL0, lw0, lh0, texels, gw, gh, tileL0, win) {
  const half = Math.max(1, Math.floor(tileL0 / 2));
  const costs = [];
  for (let ty = 0; ty < gh; ty++) {
    const oy = ty * half;
    if (oy < win.y0 || oy + tileL0 > win.y1) continue;
    for (let tx = 0; tx < gw; tx++) {
      const ox = tx * half;
      if (ox < win.x0 || ox + tileL0 > win.x1) continue;
      const k = (ty * gw + tx) * 2;
      const dx = texels[k], dy = texels[k + 1];
      let s = 0, n = 0;
      for (let yy = 0; yy < tileL0; yy++) {
        const sy = oy + yy + dy;
        if (sy < 0 || sy >= lh0) continue;
        const ry = (oy + yy) * lw0 + ox;
        const cy = sy * lw0;
        for (let xx = 0; xx < tileL0; xx++) {
          const cx = ox + xx + dx;
          if (cx < 0 || cx >= lw0) continue;
          s += Math.abs(refL0[ry + xx] - compL0[cy + cx]);
          n++;
        }
      }
      if (n > 0) costs.push(s / n);
    }
  }
  if (!costs.length) return null;
  costs.sort((a, b) => a - b);
  const keep = Math.max(1, Math.floor(costs.length * 0.75));
  let s = 0;
  for (let i = 0; i < keep; i++) s += costs[i];
  return { score: s / keep, median: costs[costs.length >> 1], tiles: costs.length };
}

/**
 * Sensor-px crop rect for the bbox-align reference trial (the "Best
 * alignment" reference mode): expand the subject-ROI fractions OUTWARD to
 * level-0 tile boundaries, so the crop's own tile grid (tiles of
 * `tileSizeL0` level-0 px at pitch tileSizeL0/2 — tile ix covers
 * [ix·half, ix·half + tileSizeL0)) tiles the subject rect exactly and every
 * trial pair aligns the same pixels. All frames of a burst share
 * dimensions, so one rect serves every crop. Returns null when the rect
 * covers no tile at all (a degenerate subject bbox).
 */
export function bboxAlignTrialRect(roi, frameW, frameH, mosaic, tileSizeL0) {
  const half = Math.max(1, Math.floor(tileSizeL0 / 2));
  const lw = Math.floor(frameW / mosaic), lh = Math.floor(frameH / mosaic);
  const clampi = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
  const bx0 = clampi(Math.floor(roi.x0 * lw), 0, lw);
  const bx1 = clampi(Math.ceil(roi.x1 * lw), 0, lw);
  const by0 = clampi(Math.floor(roi.y0 * lh), 0, lh);
  const by1 = clampi(Math.ceil(roi.y1 * lh), 0, lh);
  const nT = (len) => Math.floor(len / half); // tile count of the level-0 axis
  const tx0 = clampi(Math.floor(bx0 / half), 0, nT(lw));
  const ty0 = clampi(Math.floor(by0 / half), 0, nT(lh));
  const tx1 = clampi(Math.ceil(bx1 / half), tx0 + 1, nT(lw));
  const ty1 = clampi(Math.ceil(by1 / half), ty0 + 1, nT(lh));
  if (tx1 - tx0 < 1 || ty1 - ty0 < 1) return null;
  return {
    x0: tx0 * half * mosaic, y0: ty0 * half * mosaic,
    x1: tx1 * half * mosaic, y1: ty1 * half * mosaic,
  };
}

/**
 * Align every frame of the burst against the reference frame (identical setup to
 * alignMergeSpatial, so the visualization shows exactly the alignment the merge would use)
 * and return an InspectionSession. No merging is performed.
 *
 * frames: [{ name, width, height, data: Uint16Array, blackLevel: number[4], ... }] in capture order.
 * options: { tileSize, searchDistance, refIdx?, refCandidates?, roi?,
 *            refAlignTrial?, edgePrior?, edgePriorProvider?,
 *            slimSamEmb?, slimSamEmbProvider? } — an
 * explicit refIdx wins (user designation / tests). Otherwise refCandidates
 * (baseline first, typically [center, sharpest...]) are confirmed by a trial
 * alignment: each candidate aligns the same few probe frames, scored by
 * alignment-field roughness (median + p90 per-tile deviation from the
 * neighbor median — the ±1 texel flips a blurry target induces), and a
 * challenger must beat the baseline by both margins (REF_TRIAL_*) to displace
 * it; the winner's probe grids are reused in the full pass below. With roi
 * ({x0,y0,x1,y1} fractions — the subject/AF area) the trial instead scores
 * alignment-field variation inside that rect (focus is depth-dependent: the
 * frame sharpest on the subject need not be sharpest globally, and in a
 * small rect the matcher usually locks — the discriminating signal there is
 * field variation from subject motion, not ±1 texel flips). No candidates →
 * burst center.
 * refAlignTrial ({ roi: {x0,y0,x1,y1} fractions }) replaces the probe trial
 * with the bbox-align trial: every frame is a reference candidate, all frames
 * are cropped to the subject bbox (expanded outward to level-0 tile
 * boundaries), each candidate's crop is pyramid-aligned against every other
 * frame's crop, and the candidate with the LOWEST TOTAL post-alignment
 * residual (∑ align(candidate, frameᵢ) over all comparison frames — no
 * margins, no probe subset) becomes the reference.
 * onProgress: ({ stage, frame, total }) => void; trial events use stages
 * 'ref-trial' (per probe) and 'ref-trial-done' (per candidate, with score).
 * The returned session carries `refSelection` describing the trial (or null).
 */
export async function performInspection(gpu, frames, options, onProgress) {
  const { width: W, height: H } = frames[0];
  const { tileSize, searchDistance } = options;
  const explicitRef = Number.isInteger(options.refIdx) ? options.refIdx : null;
  const candidates = explicitRef == null && Array.isArray(options.refCandidates)
    ? [...new Set(options.refCandidates)].filter((i) => Number.isInteger(i) && i >= 0 && i < frames.length)
    : null;
  let refIdx = explicitRef ?? candidates?.[0] ?? Math.floor(frames.length / 2);
  // affineSeedSession ({gpu}): the session grids ARE the affine-seeded
  // alignment (global affine fit + seeded residual search), computed once
  // burst-wide below instead of the plain-pyramid main pass — the seeded
  // result is what display and merge consume for this aligner, so the plain
  // pyramid pass would be pure duplication. The plain pyramid grids remain
  // available lazily (session._pyramidSessionTexelsMap) if the user switches
  // to a pyramid-family aligner mid-session. Reference-trial scoring above
  // still uses pyramid alignments on crops (unchanged selection behavior).
  const seededSession = options.affineSeedSession ?? null;
  const pyramidNcc = !!options.pyramidNcc;
  const mosaic = frames[0].mosaic ?? 2; // 2 Bayer / 6 X-Trans — the pyramid base
  const { downscaleFactorArray, tileSizeArray, padX, padY } = deriveAlignmentSetup(W, H, tileSize, searchDistance, mosaic);
  const nLevels = downscaleFactorArray.length;

  const blackMean = (f) => Math.max(0, f.blackLevel.reduce((a, b) => a + b, 0) / f.blackLevel.length);

  // ---- reference trial: confirm a sharpness challenger actually aligns better
  // Subject-rect tile window for the trial score (when options.roi is given):
  // tile (tx,ty) centers sit at padded level-0 ((tx+1)·half, (ty+1)·half), so
  // in unpadded level-0 px they sit at center − pad/downscale. Tiles whose
  // centers fall inside the rect form the window (end-exclusive bounds for
  // alignmentRoughness); null when the rect holds too few tiles to score.
  let roiTileRect = null;
  if (options.roi) {
    const ds = downscaleFactorArray[0];
    const half = tileSizeArray[0] / 2;
    const padL0x = padX / ds, padL0y = padY / ds;
    const nTx = Math.floor((W + 2 * padX) / ds / half) - 1;
    const nTy = Math.floor((H + 2 * padY) / ds / half) - 1;
    const tx0 = Math.max(0, Math.ceil((options.roi.x0 * W / ds + padL0x) / half - 1));
    const ty0 = Math.max(0, Math.ceil((options.roi.y0 * H / ds + padL0y) / half - 1));
    const tx1 = Math.min(nTx, Math.floor((options.roi.x1 * W / ds + padL0x) / half - 1) + 1);
    const ty1 = Math.min(nTy, Math.floor((options.roi.y1 * H / ds + padL0y) / half - 1) + 1);
    if (tx1 - tx0 >= 3 && ty1 - ty0 >= 3) roiTileRect = { tx0, ty0, tx1, ty1 };
  }
  const trialStart = performance.now();
  let refSelection = null;
  let precomputedGrids = new Map(); // probe idx -> {texels, w, h, ms} for the winner
  const alignTrialRoi = candidates && candidates.length > 1
    ? (options.refAlignTrial?.roi ?? null)
    : null;
  if (alignTrialRoi) {
    // ---- bbox-align trial: every frame is a reference candidate. All frames
    // are cropped to the subject bbox (expanded outward to level-0 tile
    // boundaries), each candidate's crop is pyramid-aligned against every
    // other frame's crop with the merge's own coarse-to-fine search, and the
    // candidate's score is the TOTAL post-alignment residual over all
    // comparison frames (∑ align(candidate, frameᵢ)): per pair, per-tile
    // mean |ref − comp(shifted)| on the level-0 planes, trimmed-meaned over
    // the guarded interior tiles (bboxTrialPairScore). No brightness match:
    // burst frames share one exposure, so residuals are comparable across
    // pairs. The frame the rest of the burst aligns to most cleanly wins
    // outright, no margins: a blurred candidate leaves its blur-mismatch
    // residual in every pair it anchors (weak, shallow cost minima — the very
    // thing a reference must avoid), a pose-outlier leaves parallax strain in
    // every pair — the minimum-total frame is sharp on the subject AND
    // central in the burst's pose distribution. The trial's crop grids
    // describe the bbox, not the frame, so nothing feeds the full pass below
    // (precomputedGrids stays empty).
    const cropRect = bboxAlignTrialRect(alignTrialRoi, W, H, mosaic, tileSizeArray[0]);
    if (cropRect) {
      // Tiny subject rects are grown around their center (cropBayerFrame's
      // minSize) so the crop keeps a handful of tiles to score over — a
      // 2-tile-wide grid makes the total a coin flip.
      const minSize = Math.max(96, 8 * (tileSizeArray[0] / 2) * mosaic);
      const crops = frames.map((f) => cropBayerFrame(f, cropRect, { minSize }) ?? f);
      const cSetup = deriveAlignmentSetup(crops[0].width, crops[0].height, tileSize, searchDistance, mosaic);
      const { downscaleFactorArray: cDs, tileSizeArray: cTs, nLevels: cNl, padX: cPx, padY: cPy } = cSetup;
      // Scoring guards, fitted to the crop so tiny subject rects keep a
      // positive window (caps are identical for every candidate pair, so a
      // capped guard cannot bias the ranking):
      //   • border — extra padding beyond the derived minimum, ≥ the
      //     coarse-to-fine search reach plus a tile: the warp samples the
      //     comparison plane at ref-position + grid shift, and clamped reads
      //     at the plane border put wrong pixel values into the residual
      //     (observed as a large constant floor on exactly-alignable pairs).
      //     The padding itself never enters the score (windowed sum below).
      //   • inset — one warp-grid pitch excluded around the score window:
      //     tiles whose windows touch the padding lock to a zero shift
      //     (padding-vs-padding costs 0 at any motion), and the warp
      //     interpolates node shifts bilinearly, so that error bleeds one
      //     pitch into the crop. With both guards a perfectly alignable pair
      //     scores ~0 instead of a large constant.
      const reachL0 = 2 * (2 ** cNl - 1); // coarse-to-fine search reach, level-0 px
      const borderWanted = (reachL0 + cTs[0]) * mosaic;
      const insetWanted = (mosaic === 2 ? 1 : mosaic) * cTs[0]; // one grid pitch, sensor px
      const px2 = Math.min(cPx + borderWanted, Math.floor(crops[0].width / 4));
      const py2 = Math.min(cPy + borderWanted, Math.floor(crops[0].height / 4));
      const insetX = Math.min(insetWanted, Math.floor((crops[0].width - 2 * px2) / 4));
      const insetY = Math.min(insetWanted, Math.floor((crops[0].height - 2 * py2) / 4));
      const paddedCrops = [], cropPyramids = [], level0 = [];
      for (const f of crops) {
        const padded = await prepareFrame(gpu, f, px2, py2);
        const pyramid = buildPyramid(gpu, padded, cDs, blackMean(f));
        paddedCrops.push(padded);
        cropPyramids.push(pyramid);
        // the level-0 plane (mosaic-cell means, black-subtracted) on the CPU:
        // residuals are scored host-side per tile (bboxTrialPairScore) — a
        // warp + full-plane diff would let a few misaligned tiles swamp the
        // comparison
        level0.push(new Float32Array(await gpu.readBack(pyramid[0].buf, pyramid[0].w * pyramid[0].h * 4)));
      }
      // guarded interior score window (level-0 px, padded-plane coords):
      // the unpadded crop minus the inset
      const lw0 = cropPyramids[0][0].w;
      const lh0 = cropPyramids[0][0].h;
      const winL0 = {
        x0: Math.ceil((px2 + insetX) / mosaic),
        y0: Math.ceil((py2 + insetY) / mosaic),
        x1: Math.floor((px2 + crops[0].width - insetX) / mosaic),
        y1: Math.floor((py2 + crops[0].height - insetY) / mosaic),
      };
      const totals = new Map(candidates.map((c) => [c, { idx: c, total: 0, mean: 0, pairs: 0, pairScores: [] }]));
      for (const c of candidates) {
        for (let i = 0; i < frames.length; i++) {
          if (i === c) continue;
          onProgress?.({ stage: 'ref-trial', candidateIdx: c, probeIdx: i, frame: i, total: frames.length });
          const t0 = performance.now();
          const { alignment } = alignTextureEx(gpu, cropPyramids[c], paddedCrops[i], {
            nLevels: cNl, downscaleFactorArray: cDs, tileSizeArray: cTs,
            compPyramid: cropPyramids[i], // one pyramid per frame, shared across all candidates
            skipWarp: true, ncc: pyramidNcc, // residuals are scored host-side from the grid + level-0 planes
          });
          const texels = new Int32Array(await gpu.readBack(alignment.buf, alignment.w * alignment.h * 8));
          const gw = alignment.w, gh = alignment.h;
          alignment.buf.destroy();
          const scored = bboxTrialPairScore(level0[c], level0[i], lw0, lh0, texels, gw, gh, cTs[0], winL0);
          if (scored == null) continue; // no eligible tile — degenerate window
          const rec = totals.get(c);
          rec.total += scored.score;
          rec.pairs += 1;
          rec.pairScores[i] = scored.score;
          rec.ms = (rec.ms ?? 0) + (performance.now() - t0);
          await gpu.device.queue.onSubmittedWorkDone(); // drain so progress stays visible
        }
        const rec = totals.get(c);
        rec.mean = rec.pairs > 0 ? rec.total / rec.pairs : 0;
        onProgress?.({ stage: 'ref-trial-done', candidateIdx: c, score: rec.total, roiUsed: true });
      }
      for (const p of cropPyramids) for (const q of p) q.buf.destroy();
      for (const p of paddedCrops) p.buf.destroy();
      const ranked = [...totals.values()].sort((a, b) => a.total - b.total || a.idx - b.idx);
      refIdx = ranked[0].idx;
      refSelection = {
        mode: 'bbox-align', roi: alignTrialRoi, cropRect,
        baselineIdx: candidates[0], winnerIdx: refIdx, refIdx,
        switched: refIdx !== candidates[0],
        results: ranked.map(({ idx, total, mean, pairs, ms, pairScores }) => ({ idx, score: total, mean, pairs, ms, pairScores })),
      };
    } else {
      refSelection = { mode: 'bbox-align', roi: alignTrialRoi, skipped: 'degenerate subject bbox' };
    }
  } else if (candidates && candidates.length > 1) {
    const probes = pickTrialProbes(frames.length, candidates);
    if (probes.length) {
      const results = [];
      for (const cand of candidates) {
        const candPadded = await prepareFrame(gpu, frames[cand], padX, padY);
        const candPyramid = buildPyramid(gpu, candPadded, downscaleFactorArray, blackMean(frames[cand]));
        candPadded.buf.destroy(); // the pyramid holds its own pooled copies
        const grids = new Map();
        const probeScores = [];
        for (const pi of probes) {
          onProgress?.({ stage: 'ref-trial', candidateIdx: cand, probeIdx: pi, frame: pi, total: frames.length });
          const t0 = performance.now();
          const compPadded = await prepareFrame(gpu, frames[pi], padX, padY);
          const { alignment } = alignTextureEx(gpu, candPyramid, compPadded, {
            nLevels, downscaleFactorArray, tileSizeArray,
            compBlackMean: blackMean(frames[pi]),
            skipWarp: true, ncc: pyramidNcc,
          });
          const texels = new Int32Array(await gpu.readBack(alignment.buf, alignment.w * alignment.h * 8));
          const gw = alignment.w, gh = alignment.h;
          alignment.buf.destroy();
          compPadded.buf.destroy();
          const ms = performance.now() - t0;
          grids.set(pi, { texels, w: gw, h: gh, ms });
          // Global score = median + p90 of the per-tile neighbor deviation:
          // the median catches pervasive flips, the p90 catches the localized
          // 1-2 px tile errors a blurry target causes in small areas (which
          // a pure median can miss when <50% of tiles flip). With a subject
          // rect the score is instead the alignment-field VARIATION inside
          // the rect (mean deviation from the rect's median shift): in a
          // small rect the matcher typically locks for every candidate, so
          // roughness reads ~0 across the board, while field variation still
          // separates them (subject pose/motion vs the candidate).
          let probeScore;
          if (roiTileRect) {
            probeScore = alignmentVariationInRoi(texels, gw, gh, tileSizeArray[0],
              downscaleFactorArray[0], options.roi, W, H, padX, padY);
          }
          if (probeScore == null) {
            const rough = alignmentRoughness(texels, gw, gh);
            probeScore = 0.5 * (rough.median + rough.p90);
          }
          probeScores.push(probeScore);
          await gpu.device.queue.onSubmittedWorkDone();
        }
        for (const p of candPyramid) p.buf.destroy();
        const score = medianOfSorted([...probeScores].sort((a, b) => a - b));
        results.push({ idx: cand, score, probeScores, grids });
        onProgress?.({ stage: 'ref-trial-done', candidateIdx: cand, score, probeScores, roiUsed: !!roiTileRect });
      }
      const baseline = results[0];
      let winner = baseline;
      for (const r of results.slice(1)) if (r.score < winner.score) winner = r;
      const improvement = baseline.score - winner.score;
      const switched = winner.idx !== baseline.idx
        && baseline.score > REF_TRIAL_MIN_BASELINE
        && improvement >= Math.max(REF_TRIAL_ABS_MARGIN, baseline.score * REF_TRIAL_REL_MARGIN);
      refIdx = switched ? winner.idx : baseline.idx;
      if (switched) precomputedGrids = winner.grids;
      refSelection = {
        baselineIdx: baseline.idx, winnerIdx: winner.idx, refIdx, switched, probes,
        roiUsed: !!roiTileRect, roi: roiTileRect ? options.roi : null,
        results: results.map(({ idx, score, probeScores }) => ({ idx, score, probeScores })),
      };
    }
  }
  const trialMs = performance.now() - trialStart;

  // ---- reference frame: prepared + cropped plane (retained for on-demand rendering) + pyramid
  const refPadded = await prepareFrame(gpu, frames[refIdx], padX, padY);
  const refCropped = crop(gpu, refPadded, padX, padY);
  const refPyramid = seededSession ? null : buildPyramid(gpu, refPadded, downscaleFactorArray, blackMean(frames[refIdx]));
  refPadded.buf.destroy(); // the pyramid holds its own pooled copies

  const session = new InspectionSession(gpu, frames, refIdx, {
    width: W, height: H, padX, padY, refCropped,
    tileInfo: { w: 0, h: 0, tileSize: tileSizeArray[0], downscale: downscaleFactorArray[0] },
    alignmentSetup: { downscaleFactorArray, tileSizeArray, nLevels },
    searchDistance,
  });
  // Seed refined-display options before any prewarm/cache use (see
  // main.js): without this, prewarm computed with null srOptions and
  // the inspector's later setMergeContext invalidated + recomputed.
  if (options.srOptions) session.setSrOptions(options.srOptions);

  // Dense edge prior (e.g. the 'pyramid+edgePrior' aligner): resolve the
  // edge map for the SETTLED reference frame — via options.edgePriorProvider
  // (async, called with refIdx after the trial) or a ready options.edgePrior
  // {edgeMap, strength}. Trial probe grids were computed plain, so they are
  // not reused below when a prior is active; the main pass re-aligns every
  // frame with the prior. The map is retained on the session: manual
  // refinement's pairwise term consumes it too.
  let edgePriorMap = null;
  try {
    edgePriorMap = options.edgePriorProvider
      ? await options.edgePriorProvider(refIdx)
      : (options.edgePrior?.edgeMap ?? null);
  } catch { edgePriorMap = null; }
  const edgePriorStrength = options.edgePrior?.strength ?? options.edgePriorStrength ?? 3;
  session.edgeMap = edgePriorMap;
  // probLK prior conditioning map (SlimSAM, reference frame): resolved
  // separately so it does NOT turn the session seed search into the
  // edge-prior search; only the probLK display refinement consumes it.
  try {
    session.probLKEdgeMap = options.probLKEdgeMapProvider
      ? await options.probLKEdgeMapProvider(refIdx)
      : (options.probLKEdgeMap ?? null);
  } catch { session.probLKEdgeMap = null; }
  session.edgePriorStrength = edgePriorStrength;
  const edgePrior = edgePriorMap ? {
    edgeMap: edgePriorMap, strength: edgePriorStrength,
    frame: { frameW: W, frameH: H, padX, padY, downscale: downscaleFactorArray[0] },
  } : null;

  // SlimSAM embedding fields (the 'pyramid+slimsamEmb' aligner): resolved for
  // EVERY frame via options.slimSamEmbProvider(idx) (async, sequential — the
  // shared encoder session cannot run concurrently), after the reference
  // settled. Any missing/mismatched field disables the embedding levels and
  // the main pass aligns with the plain pyramid (trial grids likewise stay
  // unused then, exactly as under the edge prior).
  let slimFields = null;
  const slimLevels = options.slimSamEmb?.levels ?? options.slimSamEmbLevels ?? 3;
  if (options.slimSamEmbProvider) {
    try {
      const arr = [];
      for (let i = 0; i < frames.length; i++) {
        onProgress?.({ stage: 'slimsam-emb', frame: i, total: frames.length });
        arr.push(await options.slimSamEmbProvider(i));
      }
      const ch = arr[0]?.channels;
      if (arr.length === frames.length && ch && arr.every((f) => f?.channels === ch && f.data?.length >= f.width * f.height * ch)) {
        slimFields = arr;
      }
    } catch { slimFields = null; }
  }
  session.slimSamEmb = slimFields ? {
    levels: slimLevels, channels: slimFields[0].channels,
    width: slimFields[0].width, height: slimFields[0].height,
  } : null;

  // ---- align every comparison frame, retaining only the small alignment grids
  const alignStart = performance.now();
  const perFrameMs = []; // prepare + pyramid + coarse-to-fine search + grid readback, per frame
  let alignedCount = 0; // comparison frames aligned so far (the ref frame is skipped)
  // Affine-seeded session grids: one burst-wide seeded compute (fit + residual
  // search) whose grids become the session texels; the plain-pyramid main
  // pass below is skipped entirely (trial-probe grids are plain pyramid and
  // are likewise never reused here).
  let seededGrids = null;
  let seededMs = 0;
  if (seededSession) {
    const tSeed = performance.now();
    const orderedIdx = [refIdx, ...frames.map((_, i) => i).filter((i) => i !== refIdx)];
    const grids = await computeAffineSeededPyramidGrids(gpu, orderedIdx.map((i) => frames[i]), {
      tileSize, searchDistance, gpuAffine: !!seededSession.gpu, onProgress, ncc: pyramidNcc, captureStages: true,
      // Edge-prior / SlimSAM-embedding scoring at the searched levels when
      // those providers resolved (affine-first + those aligners).
      ...(edgePrior ? { edgePrior } : {}),
      ...(slimFields ? { slimSamEmb: { fields: orderedIdx.map((i) => slimFields[i]), levels: slimLevels } } : {}),
    });
    seededMs = performance.now() - tSeed;
    seededGrids = new Map();
    orderedIdx.forEach((idx, k) => { if (grids[k]) seededGrids.set(idx, grids[k]); });
    session.seededSessionAlign = seededSession.gpu ? 'pyramid+affineSeedGPU' : 'pyramid+affineSeed';
  }
  for (let i = 0; i < frames.length; i++) {
    if (i === refIdx) {
      session.addFrame({ idx: i, name: frames[i].name, isRef: true, texels: null, stats: null });
      continue;
    }
    if (seededGrids) {
      const g = seededGrids.get(i);
      session.tileInfo.w = g.w;
      session.tileInfo.h = g.h;
      session.addFrame({ idx: i, name: frames[i].name, isRef: false, texels: g.texels, stats: alignmentStats(g.texels), stages: g.stages ?? null });
      perFrameMs.push(seededMs / Math.max(1, frames.length - 1));
      alignedCount += 1;
      continue;
    }
    // NOTE: trial-probe grids are NOT reused here any more (they were
    // bit-identical): the main pass captures the per-level alignment stages
    // (inspector Alignment stage slider), which the trial searches don't
    // record. Cost: one extra pyramid search per frame in trial-ref modes.
    onProgress?.({ stage: 'align', frame: i, total: frames.length });
    const t0 = performance.now();
    const compPadded = await prepareFrame(gpu, frames[i], padX, padY);
    const { warped, alignment } = alignTextureEx(gpu, refPyramid, compPadded, {
      nLevels, downscaleFactorArray, tileSizeArray,
      compBlackMean: blackMean(frames[i]),
      skipWarp: true, ncc: pyramidNcc,   // warped views render on demand from the grid — the
                      // upfront full-frame warp here was destroyed unread
      captureStages: true,
      edgePrior,
      ...(slimFields ? {
        slimSamEmb: { refField: slimFields[refIdx], compField: slimFields[i], levels: slimLevels },
        embeddingFrame: { frameW: W, frameH: H, padX, padY },
      } : {}),
    });
    session.tileInfo.w = alignment.w;
    session.tileInfo.h = alignment.h;
    const { texels, stages } = await readbackAlignmentStages(gpu, alignment);
    compPadded.buf.destroy();
    warped?.buf?.destroy();
    session.addFrame({ idx: i, name: frames[i].name, isRef: false, texels, stats: alignmentStats(texels), stages });
    perFrameMs.push(performance.now() - t0); // readBack resolves only after the GPU finished
    alignedCount += 1;
    onProgress?.({ stage: 'align', frame: alignedCount, total: frames.length - 1, ms: perFrameMs[perFrameMs.length - 1] });
    // let the GPU drain so progress updates stay visible (see pipeline.js for the rationale)
    await gpu.device.queue.onSubmittedWorkDone();
  }
  const alignTimings = {
    totalMs: performance.now() - alignStart,
    perFrameMs,
    frames: frames.length - 1,
    trialMs,
  };
  if (refPyramid) for (const p of refPyramid) p.buf.destroy();
  session.pyramidNcc = pyramidNcc; // scoring the session grids were computed with (merge reuse gate)
  session.timings = alignTimings; // exposed for the UI log
  session.refSelection = refSelection; // trial outcome (null for an explicit/center reference)
  return session;
}

/**
 * Everything needed to render alignment visualizations of a burst on demand.
 * The heavy per-frame data (warped thumbnails, difference statistics, brightness matches)
 * is built by calibrate() in the background; renders fall back to on-demand computation
 * until then.
 */
export class InspectionSession {
  constructor(gpu, frames, refIdx, { width, height, padX, padY, refCropped, tileInfo, alignmentSetup = null, searchDistance = 64 }) {
    this.gpu = gpu;
    this.device = gpu.device;
    this.framesIn = frames;
    this.refIdx = refIdx;
    this.width = width;
    this.height = height;
    this.padX = padX;
    this.padY = padY;
    this.refCropped = refCropped;
    this.tileInfo = tileInfo;
    this.alignmentSetup = alignmentSetup;
    this.searchDistance = searchDistance;
    // Display plan for Warped/Alignment views: float/affine-local aligners
    // are shown at their integer-rounded grids (see displayTexels).
    this.displayPlan = null;
    this._displayGridVersion = 0;
    this._displayGridPromise = null; // {key, promise<Map<idx, Int32Array>>}
    this._sampledCache = new Map(); // idx -> {align, gen, optsKey, texels|failed} unrounded refined grids shared by the rounded + float display maps and mesh-pin seeding; per-frame entries survive display invalidations (mesh applies) and only refit when that frame's seed gen bumps (external refinement), the aligner changes, or optsKey changes (probLK sliders / NCC / edge map — without this, slider changes reused stale grids + probDebug)
    this._edgeMapTokens = new WeakMap(); // edge map object -> identity token for optsKey
    this._edgeMapTokenSeq = 0;
    this._sampledInflight = null; // in-flight stale-set recompute (serializes concurrent _refinedSampledTexelsMap calls)
    this.seededSessionAlign = null; // 'pyramid+affineSeed(+GPU)' when the session texels ARE the affine-seeded grids (set by performInspection); an affine-first display plan shows them verbatim (_seededSessionIsDisplay), a non-affine-first pyramid plan recomputes plain-pyramid grids lazily via _pyramidSessionTexelsMap
    this._pyramidCache = null; // Promise<Map<idx, Int32Array>> plain-pyramid session grids (lazy, only for seeded sessions switched to a pyramid-family aligner)
    this._pyramidStagesCache = new Map(); // idx -> captured pyramid stages for those lazy grids (Alignment stage slider)
    this._pyramidGridBuffers = new Map(); // idx -> GPUBuffer of pyramid display texels (seeded sessions only)
    this._displayTexelsByIdx = null;
    this._displayGridBuffers = new Map(); // idx -> GPUBuffer (rounded grids)
    // Mesh-warp pin seeds: the ORIGINAL alignment of the selected aligner
    // (pre-mesh; see meshOriginalAlignTexels) — cached separately from the
    // display grids because mesh applies must not invalidate it (the base
    // grid it derives from doesn't change under mesh warps), while
    // external refinements / aligner changes do (via _meshOrigAlignVersion).
    this._meshOrigAlignVersion = 0;
    this._meshOrigAlignCache = null; // {key, promise}
    this._meshOrigAlignMap = null; // resolved Map<idx, texels> of the current key
    this._meshWarpSpecs = []; // last applyMeshWarps specs [{points, alphaGrid, lambdaRel}] — refined display grids apply these over the refined-original instead of re-refining the mesh seed
    this._meshWarpSpecsByIdx = new Map(); // idx -> specs as applied FOR that frame (inspector passes per-frame pin targets)
    this._frozenMedoid = null; // {idx, dx, dy} level-0 px medoid freeze during Original pin drags

    this.frameList = []; // [{idx, name, isRef, texels, stats}]
    this.byIdx = new Map();

    // burst-wide shared alignment scale (saturation point), port of the Swift inspector's
    // init: 2 × median mean |shift|, capped by the burst's largest shift
    this.medianMeanShift = 0;
    this.burstMaxShift = 1;
    this.alignmentScale = 1;

    // background calibration state (see calibrate)
    this.calibrated = false;
    this.calibrationProgress = 0;
    this.medianDiffMean = 0;
    this.frameData = new Map(); // idx -> {warped48, diff48, diff192, diffMean, warpedMax}
    this.matchCache = new Map(); // idx -> {gain, offset}
    this.refPooled = null; // {values: Float32Array, width, height}
    this.refMax = 0;
    this.refPooledMean = 0;

    this.subjectMask = null;      // SlimSAM subject mask {mask|data, width, height, bbox} in reference-frame
                                  // fractions (set by main.js after the auto segmentation, or by the
                                  // inspector's click-to-segment UI); null when unavailable
    this.probLKEdgeMap = null;    // SlimSAM edge map for probLK prior conditioning (reference frame);
                                  // separate from edgeMap so aligner-switch re-inspection logic
                                  // (which keys off edgeMap) is unaffected
    this.edgeMap = null;          // dense semantic/depth edge map of the reference frame ({edge,width,height,...})
                                  // when the inspection aligned with the edge prior; refineSegmented's
                                  // pairwise term consumes it (tileEdgeWeights)
    this.edgePriorStrength = 1;
    this.slimSamEmb = null;       // {levels, channels, width, height} when the inspection aligned with
                                  // SlimSAM embedding similarity at the coarsest levels; null = plain

    this.gridBuffers = new Map(); // idx -> GPUBuffer with the alignment grid (array<vec2<i32>>)
    this.zeroGrid = null;
    this._refL0 = null;           // retained pyramid level-0 plane of the reference (manual refinement)
    this._rgbCache = new Map();   // developed RGB photo views, key (view, frame, shift, size)
    this._rgbCacheSize = null;    // display size the cache was built for
    this._developCache = new Map(); // key -> PROMISE of the full-res developed RGBA (~100 MB
                                    // per entry at 24 MP) — shared by every render size; LRU
                                    // cap raised on unconstrained devices so the ±10 neighbour
                                    // prefetch (prefetchPhotoNeighbors) can actually hit
    this._developCacheCap = isConstrainedBrowser() ? 3 : 24;
    this._cropBufferPool = new Map(); // length -> Uint16Array[] (cropBayerFrame scratch reuse)

    // ---- merge-robustness state (the inspector's Robustness view) ----
    // Each algorithm keeps its reference-side intermediates alive on the GPU (built lazily
    // on the first mask render, freed in destroy()); per-frame masks are cached as small
    // CPU bitmaps in an LRU keyed by algorithm|noiseReduction|idx.
    this.maskCache = new Map(); // key -> { rgba, width, height, kind, mean, ...algorithm extras }
    this._windowMaskCache = new Map(); // maskForWindow results (cropped SR masks, promises settled to values)
    this._srWindowRefCache = new Map(); // bbox key -> cropped SR ref state (owned GPU planes)
    this._spatialRef = null;    // { refBlurred: Plane, noiseSd }
    this._freqRef = null;       // { refRGBA, rms, canvasW, canvasH, nTilesX, nTilesY, geometry, placeOx, placeOy, meanW, meanH, cropL, cropT }
    this._srRef = null;         // { refL0, refGrad, hess, refMeans, refVars, alpha, beta, white, gw, gh, nTilesX, nTilesY, tile, downscale, cfa }
    this._srRefGen = 0;         // bumped whenever _srRef/grid buffers are destroyed under in-flight mask work
  }

  addFrame(entry) {
    this.frameList.push(entry);
    this.byIdx.set(entry.idx, entry);
    this.refreshAlignmentScale();
  }

  // burst-wide shared alignment scale (saturation point), port of the Swift inspector's
  // init: 2 × median mean |shift|, capped by the burst's largest shift — recomputed
  // whenever a frame is added or its grid changes (manual refinement)
  refreshAlignmentScale() {
    const magnitudes = this.frameList.filter((f) => f.stats).map((f) => f.stats.meanMagnitude).sort((a, b) => a - b);
    this.medianMeanShift = medianOfSorted(magnitudes);
    this.burstMaxShift = Math.max(1, ...this.frameList.filter((f) => f.stats).map((f) => f.stats.maxAbsShift));
    this.alignmentScale = Math.max(1, Math.min(Math.round(this.medianMeanShift * 2), this.burstMaxShift));
  }

  frame(idx) { return this.byIdx.get(idx); }
  comparisonFrames() { return this.frameList.filter((f) => !f.isRef); }

  destroy() {
    this.destroyed = true;
    this._srRefGen++;
    this.refCropped?.buf.destroy();
    this._refL0?.buf.destroy();
    for (const b of this.gridBuffers.values()) b.destroy();
    for (const b of this._displayGridBuffers.values()) b.destroy();
    this.zeroGrid?.destroy();
    this._spatialRef?.refBlurred.buf.destroy();
    this._warpSrcCache?.buf.destroy();
    this._warpSrcCache = null;
    this._opacityMaskCache?.buf.destroy();
    this._opacityMaskCache = null;
    this._dummyMaskBuf?.destroy();
    this._dummyMaskBuf = null;
    if (this._freqRef) {
      this._freqRef.refRGBA.buf.destroy();
      this._freqRef.rms.buf.destroy();
    }
    if (this._srRef) {
      for (const p of [this._srRef.refL0, this._srRef.refL0Raw, this._srRef.refGrad, this._srRef.hess,
                       this._srRef.refMeans, this._srRef.refVars]) p.buf.destroy();
    }
    this._clearWindowMaskCaches();
  }

  // ------------------------------------------------------------- alignment access

  /** (dx, dy) shift of one frame's tile at the given grid position (level-0 pixels). */
  texelOffset(idx, tileX, tileY) {
    const f = this.frame(idx);
    if (!f || f.isRef) return [0, 0];
    const x = Math.min(Math.max(tileX, 0), this.tileInfo.w - 1);
    const y = Math.min(Math.max(tileY, 0), this.tileInfo.h - 1);
    const i = (y * this.tileInfo.w + x) * 2;
    return [f.texels[i], f.texels[i + 1]];
  }

  /**
   * Subject medoid alignment of a frame: the geometric medoid of the tile
   * shifts inside the current subject ({kind:'mask',mask}|{kind:'box',roi}),
   * in level-0 px. The alignment views display shifts relative to it and the
   * Original view registers by it (replacing the old clickable anchor tile).
   * [0,0] for the reference frame, no subject, or an unselectable subject.
   * texelsOverride supplies the grid the caller renders (display texels).
   */
  /** Freeze a frame's medoid shift (level-0 px) until cleared: while set,
   *  subjectMedoidShift returns it verbatim for that frame, keeping the
   *  Original view's registration stable. The inspector freezes it for the
   *  duration of an Original-tab mesh-pin drag — the drag's own field would
   *  otherwise move the medoid (and with it the whole registered image)
   *  under the user's hand. */
  freezeMedoidShift(idx, dx, dy) {
    this._frozenMedoid = { idx, dx, dy };
  }

  /** Clear a frozen medoid (for `idx`, or any when omitted). */
  clearFrozenMedoid(idx = null) {
    if (!idx || this._frozenMedoid?.idx === idx) this._frozenMedoid = null;
  }

  subjectMedoidShift(idx, subject, texelsOverride = null) {
    const f = this.frame(idx);
    if (!f || f.isRef || !subject) return [0, 0];
    if (this._frozenMedoid && this._frozenMedoid.idx === idx) {
      return [this._frozenMedoid.dx, this._frozenMedoid.dy];
    }
    const texels = texelsOverride ?? f.texels;
    if (!texels) return [0, 0];
    const ti = this.tileInfo;
    if (subject.kind === 'box' && subject.roi) {
      // Cache per texels array + roi values: this is recomputed for every
      // thumbnail, stats refresh and subject-relative render, and texels
      // identity changes exactly when the underlying grid changes
      // (refinement clears the cache in _afterRefinement). Mask subjects
      // are not cached (paint edits mutate the mask in place).
      if (!this._medoidCache) this._medoidCache = new WeakMap();
      let perTexels = this._medoidCache.get(texels);
      if (!perTexels) {
        perTexels = new Map();
        this._medoidCache.set(texels, perTexels);
      }
      const key = `${subject.roi.x0},${subject.roi.y0},${subject.roi.x1},${subject.roi.y1}`;
      const hit = perTexels.get(key);
      if (hit) return [...hit];
      const med = subjectMedoidShiftInRoi(texels, ti.w, ti.h, ti.tileSize, ti.downscale, subject.roi, this.width, this.height, this.padX, this.padY);
      const out = med ? [med.dx, med.dy] : [0, 0];
      perTexels.set(key, out);
      return [...out];
    }
    const med = subject.kind === 'mask'
      ? subjectMedoidShiftInMask(texels, ti.w, ti.h, ti.tileSize, ti.downscale, subject.mask, this.width, this.height, this.padX, this.padY)
      : null;
    return med ? [med.dx, med.dy] : [0, 0];
  }

  /**
   * Medoid offset (level-0 px) of an LK-Reloaded solver field over the
   * subject: solver motion sampled at subject tile centers (capped at 512
   * evenly-spaced samples), geometric medoid, sensor→level-0 (÷2). Subject
   * fractions map into the diagnostics' (merged/crop) coordinates via the
   * merged result, exactly as the inspector's old anchor mapping did.
   */
  lkrSubjectMedoidOffset(diag, mergeIdx, subject) {
    if (!diag || !(mergeIdx >= 1) || !subject) return [0, 0];
    const ti = this.tileInfo;
    let pts = subjectSampleFractions(subject, ti.w, ti.h, ti.tileSize, ti.downscale,
                                     this.width, this.height, this.padX, this.padY);
    if (!pts.length) return [0, 0];
    const MAX = 512;
    if (pts.length > MAX) {
      const step = pts.length / MAX;
      pts = Array.from({ length: MAX }, (_, i) => pts[Math.floor(i * step)]);
    }
    const m = this.mergedResult;
    const motions = [];
    for (const p of pts) {
      let x = m?.crop ? p.fx * m.crop.fullWidth - m.crop.x0 : p.fx * this.width;
      let y = m?.crop ? p.fy * m.crop.fullHeight - m.crop.y0 : p.fy * this.height;
      x = Math.min(diag.W - 1, Math.max(0, x));
      y = Math.min(diag.H - 1, Math.max(0, y));
      const v = lkrMotionAtWrap(diag, mergeIdx, x, y);
      motions.push([v.dx / 2, v.dy / 2]);
    }
    const med = medoidShift(motions);
    return med ? [med.dx, med.dy] : [0, 0];
  }

  /** ROI alignment-variation score in level-0 px (lower = more rigid mapping); null if unscoreable. */
  alignmentVariation(idx, roi) {
    const f = this.frame(idx);
    if (!f || f.isRef) return null;
    return alignmentVariationInRoi(f.texels, this.tileInfo.w, this.tileInfo.h, this.tileInfo.tileSize,
      this.tileInfo.downscale, roi, this.width, this.height, this.padX, this.padY);
  }

  /**
   * Mean brightness-matched absolute difference inside the ROI, from the calibration pass's
   * 192-px difference downsample (lower = more similar to the reference); null until calibrated.
   */
  /** Mask alignment-variation score (subject mask instead of a rect); null without a mask/too few tiles. */
  alignmentVariationMask(idx) {
    const f = this.frame(idx);
    if (!f || f.isRef || !this.subjectMask) return null;
    return alignmentVariationInMask(f.texels, this.tileInfo.w, this.tileInfo.h, this.tileInfo.tileSize,
      this.tileInfo.downscale, this.subjectMask, this.width, this.height, this.padX, this.padY);
  }

  /** Mean brightness-matched difference inside the subject mask; null until calibrated/without a mask. */
  roiDiffScoreMask(idx) {
    const data = this.frameData.get(idx);
    if (!data || !this.subjectMask) return null;
    const d = data.diff192;
    return diffScoreInMask(d.values, d.width, d.height, this.subjectMask);
  }

  roiDiffScore(idx, roi) {
    const data = this.frameData.get(idx);
    if (!data) return null;
    const d = data.diff192;
    const n = normalizeRoi(roi);
    const cx0 = Math.min(d.width - 1, Math.max(0, Math.floor(n.x0 * d.width)));
    const cx1 = Math.max(cx0 + 1, Math.min(d.width, Math.ceil(n.x1 * d.width)));
    const cy0 = Math.min(d.height - 1, Math.max(0, Math.floor(n.y0 * d.height)));
    const cy1 = Math.max(cy0 + 1, Math.min(d.height, Math.ceil(n.y1 * d.height)));
    let sum = 0, count = 0;
    for (let y = cy0; y < cy1; y++) {
      const row = y * d.width;
      for (let x = cx0; x < cx1; x++) { sum += d.values[row + x]; count++; }
    }
    return count ? sum / count : null;
  }

  // ------------------------------------------------- manual alignment refinement
  // Segment-aware refinement of one frame's alignment grid, driven from the
  // inspector's refinement panel. Segmentation and refinement are
  // separate steps: the caller passes the CURRENT subject (mask or box); the
  // click only seeds a data-driven flow on the clicked tile. The subject's
  // tiles (+ edge band) are then re-solved coherently with the bimodal
  // segmentation prior (src/segment_prior.js), so ambiguous tiles follow the
  // segment's motion instead of flipping independently. See refineSegmented.

  /** Wait for the background calibration pass (it reads the grids via alignedPlane). */
  async whenCalibrationIdle() {
    while (this.calibrating && !this.destroyed) {
      await new Promise((r) => setTimeout(r, 25));
    }
  }

  /** Pyramid level-0 plane of the reference frame (built lazily, retained). */
  async _refLevel0() {
    if (this._refL0) return this._refL0;
    const downscale = this.alignmentSetup.downscaleFactorArray[0];
    const ref = this.framesIn[this.refIdx];
    const refPadded = await prepareFrame(this.gpu, ref, this.padX, this.padY);
    this._refL0 = avgPool(this.gpu, refPadded, downscale, blackLevelMean(ref));
    refPadded.buf.destroy();
    return this._refL0;
  }

  /** Pyramid level-0 plane of one comparison frame (freshly built; caller destroys). */
  async _compLevel0(idx) {
    const downscale = this.alignmentSetup.downscaleFactorArray[0];
    const f = this.framesIn[idx];
    const compPadded = await prepareFrame(this.gpu, f, this.padX, this.padY);
    const l0 = avgPool(this.gpu, compPadded, downscale, blackLevelMean(f));
    compPadded.buf.destroy();
    return l0;
  }

  /**
   * Run refine_tile_alignment for a batch of entries ({x, y, center, prior}):
   * every entry searches ±radius (level-0 px) around its center. Returns the
   * per-entry best alignment, best/prior differences, and the full cost
   * surfaces ((2·radius+1)² floats per entry, row-major) for host-side scoring.
   */
  async _refineSurfaces(entries, radius, refL0, compL0) {
    const count = entries.length;
    const tileCoords = new Int32Array(count * 2);
    const centers = new Int32Array(count * 2);
    const priors = new Int32Array(count * 2);
    for (let k = 0; k < count; k++) {
      const e = entries[k];
      tileCoords[2 * k] = e.x;
      tileCoords[2 * k + 1] = e.y;
      centers[2 * k] = e.center[0];
      centers[2 * k + 1] = e.center[1];
      priors[2 * k] = e.prior[0];
      priors[2 * k + 1] = e.prior[1];
    }
    const nPos = (2 * radius + 1) * (2 * radius + 1);
    const stride = 4 + nPos;
    const tileBuf = this.gpu.storageFromData('refine-tiles', tileCoords);
    const centerBuf = this.gpu.storageFromData('refine-centers', centers);
    const priorBuf = this.gpu.storageFromData('refine-priors', priors);
    const outBuf = this.gpu.zeros('refine-out', count * stride * 4);
    // unpadded frame rect in level-0 px: the cost kernel only counts pixels inside
    // it (in both planes), so padding-border tiles carry no fake data term
    const l0ds = this.alignmentSetup?.downscaleFactorArray?.[0] ?? this.tileInfo.downscale;
    const fx0 = this.padX / l0ds, fy0 = this.padY / l0ds;
    this.gpu.dispatch('refine_tile_alignment',
      [{ buffer: refL0.buf }, { buffer: compL0.buf }, { buffer: tileBuf }, { buffer: centerBuf },
       { buffer: priorBuf }, { buffer: outBuf },
       { buffer: packUniforms(['i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'f32', 'f32', 'f32', 'f32'],
         [refL0.w, refL0.h, this.tileInfo.tileSize, radius, count, stride,
          fx0, fy0, fx0 + this.width / l0ds, fy0 + this.height / l0ds]) }],
      [Math.ceil(count / 64), 1, 1]);
    const raw = new Float32Array(await this.gpu.readBack(outBuf, count * stride * 4));
    for (const b of [tileBuf, centerBuf, priorBuf, outBuf]) b.destroy();
    const best = new Int32Array(count * 2);
    const bestDiff = new Float32Array(count);
    const priorDiff = new Float32Array(count);
    const surfaces = new Float32Array(count * nPos);
    for (let k = 0; k < count; k++) {
      const base = k * stride;
      best[2 * k] = Math.round(raw[base]);
      best[2 * k + 1] = Math.round(raw[base + 1]);
      bestDiff[k] = raw[base + 2];
      priorDiff[k] = raw[base + 3];
      surfaces.set(raw.subarray(base + 4, base + stride), k * nPos);
    }
    return { best, bestDiff, priorDiff, surfaces, nPos };
  }

  /**
   * Segment-aware manual alignment refinement for one comparison frame.
   * Segmentation is a separate step owned by the caller: `subject` is the
   * current subject selection ({kind:'mask',mask} | {kind:'box',roi}).
   * Steps: (1) the clicked tile searches a wider window around its current
   * flow — a purely data-driven seed flow; (2) mode predictions are built:
   * subject = seed flow carried by the background affine's gradient (then
   * IRLS-refit to the subject core after the first relaxation pass),
   * background = local median of core-background tiles; (3) per-tile level-0
   * cost surfaces are gathered around the current flow and both mode
   * predictions; (4) ICM relaxation (src/segment_prior.js relaxRegion)
   * picks each region tile's flow minimizing data + bimodal prior +
   * pairwise terms; (5) a guard rejects the whole solve if the summed data
   * cost rises beyond ~the capped prior allowance. Ties keep the prior flow.
   *
   * (tileX, tileY): optional clicked seed tile (clamped to the grid); null
   * selects the subject mode automatically by multi-hypothesis scoring
   * (clicked-seed / core-median / texture-voted modes scored by data cost),
   * in which case a click becomes merely a preferred hypothesis. params:
   * {strength, radius, band, sigma} (inspector sliders; SEG_REFINE_DEFAULTS).
   * Returns a prepared state for the relaxation passes
   * (refitRefinePredIn + finishRefineSegmented consume it), or
   * {terminal: result} for the early exits (no subject / cancelled /
   * clicked outside), where result has refineSegmented's return shape:
   * { processed, updated, failed: 0, cancelled, rect, seedFlow,
   * outside?, rejected? }. onProgress: ({phase, processed, updated}) => void
   */
  async prepareRefineSegmented(idx, tileX, tileY, subject, params = {}, { onProgress = null, isCancelled = null } = {}) {
    const f = this.frame(idx);
    if (!f || f.isRef) {
      throw new Error('alignment refinement needs a comparison frame (the reference is unwarped by definition)');
    }
    if (!this.alignmentSetup) {
      throw new Error('refinement needs the alignment setup (session created by performInspection)');
    }
    if (!subject) return { terminal: { processed: 0, updated: 0, failed: 0, cancelled: false, rect: null, noSubject: true } };
    const P = {
      strength: Math.max(0, params.strength ?? SEG_REFINE_DEFAULTS.strength),
      radius: Math.min(10, Math.max(1, Math.round(params.radius ?? SEG_REFINE_DEFAULTS.radius))),
      band: Math.min(4, Math.max(0, Math.round(params.band ?? SEG_REFINE_DEFAULTS.band))),
      sigma: Math.max(0.25, params.sigma ?? SEG_REFINE_DEFAULTS.sigma),
    };
    await this.whenCalibrationIdle(); // the calibration pass reads the grids — don't race it
    if (this.destroyed || isCancelled?.()) return { terminal: { processed: 0, updated: 0, failed: 0, cancelled: true, rect: null } };

    const ti = this.tileInfo;
    const w = ti.w, h = ti.h;
    // A null tile means "no click": the subject mode is chosen automatically
    // by multi-hypothesis scoring below (the clicked seed becomes one
    // hypothesis among several, with a small scoring bonus).
    const clicked = Number.isInteger(tileX) && Number.isInteger(tileY);
    let seedX = clicked ? Math.min(Math.max(tileX, 0), w - 1) : 0;
    let seedY = clicked ? Math.min(Math.max(tileY, 0), h - 1) : 0;
    const texels = f.texels;
    const si = seedY * w + seedX;
    const cancelled = () => this.destroyed || isCancelled?.();

    const geom = gridGeomFrom({
      gridW: w, gridH: h, tileSize: ti.tileSize, downscale: ti.downscale,
      frameW: this.width, frameH: this.height, padX: this.padX, padY: this.padY,
    });
    const coverage = subjectCoverageGrid(subject, geom);
    const { alpha, blurred } = priorAlphaGrid(coverage, w, h, P.band);
    // Measured same-side weights from the session's dense edge map (when the
    // inspection computed one): smoothing stops at semantic/depth boundaries
    // even where the subject α would otherwise couple the tiles.
    const pairWeights = this.edgeMap
      ? (() => { const { fx, fy } = tileCenterFractions(geom); return tileEdgeWeights(this.edgeMap, w, h, fx, fy); })()
      : null;
    const region = new Uint8Array(w * h);
    const regionList = [];
    for (let i = 0; i < w * h; i++) {
      if (blurred[i] > 0.02) { region[i] = 1; regionList.push(i); }
    }
    if (clicked && !region[si]) {
      return { terminal: { processed: 0, updated: 0, failed: 0, cancelled: false, rect: null, outside: true } };
    }
    // subject core for the affine fit: first coverage threshold with enough tiles
    let coreIn = null;
    for (const th of [0.75, 0.5, 0.25]) {
      const m = new Uint8Array(w * h);
      let c = 0;
      for (let i = 0; i < w * h; i++) if (coverage[i] >= th) { m[i] = 1; c++; }
      if (c >= 6) { coreIn = m; break; }
    }
    if (!coreIn) {
      coreIn = new Uint8Array(w * h);
      for (let i = 0; i < w * h; i++) if (blurred[i] > 0.5) coreIn[i] = 1;
      coreIn[clicked ? si : regionList[0]] = 1;
    }
    // reference tile for auto-seed normalization/reporting: core tile nearest
    // the core centroid (the clicked tile when the user clicked)
    const coreList = [];
    let cenX = 0, cenY = 0;
    for (let ty = 0; ty < h; ty++) {
      for (let tx = 0; tx < w; tx++) {
        if (coreIn[ty * w + tx]) { coreList.push(ty * w + tx); cenX += tx; cenY += ty; }
      }
    }
    if (coreList.length) { cenX /= coreList.length; cenY /= coreList.length; }
    let refTile = coreList[0] ?? regionList[0];
    {
      let bestD = Infinity;
      for (const t of coreList) {
        const d = (t % w - cenX) ** 2 + (((t / w) | 0) - cenY) ** 2;
        if (d < bestD) { bestD = d; refTile = t; }
      }
    }
    const refX = refTile % w, refY = (refTile / w) | 0;
    if (!clicked) { seedX = refX; seedY = refY; }
    const coreOut = new Uint8Array(w * h);
    for (let i = 0; i < w * h; i++) if (coverage[i] <= 0.05) coreOut[i] = 1;
    const candIndex = new Int32Array(w * h).fill(-1);
    regionList.forEach((t, ord) => { candIndex[t] = ord; });
    const initFlows = Float32Array.from(texels);

    const refL0 = await this._refLevel0();
    const compL0 = await this._compLevel0(idx);
    try {
      // (1) subject-mode hypotheses + scoring (multi-hypothesis auto-seed).
      // Background model first: its gradient normalizes seed flows across tiles.
      const allOnes = new Uint8Array(w * h).fill(1);
      const bgModel = fitMotionModel(initFlows, w, h, allOnes);
      const bgGradModel = (cx, cy, flow) => (bgModel?.kind === 'affine'
        ? { kind: 'affine', cx, cy, m: [bgModel.m[0], bgModel.m[1], flow[0], bgModel.m[3], bgModel.m[4], flow[1]] }
        : { kind: 'translation', dx: flow[0], dy: flow[1] });
      const hypotheses = [];
      if (clicked) {
        // (1a) the clicked tile's own seed search (pure data term, wider window)
        const seedRadius = Math.min(12, P.radius + 2);
        const seedCur = [texels[si * 2], texels[si * 2 + 1]];
        const seedRes = await this._refineSurfaces(
          [{ x: seedX, y: seedY, center: seedCur, prior: seedCur }], seedRadius, refL0, compL0);
        const clickFlow = [seedRes.best[0], seedRes.best[1]];
        hypotheses.push({ model: bgGradModel(seedX, seedY, clickFlow), label: 'click', bonus: 0.98 });
        if (cancelled()) return { terminal: { processed: 0, updated: 0, failed: 0, cancelled: true, rect: null, seedFlow: clickFlow } };
      }
      // (1b) core-median hypothesis: robust affine fit over the subject core
      const medianModel = fitMotionModel(initFlows, w, h, coreIn);
      if (medianModel) hypotheses.push({ model: medianModel, label: 'median', bonus: 1 });
      // (1c) voted modes: seed-search a spread of core tiles over a wide
      // window, normalize each winner by the background gradient, and
      // cluster the confident votes into motion modes
      if (!cancelled() && coreList.length) {
        const strideS = Math.max(1, Math.ceil(coreList.length / AUTO_SEED_SAMPLES));
        const samples = coreList.filter((_, i) => i % strideS === 0).slice(0, AUTO_SEED_SAMPLES);
        const entriesS = samples.map((t) => ({
          x: t % w, y: (t / w) | 0,
          center: [texels[2 * t], texels[2 * t + 1]],
          prior: [texels[2 * t], texels[2 * t + 1]],
        }));
        const resS = await this._refineSurfaces(entriesS, AUTO_SEED_RADIUS, refL0, compL0);
        const bgRef = evalMotionModel(bgModel, refX, refY);
        const votes = [];
        const n1 = 2 * AUTO_SEED_RADIUS + 1;
        for (let k = 0; k < samples.length; k++) {
          const t = samples[k];
          const bx = resS.best[2 * k] - entriesS[k].center[0] + AUTO_SEED_RADIUS;
          const by = resS.best[2 * k + 1] - entriesS[k].center[1] + AUTO_SEED_RADIUS;
          const bestC = resS.bestDiff[k];
          let second = Infinity;
          const base = k * resS.nPos;
          for (let oy = 0; oy < n1; oy++) {
            for (let ox = 0; ox < n1; ox++) {
              if (Math.max(Math.abs(ox - bx), Math.abs(oy - by)) < 2) continue;
              const c = resS.surfaces[base + oy * n1 + ox];
              if (c < second) second = c;
            }
          }
          const margin = bestC > 0 && Number.isFinite(second)
            ? Math.min(1, Math.max(0, (second - bestC) / bestC)) : 0;
          const bgT = evalMotionModel(bgModel, t % w, (t / w) | 0);
          votes.push({
            fx: resS.best[2 * k] - (bgT[0] - bgRef[0]),
            fy: resS.best[2 * k + 1] - (bgT[1] - bgRef[1]),
            weight: 0.05 + margin,
          });
        }
        votes.sort((a, b) => b.weight - a.weight);
        const clusters = [];
        for (const v of votes) {
          let hit = null;
          for (const c of clusters) {
            if (Math.hypot(v.fx - c.x, v.fy - c.y) <= 1.25) { hit = c; break; }
          }
          if (!hit) { clusters.push({ x: v.fx, y: v.fy, w: v.weight }); continue; }
          const tot = hit.w + v.weight;
          hit.x = (hit.x * hit.w + v.fx * v.weight) / tot;
          hit.y = (hit.y * hit.w + v.fy * v.weight) / tot;
          hit.w = tot;
        }
        clusters.sort((a, b) => b.w - a.w);
        for (const c of clusters.slice(0, 3)) {
          hypotheses.push({ model: bgGradModel(refX, refY, [c.x, c.y]), label: 'vote', bonus: 1 });
        }
      }
      if (cancelled()) return { terminal: { processed: 0, updated: 0, failed: 0, cancelled: true, rect: null } };
      // dedupe near-identical models (probed at the reference tile ±8)
      const sameMode = (a, b) => {
        for (const [px, py] of [[refX, refY], [refX + 8, refY], [refX, refY + 8], [refX - 8, refY], [refX, refY - 8]]) {
          const [ax, ay] = evalMotionModel(a, px, py);
          const [bx, by] = evalMotionModel(b, px, py);
          if (Math.hypot(ax - bx, ay - by) >= 0.75) return false;
        }
        return true;
      };
      const uniq = [];
      for (const hyp of hypotheses) {
        if (!uniq.some((u) => sameMode(u.model, hyp.model))) uniq.push(hyp);
      }
      // (1d) score each hypothesis by summed best data cost over core tiles
      let seedModel = uniq[0]?.model ?? null;
      let chosenLabel = uniq[0]?.label ?? 'none';
      if (uniq.length > 1 && coreList.length) {
        const strideS = Math.max(1, Math.ceil(coreList.length / AUTO_SEED_SCORE_TILES));
        const scoreTiles = coreList.filter((_, i) => i % strideS === 0);
        let bestScore = Infinity;
        for (const hyp of uniq) {
          if (cancelled()) return { terminal: { processed: 0, updated: 0, failed: 0, cancelled: true, rect: null } };
          const entriesH = scoreTiles.map((t) => {
            const [px, py] = evalMotionModel(hyp.model, t % w, (t / w) | 0);
            return {
              x: t % w, y: (t / w) | 0,
              center: [Math.round(px), Math.round(py)],
              prior: [texels[2 * t], texels[2 * t + 1]],
            };
          });
          const resH = await this._refineSurfaces(entriesH, P.radius, refL0, compL0);
          let score = 0;
          for (let k = 0; k < entriesH.length; k++) score += resH.bestDiff[k];
          score *= hyp.bonus;
          if (score < bestScore) { bestScore = score; seedModel = hyp.model; chosenLabel = hyp.label; }
        }
      }
      if (!seedModel) seedModel = { kind: 'translation', dx: 0, dy: 0 };
      const seedFlow = evalMotionModel(seedModel, seedX, seedY);
      onProgress?.({ phase: 'seed', processed: regionList.length, updated: 0, hypotheses: uniq.length, chosen: chosenLabel });

      // (2) mode predictions: subject = chosen hypothesis model;
      // background = local median of core-background tiles
      const evalAll = (model) => {
        const arr = new Float32Array(w * h * 2);
        for (let ty = 0; ty < h; ty++) {
          for (let tx = 0; tx < w; tx++) {
            const [px, py] = evalMotionModel(model, tx, ty);
            const o = (ty * w + tx) * 2;
            arr[o] = px; arr[o + 1] = py;
          }
        }
        return arr;
      };
      let predIn = evalAll(seedModel);
      const predOut = localMedianPrediction(initFlows, w, h, coreOut, bgModel);

      // (3) cost-surface entries: windows around current flow + both modes
      const entries = [];
      for (const t of regionList) {
        const tx = t % w, ty = (t / w) | 0;
        const centers = new Map();
        const addC = (cx, cy) => centers.set(`${cx},${cy}`, [cx, cy]);
        addC(texels[2 * t], texels[2 * t + 1]);
        addC(Math.round(predIn[2 * t]), Math.round(predIn[2 * t + 1]));
        addC(Math.round(predOut[2 * t]), Math.round(predOut[2 * t + 1]));
        for (const center of centers.values()) {
          entries.push({ x: tx, y: ty, center, prior: [texels[2 * t], texels[2 * t + 1]] });
        }
      }
      const candMaps = new Array(regionList.length).fill(null);
      const nPos1d = 2 * P.radius + 1;
      const CHUNK = 4096;
      for (let start = 0; start < entries.length; start += CHUNK) {
        if (cancelled()) return { terminal: { processed: regionList.length, updated: 0, failed: 0, cancelled: true, rect: null, seedFlow } };
        const chunk = entries.slice(start, start + CHUNK);
        const res = await this._refineSurfaces(chunk, P.radius, refL0, compL0);
        for (let k = 0; k < chunk.length; k++) {
          const e = chunk[k];
          const t = e.y * w + e.x;
          const ord = candIndex[t];
          let map = candMaps[ord];
          if (!map) { map = new Map(); candMaps[ord] = map; }
          const base = k * res.nPos;
          for (let oy = 0; oy < nPos1d; oy++) {
            for (let ox = 0; ox < nPos1d; ox++) {
              const dx = e.center[0] + ox - P.radius;
              const dy = e.center[1] + oy - P.radius;
              const key = (dx + 32768) * 65536 + (dy + 32768);
              if (!map.has(key)) map.set(key, res.surfaces[base + oy * nPos1d + ox]);
            }
          }
        }
        onProgress?.({ phase: 'surfaces', processed: regionList.length, updated: 0 });
      }
      let stride = 1;
      for (const m of candMaps) stride = Math.max(stride, m?.size ?? 0);
      const R = regionList.length;
      const candDx = new Int16Array(R * stride);
      const candDy = new Int16Array(R * stride);
      const candCost = new Float32Array(R * stride).fill(Infinity);
      const dmin = new Float32Array(R);
      for (let ord = 0; ord < R; ord++) {
        const map = candMaps[ord];
        let i = 0, mn = Infinity;
        if (map) {
          for (const [key, cost] of map) {
            candDx[ord * stride + i] = Math.floor(key / 65536) - 32768;
            candDy[ord * stride + i] = (key % 65536) - 32768;
            candCost[ord * stride + i] = cost;
            if (cost < mn) mn = cost;
            i++;
          }
        }
        dmin[ord] = mn;
      }
      const medianD = (() => {
        const s = Float32Array.from(dmin).sort();
        return s.length ? s[s.length >> 1] : 0;
      })();
      const priorScale = new Float32Array(w * h);
      for (let ord = 0; ord < R; ord++) {
        priorScale[regionList[ord]]
          = P.strength * SEG_PRIOR_CAP_FRAC * Math.max(dmin[ord], 0.02 * medianD);
      }
      // (4) ICM relaxation happens in the caller (the refineSegmented wrapper
      // below, or the inspector's parallel all-frames path via a worker pool):
      // prepare ends here with everything the relax passes need. Sweep budgets
      // are generous because a self-consistent wrong patch flips from its boundary
      // inward (~one tile per sweep in the unfavorable raster direction) — too few
      // sweeps leaves island interiors untouched even at maximum prior strength.
      // relaxRegion stops early on a changeless sweep, so converged fields stay cheap.
      // Initialize pass 1 at the mode predictions (subject affine inside, local-median
      // background outside) instead of the pyramid flows: starting from wild flows,
      // a self-consistent (or mutually inconsistent) wrong patch is an ICM local
      // minimum — every neighbor disagrees with the smooth candidate, so no single
      // tile can move first. Starting smooth, a tile only leaves the prediction
      // where its data term genuinely demands its own flow.
      const initPred = new Float32Array(w * h * 2);
      for (let i = 0; i < w * h; i++) {
        const src = alpha[i] >= 0.5 ? predIn : predOut;
        initPred[2 * i] = src[2 * i]; initPred[2 * i + 1] = src[2 * i + 1];
      }
      return {
        terminal: null,
        idx, f, texels, w, h, P,
        regionList, candIndex, candDx, candDy, candCost, candStride: stride,
        alpha, predIn, predOut, priorScale, pairWeights: pairWeights ?? undefined,
        sigma: P.sigma, pairStrength: 0.5,
        initPred, coreIn, seedModel, seedFlow, evalAll, dmin, isCancelled,
      };
    } finally {
      compL0.buf.destroy();
    }
  }

  /** Affine refit between relaxation passes: re-fit the subject mode on the
   *  pass-1 field; falls back to the seed predictions when no model fits. */
  refitRefinePredIn(prep, flows1) {
    const model2 = fitMotionModel(flows1, prep.w, prep.h, prep.coreIn, { seedModel: prep.seedModel });
    return model2 ? prep.evalAll(model2) : prep.predIn;
  }

  /** Shared relaxation options for a prepared frame (pass-independent parts). */
  _refineRelaxBase(prep) {
    return {
      w: prep.w, h: prep.h, regionList: prep.regionList, candIndex: prep.candIndex,
      candDx: prep.candDx, candDy: prep.candDy, candCost: prep.candCost, candStride: prep.candStride,
      alpha: prep.alpha, predOut: prep.predOut, priorScale: prep.priorScale,
      sigma: prep.sigma, pairStrength: prep.pairStrength,
      ...(prep.pairWeights ? { pairWeights: prep.pairWeights } : {}),
    };
  }

  /**
   * Apply a relaxed flow field for a prepared frame: data-cost guard, then
   * write changed tiles back and recalibrate. Returns refineSegmented's
   * result shape. A superseded/cancelled run applies nothing.
   */
  async finishRefineSegmented(prep, flows) {
    const { idx, texels, w, P, regionList, candDx, candDy, candCost, candStride: stride, dmin, seedFlow } = prep;
    const R = regionList.length;
    if (this.destroyed || prep.isCancelled?.()) {
      return { processed: R, updated: 0, failed: 0, cancelled: true, rect: null, seedFlow };
    }
    const costAt = (ord, dx, dy) => {
      const base = ord * stride;
      for (let c = 0; c < stride; c++) {
        if (candCost[base + c] === Infinity) continue;
        if (candDx[base + c] === dx && candDy[base + c] === dy) return candCost[base + c];
      }
      return Infinity;
    };
    // data-cost guard: the summed data cost may rise by at most ~the
    // capped prior allowance (pairwise terms justify the 2.5x slack)
    let sumBefore = 0, sumAfter = 0, sumBest = 0;
    for (let ord = 0; ord < R; ord++) {
      const t = regionList[ord];
      sumBefore += costAt(ord, texels[2 * t], texels[2 * t + 1]);
      sumAfter += costAt(ord, Math.round(flows[2 * t]), Math.round(flows[2 * t + 1]));
      sumBest += dmin[ord];
    }
    if (sumAfter > sumBefore + 2.5 * P.strength * SEG_PRIOR_CAP_FRAC * sumBest + 1e-3) {
      return { processed: R, updated: 0, failed: 0, cancelled: false, rect: null, seedFlow, rejected: true };
    }
    const changedTiles = [];
    let updated = 0;
    for (const t of regionList) {
      const fx = Math.round(flows[2 * t]), fy = Math.round(flows[2 * t + 1]);
      if (texels[2 * t] !== fx || texels[2 * t + 1] !== fy) {
        texels[2 * t] = fx; texels[2 * t + 1] = fy;
        updated++;
        changedTiles.push(t % w, (t / w) | 0);
      }
    }
    if (updated > 0) {
      this._afterRefinement(idx);
      await this.recalibrateFrame(idx);
    }
    return {
      processed: R, updated, failed: 0, cancelled: false,
      rect: this._tilesToSensorRect(changedTiles), seedFlow,
    };
  }

  /**
   * Full segment-aware refinement of one frame (prepare → relax passes →
   * finish). The inspector's all-frames path instead pipelines the stages
   * across frames with the relax passes in a worker pool. Returns
   * { processed, updated, failed: 0, cancelled, rect, seedFlow,
   * outside?, rejected?, noSubject? }.
   */
  async refineSegmented(idx, tileX, tileY, subject, params = {}, { onProgress = null, isCancelled = null } = {}) {
    const prep = await this.prepareRefineSegmented(idx, tileX, tileY, subject, params, { onProgress, isCancelled });
    if (prep.terminal) return prep.terminal;
    const cancelled = () => this.destroyed || isCancelled?.();
    const base = this._refineRelaxBase(prep);
    const pass1 = await relaxRegion({ ...base, initFlows: prep.initPred, predIn: prep.predIn, sweeps: 2 });
    const predIn2 = cancelled() ? prep.predIn : this.refitRefinePredIn(prep, pass1.flows);
    const pass2 = await relaxRegion({
      ...base, initFlows: pass1.flows, predIn: predIn2, sweeps: 8,
      onSweep: (sweep, changed) => onProgress?.({ phase: 'relax', processed: prep.regionList.length, updated: changed }),
    });
    return this.finishRefineSegmented(prep, pass2.flows);
  }

  /**
   * Bounding box (unpadded sensor px, one tile of margin — the warp blends adjacent
   * tiles' shifts and the merge's 16-px blur spreads the affected area further) of the
   * tiles a refinement rewrote. null when nothing changed. Tile (ix, iy) covers padded
   * sensor x ∈ [(ix+1)·hts, (ix+2)·hts) — the warp kernel's halfTile grid step.
   */
  _tilesToSensorRect(tiles) {
    if (!tiles.length) return null;
    const ti = this.tileInfo;
    const hts = ti.downscale === 2 ? ti.tileSize : ti.downscale * ti.tileSize;
    let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
    for (let k = 0; k < tiles.length; k += 2) {
      x0 = Math.min(x0, (tiles[k] + 1) * hts);
      y0 = Math.min(y0, (tiles[k + 1] + 1) * hts);
      x1 = Math.max(x1, (tiles[k] + 2) * hts);
      y1 = Math.max(y1, (tiles[k + 1] + 2) * hts);
    }
    const m = hts + 16;
    const rect = {
      x0: Math.max(0, Math.floor(x0 - this.padX - m)),
      y0: Math.max(0, Math.floor(y0 - this.padY - m)),
      x1: Math.min(this.width, Math.ceil(x1 - this.padX + m)),
      y1: Math.min(this.height, Math.ceil(y1 - this.padY + m)),
    };
    return rect.x1 > rect.x0 && rect.y1 > rect.y0 ? rect : null;
  }

  /**
   * Make the session consistent after a refinement changed a frame's texels: refresh
   * stats + shared scales, drop the frame's GPU grid (re-uploaded on next access) and
   * every derived cache entry (warped/difference data, brightness matches, robustness
   * masks, developed photo views).
   */
  _afterRefinement(idx) {
    const f = this.frame(idx);
    if (!f || f.isRef) return;
    // External grid writes (segment refinement, undo swaps) invalidate the
    // mesh-warp base snapshot; mesh warp itself sets _meshApplying around
    // its own call so re-applying points always starts from the same base.
    if (!this._meshApplying) { f.meshBaseTexels = null; this._meshOrigAlignVersion++; f.seedGen = (f.seedGen ?? 0) + 1; }
    f.stats = alignmentStats(f.texels);
    this.refreshAlignmentScale();
    const old = this.gridBuffers.get(idx);
    if (old) {
      old.destroy();
      this.gridBuffers.delete(idx); // gridBufferFor re-uploads the refined texels
    }
    this._invalidateDisplayGrids();
    this._medoidCache = new WeakMap(); // texels mutated in place above: cached medoids are stale
    this.frameData.delete(idx);
    this.matchCache.delete(idx);
    for (const key of [...this.maskCache.keys()]) {
      if (key.endsWith(`|${idx}`)) this.maskCache.delete(key);
    }
    for (const key of [...this._developCache.keys()]) {
      if (key === `w:${idx}` || key.startsWith(`w:${idx}:`)
        || key === `p:${idx}` || key.startsWith(`p:${idx}:`)) this._developCache.delete(key);
    }
    this._rgbCache.clear();
  }

  /**
   * Re-run the calibration pass's per-frame measurements for one frame after its grid
   * changed (warped/difference downsamples, brightness match) and refresh the shared
   * difference scale (median over all measured frames).
   */
  async recalibrateFrame(idx) {
    if (this.destroyed || this.frame(idx)?.isRef) return;
    await this.ensureRefPooled();
    const refValues = this.refPooled.values;
    const pool = InspectionSession.pickPool(this.refCropped, 4);
    const aligned = await this.alignedPlane(idx);
    const pooled = await this.pooledPlane(aligned, pool);
    aligned.buf.destroy();
    let warpedMax = 0;
    for (const v of pooled.values) if (v > warpedMax) warpedMax = v;
    const match = brightnessMatchValues(refValues, pooled.values);
    this.matchCache.set(idx, match);
    const diffValues = new Float32Array(pooled.values.length);
    let diffSum = 0;
    for (let i = 0; i < pooled.values.length; i++) {
      const d = Math.abs(refValues[i] - (match.gain * pooled.values[i] + match.offset));
      diffValues[i] = d;
      diffSum += d;
    }
    this.frameData.set(idx, {
      warped48: downsampleValues(pooled.values, pooled.width, pooled.height),
      diff48: downsampleValues(diffValues, pooled.width, pooled.height),
      diff192: downsampleValues(diffValues, pooled.width, pooled.height, 192),
      diffMean: diffSum / pooled.values.length,
      warpedMax,
    });
    const means = this.comparisonFrames()
      .map((fr) => this.frameData.get(fr.idx)?.diffMean)
      .filter((v) => v != null).sort((a, b) => a - b);
    if (means.length) this.medianDiffMean = medianOfSorted(means);
  }

  // ------------------------------------------------- control-point mesh warp
  // Manual fine-tuning (inspector Mesh warp panel): each warp's control
  // points carry ABSOLUTE target shifts (sensor px) that a thin-plate-spline
  // field (src/mesh_warp.js) spreads over the tile grid, OVERRIDING the
  // pyramid alignment inside the warp's own mask and feathering back to the
  // incoming grid outside it — with no warps the grid is the snapshot base,
  // bit-identical. applyMeshWarps always recomputes from f.meshBaseTexels
  // (taken lazily on first use, dropped when the warp list empties and by
  // external grid writes via _afterRefinement), so dragging a point never
  // accumulates drift. Results are FLOAT32 texels; integer-warp consumers
  // round at upload (roundTexels), float-aware ones keep the precision.
  // Synchronous texel write + cache invalidation ONLY — the caller owns
  // recalibration (the inspector debounces recalibrateFrame during drags).

  _meshGeom() {
    const ti = this.tileInfo;
    return gridGeomFrom({
      gridW: ti.w, gridH: ti.h, tileSize: ti.tileSize, downscale: ti.downscale,
      frameW: this.width, frameH: this.height, padX: this.padX, padY: this.padY,
    });
  }

  /** Snapshot (once) the grid mesh warps are computed from, as floats
   *  (the pyramid grid is integer-valued; float keeps one code path). */
  ensureMeshBase(idx) {
    const f = this.frame(idx);
    if (!f || f.isRef) return null;
    f.meshBaseTexels ??= Float32Array.from(f.texels);
    return f.meshBaseTexels;
  }

  /** Base-grid shift (sensor px) interpolated at frame fractions (u, v). */
  meshBaseShiftAt(idx, u, v) {
    const f = this.frame(idx);
    if (!f || f.isRef) return [0, 0];
    return this._shiftAtTexels(f.meshBaseTexels ?? f.texels, u, v);
  }

  /** Shift (sensor px) of an arbitrary texel grid interpolated at (u, v). */
  _shiftAtTexels(texels, u, v) {
    if (!texels) return [0, 0];
    const p = fractionToL0(u, v, this._meshGeom());
    const [dx, dy] = sampleGridShift(texels, this._meshGeom(), p.x, p.y);
    const ds = this.tileInfo.downscale;
    return [dx * ds, dy * ds];
  }

  /**
   * True when the display plan's grids ARE the seeded session texels: the
   * session was loaded affine-seeded (seededSessionAlign) and the selected
   * plan still runs affine-first (e.g. Fast + "Global affine first"). The
   * pyramid-family display branches must then serve the session texels
   * verbatim instead of recomputing the PLAIN pyramid grids — which the
   * seeded session deliberately never computed (and which fall apart on
   * the large shifts the affine seed exists to capture). Only a mid-session
   * switch to a non-affine-first pyramid-family plan wants the lazy plain
   * pyramid recompute (_pyramidSessionTexelsMap).
   */
  _seededSessionIsDisplay() {
    return !!this.seededSessionAlign && (!this.displayPlan || !!this.displayPlan.affineFirst);
  }

  /** True when the selected display aligner IS the session grid (pyramid
   *  family): its "original alignment" is the mesh-base texels verbatim. */
  _meshOrigIsIntegerAlign() {
    const align = this.displayPlan?.align;
    return !align || align === 'pyramid' || align === 'pyramid+edgePrior' || align === 'pyramid+slimsamEmb';
  }

  /**
   * The ORIGINAL alignment texels of the selected aligner, before any mesh
   * warp: for integer aligners the mesh-base texels (pyramid grid as
   * refined by segment refinement); for the refined display aligners
   * (pyramid+srLK / +gnRefine / +affineLocal) the rounded refined grids
   * computed with the mesh-BASE texels as the prealigned seed — NOT the
   * current (possibly mesh-warped) texels the Warped-view display grids
   * seed from. Mesh-pin creation seeds its shifts from here, so a fresh
   * pin starts exactly on the selected algorithm's alignment. Cached
   * burst-wide; mesh applies don't invalidate it (the base is unchanged),
   * external refinements and aligner changes do (version bumps). Falls
   * back to the base texels when the refined compute fails.
   */
  async meshOriginalAlignTexels(idx) {
    const f = this.frame(idx);
    if (!f || f.isRef) return null;
    for (const cf of this.comparisonFrames()) this.ensureMeshBase(cf.idx);
    if (this._meshOrigIsIntegerAlign()) {
      if (this.seededSessionAlign && !this._seededSessionIsDisplay()) {
        try {
          const pyr = await this._pyramidSessionTexelsMap();
          return pyr.get(idx) ?? f.texels;
        } catch {
          return f.texels;
        }
      }
      return this.ensureMeshBase(idx);
    }
    const align = this.displayPlan?.align;
    const key = `${align}|v${this._meshOrigAlignVersion}`;
    if (this._meshOrigAlignCache?.key !== key) {
      const promise = (async () => {
        // Same refined-original grids as the display maps (shared per-frame
        // sampled cache — no second full compute for pin seeding, e.g. when
        // a saved state with mesh warps is restored right after load).
        // Rounding matches the former floatGrids:false pass exactly.
        const sampled = await this._refinedSampledTexelsMap();
        const map = new Map();
        for (const [i, tex] of sampled) map.set(i, roundTexels(tex));
        if (this._meshOrigAlignCache?.key === key) this._meshOrigAlignMap = map;
        return map;
      })();
      this._meshOrigAlignCache = { key, promise };
    }
    try {
      const map = await this._meshOrigAlignCache.promise;
      return map.get(idx) ?? this.ensureMeshBase(idx);
    } catch (err) {
      console.warn(`original refined alignment failed (${align}); seeding pins from the base grid`, err);
      this._meshOrigAlignCache = null;
      this._meshOrigAlignMap = null;
      return this.ensureMeshBase(idx);
    }
  }

  /**
   * Original-alignment shift (sensor px) at (u, v) — the pin-seed sampler.
   * With `texels` given (from meshOriginalAlignTexels) it samples those;
   * without, it peeks synchronously: base texels for integer aligners, the
   * cached refined map when warm, else the base texels (pre-warm fallback).
   */
  meshOriginalShiftAt(idx, u, v, texels = null) {
    const f = this.frame(idx);
    if (!f || f.isRef) return [0, 0];
    const tx = texels ?? this.originalAlignTexelsCached(idx);
    return this._shiftAtTexels(tx, u, v);
  }

  /** Synchronous peek at the ORIGINAL (pre-mesh) alignment texels of the
   *  selected aligner: base snapshot for integer aligners, cached refined
   *  map (else base) for refined ones. */
  originalAlignTexelsCached(idx) {
    const f = this.frame(idx);
    if (!f) return null;
    if (f.isRef) return f.texels;
    if (this._meshOrigIsIntegerAlign()) return f.meshBaseTexels ?? f.texels;
    return this._meshOrigAlignMap?.get(idx) ?? f.meshBaseTexels ?? f.texels;
  }

  /**
   * Texels a subject-medoid must be computed from. With mesh warps active
   * that is the ORIGINAL alignment — computing it on the mesh-warped grid
   * lets the warp move the medoid (and with it the Alignment view's zero
   * or the Original view's registration). Without warps, the display
   * texels exactly as before.
   */
  async medoidReferenceTexels(idx) {
    if (this._meshWarpSpecs?.length) return this.meshOriginalAlignTexels(idx);
    return this.displayTexels(idx);
  }

  medoidReferenceTexelsCached(idx) {
    if (this._meshWarpSpecs?.length) return this.originalAlignTexelsCached(idx);
    return this.displayTexelsCached(idx);
  }

  /**
   * Recompute one frame's grid from its mesh-base snapshot under a list of
   * mesh warps, applied in order: each warp [{points, alphaGrid, lambdaRel}]
   * OVERRIDES the running grid inside its mask (points: [{u, v, dx, dy}]
   * frame fractions + ABSOLUTE target shift in sensor px; alphaGrid null =
   * whole frame). Warps with no points are skipped; with no effective
   * points at all the base grid is restored (as integer texels) and the
   * snapshot dropped. The result otherwise stays FLOAT32 texels —
   * float-aware merges keep the sub-texel precision, integer-warp merges
   * round at upload (roundTexels). Returns {updated, rect} (changed-tile
   * count + sensor-px bbox for the Merged-view region update).
   */
  applyMeshWarps(idx, warps) {
    const f = this.frame(idx);
    if (!f || f.isRef || !f.texels) return { updated: 0, rect: null };
    const ti = this.tileInfo;
    const geom = this._meshGeom();
    const base = this.ensureMeshBase(idx);
    const list = (warps ?? []).filter((w) => w?.points?.length);
    // Remember the active specs: refined display grids (displayTexels) apply
    // them over the refined-ORIGINAL grid so the mesh field overrides the
    // display refinement instead of being re-refined away from the seed.
    this._meshWarpSpecs = list.map((w) => ({
      points: w.points, alphaGrid: w.alphaGrid ?? null, lambdaRel: w.lambdaRel ?? 0.002,
    }));
    this._meshWarpSpecsByIdx.set(idx, this._meshWarpSpecs);
    const changedTiles = [];
    let updated = 0;
    const countChanged = (next) => {
      updated = 0; changedTiles.length = 0;
      for (let t = 0; t < ti.w * ti.h; t++) {
        if (Math.abs(f.texels[2 * t] - next[2 * t]) > 1e-4 || Math.abs(f.texels[2 * t + 1] - next[2 * t + 1]) > 1e-4) {
          updated++;
          changedTiles.push(t % ti.w, (t / ti.w) | 0);
        }
      }
    };
    if (!list.length) {
      const restored = roundTexels(base); // base is integer-valued: exact
      countChanged(restored);
      if (!updated) { f.meshBaseTexels = null; return { updated: 0, rect: null }; }
      f.texels = Int32Array.from(restored);
      this._meshApplying = true;
      try { this._afterRefinement(idx); } finally { this._meshApplying = false; }
      f.meshBaseTexels = null; // cleared: the base IS the grid now
      return { updated, rect: this._tilesToSensorRect(changedTiles) };
    }
    let current = Float32Array.from(base);
    for (const w of list) {
      const ptsL0 = this._meshPointsToL0(w.points);
      if (!ptsL0.length) continue;
      current = applyMeshWarpTexels(current, geom, ptsL0, w.alphaGrid ?? null,
        { lambdaRel: w.lambdaRel ?? 0.002 });
    }
    countChanged(current);
    if (!updated) return { updated: 0, rect: null };
    f.texels = current;
    this._meshApplying = true;
    try { this._afterRefinement(idx); } finally { this._meshApplying = false; }
    return { updated, rect: this._tilesToSensorRect(changedTiles) };
  }

  /** Single-warp convenience wrapper (subject-feathered). */
  applyMeshWarp(idx, points, subject, { alphaGrid = null, featherTiles = 2, lambdaRel = 0.002 } = {}) {
    const ti = this.tileInfo;
    const alpha = alphaGrid ?? (subject
      ? meshAlphaGrid(subjectCoverageGrid(subject, this._meshGeom()), ti.w, ti.h, featherTiles)
      : null);
    return this.applyMeshWarps(idx, [{ points: points ?? [], alphaGrid: alpha, lambdaRel }]);
  }

  /** Inspector points ({u,v,dx,dy} fractions + sensor-px shifts) converted
   *  to solver points (padded level-0 px). */
  _meshPointsToL0(points) {
    const geom = this._meshGeom();
    const ti = this.tileInfo;
    return (points ?? [])
      .filter((p) => p && Number.isFinite(p.u) && Number.isFinite(p.v))
      .map((p) => {
        const c = fractionToL0(p.u, p.v, geom);
        return { x: c.x, y: c.y, dx: (p.dx || 0) / ti.downscale, dy: (p.dy || 0) / ti.downscale };
      });
  }

  /** Apply the stored mesh-warp specs over an arbitrary texel grid (used for
   *  refined display grids: mesh over the refined-original, so the TPS field
   *  — e.g. a one-pin constant — stays uniform inside the mask instead of
   *  being re-refined per-tile by the display aligner). The TPS result is
   *  taken as-is (float); `round` exists only for the integer-kernel map —
   *  rounding here would quantize the field per texel and reintroduce the
   *  stairstep plateaus (flat within a texel, one-texel lerp between
   *  levels) in the float views. Unchanged input when no specs are active. */
  _applyMeshWarpSpecs(texels, idx = null, { round = false } = {}) {
    const specs = (idx != null ? this._meshWarpSpecsByIdx?.get(idx) : null) ?? this._meshWarpSpecs;
    if (!texels || !specs?.length) return texels;
    const geom = this._meshGeom();
    let current = Float32Array.from(texels);
    for (const spec of specs) {
      const ptsL0 = this._meshPointsToL0(spec.points);
      if (!ptsL0.length) continue;
      current = applyMeshWarpTexels(current, geom, ptsL0, spec.alphaGrid ?? null,
        { lambdaRel: spec.lambdaRel ?? 0.002 });
    }
    return round ? roundTexels(current) : current;
  }

  /** Combined mesh-override alpha per tile node: 1 − Π(1 − α_warps) over
   *  the stored specs (a whole-frame warp contributes α=1 everywhere).
   *  Merge-time refinement blending uses it to keep the mesh seed flow
   *  where warps override (α=1) and the refined flow elsewhere. Null when
   *  no mesh warps are active. */
  meshCombinedAlphaGrid() {
    if (!this._meshWarpSpecs?.length) return null;
    const ti = this.tileInfo;
    const n = ti.w * ti.h;
    const rem = new Float32Array(n).fill(1);
    for (const spec of this._meshWarpSpecs) {
      const ag = spec.alphaGrid;
      if (!ag) return new Float32Array(n).fill(1);
      for (let i = 0; i < n; i++) rem[i] *= 1 - Math.min(1, Math.max(0, ag[i] || 0));
    }
    const out = new Float32Array(n);
    for (let i = 0; i < n; i++) out[i] = 1 - rem[i];
    return out;
  }

  /** Restore a frame's pre-mesh-warp grid (drops the base snapshot). */
  clearMeshWarp(idx) {
    return this.applyMeshWarps(idx, []);
  }

  // ------------------------------------------------------------------ GPU plumbing

  gridBufferFor(idx) {
    const f = this.frame(idx);
    if (f.isRef) {
      if (!this.zeroGrid) {
        const n = this.tileInfo.w * this.tileInfo.h;
        this.zeroGrid = this.gpu.storageFromData('align-zero', new Int32Array(n * 2));
      }
      return this.zeroGrid;
    }
    let buf = this.gridBuffers.get(idx);
    if (!buf) {
      // float (mesh-warped) texels round for the integer warp kernels
      buf = this.gpu.storageFromData(`align-grid-${idx}`, roundTexels(f.texels));
      this.gridBuffers.set(idx, buf);
    }
    return buf;
  }

  /**
   * Set the plan whose alignment the Warped/Alignment views should show
   * (integer-rounded for float/affine-local aligners). Returns whether the
   * aligner changed (callers then refresh warped-derived caches).
   */
  /** SR alignment regularization toggles (settings): display grids and
   *  the SR mask state depend on them, so changing any invalidates both.
   *  srDisableJacobian and the srHf* settings are deliberately absent: they
   *  change neither the grids nor the mask (only the last merge's gather,
   *  replayed in the hi-res diagnostics from the merge's retained bounds /
   *  HF params). */
  setSrOptions(srOptions) {
    const next = srOptions ?? {};
    const changed = ['srSlopeRobustness', 'pyramidNcc']
      .some((k) => !!next[k] !== !!this.srOptions?.[k])
      || (next.srSlopeK ?? 0.1) !== (this.srOptions?.srSlopeK ?? 0.1)
      || JSON.stringify(next.probLKOptions ?? null) !== JSON.stringify(this.srOptions?.probLKOptions ?? null)
      || JSON.stringify(next.temporalPriorOptions ?? null) !== JSON.stringify(this.srOptions?.temporalPriorOptions ?? null);
    this.srOptions = next;
    if (changed) {
      this._invalidateDisplayGrids();
      this._meshOrigAlignVersion++;
      this._meshOrigAlignCache = null;
      this._meshOrigAlignMap = null;
      this.maskCache.clear();
      this._clearWindowMaskCaches();
      this._pyramidCache = null;
      this._pyramidStagesCache.clear();
      this._srRefGen++;
      if (this._srRef) {
        for (const p of [this._srRef.refL0, this._srRef.refL0Raw, this._srRef.refGrad, this._srRef.hess,
          this._srRef.refMeans, this._srRef.refVars]) p?.buf?.destroy();
        this._srRef = null;
      }
    }
    return changed;
  }

  setDisplayPlan(plan) {
    const align = plan?.align ?? null;
    const changed = (this.displayPlan?.align ?? null) !== align;
    // A merge-operator switch with the same aligner (e.g. spatial ⇄ SR on
    // the pyramid aligner) changes which renderer the Warped view uses
    // (mosaic warp vs subpixel gather warp) under the same cache keys —
    // drop the warped photo caches so no stale-path bitmap survives.
    const mergeChanged = (this.displayPlan?.merge ?? null) !== (plan?.merge ?? null);
    this.displayPlan = plan ?? null;
    if (mergeChanged) {
      this._rgbCache?.clear();
      for (const key of [...(this._developCache?.keys() ?? [])]) {
        if (key === 'w' || key.startsWith('w:')) this._developCache.delete(key);
      }
    }
    if (changed) {
      this._invalidateDisplayGrids();
      this._meshOrigAlignVersion++;
      this._meshOrigAlignCache = null;
      this._meshOrigAlignMap = null;
      this.maskCache.clear();
      this._clearWindowMaskCaches();
    }
    return changed;
  }

  _invalidateDisplayGrids() {
    this._displayGridVersion++;
    this._displayGridPromise = null;
    // NOTE: the per-frame sampled cache (_sampledCache) deliberately survives
    // display invalidation (e.g. mesh applies): its entries are governed by
    // per-frame seed gens + aligner, so rebuilding the display maps after a
    // mesh apply only re-applies specs over cached refined grids — no refit.
    this._displayTexelsByIdx = null;
    this._floatDisplayGridPromise = null;
    this._displayFloatTexelsByIdx = null;
    for (const b of this._displayGridBuffers.values()) b.destroy();
    this._displayGridBuffers.clear();
    for (const b of this._pyramidGridBuffers.values()) b.destroy();
    this._pyramidGridBuffers.clear();
  }

  /**
   * Plain-pyramid session grids, computed lazily (burst-wide, promise-cached).
   * Only needed when a seeded session (session texels = affine-seeded grids,
   * see seededSessionAlign) is switched mid-session to a pyramid-family
   * aligner, whose display grids are defined as the plain pyramid alignment.
   * Raw grids are independent of refinements/mesh specs (specs apply per
   * display call in _pyramidDisplayTexels).
   */
  async _pyramidSessionTexelsMap() {
    if (this._pyramidCache) return this._pyramidCache;
    if (!this.alignmentSetup) throw new Error('pyramid session grids: no alignment setup on session');
    const promise = (async () => {
      const { downscaleFactorArray, tileSizeArray, nLevels } = this.alignmentSetup;
      const refPadded = await prepareFrame(this.gpu, this.framesIn[this.refIdx], this.padX, this.padY);
      const refPyramid = buildPyramid(this.gpu, refPadded, downscaleFactorArray, blackLevelMean(this.framesIn[this.refIdx]));
      refPadded.buf.destroy();
      const map = new Map();
      try {
        for (const f of this.comparisonFrames()) {
          const compPadded = await prepareFrame(this.gpu, this.framesIn[f.idx], this.padX, this.padY);
          const { alignment } = alignTextureEx(this.gpu, refPyramid, compPadded, {
            nLevels, downscaleFactorArray, tileSizeArray,
            compBlackMean: blackLevelMean(this.framesIn[f.idx]), skipWarp: true,
            ncc: !!this.srOptions?.pyramidNcc, captureStages: true,
          });
          const { texels, stages } = await readbackAlignmentStages(this.gpu, alignment);
          compPadded.buf.destroy();
          map.set(f.idx, texels);
          this._pyramidStagesCache.set(f.idx, stages);
        }
      } finally {
        for (const p of refPyramid) p.buf.destroy();
      }
      return map;
    })();
    this._pyramidCache = promise;
    promise.catch(() => {
      if (this._pyramidCache === promise) this._pyramidCache = null;
      this._pyramidStagesCache.clear();
    });
    return promise;
  }

  /** Pyramid-family display texels for a seeded session: raw pyramid grids
   *  with mesh specs applied (what the session texels would have carried in
   *  a non-seeded session). */
  async _pyramidDisplayTexels(idx, { round = false } = {}) {
    const map = await this._pyramidSessionTexelsMap();
    const raw = map.get(idx);
    if (!raw) return null;
    return this._applyMeshWarpSpecs(raw, idx, { round });
  }

  /**
   * The display aligner's refined grids at full float precision, BEFORE mesh
   * specs (the rounded and float display maps and mesh-pin seeding all
   * derive from this via _applyMeshWarpSpecs / rounding). Seeded from the
   * mesh-BASE (pre-mesh) texels, exactly like the display maps before.
   *
   * Cached PER FRAME ({align, gen, texels} by idx, gen = frame seedGen):
   * an external refinement bumps only that frame's gen, so the next call
   * refits just the stale frames (plus the reference as the fit anchor)
   * instead of the whole burst — this is what keeps a saved-state restore
   * (refinements re-applied right after the inspector shows) from re-running
   * the full refined compute behind the visible UI. Mesh applies bump no
   * gen, so they never refit. `onProgress` fires only on a computing call.
   * Concurrent calls serialize on _sampledInflight (one stale-set recompute).
   */
  /** Fingerprint of everything (besides aligner + seed gen) that changes
   *  refined display grids: probLK slider options, pyramid NCC, and which
   *  edge map (if any) conditions the prior. Sampled-cache entries are
   *  only valid under the fingerprint they were computed with. */
  _refinedOptsKey() {
    const em = this.probLKEdgeMap ?? this.edgeMap ?? null;
    let emTok = 0;
    if (em && typeof em === 'object') {
      emTok = this._edgeMapTokens.get(em);
      if (!emTok) { emTok = ++this._edgeMapTokenSeq; this._edgeMapTokens.set(em, emTok); }
    }
    return JSON.stringify({
      p: this.srOptions?.probLKOptions ?? null,
      t: this.srOptions?.temporalPriorOptions ?? null,
      n: !!this.srOptions?.pyramidNcc,
      a: !!this.displayPlan?.affineFirst,
      e: emTok,
    });
  }

  async _refinedSampledTexelsMap(onProgress = null) {
    while (this._sampledInflight) {
      try { await this._sampledInflight; } catch { /* recompute below if still stale */ }
    }
    const align = this.displayPlan?.align;
    const optsKey = this._refinedOptsKey();
    const genOf = (idx) => this.frame(idx)?.seedGen ?? 0;
    const compIdx = this.framesIn.map((_, i) => i).filter((i) => i !== this.refIdx);
    // Seeded sessions: the session texels already ARE this aligner's refined
    // grids — materialize them as cache hits instead of recomputing. Gated on
    // gen 0: once a frame is externally refined (segment refinement, saved-
    // state restore) its texels are no longer the seeded grids and the frame
    // must go through the normal refit below.
    const seededHit = (idx) => {
      if (this.seededSessionAlign !== align || genOf(idx) !== 0) return null;
      const f = this.frame(idx);
      return f?.meshBaseTexels ?? f?.texels ?? null;
    };
    const assemble = () => {
      const map = new Map();
      for (const idx of compIdx) {
        const hit = this._sampledCache.get(idx);
        if (hit && !hit.failed && hit.align === align && hit.gen === genOf(idx) && hit.optsKey === optsKey) {
          map.set(idx, hit.texels);
          continue;
        }
        const seeded = seededHit(idx);
        if (seeded) {
          const texels = Float32Array.from(seeded);
          this._sampledCache.set(idx, { align, gen: genOf(idx), optsKey, texels });
          map.set(idx, texels);
        }
      }
      return map;
    };
    const stale = compIdx.filter((idx) => {
      const hit = this._sampledCache.get(idx);
      const validHit = hit && !hit.failed && hit.align === align && hit.gen === genOf(idx) && hit.optsKey === optsKey;
      return !validHit && !seededHit(idx);
    });
    if (!stale.length) return assemble();
    const gens = new Map(stale.map((idx) => [idx, genOf(idx)]));
    const promise = (async () => {
      const orderedIdx = [this.refIdx, ...stale];
      const orderedFrames = orderedIdx.map((i) => this.framesIn[i]);
      const orderedPre = orderedIdx.map((i) => i === this.refIdx ? null : {
        texels: this.frame(i).meshBaseTexels ?? this.frame(i).texels, w: this.tileInfo.w, h: this.tileInfo.h,
      });
      const grids = await computeRoundedRefinedGrids(this.gpu, orderedFrames, {
        align, tileSize: this.tileInfo.tileSize,
        searchDistance: this.searchDistance, prealigned: orderedPre, floatGrids: true, onProgress, ...(this.srOptions ?? {}),
        edgeMap: this.probLKEdgeMap ?? this.edgeMap ?? null,
        temporalIndices: orderedIdx,
        affineFirst: !!this.displayPlan?.affineFirst,
        captureStages: true, // Alignment stage slider: refinement-chain stages ride along in the cache entry
      });
      orderedIdx.forEach((idx, k) => {
        if (idx === this.refIdx) return;
        if (grids[k]) {
          this._sampledCache.set(idx, { align, gen: gens.get(idx), optsKey, texels: Float32Array.from(grids[k].texels), stages: grids[k].stages ?? null });
        } else {
          this._sampledCache.set(idx, { align, gen: gens.get(idx), optsKey, failed: true });
        }
      });
    })();
    this._sampledInflight = promise;
    try {
      await promise;
    } catch (err) {
      // Negative-cache the stale set so renders fall back to seed grids
      // instead of retrying a failing compute on every frame.
      for (const idx of stale) this._sampledCache.set(idx, { align, gen: gens.get(idx), optsKey, failed: true });
      throw err;
    } finally {
      if (this._sampledInflight === promise) this._sampledInflight = null;
    }
    return assemble();
  }

  /**
   * Set the display plan and compute its refined grids (integer aligners are
   * already the session grids — nothing to do). Called by main.js during the
   * inspection load, while the progress bar is still up: the refined compute
   * (per-frame CPU solves for the affine aligners) must not block the first
   * inspector render. Returns whether a refined compute was needed. Throws
   * propagate; the display maps keep their own seed-grid fallbacks.
   */
  async prewarmDisplayGrids(plan, { onProgress = null } = {}) {
    this.setDisplayPlan(plan);
    const align = plan?.align;
    if (!align || align === 'pyramid' || align === 'pyramid+edgePrior' || align === 'pyramid+slimsamEmb') return false;
    await this._roundedDisplayTexelsMap(onProgress);
    await this._floatDisplayTexelsMap(onProgress);
    return true;
  }

  async _roundedDisplayTexelsMap(onProgress = null) {
    const align = this.displayPlan?.align;
    const key = `${align}|v${this._displayGridVersion}`;
    if (!this._displayGridPromise || this._displayGridPromise.key !== key) {
      const promise = (async () => {
        // Shared float refined grids (see _refinedSampledTexelsMap), seeded
        // from the mesh-BASE texels; re-apply the mesh specs over the
        // refined-original result (the displayed grid is the selected
        // aligner's alignment with the mesh warp overriding it — not a
        // re-refinement of the mesh-warped seed). Rounding matches the
        // former floatGrids:false pass exactly: round the refined texels,
        // apply specs, round the result (roundTexels is a no-op copy-back
        // on the already-integer no-spec path).
        const sampled = await this._refinedSampledTexelsMap(onProgress);
        const map = new Map();
        for (const [idx, tex] of sampled) {
          map.set(idx, roundTexels(this._applyMeshWarpSpecs(roundTexels(tex), idx, { round: true })));
        }
        this._displayTexelsByIdx = map;
        return map;
      })();
      this._displayGridPromise = { key, promise };
    }
    return this._displayGridPromise.promise;
  }

  /** Texels the Warped/Alignment views should use for a frame (rounded for
   *  float/affine-local display plans, session grids otherwise). */
  async displayTexels(idx) {
    const f = this.frame(idx);
    if (!f || f.isRef) return f?.texels ?? null;
    const align = this.displayPlan?.align;
    // Integer-grid aligners ARE their display grids — no rounding pass.
    // (Seeded sessions switched to a non-affine-first pyramid-family plan
    // recompute the plain pyramid grids lazily; see _seededSessionIsDisplay.)
    if (!align || align === 'pyramid' || align === 'pyramid+edgePrior' || align === 'pyramid+slimsamEmb') {
      if (this.seededSessionAlign && !this._seededSessionIsDisplay()) {
        try {
          const tex = await this._pyramidDisplayTexels(idx, { round: true });
          return tex ?? f.texels;
        } catch (err) {
          console.warn('pyramid display alignment failed (seeded session); showing session grid', err);
          return f.texels;
        }
      }
      return f.texels;
    }
    try {
      const map = await this._roundedDisplayTexelsMap();
      return map.get(idx) ?? f.texels;
    } catch (err) {
      console.warn(`rounded display alignment failed (${align}); showing seed grid`, err);
      return f.texels;
    }
  }

  /** Float twin of _roundedDisplayTexelsMap: the same refined grids WITHOUT
   *  the integer rounding, for the subpixel Warped view (warpRgbaWindow).
   *  Derived from the shared sampled cache (one refined compute per plan
   *  version; the rounded map stays the integer-kernel source — both are
   *  invalidated together). */
  async _floatDisplayTexelsMap(onProgress = null) {
    const align = this.displayPlan?.align;
    const key = `${align}|v${this._displayGridVersion}`;
    if (!this._floatDisplayGridPromise || this._floatDisplayGridPromise.key !== key) {
      const promise = (async () => {
        const sampled = await this._refinedSampledTexelsMap(onProgress);
        const map = new Map();
        // Copy before the spec pass so the shared sampled arrays are never
        // aliased/mutated through this map (specs copy anyway; the no-spec
        // path returns its input as-is).
        for (const [idx, tex] of sampled) map.set(idx, this._applyMeshWarpSpecs(Float32Array.from(tex), idx));
        this._displayFloatTexelsByIdx = map;
        return map;
      })();
      this._floatDisplayGridPromise = { key, promise };
    }
    return this._floatDisplayGridPromise.promise;
  }

  /** Float display texels for the subpixel Warped view: session grids for
   *  integer aligners (float when mesh-warped), unrounded refined grids
   *  otherwise. Falls back to the session grid on compute failure. */
  async displayFloatTexels(idx) {
    const f = this.frame(idx);
    if (!f || f.isRef) return f?.texels ?? null;
    const align = this.displayPlan?.align;
    if (!align || align === 'pyramid' || align === 'pyramid+edgePrior' || align === 'pyramid+slimsamEmb') {
      if (this.seededSessionAlign && !this._seededSessionIsDisplay()) {
        try {
          const tex = await this._pyramidDisplayTexels(idx, { round: false });
          return tex ?? f.texels;
        } catch (err) {
          console.warn('pyramid float display alignment failed (seeded session); showing session grid warp', err);
          return f.texels;
        }
      }
      return f.texels;
    }
    try {
      const map = await this._floatDisplayTexelsMap();
      return map.get(idx) ?? f.texels;
    } catch (err) {
      console.warn(`float display alignment failed (${align}); showing seed grid warp`, err);
      return f.texels;
    }
  }

  /** Synchronous peek at the FLOAT display texels (cursor-shift readout):
   *  the unrounded refined map once computed, else the session grid. */
  displayFloatTexelsCached(idx) {
    const f = this.frame(idx);
    if (!f || f.isRef) return f?.texels ?? null;
    return this._displayFloatTexelsByIdx?.get(idx) ?? f.texels;
  }

  // ---------------------------------------------------------- alignment stages
  // Per-phase alignment grids for the Alignment tab's stage slider, in
  // execution order: [global affine] → per pyramid level (upsampled+
  // corrected, then candidate pick) → refinement iterations (srLK / GN /
  // sampled affine fit). Stages are the PRE-refinement, PRE-mesh originals
  // captured during inspection / the refined display compute (native
  // resolution, host arrays, ~1.3× one final grid per frame); the slider's
  // last position is the current display alignment (mesh applied), which
  // is NOT part of this list. Empty when nothing was captured (e.g. a
  // hand-built session) — the slider then offers only the final position.

  /** Ordered stage descriptors for a frame under the current display plan
   *  (synchronous peek; refined stages appear once the refined compute has
   *  populated the sampled cache). Each entry gains `label` and
   *  `scaleToL0` (multiplier from the stage's native texel units to
   *  level-0 px) on first sight. */
  stageListFor(idx) {
    const f = this.frame(idx);
    if (!f || f.isRef) return [];
    const align = this.displayPlan?.align ?? null;
    const refineEntry = this._sampledCache.get(idx);
    const refineStages = (refineEntry && !refineEntry.failed && refineEntry.align === align
      && refineEntry.gen === (f.seedGen ?? 0)
      && refineEntry.optsKey === this._refinedOptsKey()) ? (refineEntry.stages ?? null) : null;
    let base = null;
    if (!align || align === 'pyramid' || align === 'pyramid+edgePrior' || align === 'pyramid+slimsamEmb') {
      base = (this.seededSessionAlign && !this._seededSessionIsDisplay())
        ? (this._pyramidStagesCache.get(idx) ?? null)
        : (f.stages ?? null);
    } else {
      base = f.stages ?? null;
    }
    // A seeded-compute stage chain (starts with the affine seed) describes
    // the whole alignment for its aligner — it replaces the session base.
    // The temporalPrior chain likewise replaces the base: its pyramid
    // stages ARE that aligner's search (the base stages are the stock
    // session search it supersedes).
    const list = refineStages?.some((s) => s.kind === 'affine' || s.kind === 'temporalPick' || s.kind === 'temporalCorrected')
      ? refineStages
      : [...(base ?? []), ...(refineStages ?? [])];
    for (const s of list) {
      if (s.label === undefined) s.label = InspectionSession._stageLabel(s);
      if (s.scaleToL0 === undefined) s.scaleToL0 = this._stageScaleToL0(s);
    }
    return list;
  }

  static _stageLabel(s) {
    switch (s.kind) {
      case 'affine': return 'global affine';
      case 'corrected': return `pyramid level ${s.level} · upsampled+corrected`;
      case 'pick': return `pyramid level ${s.level} · candidates`;
      case 'temporalCorrected': return `pyramid level ${s.level} · temporal prior, upsampled+corrected`;
      case 'temporalPick': return `pyramid level ${s.level} · temporal-prior search`;
      case 'srLK': return `LK iteration ${s.iter}`;
      case 'gnRefine': return `GN iteration ${s.iter}`;
      case 'probLK': return `probabilistic LK level ${s.level}`;
      case 'probLKChainPrior': return 'probLK chain prior';
      case 'probLKSeed': return 'probLK seed (smoothed)';
      case 'pyramid+affineLocal': return 'affine/local fit';
      case 'pyramid+globalAffine': return 'global affine fit';
      default: return String(s.kind ?? 'stage');
    }
  }

  /** Multiplier from a stage's native texel units to level-0 px. Captured
   *  pyramid stages carry `unitCum` — the cumulative downscale of the
   *  pixels their texels are expressed in. This matters for 'corrected'
   *  stages: the upsampler copies parent-level vectors verbatim, so those
   *  texels are in PARENT-level px (unitCum of level+1), not this level's —
   *  scaling them as this level's px would halve their displayed magnitude
   *  (visible as a brightness dip at every corrected stop). Refined stages
   *  are already level-0 units. */
  _stageScaleToL0(s) {
    const ds = this.alignmentSetup?.downscaleFactorArray;
    if (!ds) return 1;
    if (s.unitCum != null) return s.unitCum / ds[0];
    if (s.kind !== 'affine' && s.kind !== 'corrected' && s.kind !== 'pick') return 1;
    if (s.level == null || s.level < 0 || s.level >= ds.length) return 1;
    // untagged fallback: corrected stages are parent-level units
    const li = s.kind === 'corrected' ? Math.min(s.level + 1, ds.length - 1) : s.level;
    let cum = 1;
    for (let i = 0; i <= li; i++) cum *= ds[i];
    return cum / ds[0];
  }

  /** probLK scalar debug grids {w,h,uncertainty,conf,edgeE} for a frame
   *  (from the refined compute's captured stages), or null. */
  probDebugFor(idx) {
    const align = this.displayPlan?.align;
    if (align !== 'pyramid+probLK') return null;
    const entry = this._sampledCache.get(idx);
    if (!entry || entry.failed || entry.align !== align || entry.optsKey !== this._refinedOptsKey()) return null;
    return entry.stages?.probDebug ?? null;
  }

  /** Level-0-sized Float32 texels for one stage (nearest-upsampled from
   *  its native grid, scaled to level-0 px), cached on the stage object. */
  stageDisplayTexels(idx, stageIdx) {
    const s = this.stageListFor(idx)[stageIdx];
    if (!s) return null;
    if (s._l0) return s._l0;
    const tw = this.tileInfo.w, th = this.tileInfo.h;
    if (!tw || !th || !s.w || !s.h) return null;
    const out = new Float32Array(tw * th * 2);
    const scale = s.scaleToL0 ?? 1;
    for (let y = 0; y < th; y++) {
      const sy = Math.min(s.h - 1, Math.floor((y + 0.5) * s.h / th));
      for (let x = 0; x < tw; x++) {
        const sx = Math.min(s.w - 1, Math.floor((x + 0.5) * s.w / tw));
        const so = (sy * s.w + sx) * 2, oo = (y * tw + x) * 2;
        out[oo] = s.texels[so] * scale;
        out[oo + 1] = s.texels[so + 1] * scale;
      }
    }
    s._l0 = out;
    return out;
  }

  /** Synchronous peek for thumbnails: rounded texels once computed, else seed. */
  displayTexelsCached(idx) {
    const f = this.frame(idx);
    if (!f || f.isRef) return f?.texels ?? null;
    return this._displayTexelsByIdx?.get(idx) ?? f.texels;
  }

  async displayGridBufferFor(idx) {
    const f = this.frame(idx);
    if (!f || f.isRef) return this.gridBufferFor(idx);
    const align = this.displayPlan?.align;
    if (!align || align === 'pyramid' || align === 'pyramid+edgePrior' || align === 'pyramid+slimsamEmb') {
      if (this.seededSessionAlign && !this._seededSessionIsDisplay()) {
        let buf = this._pyramidGridBuffers.get(idx);
        if (buf) return buf;
        const texels = await this.displayTexels(idx);
        buf = this.gpu.storageFromData(`align-pyramid-${idx}`, roundTexels(texels));
        const existing = this._pyramidGridBuffers.get(idx);
        if (existing) { buf.destroy(); return existing; }
        this._pyramidGridBuffers.set(idx, buf);
        return buf;
      }
      return this.gridBufferFor(idx);
    }
    let buf = this._displayGridBuffers.get(idx);
    if (buf) return buf;
    const texels = await this.displayTexels(idx);
    buf = this.gpu.storageFromData(`align-display-${idx}`, texels);
    const existing = this._displayGridBuffers.get(idx);
    if (existing) { buf.destroy(); return existing; }
    this._displayGridBuffers.set(idx, buf);
    return buf;
  }

  /** Recompute warped/difference calibration data under the display plan. */
  async recalibrateAllForDisplayPlan() {
    if (this.destroyed) return;
    for (const f of this.comparisonFrames()) {
      if (this.destroyed) return;
      await this.recalibrateFrame(f.idx);
    }
  }

  constantGridBuffer(dx, dy) {
    const n = this.tileInfo.w * this.tileInfo.h;
    const data = new Int32Array(n * 2);
    for (let i = 0; i < n; i++) { data[2 * i] = dx; data[2 * i + 1] = dy; }
    return this.gpu.storageFromData('align-constant', data);
  }

  /**
   * The warped (aligned) comparison texture of one frame, cropped to the original frame —
   * port of InspectionSession.aligned_texture(for:). The caller owns the returned plane
   * (the reference frame returns the retained refCropped, which must NOT be destroyed).
   */
  async alignedPlane(idx, gridTexels = null) {
    const f = this.frame(idx);
    if (f.isRef) return this.refCropped;
    const compPadded = await prepareFrame(this.gpu, this.framesIn[idx], this.padX, this.padY);
    // the shared warpPlane picks warp_bayer (Bayer bilinear) or warp_xtrans (X-Trans
    // diamond-weight tile warp) exactly like the merge pipelines do
    const geometry = alignmentGridGeometry(
      Math.floor((this.width + 2 * this.padX) / (this.tileInfo.downscale ?? 2)),
      Math.floor((this.height + 2 * this.padY) / (this.tileInfo.downscale ?? 2)),
      this.alignmentSetup?.downscaleFactorArray ?? [this.tileInfo.downscale ?? 2, 2],
      [this.tileInfo.tileSize, this.tileInfo.tileSize]);
    // gridTexels (Alignment stage slider, Warped tab): warp by that phase's
    // captured grid (rounded for the integer mosaic warp kernels) instead
    // of the final display grid
    let stageBuf = null;
    let gridPlane;
    if (gridTexels) {
      stageBuf = this.gpu.storageFromData('align-stage-grid', roundTexels(gridTexels));
      gridPlane = new Plane(stageBuf, this.tileInfo.w, this.tileInfo.h);
    } else {
      gridPlane = new Plane(await this.displayGridBufferFor(idx), this.tileInfo.w, this.tileInfo.h);
    }
    const out = warpPlane(this.gpu, compPadded, gridPlane, geometry);
    stageBuf?.destroy();
    const aligned = crop(this.gpu, out, this.padX, this.padY);
    compPadded.buf.destroy();
    out.buf.destroy();
    return aligned;
  }

  /** Integer avg-pool + readback of a plane (pool must divide both dimensions; Swift's pooled_values). */
  async pooledPlane(plane, pool) {
    const outW = plane.w / pool, outH = plane.h / pool;
    const pooled = avgPool(this.gpu, new Plane(plane.buf, plane.w, plane.h), pool, 0.0);
    const raw = await this.gpu.readBack(pooled.buf, outW * outH * 4);
    pooled.buf.destroy();
    return { values: new Float32Array(raw), width: outW, height: outH };
  }

  /** Largest pool size ≤ preferred that divides both dimensions (Swift's pooled_values choice). */
  static pickPool(plane, preferred = 4) {
    for (let c = preferred; c >= 1; c--) {
      if (plane.w % c === 0 && plane.h % c === 0) return c;
    }
    return 1;
  }

  async ensureRefPooled() {
    if (this.refPooled) return this.refPooled;
    const pool = InspectionSession.pickPool(this.refCropped, 4);
    const pooled = await this.pooledPlane(this.refCropped, pool);
    this.refPooled = pooled;
    let max = 0, sum = 0;
    for (const v of pooled.values) { if (v > max) max = v; sum += v; }
    this.refMax = max;
    this.refPooledMean = sum / pooled.values.length;
    return pooled;
  }

  /** Brightness match of frame idx to the reference (global least squares, cached). */
  async globalMatch(idx) {
    const cached = this.matchCache.get(idx);
    if (cached) return cached;
    await this.ensureRefPooled();
    const aligned = await this.alignedPlane(idx);
    const pool = InspectionSession.pickPool(this.refCropped, 4);
    const pooled = await this.pooledPlane(aligned, pool);
    if (!this.frame(idx).isRef) aligned.buf.destroy(); // the ref returns the retained refCropped
    const match = brightnessMatchValues(this.refPooled.values, pooled.values);
    this.matchCache.set(idx, match);
    return match;
  }

  /**
   * Robust brightness match fitted on the pooled pixels inside the current
   * subject ({kind:'mask',mask}|{kind:'box',roi}), so the fit describes the
   * subject the user chose instead of the global image (whose moving content
   * and occlusions would otherwise bias a global fit). Replaces the old
   * anchor-window local fit. Returns null (caller falls back to the global
   * fit) for no subject or fewer than 16 subject samples.
   */
  async subjectMatch(idx, subject) {
    if (!subject) return null;
    await this.ensureRefPooled();
    const aligned = await this.alignedPlane(idx);
    const pool = InspectionSession.pickPool(this.refCropped, 4);
    const pooled = await this.pooledPlane(aligned, pool);
    if (!this.frame(idx).isRef) aligned.buf.destroy(); // the ref returns the retained refCropped
    const { values: comp, width, height } = pooled;
    const ref = this.refPooled.values;

    // restrict the scan to the subject's pooled-pixel bbox first
    let px0 = 0, py0 = 0, px1 = width, py1 = height;
    const clampPx = (v, hi) => Math.min(hi, Math.max(0, v));
    if (subject.kind === 'box' && subject.roi) {
      const n = normalizeRoi(subject.roi);
      px0 = clampPx(Math.floor(n.x0 * width), width); px1 = clampPx(Math.ceil(n.x1 * width), width);
      py0 = clampPx(Math.floor(n.y0 * height), height); py1 = clampPx(Math.ceil(n.y1 * height), height);
    } else if (subject.kind === 'mask' && subject.mask) {
      const bb = subject.mask.bbox;
      if (bb && (bb.x1 > bb.x0 || bb.y1 > bb.y0)) {
        px0 = clampPx(Math.floor(bb.x0 * width), width); px1 = clampPx(Math.ceil(bb.x1 * width), width);
        py0 = clampPx(Math.floor(bb.y0 * height), height); py1 = clampPx(Math.ceil(bb.y1 * height), height);
      }
    } else {
      return null;
    }
    if (px1 <= px0 || py1 <= py0) return null;

    let refSamples = [];
    let compSamples = [];
    for (let y = py0; y < py1; y++) {
      const fy = (y + 0.5) / height;
      const row = y * width;
      for (let x = px0; x < px1; x++) {
        if (subject.kind === 'mask' && !maskAt(subject.mask, (x + 0.5) / width, fy)) continue;
        const i = row + x;
        refSamples.push(ref[i]);
        compSamples.push(comp[i]);
      }
    }
    if (refSamples.length < 16) return null;

    let meanRef = 0;
    for (const v of refSamples) meanRef += v;
    meanRef /= refSamples.length;
    // cap the number of samples for the (gain × offset) inlier search
    if (refSamples.length > 4096) {
      const step = (refSamples.length / 4096 | 0) + 1;
      refSamples = refSamples.filter((_, i) => i % step === 0);
      compSamples = compSamples.filter((_, i) => i % step === 0);
    }
    const tolerance = Math.max(0.01, 0.04 * meanRef);
    const fit = robustBrightnessMatchValues(refSamples, compSamples, tolerance);
    return { ...fit, count: refSamples.length };
  }

  /** Mean of an f32 plane via the two-stage sum kernels (array length must be ≤ ~2^31). */
  async planeMean(plane) {
    const value = await sumToScalar(this.gpu, plane);
    return value / (plane.w * plane.h);
  }

  /** Brightest integer-pooled pixel of a plane (fallback white point before calibration). */
  async planeMaxPooled(plane, preferredPool = 4) {
    const pool = InspectionSession.pickPool(plane, preferredPool);
    const pooled = await this.pooledPlane(plane, pool);
    let max = 0;
    for (const v of pooled.values) if (v > max) max = v;
    return max;
  }

  // ------------------------------------------------------------------- calibration

  /**
   * Build the downsampled per-frame data (warped + difference), warm the brightness-match
   * cache and measure the shared difference scale (median frame mean difference). Port of
   * InspectorModel.start_background_work. Idempotent; yields to the GPU between frames.
   * The optional isCancelled callback (returning true) stops the pass early.
   */
  async calibrate(onProgress, isCancelled = null) {
    if (this.calibrating) return;
    this.calibrating = true;
    try {
      if (this.destroyed) return;
      await this.ensureRefPooled();
      const refValues = this.refPooled.values;
      const pool = InspectionSession.pickPool(this.refCropped, 4);
      const ref48 = downsampleValues(refValues, this.refPooled.width, this.refPooled.height);
      this.refThumbnailData = { ...ref48, max: this.refMax };

      const comparisons = this.comparisonFrames();
      const means = [];
      for (let n = 0; n < comparisons.length; n++) {
        const idx = comparisons[n].idx;
        const aligned = await this.alignedPlane(idx);
        const pooled = await this.pooledPlane(aligned, pool);
        aligned.buf.destroy();

        let warpedMax = 0;
        for (const v of pooled.values) if (v > warpedMax) warpedMax = v;

        // brightness match and per-pixel difference, computed on the pooled values
        const match = brightnessMatchValues(refValues, pooled.values);
        this.matchCache.set(idx, match);
        const diffValues = new Float32Array(pooled.values.length);
        let diffSum = 0;
        for (let i = 0; i < pooled.values.length; i++) {
          const d = Math.abs(refValues[i] - (match.gain * pooled.values[i] + match.offset));
          diffValues[i] = d;
          diffSum += d;
        }
        const data = {
          warped48: downsampleValues(pooled.values, pooled.width, pooled.height),
          diff48: downsampleValues(diffValues, pooled.width, pooled.height),
          diff192: downsampleValues(diffValues, pooled.width, pooled.height, 192),
          diffMean: diffSum / pooled.values.length,
          warpedMax,
        };
        this.frameData.set(idx, data);
        means.push(data.diffMean);

        this.calibrationProgress = n + 1;
        const cancelled = onProgress?.({ frame: n + 1, total: comparisons.length }) === true;
        if (cancelled || this.destroyed) return;
        // let the GPU + UI breathe between frames
        await this.device.queue.onSubmittedWorkDone();
      }

      this.medianDiffMean = medianOfSorted(means.slice().sort((a, b) => a - b));
      this.calibrated = true;
    } finally {
      this.calibrating = false;
    }
  }

  // ------------------------------------------------------ merge-robustness masks
  // The inspector's Robustness view: the keep/discard weights each merge algorithm
  // derives per comparison frame, computed on demand from the session's retained
  // alignment grids (the same grids the merge reuses). All three algorithms produce a
  // [0,1] weight image: spatial = per-Bayer-quad merge weight (gray), frequency =
  // per-merge-tile mismatch weight (gray, tile resolution), super-resolution = the
  // paper's monochrome robustness R̂ (channel-summed color distance) after motion
  // prior + erosion (gray).

  // (version segment = the frame's robustness-override edit counter, so a
  // painted edit naturally misses the cache; idx stays last for the
  // endsWith(|idx) invalidation used by refinement)
  maskKey(algorithm, noiseReduction, idx) {
    const v = this.framesIn?.[idx]?.robustnessOverride?.version ?? 0;
    return `${algorithm}|${noiseReduction}|r${v}|${idx}`;
  }

  /** Drop cached robustness masks for one frame (override edited). */
  invalidateRobustness(idx) {
    for (const key of [...this.maskCache.keys()]) {
      if (key.endsWith(`|${idx}`)) this.maskCache.delete(key);
    }
  }

  /** The frame's painted robustness override (framesIn records), or null. */
  robustnessOverrideFor(idx) {
    return this.framesIn?.[idx]?.robustnessOverride ?? null;
  }

  /** Cached mask entry or null (used by the frame-list thumbnails, which render synchronously).
   *  In-flight entries are promises (maskFor dedup) — treated as misses here. */
  peekMask(idx, algorithm, noiseReduction) {
    const entry = this.maskCache.get(this.maskKey(algorithm, noiseReduction, idx));
    return entry && entry.rgba ? entry : null;
  }

  /**
   * The robustness mask of one comparison frame for the given merge algorithm.
   * Returns { rgba, width, height, kind: 'gray'|'rgb'|'tile'|'ref', mean, ...extras }.
   */
  async maskFor(idx, { algorithm, noiseReduction }) {
    const key = this.maskKey(algorithm, noiseReduction, idx);
    const hit = this.maskCache.get(key);
    if (hit) {
      this.maskCache.delete(key);
      this.maskCache.set(key, hit); // LRU touch
      return hit;
    }
    if (!this.frame(idx) || this.frame(idx).isRef) {
      // the reference joins the merge with weight 1 everywhere
      const rgba = new Uint8ClampedArray(8 * 6 * 4).fill(255);
      return { rgba, width: 8, height: 6, kind: 'ref', mean: 1 };
    }
    if (!this.alignmentSetup) {
      throw new Error('mask view needs the alignment setup (session created by performInspection)');
    }
    // Cache the in-flight PROMISE (dedup): a render and a neighbour prefetch
    // for the same frame share one compute instead of queueing it twice.
    const promise = (async () => {
      try {
        return algorithm === 'hq' ? await this._maskFrequency(idx)
          : algorithm === 'sr' ? await this._maskSuperres(idx, noiseReduction)
            : await this._maskSpatial(idx, noiseReduction);
      } catch (err) {
        // Session destroyed / SR state invalidated mid-build (e.g. reference
        // frame changed while the mask was computing): the caller is showing
        // a newer session by now, so hand back a placeholder instead of
        // dispatching against destroyed buffers (and don't retain it).
        if (err?.staleSession) {
          if (this.maskCache.get(key) === promise) this.maskCache.delete(key);
          const rgba = new Uint8ClampedArray(8 * 6 * 4).fill(255);
          return { rgba, width: 8, height: 6, kind: 'ref', mean: 1 };
        }
        throw err;
      }
    })();
    this.maskCache.set(key, promise);
    // Entries are tile-sized (except SR guide-res ~6 MB): the desktop cap
    // covers the ±10 neighbour working set so opacity-mode scrubs hit.
    while (this.maskCache.size > (this._developCacheCap > 3 ? 32 : 6)) this.maskCache.delete(this.maskCache.keys().next().value);
    // Settle the cache entry to the built mask so synchronous peekers
    // (frame-list thumbnails) can use it without awaiting.
    promise.then((built) => {
      if (this.maskCache.get(key) === promise) this.maskCache.set(key, built);
    }).catch(() => { if (this.maskCache.get(key) === promise) this.maskCache.delete(key); });
    return promise;
  }

  static clamp01(v) { return Math.min(Math.max(v, 0), 1); }

  /** Weight values → gray RGBA (v = 255·weight). Returns the bitmap plus the mean weight. */
  static grayMaskBitmap(values, width, height) {
    const rgba = new Uint8ClampedArray(values.length * 4);
    let sum = 0;
    for (let i = 0; i < values.length; i++) {
      const w = InspectionSession.clamp01(values[i]);
      const v = Math.round(w * 255);
      rgba[i * 4] = rgba[i * 4 + 1] = rgba[i * 4 + 2] = v;
      rgba[i * 4 + 3] = 255;
      sum += w;
    }
    return { rgba, width, height, mean: sum / values.length };
  }

  // ---- spatial (fast) pipeline: blur → color difference → compute_merge_weight ----

  async _spatialRefState() {
    if (this._spatialRef) return this._spatialRef;
    const mosaic = this.tileInfo.downscale ?? 2; // = the alignment pyramid base
    // provider chain identical to alignMergeSpatial (buildSpatialRefState)
    this._spatialRef = await buildSpatialRefState(this.gpu, this.refCropped, mosaic);
    return this._spatialRef;
  }

  async _maskSpatial(idx, noiseReduction) {
    const st = await this._spatialRefState();
    const aligned = await this.alignedPlane(idx);
    const { weight, robustness } = computeSpatialWeight(this.gpu, st, aligned, noiseReduction);
    if (!this.frame(idx).isRef) aligned.buf.destroy();
    const wW = weight.w, wH = weight.h;
    const ov = this.robustnessOverrideFor(idx);
    if (!ov) {
      // GPU-quantize the full-res weights to packed gray RGBA (the JS
      // grayMaskBitmap loop over ~24M samples cost ~35 ms/frame).
      try {
        const qBuf = this.gpu.zeros('spatial-mask-q', wW * wH * 4);
        try {
          this.gpu.dispatch('quantize_f32_gray',
            [{ buffer: weight.buf }, { buffer: qBuf },
             { buffer: packUniforms(['i32', 'i32'], [wW, wH]) }],
            groups(wW, wH));
          const rgba = new Uint8ClampedArray(await this.gpu.readBack(qBuf, wW * wH * 4));
          weight.buf.destroy();
          let sum = 0, n = 0;
          for (let i = 0; i < wW * wH; i += 16) { sum += rgba[i * 4]; n++; }
          return { rgba, width: wW, height: wH, kind: 'gray', mean: n ? (sum / n) / 255 : 0, noiseSd: st.noiseSd, robustness, robustEdited: false };
        } finally {
          qBuf.destroy();
        }
      } catch (err) {
        console.warn('GPU spatial-mask quantize failed; using CPU conversion', err);
      }
    }
    const f32 = new Float32Array(await this.gpu.readBack(weight.buf, weight.size));
    weight.buf.destroy();
    applyRobustnessToWeights(f32, ov, wW, wH);
    return { ...InspectionSession.grayMaskBitmap(f32, wW, wH), kind: 'gray', noiseSd: st.noiseSd, robustness, robustEdited: !!ov?.painted };
  }

  // ---- frequency (higher quality) pipeline: canvas → RMS → abs-diff → mismatch ----

  async _frequencyRefState() {
    if (this._freqRef) return this._freqRef;
    this._freqRef = await buildFrequencyMaskState(this.gpu, this.framesIn[this.refIdx], {
      width: this.width, height: this.height, padX: this.padX, padY: this.padY,
      alignmentSetup: this.alignmentSetup,
    });
    return this._freqRef;
  }

  async _maskFrequency(idx) {
    const st = await this._frequencyRefState();
    const compPadded = await prepareFrame(this.gpu, this.framesIn[idx], this.padX, this.padY);
    // st.nTilesX/Y are the frequency merge-tile grid; the warp grid geometry carries the
    // (smaller) alignment tile grid the session's retained grids live on
    const alignedPadded = warpPlane(this.gpu, compPadded,
      new Plane(await this.displayGridBufferFor(idx), st.geometry.nTilesX, st.geometry.nTilesY), st.geometry);
    compPadded.buf.destroy();
    const compCanvas = placeF32(this.gpu, alignedPadded, st.canvasW, st.canvasH, st.placeOx, st.placeOy);
    alignedPadded.buf.destroy();
    const compRGBA = convertToRGBA(this.gpu, compCanvas);
    compCanvas.buf.destroy();
    const mismatch = await computeFrequencyMismatch(this.gpu, st.refRGBA, compRGBA, st.rms,
      { x: st.nTilesX, y: st.nTilesY }, ITERATION_SHIFTS[0]);
    compRGBA.buf.destroy();
    const f32 = new Float32Array(await this.gpu.readBack(mismatch.buf, mismatch.size));
    const meanMismatch = mismatch.meanMismatch;
    mismatch.buf.destroy();
    // the keep/discard weight merge_frequency_domain derives from the normalized mismatch
    const weights = new Float32Array(f32.length);
    for (let i = 0; i < f32.length; i++) weights[i] = frequencyMismatchWeight(f32[i]);
    const ov = this.robustnessOverrideFor(idx);
    applyRobustnessToWeights(weights, ov, st.nTilesX, st.nTilesY);
    return { ...InspectionSession.grayMaskBitmap(weights, st.nTilesX, st.nTilesY), kind: 'tile', meanMismatch, robustEdited: !!ov?.painted };
  }

  // ---- super-resolution: guide → noise fit → LK flow → motion prior → R̂ → erosion ----

  /** Reference-side SR state: guide, noise fit (σ² = α·μ + β), stats, LK gradients/Hessian.
   *  `t` (robust threshold) follows NR (srRobustTFromNR) — a scalar on the
   *  cached state, updated in place when NR changes (planes unaffected). */
  async _superresRefState(noiseReduction = 13) {
    if (this._srRef) {
      this._srRef.t = srRobustTFromNR(noiseReduction);
      return this._srRef;
    }
    const a = this.alignmentSetup;
    const ref = this.framesIn[this.refIdx];
    const W = this.width, H = this.height;
    const downscale = a.downscaleFactorArray[0]; // mosaic width — the level-0 base
    const blackMean = Math.max(0, ref.blackLevel.reduce((x, y) => x + y, 0) / ref.blackLevel.length);
    const white = ref.whiteLevel > 0 ? ref.whiteLevel : 65535;
    const mosaic = ref.mosaic ?? 2;
    const cfa = Array.isArray(ref.cfa) && ref.cfa.length === mosaic * mosaic ? ref.cfa : null;
    if (!cfa && mosaic === 2) cfa = [0, 1, 1, 2]; // Bayer default (merge_superres parity)
    if (!cfa) throw new Error('inspection: super-res mask needs the mosaic² CFA pattern');
    const guideBlock = srGuideBlock(mosaic);
    const gw = Math.floor(W / guideBlock), gh = Math.floor(H / guideBlock);
    const nTilesX = this.tileInfo.w, nTilesY = this.tileInfo.h;
    const tile = this.tileInfo.tileSize; // level-0 px, same value the merge passes
    // tile pitch in sensor px for the grid lookups — merge_superres parity
    // (Bayer: tile size; X-Trans: mosaic·tile/2 = warp_xtrans node spacing)
    const tileSensor = (tile * mosaic) / 2;
    // LK planes at guideBlock px (merge parity): tile window scaled into
    // LK-plane px; seed flow scales by downscale/guideBlock (see merge_superres)
    const lkTile = (tile * downscale) / guideBlock;

    const gen = this._srRefGen;
    const built = await buildSrMaskRefState(this.gpu, ref, {
      padX: this.padX, padY: this.padY, nTilesX, nTilesY, lkTile, tileSensor, downscale, guideBlock, mosaic, cfa,
      noiseReduction,
    });
    if (this.destroyed || gen !== this._srRefGen) {
      for (const p of [built.refL0, built.refL0Raw, built.refGrad, built.hess,
                       built.refMeans, built.refVars]) p?.buf?.destroy();
      const err = new Error('super-res mask state superseded'); err.staleSession = true; throw err;
    }
    this._srRef = built;
    this._srRef.tile = tile; // retained-shape field used by diag helpers
    return this._srRef;
  }

  async _maskSuperres(idx, noiseReduction = 13) {
    const gen = this._srRefGen;
    const st = await this._superresRefState(noiseReduction);
    const comp = this.framesIn[idx];
    const blackMean = Math.max(0, comp.blackLevel.reduce((x, y) => x + y, 0) / comp.blackLevel.length);
    const compPadded = await prepareFrame(this.gpu, comp, this.padX, this.padY);
    if (this.destroyed || gen !== this._srRefGen || st !== this._srRef) {
      compPadded.buf.destroy();
      const err = new Error('super-res mask superseded'); err.staleSession = true; throw err;
    }
    const compL0 = avgPool(this.gpu, compPadded, st.guideBlock, blackMean);

    // the merge refines the (reused) integer inspection grids with 3 LK iterations —
    // the shared provider, so the mask shows the flow the merge actually uses
    let flow = intGridPlaneToFloatFlow(this.gpu,
      new Plane(this.gridBufferFor(idx), st.nTilesX, st.nTilesY),
      st.downscale / st.guideBlock, 'sr-grid');
    flow = refineFlowLK(this.gpu, st, compL0, flow,
      { lkTile: st.lkTile, lkRatio: st.downscale / st.guideBlock,
        });
    compL0.buf.destroy();

    // motion prior + monochrome robustness + erosion (shared trust provider)
    const robEroded = computeSrTrust(this.gpu, st, compPadded, flow,
      { W: this.width, H: this.height, mosaic: st.mosaic, cfa: st.cfa,
        slopeRobustness: !!this.srOptions?.srSlopeRobustness, slopeK: this.srOptions?.srSlopeK ?? 0.1 });
    flow.buf.destroy();
    compPadded.buf.destroy();
    const count = st.gw * st.gh;
    const ov = this.robustnessOverrideFor(idx);
    let robDestroyed = false;
    const destroyRob = () => { if (!robDestroyed) { robDestroyed = true; robEroded.buf.destroy(); } };
    // Fast path (no painted override): quantize vec4 -> packed gray RGBA on
    // GPU and read that back directly (count*4 bytes; was a 98MB vec4
    // readback + two 6M-iteration JS loops). Mean is a sampled estimate
    // (display stat only).
    if (!ov) {
      try {
        const qBuf = this.gpu.zeros('sr-mask-q', count * 4);
        try {
          this.gpu.dispatch('mask_quantize',
            [{ buffer: robEroded.buf }, { buffer: qBuf },
             { buffer: packUniforms(['i32', 'i32'], [st.gw, st.gh]) }],
            groups(st.gw, st.gh));
          const rgba = new Uint8ClampedArray(await this.gpu.readBack(qBuf, count * 4));
          destroyRob();
          let sum = 0, n = 0;
          for (let i = 0; i < count; i += 16) { sum += rgba[i * 4]; n++; }
          return { rgba, width: st.gw, height: st.gh, kind: 'gray', mean: n ? (sum / n) / 255 : 0, robustEdited: false };
        } finally {
          qBuf.destroy();
        }
      } catch (err) {
        console.warn('GPU sr-mask quantize failed; falling back to channel extract', err);
      }
    }
    // Monochrome R̂ (sr_robust broadcasts one weight into .xyz): extract the
    // r channel on-GPU so the readback moves count*4 bytes instead of the
    // vec4 plane's count*16 (the readback dominated cold-mask time).
    let weights = null;
    try {
      const rBuf = this.gpu.zeros('sr-mask-r', count * 4);
      try {
        this.gpu.dispatch('extract_r',
          [{ buffer: robEroded.buf }, { buffer: rBuf },
           { buffer: packUniforms(['i32', 'i32'], [st.gw, st.gh]) }],
          groups(st.gw, st.gh));
        weights = new Float32Array(await this.gpu.readBack(rBuf, count * 4));
      } finally {
        rBuf.destroy();
      }
    } catch (err) {
      console.warn('GPU sr-mask channel extract failed; reading vec4 plane', err);
      const f32 = new Float32Array(await this.gpu.readBack(robEroded.buf, count * 16));
      weights = new Float32Array(count);
      for (let i = 0; i < count; i++) weights[i] = f32[i * 4];
    }
    destroyRob();
    const rgba = new Uint8ClampedArray(count * 4);
    let sum = 0;
    if (!ov) {
      // Single fused pass: clamp + gray-convert + mean (was two full loops).
      for (let i = 0; i < count; i++) {
        const w = InspectionSession.clamp01(weights[i]);
        const v = Math.round(w * 255);
        rgba[i * 4] = rgba[i * 4 + 1] = rgba[i * 4 + 2] = v;
        rgba[i * 4 + 3] = 255;
        sum += w;
      }
      return { rgba, width: st.gw, height: st.gh, kind: 'gray', mean: sum / count, robustEdited: false };
    }
    for (let i = 0; i < count; i++) weights[i] = InspectionSession.clamp01(weights[i]);
    applyRobustnessToWeights(weights, ov, st.gw, st.gh);
    for (let i = 0; i < count; i++) {
      const w = weights[i];
      const v = Math.round(w * 255);
      rgba[i * 4] = rgba[i * 4 + 1] = rgba[i * 4 + 2] = v;
      rgba[i * 4 + 3] = 255;
      sum += w;
    }
    return { rgba, width: st.gw, height: st.gh, kind: 'gray', mean: sum / count, robustEdited: !!ov?.painted };
  }

  /** Clear windowed-mask caches (results + cropped ref states). */
  _clearWindowMaskCaches() {
    this._windowMaskCache?.clear();
    if (this._srWindowRefCache) {
      for (const st of this._srWindowRefCache.values()) this._destroySrRefState(st);
      this._srWindowRefCache.clear();
    }
  }

  /** Destroy a cropped SR ref state's GPU planes. */
  _destroySrRefState(st) {
    for (const p of [st?.refL0, st?.refL0Raw, st?.refGrad, st?.hess, st?.refMeans, st?.refVars]) p?.buf?.destroy();
  }

  /**
   * Snap a sensor rect outward to LK-tile-aligned bounds (+ margin baked in
   * by the caller): origins align to the global LK window grid
   * (sensor ≡ −padX mod lkTile·guideBlock) so cropped LK/refine/trust
   * windows coincide with the full-frame compute inside the margin.
   */
  _snapMaskRect(rect, st) {
    const pitch = st.lkTile * st.guideBlock;
    const alignDown = (v, pad) => v - (((v + pad) % pitch) + pitch) % pitch;
    const alignUp = (v, pad) => v + ((pitch - (((v + pad) % pitch) + pitch) % pitch) % pitch);
    return {
      x0: Math.max(0, alignDown(rect.x0, this.padX)),
      y0: Math.max(0, alignDown(rect.y0, this.padY)),
      x1: Math.min(this.width, alignUp(rect.x1, this.padX)),
      y1: Math.min(this.height, alignUp(rect.y1, this.padY)),
    };
  }

  /**
   * Windowed SR mask for the opacity path at zoom: compute _maskSuperres'
   * chain on a cropped bbox (display window, displacement-expanded via
   * _warpExpandedRect by the caller, + margin here) instead of the full
   * frame. The cropped ref state (pad-0 build on the cropped reference
   * frame, noise fit copied from the full state) is cached per bbox; the
   * result carries origin/guideBlock/frameW/H so the inspector's opacity
   * sampler can address it. Interior weights match the full mask (margin
   * exceeds LK-window + smoothing reach); the Robustness tab keeps using
   * the full maskFor. Returns null when not applicable (non-SR handled by
   * caller, painted override, whole-frame bbox, no pixel data).
   */
  async maskForWindow(idx, rectSensor, { algorithm, noiseReduction } = {}) {
    if (algorithm !== 'sr') return null;
    const f = this.frame(idx);
    if (!f || f.isRef || !this.framesIn[idx]?.data || this.robustnessOverrideFor(idx)?.painted) return null;
    const stFull = await this._superresRefState(noiseReduction);
    // Margin must exceed the LK/trust locality radius: ~2 tiles.
    const MARGIN = 256;
    // Bbox = UNION of the display window (where weights are needed) and its
    // displacement-translated image (where comp samples land during the
    // trust compute), ± margin. Using only the translated rect left the
    // window strip opposite the shift direction without mask weights —
    // the kernel clamped to the edge column, smearing streaks there.
    const exp = await this._warpExpandedRect(idx, rectSensor);
    const bbox = this._snapMaskRect({
      x0: Math.min(rectSensor.x0, exp.x0) - MARGIN, y0: Math.min(rectSensor.y0, exp.y0) - MARGIN,
      x1: Math.max(rectSensor.x1, exp.x1) + MARGIN, y1: Math.max(rectSensor.y1, exp.y1) + MARGIN,
    }, stFull);
    const bw = bbox.x1 - bbox.x0, bh = bbox.y1 - bbox.y0;
    if (bw >= this.width * 0.9 || bh >= this.height * 0.9) return null; // whole frame: use maskFor
    const flags = [this.srOptions?.srSlopeRobustness, this.srOptions?.srSlopeK ?? 0.1]
      .map((v) => (v ? 1 : 0)).join('');
    const key = `wm:${idx}:${bbox.x0},${bbox.y0},${bbox.x1},${bbox.y1}:${noiseReduction}:${flags}`;
    const hit = this._windowMaskCache.get(key);
    if (hit) {
      this._windowMaskCache.delete(key);
      this._windowMaskCache.set(key, hit);
      return hit;
    }
    const gen = this._srRefGen;
    const promise = (async () => {
      // Cropped ref state (cached per bbox; noise fit copied from full).
      const refKey = `wref:${bbox.x0},${bbox.y0},${bbox.x1},${bbox.y1}:${stFull.guideBlock}`;
      let st = this._srWindowRefCache.get(refKey);
      if (!st) {
        const refFrame = this.framesIn[this.refIdx];
        const refCrop = cropBayerFrame(refFrame, bbox, { minSize: 32, pool: this._cropBufferPool });
        if (!refCrop) return null;
        // Tile range aligned to the bbox origin: cropped flow tile i must be
        // the global node whose LK window coincides with cropped guide
        // window i. Global node tx covers guide px starting at tx*nodePitchG
        // (node pitch in guide px = half*downscale/guideBlock, and the bbox
        // origin is snapped so (bbox+pad) is a multiple of lkTile*guideBlock,
        // hence of nodePitch) — so tx0 = (bbox.x0+padX)/nodePitchSensor.
        const ti = this.tileInfo;
        const nodePitch = (ti.tileSize / 2) * ti.downscale; // sensor px per grid node
        const tx0 = Math.max(0, Math.min(ti.w - 1, Math.floor((bbox.x0 + this.padX) / nodePitch)));
        const ty0 = Math.max(0, Math.min(ti.h - 1, Math.floor((bbox.y0 + this.padY) / nodePitch)));
        const tx1 = Math.min(ti.w - 1, tx0 + Math.ceil((bbox.x1 - bbox.x0) / nodePitch));
        const ty1 = Math.min(ti.h - 1, ty0 + Math.ceil((bbox.y1 - bbox.y0) / nodePitch));
        if (tx1 < tx0 || ty1 < ty0) return null;
        st = await buildSrMaskRefState(this.gpu, refCrop, {
          padX: 0, padY: 0,
          nTilesX: tx1 - tx0 + 1, nTilesY: ty1 - ty0 + 1,
          lkTile: stFull.lkTile, tileSensor: stFull.tileSensor, downscale: stFull.downscale,
          guideBlock: stFull.guideBlock, mosaic: stFull.mosaic, cfa: stFull.cfa,
          noiseReduction,
        });
        this._releaseCropBuffer(refCrop.data); // buildSrMaskRefState copied it to GPU planes
        st.alpha = stFull.alpha; st.beta = stFull.beta; // global fit from the full frame
        st._tileRange = { tx0, ty0 };
        this._srWindowRefCache.set(refKey, st);
        while (this._srWindowRefCache.size > 4) {
          const oldest = this._srWindowRefCache.keys().next().value;
          this._destroySrRefState(this._srWindowRefCache.get(oldest));
          this._srWindowRefCache.delete(oldest);
        }
      }
      if (this.destroyed || gen !== this._srRefGen) return null;
      const compCrop = cropBayerFrame(this.framesIn[idx], bbox, { minSize: 32, pool: this._cropBufferPool });
      if (!compCrop) return null;
      const compPadded = await prepareFrame(this.gpu, compCrop, 0, 0);
      this._releaseCropBuffer(compCrop.data); // prepareFrame copied it to the GPU plane
      if (this.destroyed || gen !== this._srRefGen) { compPadded.buf.destroy(); return null; }
      const blackMean = Math.max(0, compCrop.blackLevel.reduce((x, y) => x + y, 0) / compCrop.blackLevel.length);
      const compL0 = avgPool(this.gpu, compPadded, st.guideBlock, blackMean);
      // Cropped seed flow from the frame's integer texels (tile subset).
      const { tx0, ty0 } = st._tileRange;
      const fullTex = roundTexels(this.frame(idx).texels);
      const cropTex = new Int32Array(st.nTilesX * st.nTilesY * 2);
      const fullW = this.tileInfo.w;
      for (let ty = 0; ty < st.nTilesY; ty++) {
        const srcOff = ((ty0 + ty) * fullW + tx0) * 2;
        cropTex.set(fullTex.subarray(srcOff, srcOff + st.nTilesX * 2), ty * st.nTilesX * 2);
      }
      const gridBuf = this.gpu.storageFromData('sr-grid-crop', cropTex);
      let flow = intGridPlaneToFloatFlow(this.gpu, new Plane(gridBuf, st.nTilesX, st.nTilesY), st.downscale / st.guideBlock, 'sr-grid-crop');
      gridBuf.destroy();
      flow = refineFlowLK(this.gpu, st, compL0, flow,
        { lkTile: st.lkTile, lkRatio: st.downscale / st.guideBlock,
          });
      compL0.buf.destroy();
      const robEroded = computeSrTrust(this.gpu, st, compPadded, flow,
        { W: bbox.x1 - bbox.x0, H: bbox.y1 - bbox.y0, mosaic: st.mosaic, cfa: st.cfa,
          slopeRobustness: !!this.srOptions?.srSlopeRobustness, slopeK: this.srOptions?.srSlopeK ?? 0.1 });
      flow.buf.destroy();
      compPadded.buf.destroy();
      try {
        const count = st.gw * st.gh;
        const qBuf = this.gpu.zeros('sr-mask-q', count * 4);
        try {
          this.gpu.dispatch('mask_quantize',
            [{ buffer: robEroded.buf }, { buffer: qBuf },
             { buffer: packUniforms(['i32', 'i32'], [st.gw, st.gh]) }],
            groups(st.gw, st.gh));
          const rgba = new Uint8ClampedArray(await this.gpu.readBack(qBuf, count * 4));
          robEroded.buf.destroy();
          let sum = 0, n = 0;
          for (let i = 0; i < count; i += 16) { sum += rgba[i * 4]; n++; }
          return {
            rgba, width: st.gw, height: st.gh, kind: 'gray',
            mean: n ? (sum / n) / 255 : 0, robustEdited: false,
            origin: { x: bbox.x0, y: bbox.y0 }, guideBlock: st.guideBlock,
            frameW: this.width, frameH: this.height,
          };
        } finally {
          qBuf.destroy();
        }
      } catch (err) {
        robEroded.buf.destroy();
        throw err;
      }
    })();
    this._windowMaskCache.set(key, promise);
    while (this._windowMaskCache.size > 24) this._windowMaskCache.delete(this._windowMaskCache.keys().next().value);
    promise.catch(() => { if (this._windowMaskCache.get(key) === promise) this._windowMaskCache.delete(key); });
    return promise;
  }

  // ---------------------------------------------------------------------- rendering

  /**
   * Render one frame in the given mode. Returns { bitmap: {rgba, width, height}, info }.
   * params: {
   *   mode: 'alignment' | 'flow' | 'difference' | 'original' | 'warped' | 'reference',
   *   alignmentScale,               // level-0 px mapped to full saturation (alignment/flow)
   *   offsetX, offsetY,             // subtracted from the field (level-0 px; legacy callers)
   *   outWidth, outHeight,          // pooled render size for the photo modes
   *   diffGain,                     // difference gain multiplier
   *   diffWhiteOverride,            // shared white point (gain × median), or null = per-frame
   *   matchExposure,                // brightness-match before differencing
   *   subject,                      // {kind:'mask',mask}|{kind:'box',roi}|null — the current
   *                                 // subject: alignment/Original views are relative to its
   *                                 // medoid shift, Difference fits brightness inside it
   * }
   * Port of InspectorModel.render (see AlignmentInspectorView.swift for the Swift originals
   * of the per-mode info strings).
   */
  /**
   * Cached full-res developed image (promise of {rgba, width, height}) for a view key.
   * LRU-bounded (_developCacheCap: 3 on constrained browsers, 24 elsewhere —
   * full-res RGBA is ~100 MB per entry at 24 MP); failed develops are dropped
   * so the next render can retry.
   */
  /** Drop the full-res developed-image caches (~100 MB per entry). Called
   *  before a merge so the inspector's cached views don't compete with the
   *  merge's GPU buffers for the tab's memory budget (iOS kills the tab
   *  outright when the GPU process OOMs). Views re-develop lazily after. */
  releaseImageCaches() {
    this._prefetchGen = (this._prefetchGen ?? 0) + 1; // stop neighbour prefetch chains
    this._clearWindowMaskCaches();
    this._developCache?.clear();
    this._rgbCache?.clear();
    // retained reference planes are lazily rebuilt on next use — freeing
    // them before a merge returns their GPU memory to the pool
    this._refL0?.buf.destroy(); this._refL0 = null;
    if (this._spatialRef) { this._spatialRef.refBlurred?.buf.destroy(); this._spatialRef = null; }
    if (this._freqRef) {
      this._freqRef.refRGBA?.buf.destroy();
      this._freqRef.rms?.buf.destroy();
      this._freqRef = null;
    }
    this._srRefGen++;
    if (this._srRef) {
      for (const p of [this._srRef.refL0, this._srRef.refL0Raw, this._srRef.refGrad, this._srRef.hess,
                       this._srRef.refMeans, this._srRef.refVars]) p?.buf.destroy();
      this._srRef = null;
    }
  }

  developSourceCached(key, makeFrame, demosaic = 'bilinear') {
    const hit = this._developCache.get(key);
    if (hit) {
      this._developCache.delete(key);
      this._developCache.set(key, hit); // LRU touch
      return hit;
    }
    const promise = Promise.resolve(makeFrame()).then((frame) => developBayer(frame, { demosaic }));
    promise.catch(() => this._developCache.delete(key)); // drop failures, keep rejection for the caller
    this._developCache.set(key, promise);
    while (this._developCache.size > this._developCacheCap) {
      const oldest = this._developCache.keys().next().value;
      if (oldest === key) break;
      this._developCache.delete(oldest);
    }
    return promise;
  }

  /**
   * Developed-RGB photo view (Original / Warped / Reference tabs): the frame's Bayer data
   * — or the warped plane, converted back to u16 Bayer — is developed with the whole
   * flashraw chain (src/raw.js developBayer: demosaic, as-shot WB, color matrix, sRGB)
   * and box-averaged to the display size. Cached per (view, frame, subject shift, size);
   * returns null when the develop fails so the caller can fall back to the gray view.
   * Returns { bitmap, dx, dy } (the subject medoid shift applied, for the info line).
   */
  /**
   * Full-resolution developed RGBA source for a photo mode (Original/Warped/
   * Reference/Merged), via the shared develop cache — no display-size
   * downsampling. Returns { dev: {rgba, width, height}, dx, dy } (the subject
   * medoid shift applied for Original) or null for Merged with no result yet.
   * Used by developedPhotoView and by the inspector's gesture-preview swap,
   * which needs the full-frame image without a JS box-average pass over it.
   */
  /**
   * Develop/photo cache key for a photo mode. Reference must NOT share
   * Original's key space: it is keyed by the reference frame alone
   * (`r:<refIdx>`, selection-independent), whereas Original is `p:<idx>`
   * (+ medoid-shift suffix). Sharing `p:<idx>` made Reference replay
   * whichever of Original/Reference was developed first.
   */
  /** Bounded _rgbCache insert: stepping through a long burst at fit size
   *  used to accumulate one display bitmap per visited frame for the whole
   *  session (the cache only cleared on size change). */
  _rgbCacheSet(key, entry) {
    this._rgbCache.delete(key);
    this._rgbCache.set(key, entry);
    while (this._rgbCache.size > 24) this._rgbCache.delete(this._rgbCache.keys().next().value);
  }

  _photoKey(mode, idx, dx = 0, dy = 0, stageIdx = null) {
    if (mode === 'warped') return stageIdx != null ? `w:${idx}:s${stageIdx}` : `w:${idx}`;
    if (mode === 'reference') return `r:${this.refIdx}`;
    return `p:${idx}` + (dx || dy ? `:${dx},${dy}` : '');
  }

  async photoSource(mode, idx, subject, stageIdx = null) {
    if (mode === 'merged') {
      const m = this.mergedResult;
      if (!m) return null;
      const dev = await this.developSourceCached('merged', () => ({ ...m, data: m.pixels }));
      return { dev, dx: 0, dy: 0 };
    }
    let dx = 0, dy = 0;
    const f = this.frame(idx);
    if (mode === 'original' && subject && !f.isRef) {
      // register by the subject medoid shift (on the ORIGINAL alignment
      // when mesh warps are active — see medoidReferenceTexels)
      [dx, dy] = this.subjectMedoidShift(idx, subject, await this.medoidReferenceTexels(idx));
    }
    const key = this._photoKey(mode, idx, dx, dy, stageIdx);
    const dev = await this.developSourceCached(key, async () => {
      if (mode === 'warped') return this.warpedBayerU16(idx, stageIdx != null ? this.stageDisplayTexels(idx, stageIdx) : null);
      if (dx || dy) return this.shiftedBayerU16(idx, dx, dy);
      // Reference (and unshifted Original of the reference frame — same content)
      return this.framesIn[mode === 'reference' ? this.refIdx : idx];
    });
    return { dev, dx, dy };
  }

  /**
   * Half-size developed source (flashraw `half-size` demosaic → half
   * dimensions): for fit-to-pane display (magnification < 50%) the full-res
   * develop's GPU upload + warp sampling dominates scrub cost, while the
   * half-size source (24 MB vs 98 MB at 24 MP) still covers the pane's
   * device pixels. Cached under `h:<idx>` in the shared develop cache.
   */
  async photoSourceHalf(idx) {
    const dev = await this.developSourceCached(`h:${idx}`, async () => this.framesIn[idx], 'half-size');
    return { dev, dx: 0, dy: 0 };
  }

  /**
   * Warm the develop cache for the ±10 capture neighbours of frame idx in the
   * given photo mode (Original/Warped), fire-and-forget: stepping through
   * frames with ↑/↓ (or clicking rows) then hits the cache instead of paying
   * a full-frame develop (~400 ms) per step. Priority is strict: jobs run
   * nearest-first (direction of travel first at each distance) with at most
   * 3 develops in flight, so a foreground render's develop never queues
   * behind a long tail of far-neighbour prefetches in the worker pool. Each
   * call bumps a generation — a new selection abandons not-yet-started jobs
   * from the previous centre (in-flight ones finish into the cache).
   * photoSource/developSourceCached dedup in-flight keys and the LRU cap
   * bounds memory. The robustness opacity mask (maskCtx) is warmed for
   * neighbours in every opacity mode (Alignment/Difference/Original/
   * Warped) — at zoomed scrubbing a cold mask (~70 ms) otherwise dominates
   * the step. No-op on constrained browsers (3-entry caches — prefetching
   * there would just churn them) and for non-opacity modes.
   */
  prefetchPhotoNeighbors(idx, mode, subject = null, dir = 0, cropRectPx = null, maskCtx = null, fitOutWidth = 0) {
    const isPhoto = mode === 'original' || mode === 'warped';
    const isOpacity = isPhoto || mode === 'alignment' || mode === 'difference';
    if (!isOpacity) return;
    if (this._developCacheCap <= 3 || this.destroyed) return;
    const order = this.frameList.map((f) => f.idx);
    const pos = order.indexOf(idx);
    if (pos < 0) return;
    const gen = (this._prefetchGen = (this._prefetchGen ?? 0) + 1);
    const jobs = [];
    for (let d = 1; d <= 10; d++) {
      const ahead = pos + (dir < 0 ? -d : d);
      const behind = pos - (dir < 0 ? -d : d);
      if (ahead >= 0 && ahead < order.length) jobs.push(order[ahead]);
      if (behind >= 0 && behind < order.length) jobs.push(order[behind]);
    }
    // Warped displays warp the Original develop with NO subject shift (see
    // _subpixelWarpedBitmap), so warming 'original' sources serves both
    // tabs — with a null subject in Warped mode to hit the plain p:<idx> keys.
    const warmMode = mode === 'warped' ? 'original' : mode;
    const warmSubject = mode === 'warped' ? null : subject;
    // Zoomed: warm region develops at the visible window instead of full
    // frames (Warped displays and unshifted Original both consume these).
    const warmCrop = cropRectPx && (mode === 'warped' || !subject) ? cropRectPx : null;
    let next = 0;
    const worker = async () => {
      while (gen === this._prefetchGen && !this.destroyed) {
        const i = next++;
        if (i >= jobs.length) return;
        try {
          // Mask first: it's the long pole (~70-100 ms GPU-serial) for the
          // next scrubbed frame, and a foreground render joins the same
          // in-flight maskFor promise instead of queueing a second compute.
          // Zoomed SR scrubs warm the windowed mask instead of the full one.
          if (maskCtx) {
            if (warmCrop && maskCtx.algorithm === 'sr') await this.maskForWindow(jobs[i], warmCrop, maskCtx);
            else await this.maskFor(jobs[i], maskCtx);
          }
          if (gen !== this._prefetchGen) continue;
          if (isPhoto) {
            if (warmCrop) {
              const exp = mode === 'warped' ? await this._warpExpandedRect(jobs[i], warmCrop) : warmCrop;
              await this._cropDevelopSource(jobs[i], exp);
            } else if (fitOutWidth && this.width / 2 >= fitOutWidth && (mode === 'warped' || !subject)) {
              // Fit view consumes half-size develops (see _subpixelWarpedBitmap /
              // developedPhotoView) — warm those instead of full-res ones.
              await this.photoSourceHalf(jobs[i]);
            } else await this.photoSource(warmMode, jobs[i], warmSubject);
          }
        } catch { /* failures drop from the caches; the real render retries */ }
      }
    };
    for (let w = 0; w < 3; w++) worker();
  }

  /**
   * The already-computed fit-size display bitmap for a photo mode, if one is
   * cached (synchronous peek, no rendering): the merged overview cache for
   * Merged, the per-view RGB cache for Original/Warped/Reference. Used by the
   * inspector's gesture preview, where populating from a full-res develop
   * copy (~100MB putImageData/drawImage) blocked the main thread for hundreds
   * of ms right at pinch start — a ~fit-size memcpy is ~10ms.
   */
  cachedFitBitmap(mode, idx, subject, stageIdx = null) {
    if (mode === 'merged') {
      const c = this._mergedCache;
      return c && c.for === this.mergedResult ? c.bitmap : null;
    }
    if (mode !== 'original' && mode !== 'warped' && mode !== 'reference') return null;
    let dx = 0, dy = 0;
    const f = this.frame(idx);
    if (mode === 'original' && subject && !f.isRef) {
      [dx, dy] = this.subjectMedoidShift(idx, subject, this.medoidReferenceTexelsCached(idx) ?? f.texels);
    }
    const key = this._photoKey(mode, idx, dx, dy, stageIdx);
    return this._rgbCache.get(key)?.bitmap ?? null;
  }

  /**
   * Subpixel Warped view bitmap (gather merges — SR / LK-Reloaded):
   * warp the DEVELOPED (unwarped) frame by the
   * float display grid directly at output resolution (warpRgbaWindow), so
   * fractional shifts render fractionally at every zoom — smooth at fit
   * zoom, block-accurate when magnified — instead of the integer mosaic
   * warp's stairsteps (shifts quantized to whole mosaic periods). The
   * developed source is the Original view's cache entry (shared). Results
   * cache in _rgbCache under the warped key exactly like the mosaic path
   * (fit sizes only; zoom crops are per-position). Null → caller falls
   * back to the mosaic-warp path.
   */
  /**
   * GPU twin of viz.js warpRgbaWindow (kernel warp_rgba_window mirrors its
   * semantics exactly: area-box when minifying, nearest when magnifying,
   * one mapped position per output pixel like the SR gather). The developed source is uploaded once
   * per distinct rgba buffer (single-entry cache); the grid is uploaded per
   * call. Returns null (caller falls back to the CPU warp) when the source
   * bytes can't be viewed as u32 words.
   */
  async _subpixelWarpedBitmapGPU(dev, grid, outW, outH, x0, y0, x1, y1, geomOverride = null, opacityMask = null) {
    if (!dev?.rgba || !grid) return null;
    if (dev.rgba.byteOffset % 4 !== 0 || dev.rgba.byteLength % 4 !== 0) return null;
    let cache = this._warpSrcCache;
    if (!cache || cache.rgba !== dev.rgba) {
      cache?.buf.destroy();
      const words = new Uint32Array(dev.rgba.buffer, dev.rgba.byteOffset, dev.rgba.byteLength / 4);
      cache = this._warpSrcCache = { rgba: dev.rgba, buf: this.gpu.storageFromData('warp-rgba-src', words) };
    }
    const geom = geomOverride ?? this._meshGeom();
    const gridBuf = this.gpu.storageFromData('warp-grid', grid instanceof Float32Array ? grid : Float32Array.from(grid));
    const outBuf = this.gpu.zeros('warp-rgba-out', outW * outH * 4);
    // Optional robustness-opacity mask ({mask, rx0, ry0, rw, rh} in mask px):
    // uploaded once per distinct mask object (single-entry cache, like the
    // source above); a dummy buffer binds when absent.
    let maskBuf = null, maskW = 0, maskH = 0, mrx0 = 0, mry0 = 0, mrw = 0, mrh = 0;
    if (opacityMask?.mask?.rgba && opacityMask.mask.rgba.byteOffset % 4 === 0 && opacityMask.mask.rgba.byteLength % 4 === 0) {
      const m = opacityMask.mask;
      let mc = this._opacityMaskCache;
      if (!mc || mc.mask !== m) {
        mc?.buf.destroy();
        const words = new Uint32Array(m.rgba.buffer, m.rgba.byteOffset, m.rgba.byteLength / 4);
        mc = this._opacityMaskCache = { mask: m, buf: this.gpu.storageFromData('opacity-mask', words) };
      }
      maskBuf = mc.buf;
      maskW = m.width; maskH = m.height;
      mrx0 = opacityMask.rx0; mry0 = opacityMask.ry0; mrw = opacityMask.rw; mrh = opacityMask.rh;
    } else {
      this._dummyMaskBuf ??= this.gpu.zeros('opacity-mask-dummy', 16);
      maskBuf = this._dummyMaskBuf;
    }
    try {
      this.gpu.dispatch('warp_rgba_window',
        [{ buffer: cache.buf }, { buffer: gridBuf }, { buffer: outBuf },
         { buffer: packUniforms([...Array(14).fill('i32'), 'i32', 'i32', 'i32', 'f32', 'f32', 'f32', 'f32'],
           [dev.width, dev.height, geom.gridW, geom.gridH, geom.tileSize, geom.downscale, geom.padX | 0, geom.padY | 0, outW, outH, x0, y0, x1, y1,
            maskW, maskH, maskBuf === this._dummyMaskBuf ? 0 : 1, mrx0, mry0, mrw, mrh]) },
         { buffer: maskBuf }],
        [Math.ceil(outW / 8), Math.ceil(outH / 8), 1]);
      const bytes = await this.gpu.readBack(outBuf, outW * outH * 4);
      return { rgba: new Uint8ClampedArray(bytes), width: outW, height: outH };
    } finally {
      gridBuf.destroy();
      outBuf.destroy();
    }
  }

  /**
   * Snap a sensor-px rect outward to a 256px grid (+ margin for demosaic
   * context at the displayed edges), clamped to the frame. Snapping makes
   * crop-develop cache keys stable across small pans at a fixed zoom.
   */
  _snappedCropRect(x0, y0, x1, y1) {
    const SNAP = 256, MARGIN = 8;
    const sx = Math.floor((x0 - MARGIN) / SNAP) * SNAP;
    const sy = Math.floor((y0 - MARGIN) / SNAP) * SNAP;
    return {
      x0: Math.max(0, sx), y0: Math.max(0, sy),
      x1: Math.min(this.width, Math.ceil((x1 + MARGIN) / SNAP) * SNAP),
      y1: Math.min(this.height, Math.ceil((y1 + MARGIN) / SNAP) * SNAP),
    };
  }

  /**
   * Region develop for zoomed photo views: develop ONLY the (snapped) visible
   * window of frame idx's original records — Bayer-crop first (small temp DNG),
   * then the usual developBayer chain — instead of developing the whole frame
   * and downsampling a window out of it. Cached in the shared develop cache
   * (`c:<idx>:x0,y0,x1,y1`); the result carries `origin` (its top-left in
   * sensor px) so display code can address sub-windows/grid offsets within it.
   * Null when the frame has no pixel data (constrained loads have no inspector).
   */
  /**
   * Expand a display rect by the alignment field's local displacement range
   * (signed, sensor px) over the tiles intersecting it: warp sampling reads
   * the source at refPos + shift, so with large displacements (far frames /
   * global affine) the developed window must cover where those samples
   * actually land, not just the reference-visible window.
   */
  async _warpExpandedRect(idx, rect, gridOverride = null) {
    try {
      const grid = gridOverride ?? await this.displayFloatTexels(idx);
      if (!grid) return rect;
      const geom = this._meshGeom();
      const half = geom.tileSize / 2;
      const pitch = geom.tileSize * geom.downscale;
      let minDx = Infinity, maxDx = -Infinity, minDy = Infinity, maxDy = -Infinity, found = false;
      for (let ty = 0; ty < geom.gridH; ty++) {
        const cy = (ty + 1) * half * geom.downscale - (geom.padY | 0);
        if (cy < rect.y0 - pitch || cy > rect.y1 + pitch) continue;
        for (let tx = 0; tx < geom.gridW; tx++) {
          const cx = (tx + 1) * half * geom.downscale - (geom.padX | 0);
          if (cx < rect.x0 - pitch || cx > rect.x1 + pitch) continue;
          const o = (ty * geom.gridW + tx) * 2;
          const dx = grid[o] * geom.downscale, dy = grid[o + 1] * geom.downscale;
          if (dx < minDx) minDx = dx;
          if (dx > maxDx) maxDx = dx;
          if (dy < minDy) minDy = dy;
          if (dy > maxDy) maxDy = dy;
          found = true;
        }
      }
      if (!found) return rect;
      return { x0: rect.x0 + minDx, y0: rect.y0 + minDy, x1: rect.x1 + maxDx, y1: rect.y1 + maxDy };
    } catch {
      return rect;
    }
  }

  /** Return a crop scratch buffer to the pool (bounded total buffers). */
  _releaseCropBuffer(data) {
    if (!data || !this._cropBufferPool) return;
    let total = 0;
    for (const arr of this._cropBufferPool.values()) total += arr.length;
    if (total >= 6) return;
    const arr = this._cropBufferPool.get(data.length) ?? [];
    arr.push(data);
    this._cropBufferPool.set(data.length, arr);
  }

  async _cropDevelopSource(idx, rect) {
    const srcFrame = this.framesIn[idx];
    if (!srcFrame?.data) return null;
    const snapped = this._snappedCropRect(rect.x0, rect.y0, rect.x1, rect.y1);
    const key = `c:${idx}:${snapped.x0},${snapped.y0},${snapped.x1},${snapped.y1}`;
    // Crop lazily inside makeFrame (only on a cache miss) and return the
    // scratch buffer to the pool once developBayer has encoded it.
    let tf = null;
    try {
      const dev = await this.developSourceCached(key, async () => {
        tf = cropBayerFrame(srcFrame, snapped, { minSize: 32, pool: this._cropBufferPool });
        return tf ?? srcFrame;
      });
      if (dev && !dev.origin) dev.origin = tf ? { x: tf.cropOrigin.x, y: tf.cropOrigin.y } : { x: 0, y: 0 };
      return dev;
    } finally {
      if (tf) this._releaseCropBuffer(tf.data);
    }
  }

  async _subpixelWarpedBitmap(idx, outW, outH, crop, opacityMask = null, stageIdx = null) {
    const f = this.frame(idx);
    if (!f) return null;
    const key = this._photoKey('warped', idx, 0, 0, stageIdx);
    // Alignment stage slider: warp by the captured phase grid when one is
    // selected (null → the final display grid, as before)
    const stageGrid = stageIdx != null ? this.stageDisplayTexels(idx, stageIdx) : null;
    const size = `${outW}x${outH}`;
    if (!crop) {
      if (this._rgbCacheSize !== size) {
        this._rgbCache.clear();
        this._rgbCacheSize = size;
      }
      const hit = this._rgbCache.get(key);
      // Cache hits report opacityApplied=false: a cached bitmap may already
      // carry GPU-baked alpha, but the JS opacity pass overwrites alpha
      // from the mask anyway (RGB untouched), so re-applying is safe.
      if (hit) return { ...hit, opacityApplied: false };
    }
    let dev = null;
    let x0 = 0, y0 = 0, x1 = 0, y1 = 0;
    let geomOverride = null;
    if (crop) {
      // Zoomed: develop only the (snapped, margined) visible window and warp
      // it with pad-adjusted grid geometry — at 3x zoom that's ~1/9 of the
      // full-frame develop + upload cost per scrub step.
      const rect = {
        x0: Math.round(crop.x * this.width), y0: Math.round(crop.y * this.height),
        x1: Math.round((crop.x + crop.w) * this.width), y1: Math.round((crop.y + crop.h) * this.height),
      };
      // Warp sampling reads source at refPos + shift — develop the
      // displacement-expanded bbox, not just the visible window.
      const expRect = await this._warpExpandedRect(idx, rect, stageGrid);
      const cdev = await this._cropDevelopSource(idx, expRect).catch(() => null);
      if (cdev?.rgba) {
        dev = cdev;
        const base = this._meshGeom();
        geomOverride = { ...base, padX: (base.padX | 0) + cdev.origin.x, padY: (base.padY | 0) + cdev.origin.y };
        // Window in crop-dev coords — may legitimately be negative / extend
        // past the crop when shifts are single-signed (the developed bbox is
        // the displacement-translated rect, not a superset of the display
        // window). Both warp kernels clamp source reads to the dev bounds,
        // matching full-frame behaviour at frame edges; do NOT clamp the
        // window itself (that rescaled/shifted the image per frame).
        x0 = rect.x0 - cdev.origin.x; y0 = rect.y0 - cdev.origin.y;
        x1 = rect.x1 - cdev.origin.x; y1 = rect.y1 - cdev.origin.y;
      }
    }
    if (!dev && !crop && this.width / 2 >= outW) {
      // Fit view: the half-size develop (¼ the upload bytes, ¼ the warp
      // footprint samples) still covers the pane's device pixels. Grid
      // geometry scales by devScale (downscale/pads in dev px).
      const half = await this.photoSourceHalf(idx).catch(() => null);
      if (half?.dev?.rgba && half.dev.width >= outW) {
        dev = half.dev;
        x0 = 0; y0 = 0; x1 = dev.width; y1 = dev.height;
        const base = this._meshGeom();
        const scale = dev.width / this.width;
        geomOverride = {
          ...base,
          downscale: Math.max(1, Math.round(base.downscale * scale)),
          padX: Math.round(base.padX * scale), padY: Math.round(base.padY * scale),
        };
      }
    }
    if (!dev) {
      ({ dev } = await this.photoSource('original', idx, null));
      x0 = 0; y0 = 0; x1 = dev.width; y1 = dev.height;
      if (crop) {
        x0 = Math.round(crop.x * dev.width); y0 = Math.round(crop.y * dev.height);
        x1 = Math.max(x0 + 1, Math.round((crop.x + crop.w) * dev.width));
        y1 = Math.max(y0 + 1, Math.round((crop.y + crop.h) * dev.height));
      }
    }
    const grid = stageGrid ?? await this.displayFloatTexels(idx);
    if (!grid || !dev?.rgba) return null;
    let bitmap = null;
    try {
      bitmap = await this._subpixelWarpedBitmapGPU(dev, grid, outW, outH, x0, y0, x1, y1, geomOverride, opacityMask);
    } catch (err) {
      console.warn('GPU subpixel warp failed; using CPU warp', err);
    }
    const gpuApplied = !!bitmap && !!opacityMask;
    // CPU fallback only makes sense with the full-frame dev + full-frame
    // window geometry; with a crop dev the geom/grid offsets already
    // encode the origin, so adjust the geom the same way.
    bitmap ??= warpRgbaWindow(dev.rgba, dev.width, dev.height, grid, geomOverride ?? this._meshGeom(), outW, outH, x0, y0, x1, y1);
    const entry = { bitmap, dx: 0, dy: 0, opacityApplied: gpuApplied };
    if (!crop) this._rgbCacheSet(key, entry);
    return entry;
  }

  /**
   * GPU box-downsample of a developed source via warp_rgba_window with an
   * identity (zero) grid — the kernel mirrors downsampleRGBAWindow's exact
   * cell partition at integer shifts, so this is bit-identical to the JS
   * box average without the ~50 ms full-frame JS loop. Null → JS fallback.
   */
  async _gpuDownsampledBitmap(dev, outW, outH, x0, y0, x1, y1, opacityMask = null) {
    try {
      const geom = this._meshGeom();
      const gk = `${geom.gridW}x${geom.gridH}`;
      if (this._zeroGridKey !== gk) {
        this._zeroGridKey = gk;
        this._zeroGrid = new Float32Array(geom.gridW * geom.gridH * 2);
      }
      return await this._subpixelWarpedBitmapGPU(dev, this._zeroGrid, outW, outH, x0, y0, x1, y1, null, opacityMask);
    } catch {
      return null;
    }
  }

  /**
   * Developed photo view with the optional SR HF display modes applied
   * (hfDisplay: 'normal' | 'hf-grey' | 'hf-reflf' | 'lf'; only meaningful
   * in Warped/Reference while the SR HF merge setting is on — see
   * _hfDisplayTransform). The raw paths are untouched and cached bitmaps
   * are never mutated (the transform works on a clone).
   */
  async developedPhotoView(mode, idx, outW, outH, subject, crop = null, opacityMask = null, hfDisplay = 'normal', stageIdx = null) {
    const rgb = await this._developedPhotoViewRaw(mode, idx, outW, outH, subject, crop, opacityMask, stageIdx);
    if (!rgb?.bitmap || !hfDisplay || hfDisplay === 'normal'
      || (mode !== 'warped' && mode !== 'reference') || !this.srOptions?.srHfMerge) return rgb;
    try {
      const bitmap = await this._hfDisplayTransform(rgb.bitmap, mode, idx, outW, outH, crop, hfDisplay);
      return bitmap ? { ...rgb, bitmap } : rgb;
    } catch (err) {
      console.warn('HF display transform failed; showing normal view', err);
      return rgb;
    }
  }

  /** Separable box blur (horizontal + vertical prefix-sum passes,
   *  edge-renormalized windows) of Float32 RGB planes (3 channels). */
  _boxBlurPlanes(src, w, h, rx, ry) {
    const tmp = new Float32Array(w * h * 3);
    const out = new Float32Array(w * h * 3);
    const prefix = new Float32Array(Math.max(w, h) + 1);
    for (let y = 0; y < h; y++) {
      for (let c = 0; c < 3; c++) {
        prefix[0] = 0;
        for (let x = 0; x < w; x++) prefix[x + 1] = prefix[x] + src[(y * w + x) * 3 + c];
        for (let x = 0; x < w; x++) {
          const lo = Math.max(0, x - rx), hi = Math.min(w - 1, x + rx);
          tmp[(y * w + x) * 3 + c] = (prefix[hi + 1] - prefix[lo]) / (hi - lo + 1);
        }
      }
    }
    for (let c = 0; c < 3; c++) {
      for (let x = 0; x < w; x++) {
        prefix[0] = 0;
        for (let y = 0; y < h; y++) prefix[y + 1] = prefix[y] + tmp[(y * w + x) * 3 + c];
        for (let y = 0; y < h; y++) {
          const lo = Math.max(0, y - ry), hi = Math.min(h - 1, y + ry);
          out[(y * w + x) * 3 + c] = (prefix[hi + 1] - prefix[lo]) / (hi - lo + 1);
        }
      }
    }
    return out;
  }

  /**
   * Separable Gaussian blur of an RGBA bitmap → Float32 RGB planes. The 2D
   * Gaussian factors into horizontal × vertical 1D Gaussians; instead of
   * O(r)-tap passes per axis we use the classic 3-box-pass approximation
   * (same total variance σ² = 3·((2r+1)²−1)/12 per axis), which stays
   * O(W·H) at any radius — matching the merge kernel's Gaussian shape far
   * better than a single box pass.
   */
  _gaussianBlurRgba(rgba, w, h, sigmaX, sigmaY) {
    let planes = new Float32Array(w * h * 3);
    for (let i = 0; i < w * h; i++) {
      planes[i * 3] = rgba[i * 4];
      planes[i * 3 + 1] = rgba[i * 4 + 1];
      planes[i * 3 + 2] = rgba[i * 4 + 2];
    }
    const boxR = (s) => Math.max(0, Math.round((Math.sqrt(4 * s * s + 1) - 1) / 2));
    const rx = boxR(sigmaX), ry = boxR(sigmaY);
    if (rx === 0 && ry === 0) return planes;
    for (let k = 0; k < 3; k++) planes = this._boxBlurPlanes(planes, w, h, rx, ry);
    return planes;
  }

  /**
   * HF display modes for Warped/Reference (display space, mirroring the HF
   * merge's structure): blur radius from the merge's srHfBlur radius mapped
   * to this bitmap's scale; 'lf' = blurred bitmap, 'hf-grey' = 128 + 2·HF,
   * 'hf-reflf' = HF(bitmap) + blurred(reference bitmap at the same
   * geometry) — for the Reference tab itself that recombines to the normal
   * bitmap exactly. Works on a clone; alpha untouched.
   */
  async _hfDisplayTransform(bitmap, mode, idx, outW, outH, crop, hfDisplay) {
    const { rgba, width: w, height: h } = bitmap;
    if (!rgba || !w || !h) return null;
    const radiusSensor = Math.min(32, Math.max(1, Number(this.srOptions?.srHfBlur ?? 4) || 4));
    const scaleX = outW / (crop ? crop.w * this.width : this.width);
    const scaleY = outH / (crop ? crop.h * this.height : this.height);
    // merge kernel sigma = radius/2 (sensor px), mapped to display px
    const sigmaX = Math.max(0.5, (radiusSensor / 2) * scaleX);
    const sigmaY = Math.max(0.5, (radiusSensor / 2) * scaleY);
    const blur = this._gaussianBlurRgba(rgba, w, h, sigmaX, sigmaY);
    let blurRef = null;
    if (hfDisplay === 'hf-reflf' && mode === 'warped') {
      const refRgb = await this._developedPhotoViewRaw('reference', this.refIdx, outW, outH, null, crop, null);
      if (!refRgb?.bitmap) return null;
      blurRef = this._gaussianBlurRgba(refRgb.bitmap.rgba, w, h, sigmaX, sigmaY);
    }
    const out = rgba.slice();
    for (let i = 0; i < w * h; i++) {
      for (let c = 0; c < 3; c++) {
        const o = i * 4 + c;
        const hf = rgba[o] - blur[i * 3 + c];
        let v;
        if (hfDisplay === 'lf') v = blur[i * 3 + c];
        else if (hfDisplay === 'hf-grey') v = 128 + 2 * hf;
        else if (hfDisplay === 'hf-reflf') v = (blurRef ? blurRef[i * 3 + c] : blur[i * 3 + c]) + hf;
        else v = rgba[o];
        out[o] = Math.min(255, Math.max(0, Math.round(v)));
      }
    }
    return { rgba: out, width: w, height: h };
  }

  async _developedPhotoViewRaw(mode, idx, outW, outH, subject, crop = null, opacityMask = null, stageIdx = null) {
    try {
      if (mode === 'warped') {
        // Display warp: develop the frame once (the Original view's cached
        // source, shared + prefetched) and warp the DEVELOPED image by the
        // display grid on the GPU (warp_rgba_window) — ~3 ms warm / ~80 ms
        // cold at 24 MP, vs warp-CFA-then-develop's extra GPU warp +
        // planeToBayer + second full develop per frame. For gather merges
        // (SR, LK-Reloaded) this also matches the merge's own sampling (one
        // mapped position per output pixel, like the gather). For mosaic
        // merges it is a display approximation of the merge's CFA-plane
        // warp (measured mean |Δ| 0.75/255 vs the faithful path, differences
        // at tears/edges only): the faithful warp-then-develop path below
        // remains as the fallback when the subpixel warp is unavailable.
        const sub = await this._subpixelWarpedBitmap(idx, outW, outH, crop, opacityMask, stageIdx)
          .catch((err) => { console.warn('subpixel warped view failed; using mosaic warp', err); return null; });
        if (sub) return sub;
      }
      // Zoomed Original/Reference (no subject-medoid shift to bake in):
      // develop only the visible window instead of the whole frame.
      if (crop && (mode === 'original' || mode === 'reference')
        && !(mode === 'original' && subject && !this.frame(idx)?.isRef)) {
        const srcIdx = mode === 'reference' ? this.refIdx : idx;
        const rect = {
          x0: Math.round(crop.x * this.width), y0: Math.round(crop.y * this.height),
          x1: Math.round((crop.x + crop.w) * this.width), y1: Math.round((crop.y + crop.h) * this.height),
        };
        const cdev = await this._cropDevelopSource(srcIdx, rect).catch(() => null);
        if (cdev?.rgba) {
          const sx0 = Math.max(0, rect.x0 - cdev.origin.x), sy0 = Math.max(0, rect.y0 - cdev.origin.y);
          const sx1 = Math.min(cdev.width, Math.max(sx0 + 1, rect.x1 - cdev.origin.x));
          const sy1 = Math.min(cdev.height, Math.max(sy0 + 1, rect.y1 - cdev.origin.y));
          const gpuBmp = await this._gpuDownsampledBitmap(cdev, outW, outH, sx0, sy0, sx1, sy1, opacityMask);
          return { bitmap: gpuBmp ?? downsampleRGBAWindow(cdev.rgba, cdev.width, cdev.height, sx0, sy0, sx1, sy1, outW, outH), dx: 0, dy: 0, opacityApplied: !!gpuBmp && !!opacityMask };
        }
      }
      // Fit view without a subject shift: serve from the half-size develop
      // when it still covers the pane's device pixels (¼ upload/downsample
      // work); the full-res path below remains for zoomed/shifted views.
      if (!crop && (mode === 'original' || mode === 'reference')
        && !(mode === 'original' && subject && !this.frame(idx)?.isRef)
        && this.width / 2 >= outW) {
        const srcIdx = mode === 'reference' ? this.refIdx : idx;
        const key = this._photoKey(mode, idx, 0, 0);
        const size = `${outW}x${outH}`;
        if (this._rgbCacheSize !== size) {
          this._rgbCache.clear();
          this._rgbCacheSize = size;
        }
        const hit = this._rgbCache.get(key);
        if (hit) return { ...hit, opacityApplied: false };
        const { dev } = await this.photoSourceHalf(srcIdx).catch(() => ({ dev: null }));
        if (dev?.rgba && dev.width >= outW) {
          const gpuBmp = await this._gpuDownsampledBitmap(dev, outW, outH, 0, 0, dev.width, dev.height, opacityMask);
          const entry = { bitmap: gpuBmp ?? downsampleRGBA(dev.rgba, dev.width, dev.height, outW, outH), dx: 0, dy: 0, opacityApplied: !!gpuBmp && !!opacityMask };
          this._rgbCacheSet(key, entry);
          return entry;
        }
      }
      // develop source (cached, full resolution); the expensive part stays identical for
      // full-frame and crop renders
      const { dev, dx, dy } = await this.photoSource(mode, idx, subject, stageIdx);
      const f = this.frame(idx);
      const key = this._photoKey(mode, idx, dx, dy);
      if (crop) {
        // zoomed view: render only the visible region, at pane resolution — no per-size
        // caching (crop bitmaps are cheap to re-box-average from the cached source, and
        // caching them would multiply memory with every zoom/scroll position)
        const wx0 = Math.round(crop.x * dev.width), wy0 = Math.round(crop.y * dev.height);
        const wx1 = Math.max(wx0 + 1, Math.round((crop.x + crop.w) * dev.width));
        const wy1 = Math.max(wy0 + 1, Math.round((crop.y + crop.h) * dev.height));
        const gpuBmp = await this._gpuDownsampledBitmap(dev, outW, outH, wx0, wy0, wx1, wy1, opacityMask);
        return { bitmap: gpuBmp ?? downsampleRGBAWindow(dev.rgba, dev.width, dev.height, wx0, wy0, wx1, wy1, outW, outH), dx, dy, opacityApplied: !!gpuBmp && !!opacityMask };
      }
      const size = `${outW}x${outH}`;
      if (this._rgbCacheSize !== size) {
        this._rgbCache.clear();
        this._rgbCacheSize = size;
      }
      const hit = this._rgbCache.get(key);
      if (hit) return { ...hit, opacityApplied: false };
      const gpuBmp = await this._gpuDownsampledBitmap(dev, outW, outH, 0, 0, dev.width, dev.height, opacityMask);
      const entry = { bitmap: gpuBmp ?? downsampleRGBA(dev.rgba, dev.width, dev.height, outW, outH), dx, dy, opacityApplied: !!gpuBmp && !!opacityMask };
      this._rgbCacheSet(key, entry);
      return entry;
    } catch (err) {
      console.warn(`RGB develop failed (${mode} frame ${idx}); using the gray view`, err);
      return null;
    }
  }

  /**
   * The warped candidate plane as u16 Bayer: prepare_bayer is black-level-neutral
   * (black is only subtracted at the final convert_to_u16), so the plane holds original
   * sensor values — a clamp to [0, whiteLevel] reconstructs a developable frame.
   */
  async warpedBayerU16(idx, gridTexels = null) {
    const plane = await this.alignedPlane(idx, gridTexels);
    const owned = !this.frame(idx).isRef; // the reference frame's plane is the retained ref plane
    const data = await this.planeToBayerU16(plane, this.framesIn[idx]);
    if (owned) plane.buf.destroy();
    return { ...this.framesIn[idx], data, width: plane.w, height: plane.h };
  }

  /** Original (unwarped) frame shifted by a constant (dx, dy) — the subject medoid shift. */
  async shiftedBayerU16(idx, dx, dy) {
    const compPadded = await prepareFrame(this.gpu, this.framesIn[idx], this.padX, this.padY);
    const grid = this.constantGridBuffer(dx, dy);
    const out = new Plane(this.gpu.zeros('shifted', compPadded.size), compPadded.w, compPadded.h);
    const halfTile = this.tileInfo.downscale === 2 ? this.tileInfo.tileSize : this.tileInfo.downscale * this.tileInfo.tileSize;
    this.gpu.dispatch('warp_bayer',
      [{ buffer: compPadded.buf }, { buffer: out.buf }, { buffer: grid },
       { buffer: packUniforms(['i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'i32'],
         [compPadded.w, compPadded.h, halfTile, this.tileInfo.w, this.tileInfo.h, this.tileInfo.downscale,
          0, 0, compPadded.w, compPadded.h]) }],
      groups(compPadded.w, compPadded.h));
    grid.destroy();
    const plane = crop(this.gpu, out, this.padX, this.padY);
    out.buf.destroy();
    const data = await this.planeToBayerU16(plane, this.framesIn[idx]);
    plane.buf.destroy();
    return { ...this.framesIn[idx], data };
  }

  async planeToBayerU16(plane, src) {
    const white = src.whiteLevel > 0 ? src.whiteLevel : 65535;
    const mosaic = src.mosaic ?? 2;
    // GPU convert, packed (convert_to_u16_packed: round + clamp, two samples
    // per u32 word — the readback is directly a Uint16Array, no host loop).
    try {
      const words = Math.ceil(plane.w * plane.h / 2);
      const outBuf = this.gpu.zeros('bayer-u16-packed', words * 4);
      try {
        this.gpu.dispatch('convert_to_u16_packed',
          [{ buffer: plane.buf }, { buffer: outBuf },
           { buffer: packUniforms(['i32', 'i32', 'i32'], [plane.w, plane.h, Math.min(white, 65535)]) }],
          groups(Math.ceil(plane.w / 2), plane.h));
        const bytes = await this.gpu.readBack(outBuf, words * 4);
        return new Uint16Array(bytes).subarray(0, plane.w * plane.h);
      } finally {
        outBuf.destroy();
      }
    } catch (err) {
      console.warn('packed GPU Bayer u16 convert failed; trying unpacked GPU convert', err);
    }
    // GPU convert (the merge pipelines' convert_to_u16 with factor=1 and a
    // zero black buffer: round(in - 0) + 0 clamped to [0, white] — the old
    // JS loop's exact semantics without a 24M-iteration main-thread pass;
    // only the u32->u16 narrowing loop remains). Falls back to the JS loop.
    try {
      const blackBuf = this.gpu.storageFromData('bayer-black', new Float32Array(36));
      const outBuf = this.gpu.zeros('bayer-u16', plane.w * plane.h * 4);
      try {
        this.gpu.dispatch('convert_to_u16',
          [{ buffer: plane.buf }, { buffer: blackBuf }, { buffer: outBuf },
           { buffer: packUniforms(['i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'i32'],
             [plane.w, plane.h, Math.min(white, 65535), 1, mosaic, 0, 0, plane.w, plane.h]) }],
          groups(plane.w, plane.h));
        const u32 = new Uint32Array(await this.gpu.readBack(outBuf, plane.w * plane.h * 4));
        const u16 = new Uint16Array(plane.w * plane.h);
        for (let i = 0; i < u16.length; i++) u16[i] = u32[i];
        return u16;
      } finally {
        blackBuf.destroy();
        outBuf.destroy();
      }
    } catch (err) {
      console.warn('GPU Bayer u16 convert failed; using the CPU loop', err);
    }
    const f32 = new Float32Array(await this.gpu.readBack(plane.buf, plane.size));
    const u16 = new Uint16Array(plane.w * plane.h);
    for (let i = 0; i < u16.length; i++) {
      const v = f32[i];
      u16[i] = v <= 0 ? 0 : v >= white ? white : Math.round(v);
    }
    return u16;
  }

  /**
   * Reference-side state for the full-resolution diagnostics recompute: the merge's
   * own reference prelude (guide → noise-model fit → calibrated GAT → kernel
   * covariance Ω) rebuilt from the merge's reference frame + the merge's retained
   * kernelParams — same kernels, same inputs, same deterministic chain, so the Ω
   * matches the merge's bit-exactly. The merge's reference is frameIndices[0] (merge
   * order), which may differ from the inspection's reference (e.g. when the user
   * excluded it from the merge) — anchoring there is exactly what the merge did.
   * Cached per merged result. Null when the merge cannot be reproduced from session
   * state (crop merges — their frames and alignment geometry differ).
   */
  async srDiagMergeState() {
    const m = this.mergedResult;
    const diag = m?.srDiagnostics;
    if (!diag?.flows || m.crop) { this._srDiagNote = 'crop merges cannot be recomputed from the inspection frames'; return null; }
    const fi = m.mergeContext?.frameIndices;
    if (!fi || !fi.length) { this._srDiagNote = 'merge context is missing its frame list'; return null; }
    if (this._srDiagState?.for === m) return this._srDiagState.st;
    // (a block-windowed region update keeps the result identity AND the original
    // merge's flows/accumulators, so a cached state stays exact for what the views
    // describe; a full re-merge adopts fresh diagnostics in place and clears this
    // cache — see InspectorUI.applyMergedPatch)
    const refFrame = this.framesIn[fi[0]];   // the merge's reference (merge order)
    if (!refFrame) { this._srDiagNote = 'the merge\u2019s reference frame is not in the inspection'; return null; }
    if (!Number.isFinite(m.kernelParams?.k_detail)) { this._srDiagNote = 'merge kernel params are missing (merge predates the diagnostics recompute)'; return null; }
    const white = refFrame.whiteLevel > 0 ? refFrame.whiteLevel : 65535;
    const mosaic = refFrame.mosaic ?? 2;
    let st;
    try {
      st = await buildSrReferenceDiagnostics(this.gpu, refFrame, {
        padX: this.padX, padY: this.padY, white, kernelParams: m.kernelParams,
      });
    } catch (err) {
      this._srDiagNote = `reference state build failed: ${err.message}`;
      return null;
    }
    st = {
      ...st,
      W: this.width, H: this.height, padX: this.padX, padY: this.padY,
      outW: m.width, zoom: diag.zoom ?? m.mergeContext.zoom ?? m.width / this.width,
      nTilesX: this.tileInfo.w, nTilesY: this.tileInfo.h,
      tileSensor: (this.alignmentSetup?.tileSizeArray?.[0] ?? this.tileInfo.tileSize) * mosaic / 2,
      downscale: this.tileInfo.downscale,
      radius: 1,   // the merge's GATHER_RADIUS default (the app never overrides it)
      white,
      frameIndices: fi,
    };
    this._srDiagState = { for: m, st };
    return st;
  }

  /**
   * One merge frame's contribution to a full-resolution diagnostics window: re-runs
   * the merge's per-frame chain (motion prior → robustness → erosion → gather-merge)
   * for exactly the visible output band [wx0,wx1)×[wy0,wy1), reading the accumulators
   * back at output resolution. The refined flow grid is the one retained from the
   * merge, so the weights match the merge's exactly. Returns {num, den, w, h}.
   */
  async srDiagMergeBand(idx, slot, st, wx0, wy0, wx1, wy1) {
    const gpu = this.gpu;
    const { mosaic, cfa, gw, gh } = st;
    const guideBlock = st.guideBlock ?? srGuideBlock(mosaic);
    const isRef = slot === 0;
    const compPadded = await prepareFrame(gpu, this.framesIn[idx], st.padX, st.padY);
    let grid, rob, hfPlane = null;
    try {
      if (isRef) {
        // zero grid → identity flow, wrapped for srMergeDispatch's `.buf` access
        // (the main merge passes the same shape — a Plane around gpu.zeros); rob is
        // never read (is_ref = 1) but must be a valid binding
        grid = { buf: gpu.zeros('sr-hr-grid', st.nTilesX * st.nTilesY * 8) };
        rob = st.refMeans;
      } else {
        const fl = this.mergedResult.srDiagnostics.flows[slot - 1];
        if (!fl || fl.w !== st.nTilesX || fl.h !== st.nTilesY) {
          throw new Error(`flow grid ${fl ? `${fl.w}×${fl.h}` : 'missing'} does not match the session tile grid ${st.nTilesX}×${st.nTilesY}`);
        }
        grid = { buf: gpu.storageFromData('sr-hr-grid', fl.texels) };
        // the slope pair is replayed from the merge context
        const mc = this.mergedResult.mergeContext ?? {};
        rob = computeSrTrust(gpu, st, compPadded, grid, { W: st.W, H: st.H, mosaic, cfa,
          slopeRobustness: !!mc.srSlopeRobustness, slopeK: mc.srSlopeK ?? 0.1 });
      }
      // replay the HF-only gather plane the merge used (retained params in
      // the diagnostics; fall back to the merge context's settings)
      const hfParams = this.mergedResult.srDiagnostics?.hf
        ?? (this.mergedResult.mergeContext?.srHfMerge
          ? srHfParamsOf(this.mergedResult.mergeContext) : null);
      if (hfParams) {
        const hfBase = {
          W: st.W, H: st.H, padX: st.padX, padY: st.padY, mosaic, cfa,
          nTilesX: st.nTilesX, nTilesY: st.nTilesY, tileSensor: st.tileSensor,
          guideBlock, radius: hfParams.radius, sigma: hfParams.sigma, when: hfParams.when,
        };
        hfPlane = (hfParams.kernel === 'box' && hfParams.when === 'before')
          ? srHfBoxPlane(gpu, compPadded, hfBase)
          : srHfPlane(gpu, compPadded, grid, hfBase);
      }
      const bandW = wx1 - wx0, bandH = wy1 - wy0;
      const num = new Plane(gpu.zeros('sr-hr-num', bandW * bandH * 16), bandW, bandH);
      const den = new Plane(gpu.zeros('sr-hr-den', bandW * bandH * 16), bandW, bandH);
      // replay the Jacobian bounds the merge actually used (retained in the
      // diagnostics; fall back to the merge context's toggle, then defaults)
      const diagArea = this.mergedResult.srDiagnostics;
      const mcArea = this.mergedResult.mergeContext ?? {};
      const areaMin = diagArea?.areaMin ?? (mcArea.srDisableJacobian ? 1 : SR_AREA_MIN);
      const areaMax = diagArea?.areaMax ?? (mcArea.srDisableJacobian ? 1 : SR_AREA_MAX);
      srMergeDispatch(gpu, hfPlane ?? compPadded, grid, st.omega, rob, num, den, {
        W: st.W, H: st.H, padX: st.padX, padY: st.padY, outW: st.outW, zoom: st.zoom,
        nTilesX: st.nTilesX, nTilesY: st.nTilesY, tileSensor: st.tileSensor, downscale: guideBlock,
        guideW: gw, guideH: gh, isRef: isRef ? 1 : 0, mosaic, guideBlock, cfa, radius: st.radius,
        x0: wx0, x1: wx1, areaMin, areaMax,
      }, { y0: wy0, y1: wy1 });
      const numF = new Float32Array(await gpu.readBack(num.buf, bandW * bandH * 16));
      const denF = new Float32Array(await gpu.readBack(den.buf, bandW * bandH * 16));
      num.buf.destroy();
      den.buf.destroy();
      return { num: numF, den: denF, w: bandW, h: bandH };
    } finally {
      compPadded.buf.destroy();
      if (grid) grid.buf.destroy();
      if (hfPlane) hfPlane.buf.destroy();
      if (!isRef && rob) rob.buf.destroy();
    }
  }

  /**
   * Full-resolution diagnostics view of the visible region (zoomed views): the
   * merge's per-frame accumulators recomputed at OUTPUT resolution for exactly the
   * visible window — per-pixel weight structure, invisible in the ÷D overview
   * planes. Σ Weights accumulates every participating frame; the per-frame views
   * need only one band. Tone-mapped with the SAME shared whites as the overview
   * planes, so both views agree. Returns null → caller falls back to the overview.
   */
  async srDiagHiRes(idx, mode, crop, outW, outH, linear = true) {
    const m = this.mergedResult;
    const diag = m?.srDiagnostics;
    if (!diag?.flows || !diag.white) { this._srDiagNote = 'merge has no retained per-frame state'; return null; }
    const wx0 = Math.round(crop.x * diag.outW), wy0 = Math.round(crop.y * diag.outH);
    const wx1 = Math.max(wx0 + 1, Math.round((crop.x + crop.w) * diag.outW));
    const wy1 = Math.max(wy0 + 1, Math.round((crop.y + crop.h) * diag.outH));
    if ((wx1 - wx0) * (wy1 - wy0) > SR_DIAG_HIRES_MAX_PX) { this._srDiagNote = `the visible window is larger than the ${SR_DIAG_HIRES_MAX_PX}-px recompute cap`; return null; }
    const st = await this.srDiagMergeState();
    if (!st) return null;   // note already set by srDiagMergeState
    const fi = st.frameIndices;
    const slots = mode === 'sumweights' ? fi.map((_, s) => s) : [fi.indexOf(idx)];
    if (!slots.length || slots.some((s) => s < 0)) { this._srDiagNote = 'frame not part of the merge'; return null; }
    let num = null, den = null, bandW = 0, bandH = 0;
    for (const slot of slots) {
      // single-entry band cache: flipping Contribution ↔ Weights at the same crop
      // reuses the band (the two views tone-map the same accumulators differently)
      const bandKey = `${slot}|${wx0},${wy0},${wx1},${wy1}`;
      let band = this._srBandCache?.for === m && this._srBandCache.key === bandKey
        ? this._srBandCache.band : null;
      if (!band) {
        try {
          band = await this.srDiagMergeBand(fi[slot], slot, st, wx0, wy0, wx1, wy1);
        } catch (err) {
          this._srDiagNote = `band recompute failed: ${err.message}`;
          return null;
        }
        this._srBandCache = { for: m, key: bandKey, band };
      }
      bandW = band.w; bandH = band.h;
      if (!den) { num = band.num; den = band.den; }
      else {
        for (let i = 0; i < den.length; i++) { num[i] += band.num[i]; den[i] += band.den[i]; }
      }
    }
    const plane = mode === 'contribution' ? num : den;   // weights + Σ weights both read den
    const white = mode === 'contribution' ? diag.white.contribution
      : mode === 'weights' ? diag.white.weights : diag.white.sumWeights;
    const base = srDiagRGBBitmap(plane, bandW, bandH, white, { linear });
    return downsampleRGBAWindow(base.rgba, base.width, base.height, 0, 0, base.width, base.height, outW, outH);
  }

  /**
   * Super-resolution merge diagnostics (Contribution / Weights / Σ Weights tabs).
   * The merge collected per-frame accumulators (payload.srDiagnostics): per frame
   * the numerator Σ w·v ("contribution") and denominator Σ w ("weights") over that
   * frame's gathered same-color samples — robustness and the local input-area
   * (Jacobian) factor included, exactly what eq. 1 sums across frames
   * sums across frames — plus the output's total denominator Σ_frames w (frame-
   * independent, like the Merged/Reference views). Rendered per channel with a
   * shared white point, linear by default (γ 1/2.2 optional — see the γ toggle;
   * gamma lifts near-zero weights so holes stay visible but flattens magnitudes);
   * R/G/B imbalance in the weight views IS the per-channel-weight signal behind
   * RGB stripes/dots.
   * Fit zoom renders the merge's ÷D overview planes; zoomed views recompute the
   * visible region at OUTPUT resolution from the retained merge state (exact
   * accumulators — see srDiagHiRes), falling back to the overview planes when the
   * window is too large to read back.
   */
  async renderSrDiagView(idx, params) {
    const m = this.mergedResult;
    const diag = m?.srDiagnostics;
    const outW = params.outWidth, outH = params.outHeight;
    const linear = params.linear ?? true;
    const blank = () => ({ bitmap: { rgba: new Uint8ClampedArray(outW * outH * 4), width: outW, height: outH } });
    if (!diag) {
      return { ...blank(), info: 'no super-resolution merge result yet — these views show the per-frame merge accumulators (merge with the Super-res algorithm first)' };
    }
    const slot = m.mergeContext?.frameIndices?.indexOf(idx) ?? -1;
    let plane, white, title;
    if (params.mode === 'sumweights') {
      plane = diag.totalDen;
      white = diag.white.sumWeights;
      title = 'total merge weights Σ_frames w — the output denominator; R/G/B imbalance here is per-channel weight error (the RGB-stripe/dot signal)';
    } else {
      if (slot < 0 || !diag.frames[slot]) {
        return { ...blank(), info: 'this frame was excluded from the merge — no accumulators exist for it' };
      }
      const fr = diag.frames[slot];
      if (params.mode === 'contribution') {
        plane = fr.num;
        white = diag.white.contribution;
        title = `frame ${String(idx).padStart(2, '0')} contribution — numerator Σ weight × brightness over its gathered same-color samples (eq. 1, before the cross-frame sum)`;
      } else {
        plane = fr.den;
        white = diag.white.weights;
        title = `frame ${String(idx).padStart(2, '0')} weights — denominator Σ weight over its gathered same-color samples (robustness × local input-area factor; its share of the output denominator)`;
      }
    }
    let bitmap, crop = null, hiRes = false;
    this._srDiagNote = null;
    if (params.crop) {
      // zoomed view: recompute the visible region at OUTPUT resolution (per-pixel
      // weight structure — the ÷D overview planes average it away); falls back to
      // the overview plane when the window is too large or the merge's state is
      // not reproducible from the session (crop merges)
      bitmap = await this.srDiagHiRes(idx, params.mode, params.crop, outW, outH, linear);
      if (bitmap) { crop = params.crop; hiRes = true; }
    }
    if (!bitmap && !params.crop) {
      const base = srDiagRGBBitmap(plane, diag.w, diag.h, white, { linear });
      bitmap = downsampleRGBA(base.rgba, base.width, base.height, outW, outH);
    }
    if (!bitmap) {
      // zoomed but past the recompute cap: window the overview plane
      const base = srDiagRGBBitmap(plane, diag.w, diag.h, white, { linear });
      const wx0 = Math.round(params.crop.x * diag.w), wy0 = Math.round(params.crop.y * diag.h);
      const wx1 = Math.max(wx0 + 1, Math.round((params.crop.x + params.crop.w) * diag.w));
      const wy1 = Math.max(wy0 + 1, Math.round((params.crop.y + params.crop.h) * diag.h));
      bitmap = downsampleRGBAWindow(base.rgba, base.width, base.height, wx0, wy0, wx1, wy1, outW, outH);
      crop = params.crop;
    }
    const scaleNote = hiRes
      ? 'full-resolution recompute of the visible region (exact merge accumulators)'
      : params.crop
        ? `overview plane at ÷${diag.D}${this._srDiagNote ? ` — recompute unavailable (${this._srDiagNote})` : ' — zoom in further for per-pixel detail'}`
        : `overview plane ÷${diag.D} of the ${diag.outW}×${diag.outH} merge output`;
    const info = `${title} · shared white = ${white.toPrecision(4)} raw (99.5th pct)`
      + ` · ${linear ? 'linear' : 'γ 1/2.2'} · ${scaleNote}`;
    return { bitmap, info, crop };
  }

  /**
   * Super-resolution per-frame refined LK flow ("Flow" tab): the tile-resolution
   * flow grid each comparison frame's sr_merge stage warps by (payload
   * .srDiagnostics.flows, retained from the merge). This is what the merge
   * actually uses — the Alignment tab renders the coarser pre-refinement match,
   * which can look harmless while the refined flow scatters by whole texture
   * periods on self-similar content (fur!) — the root of the rainbow-band
   * weight patterns. CPU-rendered and crop-aware at native grid resolution:
   * unlike the accumulator views, no recompute is ever needed (the grid IS the
   * merge's data), so zooming works everywhere the merge itself does.
   */
  renderSrFlowView(idx, params) {
    const m = this.mergedResult;
    const diag = m?.srDiagnostics;
    const outW = params.outWidth, outH = params.outHeight;
    const blank = (info) => ({ bitmap: { rgba: new Uint8ClampedArray(outW * outH * 4), width: outW, height: outH }, info });
    if (!diag?.flows?.length) {
      return blank('no super-resolution merge result yet — the Flow view shows the refined LK flow each comparison frame is warped by (merge with the Super-res algorithm first)');
    }
    const slot = m.mergeContext?.frameIndices?.indexOf(idx) ?? -1;
    if (slot <= 0) {
      return blank(slot === 0
        ? 'reference frame · never warped — every comparison frame\u2019s flow is measured against it'
        : 'this frame was excluded from the merge — no flow exists for it');
    }
    const fl = diag.flows[slot - 1];
    if (!fl?.texels?.length) return blank('no retained flow grid for this frame');
    const geo = this.srFlowGeo(diag);
    const white = this.srFlowWhite(diag);
    const bmp = srFlowBitmap(fl, geo, outW, outH, { crop: params.crop ?? null, white });
    // this frame's magnitudes (level-0 px → sensor px) for the info line
    const mags = [];
    for (let i = 0; i < fl.texels.length; i += 2) mags.push(Math.hypot(fl.texels[i], fl.texels[i + 1]));
    mags.sort((a, b) => a - b);
    const med = mags[Math.floor(mags.length / 2)], mx = mags[mags.length - 1];
    // largest flow step between adjacent grid nodes, vs the node pitch: the gather
    // map compresses (a stripe of output pixels gathers from near the same input
    // site — "stretched pixels") wherever the step/pitch ratio approaches −1, and
    // FOLDS beyond it; a magnitude-only bound, but the failure mode is loud
    let maxStep = 0;
    for (let j = 0; j < fl.h; j++) {
      for (let i = 0; i < fl.w; i++) {
        const k = (j * fl.w + i) * 2;
        if (i + 1 < fl.w) maxStep = Math.max(maxStep,
          Math.hypot(fl.texels[k + 2] - fl.texels[k], fl.texels[k + 3] - fl.texels[k + 1]));
        if (j + 1 < fl.h) maxStep = Math.max(maxStep,
          Math.hypot(fl.texels[k + fl.w * 2] - fl.texels[k], fl.texels[k + fl.w * 2 + 1] - fl.texels[k + 1]));
      }
    }
    const pitch = geo.tileSensor / geo.downscale;   // node spacing in level-0 px
    const stretchNote = maxStep > pitch ? ' · node steps exceed the pitch — local folding (stretched-pixel regions)'
      : maxStep > pitch / 3 ? ' · node steps exceed pitch/3 — ≥3× compression stripes'
      : '';
    const info = `frame ${String(idx).padStart(2, '0')} LK flow — the refined per-tile flow the merge warps this frame by (the Alignment tab shows the coarser pre-refinement match)`
      + ` · median |flow| = ${med.toPrecision(3)} l0-px (${(med * geo.downscale).toFixed(1)} sensor px) · max = ${mx.toPrecision(3)} l0-px (${(mx * geo.downscale).toFixed(1)} sensor px)`
      + ` · hue = direction, brightness = magnitude, saturation = ${white.toPrecision(3)} l0-px (99.5th pct, all frames)`
      + ` · max |node step| = ${maxStep.toPrecision(3)} l0-px (pitch ${pitch.toFixed(1)})${stretchNote}`
      + (bmp.arrowsDrawn ? ' · white arrows = tile nodes' : ' · zoom in for tile arrows');
    return { bitmap: { rgba: bmp.rgba, width: outW, height: outH }, info, crop: params.crop ?? null };
  }

  /** Sensor geometry for the SR flow views (view + thumbnails): the same tile
   *  / zoom parameters the merge ran with (mirrors srDiagMergeState's st). */
  srFlowGeo(diag) {
    const mosaic = this.framesIn[0]?.mosaic ?? 2;
    return {
      frameW: this.width, frameH: this.height,
      padX: this.padX, padY: this.padY,
      zoom: diag.zoom ?? this.mergedResult?.mergeContext?.zoom ?? (this.mergedResult ? this.mergedResult.width / this.width : 1),
      tileSensor: (this.alignmentSetup?.tileSizeArray?.[0] ?? this.tileInfo.tileSize) * mosaic / 2,
      downscale: srGuideBlock(mosaic), // retained SR flows are in LK-plane (guideBlock) px
      outFullW: diag.outW, outFullH: diag.outH,
    };
  }

  /** Shared flow saturation scale (99.5th pct across all frames), cached per
   *  merged result — one scale for the view and its thumbnails. */
  srFlowWhite(diag) {
    if (this._srFlowWhite?.for !== this.mergedResult) {
      this._srFlowWhite = { for: this.mergedResult, white: srFlowWhite(diag.flows) };
    }
    return this._srFlowWhite.white;
  }

  /**
   * Edge-prior debug view: the session's dense semantic/depth edge map as a
   * grayscale image (dark = object/depth boundary the motion prior will not
   * smooth across, light = one object). Frame-independent (reference-frame
   * fractions), crop-aware like the photo views. Without an edge map (the
   * session aligned with the plain pyramid search) renders a placeholder
   * that says so — the absence is itself the diagnostic.
   */
  renderEdgePriorView(params) {
    const outW = Math.max(1, params.outWidth || 512), outH = Math.max(1, params.outHeight || 384);
    const rgba = new Uint8ClampedArray(outW * outH * 4);
    const em = edgeMapData(this.edgeMap);
    if (!em) {
      rgba.fill(56);
      for (let i = 3; i < rgba.length; i += 4) rgba[i] = 255;
      return {
        bitmap: { rgba, width: outW, height: outH },
        info: 'edge prior: no edge map on this session — align with "Pyramid + semantic edge prior" (Custom plan) to compute one',
        crop: null,
      };
    }
    const crop = params.crop || null;
    const cx0 = crop ? crop.x : 0, cy0 = crop ? crop.y : 0;
    const cw = crop ? crop.w : 1, ch = crop ? crop.h : 1;
    for (let py = 0; py < outH; py++) {
      const fy = cy0 + ((py + 0.5) / outH) * ch;
      for (let px = 0; px < outW; px++) {
        const fx = cx0 + ((px + 0.5) / outW) * cw;
        const v = Math.min(1, Math.max(0, sampleGridBilinear(em.data, em.width, em.height, fx, fy)));
        const g = Math.round(255 * (1 - Math.pow(v, 0.6)));
        const o = (py * outW + px) * 4;
        rgba[o] = g; rgba[o + 1] = g; rgba[o + 2] = g; rgba[o + 3] = 255;
      }
    }
    if (!this.edgeMap._priorStats) {
      let n02 = 0, n05 = 0;
      for (let i = 0; i < em.width * em.height; i++) {
        if (em.data[i] > 0.2) n02++;
        if (em.data[i] > 0.5) n05++;
      }
      this.edgeMap._priorStats = { frac02: n02 / (em.width * em.height), frac05: n05 / (em.width * em.height) };
    }
    const parts = [];
    if (this.edgeMap.samEdge) parts.push(`SlimSAM${this.edgeMap.samEdge.kept != null ? ` · ${this.edgeMap.samEdge.kept} masks` : ''}`);
    if (this.edgeMap.depthEdge) parts.push('Depth Anything v3');
    const st = this.edgeMap._priorStats;
    return {
      bitmap: { rgba, width: outW, height: outH },
      info: `edge prior (${parts.join(' + ') || 'combined'}): ${em.width}x${em.height} · dark = object/depth boundary the motion prior will not smooth across · strong-edge pixels ${(st.frac02 * 100).toFixed(1)}% >0.2, ${(st.frac05 * 100).toFixed(2)}% >0.5`,
      crop,
    };
  }

  async renderFrame(idx, params) {
    const f = this.frame(idx);
    switch (params.mode) {

      case 'mask': {
        // the selected merge algorithm's keep/discard weights for this frame, computed
        // on demand from the session's alignment grids (see maskFor above)
        const algorithm = params.algorithm ?? 'fast';
        const noiseReduction = params.noiseReduction ?? 13;
        if (f.isRef) {
          return await this.maskFor(idx, { algorithm, noiseReduction }).then((m) => ({
            bitmap: { rgba: m.rgba, width: m.width, height: m.height },
            info: 'reference frame · merged with weight 1 (robustness is defined against the reference)',
          }));
        }
        const m = await this.maskFor(idx, { algorithm, noiseReduction });
        const mean = ` · mean weight ${m.mean.toFixed(3)}${m.robustEdited ? ' · painted robustness override applied' : ''}`;
        const info = algorithm === 'hq'
          ? `frequency merge mismatch weight per ${2 * TILE_MERGE}-sensor-px tile · clamp(1 − 10·(mismatch − 0.2)), interior mean → 0.12 · black = tile discarded${mean}`
          : algorithm === 'sr'
            ? `monochrome robustness R̂ (Wronski 2019 eq. 5–9, fig. 11; channel-summed color distance) · motion prior s = 2 where tile flow varies > ${SR_ROBUSTNESS.m_th} sensor px · 5×5 erosion applied${mean}`
            : `spatial merge weight · clamp(1 − |Δblur|/(noise σ ${(m.noiseSd ?? 0).toFixed(1)} / robustness ${(m.robustness ?? 0).toFixed(3)})) per Bayer quad · black = discarded${mean}`;
        return { bitmap: { rgba: m.rgba, width: m.width, height: m.height }, info };
      }

      case 'merged': {
        // the merged result (set by the UI after an inspector merge), developed to RGB
        // with the whole flashraw chain — the same image the old preview pane showed.
        // Mode is burst-level, so `idx` is ignored. Cached per output size; falls back
        // to the gray block view when flashraw cannot develop our DNG.
        const m = this.mergedResult;
        if (!m) {
          return { bitmap: grayBitmapFromValues(new Float32Array(1), 1, 1, 1), info: 'no merged result yet' };
        }
        const outW = params.outWidth, outH = params.outHeight;
        const cropNote = m.crop
          ? ` · CROP ${m.width}×${m.height} of ${m.crop.fullWidth}×${m.crop.fullHeight} at (x ${m.crop.x0}, y ${m.crop.y0})`
          : '';
        let bitmap = null, crop = null, developed = false;
        if (params.crop) {
          // zoomed view: render only the visible region at pane resolution (never cached —
          // every pan/zoom position would otherwise pin a pane-sized bitmap)
          try {
            const dev = await this.developSourceCached('merged', () => ({ ...m, data: m.pixels }));
            const wx0 = Math.round(params.crop.x * dev.width), wy0 = Math.round(params.crop.y * dev.height);
            const wx1 = Math.max(wx0 + 1, Math.round((params.crop.x + params.crop.w) * dev.width));
            const wy1 = Math.max(wy0 + 1, Math.round((params.crop.y + params.crop.h) * dev.height));
            bitmap = downsampleRGBAWindow(dev.rgba, dev.width, dev.height, wx0, wy0, wx1, wy1, outW, outH);
            crop = params.crop;
            developed = true;
          } catch (err) {
            console.warn('merged RGB develop failed; using the gray view', err);
          }
        }
        if (!bitmap && !params.crop) {
          // `for` ties the overview to the exact result object it was rendered from:
          // a render of the previous merge still in flight when a re-merge lands
          // must not resurrect its bitmap into the new result's cache entry
          bitmap = this._mergedCache && this._mergedCache.for === m
            && this._mergedCache.w === outW && this._mergedCache.h === outH
            ? this._mergedCache.bitmap : null;
          if (!bitmap) {
            try {
              const dev = await this.developSourceCached('merged', () => ({ ...m, data: m.pixels }));
              bitmap = downsampleRGBA(dev.rgba, dev.width, dev.height, outW, outH);
              developed = true;
            } catch (err) {
              console.warn('merged RGB develop failed; using the gray view', err);
            }
            if (!bitmap) {
              // gray fallback: sample a single channel (Bayer mosaic, or the green
              // channel of a linear RGB super-resolution result)
              const stride = m.linear ? 3 : 1;
              const chan = m.linear ? 1 : 0;
              const gray = new Uint16Array(m.width * m.height);
              for (let i = 0; i < gray.length; i++) gray[i] = m.pixels[i * stride + chan];
              const values = downsampleU16(gray, m.width, m.height, outW, outH);
              const black = m.blackLevel.reduce((a, b) => a + b, 0) / m.blackLevel.length;
              let max = 0;
              for (let i = 0; i < values.length; i++) {
                values[i] -= black;
                if (values[i] > max) max = values[i];
              }
              bitmap = grayBitmapFromValues(values, outW, outH, Math.max(max, 1e-6));
            }
            this._mergedCache = { for: m, w: outW, h: outH, bitmap, developed };
          }
          developed = this._mergedCache.developed;
        }
        return {
          bitmap,
          crop,
          info: developed
            ? `merged result of ${m.count} frames · developed RGB (${m.linear ? 'linear RGB — no demosaic needed' : 'demosaic'}, WB, color matrix, sRGB)${cropNote} · "Download DNG" below`
            : `merged result of ${m.count} frames · gray tonemap (flashraw develop failed)${cropNote} · "Download DNG" below`,
        };
      }

      case 'contribution':
      case 'weights':
      case 'sumweights':
        // super-resolution merge diagnostics: the per-frame merge accumulators
        // collected by merge_superres (payload.srDiagnostics) — see renderSrDiagView
        return this.renderSrDiagView(idx, params);

      case 'srflow':
        // super-resolution per-frame refined LK flow — what the merge actually
        // warps by (the Alignment tab shows the coarser pre-refinement match)
        return this.renderSrFlowView(idx, params);

      case 'edgeprior':
        // debug: the dense edge map behind the edge-prior aligner /
        // refinement pairwise weights (see renderEdgePriorView)
        return this.renderEdgePriorView(params);

      case 'lkr-alignment': {
        // LK-Reloaded's solver-refined motion (per-tile affine + local blocks),
        // rendered from the merge's retained diagnostics — the same optical-flow
        // colors as the grid view, but the motion the merge actually used. Only
        // exists after a merge (the solver computes it during reconstruction).
        const m = this.mergedResult;
        const diag = m?.lkrDiagnostics;
        const outW = params.outWidth, outH = params.outHeight;
        if (!diag) {
          return { bitmap: { rgba: new Uint8ClampedArray(outW * outH * 4), width: outW, height: outH },
                   info: 'no LK-Reloaded merge result yet — the solver-refined motion exists only after a merge (press Merge)' };
        }
        // the merge reorders frames (reference first): map session idx → merge frame
        const mergeIdxA = m.mergeContext?.frameIndices?.indexOf(idx) ?? -1;
        if (mergeIdxA < 0) {
          return { bitmap: { rgba: new Uint8ClampedArray(outW * outH * 4), width: outW, height: outH },
                   info: 'this frame was excluded from the LK-Reloaded merge — the solver never computed its motion' };
        }
        const scale = params.alignmentScale;
        if (f.isRef || mergeIdxA === 0) {
          return { bitmap: { rgba: new Uint8ClampedArray(outW * outH * 4), width: outW, height: outH },
                   info: 'reference frame · the solver fixes its motion at identity (uniform black)' };
        }
        let offsetX = 0, offsetY = 0;
        if (params.subject) {
          [offsetX, offsetY] = this.lkrSubjectMedoidOffset(diag, mergeIdxA, params.subject);
        }
        const bitmap = renderLkrMotionField(diag, mergeIdxA, outW, outH, { scale, offsetX, offsetY });
        let info = `LK-Reloaded solver motion · per-tile affine + 16-px local blocks, refined during the solve · saturates at ${scale} level-0 px (${scale * 2} sensor px)`;
        if (params.subject) info += ' · RELATIVE to subject medoid';
        return { bitmap, info };
      }

      case 'lkr-weights': {
        // the solver's robust data-term weights of the last HQS iteration (what
        // the merge actually applied), pooled per 16-px local block
        const m = this.mergedResult;
        const diag = m?.lkrDiagnostics;
        const outW = params.outWidth, outH = params.outHeight;
        if (!diag) {
          return { bitmap: { rgba: new Uint8ClampedArray(outW * outH * 4), width: outW, height: outH },
                   info: 'no LK-Reloaded merge result yet — the robustness weights exist only after a merge (press Merge)' };
        }
        const mergeIdxW = m.mergeContext?.frameIndices?.indexOf(idx) ?? -1;
        if (mergeIdxW < 0) {
          return { bitmap: { rgba: new Uint8ClampedArray(outW * outH * 4), width: outW, height: outH },
                   info: 'this frame was excluded from the LK-Reloaded merge — the solver never computed its weights' };
        }
        if (f.isRef || mergeIdxW === 0) {
          return { bitmap: { rgba: new Uint8ClampedArray(outW * outH * 4).fill(255), width: outW, height: outH },
                   info: 'reference frame · merged with weight 1 (robustness is defined against the reference)' };
        }
        const bitmap = renderLkrWeights(diag, mergeIdxW, outW, outH);
        const nb = Math.ceil(diag.tileEdge / diag.block) ** 2;
        const K = diag.wt.length / (diag.tiles.length * nb);
        let mean = 0;
        for (let t = 0; t < diag.tiles.length; t++) mean += diag.wt[(t * K + mergeIdxW) * nb];
        mean /= diag.tiles.length * nb;
        return { bitmap,
                 info: `LK-Reloaded robust weights · Cauchy + temporal test + 3-px spread of the LAST HQS iteration, mean per 16-px block · black = discarded · mean weight ${mean.toFixed(3)} over ${diag.tiles.length} tiles` };
      }

      case 'alignment': {
        // the shift field exactly as the warp applies it: each display pixel area-averages
        // the warp's interpolated shifts (warp_bayer bilinear / warp_xtrans normalized-span
        // diamond weights — the kernel picks by mosaic) over its source box, then maps the
        // mean vector to optical-flow colors:
        // hue = shift direction, brightness = magnitude (the reference's zero grid is black)
        const ti = this.tileInfo;
        const halfTile = ti.downscale === 2 ? ti.tileSize : ti.downscale * ti.tileSize;
        // Alignment stage slider: an intermediate stage shows the raw
        // captured grid for that phase (pre-refinement, pre-mesh); the
        // final slider position (stageIdx null) is today's display path.
        const stageTexels = (!f.isRef && params.stageIdx != null)
          ? this.stageDisplayTexels(idx, params.stageIdx) : null;
        const stageDesc = stageTexels ? this.stageListFor(idx)[params.stageIdx] : null;
        const dispTexels = stageTexels ?? (f.isRef ? null : await this.displayFloatTexels(idx));
        const gridBuf = f.isRef
          ? this.gpu.zeros('align-field-grid', ti.w * ti.h * 8)  // zero grid → uniform black
          // float texels (vec2<f32> kernel): mesh/refined gradients stay
          // smooth between nodes instead of quantizing to integer levels
          // with one-tile lerp bands; integer grids convert exactly.
          : this.gpu.storageFromData('align-field-grid', Float32Array.from(dispTexels));
        // subject-relative display: subtract the subject medoid shift (computed on the
        // same display texels being rendered); explicit offsets remain as a legacy path
        let offsetX = params.offsetX || 0, offsetY = params.offsetY || 0;
        if (params.subject && !f.isRef && !stageTexels) {
          [offsetX, offsetY] = this.subjectMedoidShift(idx, params.subject, await this.medoidReferenceTexels(idx));
        }
        const outW = params.outWidth, outH = params.outHeight;
        const out = this.gpu.zeros('align-rgba8', outW * outH * 4);
        this.gpu.dispatch('align_field_rgba8',
          [{ buffer: gridBuf }, { buffer: out },
           { buffer: packUniforms(['i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'f32', 'f32', 'f32'],
             [this.width + 2 * this.padX, this.height + 2 * this.padY, outW, outH,
              ti.w, ti.h, halfTile, ti.downscale !== 2 ? 1 : 0, params.alignmentScale, offsetX, offsetY]) }],
          groups(outW, outH));
        const packed = await this.gpu.readBack(out, outW * outH * 4);
        out.destroy();
        gridBuf.destroy();
        if (f.isRef) {
          return { bitmap: { rgba: rgbaFromPackedU32(packed), width: outW, height: outH },
                   info: 'reference frame · alignment is zero by definition (uniform black)' };
        }
        let info = `alignment colors saturate at ${params.alignmentScale} level-0 px (${params.alignmentScale * ti.downscale} sensor px), shared by all frames · hue = direction, brightness = magnitude`;
        info += ' · bilinearly interpolated per pixel, exactly like the warp';
        if (stageDesc) info += ` · stage: ${stageDesc.label} (pre-refinement${params.subject ? ', not subject-relative' : ''})`;
        else if (params.subject) info += ' · RELATIVE to subject medoid';
        return { bitmap: { rgba: rgbaFromPackedU32(packed), width: outW, height: outH }, info };
      }

      case 'difference': {
        const ref = this.refCropped;
        const aligned = await this.alignedPlane(idx);
        const alignedOwned = !f.isRef; // the reference frame's "aligned" plane is the retained ref plane
        let gain = 1, offset = 0, fitNote = '';
        if (params.matchExposure) {
          const subjFit = (params.subject && this.calibrated) ? await this.subjectMatch(idx, params.subject) : null;
          if (subjFit) {
            gain = subjFit.gain; offset = subjFit.offset;
            fitNote = `subject robust fit (${params.subject.kind === 'mask' ? 'inside mask' : 'inside subject area'}, ${(subjFit.inlierFraction * 100).toFixed(0)}% inliers)`;
          } else {
            const global = await this.globalMatch(idx);
            gain = global.gain; offset = global.offset;
            fitNote = params.subject && !this.calibrated ? 'global fit (subject fit needs calibration)' : 'global fit';
          }
        }
        // render-time statistics (mean |diff|), exactly like Swift's texture_stats on the
        // freshly built abs-difference texture
        const diffPlane = new Plane(this.gpu.zeros('diff-f32', ref.size), ref.w, ref.h);
        this.gpu.dispatch('diff_f32',
          [{ buffer: ref.buf }, { buffer: aligned.buf }, { buffer: diffPlane.buf },
           { buffer: packUniforms(['i32', 'i32', 'f32', 'f32'], [ref.w, ref.h, gain, offset]) }],
          groups(ref.w, ref.h));
        const meanAbsDiff = await this.planeMean(diffPlane);
        diffPlane.buf.destroy();

        const white = params.diffWhiteOverride ?? params.diffGain * meanAbsDiff;
        const outW = params.outWidth, outH = params.outHeight;
        const out = this.gpu.zeros('diff-rgba8', outW * outH * 4);
        this.gpu.dispatch('diff_rgba8',
          [{ buffer: ref.buf }, { buffer: aligned.buf }, { buffer: out },
           { buffer: packUniforms(['i32', 'i32', 'i32', 'i32', 'f32', 'f32', 'f32'],
             [ref.w, ref.h, outW, outH, gain, offset, white]) }],
          groups(outW, outH));
        const packed = await this.gpu.readBack(out, outW * outH * 4);
        out.destroy();
        if (alignedOwned) aligned.buf.destroy();

        let info = 'red = warped brighter than reference, blue = warped darker, black = equal';
        info += params.diffWhiteOverride != null
          ? ` · white point ${white.toFixed(0)} (shared)`
          : ` · white point ${white.toFixed(0)} (per-frame)`;
        if (params.matchExposure) {
          info += ` · ΔEV ${(-Math.log2(gain)).toFixed(3)} (${fitNote}: gain ${gain.toFixed(3)}, offset ${offset >= 0 ? '+' : ''}${offset.toFixed(1)}) · mean |diff| ${meanAbsDiff.toFixed(1)}`;
        } else {
          info += ' · raw difference (no brightness match)';
        }
        return { bitmap: { rgba: rgbaFromPackedU32(packed), width: outW, height: outH }, info };
      }

      case 'original':
      case 'warped':
      case 'reference': {
        // preferred path: true RGB — the frame's Bayer data (or the warped plane,
        // converted back to u16 Bayer) is developed with the whole flashraw chain and
        // box-averaged to the display size, cached per (frame, view, shift, size).
        // Zoomed-in views pass a normalized `crop`: only the visible region is rendered,
        // at pane resolution, so detail stays 1:1 with the screen at any zoom.
        const stageTexels = (params.mode === 'warped' && params.stageIdx != null && !f.isRef)
          ? this.stageDisplayTexels(idx, params.stageIdx) : null;
        const stageLabel = stageTexels ? this.stageListFor(idx)[params.stageIdx]?.label : null;
        const rgb = await this.developedPhotoView(params.mode, idx, params.outWidth, params.outHeight, params.subject, params.crop || null, params.opacityMask || null, params.hfDisplay || 'normal', params.stageIdx ?? null);
        if (rgb) {
          const DEV = 'developed RGB (demosaic, as-shot WB, color matrix, sRGB)';
          const info = params.mode === 'reference'
            ? `reference frame · ${DEV}`
            : params.mode === 'warped'
              ? `warped candidate frame${stageLabel ? ` · stage: ${stageLabel} (pre-refinement)` : ''} · ${DEV}`
              : (params.subject && !f.isRef
                  ? `original frame, shifted by (${rgb.dx}, ${rgb.dy}) l0-px to match the subject medoid · ${DEV}`
                  : `original frame, exposure-equalized · ${DEV}`);
          return { bitmap: rgb.bitmap, info, crop: params.crop || null, opacityApplied: !!rgb.opacityApplied };
        }
        // fallback: the original gray tonemap (flashraw unavailable / develop failed)
        let plane, owned, info;
        if (params.mode === 'reference') {
          plane = this.refCropped; owned = false;
          info = 'reference frame';
        } else if (params.mode === 'warped') {
          plane = await this.alignedPlane(idx, stageTexels); owned = !this.frame(idx).isRef;
          info = `warped candidate frame${stageLabel ? ` · stage: ${stageLabel} (pre-refinement)` : ''}`;
        } else {
          const fSel = this.frame(idx);
          if (fSel.isRef) {
            plane = this.refCropped; owned = false;
            info = 'reference frame · unwarped by definition';
          } else {
            const compPadded = await prepareFrame(this.gpu, this.framesIn[idx], this.padX, this.padY);
            if (params.subject) {
              // shift the unwarped frame by the subject medoid shift, so it stays
              // registered with the reference over the subject (like the alignment
              // views, which treat the subject medoid as zero)
              const [dx, dy] = this.subjectMedoidShift(idx, params.subject, await this.medoidReferenceTexels(idx));
              const grid = this.constantGridBuffer(dx, dy);
              const out = new Plane(this.gpu.zeros('shifted', compPadded.size), compPadded.w, compPadded.h);
              const halfTile = this.tileInfo.downscale === 2 ? this.tileInfo.tileSize : this.tileInfo.downscale * this.tileInfo.tileSize;
              this.gpu.dispatch('warp_bayer',
                [{ buffer: compPadded.buf }, { buffer: out.buf }, { buffer: grid },
                 { buffer: packUniforms(['i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'i32'],
                   [compPadded.w, compPadded.h, halfTile, this.tileInfo.w, this.tileInfo.h, this.tileInfo.downscale,
                    0, 0, compPadded.w, compPadded.h]) }],
                groups(compPadded.w, compPadded.h));
              grid.destroy();
              plane = crop(this.gpu, out, this.padX, this.padY);
              out.buf.destroy();
              owned = true;
              info = `original (unwarped) frame, shifted by (${dx}, ${dy}) l0-px to match the subject medoid`;
            } else {
              plane = crop(this.gpu, compPadded, this.padX, this.padY);
              compPadded.buf.destroy();
              owned = true;
              info = 'original (unwarped) frame, exposure-equalized';
            }
          }
        }

        // white point: brightest pooled pixel (calibration data when available)
        let white;
        if (idx === this.refIdx) {
          white = this.refMax || await this.planeMaxPooled(plane);
        } else {
          white = this.frameData.get(idx)?.warpedMax || await this.planeMaxPooled(plane);
        }
        white = Math.max(white, 1e-6);

        const outW = params.outWidth, outH = params.outHeight;
        const out = this.gpu.zeros('gray-rgba8', outW * outH * 4);
        this.gpu.dispatch('gray_rgba8',
          [{ buffer: plane.buf }, { buffer: out },
           { buffer: packUniforms(['i32', 'i32', 'i32', 'i32', 'f32'], [plane.w, plane.h, outW, outH, white]) }],
          groups(outW, outH));
        const packed = await this.gpu.readBack(out, outW * outH * 4);
        out.destroy();
        if (owned) plane.buf.destroy();
        info += ` · white = brightest pooled pixel ${white.toFixed(0)}`;
        return { bitmap: { rgba: rgbaFromPackedU32(packed), width: outW, height: outH }, info };
      }

      default:
        throw new Error(`unknown inspection mode ${params.mode}`);
    }
  }
}
