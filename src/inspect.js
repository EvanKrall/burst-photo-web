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
import { ROBUSTNESS as SR_ROBUSTNESS, buildSrReferenceDiagnostics, srMergeDispatch, srGuideBlock } from './merge_superres.js';
import { buildLKGradHess, intGridPlaneToFloatFlow, refineFlowLK, computeRoundedRefinedGrids } from './burst/align.js';
import {
  buildSpatialRefState, computeSpatialWeight, buildFrequencyMaskState,
  computeFrequencyMismatch, frequencyMismatchWeight, buildSrMaskRefState, computeSrTrust,
} from './burst/trust.js';
import {
  alignmentStats, alignmentRoughness, alignmentVariationInRoi, alignmentVariationInMask, diffScoreInMask, normalizeRoi,
  brightnessMatchValues, robustBrightnessMatchValues, medianOfSorted,
  downsampleValues, grayBitmapFromValues, rgbaFromPackedU32, downsampleU16, downsampleRGBA, downsampleRGBAWindow,
  renderLkrMotionField, renderLkrWeights, lkrMotionAt as lkrMotionAtWrap,
  srDiagRGBBitmap, srFlowBitmap, srFlowWhite,
} from './viz.js';
import { developBayer } from './raw.js';

const WORKGROUP = 8;

// Cap on the visible-region window (in output px) the super-res diagnostics views
// recompute at FULL resolution: the merge's per-frame gather is re-run for exactly
// the visible band and read back at output resolution (num+den = 32 B per output
// px per frame) — past this area the views fall back to the ÷D overview planes
// collected by the merge (the user zooms in to inspect per-pixel weight structure,
// which the overview planes average away).
const SR_DIAG_HIRES_MAX_PX = 4_000_000;

// Manual flood-fill alignment refinement (inspector "Refine alignment" mode): radii for
// the seed tile's local search (around its current alignment) and for flood tiles
// (around the neighbor's freshly found alignment — the smoothness prior that confines
// the fill to one coherently moving object). All in pyramid level-0 px, like the grids.
export const REFINE_SEED_RADIUS = 5;
export const REFINE_NEIGHBOR_RADIUS = 2;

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
 * Align every frame of the burst against the reference frame (identical setup to
 * alignMergeSpatial, so the visualization shows exactly the alignment the merge would use)
 * and return an InspectionSession. No merging is performed.
 *
 * frames: [{ name, width, height, data: Uint16Array, blackLevel: number[4], ... }] in capture order.
 * options: { tileSize, searchDistance, refIdx?, refCandidates?, roi? } — an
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
  if (candidates && candidates.length > 1) {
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
            skipWarp: true,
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
  const refPyramid = buildPyramid(gpu, refPadded, downscaleFactorArray, blackMean(frames[refIdx]));
  refPadded.buf.destroy(); // the pyramid holds its own pooled copies

  const session = new InspectionSession(gpu, frames, refIdx, {
    width: W, height: H, padX, padY, refCropped,
    tileInfo: { w: 0, h: 0, tileSize: tileSizeArray[0], downscale: downscaleFactorArray[0] },
    alignmentSetup: { downscaleFactorArray, tileSizeArray, nLevels },
    searchDistance,
  });

  // ---- align every comparison frame, retaining only the small alignment grids
  const alignStart = performance.now();
  const perFrameMs = []; // prepare + pyramid + coarse-to-fine search + grid readback, per frame
  let alignedCount = 0; // comparison frames aligned so far (the ref frame is skipped)
  for (let i = 0; i < frames.length; i++) {
    if (i === refIdx) {
      session.addFrame({ idx: i, name: frames[i].name, isRef: true, texels: null, stats: null });
      continue;
    }
    const pre = precomputedGrids.get(i);
    if (pre) {
      // trial probe of the winning candidate: the grid is bit-identical to what
      // the search below would compute (same setup, same inputs) — reuse it.
      session.tileInfo.w = pre.w;
      session.tileInfo.h = pre.h;
      session.addFrame({ idx: i, name: frames[i].name, isRef: false, texels: pre.texels, stats: alignmentStats(pre.texels) });
      perFrameMs.push(pre.ms);
      alignedCount += 1;
      onProgress?.({ stage: 'align', frame: alignedCount, total: frames.length - 1, ms: pre.ms });
      continue;
    }
    onProgress?.({ stage: 'align', frame: i, total: frames.length });
    const t0 = performance.now();
    const compPadded = await prepareFrame(gpu, frames[i], padX, padY);
    const { warped, alignment } = alignTextureEx(gpu, refPyramid, compPadded, {
      nLevels, downscaleFactorArray, tileSizeArray,
      compBlackMean: blackMean(frames[i]),
      skipWarp: true,   // warped views render on demand from the grid — the
                      // upfront full-frame warp here was destroyed unread
    });
    session.tileInfo.w = alignment.w;
    session.tileInfo.h = alignment.h;
    const texels = new Int32Array(await gpu.readBack(alignment.buf, alignment.w * alignment.h * 8));
    alignment.buf.destroy();
    compPadded.buf.destroy();
    warped?.buf?.destroy();
    session.addFrame({ idx: i, name: frames[i].name, isRef: false, texels, stats: alignmentStats(texels) });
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
  for (const p of refPyramid) p.buf.destroy();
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
    this._displayTexelsByIdx = null;
    this._displayGridBuffers = new Map(); // idx -> GPUBuffer (rounded grids)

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

    this.gridBuffers = new Map(); // idx -> GPUBuffer with the alignment grid (array<vec2<i32>>)
    this.zeroGrid = null;
    this._refL0 = null;           // retained pyramid level-0 plane of the reference (manual refinement)
    this._rgbCache = new Map();   // developed RGB photo views, key (view, frame, shift, size)
    this._rgbCacheSize = null;    // display size the cache was built for
    this._developCache = new Map(); // key -> PROMISE of the full-res developed RGBA (LRU ≤ 3,
                                    // ~100 MB per entry at 24 MP) — shared by every render size

    // ---- merge-robustness state (the inspector's Robustness view) ----
    // Each algorithm keeps its reference-side intermediates alive on the GPU (built lazily
    // on the first mask render, freed in destroy()); per-frame masks are cached as small
    // CPU bitmaps in an LRU keyed by algorithm|noiseReduction|idx.
    this.maskCache = new Map(); // key -> { rgba, width, height, kind, mean, ...algorithm extras }
    this._spatialRef = null;    // { refBlurred: Plane, noiseSd }
    this._freqRef = null;       // { refRGBA, rms, canvasW, canvasH, nTilesX, nTilesY, geometry, placeOx, placeOy, meanW, meanH, cropL, cropT }
    this._srRef = null;         // { refL0, refGrad, hess, refMeans, refVars, alpha, beta, white, gw, gh, nTilesX, nTilesY, tile, downscale, cfa }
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
    this.refCropped?.buf.destroy();
    this._refL0?.buf.destroy();
    for (const b of this.gridBuffers.values()) b.destroy();
    for (const b of this._displayGridBuffers.values()) b.destroy();
    this.zeroGrid?.destroy();
    this._spatialRef?.refBlurred.buf.destroy();
    if (this._freqRef) {
      this._freqRef.refRGBA.buf.destroy();
      this._freqRef.rms.buf.destroy();
    }
    if (this._srRef) {
      for (const p of [this._srRef.refL0, this._srRef.refGrad, this._srRef.hess,
                       this._srRef.refMeans, this._srRef.refVars]) p.buf.destroy();
    }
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
  // Flood-fill refinement of one frame's alignment grid, driven from the inspector's
  // "Refine alignment" mode: the user clicks a tile; that tile searches near its current
  // alignment for a better one, then the fill walks outwards over 4-neighbors. Each
  // neighbor searches within REFINE_NEIGHBOR_RADIUS of its discoverer's freshly found
  // alignment — a smoothness prior that confines the fill to one coherently moved
  // object: a tile whose existing alignment is strictly better than anything near the
  // flood source keeps it and stops the fill (a refined move must match or beat the
  // tile's prior L1 difference, computed with the same kernel conventions as the
  // level-0 pyramid search). All radii are in level-0 px, like the grids.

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
   * Run refine_tile_alignment for one BFS frontier: every entry searches
   * ±radius (level-0 px) around its center and reports the best alignment plus the
   * differences (best, prior). Returns interleaved Int32/Float32 views of one readback:
   * aligns[4k..4k+1] = best (dx, dy), diffs[4k+2] = best diff, diffs[4k+3] = prior diff.
   */
  async _refineBatch(texels, entries, radius, refL0, compL0) {
    const count = entries.length;
    const w = this.tileInfo.w;
    const tileCoords = new Int32Array(count * 2);
    const centers = new Int32Array(count * 2);
    const priors = new Int32Array(count * 2);
    for (let k = 0; k < count; k++) {
      const e = entries[k];
      tileCoords[2 * k] = e.x;
      tileCoords[2 * k + 1] = e.y;
      centers[2 * k] = e.center[0];
      centers[2 * k + 1] = e.center[1];
      priors[2 * k] = texels[(e.y * w + e.x) * 2];
      priors[2 * k + 1] = texels[(e.y * w + e.x) * 2 + 1];
    }
    const tileBuf = this.gpu.storageFromData('refine-tiles', tileCoords);
    const centerBuf = this.gpu.storageFromData('refine-centers', centers);
    const priorBuf = this.gpu.storageFromData('refine-priors', priors);
    const outBuf = this.gpu.zeros('refine-out', count * 16);
    this.gpu.dispatch('refine_tile_alignment',
      [{ buffer: refL0.buf }, { buffer: compL0.buf }, { buffer: tileBuf }, { buffer: centerBuf },
       { buffer: priorBuf }, { buffer: outBuf },
       { buffer: packUniforms(['i32', 'i32', 'i32', 'i32', 'i32'],
         [refL0.w, refL0.h, this.tileInfo.tileSize, radius, count]) }],
      [Math.ceil(count / 64), 1, 1]);
    const raw = await this.gpu.readBack(outBuf, count * 16);
    for (const b of [tileBuf, centerBuf, priorBuf, outBuf]) b.destroy();
    return { aligns: new Int32Array(raw), diffs: new Float32Array(raw) };
  }

  /**
   * Manual flood-fill alignment refinement for one comparison frame: start at the seed
   * tile (searching REFINE_SEED_RADIUS around its current alignment), then expand over
   * 4-neighbors, each searching REFINE_NEIGHBOR_RADIUS around its discoverer's freshly
   * found alignment. A tile succeeds when the best search result matches or beats the
   * difference at its prior alignment — on success its grid entry is updated (a no-op
   * when the best result IS the prior) and the fill continues from it; otherwise the
   * prior alignment is kept and the fill stops at this tile. Ties go to the prior
   * (the search window containing the prior keeps it exactly).
   *
   * (tileX, tileY): seed tile (already clamped to the grid). Returns
   * { processed, updated, failed, cancelled, rect } — tiles visited, tiles realigned,
   * tiles rejected by their prior, whether the run was cancelled (session destroyed /
   * isCancelled; partial updates stay applied and consistent), and the bounding box of
   * the rewritten area in sensor px (null when nothing changed — e.g. every visited
   * tile already sat at its optimum).
   * onProgress: ({ processed, updated, failed, pending }) => void
   */
  async refineAlignment(idx, tileX, tileY, { onProgress = null, isCancelled = null } = {}) {
    const f = this.frame(idx);
    if (!f || f.isRef) {
      throw new Error('alignment refinement needs a comparison frame (the reference is unwarped by definition)');
    }
    if (!this.alignmentSetup) {
      throw new Error('refinement needs the alignment setup (session created by performInspection)');
    }
    await this.whenCalibrationIdle(); // the calibration pass reads the grids — don't race it
    if (this.destroyed || isCancelled?.()) return { processed: 0, updated: 0, failed: 0, cancelled: true };

    const ti = this.tileInfo;
    const w = ti.w, h = ti.h;
    const seedX = Math.min(Math.max(tileX, 0), w - 1);
    const seedY = Math.min(Math.max(tileY, 0), h - 1);
    const texels = f.texels;

    const refL0 = await this._refLevel0();
    const compL0 = await this._compLevel0(idx);
    try {
      const visited = new Uint8Array(w * h);
      const queued = new Uint8Array(w * h);
      const si = seedY * w + seedX;
      let frontier = [{ x: seedX, y: seedY, radius: REFINE_SEED_RADIUS,
                        center: [texels[si * 2], texels[si * 2 + 1]] }];
      queued[si] = 1;
      let processed = 0, updated = 0, failed = 0;
      const changedTiles = []; // flat [x0, y0, x1, y1, …] — tiles whose alignment was rewritten
      // a refined result must match or beat the prior difference (tiny slack for the
      // GPU's float summation; the prior-inside-window tie is exact either way)
      const epsilon = (priorDiff) => Math.max(1e-3, priorDiff * 1e-5);
      while (frontier.length) {
        if (this.destroyed || isCancelled?.()) {
          if (updated > 0) this._afterRefinement(idx); // keep texels ↔ GPU grid consistent
          return { processed, updated, failed, cancelled: true, rect: this._tilesToSensorRect(changedTiles) };
        }
        const { aligns, diffs } = await this._refineBatch(texels, frontier, frontier[0].radius, refL0, compL0);
        const next = [];
        for (let k = 0; k < frontier.length; k++) {
          const e = frontier[k];
          const gi = e.y * w + e.x;
          visited[gi] = 1;
          const bestX = aligns[4 * k], bestY = aligns[4 * k + 1];
          const bestDiff = diffs[4 * k + 2], priorDiff = diffs[4 * k + 3];
          if (bestDiff <= priorDiff + epsilon(priorDiff)) {
            // success: adopt the best alignment (unchanged when it is the prior) and flood on
            const o = gi * 2;
            if (texels[o] !== bestX || texels[o + 1] !== bestY) {
              texels[o] = bestX;
              texels[o + 1] = bestY;
              updated += 1;
              changedTiles.push(e.x, e.y);
            }
            processed += 1;
            const found = [texels[o], texels[o + 1]]; // this tile's freshly found alignment
            for (const [nx, ny] of [[e.x - 1, e.y], [e.x + 1, e.y], [e.x, e.y - 1], [e.x, e.y + 1]]) {
              if (nx < 0 || ny < 0 || nx >= w || ny >= h) continue;
              const ni = ny * w + nx;
              if (visited[ni] || queued[ni]) continue;
              queued[ni] = 1;
              next.push({ x: nx, y: ny, radius: REFINE_NEIGHBOR_RADIUS, center: found });
            }
          } else {
            failed += 1; // the prior alignment is strictly better — keep it, stop here
          }
        }
        onProgress?.({ processed, updated, failed, pending: next.length });
        frontier = next;
      }
      if (updated > 0) {
        this._afterRefinement(idx);
        await this.recalibrateFrame(idx);
      }
      return { processed, updated, failed, cancelled: false, rect: this._tilesToSensorRect(changedTiles) };
    } finally {
      compL0.buf.destroy();
    }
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
    f.stats = alignmentStats(f.texels);
    this.refreshAlignmentScale();
    const old = this.gridBuffers.get(idx);
    if (old) {
      old.destroy();
      this.gridBuffers.delete(idx); // gridBufferFor re-uploads the refined texels
    }
    this._invalidateDisplayGrids();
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
      buf = this.gpu.storageFromData(`align-grid-${idx}`, f.texels);
      this.gridBuffers.set(idx, buf);
    }
    return buf;
  }

  /**
   * Set the plan whose alignment the Warped/Alignment views should show
   * (integer-rounded for float/affine-local aligners). Returns whether the
   * aligner changed (callers then refresh warped-derived caches).
   */
  setDisplayPlan(plan) {
    const align = plan?.align ?? null;
    const changed = (this.displayPlan?.align ?? null) !== align;
    this.displayPlan = plan ?? null;
    if (changed) {
      this._invalidateDisplayGrids();
      this.maskCache.clear();
    }
    return changed;
  }

  _invalidateDisplayGrids() {
    this._displayGridVersion++;
    this._displayGridPromise = null;
    this._displayTexelsByIdx = null;
    for (const b of this._displayGridBuffers.values()) b.destroy();
    this._displayGridBuffers.clear();
  }

  async _roundedDisplayTexelsMap() {
    const align = this.displayPlan?.align;
    const key = `${align}|v${this._displayGridVersion}`;
    if (!this._displayGridPromise || this._displayGridPromise.key !== key) {
      const promise = (async () => {
        const orderedIdx = [this.refIdx, ...this.framesIn.map((_, i) => i).filter((i) => i !== this.refIdx)];
        const orderedFrames = orderedIdx.map((i) => this.framesIn[i]);
        const orderedPre = orderedIdx.map((i) => i === this.refIdx ? null : {
          texels: this.frame(i).texels, w: this.tileInfo.w, h: this.tileInfo.h,
        });
        const grids = await computeRoundedRefinedGrids(this.gpu, orderedFrames, {
          align, tileSize: this.tileInfo.tileSize,
          searchDistance: this.searchDistance, prealigned: orderedPre,
        });
        const map = new Map();
        orderedIdx.forEach((idx, k) => { if (grids[k]) map.set(idx, grids[k].texels); });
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
    if (!align || align === 'pyramid') return f.texels;
    try {
      const map = await this._roundedDisplayTexelsMap();
      return map.get(idx) ?? f.texels;
    } catch (err) {
      console.warn(`rounded display alignment failed (${align}); showing seed grid`, err);
      return f.texels;
    }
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
    if (!align || align === 'pyramid') return this.gridBufferFor(idx);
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
  async alignedPlane(idx) {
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
    const out = warpPlane(this.gpu, compPadded,
      new Plane(await this.displayGridBufferFor(idx), this.tileInfo.w, this.tileInfo.h), geometry);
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
   * Robust brightness match from a window of pooled pixels around the anchor point, so that
   * the fit describes the neighborhood the user chose instead of the global image (whose
   * moving content and occlusions would otherwise bias a global fit).
   * Port of InspectorModel.local_brightness_match.
   */
  async localMatch(idx, anchor) {
    await this.ensureRefPooled();
    const aligned = await this.alignedPlane(idx);
    const pool = InspectionSession.pickPool(this.refCropped, 4);
    const pooled = await this.pooledPlane(aligned, pool);
    if (!this.frame(idx).isRef) aligned.buf.destroy(); // the ref returns the retained refCropped
    const { values: comp, width, height } = pooled;
    const ref = this.refPooled.values;
    const centerX = Math.min(Math.max(Math.round(anchor.u * width), 0), width - 1);
    const centerY = Math.min(Math.max(Math.round(anchor.v * height), 0), height - 1);
    const radius = 48;
    let refWindow = [];
    let compWindow = [];
    for (let y = Math.max(0, centerY - radius); y <= Math.min(height - 1, centerY + radius); y++) {
      for (let x = Math.max(0, centerX - radius); x <= Math.min(width - 1, centerX + radius); x++) {
        const i = y * width + x;
        refWindow.push(ref[i]);
        compWindow.push(comp[i]);
      }
    }
    // cap the number of samples for the (gain × offset) inlier search
    if (refWindow.length > 4096) {
      const step = (refWindow.length / 4096 | 0) + 1;
      refWindow = refWindow.filter((_, i) => i % step === 0);
      compWindow = compWindow.filter((_, i) => i % step === 0);
    }
    let meanRef = 0;
    for (const v of refWindow) meanRef += v;
    meanRef /= refWindow.length;
    const tolerance = Math.max(0.01, 0.04 * meanRef);
    const fit = robustBrightnessMatchValues(refWindow, compWindow, tolerance);
    return fit;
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

  maskKey(algorithm, noiseReduction, idx) { return `${algorithm}|${noiseReduction}|${idx}`; }

  /** Cached mask entry or null (used by the frame-list thumbnails, which render synchronously). */
  peekMask(idx, algorithm, noiseReduction) {
    return this.maskCache.get(this.maskKey(algorithm, noiseReduction, idx)) ?? null;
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
    const built = algorithm === 'hq' ? await this._maskFrequency(idx)
      : algorithm === 'sr' ? await this._maskSuperres(idx)
        : await this._maskSpatial(idx, noiseReduction);
    this.maskCache.set(key, built);
    while (this.maskCache.size > 6) this.maskCache.delete(this.maskCache.keys().next().value);
    return built;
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
    const f32 = new Float32Array(await this.gpu.readBack(weight.buf, weight.size));
    const wW = weight.w, wH = weight.h;
    weight.buf.destroy();
    return { ...InspectionSession.grayMaskBitmap(f32, wW, wH), kind: 'gray', noiseSd: st.noiseSd, robustness };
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
    return { ...InspectionSession.grayMaskBitmap(weights, st.nTilesX, st.nTilesY), kind: 'tile', meanMismatch };
  }

  // ---- super-resolution: guide → noise fit → LK flow → motion prior → R̂ → erosion ----

  /** Reference-side SR state: guide, noise fit (σ² = α·μ + β), stats, LK gradients/Hessian. */
  async _superresRefState() {
    if (this._srRef) return this._srRef;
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

    this._srRef = await buildSrMaskRefState(this.gpu, ref, {
      padX: this.padX, padY: this.padY, nTilesX, nTilesY, lkTile, tileSensor, downscale, guideBlock, mosaic, cfa,
    });
    this._srRef.tile = tile; // retained-shape field used by diag helpers
    return this._srRef;
  }

  async _maskSuperres(idx) {
    const st = await this._superresRefState();
    const comp = this.framesIn[idx];
    const blackMean = Math.max(0, comp.blackLevel.reduce((x, y) => x + y, 0) / comp.blackLevel.length);
    const compPadded = await prepareFrame(this.gpu, comp, this.padX, this.padY);
    const compL0 = avgPool(this.gpu, compPadded, st.guideBlock, blackMean);

    // the merge refines the (reused) integer inspection grids with 3 LK iterations —
    // the shared provider, so the mask shows the flow the merge actually uses
    let flow = intGridPlaneToFloatFlow(this.gpu,
      new Plane(this.gridBufferFor(idx), st.nTilesX, st.nTilesY),
      st.downscale / st.guideBlock, 'sr-grid');
    flow = refineFlowLK(this.gpu, st, compL0, flow,
      { lkTile: st.lkTile, lkRatio: st.downscale / st.guideBlock });
    compL0.buf.destroy();

    // motion prior + monochrome robustness + erosion (shared trust provider)
    const robEroded = computeSrTrust(this.gpu, st, compPadded, flow,
      { W: this.width, H: this.height, mosaic: st.mosaic, cfa: st.cfa });
    flow.buf.destroy();
    compPadded.buf.destroy();
    const f32 = new Float32Array(await this.gpu.readBack(robEroded.buf, st.gw * st.gh * 16));
    robEroded.buf.destroy();

    // monochrome R̂ (sr_robust broadcasts one weight into .xyz) → gray bitmap
    const count = st.gw * st.gh;
    const rgba = new Uint8ClampedArray(count * 4);
    let sum = 0;
    for (let i = 0; i < count; i++) {
      const w = InspectionSession.clamp01(f32[i * 4]);
      const v = Math.round(w * 255);
      rgba[i * 4] = rgba[i * 4 + 1] = rgba[i * 4 + 2] = v;
      rgba[i * 4 + 3] = 255;
      sum += w;
    }
    return { rgba, width: st.gw, height: st.gh, kind: 'gray', mean: sum / count };
  }

  // ---------------------------------------------------------------------- rendering

  /**
   * Render one frame in the given mode. Returns { bitmap: {rgba, width, height}, info }.
   * params: {
   *   mode: 'alignment' | 'flow' | 'difference' | 'original' | 'warped' | 'reference',
   *   alignmentScale,               // level-0 px mapped to full saturation (alignment/flow)
   *   offsetX, offsetY,             // anchor offset subtracted from the field (level-0 px)
   *   outWidth, outHeight,          // pooled render size for the photo modes
   *   diffGain,                     // difference gain multiplier
   *   diffWhiteOverride,            // shared white point (gain × median), or null = per-frame
   *   matchExposure,                // brightness-match before differencing
   *   anchor,                       // {u, v} fractions — enables the anchor-local robust fit
   * }
   * Port of InspectorModel.render (see AlignmentInspectorView.swift for the Swift originals
   * of the per-mode info strings).
   */
  /**
   * Cached full-res developed image (promise of {rgba, width, height}) for a view key.
   * LRU-bounded: full-res RGBA is ~100 MB per entry at 24 MP, so only the last three
   * views are kept; failed develops are dropped so the next render can retry.
   */
  developSourceCached(key, makeFrame) {
    const hit = this._developCache.get(key);
    if (hit) {
      this._developCache.delete(key);
      this._developCache.set(key, hit); // LRU touch
      return hit;
    }
    const promise = Promise.resolve(makeFrame()).then((frame) => developBayer(frame));
    promise.catch(() => this._developCache.delete(key)); // drop failures, keep rejection for the caller
    this._developCache.set(key, promise);
    while (this._developCache.size > 3) {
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
   * and box-averaged to the display size. Cached per (view, frame, anchor shift, size);
   * returns null when the develop fails so the caller can fall back to the gray view.
   * Returns { bitmap, dx, dy } (the anchor shift applied, for the info line).
   */
  /**
   * Full-resolution developed RGBA source for a photo mode (Original/Warped/
   * Reference/Merged), via the shared develop cache — no display-size
   * downsampling. Returns { dev: {rgba, width, height}, dx, dy } (the anchor
   * shift applied for Original) or null for Merged with no result yet. Used by
   * developedPhotoView and by the inspector's gesture-preview swap, which
   * needs the full-frame image without a JS box-average pass over it.
   */
  async photoSource(mode, idx, anchor) {
    if (mode === 'merged') {
      const m = this.mergedResult;
      if (!m) return null;
      const dev = await this.developSourceCached('merged', () => ({ ...m, data: m.pixels }));
      return { dev, dx: 0, dy: 0 };
    }
    let dx = 0, dy = 0;
    const f = this.frame(idx);
    if (mode === 'original' && anchor && !f.isRef) {
      [dx, dy] = this.texelOffset(idx, anchor.tileX, anchor.tileY);
    }
    const key = (mode === 'warped' ? `w:${idx}` : `p:${idx}`) + (dx || dy ? `:${dx},${dy}` : '');
    const dev = await this.developSourceCached(key, async () => {
      if (mode === 'warped') return this.warpedBayerU16(idx);
      if (dx || dy) return this.shiftedBayerU16(idx, dx, dy);
      // Reference (and unshifted Original of the reference frame — same content)
      return this.framesIn[mode === 'reference' ? this.refIdx : idx];
    });
    return { dev, dx, dy };
  }

  /**
   * The already-computed fit-size display bitmap for a photo mode, if one is
   * cached (synchronous peek, no rendering): the merged overview cache for
   * Merged, the per-view RGB cache for Original/Warped/Reference. Used by the
   * inspector's gesture preview, where populating from a full-res develop
   * copy (~100MB putImageData/drawImage) blocked the main thread for hundreds
   * of ms right at pinch start — a ~fit-size memcpy is ~10ms.
   */
  cachedFitBitmap(mode, idx, anchor) {
    if (mode === 'merged') {
      const c = this._mergedCache;
      return c && c.for === this.mergedResult ? c.bitmap : null;
    }
    if (mode !== 'original' && mode !== 'warped' && mode !== 'reference') return null;
    let dx = 0, dy = 0;
    const f = this.frame(idx);
    if (mode === 'original' && anchor && !f.isRef) {
      [dx, dy] = this.texelOffset(idx, anchor.tileX, anchor.tileY);
    }
    const key = (mode === 'warped' ? `w:${idx}` : `p:${idx}`) + (dx || dy ? `:${dx},${dy}` : '');
    return this._rgbCache.get(key)?.bitmap ?? null;
  }

  async developedPhotoView(mode, idx, outW, outH, anchor, crop = null) {
    try {
      // develop source (cached, full resolution); the expensive part stays identical for
      // full-frame and crop renders
      const { dev, dx, dy } = await this.photoSource(mode, idx, anchor);
      const f = this.frame(idx);
      const key = (mode === 'warped' ? `w:${idx}` : `p:${idx}`) + (dx || dy ? `:${dx},${dy}` : '');
      if (crop) {
        // zoomed view: render only the visible region, at pane resolution — no per-size
        // caching (crop bitmaps are cheap to re-box-average from the cached source, and
        // caching them would multiply memory with every zoom/scroll position)
        const wx0 = Math.round(crop.x * dev.width), wy0 = Math.round(crop.y * dev.height);
        const wx1 = Math.max(wx0 + 1, Math.round((crop.x + crop.w) * dev.width));
        const wy1 = Math.max(wy0 + 1, Math.round((crop.y + crop.h) * dev.height));
        return { bitmap: downsampleRGBAWindow(dev.rgba, dev.width, dev.height, wx0, wy0, wx1, wy1, outW, outH), dx, dy };
      }
      const size = `${outW}x${outH}`;
      if (this._rgbCacheSize !== size) {
        this._rgbCache.clear();
        this._rgbCacheSize = size;
      }
      const hit = this._rgbCache.get(key);
      if (hit) return hit;
      const entry = { bitmap: downsampleRGBA(dev.rgba, dev.width, dev.height, outW, outH), dx, dy };
      this._rgbCache.set(key, entry);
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
  async warpedBayerU16(idx) {
    const plane = await this.alignedPlane(idx);
    const owned = !this.frame(idx).isRef; // the reference frame's plane is the retained ref plane
    const data = await this.planeToBayerU16(plane, this.framesIn[idx]);
    if (owned) plane.buf.destroy();
    return { ...this.framesIn[idx], data, width: plane.w, height: plane.h };
  }

  /** Original (unwarped) frame shifted by a constant (dx, dy) to match the anchor. */
  async shiftedBayerU16(idx, dx, dy) {
    const compPadded = await prepareFrame(this.gpu, this.framesIn[idx], this.padX, this.padY);
    const grid = this.constantGridBuffer(dx, dy);
    const out = new Plane(this.gpu.zeros('shifted', compPadded.size), compPadded.w, compPadded.h);
    const halfTile = this.tileInfo.downscale === 2 ? this.tileInfo.tileSize : this.tileInfo.downscale * this.tileInfo.tileSize;
    this.gpu.dispatch('warp_bayer',
      [{ buffer: compPadded.buf }, { buffer: out.buf }, { buffer: grid },
       { buffer: packUniforms(['i32', 'i32', 'i32', 'i32', 'i32', 'i32'],
         [compPadded.w, compPadded.h, halfTile, this.tileInfo.w, this.tileInfo.h, this.tileInfo.downscale]) }],
      groups(compPadded.w, compPadded.h));
    grid.destroy();
    const plane = crop(this.gpu, out, this.padX, this.padY);
    out.buf.destroy();
    const data = await this.planeToBayerU16(plane, this.framesIn[idx]);
    plane.buf.destroy();
    return { ...this.framesIn[idx], data };
  }

  async planeToBayerU16(plane, src) {
    const f32 = new Float32Array(await this.gpu.readBack(plane.buf, plane.size));
    const white = src.whiteLevel > 0 ? src.whiteLevel : 65535;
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
    // (a region-updated result keeps its object identity but patched pixels only —
    // its flows/accumulators are the original merge's, so a stale state stays exact
    // for what the views describe)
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
      outW: m.width, zoom: m.mergeContext.zoom ?? m.width / this.width,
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
    let grid, rob;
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
        rob = computeSrTrust(gpu, st, compPadded, grid, { W: st.W, H: st.H, mosaic, cfa });
      }
      const bandW = wx1 - wx0, bandH = wy1 - wy0;
      const num = new Plane(gpu.zeros('sr-hr-num', bandW * bandH * 16), bandW, bandH);
      const den = new Plane(gpu.zeros('sr-hr-den', bandW * bandH * 16), bandW, bandH);
      srMergeDispatch(gpu, compPadded, grid, st.omega, rob, num, den, {
        W: st.W, H: st.H, padX: st.padX, padY: st.padY, outW: st.outW, zoom: st.zoom,
        nTilesX: st.nTilesX, nTilesY: st.nTilesY, tileSensor: st.tileSensor, downscale: guideBlock,
        guideW: gw, guideH: gh, isRef: isRef ? 1 : 0, mosaic, guideBlock, cfa, radius: st.radius,
        x0: wx0, x1: wx1,
      }, { y0: wy0, y1: wy1 });
      const numF = new Float32Array(await gpu.readBack(num.buf, bandW * bandH * 16));
      const denF = new Float32Array(await gpu.readBack(den.buf, bandW * bandH * 16));
      num.buf.destroy();
      den.buf.destroy();
      return { num: numF, den: denF, w: bandW, h: bandH };
    } finally {
      compPadded.buf.destroy();
      if (grid) grid.buf.destroy();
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
        const mean = ` · mean weight ${m.mean.toFixed(3)}`;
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
        if (params.anchor) {
          const v = lkrMotionAtWrap(diag, mergeIdxA, params.anchor.u * this.width, params.anchor.v * this.height);
          offsetX = v.dx / 2; offsetY = v.dy / 2;
        }
        const bitmap = renderLkrMotionField(diag, mergeIdxA, outW, outH, { scale, offsetX, offsetY });
        let info = `LK-Reloaded solver motion · per-tile affine + 16-px local blocks, refined during the solve · saturates at ${scale} level-0 px (${scale * 2} sensor px)`;
        if (offsetX !== 0 || offsetY !== 0) info += ' · RELATIVE to anchor';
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
        // warp_bayer's bilinearly interpolated shifts (four surrounding tiles, kernel
        // weights) over its source box, then maps the mean vector to optical-flow colors:
        // hue = shift direction, brightness = magnitude (the reference's zero grid is black)
        const ti = this.tileInfo;
        const halfTile = ti.downscale === 2 ? ti.tileSize : ti.downscale * ti.tileSize;
        const gridBuf = f.isRef
          ? this.gpu.zeros('align-field-grid', ti.w * ti.h * 8)  // zero grid → uniform black
          : this.gpu.storageFromData('align-field-grid', await this.displayTexels(idx));
        const outW = params.outWidth, outH = params.outHeight;
        const out = this.gpu.zeros('align-rgba8', outW * outH * 4);
        this.gpu.dispatch('align_field_rgba8',
          [{ buffer: gridBuf }, { buffer: out },
           { buffer: packUniforms(['i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'f32', 'f32', 'f32'],
             [this.width + 2 * this.padX, this.height + 2 * this.padY, outW, outH,
              ti.w, ti.h, halfTile, params.alignmentScale, params.offsetX || 0, params.offsetY || 0]) }],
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
        if ((params.offsetX || 0) !== 0 || (params.offsetY || 0) !== 0) info += ' · RELATIVE to anchor';
        return { bitmap: { rgba: rgbaFromPackedU32(packed), width: outW, height: outH }, info };
      }

      case 'difference': {
        const ref = this.refCropped;
        const aligned = await this.alignedPlane(idx);
        const alignedOwned = !f.isRef; // the reference frame's "aligned" plane is the retained ref plane
        let gain = 1, offset = 0, fitNote = '';
        if (params.matchExposure) {
          if (params.anchor && this.calibrated) {
            const local = await this.localMatch(idx, params.anchor);
            gain = local.gain; offset = local.offset;
            fitNote = `local robust fit around anchor, ${(local.inlierFraction * 100).toFixed(0)}% inliers`;
          } else {
            const global = await this.globalMatch(idx);
            gain = global.gain; offset = global.offset;
            fitNote = params.anchor && !this.calibrated ? 'global fit (local needs calibration)' : 'global fit';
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
        const rgb = await this.developedPhotoView(params.mode, idx, params.outWidth, params.outHeight, params.anchor, params.crop || null);
        if (rgb) {
          const DEV = 'developed RGB (demosaic, as-shot WB, color matrix, sRGB)';
          const info = params.mode === 'reference'
            ? `reference frame · ${DEV}`
            : params.mode === 'warped'
              ? `warped candidate frame · ${DEV}`
              : (params.anchor && !f.isRef
                  ? `original frame, shifted by (${rgb.dx}, ${rgb.dy}) l0-px to match the anchor · ${DEV}`
                  : `original frame, exposure-equalized · ${DEV}`);
          return { bitmap: rgb.bitmap, info, crop: params.crop || null };
        }
        // fallback: the original gray tonemap (flashraw unavailable / develop failed)
        let plane, owned, info;
        if (params.mode === 'reference') {
          plane = this.refCropped; owned = false;
          info = 'reference frame';
        } else if (params.mode === 'warped') {
          plane = await this.alignedPlane(idx); owned = !this.frame(idx).isRef;
          info = 'warped candidate frame';
        } else {
          const fSel = this.frame(idx);
          if (fSel.isRef) {
            plane = this.refCropped; owned = false;
            info = 'reference frame · unwarped by definition';
          } else {
            const compPadded = await prepareFrame(this.gpu, this.framesIn[idx], this.padX, this.padY);
            if (params.anchor) {
              // shift the unwarped frame by this frame's alignment at the anchor tile, so it
              // stays registered with the reference around the anchor (like the alignment
              // views, which treat the anchor as zero)
              const [dx, dy] = this.texelOffset(idx, params.anchor.tileX, params.anchor.tileY);
              const grid = this.constantGridBuffer(dx, dy);
              const out = new Plane(this.gpu.zeros('shifted', compPadded.size), compPadded.w, compPadded.h);
              const halfTile = this.tileInfo.downscale === 2 ? this.tileInfo.tileSize : this.tileInfo.downscale * this.tileInfo.tileSize;
              this.gpu.dispatch('warp_bayer',
                [{ buffer: compPadded.buf }, { buffer: out.buf }, { buffer: grid },
                 { buffer: packUniforms(['i32', 'i32', 'i32', 'i32', 'i32', 'i32'],
                   [compPadded.w, compPadded.h, halfTile, this.tileInfo.w, this.tileInfo.h, this.tileInfo.downscale]) }],
                groups(compPadded.w, compPadded.h));
              grid.destroy();
              plane = crop(this.gpu, out, this.padX, this.padY);
              out.buf.destroy();
              owned = true;
              info = `original (unwarped) frame, shifted by (${dx}, ${dy}) l0-px to match the anchor`;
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
