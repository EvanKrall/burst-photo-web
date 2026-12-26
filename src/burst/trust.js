// Trust (robustness) providers and their reference-state builders
// (REFACTOR-COMPOSABLE-MERGE.md phase 3). Each provider encapsulates one
// algorithm's keep/discard derivation — including the reference-side state
// built once and cached — so the merges and the inspector's Robustness view
// execute literally the same dispatch sequences instead of copies.
//
//   spatial:  buildSpatialRefState + computeSpatialWeight
//             (blurPlane + color_difference + compute_merge_weight)
//   frequency: buildFrequencyMaskState + computeFrequencyMismatch
//             (canvas/RMS/abs-diff/mismatch chain; the thin kernel wrappers
//             below moved here from merge_frequency.js, which re-exports them)
//   SR:       fitSrNoiseModel + buildSrRefStats + buildSrMaskRefState +
//             computeSrTrust (motion prior -> robust -> erode) and
//             buildSrKernelCovariance (the merge's Omega/GAT chain)
//
// LK-Reloaded's iterative trust has no provider here by design: it is
// recomputed inside the solver loop from the running residual (see
// merge_lkreloaded.js solveTile).

import { packUniforms } from '../gpu.js';
import { Plane, groups, prepareFrame, blurPlane, avgPool, cropRectFn, sumToScalar, blkParams } from './planes.js';
import { TILE_MERGE, ITERATION_SHIFTS, deriveFrequencySetup, alignmentGridGeometry } from './setup.js';
import { buildLKGradHess } from './align.js';
import { sampleRobustness } from '../robustness.js';

// ---- robustness overrides (src/robustness.js) ------------------------------
// User-painted per-frame weight corrections: effective weight = mix(w, v, s)
// with the override planes resampled to the weight plane's dims. Resampled
// planes are cached per override object (WeakMap — overrides live on frame
// records), keyed by dims+rect+version so edits invalidate naturally.

const robustnessPlaneCache = new WeakMap();

export function robustnessPlanesFor(ov, outW, outH) {
  if (!ov?.painted) return null;
  let byDims = robustnessPlaneCache.get(ov);
  if (!byDims) { byDims = new Map(); robustnessPlaneCache.set(ov, byDims); }
  const r = ov.rect;
  const key = `${outW}x${outH}|${ov.version}|${r ? [r.x0, r.y0, r.x1, r.y1].join(',') : ''}`;
  let hit = byDims.get(key);
  if (!hit) {
    hit = sampleRobustness(ov, outW, outH);
    if (byDims.size >= 8) byDims.clear();
    byDims.set(key, hit);
  }
  return hit;
}

/** Upload resampled strength/value planes for one weight plane; null = no override. */
export function uploadRobustnessPlanes(gpu, ov, outW, outH, label = 'robustness') {
  const planes = robustnessPlanesFor(ov, outW, outH);
  if (!planes) return null;
  const strengthBuf = gpu.storageFromData(`${label}-s`, planes.strength);
  const valueBuf = gpu.storageFromData(`${label}-v`, planes.value);
  return { strengthBuf, valueBuf, destroy() { strengthBuf.destroy(); valueBuf.destroy(); } };
}

/** Blend a scalar f32 weight plane in place (optional texel window). */
export function applyRobustnessBlend(gpu, weightPlane, uploaded, win = null) {
  if (!uploaded) return;
  const w = win ?? { x0: 0, y0: 0, x1: weightPlane.w, y1: weightPlane.h };
  if (w.x1 <= w.x0 || w.y1 <= w.y0) return;
  gpu.dispatch('robustness_blend',
    [{ buffer: weightPlane.buf }, { buffer: uploaded.strengthBuf }, { buffer: uploaded.valueBuf },
     { buffer: packUniforms(['i32', 'i32', 'i32', 'i32', 'i32', 'i32'],
       [weightPlane.w, weightPlane.h, w.x0, w.y0, w.x1, w.y1]) }],
    groups(w.x1 - w.x0, w.y1 - w.y0));
}

/** Blend the SR robustness vec4 plane (weight in .xyz) in place. */
export function applyRobustnessBlendVec4(gpu, robPlane, uploaded) {
  if (!uploaded) return;
  const n = robPlane.w * robPlane.h;
  gpu.dispatch('robustness_blend_vec4',
    [{ buffer: robPlane.buf }, { buffer: uploaded.strengthBuf }, { buffer: uploaded.valueBuf },
     { buffer: packUniforms(['u32', 'u32', 'u32', 'u32'], [n, 0, 0, 0]) }],
    [Math.ceil(n / 256), 1, 1]);
}

/** Blend per-tile weights inside a frequency mismatch plane (in place). */
export function applyRobustnessMismatch(gpu, mismatchPlane, uploaded) {
  if (!uploaded) return;
  const n = mismatchPlane.w * mismatchPlane.h;
  gpu.dispatch('robustness_mismatch',
    [{ buffer: mismatchPlane.buf }, { buffer: uploaded.strengthBuf }, { buffer: uploaded.valueBuf },
     { buffer: packUniforms(['u32', 'u32', 'u32', 'u32'], [n, 0, 0, 0]) }],
    [Math.ceil(n / 256), 1, 1]);
}

// ---- spatial trust ----------------------------------------------------------

// Per-superpixel (per CFA cell) summed absolute difference —
// merge/spatial.metal:color_difference (verbatim; formerly in pipeline.js).
export function colorDifference(gpu, plane1, plane2, mosaic, winCells = null) {
  const outW = Math.floor(plane1.w / mosaic);
  const outH = Math.floor(plane1.h / mosaic);
  const out = new Plane(gpu.zeros('color-diff', outW * outH * 4), outW, outH);
  const w = winCells ?? { x0: 0, y0: 0, x1: outW, y1: outH };
  gpu.dispatch('color_difference',
    [{ buffer: plane1.buf }, { buffer: plane2.buf }, { buffer: out.buf },
     { buffer: packUniforms(['i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'i32'],
       [plane1.w, outH, mosaic, ...blkParams(w, outW, outH)]) }], groups(w.x1 - w.x0, w.y1 - w.y0));
  return out;
}

// alignMergeSpatial's robustness revision: 4 NR steps -> factor 2 in the norm.
export function spatialRobustnessFromNR(noiseReduction) {
  const robustnessRev = 0.5 * (36 - Math.round(noiseReduction));
  return 0.12 * Math.pow(1.3, robustnessRev) - 0.4529822;
}

// Reference state: blurred reference + scalar noise SD (mean ref-vs-refblurred
// color difference), exactly as alignMergeSpatial derives it.
export async function buildSpatialRefState(gpu, refCropped, mosaic) {
  const refBlurred = blurPlane(gpu, refCropped, 16, mosaic);
  const diff = colorDifference(gpu, refCropped, refBlurred, mosaic);
  const noiseSd = await sumToScalar(gpu, diff) / (diff.w * diff.h);
  diff.buf.destroy();
  return { refBlurred, noiseSd, mosaic };
}

// Per-cell merge weight for one aligned comparison frame. Returns an owned
// cell-resolution weight plane (caller destroys); blur/diff intermediates
// are destroyed here.
export function computeSpatialWeight(gpu, refState, aligned, noiseReduction, win = null) {
  const robustness = spatialRobustnessFromNR(noiseReduction);
  // The bilinear weight upsample reads one cell past the block's right/bottom
  // edge (the ceil tap at the last pixel row/column), so the weight window
  // expands by one CFA cell there. (Left/top need none: block origins are
  // snapped to a mosaic multiple by clampBlockRect, making the upsample
  // coordinate integral — a single tap — at the edge.)
  const winB = win ? {
    x0: win.x0, y0: win.y0,
    x1: Math.min(aligned.w, win.x1 + refState.mosaic),
    y1: Math.min(aligned.h, win.y1 + refState.mosaic),
  } : null;
  const compBlurred = blurPlane(gpu, aligned, 16, refState.mosaic, winB);
  const winCells = winB ? {
    x0: Math.floor(winB.x0 / refState.mosaic), y0: Math.floor(winB.y0 / refState.mosaic),
    x1: Math.ceil(winB.x1 / refState.mosaic), y1: Math.ceil(winB.y1 / refState.mosaic),
  } : null;
  const diff = colorDifference(gpu, refState.refBlurred, compBlurred, refState.mosaic, winCells);
  compBlurred.buf.destroy();
  const weight = new Plane(gpu.zeros('merge-weight', diff.size), diff.w, diff.h);
  const w = winCells ?? { x0: 0, y0: 0, x1: diff.w, y1: diff.h };
  gpu.dispatch('compute_merge_weight',
    [{ buffer: diff.buf }, { buffer: weight.buf },
     { buffer: packUniforms(['i32', 'i32', 'f32', 'f32', 'i32', 'i32', 'i32', 'i32'],
       [diff.w, diff.h, refState.noiseSd, robustness, ...blkParams(w, diff.w, diff.h)]) }],
    groups(w.x1 - w.x0, w.y1 - w.y0));
  diff.buf.destroy();
  return { weight, robustness, noiseSd: refState.noiseSd };
}

// ---- frequency trust --------------------------------------------------------
// Thin GPU-stage wrappers around the WGSL kernels (moved verbatim from
// merge_frequency.js; that module re-exports them for existing importers,
// and the merge loop itself now calls computeFrequencyMismatch below).

export function placeF32(gpu, src, outW, outH, ox, oy) {
  const out = new Plane(gpu.zeros(`place-${ox},${oy}`, outW * outH * 4), outW, outH);
  gpu.dispatch('place_f32',
    [{ buffer: src.buf }, { buffer: out.buf },
     { buffer: packUniforms(['i32', 'i32', 'i32', 'i32', 'i32', 'i32'], [src.w, src.h, outW, outH, ox, oy]) }],
    groups(outW, outH));
  return out;
}

export function convertToRGBA(gpu, canvas) {
  const out = new Plane(gpu.zeros('rgba', canvas.w * canvas.h * 4), canvas.w / 2, canvas.h / 2, 'vec4f'); // vec4: ×16 B/px
  gpu.dispatch('convert_to_rgba',
    [{ buffer: canvas.buf }, { buffer: out.buf },
     { buffer: packUniforms(['i32', 'i32', 'i32'], [canvas.w, out.w, out.h]) }],
    groups(out.w, out.h));
  return out;
}

export function calculateRms(gpu, refRGBA, nTiles) {
  const out = new Plane(gpu.zeros('rms', nTiles.x * nTiles.y * 16), nTiles.x, nTiles.y, 'vec4f');
  gpu.dispatch('calculate_rms_rgba',
    [{ buffer: refRGBA.buf }, { buffer: out.buf },
     { buffer: packUniforms(['i32', 'i32', 'i32'], [refRGBA.w, nTiles.x, nTiles.y]) }],
    groups(nTiles.x, nTiles.y));
  return out;
}

export function calculateAbsDiff(gpu, refRGBA, compRGBA) {
  const out = new Plane(gpu.zeros('absdiff', refRGBA.w * refRGBA.h * 16), refRGBA.w, refRGBA.h, 'vec4f');
  gpu.dispatch('calculate_abs_diff_rgba',
    [{ buffer: refRGBA.buf }, { buffer: compRGBA.buf }, { buffer: out.buf },
     { buffer: packUniforms(['i32', 'i32'], [refRGBA.w, refRGBA.h]) }],
    groups(refRGBA.w, refRGBA.h));
  return out;
}

export function calculateMismatch(gpu, absDiff, rms, nTiles) {
  const out = new Plane(gpu.zeros('mismatch', nTiles.x * nTiles.y * 4), nTiles.x, nTiles.y);
  gpu.dispatch('calculate_mismatch_rgba',
    [{ buffer: absDiff.buf }, { buffer: rms.buf }, { buffer: out.buf },
     { buffer: packUniforms(['i32', 'i32', 'i32'], [absDiff.w, absDiff.h, nTiles.x]) }],
    groups(nTiles.x, nTiles.y));
  return out;
}

export function normalizeMismatch(gpu, mismatch, mean) {
  gpu.dispatch('normalize_mismatch',
    [{ buffer: mismatch.buf }, { buffer: packUniforms(['u32', 'f32'], [mismatch.w * mismatch.h, mean]) }],
    [Math.ceil((mismatch.w * mismatch.h) / 64), 1, 1]);
}

// Normalized per-tile mismatch of one comparison canvas against the
// reference canvas (the merge loop's exact chain): abs-diff -> mismatch ->
// interior-mean normalization (interior mean maps to 0.12). Returns the
// owned mismatch plane; refRGBA/compRGBA/rms stay caller-owned (compRGBA is
// still needed for its FFT by the merge loop). `shift` is the iteration's
// ITERATION_SHIFTS entry (its crop defines the interior rectangle).
export async function computeFrequencyMismatch(gpu, refRGBA, compRGBA, rms, nTiles, shift) {
  const absDiff = calculateAbsDiff(gpu, refRGBA, compRGBA);
  const mismatch = calculateMismatch(gpu, absDiff, rms, nTiles);
  absDiff.buf.destroy();
  // port of Swift's texture_mean(crop_texture(mismatch, shift/tile_size_merge, …)):
  // interior tile mean, then normalize so that mean maps to 0.12
  const cropL = shift.left / TILE_MERGE, cropR = shift.right / TILE_MERGE;
  const cropT = shift.top / TILE_MERGE, cropB = shift.bottom / TILE_MERGE;
  const meanW = nTiles.x - cropL - cropR, meanH = nTiles.y - cropT - cropB;
  let meanMismatch = 0.12; // degenerate interior fallback
  if (meanW > 0 && meanH > 0) {
    const interior = cropRectFn(gpu, mismatch, meanW, meanH, cropL, cropT);
    meanMismatch = await sumToScalar(gpu, interior) / (meanW * meanH);
    interior.buf.destroy();
  }
  normalizeMismatch(gpu, mismatch, meanMismatch);
  mismatch.meanMismatch = meanMismatch; // inspector mask metadata (as before)
  return mismatch;
}

// The keep/discard weight the frequency merge kernel derives from a
// normalized mismatch (display/inspector mirror of the kernel's ramp).
export function frequencyMismatchWeight(mismatch) {
  return Math.min(1, Math.max(0, 1 - 10 * (mismatch - 0.2)));
}

// Reference state for the inspector's frequency mask: iteration-0 canvas
// placement of the reference + its per-tile RMS. (The merge recomputes its
// reference canvas per iteration; see merge_frequency.js.)
export async function buildFrequencyMaskState(gpu, refFrame, { width, height, padX, padY, alignmentSetup }) {
  const freq = deriveFrequencySetup(width, height, alignmentSetup);
  // the mismatch is defined per displaced-grid iteration; the mask view shows
  // the first iteration's canvas placement (interior-mean crop: full tile
  // width, top tile row cropped — the merge's iteration-0 normalization)
  const shift = ITERATION_SHIFTS[0];
  const mosaic = alignmentSetup.downscaleFactorArray[0];
  const geometry = alignmentGridGeometry(
    Math.floor((width + 2 * padX) / mosaic), Math.floor((height + 2 * padY) / mosaic),
    alignmentSetup.downscaleFactorArray, alignmentSetup.tileSizeArray);
  const refPadded = await prepareFrame(gpu, refFrame, padX, padY);
  const placeOx = freq.padMergeX + shift.left - padX;
  const placeOy = freq.padMergeY + shift.top - padY;
  const refCanvas = placeF32(gpu, refPadded, freq.canvasW, freq.canvasH, placeOx, placeOy);
  refPadded.buf.destroy();
  const refRGBA = convertToRGBA(gpu, refCanvas);
  refCanvas.buf.destroy();
  const rms = calculateRms(gpu, refRGBA, { x: freq.nTilesX, y: freq.nTilesY });
  return {
    refRGBA, rms, canvasW: freq.canvasW, canvasH: freq.canvasH,
    nTilesX: freq.nTilesX, nTilesY: freq.nTilesY, geometry, placeOx, placeOy,
  };
}

// ---- SR (Wronski) trust -----------------------------------------------------

export const SR_ROBUSTNESS = { t: 0.12, s_static: 12, s_motion: 2, m_th: 1.6 }; // m_th in sensor px

// NR -> sr_robust threshold t (inverse mapping, unlike the other pipelines'
// robustness scales): R = clamp(s·exp(−d²/σ²) − t, 0, 1), so SMALLER t = more
// tolerant = more temporal averaging, matching the other algorithms' NR
// direction (higher NR → more averaging). t(NR) = 0.12 · 2^(−(NR−13)/10):
// NR 13 keeps the published-pipeline value 0.12; NR 0 → ~0.30 (stricter),
// NR 23 → 0.06 (more tolerant). Note t must stay well below s_motion (2) or
// motion-prior tiles are rejected outright.
export function srRobustTFromNR(noiseReduction) {
  const nr = Number.isFinite(noiseReduction) ? Math.max(0, Math.min(23, noiseReduction)) : 13;
  return SR_ROBUSTNESS.t * 2 ** (-(nr - 13) / 10);
}
export const GAT_LUT_BINS = 128;

export function blurRGBA(gpu, plane, direction) {
  const out = new Plane(gpu.zeros(`sr-blur${direction}`, plane.w * plane.h * 16), plane.w, plane.h, 'vec4f');
  gpu.dispatch('blur_rgba',
    [{ buffer: plane.buf }, { buffer: out.buf },
     { buffer: packUniforms(['i32', 'i32', 'i32'], [plane.w, plane.h, direction]) }],
    groups(plane.w, plane.h));
  return out;
}

// Pack the sr_guide/sr_guide_gat shared uniform prefix (dims + padding +
// guide block + mosaic + CFA table).
export function packSrGuideUniforms({ W, H, padX, padY, guideBlock, mosaic, cfa }) {
  return packUniforms(
    ['i32', 'i32', 'i32', 'i32', 'i32', 'i32', ...Array(2).fill('i32'), ...Array(36).fill('i32')],
    [W, H, padX, padY, guideBlock, mosaic, 0, 0, ...Array.from({ length: 36 }, (_, i) => cfa[i % cfa.length] | 0)]);
}

// Half-resolution RGB guide of a prepared padded plane (one texel per
// guideBlock×guideBlock sensor block; owned).
export function srGuidePlane(gpu, paddedPlane, params, label = 'sr-guide') {
  const { guideBlock } = params;
  const gw = Math.floor(params.W / guideBlock), gh = Math.floor(params.H / guideBlock);
  const out = new Plane(gpu.zeros(label, gw * gh * 16), gw, gh, 'vec4f');
  gpu.dispatch('sr_guide',
    [{ buffer: paddedPlane.buf }, { buffer: out.buf }, { buffer: packSrGuideUniforms(params) }],
    groups(gw, gh));
  return out;
}

// Noise-model fit sigma^2 = alpha*mu + beta from the guide's high-frequency
// residual moments (exact chain formerly open-coded in merge_superres.js
// twice and inspect.js once). Returns {alpha, beta, meanMu, meanMu2};
// callers derive SNR as before.
export async function fitSrNoiseModel(gpu, refGuide, white) {
  const gw = refGuide.w, gh = refGuide.h;
  const guideBlurred = blurRGBA(gpu, refGuide, 0);
  const blurred2 = blurRGBA(gpu, guideBlurred, 1);
  guideBlurred.buf.destroy();
  const m0 = new Plane(gpu.zeros('sr-nm-m0', gw * gh * 4), gw, gh);
  const m1 = new Plane(gpu.zeros('sr-nm-m1', gw * gh * 4), gw, gh);
  const m2 = new Plane(gpu.zeros('sr-nm-m2', gw * gh * 4), gw, gh);
  const m3 = new Plane(gpu.zeros('sr-nm-m3', gw * gh * 4), gw, gh);
  gpu.dispatch('sr_noise_moments',
    [{ buffer: refGuide.buf }, { buffer: blurred2.buf }, { buffer: m0.buf }, { buffer: m1.buf },
     { buffer: m2.buf }, { buffer: m3.buf },
     { buffer: packUniforms(['i32', 'i32', 'f32'], [gw, gh, white]) }],
    groups(gw, gh));
  blurred2.buf.destroy();
  const [s0, s1, s2, s3] = await Promise.all([sumToScalar(gpu, m0), sumToScalar(gpu, m1), sumToScalar(gpu, m2), sumToScalar(gpu, m3)]);
  m0.buf.destroy(); m1.buf.destroy(); m2.buf.destroy(); m3.buf.destroy();
  const n = gw * gh;
  // least squares for sigma^2 = alpha*mu + beta over the per-pixel moments
  const cov = s2 / n - (s0 / n) * (s3 / n);
  const varMu = Math.max(s1 / n - (s0 / n) * (s0 / n), 1e-12);
  const alpha = Math.max(0, cov / varMu);
  const beta = Math.max(1e-8, s3 / n - alpha * (s0 / n));
  return { alpha, beta, meanMu: s0 / n, meanMu2: s1 / n };
}

// 3x3 local means/variances of a guide (owned planes).
export function buildSrRefStats(gpu, guide) {
  const refMeans = new Plane(gpu.zeros('sr-ref-means', guide.w * guide.h * 16), guide.w, guide.h, 'vec4f');
  const refVars = new Plane(gpu.zeros('sr-ref-vars', guide.w * guide.h * 16), guide.w, guide.h, 'vec4f');
  gpu.dispatch('sr_stats',
    [{ buffer: guide.buf }, { buffer: refMeans.buf }, { buffer: refVars.buf },
     { buffer: packUniforms(['i32', 'i32'], [guide.w, guide.h]) }],
    groups(guide.w, guide.h));
  return { refMeans, refVars };
}

// Empirical GAT calibration (see the dispatch-site comment in
// buildSrKernelCovariance): per brightness bin of the raw quad luma mu, the
// stabilized guide's median high-pass residual^2 is driven to the design
// level. Empty bins interpolate between nearest measured neighbors; gains
// clamp to [0.25, 8]. (Moved verbatim from merge_superres.js.)
export function calibrateGatGains(chk, bins) {
  const TARGET = 0.25 * 8 / 9;
  const lists = Array.from({ length: bins }, () => []);
  for (let i = 0; i < chk.length; i += 4) {
    const mu = chk[i];
    if (!Number.isFinite(mu)) continue;
    const b = Math.min(bins - 1, Math.max(0, Math.round(mu * (bins - 1))));
    lists[b].push(chk[i + 1]);
  }
  const med = (arr) => { const t = arr.slice().sort((p, q) => p - q); return t[t.length >> 1]; };
  const gains = new Float32Array(bins).fill(1);
  const preSigma = new Array(bins).fill(null);
  const valid = [];
  for (let b = 0; b < bins; b++) {
    if (lists[b].length < 32) continue;
    const m = med(lists[b]);
    preSigma[b] = Math.sqrt(m);
    gains[b] = Math.min(8, Math.max(0.25, Math.sqrt(TARGET / Math.max(m, 1e-12))));
    valid.push(b);
  }
  // fill unmeasured bins from the nearest measured neighbors
  for (let b = 0; b < bins; b++) {
    if (preSigma[b] !== null) continue;
    const lo = [...valid].reverse().find((v) => v < b);
    const hi = valid.find((v) => v > b);
    if (lo !== undefined && hi !== undefined) {
      const t = (b - lo) / (hi - lo);
      gains[b] = gains[lo] * (1 - t) + gains[hi] * t;
    } else if (lo !== undefined) gains[b] = gains[lo];
    else if (hi !== undefined) gains[b] = gains[hi];
  }
  return { gains, preSigma, target: Math.sqrt(TARGET) };
}

// Merge-kernel covariance Omega from the reference's GAT-stabilized guide
// (structure tensor), with the empirical two-pass GAT gain calibration.
// Consumes neither refGuide nor refPadded (caller-owned; refGuide is read
// by sr_gat_check and destroyed by the caller afterwards, as before).
// Returns {omega (owned), calib}.
export async function buildSrKernelCovariance(gpu, refPadded, refGuide,
  { W, H, padX, padY, gw, gh, guideBlock, mosaic, cfa, alpha, beta, white, kernelParams, sigmaMin }) {
  const gatGuide = new Plane(gpu.zeros('sr-guide-gat', gw * gh * 16), gw, gh, 'vec4f');
  const lutA = gpu.storageFromData('sr-gat-lut-a', new Float32Array(GAT_LUT_BINS).fill(1));
  // per-sample noise model = block^2 x the guide fit (the guide luma averages
  // guideBlock^2 independent samples — 4 for a Bayer quad, 9 for X-Trans)
  const gatUniforms = (lut) => packUniforms(
    ['i32', 'i32', 'i32', 'i32', 'i32', 'i32', ...Array(2).fill('i32'), ...Array(36).fill('i32'), 'f32', 'f32', 'f32', 'i32'],
    [W, H, padX, padY, guideBlock, mosaic, 0, 0, ...Array.from({ length: 36 }, (_, i) => cfa[i % cfa.length] | 0),
     guideBlock * guideBlock * Math.max(alpha, 1e-6), guideBlock * guideBlock * Math.max(beta, 1e-6), white, lut]);
  gpu.dispatch('sr_guide_gat',
    [{ buffer: refPadded.buf }, { buffer: gatGuide.buf }, { buffer: gatUniforms(GAT_LUT_BINS) }, { buffer: lutA }],
    groups(gw, gh));

  // Empirical VST calibration (see calibrateGatGains).
  const gatBlur = blurRGBA(gpu, gatGuide, 0);
  const check = new Plane(gpu.zeros('sr-gat-check', gw * gh * 16), gw, gh, 'vec4f');
  gpu.dispatch('sr_gat_check',
    [{ buffer: refGuide.buf }, { buffer: gatGuide.buf }, { buffer: gatBlur.buf }, { buffer: check.buf },
     { buffer: packUniforms(['i32', 'i32', 'f32'], [gw, gh, white]) }],
    groups(gw, gh));
  gatBlur.buf.destroy();
  const chk = new Float32Array(await gpu.readBack(check.buf, gw * gh * 16));
  check.buf.destroy();
  const calib = calibrateGatGains(chk, GAT_LUT_BINS);
  lutA.destroy();
  const lutB = gpu.storageFromData('sr-gat-lut-b', calib.gains);

  // GAT pass 2 with the calibrated gains, then the tensor
  gpu.dispatch('sr_guide_gat',
    [{ buffer: refPadded.buf }, { buffer: gatGuide.buf }, { buffer: gatUniforms(GAT_LUT_BINS) }, { buffer: lutB }],
    groups(gw, gh));
  const omega = new Plane(gpu.zeros('sr-omega', gw * gh * 16), gw, gh, 'vec4f');
  gpu.dispatch('sr_tensor',
    [{ buffer: gatGuide.buf }, { buffer: omega.buf },
     { buffer: packUniforms(
       ['i32', 'i32', 'f32', 'f32', 'f32', 'f32', 'f32', 'f32', 'f32', 'f32'],
       [gw, gh, kernelParams.k_detail, kernelParams.k_denoise, kernelParams.d_th,
        kernelParams.d_tr, kernelParams.k_stretch, kernelParams.k_shrink, sigmaMin,
        2 / guideBlock]) }],   // gradient units: guide px → Bayer per-2-sensor-px
    groups(gw, gh));
  gatGuide.buf.destroy();
  lutB.destroy();
  return { omega, calib };
}

// Reference state for the SR trust chain + LK refinement (the state the
// inspector keeps cached; the merge builds the same pieces plus Omega).
// Returns owned planes {refL0, refGrad, hess, refMeans, refVars} plus scalars.
export async function buildSrMaskRefState(gpu, refFrame,
  { padX, padY, nTilesX, nTilesY, lkTile, tileSensor, downscale, guideBlock, mosaic, cfa, noiseReduction = 13, highPassAlign = false }) {
  const W = refFrame.width, H = refFrame.height;
  const white = refFrame.whiteLevel > 0 ? refFrame.whiteLevel : 65535;
  const blackMean = Math.max(0, refFrame.blackLevel.reduce((x, y) => x + y, 0) / refFrame.blackLevel.length);

  const refPadded = await prepareFrame(gpu, refFrame, padX, padY);
  const refL0 = avgPool(gpu, refPadded, guideBlock, blackMean);
  const refGuide = srGuidePlane(gpu, refPadded, { W, H, padX, padY, guideBlock, mosaic, cfa }, 'sr-guide-ref');
  const gw = refGuide.w, gh = refGuide.h;
  const { alpha, beta } = await fitSrNoiseModel(gpu, refGuide, white);
  const { refMeans, refVars } = buildSrRefStats(gpu, refGuide);
  refGuide.buf.destroy();
  const { refGrad, hess, refL0: lkRefPlane } = buildLKGradHess(gpu, refL0, { nTilesX, nTilesY, lkTile, highPassAlign });
  refPadded.buf.destroy();
  return {
    refL0: lkRefPlane, refL0Raw: refL0, refGrad, hess, refMeans, refVars, alpha, beta, white, gw, gh,
    nTilesX, nTilesY, lkTile, tileSensor, downscale, mosaic, guideBlock, cfa, padX, padY, W, H,
    t: srRobustTFromNR(noiseReduction),
  };
}

// Monochrome robustness R-hat (eroded) for one comparison frame: motion
// prior from the refined flow -> guide means -> sr_robust -> 5x5 erosion.
// Exact chain formerly duplicated in merge_superres.js and inspect.js.
// `st` carries the reference state (see buildSrMaskRefState; the merge
// assembles an equivalent object). `flow` stays caller-owned. Returns the
// owned eroded robustness plane (guide resolution, vec4, broadcast in .xyz).
export function computeSrTrust(gpu, st, compPadded, flow, { W, H, mosaic, cfa, slopeRobustness = false, slopeK = 0.1 }) {
  // motion prior (eq. 7-8) from the refined flow
  const sMap = new Plane(gpu.zeros('sr-s', st.nTilesX * st.nTilesY * 8), st.nTilesX, st.nTilesY, 'vec2f');
  gpu.dispatch('sr_motion_s',
    [{ buffer: flow.buf }, { buffer: sMap.buf },
     { buffer: packUniforms(['i32', 'i32', 'f32', 'f32', 'f32'],
       [st.nTilesX, st.nTilesY, SR_ROBUSTNESS.m_th / st.guideBlock, SR_ROBUSTNESS.s_static, SR_ROBUSTNESS.s_motion]) }],
    groups(st.nTilesX, st.nTilesY));

  // comp guide -> local means -> monochrome robustness -> 5x5 erosion
  const compGuide = srGuidePlane(gpu, compPadded,
    { W, H, padX: st.padX, padY: st.padY, guideBlock: st.guideBlock, mosaic, cfa }, 'sr-guide');
  const { refMeans: compMeans, refVars: compVars } = buildSrRefStats(gpu, compGuide);
  compGuide.buf.destroy();
  compVars.buf.destroy();
  const rob = new Plane(gpu.zeros('sr-rob', st.gw * st.gh * 16), st.gw, st.gh, 'vec4f');
  gpu.dispatch('sr_robust',
    [{ buffer: st.refMeans.buf }, { buffer: st.refVars.buf }, { buffer: compMeans.buf },
     { buffer: flow.buf }, { buffer: sMap.buf }, { buffer: rob.buf },
     { buffer: packUniforms(['i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'f32', 'f32', 'f32', 'f32', 'i32', 'i32', 'f32'],
       [st.gw, st.gh, st.nTilesX, st.nTilesY, st.tileSensor, st.guideBlock, st.guideBlock,
        st.alpha, st.beta, st.white, st.t ?? SR_ROBUSTNESS.t, st.padX, st.padY,
        slopeRobustness ? slopeK : 0]) }],
    groups(st.gw, st.gh));
  compMeans.buf.destroy();
  sMap.buf.destroy();
  const robEroded = new Plane(gpu.zeros('sr-robE', st.gw * st.gh * 16), st.gw, st.gh, 'vec4f');
  gpu.dispatch('sr_erode',
    [{ buffer: rob.buf }, { buffer: robEroded.buf },
     { buffer: packUniforms(['i32', 'i32'], [st.gw, st.gh]) }],
    groups(st.gw, st.gh));
  rob.buf.destroy();
  return robEroded;
}
