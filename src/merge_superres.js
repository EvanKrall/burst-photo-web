// WebGPU port of the merge half of "Handheld Multi-Frame Super-Resolution"
// (Wronski et al., ACM TOG 38(4), SIGGRAPH 2019) — the algorithm behind
// Google's Super-Res Zoom / Night Sight merge. Produces a full RGB image
// straight from a burst of raw Bayer frames (no demosaic step), optionally on
// an upscaled target grid (zoom 1× / 2× / 3×).
//
// Alignment: this repo's pyramid block matcher (shared with the spatial and
// frequency pipelines, so inspection alignment grids are reusable) refined to
// subpixel accuracy by 3 Lucas-Kanade iterations per tile on the level-0
// (half-res) planes, exactly as the paper describes (Section 3.2).
//
// The kernels and the parameters follow the paper + its supplemental-material
// values as verified by the two public reference implementations
// (kunzmi/ImageStackAlignator and the numba/cuda re-implementation); see the
// WGSL block in src/kernels.js for the point-by-point deviations (the paper's
// λ1/λ2 claim, per-frame vs reference-only tensors, etc.).
//
// CFA: works on any mosaic repeat cell — Bayer 2×2 and Fujifilm X-Trans 6×6.
// The guide is one texel per guideBlock×guideBlock sensor block (per-color
// means of the block's samples; guideBlock = 2 Bayer, 3 X-Trans — every 3×3
// quadrant of the X-Trans cell carries all three colors), the merge gather
// looks each site's color up in the mosaic² CFA table, and the alignment
// pyramid base is still the frame divided by the mosaic width (the same
// convention as the spatial/frequency pipelines). The kernel law, gather radius
// and σ floor are the Bayer-tuned values unchanged: every 3×3 window of the
// X-Trans table still contains all three colors (worst 1R/5G/1B) and the
// nearest same-color site of any point is still within √2 px — retune via
// kernelScale/noiseReduction per mosaic if a different burst profile asks for it.
//
// The noise model (α, β) used by the robustness stage is fitted from the
// burst's reference frame itself (σ² = α·μ + β over white-normalized luma,
// least squares on per-pixel moments of the high-frequency residual), so no
// per-camera calibration is needed. SNR estimated from the same fit selects
// the kernel tuning (Section 7.2). The merge-kernel tensor consumes a
// variance-stabilized guide built by applying the GAT per raw sample (with
// the per-sample model = 4× the guide fit) BEFORE quad averaging, matching
// the reference's gat()-then-average_bayer_quads() order — the reverse order
// doubles the post-GAT guide noise, pushing λ1(noise) from ≈1 to ≈4 and the
// kernel law's noise parameter D into the anisotropic detail regime in
// pure-noise areas (topo-map contours); see sr_guide_gat in kernels.js.
//
// frames: [{ width, height, data: Uint16Array (CFA mosaic), mosaic: 2|6,
//            blackLevel: number[mosaic²], whiteLevel, cfa: number[mosaic²] }] —
//          reference frame first, all frames must share dimensions and even
//          width/height.
// options: { tileSize: 8|16|32|64, searchDistance: 32|64|128, noiseReduction:
//            0..23 (scales all merge-kernel widths by 2^((NR−13)/10); 13 = the
//            paper's tuned values, 23 ≈ heavy denoise; 0 ≈ 0.41× widths, clamped
//            from below by KERNEL_SIGMA_MIN — nearest-sample rendering),
//            zoom: 1|2|3, prealigned?: [{texels, w, h}|null] } — prealigned
//            integer grids from an inspection session (entry 0 = ref = null).
//            Tuning/experiment knobs: gatherRadius (1 = paper's 3×3 Bayer
//            gather; 2 = 5×5 as in the CUDA reference), kernelScale (multiplies
//            both kernel widths, overriding noiseReduction), debug (Ω and mask
//            readbacks).
//
// returns { width: W·zoom, height: H·zoom, pixels: Uint16Array (interleaved
//          RGB), timings, zoom, noise: {alpha, beta, snr}, kernelParams,
//          flows: [Float32Array per comparison frame], srDiagnostics } — output is
//          LINEAR RGB in raw units (black pedestal retained), NOT a Bayer mosaic.
//          srDiagnostics holds the per-frame merge accumulators (numerator Σ w·v /
//          denominator Σ w per channel, box-downsampled to a diagnostic resolution)
//          + the total denominator — the inspector's Contribution/Weights/Σ Weights
//          views render these to diagnose per-frame weight/contribution anomalies.

import { packUniforms } from './gpu.js';
import {
  Plane, groups, prepareFrame, avgPool, buildPyramid, alignTextureEx,
  deriveAlignmentSetup, alignmentGridGeometry, sumToScalar,
} from './pipeline.js';

const LK_ITERATIONS = 3;   // paper Section 3.2
const GATHER_RADIUS = 1;   // paper: 3×3 Bayer samples (2 → 5×5, as in the CUDA reference)
// Floor on the kernel σ along both axes (guide px). The nearest Bayer site of
// EVERY CFA color lies within √2 px of any scene point, so σ ≥ 0.25 keeps
// exp(−d²/2σ²) ≥ 1.3e-7 at d = √2 (f32-safe; below ~0.1 px the weight of the
// nearest other-color sample underflows to 0) and guarantees every frame feeds
// every channel. (Verified for the X-Trans 6×6 table as well: the nearest
// same-color site of ANY point is within √2 px there too — max 1.58 px for
// R/B — so the same floor holds; no mosaic-dependent scaling needed.)
// Without it, a 1×1 kernel (or the 0.05 px that NR 0 would
// otherwise produce on coherent edges) leaves a channel with zero support
// wherever the frames' nearest sites happen to share a color — den = 0, that
// channel renders 0 and the pixel shows its complement in a per-tile lattice.
// The paper's law never goes below 0.5·k_detail = 0.125 px, so this floor is a
// no-op at NR 13 except on the very sharpest coherent edges (0.125 → 0.25:
// the far-side sample's blend rises from 1e-14 to 3e-4).
const KERNEL_SIGMA_MIN = 0.25;
const DIAG = false;        // true: also read back the pre-LK flow grids (flows[].initial)
// Brightness bins of the GAT gain LUT (merge + inspector diagnostics recompute share it)
const GAT_LUT_BINS = 128;
// Per-frame merge diagnostics (inspector Contribution / Weights / Σ Weights tabs):
// the strip accumulators are box-downsampled to ≈ this width and read back after
// every frame's merge dispatches (13 frames × 2 planes at full 2× output resolution
// would be several GB — at diagnostic resolution they are ~10 MB each). Override the
// width with options.diagWidth (tests use D = 1 exactness on small frames).
const SR_DIAG_TARGET_W = 1024;
// m_th is in SENSOR px (dispatched as m_th/downscale): 1.6 sensor px at any
// mosaic — Bayer level-0 0.8 (the paper's tuned value), X-Trans level-0
// 1.6/6 ≈ 0.267. (Previously 0.8 level-0 px at every mosaic, i.e. 4.8 sensor
// px on X-Trans — 3× more tile-flow span tolerated before s_motion engages.)
export const ROBUSTNESS = { t: 0.12, s_static: 12, s_motion: 2, m_th: 1.6 }; // m_th in sensor px

// Guide texel size in sensor px: the CFA repeat width for Bayer (2), but 3
// for X-Trans — each 3×3 quadrant of the 6×6 cell (two transposes of each
// other on real RAF phase) contains all three colors, so the guide keeps
// 3-px texels and the unchanged 3×3 sr_stats window spans 9×9 sensor px
// (vs 18×18 at block=6, 6×6 on Bayer). The alignment pyramid base stays at
// the mosaic width — guideBlock is a guide/robustness/Ω quantity only.
export function srGuideBlock(mosaic) {
  return mosaic === 6 ? 3 : mosaic;
}

// Jacobian (local input-area) clamp for the sr_merge gather weights: each output
// pixel's gathered weights are scaled by det(I + ∇flow) — the input-space area it
// actually covers — so an input site's total output weight stays ~fixed no matter
// how stretched the (possibly many-to-one) warp makes it. ASYMMETRIC: compression
// (det < 1) downweights proportionally (many-to-one smear protection), but stretch
// NEVER upweights (area_max = 1): the det>1 conservation correction only matters
// for genuine perspective/distortion zoom, which perturbs local scale by a few
// percent in real bursts, whereas the det>1 excursions seen in practice are
// overwhelmingly bad-flow shear — boosting those frames amplifies exactly the
// ones that should be distrusted (measured: 1.27×/1.67× boosts at two CFA-leak
// speckle pixels whose flow shears onto a bright feature). Folds (det ≤ 0) clamp
// to the floor and effectively abstain. Uniform flow → det = 1 → identical output.
export const SR_AREA_MIN = 0.05;
export const SR_AREA_MAX = 1.0;
// SNR-dependent kernel tuning (lerp over SNR ∈ [6, 30] dB — supplemental
// material values as published by the numba reference implementation)
const lerpSNR = (snr, lo, hi) => lo + (hi - lo) * Math.min(1, Math.max(0, (snr - 6) / 24));

// Kernel-law base widths for a given SNR estimate (§7.2 tuning, linear in
// [6,30] dB), scaled by `kernelScale`. Only k_detail scales: k_denoise is a
// ratio folded under k_detail in both k1 and k2 — k_detail·((1−D)·f + D·k_denoise)
// — so scaling it too would make the denoise branch scale quadratically. With
// k_detail alone scaling, both the detail and denoise branches still scale
// linearly with the noise-reduction control.
function srKernelParams(snr, kernelScale = 1) {
  return {
    k_detail: kernelScale * lerpSNR(snr, 0.33, 0.25),
    k_denoise: lerpSNR(snr, 5.0, 3.0),
    d_th: lerpSNR(snr, 0.81, 0.71),
    d_tr: lerpSNR(snr, 1.24, 1.0),
    k_stretch: 4.0,
    k_shrink: 2.0,
  };
}

// The Burst Photo "Noise reduction" select (0..23, default 13 — the value the
// other pipelines feed to their robustness revision) maps to an SR kernel
// scale: 2^((NR−13)/10). NR 13 = the paper's tuned widths; NR 23 ≈ 2× widths
// (heavy denoise). NR 0 ≈ 0.41× widths, floored at KERNEL_SIGMA_MIN by
// sr_tensor: the center sample keeps ≥ 99.97% of its channel's weight at 1×,
// the other channels come from their nearest same-color samples (a
// nearest-neighbor demosaic), and the temporal average still weights each
// frame by distance — no spatial blur beyond what the Bayer mosaic forces.
export function superresNoiseScale(noiseReduction) {
  const nr = Number.isFinite(noiseReduction) ? Math.max(0, Math.min(23, noiseReduction)) : 13;
  return 2 ** ((nr - 13) / 10);
}

// Empirical GAT calibration (see the dispatch-site comment): per brightness bin
// of the raw quad luma μ, the stabilized guide's median high-pass residual² is
// driven to the design level. Residual vs a 3×3 box mean attenuates IID noise
// by 8/9 in variance, so the target is 0.5²·(8/9). Texture can only inflate a
// bin's residual → its gain shrinks → more smoothing — the failure direction
// of the estimator is always the safe one. Empty bins interpolate between
// their nearest measured neighbors; gains clamp to [0.25, 8].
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

/**
 * Shared display scale for the diagnostic views: a high percentile of the pooled
 * per-channel values (channel max per sampled texel) across ALL planes — one scale
 * per view kind, so frames render brightness-comparable (like the inspector's
 * shared difference scale). Subsamples to ≤ ~50k texels per plane for speed.
 */
function srDiagWhite(planes, p = 0.995) {
  const samples = [];
  const nTex = planes[0].length / 4;
  const stride = Math.max(1, Math.floor(nTex / 50000));
  for (const pl of planes) {
    for (let i = 0; i < nTex; i += stride) {
      const b = i * 4;
      const v = Math.max(pl[b], pl[b + 1], pl[b + 2]);
      if (Number.isFinite(v) && v > 0) samples.push(v);
    }
  }
  samples.sort((a, b) => a - b);
  return Math.max(1e-6, samples.length ? samples[Math.min(samples.length - 1, Math.floor(samples.length * p))] : 1);
}

// ---- thin GPU-stage wrappers ------------------------------------------------

function blurRGBA(gpu, plane, direction) {
  const out = new Plane(gpu.zeros(`sr-blur${direction}`, plane.w * plane.h * 16), plane.w, plane.h);
  gpu.dispatch('blur_rgba',
    [{ buffer: plane.buf }, { buffer: out.buf },
     { buffer: packUniforms(['i32', 'i32', 'i32'], [plane.w, plane.h, direction]) }],
    groups(plane.w, plane.h));
  return out;
}

// The gather-merge dispatch (kernel sr_merge). `p.x0`/`p.x1` bound the output-pixel
// window written into num/den (buffers of (strip.y1−strip.y0)×(p.x1−p.x0) texels):
// the merge itself passes the full width, the inspector's per-pixel diagnostics
// recompute passes the visible band. Exported for the diagnostics path in inspect.js.
export function srMergeDispatch(gpu, plane, grid, omega, rob, num, den, p, strip) {
  gpu.dispatch('sr_merge',
    [{ buffer: plane.buf }, { buffer: grid.buf }, { buffer: omega.buf }, { buffer: rob.buf },
     { buffer: num.buf }, { buffer: den.buf },
     { buffer: packUniforms(
       [...Array(17).fill('i32'), ...Array(3).fill('i32'), ...Array(36).fill('i32'), 'i32', 'i32', 'i32', 'f32', 'f32', ...Array(3).fill('i32')],
       [p.W, p.H, p.padX, p.padY, p.outW, strip.y0, strip.y1, p.zoom,
        p.nTilesX, p.nTilesY, p.tileSensor, p.downscale, p.guideW, p.guideH, p.isRef,
        p.mosaic, p.guideBlock ?? p.mosaic, 0, 0, 0, ...Array.from({ length: 36 }, (_, i) => p.cfa[i % p.cfa.length] | 0),
        p.radius, p.x0, p.x1, p.areaMin ?? SR_AREA_MIN, p.areaMax ?? SR_AREA_MAX, 0, 0, 0]) }],
    groups(p.x1 - p.x0, strip.y1 - strip.y0));
}

/**
 * Rebuild the merge's reference-side state (inspector diagnostics recompute):
 * the SAME deterministic chain as alignMergeSuperres's prelude — guide, noise-model
 * fit, GAT ×2 with empirical gain calibration, kernel-covariance Ω — plus the
 * robustness statistics. Consumes only the reference frame + retained merge params
 * (kernelParams from the payload), so the rebuilt Ω matches the merge's bit-exactly.
 * Destroys every intermediate; callers own the returned planes.
 */
export async function buildSrReferenceDiagnostics(gpu, refFrame, { padX, padY, white, kernelParams }) {
  const W = refFrame.width, H = refFrame.height;
  const mosaic = refFrame.mosaic ?? 2;
  const cfa = Array.isArray(refFrame.cfa) && refFrame.cfa.length === mosaic * mosaic
    ? refFrame.cfa
    : (mosaic === 2 ? [0, 1, 1, 2] : null);
  if (!cfa) throw new Error('buildSrReferenceDiagnostics: frame has no mosaic² CFA table');
  const blackMean = Math.max(0, refFrame.blackLevel.reduce((a, b) => a + b, 0) / refFrame.blackLevel.length);

  const refPadded = await prepareFrame(gpu, refFrame, padX, padY);
  const guideBlock = srGuideBlock(mosaic);
  const gw = Math.floor(W / guideBlock), gh = Math.floor(H / guideBlock);
  const guideUniforms = packUniforms(
    ['i32', 'i32', 'i32', 'i32', 'i32', 'i32', ...Array(2).fill('i32'), ...Array(36).fill('i32')],
    [W, H, padX, padY, guideBlock, mosaic, 0, 0, ...Array.from({ length: 36 }, (_, i) => cfa[i % cfa.length] | 0)]);
  const refGuide = new Plane(gpu.zeros('sr-dg-guide', gw * gh * 16), gw, gh);
  gpu.dispatch('sr_guide', [{ buffer: refPadded.buf }, { buffer: refGuide.buf }, { buffer: guideUniforms }], groups(gw, gh));

  // noise-model fit (α, β) over the guide's high-frequency residual
  const guideBlurred = blurRGBA(gpu, refGuide, 0);
  const blurred2 = blurRGBA(gpu, guideBlurred, 1);
  guideBlurred.buf.destroy();
  const m0 = new Plane(gpu.zeros('sr-dg-m0', gw * gh * 4), gw, gh);
  const m1 = new Plane(gpu.zeros('sr-dg-m1', gw * gh * 4), gw, gh);
  const m2 = new Plane(gpu.zeros('sr-dg-m2', gw * gh * 4), gw, gh);
  const m3 = new Plane(gpu.zeros('sr-dg-m3', gw * gh * 4), gw, gh);
  gpu.dispatch('sr_noise_moments',
    [{ buffer: refGuide.buf }, { buffer: blurred2.buf }, { buffer: m0.buf }, { buffer: m1.buf },
     { buffer: m2.buf }, { buffer: m3.buf },
     { buffer: packUniforms(['i32', 'i32', 'f32'], [gw, gh, white]) }],
    groups(gw, gh));
  blurred2.buf.destroy();
  const [s0, s1, s2, s3] = await Promise.all([sumToScalar(gpu, m0), sumToScalar(gpu, m1), sumToScalar(gpu, m2), sumToScalar(gpu, m3)]);
  m0.buf.destroy(); m1.buf.destroy(); m2.buf.destroy(); m3.buf.destroy();
  const n = gw * gh;
  const cov = s2 / n - (s0 / n) * (s3 / n);
  const varMu = Math.max(s1 / n - (s0 / n) * (s0 / n), 1e-12);
  const alpha = Math.max(0, cov / varMu);
  const beta = Math.max(1e-8, s3 / n - alpha * (s0 / n));

  // robustness statistics of the reference guide
  const refMeans = new Plane(gpu.zeros('sr-dg-means', gw * gh * 16), gw, gh);
  const refVars = new Plane(gpu.zeros('sr-dg-vars', gw * gh * 16), gw, gh);
  gpu.dispatch('sr_stats',
    [{ buffer: refGuide.buf }, { buffer: refMeans.buf }, { buffer: refVars.buf },
     { buffer: packUniforms(['i32', 'i32'], [gw, gh]) }],
    groups(gw, gh));

  // GAT pass 1 (unit gains) → residual check → empirical per-bin gain LUT → pass 2
  const gatGuide = new Plane(gpu.zeros('sr-dg-gat', gw * gh * 16), gw, gh);
  const gatUniforms = (lut) => packUniforms(
    ['i32', 'i32', 'i32', 'i32', 'i32', 'i32', ...Array(2).fill('i32'), ...Array(36).fill('i32'), 'f32', 'f32', 'f32', 'i32'],
    [W, H, padX, padY, guideBlock, mosaic, 0, 0, ...Array.from({ length: 36 }, (_, i) => cfa[i % cfa.length] | 0),
     guideBlock * guideBlock * Math.max(alpha, 1e-6), guideBlock * guideBlock * Math.max(beta, 1e-6), white, lut]);
  const lutA = gpu.storageFromData('sr-dg-lut-a', new Float32Array(GAT_LUT_BINS).fill(1));
  gpu.dispatch('sr_guide_gat',
    [{ buffer: refPadded.buf }, { buffer: gatGuide.buf }, { buffer: gatUniforms(GAT_LUT_BINS) }, { buffer: lutA }],
    groups(gw, gh));
  const gatBlur = blurRGBA(gpu, gatGuide, 0);
  const check = new Plane(gpu.zeros('sr-dg-check', gw * gh * 16), gw, gh);
  gpu.dispatch('sr_gat_check',
    [{ buffer: refGuide.buf }, { buffer: gatGuide.buf }, { buffer: gatBlur.buf }, { buffer: check.buf },
     { buffer: packUniforms(['i32', 'i32', 'f32'], [gw, gh, white]) }],
    groups(gw, gh));
  gatBlur.buf.destroy();
  const chk = new Float32Array(await gpu.readBack(check.buf, gw * gh * 16));
  check.buf.destroy();
  refGuide.buf.destroy();
  const gains = calibrateGatGains(chk, GAT_LUT_BINS).gains;
  lutA.destroy();
  const lutB = gpu.storageFromData('sr-dg-lut-b', gains);
  gpu.dispatch('sr_guide_gat',
    [{ buffer: refPadded.buf }, { buffer: gatGuide.buf }, { buffer: gatUniforms(GAT_LUT_BINS) }, { buffer: lutB }],
    groups(gw, gh));
  lutB.destroy();

  // kernel covariance Ω from the stabilized guide's structure tensor
  const omega = new Plane(gpu.zeros('sr-dg-omega', gw * gh * 16), gw, gh);
  gpu.dispatch('sr_tensor',
    [{ buffer: gatGuide.buf }, { buffer: omega.buf },
     { buffer: packUniforms(
       ['i32', 'i32', 'f32', 'f32', 'f32', 'f32', 'f32', 'f32', 'f32', 'f32'],
       [gw, gh, kernelParams.k_detail, kernelParams.k_denoise, kernelParams.d_th,
        kernelParams.d_tr, kernelParams.k_stretch, kernelParams.k_shrink, KERNEL_SIGMA_MIN,
        2 / guideBlock]) }],
    groups(gw, gh));
  gatGuide.buf.destroy();
  refPadded.buf.destroy();
  return { omega, refMeans, refVars, gw, gh, mosaic, guideBlock, cfa, alpha, beta };
}


// ---------------------------------------------------------------------------

/**
 * Handheld multi-frame super-resolution align+merge (Wronski et al. 2019).
 * Same signature as alignMergeSpatial / alignMergeFrequencyDomain; returns an
 * RGB image at zoom × the input resolution.
 */
export async function alignMergeSuperres(gpu, frames, options, onProgress) {
  const t0 = performance.now();
  const { device } = gpu;
  const nImages = frames.length;
  const { width: W, height: H } = frames[0];
  if (W % 2 || H % 2) throw new Error(`super-resolution needs even frame dimensions, got ${W}×${H}`);
  const zoom = Math.max(1, Math.min(3, Math.round(options.zoom ?? 1)));
  const { tileSize, searchDistance } = options;

  // CFA repeat-cell width: 2 (Bayer) or 6 (X-Trans) — scales the pyramid base
  // and the merge gather's color lookup (same convention as the spatial
  // pipeline / LK-Reloaded). The guide texel is guideBlock px (3 for
  // X-Trans — see srGuideBlock), decoupled from the CFA period.
  const mosaic = frames[0].mosaic ?? 2;
  const guideBlock = srGuideBlock(mosaic);
  const cfa = Array.isArray(frames[0].cfa) && frames[0].cfa.length === mosaic * mosaic
    ? frames[0].cfa
    : (mosaic === 2 ? [0, 1, 1, 2] : null);
  if (!cfa) {
    throw new Error(`super-resolution: frame 0 has mosaic width ${mosaic} but no matching mosaic² CFA table — the merge needs the per-site color pattern`);
  }

  const alignment = deriveAlignmentSetup(W, H, tileSize, searchDistance, mosaic);
  const { padX, padY } = alignment;
  const gridGeometry = alignmentGridGeometry(
    Math.floor((W + 2 * padX) / mosaic), Math.floor((H + 2 * padY) / mosaic),
    alignment.downscaleFactorArray, alignment.tileSizeArray);
  const { nTilesX, nTilesY, downscale } = gridGeometry;
  // Tile pitch in sensor px — what the grid lookups interpolate over: Bayer
  // tile size (warp_bayer's half_tile), X-Trans mosaic·tileSize/2 (warp_xtrans
  // node spacing on its normalized span; sub-pixel vs the exact node centers,
  // irrelevant against integer level-0 texels + LK refinement).
  const tileSensor = (alignment.tileSizeArray[0] * mosaic) / 2;
  // LK refinement planes at guideBlock px (3 for X-Trans, 2 Bayer — the guide
  // texel size), NOT the alignment level-0 size (mosaic): the pyramid/block
  // search stays at mosaic px, but LK gradients/Hessians are computed on the
  // finer grid the robustness stage judges at. lkRatio converts between the
  // two unit systems (seed flow ×lkRatio into LK px; LK clamp ±lkRatio plane
  // px preserves the old ±6 sensor px/iteration correction range). Bayer:
  // lkScale == downscale == 2, lkRatio == 1 — a no-op.
  const lkScale = guideBlock;
  const lkRatio = downscale / lkScale;
  const lkTile = alignment.tileSizeArray[0] * lkRatio;

  const blackMean = (f) => Math.max(0, f.blackLevel.reduce((a, b) => a + b, 0) / f.blackLevel.length);
  const white = frames[0].whiteLevel > 0 ? frames[0].whiteLevel : 65535;

  let debugOmega = null; // options.debug: Ω readback for diagnostics
  let debugGat = null;   // options.debug: GAT calibration (gains + pre-cal σ per bin)

  // ---- reference frame: padded plane, level-0 pyramid base, guide, stats ----
  onProgress?.({ stage: 'prepare', frame: 0, total: nImages });
  const refPadded = await prepareFrame(gpu, frames[0], padX, padY);
  const refL0 = avgPool(gpu, refPadded, lkScale, blackMean(frames[0])); // LK plane (guideBlock px)

  // guide image + local stats of the reference — one texel per
  // guideBlock×guideBlock sensor block
  const gw = Math.floor(W / guideBlock), gh = Math.floor(H / guideBlock);
  const refGuide = new Plane(gpu.zeros('sr-guide-ref', gw * gh * 16), gw, gh);
  const guideUniforms = () => packUniforms(
    ['i32', 'i32', 'i32', 'i32', 'i32', 'i32', ...Array(2).fill('i32'), ...Array(36).fill('i32')],
    [W, H, padX, padY, guideBlock, mosaic, 0, 0, ...Array.from({ length: 36 }, (_, i) => cfa[i % cfa.length] | 0)]);
  gpu.dispatch('sr_guide',
    [{ buffer: refPadded.buf }, { buffer: refGuide.buf }, { buffer: guideUniforms() }],
    groups(gw, gh));

  // noise-model fit: guide vs blurred guide → per-pixel moments → least squares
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
  // least squares for σ² = α·μ + β over the per-pixel moments
  const cov = s2 / n - (s0 / n) * (s3 / n);
  const varMu = Math.max(s1 / n - (s0 / n) * (s0 / n), 1e-12);
  let alpha = Math.max(0, cov / varMu);
  let beta = Math.max(1e-8, s3 / n - alpha * (s0 / n));
  // SNR estimate from the fit (mean signal² / modeled variance), clipped to
  // the tuning range — the only input of the SR parameter selection (§7.2)
  const meanMu2 = s1 / n;
  const varAtMean = alpha * (s0 / n) + beta;
  const snr = Math.min(30, Math.max(6, 10 * Math.log10(Math.max(meanMu2 / Math.max(varAtMean, 1e-12), 1e-12))));
  const kParams = srKernelParams(snr, options.kernelScale ?? superresNoiseScale(options.noiseReduction));

  // 3×3 local means/variances of the reference guide (robustness statistics)
  const refMeans = new Plane(gpu.zeros('sr-ref-means', gw * gh * 16), gw, gh);
  const refVars = new Plane(gpu.zeros('sr-ref-vars', gw * gh * 16), gw, gh);
  gpu.dispatch('sr_stats',
    [{ buffer: refGuide.buf }, { buffer: refMeans.buf }, { buffer: refVars.buf },
     { buffer: packUniforms(['i32', 'i32'], [gw, gh]) }],
    groups(gw, gh));

  // merge-kernel covariance Ω from the reference's structure tensor. The
  // tensor consumes the variance-stabilized guide (GAT per raw sample, then
  // quad average — see sr_guide_gat): the kernel law's noise parameter D has
  // its transition band at λ1 ∈ [~0.1, ~3] in stabilized units, which only
  // discriminates noise (λ1 ≈ 1 post-GAT-first) from structure if the guide's
  // post-GAT noise is σ = 1/2, matching the reference implementation.
  // GAT pass 1 with unit gains — the calibration below measures the actual
  // stabilized noise level and turns it into a per-brightness-bin gain LUT
  const gatGuide = new Plane(gpu.zeros('sr-guide-gat', gw * gh * 16), gw, gh);
  const lutA = gpu.storageFromData('sr-gat-lut-a', new Float32Array(GAT_LUT_BINS).fill(1));
  // per-sample noise model = block²× the guide fit (the guide luma averages
  // guideBlock² independent samples — 4 for a Bayer quad, 9 for an X-Trans
  // guide block)
  const gatUniforms = (lut) => packUniforms(
    ['i32', 'i32', 'i32', 'i32', 'i32', 'i32', ...Array(2).fill('i32'), ...Array(36).fill('i32'), 'f32', 'f32', 'f32', 'i32'],
    [W, H, padX, padY, guideBlock, mosaic, 0, 0, ...Array.from({ length: 36 }, (_, i) => cfa[i % cfa.length] | 0),
     guideBlock * guideBlock * Math.max(alpha, 1e-6), guideBlock * guideBlock * Math.max(beta, 1e-6), white, lut]);
  gpu.dispatch('sr_guide_gat',
    [{ buffer: refPadded.buf }, { buffer: gatGuide.buf }, { buffer: gatUniforms(GAT_LUT_BINS) }, { buffer: lutA }],
    groups(gw, gh));

  // Empirical VST calibration: the fitted σ² = α·μ + β cannot separate noise
  // from real micro-texture (the global least-squares over-estimates in
  // textured areas) and mis-estimates deep shadow (β floors), which pushes
  // λ1 away from its design noise level and either over-smooths or — worse —
  // leaves D = 0 in noise (topo-map contours). The GAT's design target is
  // well-defined though: guide noise σ = 0.5 after stabilization. Measure the
  // actual per-brightness residual on the stabilized guide and derive a gain
  // LUT that equalizes it (rescaling the model by s is numerically I/√s, so
  // the correction is a pure gain — see sgg_gain in kernels.js). Texture only
  // ever inflates the measured residual → gains err toward MORE smoothing,
  // never toward the banding direction.
  const gatBlur = blurRGBA(gpu, gatGuide, 0);
  const check = new Plane(gpu.zeros('sr-gat-check', gw * gh * 16), gw, gh);
  gpu.dispatch('sr_gat_check',
    [{ buffer: refGuide.buf }, { buffer: gatGuide.buf }, { buffer: gatBlur.buf }, { buffer: check.buf },
     { buffer: packUniforms(['i32', 'i32', 'f32'], [gw, gh, white]) }],
    groups(gw, gh));
  gatBlur.buf.destroy();
  const chk = new Float32Array(await gpu.readBack(check.buf, gw * gh * 16));
  check.buf.destroy();
  refGuide.buf.destroy();
  const calib = calibrateGatGains(chk, GAT_LUT_BINS);
  lutA.destroy();
  const lutB = gpu.storageFromData('sr-gat-lut-b', calib.gains);

  // GAT pass 2 with the calibrated gains, then the tensor
  gpu.dispatch('sr_guide_gat',
    [{ buffer: refPadded.buf }, { buffer: gatGuide.buf }, { buffer: gatUniforms(GAT_LUT_BINS) }, { buffer: lutB }],
    groups(gw, gh));
  if (options.debug) debugGat = calib;
  const omega = new Plane(gpu.zeros('sr-omega', gw * gh * 16), gw, gh);
  gpu.dispatch('sr_tensor',
    [{ buffer: gatGuide.buf }, { buffer: omega.buf },
     { buffer: packUniforms(
       ['i32', 'i32', 'f32', 'f32', 'f32', 'f32', 'f32', 'f32', 'f32', 'f32'],
       [gw, gh, kParams.k_detail, kParams.k_denoise, kParams.d_th,
        kParams.d_tr, kParams.k_stretch, kParams.k_shrink, KERNEL_SIGMA_MIN,
        2 / guideBlock]) }],   // gradient units: guide px → Bayer per-2-sensor-px
    groups(gw, gh));
  gatGuide.buf.destroy();
  lutB.destroy();
  if (options.debug) debugOmega = new Float32Array(await gpu.readBack(omega.buf, gw * gh * 16));

  // LK inputs: reference gradients + per-tile Hessian (constant across frames)
  const refGrad = new Plane(gpu.zeros('sr-ref-grad', refL0.w * refL0.h * 16), refL0.w, refL0.h);
  gpu.dispatch('sr_grad',
    [{ buffer: refL0.buf }, { buffer: refGrad.buf },
     { buffer: packUniforms(['i32', 'i32'], [refL0.w, refL0.h]) }],
    groups(refL0.w, refL0.h));
  const hess = new Plane(gpu.zeros('sr-hess', nTilesX * nTilesY * 16), nTilesX, nTilesY);
  gpu.dispatch('sr_hessian',
    [{ buffer: refGrad.buf }, { buffer: hess.buf },
     { buffer: packUniforms(['i32', 'i32', 'i32', 'i32', 'i32'],
       [refL0.w, refL0.h, nTilesX, nTilesY, lkTile]) }],
    groups(nTilesX, nTilesY));

  // reference pyramid only needed when fresh pyramid searches happen below
  const prealigned = options.prealigned ?? null;
  const refPyramid = prealigned ? null : buildPyramid(gpu, refPadded, alignment.downscaleFactorArray, blackMean(frames[0]));

  // ---- output accumulators, strip-tiled to bound memory ----------------------
  const outW = W * zoom, outH = H * zoom;
  // ---- per-frame merge diagnostics (inspector Contribution / Weights / Σ Weights)
  // After each frame's merge dispatches (including the reference), a sr_diag pass
  // box-downsamples BOTH strip accumulators by D and reads them back; successive
  // readbacks are differenced on the CPU into per-frame planes (the accumulators are
  // running sums across frames). The final cumulative den readback is the merged
  // output's total denominator (Σ_frames w). D caps the diagnostic plane width;
  // strip heights snap to multiples of D so no strip ever splits a diagnostic row.
  const diagD = Math.max(1, Math.ceil(outW / (options.diagWidth ?? SR_DIAG_TARGET_W)));
  const diagW = Math.ceil(outW / diagD), diagH = Math.ceil(outH / diagD);
  const diagFrames = [];   // slot order (reference first): {num, den} per-frame planes
  let diagPrevNum = null, diagPrevDen = null; // previous cumulative readbacks
  const collectSrDiag = async () => {
    const numDiag = new Plane(gpu.zeros('sr-diag-num', diagW * diagH * 16), diagW, diagH);
    const denDiag = new Plane(gpu.zeros('sr-diag-den', diagW * diagH * 16), diagW, diagH);
    for (const strip of strips) {
      gpu.dispatch('sr_diag',
        [{ buffer: strip.num.buf }, { buffer: strip.den.buf }, { buffer: numDiag.buf }, { buffer: denDiag.buf },
         { buffer: packUniforms(['i32', 'i32', 'i32', 'i32', 'i32'],
           [diagW, diagD, outW, strip.y1 - strip.y0, strip.y0 / diagD]) }],
        [Math.ceil(diagW / 8), Math.ceil(Math.ceil((strip.y1 - strip.y0) / diagD) / 8), 1]);
    }
    const numRaw = new Float32Array(await gpu.readBack(numDiag.buf, diagW * diagH * 16));
    const denRaw = new Float32Array(await gpu.readBack(denDiag.buf, diagW * diagH * 16));
    numDiag.buf.destroy();
    denDiag.buf.destroy();
    // per-frame planes = this frame's cumulative sums − the previous readback's
    // (the reference frame is the first readback: its planes ARE its contribution)
    const num = diagPrevNum ? new Float32Array(numRaw.length) : numRaw;
    const den = diagPrevDen ? new Float32Array(denRaw.length) : denRaw;
    if (diagPrevNum) {
      for (let i = 0; i < numRaw.length; i++) {
        num[i] = numRaw[i] - diagPrevNum[i];
        den[i] = denRaw[i] - diagPrevDen[i];
      }
    }
    diagFrames.push({ num, den });
    diagPrevNum = numRaw;
    diagPrevDen = denRaw;
  };
  const stripH = Math.max(diagD, Math.floor(Math.max(32, Math.floor(192e6 / (outW * 32))) / diagD) * diagD);
  const strips = [];
  for (let y0 = 0; y0 < outH; y0 += stripH) {
    const y1 = Math.min(outH, y0 + stripH);
    strips.push({
      y0, y1,
      num: new Plane(gpu.zeros(`sr-num-${y0}`, (y1 - y0) * outW * 16), outW, y1 - y0),
      den: new Plane(gpu.zeros(`sr-den-${y0}`, (y1 - y0) * outW * 16), outW, y1 - y0),
    });
  }
  const zeroGrid = new Plane(gpu.zeros('sr-zero-grid', nTilesX * nTilesY * 8), nTilesX, nTilesY);
  const mergeCommon = {
    W, H, padX, padY, outW, zoom, nTilesX, nTilesY, tileSensor, downscale: lkScale,
    guideW: gw, guideH: gh, mosaic, guideBlock, cfa,
    radius: options.gatherRadius ?? GATHER_RADIUS,
    x0: 0, x1: outW,
  };

  // reference frame joins with flow 0 and full confidence (paper: R̂ = 1)
  {
    const tFrame = performance.now();
    for (const strip of strips) {
      srMergeDispatch(gpu, refPadded, zeroGrid, omega, zeroGrid, strip.num, strip.den,
        { ...mergeCommon, isRef: 1 }, strip);
    }
    await device.queue.onSubmittedWorkDone();
    await collectSrDiag();   // slot 0: the reference's own contribution/weights
    onProgress?.({ stage: 'merge-ref', frame: 1, total: nImages, timings: { prepareMs: 0, alignMs: 0, mergeMs: performance.now() - tFrame, totalMs: performance.now() - tFrame } });
  }
  refPadded.buf.destroy();

  // ---- comparison frames: subpixel align (LK), robustness, gather-merge ------
  const flows = [];
  const gridBytes = nTilesX * nTilesY * 8;
  for (let f = 1; f < nImages; f++) {
    const tf0 = performance.now();
    const comp = frames[f];
    const compPadded = await prepareFrame(gpu, comp, padX, padY);
    await device.queue.onSubmittedWorkDone();
    const tPrepared = performance.now();

    // flow grid: inspection reuse (integer texels → float) or fresh pyramid search
    const pre = prealigned ? prealigned[f] : null;
    let grid;
    if (pre) {
      if (pre.w !== nTilesX || pre.h !== nTilesY) {
        throw new Error(`super-resolution: prealigned grid ${pre.w}×${pre.h} does not match the derived tile grid ${nTilesX}×${nTilesY}`);
      }
      // upload the raw Int32Array texels — sr_grid_i32_to_f32 does the conversion.
      // (Converting to Float32Array here would upload float BITS for an i32 binding.)
      const inBuf = gpu.storageFromData(`sr-grid-in-${f}`, pre.texels);
      grid = new Plane(gpu.zeros(`sr-grid-${f}`, gridBytes), nTilesX, nTilesY);
      gpu.dispatch('sr_grid_i32_to_f32', [{ buffer: inBuf }, { buffer: grid.buf },
        { buffer: packUniforms(['u32', 'f32'], [nTilesX * nTilesY, lkRatio]) }],
        [Math.ceil(nTilesX * nTilesY / 64), 1, 1]);
      inBuf.destroy();
    } else {
      const { alignment: grid32 } = alignTextureEx(gpu, refPyramid, compPadded, {
        nLevels: alignment.nLevels, downscaleFactorArray: alignment.downscaleFactorArray,
        tileSizeArray: alignment.tileSizeArray, compBlackMean: blackMean(comp),
        skipWarp: true, // only the alignment grid feeds the SR pipeline (LK refines it)
      });
      grid = new Plane(gpu.zeros(`sr-grid-${f}`, gridBytes), nTilesX, nTilesY);
      gpu.dispatch('sr_grid_i32_to_f32', [{ buffer: grid32.buf }, { buffer: grid.buf },
        { buffer: packUniforms(['u32', 'f32'], [nTilesX * nTilesY, lkRatio]) }],
        [Math.ceil(nTilesX * nTilesY / 64), 1, 1]);
      grid32.buf.destroy();
    }
    const tGrid = performance.now();

    // 3 Lucas-Kanade iterations on the LK planes (guideBlock px) → subpixel flow
    const compL0 = avgPool(gpu, compPadded, lkScale, blackMean(comp));
    let flow = grid;
    let initialTexels = null;
    if (DIAG) initialTexels = new Float32Array(await gpu.readBack(flow.buf, gridBytes));
    for (let it = 0; it < LK_ITERATIONS; it++) {
      const next = new Plane(gpu.zeros(`sr-lk-${f}-${it}`, gridBytes), nTilesX, nTilesY);
      gpu.dispatch('sr_lk',
        [{ buffer: refL0.buf }, { buffer: compL0.buf }, { buffer: refGrad.buf }, { buffer: hess.buf },
         { buffer: flow.buf }, { buffer: next.buf },
         { buffer: packUniforms(['i32', 'i32', 'i32', 'i32', 'i32', 'f32'],
           [refL0.w, refL0.h, nTilesX, nTilesY, lkTile, lkRatio]) }],
        groups(nTilesX, nTilesY));
      flow.buf.destroy(); // safe after submit — keep only the latest ping alive
      flow = next;
    }
    compL0.buf.destroy();
    await device.queue.onSubmittedWorkDone();
    const tLk = performance.now();

    // motion prior (eq. 7-8) from the refined flow
    const sMap = new Plane(gpu.zeros(`sr-s-${f}`, nTilesX * nTilesY * 8), nTilesX, nTilesY);
    gpu.dispatch('sr_motion_s',
      [{ buffer: flow.buf }, { buffer: sMap.buf },
       { buffer: packUniforms(['i32', 'i32', 'f32', 'f32', 'f32'],
         [nTilesX, nTilesY, ROBUSTNESS.m_th / lkScale, ROBUSTNESS.s_static, ROBUSTNESS.s_motion]) }],
      groups(nTilesX, nTilesY));

    // comp guide → local means → monochrome robustness → 5×5 erosion
    const compGuide = new Plane(gpu.zeros(`sr-guide-${f}`, gw * gh * 16), gw, gh);
    gpu.dispatch('sr_guide',
      [{ buffer: compPadded.buf }, { buffer: compGuide.buf }, { buffer: guideUniforms() }],
      groups(gw, gh));
    const compMeans = new Plane(gpu.zeros(`sr-means-${f}`, gw * gh * 16), gw, gh);
    const compVars = new Plane(gpu.zeros(`sr-vars-${f}`, gw * gh * 16), gw, gh);
    gpu.dispatch('sr_stats',
      [{ buffer: compGuide.buf }, { buffer: compMeans.buf }, { buffer: compVars.buf },
       { buffer: packUniforms(['i32', 'i32'], [gw, gh]) }],
      groups(gw, gh));
    compGuide.buf.destroy();
    compVars.buf.destroy();
    const rob = new Plane(gpu.zeros(`sr-rob-${f}`, gw * gh * 16), gw, gh);
    gpu.dispatch('sr_robust',
      [{ buffer: refMeans.buf }, { buffer: refVars.buf }, { buffer: compMeans.buf },
       { buffer: flow.buf }, { buffer: sMap.buf }, { buffer: rob.buf },
       { buffer: packUniforms(['i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'f32', 'f32', 'f32', 'f32', 'i32', 'i32'],
         [gw, gh, nTilesX, nTilesY, tileSensor, lkScale, guideBlock, alpha, beta, white, ROBUSTNESS.t, padX, padY]) }],
      groups(gw, gh));
    compMeans.buf.destroy();
    sMap.buf.destroy();
    const robEroded = new Plane(gpu.zeros(`sr-robE-${f}`, gw * gh * 16), gw, gh);
    gpu.dispatch('sr_erode',
      [{ buffer: rob.buf }, { buffer: robEroded.buf },
       { buffer: packUniforms(['i32', 'i32'], [gw, gh]) }],
      groups(gw, gh));
    rob.buf.destroy();
    await device.queue.onSubmittedWorkDone();
    const tRob = performance.now();

    // gather-merge into the strip accumulators
    for (const strip of strips) {
      srMergeDispatch(gpu, compPadded, flow, omega, robEroded, strip.num, strip.den,
        { ...mergeCommon, isRef: 0 }, strip);
    }
    // snapshot this frame's merge accumulators (before the next frame adds to them)
    await collectSrDiag();
    // retain the final flow grid (small) for diagnostics/tests before freeing
    const texels = new Float32Array(await gpu.readBack(flow.buf, gridBytes));
    flows.push({ texels, w: nTilesX, h: nTilesY, initial: initialTexels });
    if (options.debug) flows[f - 1].rob = new Float32Array(await gpu.readBack(robEroded.buf, gw * gh * 16));
    flow.buf.destroy();
    compPadded.buf.destroy();
    robEroded.buf.destroy();
    await device.queue.onSubmittedWorkDone();

    const timings = {
      frame: f,
      prepareMs: tPrepared - tf0,
      alignMs: tLk - tGrid,   // LK refinement (grid conversion included)
      searchMs: tGrid - tPrepared, // upload / pyramid search feeding LK
      mergeMs: performance.now() - tRob,
      totalMs: performance.now() - tf0,
    };
    onProgress?.({ stage: 'superres', frame: f, total: nImages, timings });
  }

  // ---- finalize: normalize per channel → 16-bit RGB --------------------------
  const tFinalize = performance.now();
  const pixels = new Uint16Array(outW * outH * 3);
  for (const strip of strips) {
    const out = new Plane(gpu.zeros(`sr-out-${strip.y0}`, (strip.y1 - strip.y0) * outW * 12), outW, strip.y1 - strip.y0);
    gpu.dispatch('sr_finalize',
      [{ buffer: strip.num.buf }, { buffer: strip.den.buf }, { buffer: out.buf },
       { buffer: packUniforms(['i32', 'i32', 'i32', 'f32'], [outW, strip.y0, strip.y1, white]) }],
      groups(outW, strip.y1 - strip.y0));
    const raw = await gpu.readBack(out.buf, (strip.y1 - strip.y0) * outW * 12);
    out.buf.destroy();
    const u32 = new Uint32Array(raw);
    const base = strip.y0 * outW * 3;
    pixels.set(u32.subarray(0, (strip.y1 - strip.y0) * outW * 3).map((v) => v & 0xffff), base);
    strip.num.buf.destroy();
    strip.den.buf.destroy();
  }
  zeroGrid.buf.destroy();
  refMeans.buf.destroy();
  refVars.buf.destroy();
  refGrad.buf.destroy();
  hess.buf.destroy();
  omega.buf.destroy();
  if (refPyramid) for (const p of refPyramid) p.buf.destroy();

  const tEnd = performance.now();
  // shared display whites for the diagnostic views (one scale per view kind — frames
  // must stay comparable); totalDen = the last cumulative den readback = Σ_frames w
  const srDiagnostics = diagFrames.length
    ? {
        w: diagW, h: diagH, D: diagD, outW, outH, zoom,
        frames: diagFrames,
        totalDen: diagPrevDen,
        white: {
          contribution: srDiagWhite(diagFrames.map((f) => f.num)),
          weights: srDiagWhite(diagFrames.map((f) => f.den)),
          sumWeights: srDiagWhite([diagPrevDen]),
        },
        // the refined LK grids the merge consumed (per comparison frame, slot =
        // frameIndex − 1) — the full-resolution diagnostics recompute reuses them so
        // its accumulators match the merge's exactly
        flows: flows.map(({ texels, w, h }) => ({ texels, w, h })),
      }
    : undefined;
  return {
    width: outW,
    height: outH,
    pixels,                       // interleaved RGB16, linear raw units
    timings: {
      prepareMs: 0,
      alignMs: tFinalize - t0,
      finalizeMs: tEnd - tFinalize,
      totalMs: tEnd - t0,
      frames: [],
    },
    zoom,
    noise: { alpha, beta, snr },
    kernelParams: kParams,
    robustness: ROBUSTNESS,
    flows,
    srDiagnostics,
    debug: options.debug ? { omega: debugOmega, gat: debugGat, guideW: gw, guideH: gh, padX, padY, tileSize: tileSensor, nTilesX, nTilesY } : undefined,
  };
}
