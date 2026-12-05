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
// The guide is one texel per CFA cell (per-color means of the cell's samples),
// the merge gather looks each site's color up in the mosaic² CFA table, and the
// alignment pyramid base is the frame divided by the mosaic width (the same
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
//          flows: [Float32Array per comparison frame] } — output is LINEAR
//          RGB in raw units (black pedestal retained), NOT a Bayer mosaic.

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
export const ROBUSTNESS = { t: 0.12, s_static: 12, s_motion: 2, m_th: 0.8 }; // level-0 px units
// SNR-dependent kernel tuning (lerp over SNR ∈ [6, 30] dB — supplemental
// material values as published by the numba reference implementation)
const lerpSNR = (snr, lo, hi) => lo + (hi - lo) * Math.min(1, Math.max(0, (snr - 6) / 24));

// Kernel-law base widths for a given SNR estimate (§7.2 tuning, linear in
// [6,30] dB), scaled by `kernelScale`. Both k_detail and k_denoise scale — the
// noise-reduction control must shrink the wide denoise branch too, or lowering
// NR would leave flat areas blurred while only edges sharpen.
function srKernelParams(snr, kernelScale = 1) {
  return {
    k_detail: kernelScale * lerpSNR(snr, 0.33, 0.25),
    k_denoise: kernelScale * lerpSNR(snr, 5.0, 3.0),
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

// ---- thin GPU-stage wrappers ------------------------------------------------

function blurRGBA(gpu, plane, direction) {
  const out = new Plane(gpu.zeros(`sr-blur${direction}`, plane.w * plane.h * 16), plane.w, plane.h);
  gpu.dispatch('blur_rgba',
    [{ buffer: plane.buf }, { buffer: out.buf },
     { buffer: packUniforms(['i32', 'i32', 'i32'], [plane.w, plane.h, direction]) }],
    groups(plane.w, plane.h));
  return out;
}

function mergeDispatch(gpu, plane, grid, omega, rob, num, den, p, strip) {
  gpu.dispatch('sr_merge',
    [{ buffer: plane.buf }, { buffer: grid.buf }, { buffer: omega.buf }, { buffer: rob.buf },
     { buffer: num.buf }, { buffer: den.buf },
     { buffer: packUniforms(
       [...Array(16).fill('i32'), ...Array(36).fill('i32'), 'i32'],
       [p.W, p.H, p.padX, p.padY, p.outW, strip.y0, strip.y1, p.zoom,
        p.nTilesX, p.nTilesY, p.tileSensor, p.downscale, p.guideW, p.guideH, p.isRef,
        p.mosaic, ...Array.from({ length: 36 }, (_, i) => p.cfa[i % p.cfa.length] | 0),
        p.radius]) }],
    groups(p.outW, strip.y1 - strip.y0));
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

  // CFA repeat-cell width: 2 (Bayer) or 6 (X-Trans) — scales the pyramid base,
  // the guide cell and the merge gather's color lookup (same convention as the
  // spatial pipeline / LK-Reloaded).
  const mosaic = frames[0].mosaic ?? 2;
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

  const blackMean = (f) => Math.max(0, f.blackLevel.reduce((a, b) => a + b, 0) / f.blackLevel.length);
  const white = frames[0].whiteLevel > 0 ? frames[0].whiteLevel : 65535;

  let debugOmega = null; // options.debug: Ω readback for diagnostics
  let debugGat = null;   // options.debug: GAT calibration (gains + pre-cal σ per bin)

  // ---- reference frame: padded plane, level-0 pyramid base, guide, stats ----
  onProgress?.({ stage: 'prepare', frame: 0, total: nImages });
  const refPadded = await prepareFrame(gpu, frames[0], padX, padY);
  const refL0 = avgPool(gpu, refPadded, downscale, blackMean(frames[0]));

  // guide image + local stats of the reference — one texel per CFA cell
  const gw = Math.floor(W / mosaic), gh = Math.floor(H / mosaic);
  const refGuide = new Plane(gpu.zeros('sr-guide-ref', gw * gh * 16), gw, gh);
  const guideUniforms = () => packUniforms(
    ['i32', 'i32', 'i32', 'i32', 'i32', ...Array(36).fill('i32')],
    [W, H, padX, padY, mosaic, ...Array.from({ length: 36 }, (_, i) => cfa[i % cfa.length] | 0)]);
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
  const LUT_BINS = 128;
  const lutA = gpu.storageFromData('sr-gat-lut-a', new Float32Array(LUT_BINS).fill(1));
  // per-sample noise model = block²× the guide fit (the guide luma averages
  // mosaic² independent samples — 4 for a Bayer quad, 36 for an X-Trans cell)
  const gatUniforms = (lut) => packUniforms(
    ['i32', 'i32', 'i32', 'i32', 'i32', ...Array(36).fill('i32'), 'f32', 'f32', 'f32', 'i32'],
    [W, H, padX, padY, mosaic, ...Array.from({ length: 36 }, (_, i) => cfa[i % cfa.length] | 0),
     mosaic * mosaic * Math.max(alpha, 1e-6), mosaic * mosaic * Math.max(beta, 1e-6), white, lut]);
  gpu.dispatch('sr_guide_gat',
    [{ buffer: refPadded.buf }, { buffer: gatGuide.buf }, { buffer: gatUniforms(LUT_BINS) }, { buffer: lutA }],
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
  const calib = calibrateGatGains(chk, LUT_BINS);
  lutA.destroy();
  const lutB = gpu.storageFromData('sr-gat-lut-b', calib.gains);

  // GAT pass 2 with the calibrated gains, then the tensor
  gpu.dispatch('sr_guide_gat',
    [{ buffer: refPadded.buf }, { buffer: gatGuide.buf }, { buffer: gatUniforms(LUT_BINS) }, { buffer: lutB }],
    groups(gw, gh));
  if (options.debug) debugGat = calib;
  const omega = new Plane(gpu.zeros('sr-omega', gw * gh * 16), gw, gh);
  gpu.dispatch('sr_tensor',
    [{ buffer: gatGuide.buf }, { buffer: omega.buf },
     { buffer: packUniforms(
       ['i32', 'i32', 'f32', 'f32', 'f32', 'f32', 'f32', 'f32', 'f32', 'f32'],
       [gw, gh, kParams.k_detail, kParams.k_denoise, kParams.d_th,
        kParams.d_tr, kParams.k_stretch, kParams.k_shrink, KERNEL_SIGMA_MIN,
        2 / mosaic]) }],   // gradient units: guide px → Bayer per-2-sensor-px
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
       [refL0.w, refL0.h, nTilesX, nTilesY, alignment.tileSizeArray[0]]) }],
    groups(nTilesX, nTilesY));

  // reference pyramid only needed when fresh pyramid searches happen below
  const prealigned = options.prealigned ?? null;
  const refPyramid = prealigned ? null : buildPyramid(gpu, refPadded, alignment.downscaleFactorArray, blackMean(frames[0]));

  // ---- output accumulators, strip-tiled to bound memory ----------------------
  const outW = W * zoom, outH = H * zoom;
  const stripH = Math.max(32, Math.floor(192e6 / (outW * 32)));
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
    W, H, padX, padY, outW, zoom, nTilesX, nTilesY, tileSensor, downscale,
    guideW: gw, guideH: gh, mosaic, cfa,
    radius: options.gatherRadius ?? GATHER_RADIUS,
  };

  // reference frame joins with flow 0 and full confidence (paper: R̂ = 1)
  {
    const tFrame = performance.now();
    for (const strip of strips) {
      mergeDispatch(gpu, refPadded, zeroGrid, omega, zeroGrid, strip.num, strip.den,
        { ...mergeCommon, isRef: 1 }, strip);
    }
    await device.queue.onSubmittedWorkDone();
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
        { buffer: packUniforms(['u32'], [nTilesX * nTilesY]) }],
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
        { buffer: packUniforms(['u32'], [nTilesX * nTilesY]) }],
        [Math.ceil(nTilesX * nTilesY / 64), 1, 1]);
      grid32.buf.destroy();
    }
    const tGrid = performance.now();

    // 3 Lucas-Kanade iterations on the level-0 planes → subpixel flow
    const compL0 = avgPool(gpu, compPadded, alignment.downscaleFactorArray[0], blackMean(comp));
    let flow = grid;
    let initialTexels = null;
    if (DIAG) initialTexels = new Float32Array(await gpu.readBack(flow.buf, gridBytes));
    for (let it = 0; it < LK_ITERATIONS; it++) {
      const next = new Plane(gpu.zeros(`sr-lk-${f}-${it}`, gridBytes), nTilesX, nTilesY);
      gpu.dispatch('sr_lk',
        [{ buffer: refL0.buf }, { buffer: compL0.buf }, { buffer: refGrad.buf }, { buffer: hess.buf },
         { buffer: flow.buf }, { buffer: next.buf },
         { buffer: packUniforms(['i32', 'i32', 'i32', 'i32', 'i32'],
           [refL0.w, refL0.h, nTilesX, nTilesY, alignment.tileSizeArray[0]]) }],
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
         [nTilesX, nTilesY, ROBUSTNESS.m_th, ROBUSTNESS.s_static, ROBUSTNESS.s_motion]) }],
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
       { buffer: packUniforms(['i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'f32', 'f32', 'f32', 'f32'],
         [gw, gh, nTilesX, nTilesY, tileSensor, downscale, mosaic, alpha, beta, white, ROBUSTNESS.t]) }],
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
      mergeDispatch(gpu, compPadded, flow, omega, robEroded, strip.num, strip.den,
        { ...mergeCommon, isRef: 0 }, strip);
    }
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
    debug: options.debug ? { omega: debugOmega, gat: debugGat, guideW: gw, guideH: gh, padX, padY, tileSize: tileSensor, nTilesX, nTilesY } : undefined,
  };
}
