// WebGPU port of the merge half of "Handheld Multi-Frame Super-Resolution"
// (Wronski et al., ACM TOG 38(4), SIGGRAPH 2019) — the algorithm behind
// Google's Super-Res Zoom / Night Sight merge. Produces a full RGB image
// straight from a burst of raw Bayer frames (no demosaic step), optionally on
// an upscaled target grid (any zoom in [1, 3] — 1× / 1.4× / 1.5× / 2× / 3× …).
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
//            zoom: any finite value in [1, 3] (clamped), prealigned?: [{texels, w, h}|null] } — prealigned
//            integer grids from an inspection session (entry 0 = ref = null).
//            Tuning/experiment knobs: gatherRadius (1 = paper's 3×3 Bayer
//            gather; 2 = 5×5 as in the CUDA reference), kernelScale (multiplies
//            both kernel widths, overriding noiseReduction), debug (Ω and mask
//            readbacks), srDisableJacobian (pin the
//            gather's Jacobian area factor to 1 instead of
//            clamp(det(I+∇flow), SR_AREA_MIN, SR_AREA_MAX)), srHfMerge
//            (gather the same-colour high-frequency planes instead of raw —
//            srHfBlur = blur radius in sensor px with sigma = radius/2,
//            srHfWhen = 'before' (blur in frame coords) | 'after' (blur in
//            warped/reference coords via the local Jacobian); sr_finalize
//            encodes the signed HF signal around a white/2 pedestal at
//            SR_HF_FINALIZE_GAIN× so it survives clamping + the DNG writer's
//            black subtraction instead of landing as pure black).
//
// returns { width: round(W·zoom), height: round(H·zoom), pixels: Uint16Array (interleaved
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
  deriveAlignmentSetup, alignmentGridGeometry,
} from './pipeline.js';
import { srGuideBlock, frameCfa } from './burst/setup.js';
import { buildLKGradHess, intGridPlaneToFloatFlow, texelsToFloatFlow, refineFlowLK, blendFlowPlaneTowardSeed } from './burst/align.js';
import {
  SR_ROBUSTNESS, GAT_LUT_BINS, calibrateGatGains, srGuidePlane, fitSrNoiseModel,
  buildSrRefStats, buildSrKernelCovariance, computeSrTrust, srRobustTFromNR,
  uploadRobustnessPlanes, applyRobustnessBlendVec4,
} from './burst/trust.js';

export { srGuideBlock, calibrateGatGains };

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
// GAT_LUT_BINS is defined in src/burst/trust.js (phase 3) and imported above.
export { GAT_LUT_BINS };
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
export const ROBUSTNESS = SR_ROBUSTNESS; // defined in src/burst/trust.js (m_th in sensor px)

// srGuideBlock lives in src/burst/setup.js (phase 1) and is re-exported above.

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

// calibrateGatGains lives in src/burst/trust.js (phase 3), re-exported above.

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

// Output-grid zoom: any finite factor in [1, 3] (the kernel evaluates the
// reconstruction at (o+0.5)/zoom − 0.5, so fractional factors are native, not
// a resample). Non-finite/missing → 1.
export function srZoomOf(options) {
  const z = Number(options?.zoom ?? 1);
  return Number.isFinite(z) ? Math.max(1, Math.min(3, z)) : 1;
}

// ---- thin GPU-stage wrappers ------------------------------------------------
// blurRGBA lives in src/burst/trust.js (phase 3).

// The gather-merge dispatch (kernel sr_merge). `p.x0`/`p.x1` bound the output-pixel
// window written into num/den (buffers of (strip.y1−strip.y0)×(p.x1−p.x0) texels):
// the merge itself passes the full width, the inspector's per-pixel diagnostics
// recompute passes the visible band. Exported for the diagnostics path in inspect.js.
export function srMergeDispatch(gpu, plane, grid, omega, rob, num, den, p, strip) {
  gpu.dispatch('sr_merge',
    [{ buffer: plane.buf }, { buffer: grid.buf }, { buffer: omega.buf }, { buffer: rob.buf },
     { buffer: num.buf }, { buffer: den.buf },
     { buffer: packUniforms(
       [...Array(7).fill('i32'), 'f32', ...Array(9).fill('i32'), ...Array(3).fill('i32'), ...Array(36).fill('i32'), 'i32', 'i32', 'i32', 'f32', 'f32', 'f32', ...Array(2).fill('i32')],
       [p.W, p.H, p.padX, p.padY, p.outW, strip.y0, strip.y1, p.zoom,
        p.nTilesX, p.nTilesY, p.tileSensor, p.downscale, p.guideW, p.guideH, p.isRef,
        p.mosaic, p.guideBlock ?? p.mosaic, 0, 0, 0, ...Array.from({ length: 36 }, (_, i) => p.cfa[i % p.cfa.length] | 0),
        p.radius, p.x0, p.x1, p.areaMin ?? SR_AREA_MIN, p.areaMax ?? SR_AREA_MAX, p.yPhase ?? 0, 0, 0]) }],
    groups(p.x1 - p.x0, strip.y1 - strip.y0));
}

/**
 * Same-colour high-frequency plane of a padded frame (sr_hf_plane): every
 * photosite minus the Gaussian-weighted average of its same-colour
 * neighbours (radius/sigma in sensor px). `when` = 'before' measures
 * neighbour offsets in this frame's coordinates; 'after' measures them in
 * warped (reference) space through the local Jacobian of `flow` (the
 * reference frame's zero grid makes the two identical there). Returns an
 * owned plane with the input's padded layout — sr_merge gathers it exactly
 * like a raw plane. Exported for the inspector's diagnostics recompute.
 */
export function srHfPlane(gpu, plane, flow, { W, H, padX, padY, mosaic, cfa, nTilesX, nTilesY, tileSensor, guideBlock, radius, sigma, when, lf = false }) {
  const out = new Plane(gpu.zeros('sr-hf', plane.w * plane.h * 4), plane.w, plane.h);
  gpu.dispatch('sr_hf_plane',
    [{ buffer: plane.buf }, { buffer: flow.buf }, { buffer: out.buf },
     { buffer: packUniforms(
       [...Array(12).fill('i32'), 'f32', ...Array(3).fill('i32'), ...Array(36).fill('i32')],
       [W, H, padX, padY, mosaic, nTilesX, nTilesY, tileSensor, guideBlock,
        Math.max(1, Math.round(radius)), when === 'after' ? 1 : 0, lf ? 1 : 0, sigma,
        0, 0, 0, ...Array.from({ length: 36 }, (_, i) => cfa[i % cfa.length] | 0)]) }],
    groups(W, H));
  return out;
}

// HF finalize encoding (sr_finalize): output = clamp(white/2 + GAIN*hf).
// The pedestal keeps the signed HF signal representable in u16 and alive
// through the linear DNG writer's uniform-black subtraction (which would
// otherwise subtract highlights' pedestal and wipe small HF positives to
// exactly 0 — observed as an all-black hf-only DNG). The gain makes typical
// photosite-scale HF (tens of counts) visible against the pedestal.
export const SR_HF_FINALIZE_GAIN = 4;

/**
 * Multi-box HF/LF plane (srHfKernel='box', before-warp timing): three
 * separable same-colour box passes (sr_hf_box, ping-ponged) compose a
 * Gaussian-approximating kernel with variance matched to `sigma` at
 * O(b) taps/pass instead of the direct Gaussian's (2·radius+1)² — the
 * affordable path at large radii (e.g. sigma 16 for the r32 setting, where
 * direct taps explode). Masking by colour on every pass keeps colours
 * separate without materializing demosaiced planes (LF is only ever
 * sampled at photosites of its own colour). Returns
 * the HF plane (input − blurred, via sr_highpass) or, with lf=true, the
 * blurred (LF) plane itself. Caller owns the returned plane.
 */
export function srHfBoxPlane(gpu, plane, { W, H, padX, padY, mosaic, cfa, sigma, lf = false }) {
  // Variance-match in sublattice steps: same-colour sites along an axis are
  // `mosaic` px apart (Bayer), so one box pass over k steps has variance
  // mosaic²·((2k+1)²−1)/12; three passes give sigma². (At the minimum
  // k=1 the achieved sigma overshoots small targets — inherent quantization.)
  const stepK = Math.max(1, Math.round((Math.sqrt(4 * (sigma / mosaic) ** 2 + 1) - 1) / 2));
  const b = stepK * mosaic;
  let scratchA = new Plane(gpu.zeros('sr-hf-box-a', plane.w * plane.h * 4), plane.w, plane.h);
  let scratchB = new Plane(gpu.zeros('sr-hf-box-b', plane.w * plane.h * 4), plane.w, plane.h);
  const pass = (src, dst, axis) => gpu.dispatch('sr_hf_box',
    [{ buffer: src.buf }, { buffer: dst.buf },
     { buffer: packUniforms(
       [...Array(7).fill('i32'), 'i32', ...Array(36).fill('i32')],
       [W, H, padX, padY, mosaic, axis, b, 0,
        ...Array.from({ length: 36 }, (_, i) => cfa[i % cfa.length] | 0)]) }],
    groups(W, H));
  // fixed ping-pong: each iteration blur cur -> scratchA (horizontal) ->
  // scratchB (vertical); scratchB then holds this iteration's LF estimate
  // and is the source of the next
  let cur = plane;
  for (let k = 0; k < 3; k++) {
    pass(cur, scratchA, 0);
    pass(scratchA, scratchB, 1);
    cur = scratchB;
  }
  if (lf) {
    scratchA.buf.destroy();
    return cur;
  }
  const out = new Plane(gpu.zeros('sr-hf-box-out', plane.w * plane.h * 4), plane.w, plane.h);
  gpu.dispatch('sr_highpass',
    [{ buffer: plane.buf }, { buffer: cur.buf }, { buffer: out.buf },
     { buffer: packUniforms(['i32', 'i32'], [plane.w, plane.h]) }],
    groups(plane.w, plane.h));
  cur.buf.destroy();
  scratchA.buf.destroy();
  return out;
}

/** Effective HF-merge settings for a merge entry point (shared parsing). */
export function srHfParamsOf(options) {
  const radius = Math.min(32, Math.max(1, Math.round(Number(options?.srHfBlur ?? 4)) || 4));
  return {
    enabled: !!options?.srHfMerge,
    radius,
    sigma: radius / 2,
    when: options?.srHfWhen === 'after' ? 'after' : 'before',
    // 'box' = 3-pass separable same-colour box approximation (before-warp
    // timing only; after-warp falls back to the direct Gaussian kernel)
    kernel: options?.srHfKernel === 'box' ? 'box' : 'gaussian',
    // full-spectrum recombination: add the reference's blurred (LF) plane
    // back in sr_finalize (pedestal encoding only when this is off)
    recombine: !!options?.srHfRecombine,
  };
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
  const refGuide = srGuidePlane(gpu, refPadded,
    { W, H, padX, padY, guideBlock, mosaic, cfa }, 'sr-dg-guide');

  // noise-model fit (alpha, beta) over the guide's high-frequency residual
  const { alpha, beta } = await fitSrNoiseModel(gpu, refGuide, white);

  // robustness statistics of the reference guide
  const { refMeans, refVars } = buildSrRefStats(gpu, refGuide);

  // GAT x2 with empirical gain calibration + kernel covariance Omega
  const { omega } = await buildSrKernelCovariance(gpu, refPadded, refGuide,
    { W, H, padX, padY, gw, gh, guideBlock, mosaic, cfa, alpha, beta, white, kernelParams, sigmaMin: KERNEL_SIGMA_MIN });
  refGuide.buf.destroy();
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
  const zoom = srZoomOf(options);
  // Streaming entry (memory-constrained devices): opts.frameLoader decodes
  // frames on demand per band; see alignMergeSuperresStriped below.
  if (options.frameLoader && !options._stripInner) {
    return alignMergeSuperresStriped(gpu, frames, options.frameLoader, options, onProgress);
  }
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
  const refGuide = srGuidePlane(gpu, refPadded,
    { W, H, padX, padY, guideBlock, mosaic, cfa }, 'sr-guide-ref');

  // noise-model fit: guide vs blurred guide → per-pixel moments → least squares
  const { alpha, beta, meanMu, meanMu2 } = await fitSrNoiseModel(gpu, refGuide, white);
  // SNR estimate from the fit (mean signal² / modeled variance), clipped to
  // the tuning range — the only input of the SR parameter selection (§7.2)
  const varAtMean = alpha * meanMu + beta;
  const snr = Math.min(30, Math.max(6, 10 * Math.log10(Math.max(meanMu2 / Math.max(varAtMean, 1e-12), 1e-12))));
  const kParams = srKernelParams(snr, options.kernelScale ?? superresNoiseScale(options.noiseReduction));

  // 3×3 local means/variances of the reference guide (robustness statistics)
  const { refMeans, refVars } = buildSrRefStats(gpu, refGuide);

  // merge-kernel covariance Ω from the reference's structure tensor. The
  // tensor consumes the variance-stabilized guide (GAT per raw sample, then
  // quad average — see sr_guide_gat in burst/trust.js): the kernel law's
  // noise parameter D has its transition band at λ1 ∈ [~0.1, ~3] in
  // stabilized units, which only discriminates noise (λ1 ≈ 1 post-GAT-first)
  // from structure if the guide's post-GAT noise is σ = 1/2, matching the
  // reference implementation. The chain also carries the empirical VST
  // calibration (see calibrateGatGains in burst/trust.js).
  const { omega, calib } = await buildSrKernelCovariance(gpu, refPadded, refGuide,
    { W, H, padX, padY, gw, gh, guideBlock, mosaic, cfa, alpha, beta, white, kernelParams: kParams, sigmaMin: KERNEL_SIGMA_MIN });
  refGuide.buf.destroy();
  if (options.debug) debugGat = calib;
  if (options.debug) debugOmega = new Float32Array(await gpu.readBack(omega.buf, gw * gh * 16));

  // SR trust reference state (shared object consumed by computeSrTrust)
  const srTrustRef = {
    refMeans, refVars, alpha, beta, white, gw, gh, nTilesX, nTilesY,
    tileSensor, guideBlock, padX, padY,
    // NR now drives the robust threshold (inverse-tolerable direction, see
    // srRobustTFromNR); kernel widths come from options.kernelScale (UI
    // SR-kernel-size select), not NR.
    t: srRobustTFromNR(options.noiseReduction),
  };

  // LK inputs: reference gradients + per-tile Hessian (constant across frames)
  const { refGrad, hess, refL0: lkRefPlane } = buildLKGradHess(gpu, refL0, { nTilesX, nTilesY, lkTile, highPassAlign: !!options.srHighPassAlign });

  // reference pyramid only needed when fresh pyramid searches happen below
  const prealigned = options.prealigned ?? null;
  const refPyramid = prealigned ? null : buildPyramid(gpu, refPadded, alignment.downscaleFactorArray, blackMean(frames[0]));

  // ---- output accumulators, strip-tiled to bound memory ----------------------
  // _bandOutH: striped streaming renders a band as a slice of the global
  // output lattice (see alignMergeSuperresStriped) — its row count is the
  // global rows spanned by the band, which can differ by one from
  // round(bandH·zoom) at fractional zooms.
  const outW = Math.round(W * zoom), outH = options._bandOutH ?? Math.round(H * zoom);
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
  const stripBudget = options._stripInner ? 96e6 : 192e6; // strip-inner: one strip's accumulators at a time — keep them small
  const stripH = Math.max(diagD, Math.floor(Math.max(32, Math.floor(stripBudget / (outW * 32))) / diagD) * diagD);
  const strips = [];
  const stripRanges = []; // strip-inner (streaming) mode: ranges only — accumulators are allocated one strip at a time in the finalize phase
  for (let y0 = 0; y0 < outH; y0 += stripH) {
    const y1 = Math.min(outH, y0 + stripH);
    if (options._stripInner) {
      stripRanges.push({ y0, y1 });
    } else {
      strips.push({
        y0, y1,
        num: new Plane(gpu.zeros(`sr-num-${y0}`, (y1 - y0) * outW * 16), outW, y1 - y0),
        den: new Plane(gpu.zeros(`sr-den-${y0}`, (y1 - y0) * outW * 16), outW, y1 - y0),
      });
    }
  }
  const zeroGrid = new Plane(gpu.zeros('sr-zero-grid', nTilesX * nTilesY * 8), nTilesX, nTilesY);
  const mergeCommon = {
    W, H, padX, padY, outW, zoom, nTilesX, nTilesY, tileSensor, downscale: lkScale,
    guideW: gw, guideH: gh, mosaic, guideBlock, cfa,
    radius: options.gatherRadius ?? GATHER_RADIUS,
    x0: 0, x1: outW,
    yPhase: options._yPhase ?? 0, // striped bands only (sensor px)
    // Jacobian (local input-area) factor bounds: disabling pins both to 1,
    // so sr_merge's clamp(det, 1, 1) ≡ 1 — compressed/folded tiles keep full
    // gather weight instead of being downweighted (see SR_AREA_* above).
    areaMin: options.srDisableJacobian ? 1 : SR_AREA_MIN,
    areaMax: options.srDisableJacobian ? 1 : SR_AREA_MAX,
  };
  // HF-only merge: same-colour high-frequency planes gathered instead of raw
  // (null when disabled). Robustness/guide stay on the raw frames either way.
  const hf = srHfParamsOf(options);
  const makeHfPlane = (padded, flowPlane, lfOnly = false) => {
    if (!hf.enabled) return null;
    const base = { W, H, padX, padY, mosaic, cfa, nTilesX, nTilesY, tileSensor, guideBlock, radius: hf.radius, sigma: hf.sigma, when: hf.when, lf: lfOnly };
    return (hf.kernel === 'box' && hf.when === 'before')
      ? srHfBoxPlane(gpu, padded, base)
      : srHfPlane(gpu, padded, flowPlane, base);
  };
  const hfRefPlane = makeHfPlane(refPadded, zeroGrid);
  // Recombined HF merges add the reference's blurred (LF) plane back in
  // sr_finalize and skip the pedestal encoding (gain 1 / offset 0 there);
  // HF-only merges keep the pedestal encoding so signed detail survives.
  const lfRefPlane = (hf.enabled && hf.recombine) ? makeHfPlane(refPadded, zeroGrid, true) : null;
  const finGain = hf.enabled && !hf.recombine ? SR_HF_FINALIZE_GAIN : 1;
  const finOffset = hf.enabled && !hf.recombine ? white * 0.5 : 0;
  const dispatchFinalize = (numP, denP, outP, y0, y1) => gpu.dispatch('sr_finalize',
    [{ buffer: numP.buf }, { buffer: denP.buf }, { buffer: outP.buf },
     { buffer: packUniforms(
       ['i32', 'i32', 'i32', 'f32', 'f32', 'f32', 'i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'f32', 'f32', ...Array(2).fill('i32'), ...Array(36).fill('i32')],
       [outW, y0, y1, white, finGain, finOffset,
        lfRefPlane ? 1 : 0, mosaic, W, H, padX, padY, zoom, mergeCommon.yPhase,
        0, 0, ...Array.from({ length: 36 }, (_, i) => cfa[i % cfa.length] | 0)]) },
     { buffer: lfRefPlane ? lfRefPlane.buf : (gpu._srLfDummyBuf ??= gpu.zeros('sr-lf-dummy', 16)) }],
    groups(outW, y1 - y0));

  // reference frame joins with flow 0 and full confidence (paper: R̂ = 1)
  {
    const tFrame = performance.now();
    for (const strip of strips) {
      srMergeDispatch(gpu, hfRefPlane ?? refPadded, zeroGrid, omega, zeroGrid, strip.num, strip.den,
        { ...mergeCommon, isRef: 1 }, strip);
    }
    await device.queue.onSubmittedWorkDone();
    if (!options._stripInner) await collectSrDiag();   // slot 0: the reference's own contribution/weights
    onProgress?.({ stage: 'merge-ref', frame: 1, total: nImages, timings: { prepareMs: 0, alignMs: 0, mergeMs: performance.now() - tFrame, totalMs: performance.now() - tFrame } });
  }
  if (!options._stripInner) { refPadded.buf.destroy(); hfRefPlane?.buf.destroy(); } // strip-inner: kept for the strip-major gather phase below

  // ---- comparison frames: subpixel align (LK), robustness, gather-merge ------
  const flows = [];
  const streamRobByFrame = new Map(); // strip-inner: per-frame robustness texels stashed for the strip-major gather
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
      grid = texelsToFloatFlow(gpu, pre.texels, nTilesX, nTilesY, lkRatio, `sr-grid-${f}`);
    } else {
      const { alignment: grid32 } = alignTextureEx(gpu, refPyramid, compPadded, {
        nLevels: alignment.nLevels, downscaleFactorArray: alignment.downscaleFactorArray,
        tileSizeArray: alignment.tileSizeArray, compBlackMean: blackMean(comp),
        skipWarp: true, ncc: !!options.pyramidNcc, // only the alignment grid feeds the SR pipeline (LK refines it)
      });
      grid = intGridPlaneToFloatFlow(gpu, grid32, lkRatio, `sr-grid-${f}`);
      grid32.buf.destroy();
    }
    const tGrid = performance.now();

    // 3 Lucas-Kanade iterations on the LK planes (guideBlock px) → subpixel flow
    const compL0 = avgPool(gpu, compPadded, lkScale, blackMean(comp));
    let flow = grid;
    let initialTexels = null;
    if (DIAG) initialTexels = new Float32Array(await gpu.readBack(flow.buf, gridBytes));
    flow = refineFlowLK(gpu, { refL0: lkRefPlane, refGrad, hess }, compL0, flow,
      { lkTile, lkRatio, iterations: LK_ITERATIONS, label: `sr-lk-${f}`,
        lkDamping: !!options.srLkDamping, exposureComp: !!options.srExposureComp,
        highPassAlign: !!options.srHighPassAlign, smoothFlow: !!options.srSmoothFlow, white });
    // Mesh-warp override: inside the mask (alpha=1) the prealigned seed flow
    // (the inspector's mesh field) is kept exactly — no LK refinement there;
    // the feather band lerps back to the refined flow outside.
    if (pre && options.meshAlphaGrid?.length === nTilesX * nTilesY) {
      flow = await blendFlowPlaneTowardSeed(gpu, flow, pre.texels, options.meshAlphaGrid, lkRatio, `sr-mesh-${f}`);
    }
    compL0.buf.destroy();
    await device.queue.onSubmittedWorkDone();
    const tLk = performance.now();

    // motion prior + monochrome robustness + erosion (shared trust provider)
    const robEroded = computeSrTrust(gpu, srTrustRef, compPadded, flow, { W, H, mosaic, cfa, slopeRobustness: !!options.srSlopeRobustness, slopeK: options.srSlopeK ?? 0.1 });
    // user-painted robustness override (guide resolution, after erosion)
    const robustUp = uploadRobustnessPlanes(gpu, options.robustnessOverrides?.[f] ?? null, gw, gh, `robust-${f}`);
    if (robustUp) {
      applyRobustnessBlendVec4(gpu, robEroded, robustUp);
      robustUp.destroy();
    }
    await device.queue.onSubmittedWorkDone();
    const tRob = performance.now();
    if (options._stripInner) {
      // stash robustness texels on the CPU; the strip-major gather phase
      // re-uploads them per strip instead of retaining GPU planes.
      // Weights are in [0,1] — stash quantized to Uint8 (4x smaller than
      // the Float32 readback; at 24 MP the f32 stash alone was ~140 MB).
      const robF32 = new Float32Array(await gpu.readBack(robEroded.buf, gw * gh * 16));
      const robU8 = new Uint8Array(robF32.length);
      for (let i = 0; i < robF32.length; i++) {
        robU8[i] = Math.round(Math.min(1, Math.max(0, robF32[i])) * 255);
      }
      streamRobByFrame.set(f, robU8);
    }

    // HF-only: gather this frame's same-colour HF plane instead of raw
    // (strip-inner recomputes it per strip in the strip-major phase below)
    const hfPlane = options._stripInner ? null : makeHfPlane(compPadded, flow);

    // gather-merge into the strip accumulators (strip-inner: deferred to the
    // strip-major phase below — `strips` is empty there)
    for (const strip of strips) {
      srMergeDispatch(gpu, hfPlane ?? compPadded, flow, omega, robEroded, strip.num, strip.den,
        { ...mergeCommon, isRef: 0 }, strip);
    }
    // snapshot this frame's merge accumulators (before the next frame adds to them)
    if (!options._stripInner) await collectSrDiag();
    // retain the final flow grid (small) for diagnostics/tests before freeing
    const texels = new Float32Array(await gpu.readBack(flow.buf, gridBytes));
    flows.push({ texels, w: nTilesX, h: nTilesY, initial: initialTexels });
    if (options.debug) flows[f - 1].rob = new Float32Array(await gpu.readBack(robEroded.buf, gw * gh * 16));
    flow.buf.destroy();
    hfPlane?.buf.destroy();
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
  if (options._stripInner) {
    // Strip-major gather+finalize: one internal strip's accumulators live
    // at a time (bounded by the stripH budget), instead of retaining every
    // strip's num/den across all frames (~784 MB at 24 MP/1x otherwise).
    for (const range of stripRanges) {
      const num = new Plane(gpu.zeros(`sr-num-${range.y0}`, (range.y1 - range.y0) * outW * 16), outW, range.y1 - range.y0);
      const den = new Plane(gpu.zeros(`sr-den-${range.y0}`, (range.y1 - range.y0) * outW * 16), outW, range.y1 - range.y0);
      const strip = { y0: range.y0, y1: range.y1, num, den };
      srMergeDispatch(gpu, hfRefPlane ?? refPadded, zeroGrid, omega, zeroGrid, num, den, { ...mergeCommon, isRef: 1 }, strip);
      for (let f = 1; f < nImages; f++) {
        const compPadded2 = await prepareFrame(gpu, frames[f], padX, padY);
        const flowPlane = new Plane(gpu.storageFromData(`sr-grid-${f}`, flows[f - 1].texels), nTilesX, nTilesY, 'vec2f');
        const robU8 = streamRobByFrame.get(f);
        const robF32 = new Float32Array(robU8.length);
        for (let i = 0; i < robU8.length; i++) robF32[i] = robU8[i] / 255;
        const robPlane = new Plane(gpu.storageFromData(`sr-rob-${f}`, robF32), gw, gh, 'vec4f');
        const hfPlane2 = makeHfPlane(compPadded2, flowPlane);
        srMergeDispatch(gpu, hfPlane2 ?? compPadded2, flowPlane, omega, robPlane, num, den, { ...mergeCommon, isRef: 0 }, strip);
        compPadded2.buf.destroy();
        flowPlane.buf.destroy();
        robPlane.buf.destroy();
        hfPlane2?.buf.destroy();
      }
      const out = new Plane(gpu.zeros(`sr-out-${range.y0}`, (range.y1 - range.y0) * outW * 12), outW, range.y1 - range.y0);
      dispatchFinalize(num, den, out, range.y0, range.y1);
      const raw = await gpu.readBack(out.buf, (range.y1 - range.y0) * outW * 12);
      out.buf.destroy();
      const u32 = new Uint32Array(raw);
      pixels.set(u32.subarray(0, (range.y1 - range.y0) * outW * 3).map((v) => v & 0xffff), range.y0 * outW * 3);
      num.buf.destroy();
      den.buf.destroy();
      await device.queue.onSubmittedWorkDone();
    }
    refPadded.buf.destroy();
    hfRefPlane?.buf.destroy();
  } else {
    for (const strip of strips) {
      const out = new Plane(gpu.zeros(`sr-out-${strip.y0}`, (strip.y1 - strip.y0) * outW * 12), outW, strip.y1 - strip.y0);
      dispatchFinalize(strip.num, strip.den, out, strip.y0, strip.y1);
      const raw = await gpu.readBack(out.buf, (strip.y1 - strip.y0) * outW * 12);
      out.buf.destroy();
      const u32 = new Uint32Array(raw);
      const base = strip.y0 * outW * 3;
      pixels.set(u32.subarray(0, (strip.y1 - strip.y0) * outW * 3).map((v) => v & 0xffff), base);
      strip.num.buf.destroy();
      strip.den.buf.destroy();
    }
  }
  lfRefPlane?.buf.destroy();
  zeroGrid.buf.destroy();
  refL0.buf.destroy(); // was leaked per call (one guide-res plane; ~3.9 MB × 32 bands in strip mode)
  if (lkRefPlane !== refL0) lkRefPlane.buf.destroy();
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
        // Jacobian area bounds the gather used (1, 1 when disabled) — the
        // hi-res recompute replays them instead of the current defaults
        areaMin: mergeCommon.areaMin,
        areaMax: mergeCommon.areaMax,
        // HF-only gather settings (null when off) — the hi-res recompute
        // rebuilds the same HF planes from the retained flows
        hf: hf.enabled ? { radius: hf.radius, sigma: hf.sigma, when: hf.when, recombine: hf.recombine, kernel: hf.kernel } : null,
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

/** Strip-wise streaming SR for memory-constrained devices: for each
 *  output band (sensor-row core + halo), decode every frame via
 *  `loadFrame(slot)`, slice its band, run the ordinary SR pipeline on
 *  the band, and composite the core output rows. Peak memory scales
 *  with band height (the full-frame num/den vec4 accumulators are the
 *  dominant cost at ~784 MB for 24 MP otherwise). Trade-offs vs the
 *  full-frame path: frames decode once per band, the noise/kernel fit
 *  is per-band, and inspector grids/painted robustness overrides are
 *  not reused. `metas` need only dims/black/white/mosaic/cfa. */
export async function alignMergeSuperresStriped(gpu, metas, loadFrame, options, onProgress) {
  const mosaic = metas[0].mosaic ?? 2;
  const W = metas[0].width, H = metas[0].height;
  const zoom = srZoomOf(options);
  const outW = Math.round(W * zoom), outH = Math.round(H * zoom);
  const outRow = (y) => Math.round(y * zoom); // global output row of sensor row y
  const roundTo = (v, m) => Math.max(m, Math.round(v / m) * m);
  const CORE = roundTo(options._stripCore ?? Math.max(64, Math.round(512 / (zoom * zoom))), mosaic);
  const HALO = roundTo(options._stripHalo ?? 256, mosaic);
  if (options.prealigned || options.robustnessOverrides?.some(Boolean)) {
    console.warn('[sr-stream] strip mode (memory-constrained device): alignment recomputed per strip; inspector grids and painted robustness overrides are not reused');
  }
  // Streaming output: when an OPFS directory is supplied (options.outDir),
  // core rows are appended to sr-out.bin strip by strip instead of being
  // composited into a full-frame Uint16Array (588 MB at 24 MP/2x — itself
  // enough to jetsam iOS). The caller writes the DNG from the file.
  let outWritable = null, outHandle = null;
  if (options.outDir) {
    try {
      outHandle = await options.outDir.getFileHandle('sr-out.bin', { create: true });
      outWritable = await outHandle.createWritable();
    } catch { outWritable = null; outHandle = null; }
  }
  const pixels = outWritable ? null : new Uint16Array(outW * outH * 3);
  const timings = { prepareMs: 0, alignMs: 0, finalizeMs: 0, totalMs: 0, frames: [] };
  let first = null;
  const t0 = performance.now();
  for (let y0 = 0; y0 < H; y0 += CORE) {
    const coreH = Math.min(CORE, H - y0);
    const srcY0 = Math.max(0, y0 - HALO);
    const srcY1 = Math.min(H, y0 + coreH + HALO);
    console.warn(`[sr-stream] strip rows ${srcY0}..${srcY1} (core ${y0}..${y0 + coreH} of ${H})`);
    const bandFrames = [];
    for (let slot = 0; slot < metas.length; slot++) {
      // Ranged load when the loader supports it (main.js OPFS range read):
      // only the band rows cross into JS instead of the full ~49 MB frame
      // per slot per band — whole-frame reads churned the iOS heap into
      // jetsam in the freq striped path. Fallback: slice a full frame.
      let full = await loadFrame(slot, { y0: srcY0, y1: srcY1 });
      const bandH = srcY1 - srcY0;
      if (full.height === bandH && full.data.length === W * bandH) {
        bandFrames.push(full);
      } else {
        bandFrames.push({
          ...full,
          height: bandH,
          data: full.data.slice(srcY0 * W, srcY1 * W),
        });
      }
      full = null; // drop the loader's full-frame pixels explicitly (see above)
    }
    // The band renders the GLOBAL output lattice clipped to its rows: band
    // row r sits at global outRow(srcY0)+r. At fractional zooms that lattice
    // is offset from the band-local one by (outRow(srcY0) − srcY0·zoom)/zoom
    // sensor px — passed to sr_merge as yPhase so every output pixel still
    // samples its exact global scene point, and _bandOutH gives the band
    // the global rows it spans (round(bandH·zoom) can be one short). Core
    // boundaries are differences of outRow()s, so bands tile [0, outH)
    // exactly at any zoom.
    let res = await alignMergeSuperres(gpu, bandFrames, {
      ...options,
      _stripInner: true,
      _yPhase: (outRow(srcY0) - srcY0 * zoom) / zoom,
      _bandOutH: outRow(srcY1) - outRow(srcY0),
      frameLoader: null,
      prealigned: null,
      robustnessOverrides: null,
    }, undefined);
    first ??= res;
    const row0 = outRow(y0) - outRow(srcY0);
    const coreOutH = outRow(y0 + coreH) - outRow(y0);
    if (outWritable) {
      // exact-length copy: Safari's OPFS write() ignores TypedArray view
      // bounds (writes from the underlying buffer), which would scramble
      // strip placement in the output file
      const start = row0 * outW * 3 * 2;
      await outWritable.write(res.pixels.buffer.slice(start, start + coreOutH * outW * 3 * 2));
    } else {
      for (let y = 0; y < coreOutH; y++) {
        pixels.set(
          res.pixels.subarray((row0 + y) * outW * 3, (row0 + y + 1) * outW * 3),
          (outRow(y0) + y) * outW * 3);
      }
    }
    timings.alignMs += res.timings.alignMs;
    timings.finalizeMs += res.timings.finalizeMs;
    console.warn(`[sr-stream] strip done; gpu live: ${gpu.liveMemory?.() ?? 'n/a'}`);
    onProgress?.({ stage: 'align+merge', frame: Math.floor(y0 / CORE) + 1, total: Math.ceil(H / CORE) });
    // free this band's buffers explicitly before the next band decodes
    // (GC timing on iOS is lazy; peak overlap kills the tab)
    res.pixels = null;
    res = null;
    for (const bf of bandFrames) bf.data = null;
    bandFrames.length = 0;
    await gpu.device.queue.onSubmittedWorkDone();
  }
  timings.totalMs = performance.now() - t0;
  let outputFile = null;
  if (outWritable) {
    await outWritable.close();
    outputFile = await outHandle.getFile();
    const expectBytes = outW * outH * 3 * 2;
    if (outputFile.size !== expectBytes) {
      console.warn(`[sr-stream] output size mismatch: ${outputFile.size} bytes, expected ${expectBytes}`);
    }
  }
  return {
    ...first,
    width: outW,
    height: outH,
    pixels,
    outputFile,
    timings,
    flows: [],
    srDiagnostics: undefined,
    debug: undefined,
  };
}
