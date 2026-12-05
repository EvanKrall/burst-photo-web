// WebGPU port of the LK-Reloaded burst merge — matthew777777/LK-Reloaded-Super-Resolution
// (the RawLens Vulkan implementation of "Lucas-Kanade Reloaded: End-to-End
// Super-Resolution from Raw Image Bursts", Lecouat/Ponce/Mairal, ICCV 2021).
//
// The approach, following the git repo (which needs NO neural-network weights):
//
//   1. Coarse alignment. Each comparison frame gets a 6-parameter affine from
//      this repo's pyramid block matcher (the inspection alignment, or a fresh
//      GPU search): a robust least-squares fit over the per-tile flows. This
//      replaces the desktop CLI's binned-grey global Lucas-Kanade — same role
//      (coarse initialization), reusing proven GPU code. Hand tremor makes the
//      sub-pixel part of the motion; the solver refines from here.
//   2. Per-tile reconstruction (half-quadratic splitting). Overlapping 512-px
//      tiles solve 1/2 Σ_k ||y_k − U_pk x||² + λφ(x) by alternating
//        a) image steps: residual + exact adjoint of the RAW forward model
//           U = D·B·W (affine warp, box integration, per-sample CFA sampling:
//           Bayer 2x2 or X-Trans 6x6 — each LR sample reads the HR plane of
//           its own color) with a gradient step z <- z − η[Uᵀ(Uz−y) + μ(z−x)],
//           η = 1.8/(L+μ), the L bound from the coverage max (Schur bound),
//           on a fixed-point int32 accumulation (order-independent);
//        b) an x-step: the repo's non-learned sliding-DCT prior (8×8 sliding
//           orthonormal DCT, stride 4, empirical-Wiener shrinkage in
//           luma/chroma, Hann overlap-add), scheduled on alternating
//           iterations with a DPIR-style noise schedule 10σ → 1σ. Optional.
//        c) a motion step: Gauss-Newton refinement of each tile's affine
//           against the current estimate (Eq. 7), plus a regularized
//           16-px local translation field for wind/moving subjects.
//   3. Robustness. Cauchy data-term weights from the burst's own noise model
//      (σ² = a·y + b, fitted from the reference frame — no per-camera
//      calibration), a 3-px minimum-filter spread, and a temporal test of
//      every frame against the reference-only start image. Where frames were
//      rejected, the per-pixel noise map is raised accordingly (equalization;
//      computed from the final weights even when the prior is off — it also
//      gates FinishLook's Bayer-site notch).
//   4. Finishing. Bayer-period notch (zipper/maze removal) plus a chroma
//      pass at the sensor-SITE scale on the 2x grid (green/magenta site
//      checker), mean
//      preservation after prior calls, luminance grain re-injection, shadow
//      chroma cleanup and clipped-highlight neutralization (FinishLook).
//
// Output: linear camera RGB at 1x or 2x, written by the caller as a linear
// DNG (like the Wronski super-resolution path).
//
// Deviations from the Vulkan original (all scoped, none cosmetic):
//   * Coarse init: this repo's pyramid block matcher (the HDR+ coarse-to-fine
//     grid) seeds BOTH motion levels — a robust per-frame LS affine plus the
//     per-block local-field seed at the grid's full motion range (clamped to
//     ±localSeedMax, default 32 sensor px) — instead of the desktop CLI's
//     binned-grey global Lucas-Kanade. The solver's own Gauss-Newton does the
//     sub-pixel refinement from there; the pyramid alignment is what carries
//     large motion (pans, tracked subjects) into the model. (Earlier versions
//     seeded the field with a ±4 px clamp and had two seed bugs — a half-
//     pitch node lookup that doubled rotation/scale in the affine seed, and a
//     sign-flipped local seed that started the solve at twice the motion —
//     which is why this port used to handle far less motion than the
//     grid-based merges.)
//   * The guide-confidence weight path (guide_stats/weight_guide) is not
//     ported; the older residual-confidence path (weight_e → weight →
//     min-spread) is used, as in the repo's `--paper 1` ablation.
//   * The deep-shadow wide temporal window (weight_tv/weight_td) is not
//     ported; the base 5x5 temporal test is.
//   * meanPreserve and the noise-equalization map run as small WGSL kernels
//     instead of host loops (identical math, no HR-sized readbacks).
//   * NotchBayerPeriod (the start image's site-chroma clean and finishLook's
//     Bayer-period chroma/luma notches, ~800 ms/tile of JS FIRs) is a WGSL
//     kernel set (lk_notch_* / lk_x_*); finishLook is split so the merge
//     runs only its notch-free remainder (finishLookRest) on the host.
//     finishLook itself stays the CPU reference, notch section included.
//   * One GPU worker (the browser context is single-threaded); tiles run
//     sequentially, blended deterministically in job order like the original.
//
  // frames: [{ width, height, data: Uint16Array (Bayer / X-Trans mosaic),
  //            blackLevel: number[mosaic²], whiteLevel, cfa: number[mosaic²],
  //            whiteBalance, whiteBalanceApplied }]
// options: { zoom: 1|2, noiseReduction: 0..23 (scales the prior strength,
//            13 = the repo's tuned value), dctPrior: bool (default true),
//            tileSize/searchDistance (feed the coarse block matcher),
//            localSeedMax: sensor-px clamp on the local-field seed
//            (default 32, bounded by searchDistance),
//            prealigned?: grids from an inspection session (used for the
//            coarse affine fit; the solver refines them regardless) }
//
// returns { width, height, pixels (interleaved RGB16, raw code units),
//           timings, zoom, noise: {sigma, a, b, look}, motions, priorMs... }

import { packUniforms } from './gpu.js';
import {
  Plane, prepareFrame, alignTextureEx,
  deriveAlignmentSetup, alignmentGridGeometry, avgPool, blurPlane,
} from './pipeline.js';
import {
  noiseSigma, noiseAB, mhcCoherent, demosaicBilinear, upsampleBilinear,
  meanPreserve, shadowWeight, finishLookRest, binnedGrey, greyMedian, fitAffine,
} from './lkr_host.js';

const TILE = 512;        // LR solve-tile edge (desktop default)
const OVERLAP = 32;      // LR overlap between tiles (desktop default)
const LOCAL_BLOCK = 16;  // local translation field block size (jacblk)
const K_FIXED = 33554432.0;   // 2^25 fixed-point adjoint scale (lkr_solver.cpp)
const T_ITERATIONS = 8;      // HQS outer iterations (AppDefaults)
const Z_STEPS = 3;           // image gradient steps per iteration
const STEP_SCALE = 1.8;      // η = c / (L + μ), stable for c < 2 with the L bound
const SCHEDULE_MAX = 10.0;   // noise schedule start (× σ)
const SCHEDULE_END = 1.0;    // noise schedule end (× σ)
const MOTION_EVERY = 2;      // motion refinement cadence after warm-up
const MOTION_WARMUP = 4;
const ROBUST_TAU = 0.1;      // edge misregistration tolerance (LR px)
const ROBUST_SPREAD = 3;     // min-filter radius (LR px)
const TEMPORAL_K = 3.0;
const TEMPORAL_TAU = 0.6;
const TEMPORAL_DETAIL = 4.0;
const LOCAL_LAMBDA = 0.1;
const LOCAL_FLOOR = 0.02;
const MEAN_PRESERVE = 8;     // prior mean-preservation radius (HR px)
const CLIP = 0.98;           // normalized level at/above which a sample is clipped
const PRIOR_GAIN = 0.35;     // σ handed to the prior = gain × σ_t (auto-look endpoints)
const LOOK_DAY_PRIOR = 0.35, LOOK_NIGHT_PRIOR = 0.35;
const EQUALIZE_DAY = 0.25, EQUALIZE_NIGHT = 1.0;
const ROBUST_K_DAY = 2.0, ROBUST_K_NIGHT = 3.0;
const ROBUST_POW_DAY = 2.0, ROBUST_POW_NIGHT = 1.0;
const SHADOW_CHROMA = 0.7;   // daylight shadow chroma cleanup
const DCT_LUMA = 1.0, DCT_CHROMA = 16.0;   // shrinkage thresholds (× noise level)
const DCT_DARK_LEVEL = 0.02, DCT_DARK_CAP = 8.0, DCT_DARK_LUMA = 0.25;

const cdiv = (a, b) => Math.ceil(a / b);

// ---- solver motion queries (rendered by viz.js's lkr-* views; see below) --

/**
 * Index of the solve tile whose center is nearest to sensor position (x, y) —
 * the motion field is piecewise-affine per tile; overlapping tiles are assigned
 * Voronoi-style. Mirrors viz.js's view of the diagnostics.
 */
export function lkrFindTile(diag, x, y) {
  const cx = diag.tileEdge / 2, cy = diag.tileEdge / 2;
  let best = 0, bestD = Infinity;
  for (let ty = 0; ty < diag.ys.length; ty++) {
    const dy = diag.ys[ty] + cy - y;
    for (let tx = 0; tx < diag.xs.length; tx++) {
      const dx = diag.xs[tx] + cx - x;
      const d = dx * dx + dy * dy;
      if (d < bestD) { bestD = d; best = ty * diag.xs.length + tx; }
    }
  }
  return best;
}

/**
 * The solver's final displacement (sensor px) of merge frame `frameIdx` at
 * sensor position (x, y): (A − I)·u + t + dloc(u) with u tile-local — i.e.
 * q − u for the model q = A·u + dloc(u). Sign convention: this is the NEGATIVE
 * of the block grids' flow (grid d means comp(x + d) = ref(x), while the model
 * samples z at u + total for comp sample u, so total = −d when the seed was
 * exact). frameIdx is the MERGE-frame slot (0 = reference), not the capture
 * index — translate via mergeContext.frameIndices at the call site.
 */
export function lkrMotionAt(diag, frameIdx, x, y) {
  const t = lkrFindTile(diag, x, y);
  const nbx = Math.ceil(diag.tileEdge / diag.block);
  const K = diag.affine.length / (diag.tiles.length * 6);
  const ux = x - diag.tiles[t].gx, uy = y - diag.tiles[t].gy;
  const o = (t * K + frameIdx) * 6;
  const dx = (diag.affine[o] - 1) * ux + diag.affine[o + 1] * uy + diag.affine[o + 2];
  const dy = diag.affine[o + 3] * ux + (diag.affine[o + 4] - 1) * uy + diag.affine[o + 5];
  const bx = Math.min(nbx - 1, Math.max(0, Math.floor(ux / diag.block)));
  const by = Math.min(nbx - 1, Math.max(0, Math.floor(uy / diag.block)));
  const nb = nbx * nbx;
  const dobj = ((t * K + frameIdx) * nb + by * nbx + bx) * 2;
  return { dx: dx + diag.dloc[dobj], dy: dy + diag.dloc[dobj + 1] };
}

/**
 * Solver-warped content thumbnails — the LKR equivalent of the grid-based
 * Warped view: for each comparison frame, the frame resampled through the
 * SOLVER'S FINAL motion (the lkrMotionAt quantity above), W(x) =
 * comp(x − total(x)). The grid-based Warped view can only show the seed's
 * warp (the inspection session retains the raw integer grids); this shows
 * what the solver's own motion model actually contributed geometrically.
 * Bilinear taps on the raw mosaic mirror the forward model's sampling;
 * fractional positions mix CFA channels slightly, as they do in the solver
 * (handled there by robustness, here invisible at thumbnail scale). Slot 0
 * (the reference) is null — it is unwarped by definition.
 */
export function buildLkrWarpedThumbnails(diag, frames, { width = 64 } = {}) {
  const K = diag.affine.length / (diag.tiles.length * 6);
  const out = new Array(K).fill(null);
  const W = diag.W, H = diag.H;
  const height = Math.max(8, Math.round((H * width) / W));
  const sample = (frame, x, y) => {
    const fx = Math.min(Math.max(x, 0), W - 1.001);
    const fy = Math.min(Math.max(y, 0), H - 1.001);
    const x0 = Math.floor(fx), y0 = Math.floor(fy);
    const x1 = Math.min(x0 + 1, W - 1), y1 = Math.min(y0 + 1, H - 1);
    const ax = fx - x0, ay = fy - y0;
    const d = frame.data;
    return d[y0 * W + x0] * (1 - ax) * (1 - ay) + d[y0 * W + x1] * ax * (1 - ay)
         + d[y1 * W + x0] * (1 - ax) * ay + d[y1 * W + x1] * ax * ay;
  };
  for (let k = 1; k < K; k++) {
    const frame = frames[k];
    if (!frame) break;
    const values = new Float32Array(width * height);
    let max = 0;
    for (let ty = 0; ty < height; ty++) {
      const sy = ((ty + 0.5) * H) / height - 0.5;
      for (let tx = 0; tx < width; tx++) {
        const sx = ((tx + 0.5) * W) / width - 0.5;
        const m = lkrMotionAt(diag, k, sx, sy);
        // 2×2 subsamples across the thumbnail cell (cheap anti-alias)
        const acc = sample(frame, sx - m.dx - 0.25 * (W / width), sy - m.dy - 0.25 * (H / height))
          + sample(frame, sx - m.dx + 0.25 * (W / width), sy - m.dy - 0.25 * (H / height))
          + sample(frame, sx - m.dx - 0.25 * (W / width), sy - m.dy + 0.25 * (H / height))
          + sample(frame, sx - m.dx + 0.25 * (W / width), sy - m.dy + 0.25 * (H / height));
        const v = acc / 4;
        values[ty * width + tx] = v;
        if (v > max) max = v;
      }
    }
    out[k] = { values, width, height, max };
  }
  return out;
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

// "Noise reduction" select (0..23, 13 = repo-tuned) → prior strength scale:
// higher NR = stronger shrinkage — priorGain scales the σ² the prior hands
// its Wiener shrink (dctShrink: threshold t ∝ σ², bigger t = more kept-out
// noise), so a larger scale is a larger threshold. The same convention the
// SR merge uses for its kernel widths. Until the iw fix this was never
// exercised (the prior's output was always zero) — and the sign was
// inverted, which made NR=0 the strongest setting.
export function lkrPriorScale(noiseReduction) {
  const nr = Number.isFinite(noiseReduction) ? Math.max(0, Math.min(23, noiseReduction)) : 13;
  return 2 ** ((nr - 13) / 10);
}

// packUniforms with the result padded up to the uniform binding size granule
// (16 bytes) — some implementations round a struct's min binding size up
function packPadded(types, values) {
  const packed = packUniforms(types, values);
  const size = Math.ceil(packed.byteLength / 16) * 16;
  if (size === packed.byteLength) return packed;
  const bytes = new ArrayBuffer(size);
  new Uint8Array(bytes).set(new Uint8Array(packed), 0);
  return bytes;
}

// Pack the shared LkParams uniform: 28 scalar fields + mosaic + the 36-entry
// CFA table = 65 × 4 bytes. Field order matches struct LkSolverParams in
// kernels.js; the table is packed TIGHTLY (Chrome's WGSL gives uniform arrays
// a 4-byte element stride — verified by test/tools/probe_lkr_cfa.mjs).
function lkParams(o) {
  const cfa = o.cfa36;
  return packPadded(
    ['i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'i32',
     'i32', 'i32', 'i32', 'i32', 'i32',
     'f32', 'f32', 'f32', 'f32', 'f32', 'f32', 'f32', 'f32',
     'f32', 'f32', 'f32', 'f32', 'i32', 'i32', 'i32',
     'i32', ...Array(36).fill('i32')],
    [o.h, o.w, o.s, o.K, o.H, o.W, o.kOff, o.mode,
     o.cfa0, o.cfa1, o.cfa2, o.cfa3, o.G,
     o.eta, o.mu, o.scale, o.invScale, o.f0, o.f1, o.f2, o.f3,
     o.robA, o.robB, o.robK, o.robOn, o.hfMode ?? 0, 0, 0,
     o.mosaic ?? 2, ...Array.from({ length: 36 }, (_, i) => (cfa?.[i % cfa.length] ?? 0) | 0)]);
}

// Pack DctParams (20 × 4 = 80 bytes). Field order matches struct DctParams.
function dctParams(o) {
  return packUniforms(
    ['i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'i32',
     'f32', 'f32', 'f32', 'f32', 'f32', 'f32', 'f32', 'f32',
     'f32', 'f32', 'f32', 'i32'],
    [o.H, o.W, o.ny, o.nx, o.py, o.px, o.ixo, o.hasNs,
     o.sigma2, o.lvA, o.lvB, o.kY2, o.kC2, o.wbR, o.wbG, o.wbB,
     o.darkLevel, o.darkCap, o.darkLuma, 0]);
}

// Pack LkLoadParams: 20 scalar fields + mosaic + 36 per-position black
// levels + 36 white-scale denominators = 93 × 4 bytes (the two uniform
// arrays are packed tightly — see lkParams). See struct LkLoadParams in
// kernels.js.
function lkLoadParams(o) {
  const black = o.black, ws = o.ws;
  return packPadded(
    ['i32', 'i32', 'i32', 'i32', 'i32', 'i32',
     'f32', 'f32', 'f32', 'f32', 'f32', 'f32', 'f32', 'f32',
     'f32', 'f32', 'i32', 'i32', 'i32', 'i32',
     'i32', ...Array(72).fill('f32')],
    [o.W, o.H, o.gx, o.gy, o.n, o.k,
     o.black0, o.black1, o.black2, o.black3,
     o.ws0, o.ws1, o.ws2, o.ws3,
     o.gain, o.clip, 0, 0, 0, 0,
     o.mosaic ?? 2,
     ...Array.from({ length: 36 }, (_, i) => black[i % black.length] ?? 0),
     ...Array.from({ length: 36 }, (_, i) => ws[i % ws.length] ?? 1)]);
}

// Pack NotchParams / LcParams / HotParams (see the lk_notch_* / lk_x_*
// kernels — the GPU port of notchBayerPeriod and finishLook's notch section).
export function notchParams(o) {
  return packUniforms(
    ['i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'f32', 'f32'],
    [o.hw, o.w, o.h, o.mode ?? 0, o.period, o.complex ?? 0, o.axis ?? 0, 0,
     o.sr ?? 1, o.sq ?? 0]);
}
export function lcParams(o) {
  return packUniforms(
    ['i32', 'i32', 'i32', 'i32', 'f32', 'f32', 'f32', 'f32', 'f32', 'f32', 'f32', 'f32'],
    [o.hw, o.chan ?? 0, 0, 0, o.q0 ?? 0, o.q1 ?? 0, o.q2 ?? 0, o.wbC ?? 0,
     o.wb0 ?? 0, o.wb1 ?? 0, o.wb2 ?? 0, 0]);
}
export function hotParams(o) {
  return packUniforms(
    ['i32', 'i32', 'i32', 'i32', 'f32', 'f32', 'f32', 'f32'],
    [o.hw, o.w, o.h, 0, o.level, 0, 0, 0]);
}

// Shared GPU scratch for the notch kernels: demod/low-pass temps, the luma
// plane and per-channel chroma scratch, and the carrier planes (built once
// per merge, on the first batcher that runs build()). Freshly created
// WebGPU buffers are zero-initialized, so no zero-fill upload is needed.
// This replaces ~800 ms/tile of notchBayerPeriod host loops with ~2 ms of
// GPU dispatches (lk_notch_* / lk_x_* in kernels.js).
export function makeNotchScratch(gpu, HN, site) {
  const HW = HN * HN;
  const mk = (label) => new Plane(
    gpu.makeBuffer(label, HW * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC), HN, HN);
  const nsc = { HN, site, HW, built: false };
  nsc.t0 = mk('lkr-nt0'); nsc.t1 = mk('lkr-nt1');   // demodulated carrier components
  nsc.t2 = mk('lkr-nt2'); nsc.t3 = mk('lkr-nt3');   // low-pass temps (box H → V)
  nsc.L = mk('lkr-ntl');                              // luma of the 3-plane image
  nsc.C = mk('lkr-ntc');                              // chroma of the channel being notched
  nsc.Ln = mk('lkr-ntln');                            // notched luma (noise-gated re-injection)
  nsc.c1 = []; nsc.cx = []; nsc.sx = [];
  for (let m = 0; m < 3; m++) nsc.c1.push(mk('lkr-nc1'));
  const nCx = site > 1 ? 4 : 0;
  for (let m = 0; m < nCx; m++) { nsc.cx.push(mk('lkr-ncx')); nsc.sx.push(mk('lkr-nsx')); }
  nsc.build = (b) => {
    if (nsc.built) return;
    nsc.built = true;
    for (let m = 0; m < 3; m++)
      b.add('lk_notch_carrier', [{ buffer: nsc.c1[m].buf }, { buffer: nsc.t3.buf },   // S slot unwritten for real modes
        { buffer: notchParams({ hw: HW, w: HN, h: HN, mode: m, period: 1, complex: 0 }) }], cdiv(HN, 16), cdiv(HN, 16), 1);
    for (let m = 0; m < nCx; m++)
      b.add('lk_notch_carrier', [{ buffer: nsc.cx[m].buf }, { buffer: nsc.sx[m].buf },
        { buffer: notchParams({ hw: HW, w: HN, h: HN, mode: m + 3, period: site, complex: 1 }) }], cdiv(HN, 16), cdiv(HN, 16), 1);
  };
  nsc.destroy = () => {
    for (const p of [nsc.t0, nsc.t1, nsc.t2, nsc.t3, nsc.L, nsc.C, nsc.Ln, ...nsc.c1, ...nsc.cx, ...nsc.sx]) p.buf.destroy();
  };
  return nsc;
}

// Record one notchBayerPeriod pass on batcher `b` for the plane buffer `p`
// (HN×HN f32): per carrier mode, demodulate → separable box (H then V,
// reflect boundary) → remodulate + subtract. Period 1: 3 square-wave modes;
// period s>1: 4 quadrature modes at ω = π/s. Identical math to the CPU
// reference (same kernels the solve uses; exported for the parity test).
export function notchPlane(b, nsc, p, period) {
  const { HW, HN } = nsc;
  const flat = cdiv(HW, 256), grid = [cdiv(HN, 16), cdiv(HN, 16), 1];
  const np = (o) => ({ buffer: notchParams({ hw: HW, w: HN, h: HN, period, ...o }) });
  const box = (src, dst, axis) =>
    b.add('lk_notch_box', [{ buffer: src }, { buffer: dst }, np({ axis })], grid[0], grid[1], 1);
  const modes = period === 1 ? [0, 1, 2] : [0, 1, 2, 3];
  for (const m of modes) {
    const cx = period !== 1;
    const C = cx ? nsc.cx[m].buf : nsc.c1[m].buf;
    const S = cx ? nsc.sx[m].buf : nsc.c1[m].buf;
    b.add('lk_notch_mod', [{ buffer: p }, { buffer: C }, { buffer: S },
      { buffer: nsc.t0.buf }, { buffer: nsc.t1.buf },
      np({ complex: cx ? 1 : 0, sr: cx ? 2 : 1, sq: cx ? -2 : 0 })], flat, 1, 1);
    box(nsc.t0.buf, nsc.t2.buf, 0);
    box(nsc.t2.buf, nsc.t0.buf, 1);
    if (cx) {
      box(nsc.t1.buf, nsc.t3.buf, 0);
      box(nsc.t3.buf, nsc.t1.buf, 1);
    }
    b.add('lk_notch_sub', [{ buffer: p }, { buffer: nsc.t0.buf }, { buffer: nsc.t1.buf },
      { buffer: C }, { buffer: S }, np({ complex: cx ? 1 : 0 })], flat, 1, 1);
  }
}

// L = q·x for a 3-plane image (q = [wb_r/4, 1/2, wb_b/4], as in finishLook).
export function xLuma(b, nsc, x, q) {
  b.add('lk_x_luma', [{ buffer: x }, { buffer: nsc.L.buf },
    { buffer: lcParams({ hw: nsc.HW, q0: q[0], q1: q[1], q2: q[2] }) }], cdiv(nsc.HW, 256), 1, 1);
}

// finishLook's chroma-notch stage for one channel: C = wb·x_c − L,
// notchBayerPeriod(C, period), x_c = (L + C)/wb. Called once per period
// (first 1, then the site scale) — sequential calls are exactly the CPU's
// single-split two-notch sequence because wb·x_c − L reproduces the notched
// chroma C1 after the recombination.
export function xChromaNotch(b, nsc, x, chan, wbC, period) {
  b.add('lk_x_chroma', [{ buffer: x }, { buffer: nsc.L.buf }, { buffer: nsc.C.buf },
    { buffer: lcParams({ hw: nsc.HW, chan, wbC }) }], cdiv(nsc.HW, 256), 1, 1);
  notchPlane(b, nsc, nsc.C.buf, period);
  b.add('lk_x_chmerge', [{ buffer: x }, { buffer: nsc.L.buf }, { buffer: nsc.C.buf },
    { buffer: lcParams({ hw: nsc.HW, chan, wbC }) }], cdiv(nsc.HW, 256), 1, 1);
}

// Batched command recording: one submit per solver stage (the whole HQS
// iteration) instead of one per kernel — each add() records its own compute
// pass, and separate passes synchronize, exactly like the Vulkan original's
// per-dispatch barriers inside one command buffer.
export class LkBatcher {
  constructor(gpu) {
    this.gpu = gpu;
    this.device = gpu.device;
    this.temps = [];
    this._open();
  }
  _open() {
    this.encoder = this.device.createCommandEncoder({ label: 'lkr' });
    this.pass = null;
  }
  add(entry, resources, gx, gy = 1, gz = 1) {
    if (!this.pass) this.pass = this.encoder.beginComputePass({ label: entry });
    const pipe = this.gpu.pipeline(entry);
    const entries = resources.map((r, i) => {
      let buf = r.buffer;
      if (buf instanceof ArrayBuffer) {
        const ub = this.device.createBuffer({
          label: `lkr-uniform-${entry}`, size: Math.max(16, buf.byteLength),
          usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        });
        this.device.queue.writeBuffer(ub, 0, buf);
        this.temps.push(ub);
        buf = ub;
      }
      return { binding: i, resource: { buffer: buf } };
    });
    this.pass.setPipeline(pipe);
    this.pass.setBindGroup(0, this.device.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries }));
    this.pass.dispatchWorkgroups(gx, gy, gz);
  }
  copy(src, dst, bytes) {
    // A copy is an encoder-level command: it cannot be recorded while a compute
    // pass is open (the encoder is locked). End the pass first — the next add()
    // opens a fresh one, and separate passes (and the copy between them) still
    // execute in command order with full synchronization.
    if (this.pass) { this.pass.end(); this.pass = null; }
    this.encoder.copyBufferToBuffer(src, 0, dst, 0, bytes);
  }
  flush() {
    if (this.pass) { this.pass.end(); this.pass = null; }
    this.device.queue.submit([this.encoder.finish()]);
    for (const b of this.temps) b.destroy();
    this.temps = [];
    this._open();
  }
}

/**
 * One solve tile: HQS with robust weights, temporal test, affine + local
 * motion refinement and the optional sliding-DCT prior. Port of
 * lkr_solver.cpp Solver::solve (scatter path, residual-confidence weights).
 *
 * @param {GPUContext} gpu
 * @param {object} env { tileFrames (Float32Array K·n·n), motions (Float32Array
 *                 K·6, in/out), dlocInit (Float32Array K·nb·2 | null), prm }
 * @returns { x, ns, motions, L, priorCalls }
 */
async function solveTile(gpu, env) {
  const { tileFrames, prm } = env;
  const K = env.K, n = env.n, s = env.s;
  const H = s * n, W = H;
  const HN = H;   // square tiles
  const HWn = HN * HN;
  const HR = 3 * HN * HN;
  const LRK = K * n * n;
  const cfa = prm.cfa;
  const mosaic = prm.mosaic ?? 2;
  const dev = gpu.device;

  // local-block geometry (0 = off)
  const B = prm.localBlock;
  const nbx = B > 0 ? cdiv(n, B) : 1, nby = B > 0 ? cdiv(n, B) : 1, nb = nbx * nby;
  const temporal = prm.temporalK > 0 && prm.robustSpread > 0;

  const prof = env.profile;   // optional per-phase timing (options.profile)
  // ---- buffers -------------------------------------------------------
  const tAlloc = prof ? performance.now() : 0;
  // y comes pre-created when the tile loaded on the GPU (lk_load wrote the
  // normalized crops straight into it); the host path uploads tileFrames.
  const y = env.yBuf ?? gpu.storageFromData('lkr-y', tileFrames);
  const init = gpu.storageFromData('lkr-init', env.initImage);
  const z = new Plane(gpu.zeros('lkr-z', HR * 4), HN, HN);
  const x = new Plane(gpu.zeros('lkr-x', HR * 4), HN, HN);
  const z0 = new Plane(gpu.zeros('lkr-z0', HR * 4), HN, HN);
  const acc = new Plane(gpu.zeros('lkr-acc', HR * 4), HN, HN);
  const acc2 = new Plane(gpu.zeros('lkr-acc2', HR * 4), HN, HN);
  const cov = new Plane(gpu.zeros('lkr-cov', HR * 4), HN, HN);   // plain coverage U^T 1
  const cw = new Plane(gpu.zeros('lkr-cw', HR * 4), HN, HN);     // weighted coverage
  const ns = new Plane(gpu.zeros('lkr-ns', HN * HN * 4), HN, HN);   // vec4-packed noise map
  const p = gpu.storageFromData('lkr-p', env.motions);
  const rr = new Plane(gpu.zeros('lkr-rr', LRK * 4), n, n);
  const rrt = new Plane(gpu.zeros('lkr-rrt', LRK * 4), n, n);
  const rwb = new Plane(gpu.zeros('lkr-rw', LRK * 4), n, n);
  const wtb = new Plane(gpu.zeros('lkr-wt', LRK * 4), n, n);
  const wvb = new Plane(gpu.zeros('lkr-wv', LRK * 4), n, n);
  const wrawb = new Plane(gpu.zeros('lkr-wraw', LRK * 4), n, n);
  const wtr = new Plane(gpu.zeros('lkr-wtr', LRK * 4), n, n);   // temporal weights, start at 1
  const ebuf = new Plane(gpu.zeros('lkr-e', LRK * 4), n, n);
  const wmtmp = new Plane(gpu.zeros('lkr-wmin', LRK * 4), n, n);
  const rwt2 = new Plane(gpu.zeros('lkr-rt2', LRK * 16), n, n);
  const tdetb = new Plane(gpu.zeros('lkr-tdet', LRK * 4), n, n);
  const tdrow = new Plane(gpu.zeros('lkr-tdrow', LRK * 4), n, n);   // model-error row sums (lk_wth → lk_wtemp)
  const dloc = new Plane(gpu.zeros('lkr-dloc', K * nb * 8), nbx, nby);
  const dtmp = new Plane(gpu.zeros('lkr-dtmp', K * nb * 8), nbx, nby);
  const G = cdiv(n * n, 64 * 8);
  const part = new Plane(gpu.zeros('lkr-part', Math.max(K - 1, 1) * G * 27 * 4), G, 1);
  const blk = new Plane(gpu.zeros('lkr-blk', Math.max(K - 1, 1) * nb * 6 * 4), nbx, nby);
  // mean-preserve scratch
  const dz = new Plane(gpu.zeros('lkr-dz', HR * 4), HN, HN);
  const dzb = new Plane(gpu.zeros('lkr-dzb', HR * 4), HN, HN);
  if (prof) prof.allocMs = performance.now() - tAlloc;
  // DCT buffers (created lazily below when the prior is on)

  // ---- start image: site-chroma clean on the GPU ----------------------
  // The upsampled MHC start image carries the demosaic's Bayer-phase chroma
  // error at the sensor-SITE scale (period = s output px per CFA site);
  // with zero-ish subpixel motion every frame's sample lands exactly on its
  // own CFA site, so the complementary sites hold this error for the whole
  // solve — the green/magenta site checker. Chroma only: the luma site
  // scale is real measured detail. (GPU port of the merge loop's former
  // notchBayerPeriod cleaning; see lk_x_* / lk_notch_* in kernels.js.)
  if (env.cleanInit) {
    const b = new LkBatcher(gpu);
    env.nsc.build(b);
    const q = [0.25 * prm.wb[0], 0.5 * prm.wb[1], 0.25 * prm.wb[2]];
    xLuma(b, env.nsc, init, q);
    for (let c = 0; c < 3; c++) xChromaNotch(b, env.nsc, init, c, prm.wb[c], s);
    b.flush();
  }

  // z = x = z0 = the start image (upsampled MHC / bilinear of the reference)
  {
    const enc = new LkBatcher(gpu);
    enc.copy(init, z.buf, HR * 4);
    enc.copy(init, x.buf, HR * 4);
    enc.copy(init, z0.buf, HR * 4);
    if (env.dlocInit) dev.queue.writeBuffer(dloc.buf, 0, env.dlocInit);
    enc.flush();
  }
  init.destroy();

  const gridLR = [cdiv(n, 16), cdiv(n, 16)];
  const gridHR1 = cdiv(HR, 256);
  const base = {
    h: n, w: n, s, K, H, W, kOff: B,
    cfa0: cfa[0], cfa1: cfa[1], cfa2: cfa[2], cfa3: cfa[3],
    mosaic, cfa36: cfa,
    scale: K_FIXED, invScale: 1 / K_FIXED,
    robA: prm.noiseA, robB: prm.noiseB,
  };
  const P = (o) => lkParams({ G: 0, eta: 0, mu: 0, f0: 0, f1: 0, f2: 0, f3: 0, robK: 3, robOn: 0, ...base, ...o });

  const enc = new LkBatcher(gpu);
  let priorCalls = 0;

  // wtr starts at 1 (no temporal test before the first computation) — a
  // GPU fill instead of a K·n²-float host upload (21 MB/tile at K=20)
  enc.add('lk_fill1', [{ buffer: wtr.buf },
    { buffer: packUniforms(['u32', 'f32', 'u32', 'u32'], [LRK, 1, 0, 0]) }], cdiv(LRK, 256), 1, 1);

  // ---- L bound (Schur): coverage U^T 1 → v, L = max(v) ---------------
  // (the readback at the end of this block is the first pipeline sync: it
  // also absorbs the GPU time of everything submitted above it)
  const tBound = prof ? performance.now() : 0;
  {
    enc.add('lk_resid_adj', [{ buffer: cov.buf }, { buffer: y }, { buffer: p },
      { buffer: acc.buf }, { buffer: dloc.buf }, { buffer: wtb.buf }, { buffer: P({ mode: 2 }) }],
      gridLR[0], gridLR[1], K);
    enc.add('lk_zstep', [{ buffer: cov.buf }, { buffer: x.buf }, { buffer: acc.buf },
      { buffer: P({ mode: 1 }) }], gridHR1);
    enc.flush();
  }
  const nP = cdiv(HR, 8192);
  {
    const partials = new Plane(gpu.zeros('lkr-maxp', nP * 4), nP, 1);
    const scalar = new Plane(gpu.zeros('lkr-maxf', 16), 1, 1);
    enc.add('lk_max_partials', [{ buffer: cov.buf }, { buffer: partials.buf },
      { buffer: packUniforms(['u32'], [HR]) }], nP, 1, 1);
    enc.add('lk_max_final', [{ buffer: partials.buf }, { buffer: scalar.buf },
      { buffer: packUniforms(['u32'], [nP]) }], 1, 1, 1);
    enc.flush();
    const L = new Float32Array(await gpu.readBack(scalar.buf, 4))[0];
    partials.buf.destroy();
    scalar.buf.destroy();
    env.L = Math.max(Number.isFinite(L) ? L : 0, 1e-6);
  }
  if (prof) prof.boundMs = performance.now() - tBound;

  const tLoop = prof ? performance.now() : 0;

  // ---- noise schedule (DPIR-style geometric 10σ → 1σ) -----------------
  const sig = [];
  for (let t = 0; t < prm.T; t++)
    sig.push(prm.T === 1 ? prm.sigmaMax : prm.sigmaMax * (prm.sigmaEnd / prm.sigmaMax) ** (t / (prm.T - 1)));
  const priorHere = (t) => prm.priorAt.includes(t);
  const lastPrior = prm.priorAt.length ? Math.max(...prm.priorAt) : -1;

  let temporalStale = true;
  let nsUsed = false;
  // robust weighting on/off (iteration-independent; gates the temporal test,
  // the Cauchy weights and the equalization map below)
  const robOn = prm.robust && prm.noiseB > 0 ? Math.max(1, prm.robustPow) : 0;

  // ---- the HQS loop ---------------------------------------------------
  for (let t = 0; t < prm.T; t++) {
    const mu = prm.lam * prm.sigmaNoise ** 2 / sig[t] ** 2;
    const eta = prm.stepScale / (env.L + mu);
    const q = P({ mode: 0, mu, eta, f0: 1e-9, f2: prm.clip, f3: prm.robustTau, robK: prm.robustK, robOn });

    if (temporal && robOn > 0.5 && temporalStale) {
      temporalStale = false;
      enc.add('lk_resid', [{ buffer: z0.buf }, { buffer: y }, { buffer: p },
        { buffer: rrt.buf }, { buffer: dloc.buf }, { buffer: P({ mode: 0, f2: prm.clip }) }],
        gridLR[0], gridLR[1], K);
      enc.add('lk_tdet', [{ buffer: rrt.buf }, { buffer: y }, { buffer: tdetb.buf },
        { buffer: P({ mode: 0, f2: prm.clip }) }], gridLR[0], gridLR[1], K);
      enc.add('lk_wth', [{ buffer: rrt.buf }, { buffer: y }, { buffer: rwt2.buf },
        { buffer: tdrow.buf }, { buffer: tdetb.buf },
        { buffer: P({ mode: 0, f0: TEMPORAL_DETAIL, f2: prm.clip, robA: prm.noiseA, robB: prm.noiseB }) }],
        gridLR[0], gridLR[1], K);
      enc.add('lk_wtemp', [{ buffer: y }, { buffer: rwt2.buf },
        { buffer: wtr.buf }, { buffer: tdrow.buf },
        { buffer: P({ mode: 0, f0: TEMPORAL_DETAIL, f2: prm.clip, f3: prm.temporalTau, robK: prm.temporalK, robA: prm.noiseA, robB: prm.noiseB }) }],
        gridLR[0], gridLR[1], K);
    }

    // ---- image steps (Eq. 5) ----
    for (let zs = 0; zs < prm.zSteps; zs++) {
      if (robOn > 0.5) {
        if (zs === 0) {
          enc.add('lk_resid', [{ buffer: z.buf }, { buffer: y }, { buffer: p },
            { buffer: rr.buf }, { buffer: dloc.buf }, { buffer: q }], gridLR[0], gridLR[1], K);
          // HF-only data term: high-pass r in place; everything downstream
          // (weights, Jacobian, scatter) then sees HF(y) - HF(U z). rr also
          // persists for the motion step's Jacobian (lk_jac reads rr in
          // split mode instead of recomputing a full-band residual).
          if (prm.splitHF) {
            enc.add('lk_rhf', [{ buffer: rr.buf }, { buffer: q }], gridLR[0], gridLR[1], K);
          }
          enc.add('lk_weight_e', [{ buffer: rr.buf }, { buffer: y }, { buffer: ebuf.buf },
            { buffer: q }], gridLR[0], gridLR[1], K);
          enc.add('lk_weight', [{ buffer: rr.buf }, { buffer: ebuf.buf }, { buffer: rwb.buf },
            { buffer: wrawb.buf }, { buffer: wvb.buf },
            { buffer: P({ mode: 0, mu, eta, f0: -1, f2: prm.clip, f3: prm.robustTau, robK: prm.robustK, robOn }) }],
            gridLR[0], gridLR[1], K);
          const qm = P({ mode: 0, mu, eta, f0: 0, f2: prm.clip, f3: prm.robustSpread, robK: prm.robustK, robOn });
          enc.add('lk_weight_minh', [{ buffer: wrawb.buf }, { buffer: wtr.buf }, { buffer: wmtmp.buf },
            { buffer: qm }], gridLR[0], gridLR[1], K);
          enc.add('lk_weight_min', [{ buffer: rr.buf }, { buffer: wmtmp.buf }, { buffer: rwb.buf },
            { buffer: wtb.buf }, { buffer: wvb.buf }, { buffer: qm }], gridLR[0], gridLR[1], K);
          enc.add('lk_scatter', [{ buffer: rwb.buf }, { buffer: p }, { buffer: acc.buf },
            { buffer: dloc.buf }, { buffer: q }], gridLR[0], gridLR[1], K);
          enc.add('lk_zstep', [{ buffer: z.buf }, { buffer: x.buf }, { buffer: acc.buf },
            { buffer: q }], gridHR1);
        } else if (prm.splitHF) {
          // The fused resid_adj_w computes r inline and scatters immediately
          // (no neighbourhood access); in split mode take the unfused route:
          // residual, high-pass, scatter with the step-0 weights held fixed
          // (IRLS: the weights are only re-estimated at step 0 anyway).
          enc.add('lk_resid', [{ buffer: z.buf }, { buffer: y }, { buffer: p },
            { buffer: rr.buf }, { buffer: dloc.buf }, { buffer: q }], gridLR[0], gridLR[1], K);
          enc.add('lk_rhf', [{ buffer: rr.buf }, { buffer: q }], gridLR[0], gridLR[1], K);
          enc.add('lk_rwt', [{ buffer: rr.buf }, { buffer: wtb.buf }, { buffer: rwb.buf },
            { buffer: q }], gridLR[0], gridLR[1], K);
          enc.add('lk_scatter', [{ buffer: rwb.buf }, { buffer: p }, { buffer: acc.buf },
            { buffer: dloc.buf }, { buffer: q }], gridLR[0], gridLR[1], K);
          enc.add('lk_zstep', [{ buffer: z.buf }, { buffer: x.buf }, { buffer: acc.buf },
            { buffer: q }], gridHR1);
        } else {
          enc.add('lk_resid_adj_w', [{ buffer: z.buf }, { buffer: y }, { buffer: p },
            { buffer: acc.buf }, { buffer: dloc.buf }, { buffer: wtb.buf }, { buffer: q }],
            gridLR[0], gridLR[1], K);
          enc.add('lk_zstep', [{ buffer: z.buf }, { buffer: x.buf }, { buffer: acc.buf },
            { buffer: q }], gridHR1);
        }
      } else {
        enc.add('lk_resid_adj', [{ buffer: z.buf }, { buffer: y }, { buffer: p },
          { buffer: acc.buf }, { buffer: dloc.buf }, { buffer: wtb.buf }, { buffer: q }],
          gridLR[0], gridLR[1], K);
        enc.add('lk_zstep', [{ buffer: z.buf }, { buffer: x.buf }, { buffer: acc.buf },
          { buffer: q }], gridHR1);
      }
    }

    // ---- motion step (Eq. 7): affine + local blocks ----
    const refineNow = prm.motionEvery <= 1 || t < prm.motionWarmup
      || ((t - prm.motionWarmup) % prm.motionEvery) === prm.motionEvery - 1;
    if (prm.refineMotion && K > 1 && refineNow) {
      const hf = prm.splitHF ? 1 : 0;
      enc.add('lk_jac', [{ buffer: z.buf }, { buffer: y }, { buffer: p },
        { buffer: part.buf }, { buffer: wtb.buf }, { buffer: dloc.buf },
        { buffer: P({ mode: 0, mu, eta, f2: prm.clip, robK: prm.robustK, robOn, G, hfMode: hf }) },
        { buffer: rr.buf }],
        G, K - 1, 1);
      enc.add('lk_solve', [{ buffer: part.buf }, { buffer: p },
        { buffer: P({ mode: 0, f0: 1e-9, G }) }], K - 1, 1, 1);
      if (B > 0) {
        enc.add('lk_jacblk', [{ buffer: z.buf }, { buffer: y }, { buffer: p },
          { buffer: blk.buf }, { buffer: wtb.buf }, { buffer: dloc.buf },
          { buffer: P({ mode: 0, mu, eta, f2: prm.clip, robK: prm.robustK, robOn, hfMode: hf }) },
          { buffer: rr.buf }],
          nbx, nby, K - 1);
        enc.add('lk_solveblk', [{ buffer: blk.buf }, { buffer: dloc.buf }, { buffer: dtmp.buf },
          { buffer: P({ mode: 0, K: K, f0: prm.localLambda, f1: prm.localFloor }) }],
          cdiv(K * nb, 64), 1, 1);
        enc.copy(dtmp.buf, dloc.buf, K * nb * 8);   // Jacobi ping-pong
      }
      temporalStale = true;
    }

    // ---- prior x-step (sliding DCT) ----
    const usePrior = priorHere(t);
    if (usePrior && prm.prior) {
      priorCalls++;
      // equalization: weighted coverage → per-pixel noise factor (GPU → ns)
      const covNow = prm.equalizeNoise && robOn > 0.5;
      if (covNow) {
        enc.add('lk_scatter', [{ buffer: wvb.buf }, { buffer: p }, { buffer: acc2.buf },
          { buffer: dloc.buf }, { buffer: q }], gridLR[0], gridLR[1], K);
        enc.add('lk_zstep', [{ buffer: cw.buf }, { buffer: x.buf }, { buffer: acc2.buf },
          { buffer: P({ mode: 1 }) }], gridHR1);
        enc.add('lk_nscale', [{ buffer: cov.buf }, { buffer: cw.buf }, { buffer: ns.buf },
          { buffer: P({ K }) }], cdiv(cdiv(HN * HN, 4), 64), 1, 1);
        nsUsed = true;
      }
      // mean preservation: x += lowpass(z - x) BEFORE the prior overwrites x
      // (the C++ applies it to the prior OUTPUT after each prior call — same
      // net effect: the next iteration and the final image see a
      // mean-preserved x; doing it on the running x avoids a z readback).
      // Encoded AFTER the prior below, on the prior's output.
      enc.flush();

      // DCT x-step: x starts at 0, accumulates the Hann-weighted blocks
      dev.queue.writeBuffer(x.buf, 0, env.zeroHR);
      const dctEnc = new LkBatcher(gpu);
      const denom = prm.noiseA * 0.18 + prm.noiseB;
      // sig[t] = the DPIR schedule (10σ → 1σ), as in the C++ original.
      const d = {
        H, W, ny: (H - 8) / 4 + 1, nx: (W - 8) / 4 + 1,
        ixo: H, hasNs: covNow ? 1 : 0,
        sigma2: (sig[t] * prm.priorGain) ** 2,
        lvA: denom > 0 ? prm.noiseA / denom : 0,
        lvB: denom > 0 ? prm.noiseB / denom : 1,
        kY2: prm.dctLuma ** 2, kC2: prm.dctChroma ** 2,
        wbR: prm.wb[0], wbG: prm.wb[1], wbB: prm.wb[2],
        darkLevel: prm.dctDarkLevel, darkCap: prm.dctDarkCap, darkLuma: prm.dctDarkLuma,
      };
      const gx2 = cdiv(cdiv(d.nx, 2), 4), gy2 = cdiv(cdiv(d.ny, 2), 4);
      for (const entry of ['lk_dct_y', 'lk_dct_u', 'lk_dct_v']) {
        for (const py of [0, 1]) {
          for (const px of [0, 1]) {
            dctEnc.add(entry, [{ buffer: z.buf }, { buffer: x.buf }, { buffer: ns.buf },
              { buffer: env.iw.buf }, { buffer: env.nv.buf }, { buffer: dctParams({ ...d, py, px }) }],
              gx2, gy2, 1);
          }
        }
      }
      dctEnc.add('lk_dct_yuv', [{ buffer: x.buf }, { buffer: dctParams({ ...d, py: 0, px: 0 }) }],
        cdiv(W / 4, 16), cdiv(H, 16), 1);
      dctEnc.flush();

      // mean-preserve the prior's output on the GPU (x += lowpass²(z − x))
      const bp = packUniforms(['i32', 'i32', 'i32', 'i32'], [W, H, MEAN_PRESERVE, 0]);
      const bpV = packUniforms(['i32', 'i32', 'i32', 'i32'], [W, H, MEAN_PRESERVE, 1]);
      enc.add('lk_dzsub', [{ buffer: z.buf }, { buffer: x.buf }, { buffer: dz.buf },
        { buffer: packUniforms(['u32'], [HR]) }], cdiv(HR, 256), 1, 1);
      enc.add('lk_boxblur', [{ buffer: dz.buf }, { buffer: dzb.buf }, { buffer: bp }],
        cdiv(W, 16), cdiv(H, 16), 3);
      enc.add('lk_boxblur', [{ buffer: dzb.buf }, { buffer: dz.buf }, { buffer: bpV }],
        cdiv(W, 16), cdiv(H, 16), 3);
      enc.add('lk_boxblur', [{ buffer: dz.buf }, { buffer: dzb.buf }, { buffer: bp }],
        cdiv(W, 16), cdiv(H, 16), 3);
      enc.add('lk_boxblur', [{ buffer: dzb.buf }, { buffer: dz.buf }, { buffer: bpV }],
        cdiv(W, 16), cdiv(H, 16), 3);
      enc.add('lk_dadd', [{ buffer: dz.buf }, { buffer: x.buf },
        { buffer: packUniforms(['u32'], [HR]) }], cdiv(HR, 256), 1, 1);
    }
    enc.flush();
  }
  if (prof) prof.loopMs = performance.now() - tLoop;

  // ---- equalization map from the FINAL weights (also without the prior) ----
  // ns = sqrt(0.8 / rho) per HR pixel, rho = weighted / plain coverage — the
  // per-pixel noise factor of the prior's equalization AND the gate of
  // finishLook's Bayer-site notch ("each Bayer site measured by a different
  // subset of frames"). Without the prior it was never computed, so the
  // notch was dead in the default prior-off path. Weights predate the last
  // motion refinement (sub-pixel); the map is a smooth per-pixel gate, so
  // the one-step staleness is immaterial — the in-loop prior path has the
  // same character.
  if (!nsUsed && prm.equalizeNoise && robOn > 0.5) {
    const eq = new LkBatcher(gpu);
    eq.add('lk_scatter', [{ buffer: wvb.buf }, { buffer: p }, { buffer: acc2.buf },
      { buffer: dloc.buf }, { buffer: P({ mode: 0 }) }], gridLR[0], gridLR[1], K);
    eq.add('lk_zstep', [{ buffer: cw.buf }, { buffer: x.buf }, { buffer: acc2.buf },
      { buffer: P({ mode: 1 }) }], gridHR1);
    eq.add('lk_nscale', [{ buffer: cov.buf }, { buffer: cw.buf }, { buffer: ns.buf },
      { buffer: P({}) }], cdiv(cdiv(HN * HN, 4), 64), 1, 1);
    eq.flush();
    nsUsed = true;
  }

  // ---- final readback -------------------------------------------------
  // No prior on: the data fit z IS the result (the C++ copies x = z at the
  // scheduled "identity" prior iterations; the last one is the final one).
  if (!prm.prior) {
    const fin = new LkBatcher(gpu);
    fin.copy(z.buf, x.buf, HR * 4);
    fin.flush();
  }
  // ---- finishing on the GPU: finishLook's Bayer-period notch section --
  // Chroma notch (period 1 + site scale) and the noise-gated luma notch,
  // plus the clip-halo keep (pre-notch values restored in the 7×7 halo of
  // clipped pixels — the notches ring around a clipped point and pull the
  // clipped core below clip level). Identical math to finishLook's notch
  // section; the merge runs the remaining CPU parts (grain, shadow chroma,
  // highlight desaturation) via finishLookRest.
  if (env.fin) {
    const b = new LkBatcher(gpu);
    env.nsc.build(b);
    const { wb, site, hotLevel, xpre, halo, hotn } = env.fin;
    b.copy(x.buf, xpre, HR * 4);   // the halo keeps the PRE-notch values
    b.add('lk_hot_count', [{ buffer: x.buf }, { buffer: hotn },
      { buffer: hotParams({ hw: HWn, w: HN, h: HN, level: hotLevel }) }], cdiv(HWn, 256), 1, 1);
    xLuma(b, env.nsc, x.buf, [0.25 * wb[0], 0.5 * wb[1], 0.25 * wb[2]]);
    for (let c = 0; c < 3; c++) xChromaNotch(b, env.nsc, x.buf, c, wb[c], 1);
    if (site > 1) for (let c = 0; c < 3; c++) xChromaNotch(b, env.nsc, x.buf, c, wb[c], site);
    if (nsUsed) {   // luma notch only where frames were rejected (ns gate)
      // like the CPU, L is the luma of the POST-chroma-notch x (the chroma
      // recombination shifts luma by the channel average of the notched C)
      xLuma(b, env.nsc, x.buf, [0.25 * wb[0], 0.5 * wb[1], 0.25 * wb[2]]);
      b.copy(env.nsc.L.buf, env.nsc.Ln.buf, HWn * 4);
      notchPlane(b, env.nsc, env.nsc.Ln.buf, 1);
      b.add('lk_x_lnapply', [{ buffer: x.buf }, { buffer: env.nsc.L.buf }, { buffer: env.nsc.Ln.buf },
        { buffer: ns.buf }, { buffer: lcParams({ hw: HWn, wb0: wb[0], wb1: wb[1], wb2: wb[2] }) }], cdiv(HWn, 256), 1, 1);
    }
    b.flush();
    const hotCount = new Uint32Array(await gpu.readBack(hotn, 4))[0];
    if (hotCount > 0) {
      const hb = new LkBatcher(gpu);
      hb.add('lk_halo_dilate', [{ buffer: xpre }, { buffer: halo },
        { buffer: hotParams({ hw: HWn, w: HN, h: HN, level: hotLevel }) }], cdiv(HN, 16), cdiv(HN, 16), 1);
      hb.add('lk_halo_restore', [{ buffer: xpre }, { buffer: halo }, { buffer: x.buf },
        { buffer: hotParams({ hw: HWn }) }], cdiv(HWn, 256), 1, 1);
      hb.flush();
    }
  }

  const tRb = prof ? performance.now() : 0;
  // inspector diagnostics: the final local motion field and the robust weights
  // of the last data step (what the merge actually used), pooled per local
  // block ON THE GPU (the host pooling read back the full K·n² weight map —
  // 21 MB/tile at K=20 — to produce K·nb means). The kernel's workgroup covers
  // one 16×16 block, so it requires the solver's 16-px localBlock.
  let pooledBuf = null;
  if (prm.diagnostics && B === 16) {
    pooledBuf = gpu.zeros('lkr-wtp', K * nb * 4);
    const pb = new LkBatcher(gpu);
    pb.add('lk_wtpool', [{ buffer: wtb.buf }, { buffer: pooledBuf },
      { buffer: packUniforms(['i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'i32'],
        [n, nbx, nby, B, K, 0, 0, 0]) }], nbx, nby, K);
    pb.flush();
  }
  // one staging map for everything read back (x, z?, ns?, motions, field?,
  // pooled weights?) — each separate readBack was its own submit + mapAsync
  // round trip
  const parts = [{ buf: x.buf, bytes: HR * 4 }];
  if (prm.prior) parts.push({ buf: z.buf, bytes: HR * 4 });
  if (nsUsed) parts.push({ buf: ns.buf, bytes: HN * HN * 4 });
  parts.push({ buf: p, bytes: K * 6 * 4 });
  if (prm.diagnostics) {
    parts.push({ buf: dloc.buf, bytes: K * nb * 8 });
    if (pooledBuf) parts.push({ buf: pooledBuf, bytes: K * nb * 4 });
  }
  const outs = await readBackMany(gpu, parts);
  let idx = 0;
  const xOut = outs[idx++];
  const zOut = prm.prior ? outs[idx++] : xOut;
  const nsOut = nsUsed ? outs[idx++] : null;
  const motionsOut = outs[idx++];
  let fieldOut = null, wtOut = null;
  if (prm.diagnostics) {
    fieldOut = outs[idx++];
    if (pooledBuf) wtOut = outs[idx++];
  }
  pooledBuf?.destroy();
  // host pooling fallback when localBlock ≠ the pooling kernel's 16-px blocks
  if (prm.diagnostics && !wtOut) {
    wtOut = new Float32Array(K * nb);
    const wtFull = new Float32Array(await gpu.readBack(wtb.buf, LRK * 4));
    for (let k = 0; k < K; k++)
      for (let by = 0; by < nby; by++)
        for (let bx = 0; bx < nbx; bx++) {
          let acc1 = 0;
          for (let dy = 0; dy < B; dy++) {
            const row = (k * n + by * B + dy) * n + bx * B;
            for (let dx = 0; dx < B; dx++) acc1 += wtFull[row + dx];
          }
          wtOut[(k * nby + by) * nbx + bx] = acc1 / (B * B);
        }
  }

  if (prof) prof.readbackMs = performance.now() - tRb;

  // y and p are plain GPUBuffers (storageFromData), the rest are Planes
  y.destroy();
  p.destroy();
  for (const b of [z, x, z0, acc, acc2, cov, cw, ns, rr, rrt, rwb, wtb, wvb,
    wrawb, wtr, ebuf, wmtmp, rwt2, tdetb, tdrow, dloc, dtmp, part, blk, dz, dzb]) b.buf.destroy();

  return { x: xOut, z: zOut, ns: nsOut, motions: motionsOut, L: env.L, priorCalls, field: fieldOut, wtBlocks: wtOut, profile: prof };
}

// Copy several storage buffers into ONE staging buffer and map it once —
// every separate readBack was its own submit + mapAsync round trip. Returns
// Float32Array views over a single copied ArrayBuffer (bytes must be and
// stay multiples of 4).
async function readBackMany(gpu, parts) {
  const dev = gpu.device;
  let total = 0;
  const offs = [];
  for (const pt of parts) { offs.push(total); total += pt.bytes; }
  const staging = dev.createBuffer({
    label: 'lkr-readback', size: Math.max(16, total),
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  const enc = dev.createCommandEncoder({ label: 'lkr-readback' });
  for (let i = 0; i < parts.length; i++)
    enc.copyBufferToBuffer(parts[i].buf, 0, staging, offs[i], parts[i].bytes);
  dev.queue.submit([enc.finish()]);
  await staging.mapAsync(GPUMapMode.READ);
  const all = staging.getMappedRange().slice(0);
  staging.unmap();
  staging.destroy();
  return parts.map((_, i) => new Float32Array(all, offs[i], parts[i].bytes >> 2));
}

/**
 * LK-Reloaded align+merge. Same signature as the other merge modules.
 */
export async function alignMergeLkr(gpu, frames, options, onProgress) {
  const t0 = performance.now();
  const nImages = frames.length;
  const { width: W, height: H } = frames[0];
  if (W % 2 || H % 2) throw new Error(`LK-Reloaded needs even frame dimensions, got ${W}×${H}`);
  const s = Math.max(1, Math.min(2, Math.round(options.zoom ?? 1)));
  const prior = options.dctPrior === true;   // off by default — the desktop CLI's default; the prior trades detail for spatial denoise

  // CFA repeat-cell width (2 Bayer / 6 X-Trans) and the row-major per-position
  // color table (mosaic² entries, 0=R 1=G 2=B). The solver's forward model is
  // color-blind beyond this table: LR sample (i, j) reads the HR plane OF ITS
  // OWN COLOR (the paper's U = D·B·W on any mosaic).
  const mosaic = frames[0].mosaic ?? 2;
  const cfa = Array.isArray(frames[0].cfa) && frames[0].cfa.length === mosaic * mosaic
    ? frames[0].cfa : [0, 1, 1, 2];
  const black = frames[0].blackLevel;
  const white = frames[0].whiteLevel > 0 ? frames[0].whiteLevel : 65535;
  // luminance weights use the as-shot gains unless the samples are already
  // white-balanced in-file (sNEF etc.)
  const wbRaw = frames[0].whiteBalance;
  const wb = (wbRaw && !frames[0].whiteBalanceApplied) ? [wbRaw[0], 1, wbRaw[2]] : [1, 1, 1];

  // per-channel mean black pedestal for the output DNG (like the SR path)
  const blackSum = [0, 0, 0], blackCnt = [0, 0, 0];
  for (let i = 0; i < mosaic * mosaic; i++) {
    const c = Math.min(2, Math.max(0, cfa[i] | 0));
    blackSum[c] += black[i]; blackCnt[c] += 1;
  }
  const black3 = blackSum.map((v, c) => v / Math.max(1, blackCnt[c]));
  // The tile load normalizes samples against the PER-CHANNEL black pedestal —
  // the same convention the linear-RGB output inverts (out = black3[chan] +
  // z·(white − black3[chan])) and the same argument as the ws scale below:
  // normalizing against per-POSITION blacks instead would bake the position
  // variation (black[cell] − black3[chan]) into the solved image as a
  // CFA-pattern offset. Real files vary little per position; the residual
  // per-position offset folds into the robustness model like any FPN.
  const loadBlack = Array.from({ length: mosaic * mosaic }, (_, cell) =>
    black3[Math.min(2, Math.max(0, cfa[cell] | 0))]);
  // Per-position white-scale denominators for the tile load: black is
  // subtracted per CHANNEL, and scaled per channel so the two green cells
  // (blackLevel[1] vs [2] often differ slightly on Bayer) normalize
  // identically — otherwise the solver sees a static site-scale green gain
  // checker, and the output stage's black3 + x·(white − black3[c]) (5g) is
  // not the exact inverse of the load (the residual per-channel scale is
  // absorbed by WB).
  const ws = Array.from({ length: mosaic * mosaic }, (_, cell) =>
    Math.max(1, white - black3[Math.min(2, cfa[cell] | 0)]));

  // ---- 1) the burst's own noise fit (whole reference frame) ------------
  onProgress?.({ stage: 'noise', frame: 0, total: nImages });
  const refNorm = new Float32Array(W * H);
  {
    const data = frames[0].data;
    for (let y = 0; y < H; y++) {
      const row = y * W;
      const ry = (y % mosaic) * mosaic;
      for (let xx = 0; xx < W; xx++) {
        const cell = ry + (xx % mosaic);
        refNorm[row + xx] = (data[row + xx] - loadBlack[cell]) / ws[cell];
      }
    }
  }
  const sigma = Math.max(noiseSigma(refNorm, H, W, cfa, mosaic), 1e-6);
  const { a: noiseA, b: noiseB } = noiseAB(refNorm, H, W, cfa, mosaic);
  // Degenerate fit (too few unclipped flat blocks): fall back to the
  // level-independent MAD sigma as read noise.
  let noiseBFit = noiseB;
  if (noiseA <= 0 && noiseB < 0.25 * sigma * sigma) noiseBFit = sigma * sigma;
  // auto look level 0 (clean daylight) .. 1 (night) from the noise model at
  // mid-grey; blends the robustness / equalization / prior endpoints.
  const sl = noiseA > 0 ? Math.sqrt(noiseA * 0.18 + noiseBFit) : sigma;
  const look = Math.min(1, Math.max(0, (Math.log(Math.max(sl, 1e-6)) - Math.log(0.0025))
    / (Math.log(0.012) - Math.log(0.0025))));
  const priorGain = (LOOK_DAY_PRIOR + look * (LOOK_NIGHT_PRIOR - LOOK_DAY_PRIOR))
    * lkrPriorScale(options.noiseReduction);
  const robustK = ROBUST_K_DAY + look * (ROBUST_K_NIGHT - ROBUST_K_DAY);
  const robustPow = ROBUST_POW_DAY + look * (ROBUST_POW_NIGHT - ROBUST_POW_DAY);
  const equalizeStrength = EQUALIZE_DAY + look * (EQUALIZE_NIGHT - EQUALIZE_DAY);
  const shadowChroma = SHADOW_CHROMA * (1 - look);
  const localLambda = Math.min(5, LOCAL_LAMBDA * Math.max(1, (sl / 0.0025) ** 2));

  // ---- 2) per-frame exposure gain (AE steps inside a burst) ------------
  const bin = Math.max(W, H) >= 2048 ? 4 : 2;
  const gw = Math.floor(W / bin), gh = Math.floor(H / bin);
  const gain = new Array(nImages).fill(1.0);
  {
    const refGrey = binnedGrey(frames[0].data, W, 0, 0, gw, gh, bin, loadBlack, white, mosaic);
    const mref = greyMedian(refGrey);
    if (mref > 0) {
      for (let k = 1; k < nImages; k++) {
        const mg = greyMedian(binnedGrey(frames[k].data, W, 0, 0, gw, gh, bin, loadBlack, white, mosaic));
        if (mg > 0) {
          const gk = mref / mg;
          if (gk > 0.8 && gk < 1.25 && Math.abs(gk - 1.0) > 0.002) gain[k] = gk;
        }
      }
    }
  }

  // ---- 3) coarse alignment: block-matching grids → per-frame affines ---
  onProgress?.({ stage: 'coarse-align', frame: 0, total: nImages });
  const { tileSize, searchDistance } = options;
  // the pyramid BASE is the frame downscaled by the mosaic width (Swift's
  // downscale_factor_array[0]) — level-0 px = mosaic sensor px. gridGeom's
  // paddedW/paddedH carry the PADDED SENSOR dims (the warp's normalized-span
  // node centers and the seed helpers need sensor units, not level-0 units).
  const alignment = deriveAlignmentSetup(W, H, tileSize, searchDistance, mosaic);
  const { padX, padY } = alignment;
  const downscale0 = alignment.downscaleFactorArray[0];
  const gridGeom = {
    ...alignmentGridGeometry(
      Math.floor((W + 2 * padX) / downscale0), Math.floor((H + 2 * padY) / downscale0),
      alignment.downscaleFactorArray, alignment.tileSizeArray),
    paddedW: W + 2 * padX,
    paddedH: H + 2 * padY,
  };
  const { nTilesX, nTilesY, downscale, halfTile } = gridGeom;
  // halfTile = the warp kernel's node-pitch parameter in sensor px (tileSize for
  // Bayer; the X-Trans tile WIDTH 6·tileSize — the seed helpers place node
  // centers per warp_bayer/warp_xtrans via gridNodes, not from this alone);

  // how far the pyramid matcher's flows are allowed to seed the local field:
  // the full alignment range (bounded), so large local motion reaches the
  // solver instead of being left to the ±1 px Gauss-Newton steps.
  const localSeedMax = Math.max(4, Math.min(searchDistance,
    Number.isFinite(options.localSeedMax) ? options.localSeedMax : 32));
  // Huber scale for the sub-pixel grid refinement (normalized grey units):
  // a few × the burst noise, clamped so both silent and noisy bursts behave.
  const refineHuber = Math.min(0.05, Math.max(0.004, 4 * sigma));

  const median3 = (v) => v.sort((a, b) => a - b)[4];
  const compBlackMean = (f) => f.blackLevel.reduce((p, q) => p + q, 0) / f.blackLevel.length;
  // Sub-pixel refinement of one frame's integer grid (see lk_grid_refine):
  // GN translation steps of each node's tile window against that frame's
  // level-0 pyramid plane, seeded at the integer flows. Returns float texels.
  // A 3×3 component-wise median runs first: under noise the pyramid's integer
  // argmin flips by ±1 texel on a fraction of nodes, and Gauss-Newton only
  // polishes the basin it lands in — the neighbourhood consensus outvotes the
  // isolated flips (a genuine motion edge two-plus nodes wide survives).
  // cpIn: a prepared padded plane for this frame the caller already uploaded
  // (the fresh-align path reuses the alignment search's upload — the frame
  // otherwise went up to the GPU twice per comparison frame).
  const refineGrid = async (tex, frameIdx, refL0, cpIn = null) => {
    const w = nTilesX, h = nTilesY;
    const med = tex instanceof Float32Array ? tex : new Int32Array(tex.length);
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
    const cp = cpIn ?? await prepareFrame(gpu, frames[frameIdx], padX, padY);
    const compL0 = avgPool(gpu, cp, downscale, compBlackMean(frames[frameIdx]));
    if (!cpIn) cp.buf.destroy();
    const gridBuf = gpu.storageFromData('lkr-grid-int', med);
    const out = new Plane(gpu.zeros('lkr-grid-sp', nTilesX * nTilesY * 8), nTilesX, nTilesY);
    gpu.dispatch('lk_grid_refine',
      [{ buffer: refL0.buf }, { buffer: compL0.buf }, { buffer: gridBuf }, { buffer: out.buf },
       { buffer: packUniforms(['i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'f32'],
         [refL0.w, refL0.h, nTilesX, nTilesY, alignment.tileSizeArray[0], 3, refineHuber]) }],
      [nTilesX, nTilesY, 1]);
    const f = new Float32Array(await gpu.readBack(out.buf, nTilesX * nTilesY * 8));
    out.buf.destroy();
    compL0.buf.destroy();
    gridBuf.destroy();
    return f;
  };

  const grids = new Array(nImages).fill(null);
  let alignMs = 0;
  {
    const ta = performance.now();
    const prealigned = options.prealigned ?? null;
    // the refinement matches against the reference's level-0 pyramid plane
    const refPadded = await prepareFrame(gpu, frames[0], padX, padY);
    const refL0 = avgPool(gpu, refPadded, downscale, compBlackMean(frames[0]));
    refPadded.buf.destroy();
    if (prealigned) {
      // the inspection already aligned every frame on the same grid geometry
      for (let f = 1; f < nImages; f++) {
        const pre = prealigned[f];
        if (!pre) throw new Error('LK-Reloaded: incomplete prealigned grid set');
        if (pre.w !== nTilesX || pre.h !== nTilesY) {
          throw new Error(`LK-Reloaded: prealigned grid ${pre.w}×${pre.h} does not match the derived tile grid ${nTilesX}×${nTilesY}`);
        }
        grids[f] = pre.texels;
      }
    } else {
      const refPyramid = [refL0];
      let cur = refL0;
      for (let i = 1; i < alignment.downscaleFactorArray.length; i++) {
        const b1 = blurPlane(gpu, cur, 2, 1);
        cur = avgPool(gpu, b1, alignment.downscaleFactorArray[i], 0.0);
        b1.buf.destroy();
        refPyramid.push(cur);
      }
      for (let f = 1; f < nImages; f++) {
        const cp = await prepareFrame(gpu, frames[f], padX, padY);
        const { warped, alignment: grid32 } = alignTextureEx(gpu, refPyramid, cp, {
          nLevels: alignment.nLevels, downscaleFactorArray: alignment.downscaleFactorArray,
          tileSizeArray: alignment.tileSizeArray, compBlackMean: compBlackMean(frames[f]),
          skipWarp: true,   // the merge only needs the grid; the solver warps itself
        });
        warped?.buf?.destroy();
        const tex = new Int32Array(await gpu.readBack(grid32.buf, nTilesX * nTilesY * 8));
        grid32.buf.destroy();
        grids[f] = await refineGrid(tex, f, refL0, cp);   // cp rides the alignment upload
        cp.buf.destroy();
      }
      for (const p of refPyramid.slice(1)) p.buf.destroy();
    }
    if (options.refineGrids !== false) {
      // refine the integer grids (prealigned path; the fresh path refined
      // inline) — sub-pixel seeds are what the strict robustness stage needs
      for (let f = 1; f < nImages; f++) {
        if (!(grids[f] instanceof Int32Array)) continue;   // already refined
        grids[f] = await refineGrid(grids[f], f, refL0);
      }
    }
    refL0.buf.destroy();
    alignMs = performance.now() - ta;
  }

  // affine per comparison frame: robust LS over the grid's per-node flows
  const affine = new Array(nImages).fill(null);
  for (let f = 1; f < nImages; f++) {
    affine[f] = gridAffineSeed(grids[f], gridGeom, padX, padY);
  }

  // ---- 4) tile schedule ------------------------------------------------
  let tileEdge = Math.min(TILE, W, H);
  tileEdge &= prior && s === 1 ? ~3 : ~1;   // DCT needs H,W % 4 at 1x
  const ov = Math.min(OVERLAP, tileEdge >> 2) & ~1;
  const step = tileEdge - ov;
  const starts = (len) => {
    const v = [];
    if (len <= tileEdge) { v.push(0); return v; }
    for (let p = 0; p + tileEdge < len; p += step) v.push(p);
    v.push(len - tileEdge);
    return v;
  };
  const xs = starts(W), ys = starts(H);
  const jobs = [];
  for (let yi = 0; yi < ys.length; yi++)
    for (let xi = 0; xi < xs.length; xi++)
      jobs.push({ gx: xs[xi], gy: ys[yi], L: xi > 0, R: xi + 1 < xs.length, T: yi > 0, B: yi + 1 < ys.length });

  const outW = s * W, outH = s * H;
  const rgb = new Float32Array(outW * outH * 3);
  const HN = s * tileEdge, ovh = s * ov;
  const wgt = (v, lo, hi) => {
    let w = 1.0;
    if (lo && ovh > 0) w = Math.min(w, (v + 0.5) / ovh);
    if (hi && ovh > 0) w = Math.min(w, (HN - v - 0.5) / ovh);
    return Math.max(w, 1e-4);
  };
  // Per-pixel sum of the feather weights: a row factor times a column factor
  // (the 2-D tile weight is wgt(Y)·wgt(X)), so two small tables capture it —
  // the output is Σ w·x / Σ w (a cross-fade), like lkr_full.cpp's blend +
  // wrow/wcol normalization. Without the division the 32-px seams render at
  // half brightness and the last row/column of tiles (which overlap their
  // neighbour by up to tile−step instead of ov) renders up to 2× bright —
  // the bright H/V bands this port originally shipped with.
  const wrow = new Float64Array(outH), wcol = new Float64Array(outW);
  for (let yi = 0; yi < ys.length; yi++)
    for (let Y = 0; Y < HN; Y++) wrow[s * ys[yi] + Y] += wgt(Y, yi > 0, yi + 1 < ys.length);
  for (let xi = 0; xi < xs.length; xi++)
    for (let X = 0; X < HN; X++) wcol[s * xs[xi] + X] += wgt(X, xi > 0, xi + 1 < xs.length);

  // shared DCT scratch (inverse Hann window + per-block noise level)
  const ny = (HN - 8) / 4 + 1, nx = (HN - 8) / 4 + 1;
  // Inverse-overlap tables. dct_iw is an array<vec4<f32>> in the shader: slot s
  // is floats 4s..4s+3. The luma/colour passes read dct_iw[iy] (row block iy,
  // floats 4iy..4iy+3 = the per-pixel invSums of that pixel row) and
  // dct_iw[ixo + ix] (column block ix) with ixo = HN in SLOTS — so the column
  // table must live at FLOAT offset 4·HN. The port originally wrote it at
  // float offset HN with a (2HN+8)-float buffer, so every column-weight read
  // was out of bounds and returned zero — the OLA store added 0, the prior's
  // output stayed exactly zero, and "DCT prior" only ever ran meanPreserve
  // (the unusable blur). Buffer sized for rows [0..HN) + cols [4HN..5HN).
  const iw = new Plane(gpu.zeros('lkr-iw', (5 * HN + 8) * 4), (5 * HN + 8) / 4, 1);
  const nv = new Plane(gpu.zeros('lkr-nv', ny * nx * 4), nx, ny);
  {
    // inverse Hann overlap sum per row, then per column (vec4 slots)
    const win = [0.03806023, 0.30865828, 0.69134172, 0.96193977, 0.96193977, 0.69134172, 0.30865828, 0.03806023];
    const iwData = new Float32Array(5 * HN + 8);
    const axis = (nLen, blocks, out, off) => {
      const sum = new Float32Array(nLen);
      for (let b = 0; b < blocks; b++)
        for (let i = 0; i < 8; i++) sum[b * 4 + i] += win[i];
      for (let i = 0; i < nLen; i++) out[off + i] = 1 / sum[i];
    };
    axis(HN, ny, iwData, 0);
    axis(HN, nx, iwData, 4 * HN);
    gpu.device.queue.writeBuffer(iw.buf, 0, iwData);
  }
  const zeroHR = new Uint8Array(HN * HN * 12);

  const iterations = Number.isFinite(options.lkrIterations)
    ? Math.max(1, Math.round(options.lkrIterations)) : T_ITERATIONS;
  const prm = {
    T: iterations, zSteps: Z_STEPS,
    priorAt: prior ? [1, 3, 5, 7] : [],
    prior,
    sigmaNoise: sigma, sigmaMax: SCHEDULE_MAX * sigma, sigmaEnd: SCHEDULE_END * sigma,
    lam: 1.0, stepScale: STEP_SCALE,
    refineMotion: options.motionRefine !== false, motionEvery: MOTION_EVERY, motionWarmup: MOTION_WARMUP,
    robust: true, robustK, robustPow, robustTau: ROBUST_TAU, robustSpread: ROBUST_SPREAD,
    temporalK: TEMPORAL_K, temporalTau: TEMPORAL_TAU,
    equalizeNoise: true, equalizeStrength,
    // HF-only data term (see lk_rhf). EXPERIMENT — default OFF: measured on
    // the synthetic harness (test/lkr.checkerboard.mjs C3b-e), the frame-
    // brightness-correlated checker is only ~0.03-0.12 DN of the -0.4..-0.5
    // DN luma site pattern (C0, identical frames, shows -0.40: the rest is
    // phase-model error intrinsic to site sampling). Making the data term
    // LF-blind lets the start image's own luma site error (x is the LF
    // anchor) through unopposed: the checker FLIPPED to +0.64..+0.75 DN.
    // detailCorr rose 0.42 -> 0.49 (more detail) — a future version that
    // anchors LF to a merged, gain-compensated average instead of x may
    // yet turn this into a win; kept for that experiment.
    splitHF: options.lkrSplitHF === true,
    localBlock: LOCAL_BLOCK, localLambda, localFloor: LOCAL_FLOOR,
    meanPreserveR: MEAN_PRESERVE,
    notch: options.lkrNotch !== false, grain: 0.0, clip: CLIP, highlightDesat: true, shadowChroma, shadowBoost: 0.0,
    priorGain, dctLuma: DCT_LUMA, dctChroma: DCT_CHROMA,
    dctDarkLevel: DCT_DARK_LEVEL, dctDarkCap: DCT_DARK_CAP, dctDarkLuma: DCT_DARK_LUMA,
    noiseA, noiseB: noiseBFit, sigma, look, wb, cfa, mosaic, gain,
  };

  // Shared GPU scratch for the notch kernels (start-image site-chroma clean
  // + finishLook's chroma/luma notches): ~800 ms/tile of notchBayerPeriod
  // host loops replaced by ~2 ms of GPU dispatches.
  const nsc = makeNotchScratch(gpu, HN, s);
  // finishLook's notch section runs on the GPU inside solveTile; the clip-
  // halo keep needs the pre-notch tile, the dilated hot mask and the hot
  // count (allocated once here, reused by every tile). The whole notch
  // family (start-image site-chroma clean, chroma notch, noise-gated luma
  // notch) is BAYER-SPECIFIC finishing: it treats period-1/period-s carrier
  // energy in each chroma plane as CFA artifact — true where every color is
  // sampled on a regular half-density lattice, but on X-Trans each color's
  // solved plane legitimately carries carrier-frequency structure (its sites
  // are irregular), and the notch measurably damages the result. X-Trans
  // finishes without the notch section (grain/shadow-chroma/desat stay).
  const fin = prm.notch && mosaic === 2 ? {
    wb, site: s, hotLevel: 0.92 * prm.clip,
    xpre: gpu.makeBuffer('lkr-xpre', 3 * HN * HN * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC),
    halo: gpu.makeBuffer('lkr-halo', HN * HN * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC),
    hotn: gpu.makeBuffer('lkr-hotn', 16, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC),
  } : null;

  // per-tile scratch reused across tiles
  const tileFrames = new Float32Array(nImages * tileEdge * tileEdge);
  // (the k ≥ 1 slices stay uninitialized on the GPU-load path — lk_load
  // writes the solver's y directly; the host only fills the reference slice
  // for the CPU start image)
  const motions = new Float32Array(nImages * 6);
  const nblocks = cdiv(tileEdge, LOCAL_BLOCK);
  const dlocInit = new Float32Array(nImages * nblocks * nblocks * 2);
  let priorMsTotal = 0;
  let maxL = 0;
  let lastMotions = null;
  // per-tile solver diagnostics for the inspector's LK-Reloaded alignment /
  // robustness views (final affine per frame, final local field, pooled weights)
  const nTiles = jobs.length;
  const diag = {
    W, H, s, tileEdge, block: LOCAL_BLOCK, nblocks,
    xs, ys,
    tiles: jobs.map((j) => ({ gx: j.gx, gy: j.gy })),
    affine: new Float32Array(nTiles * nImages * 6),
    dloc: new Float32Array(nTiles * nImages * nblocks * nblocks * 2),
    wt: new Float32Array(nTiles * nImages * nblocks * nblocks),
    // the coarse seeds this solve started from (seed affine per frame + the
    // first tile's local-field seed) — what the grid→affine/field pipeline
    // produced before the solver's own Gauss-Newton touched anything
    seedAffine: new Float32Array(nImages * 6),
    seedDloc: new Float32Array(nImages * nblocks * nblocks * 2),
    grids,   // the refined coarse-alignment grids (level-0 texels, float)
  };
  for (let k = 1; k < nImages; k++)
    if (affine[k]) diag.seedAffine.set(affine[k], k * 6);

  // Full-frame packed raw buffers (two 16-bit samples per u32, a zero-copy
  // view over each frame's Uint16Array): the burst uploads to the GPU ONCE,
  // and every tile's K frame crops load on the GPU (lk_load) instead of the
  // host re-reading K·n² samples and re-uploading K·n² floats per tile —
  // the dominant K-linear cost at 20+ frames. Gated by a total-size budget
  // (K full frames live on the GPU in addition to the JS copies) and by
  // 4-byte alignment of the source buffers (u32 packing view).
  const frameBytes = W * H * 2;
  const GPU_FRAME_BUDGET = 1.5e9;
  const gpuLoad = nImages > 1
    && frameBytes * nImages <= GPU_FRAME_BUDGET
    && frames.every((f) => (f.data.byteOffset & 3) === 0 && f.data.byteLength >= frameBytes);
  const rawBufs = gpuLoad
    ? frames.map((f) => gpu.storageFromData('lkr-raw', new Uint32Array(f.data.buffer, f.data.byteOffset, (W * H) >> 1)))
    : null;

  // ---- 5) tiles --------------------------------------------------------
  // One tile in flight: while the GPU drains tile N's HQS solve, the host
  // prepares tile N+1 (load, start image, motion seeds), then finishes tile
  // N (shadow weight, FinishLook, feather blend) while the GPU works on N+1.
  // Tiles are independent (own scratch, own output region, every tile's GPU
  // work ordered before its own readbacks), so the overlap changes no
  // results — tiles still blend in deterministic job order.
  const prepTile = (ji) => {
    const tt = performance.now();
    const job = jobs[ji];
    const { gx, gy } = job;
    const prof = options.profile ? {} : null;
    // 5a. load + normalize the K tile crops (clipped samples stay clipped).
    // GPU path: one lk_load dispatch per frame (per-frame bind groups — WGSL
    // cannot index bindings dynamically), each reading that frame's crop from
    // the pre-uploaded full-frame buffer; only the reference tile stays on the
    // host (the CPU start image needs it).
    const tLoad0 = performance.now();
    const loadSlice = (k) => {
      const data = frames[k].data;
      const base = k * tileEdge * tileEdge;
      const gk = gain[k];
      for (let i = 0; i < tileEdge; i++) {
        const y = gy + i;
        const row = y * W;
        const ry = (y % mosaic) * mosaic;
        for (let j = 0; j < tileEdge; j++) {
          const x = gx + j;
          const cell = ry + (x % mosaic);
          const v = (data[row + x] - loadBlack[cell]) / ws[cell];
          tileFrames[base + i * tileEdge + j] = v >= CLIP ? 1.0 : v * gk;
        }
      }
    };
    let yBuf = null;
    if (rawBufs) {
      loadSlice(0);
      const nEdge = tileEdge;
      yBuf = gpu.zeros('lkr-y', nImages * nEdge * nEdge * 4);
      const enc = new LkBatcher(gpu);
      for (let k = 0; k < nImages; k++) {
        enc.add('lk_load', [{ buffer: rawBufs[k] }, { buffer: yBuf },
          { buffer: lkLoadParams({ W, H, gx, gy, n: nEdge, k,
            black0: loadBlack[0], black1: loadBlack[1], black2: loadBlack[2], black3: loadBlack[3],
            ws0: ws[0], ws1: ws[1], ws2: ws[2], ws3: ws[3], gain: gain[k], clip: CLIP,
            mosaic, black: loadBlack, ws }) }],
          cdiv(nEdge, 16), cdiv(nEdge, 16), 1);
      }
      enc.flush();
    } else {
      for (let k = 0; k < nImages; k++) loadSlice(k);
    }
    const loadMs = performance.now() - tLoad0;
    // 5b. start image: coherent MHC (or bilinear) of the reference tile.
    // MHC's directional green stage assumes the Bayer 2x2 structure (±1
    // neighbors of a non-green site are green — true only there); X-Trans
    // starts from the generalized normalized-convolution demosaic instead
    // (a smooth initialization is fine: the data term drives the detail).
    const tInit0 = prof ? performance.now() : 0;
    const startRGB = mosaic === 2 && prm.mhcInit !== false
      ? mhcCoherent(tileFrames.subarray(0, tileEdge * tileEdge), tileEdge, tileEdge, cfa)
      : demosaicBilinear(tileFrames.subarray(0, tileEdge * tileEdge), tileEdge, tileEdge, cfa, mosaic, gx, gy);
    const initImage = upsampleBilinear(startRGB, 3, tileEdge, tileEdge, s);
    // The start image's SITE-SCALE chroma is cleaned on the GPU inside
    // solveTile (lk_x_* / lk_notch_* kernels): with zero-ish subpixel motion
    // every frame's sample lands exactly on its own CFA site, so the
    // complementary sites of each chroma plane carry no data term and hold
    // this demosaic's Bayer-phase chroma error for the whole solve — the
    // green/magenta site checker. Chroma only: the luma site scale is real
    // measured detail. (Was notchBayerPeriod host loops here.)

    if (prof) prof.initMs = performance.now() - tInit0;
    // 5c. motions: the frame's global affine re-expressed in tile coords
    // (t' = A o + t - o), like lkr_full.cpp's per-tile setup.
    const tSeed0 = prof ? performance.now() : 0;
    for (let k = 0; k < nImages; k++) {
      if (k === 0 || !affine[k]) {
        motions.set([1, 0, 0, 0, 1, 0], k * 6);
      } else {
        const A = affine[k];
        const tx = A[0] * gx + A[1] * gy + A[2] - gx;
        const ty = A[3] * gx + A[4] * gy + A[5] - gy;
        motions.set([A[0], A[1], tx, A[3], A[4], ty], k * 6);
      }
    }
    // 5d. local-field seed from the block grid residuals (replaces the
    // desktop's per-tile LkAffine pre-refinement; solver GN does the rest).
    dlocInit.fill(0);
    if (LOCAL_BLOCK > 0) {
      for (let k = 1; k < nImages; k++) {
        const seed = localFieldSeed(grids[k], affine[k], gridGeom,
          { gx, gy, tileEdge, block: LOCAL_BLOCK, padX, padY, localSeedMax, nblocks });
        dlocInit.set(seed, k * nblocks * nblocks * 2);
        if (ji === 0) diag.seedDloc.set(seed, k * nblocks * nblocks * 2);
      }
    }

    if (prof) prof.seedMs = performance.now() - tSeed0;
    return { ji, job, prof, tt, initImage, yBuf, loadMs };
  };

  const startSolve = (env) => {
    env.tSolve0 = performance.now();
    return solveTile(gpu, {
      tileFrames, initImage: env.initImage, motions, dlocInit, yBuf: env.yBuf,
      K: nImages, n: tileEdge, s,
      prm: { ...prm, mhcInit: true, diagnostics: options.diagnostics !== false },
      zeroHR,
      iw, nv,
      nsc, fin,
      // the start image's site-chroma clean is a BAYER-MHC fix (its directional
      // interpolation leaves a Bayer-phase chroma checker at the site scale);
      // the X-Trans start is a green-based interpolation whose chroma is smooth,
      // and the notch measurably damages that start (the anchor then bakes the
      // damage into the solve)
      cleanInit: mosaic === 2,
      profile: env.prof,
    });
  };

  const finishBlend = (env, res) => {
    const { ji, job, prof, tt } = env;
    const { gx, gy } = job;
    if (prof) prof.solveMs = performance.now() - env.tSolve0;
    maxL = Math.max(maxL, res.L);
    priorMsTotal += res.priorCalls;
    lastMotions = res.motions;
    diag.affine.set(res.motions, ji * nImages * 6);
    if (res.field) diag.dloc.set(res.field, ji * nImages * nblocks * nblocks * 2);
    if (res.wtBlocks) diag.wt.set(res.wtBlocks, ji * nImages * nblocks * nblocks);

    // 5f. finishing: shadow weight from the final data fit, then the
    // FinishLook remainder (its Bayer-period notch section ran on the GPU
    // inside solveTile — lk_notch_* / lk_x_* kernels)
    const tFin0 = prof ? performance.now() : 0;
    const shadow = shadowWeight(res.z, HN, HN, { noiseA, noiseB: noiseBFit, wb });
    const nsHR = res.ns ? unpackNs(res.ns, HN * HN) : null;
    finishLookRest(res.z, res.x, HN, HN, {
      notch: prm.notch, grain: prm.grain, clip: prm.clip, highlightDesat: prm.highlightDesat,
      shadowChroma: prm.shadowChroma, shadowBoost: prm.shadowBoost, wb,
      equalizeStrength, site: s,
    }, nsHR, shadow);
    if (prof) prof.finishMs = performance.now() - tFin0;

    // 5g. feather-blend into the output (raw code units: the DNG's per-
    // channel black pedestal is re-added here, once)
    const tBlend0 = prof ? performance.now() : 0;
    const HWt = HN * HN;
    for (let Y = 0; Y < HN; Y++) {
      const wy = wgt(Y, job.T, job.B);
      const oyy = s * gy + Y;
      if (oyy < 0 || oyy >= outH) continue;
      const orow = oyy * outW;
      for (let X = 0; X < HN; X++) {
        const oxx = s * gx + X;
        if (oxx < 0 || oxx >= outW) continue;
        const w = wy * wgt(X, job.L, job.R);
        const i = Y * HN + X;
        const o = (orow + oxx) * 3;
        rgb[o] += w * (black3[0] + res.x[i] * (white - black3[0]));
        rgb[o + 1] += w * (black3[1] + res.x[HWt + i] * (white - black3[1]));
        rgb[o + 2] += w * (black3[2] + res.x[2 * HWt + i] * (white - black3[2]));
      }
    }
    if (prof) prof.blendMs = performance.now() - tBlend0;
    onProgress?.({
      stage: 'lkr', frame: ji + 1, total: jobs.length,
      // field-compatible with the other merges' per-frame progress log
      // (prepare = tile load+normalize, align = coarse affine, merge = solve+finish)
      timings: { prepareMs: env.loadMs, alignMs: 0, mergeMs: performance.now() - tt - env.loadMs, totalMs: performance.now() - tt, phases: prof },
    });
  };

  // prime the pipeline: prep + submit tile 0, then per tile — prep N+1
  // while N's GPU work drains, await N, submit N+1, finish N
  let cur = prepTile(0);
  let solvePromise = startSolve(cur);
  for (let ji = 0; ji < jobs.length; ji++) {
    const nxt = ji + 1 < jobs.length ? prepTile(ji + 1) : null;
    const res = await solvePromise;
    if (nxt) solvePromise = startSolve(nxt);
    finishBlend(cur, res);
    cur = nxt;
  }

  iw.buf.destroy();
  nv.buf.destroy();
  nsc.destroy();
  if (fin) { fin.xpre.destroy(); fin.halo.destroy(); fin.hotn.destroy(); }
  if (rawBufs) for (const b of rawBufs) b.destroy();

  // ---- 5h. normalize by the total feather weight (Σ w·x / Σ w) ---------
  for (let y = 0; y < outH; y++) {
    const wr = wrow[y];
    const orow = y * outW;
    for (let x = 0; x < outW; x++) {
      const inv = 1 / (wr * wcol[x] || 1);
      const o = (orow + x) * 3;
      rgb[o] *= inv; rgb[o + 1] *= inv; rgb[o + 2] *= inv;
    }
  }

  // ---- 6) output: clamp to 16-bit raw code units -----------------------
  const pixels = new Uint16Array(outW * outH * 3);
  const lim = Math.min(white, 65535);
  for (let i = 0; i < pixels.length; i++) {
    pixels[i] = Math.max(0, Math.min(lim, Math.round(rgb[i])));
  }

  // per-frame motion summary for the log (mean |t| of the final affines of
  // the last-solved tile)
  const motionSummary = [];
  if (lastMotions) {
    for (let k = 1; k < nImages; k++) {
      const o = k * 6;
      motionSummary.push({ tx: lastMotions[o + 2], ty: lastMotions[o + 5] });
    }
  }

  const tEnd = performance.now();
  return {
    width: outW,
    height: outH,
    pixels,
    timings: {
      prepareMs: 0,
      alignMs,
      finalizeMs: tEnd - t0,
      totalMs: tEnd - t0,
      frames: [],
    },
    zoom: s,
    noise: { sigma, a: noiseA, b: noiseBFit, look, L: maxL },
    params: {
      iterations: prm.T, zSteps: prm.zSteps, prior, localBlock: prm.localBlock,
      tiles: jobs.length, tile: tileEdge, overlap: ov, priorCalls: priorMsTotal,
      robustK, equalizeStrength, priorGain,
    },
    motions: motionSummary,
    lkrDiagnostics: options.diagnostics !== false ? diag : undefined,
    // solver-warped content thumbnails (the LKR equivalent of the Warped view)
    lkrWarped: options.diagnostics !== false ? buildLkrWarpedThumbnails(diag, frames) : undefined,
  };
}

// Unpack the vec4-packed per-pixel noise map to a plain HN*HN array.
function unpackNs(packed, count) {
  const out = new Float32Array(count);
  for (let q = 0; q * 4 < count; q++) {
    const b = q * 4;
    for (let t = 0; t < 4 && b + t < count; t++) out[b + t] = packed[q * 4 + t];
  }
  return out;
}
