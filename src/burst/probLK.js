// Probabilistic pyramidal Lucas-Kanade (PLK), adapted from Wang & Micheli,
// "Probabilistic Pyramidal Optical Flow via Iterated Extended Kalman
// Filtering over Image Resolutions" (arXiv:2611.39873).
//
// The paper reinterprets pyramidal LK recursion as an iterated extended
// Kalman filter over resolution levels: each flow state carries a 2x2
// covariance; the coarse-level posterior propagates to the finer level as
// the prior (inflated by isotropic process noise omega*I), and the
// measurement update runs in information form
//
//   Y_post = Y_prior + H^T R^-1 H,   y_post = y_prior + H^T R^-1 z
//
// where H rows are image gradients (brightness-constancy linearization)
// and z the pseudomeasurement. Where the image has no detail, H ~ 0, the
// measurement contributes ~nothing, and the posterior defaults to the
// prior instead of chasing noise — exactly the failure mode of plain
// pyramid block matching in dark / out-of-focus areas, where any shift
// scores equally and noise picks a nonsense winner. The aperture case
// falls out of the 2x2 geometry: the normal component (large Hessian
// eigenvalue) updates from data, the tangential component stays prior.
//
// Adaptations to this repo (deviations from the paper, deliberate):
//  * State is per alignment TILE (the repo's grid), not per pixel, and is
//    expressed in level-0 px at every level (the paper rescales by 2 per
//    level; keeping one unit makes process noise level-independent).
//  * The pyramid block-matching / affine-first seed supplies the initial
//    prior MEAN, after confidence-weighted smoothing (below), so large
//    motion capture stays with the existing search; PLK is the
//    coarse-to-fine refinement that decides how much of that seed the
//    data actually supports. Levels run coarse -> fine over the guide
//    pyramid, capped at PROB_LK_MAX_LEVEL (the seed already carries
//    larger-scale motion; deeper levels' huge windows mostly re-litigate
//    it).
//  * Measurement noise R is anchored to the sensor noise model instead
//    of the paper's pure residual heuristic (their eq. 64, sigma_R =
//    max(|residual|^gamma, 1e-6), is scale-free and would make a dark
//    noisy tile's tiny residuals look like strong evidence). Here
//    R = sigma^2 * (1 + (|residual| / (k*sigma))^2): sigma is the
//    expected residual std from the noise fit, and the quadratic term
//    is the paper's gamma=2 outlier rejection, softened to Huber-like
//    form so valid-but-imperfect measurements are downweighted, not
//    discarded. sigma must be in the same normalized intensity units
//    as the planes passed in.
//  * Prior-mean smoothing: the seed in low-detail tiles is itself the
//    nonsense we want to remove, so before the first level the seed is
//    diffused with per-tile confidence from the finest level's Hessian
//    trace (conf = trace / (trace + trace0)). Well-constrained tiles
//    barely move; flat tiles inherit their neighbors. The IEKF update
//    then lets data pull tiles back wherever detail supports it.
//
// Pure CPU, no GPU imports: unit-testable in Node (test/prob_lk.mjs).
// The GPU wrapper lives in align.js (computeRoundedRefinedGrids): it
// reads back the guide pyramid planes (already built for the search)
// and runs this per comparison frame. Tile grids are ~24k tiles at
// full res; window sampling is strided to ~16x16 samples/tile/level,
// so a frame is a few million sample visits — tens of ms, no new
// kernel, and the covariance logic stays auditable. A GPU kernel is
// the obvious follow-up if profiling ever shows this hot.

// Process noise variance added to the prior covariance at each level
// transition, level-0 px^2. Larger = distrust the coarser level / seed
// more, let finer data move flow further. 1.0 => 1 level-0 px std of
// "the finer level may legitimately disagree by this much".
export const PROB_LK_PROCESS_NOISE = 0.25;
// Initial prior variance (level-0 px^2) around the smoothed seed at the
// coarsest PLK level. 4 => 2px std: textured tiles can move several px
// from the seed on data alone; flat tiles stay at the smoothed seed.
export const PROB_LK_PRIOR_VAR = 4.0;
// Residual-adaptive measurement noise knee, in multiples of sigma.
export const PROB_LK_RESIDUAL_K = 3.0;
// Coarsest pyramid level PLK refines at (level 0 = finest guide plane).
export const PROB_LK_MAX_LEVEL = 3;
// IEKF relinearization iterations per level.
export const PROB_LK_ITERS = 2;
// Target window samples per axis per tile (stride adapts to tile size).
export const PROB_LK_WINDOW_SAMPLES = 16;
// Hessian-trace scale for seed-smoothing confidence, in normalized
// intensity^2 per sample: a tile whose mean squared gradient is this
// is half-trusted as a seed anchor. ~ (0.01)^2: gradients of 1% of
// white per level-0 px.
export const PROB_LK_CONF_TRACE0 = 2e-4;
// Seed-diffusion strength: per-iteration blend toward neighbor mean is
// alpha*(1-conf); iterations set how far confident anchors propagate.
export const PROB_LK_SEED_ALPHA = 0.6;
export const PROB_LK_SEED_ITERS = 256;
// Per-iteration IEKF step clamp at the finest level, level-0 px
// (scaled by 1/scale at coarser levels, floored scale 0.125).
export const PROB_LK_CLAMP_PX = 4;
// SlimSAM edge-map conditioning of the prior (edgeStrength slider,
// default 1; 0 = exactly the unconditioned prior, bit-identical).
// Same-side weights w in [0,1] between adjacent tiles come from
// tileEdgeWeights (segment_prior.js): w=1 no edge between tile centers,
// w=0 a certain semantic boundary. Two mechanisms, both scaled by
// edgeStrength s:
//  * Seed diffusion conductance across a tile pair is w^s, so the
//    prior MEAN is smoothed within a segment, not across its boundary
//    (a background tile above a subject no longer inherits subject
//    motion through diffusion).
//  * Prior/process covariance inflation near edges: with
//    e = 1 - min(adjacent w) (0 interior, 1 on a certain boundary),
//    priorVar and per-transition processNoise are multiplied by
//    (1 + s * PROB_LK_EDGE_COV_K * e), so boundary tiles — whose seed
//    window straddles two motions and whose smoothed prior mean is
//    least trustworthy — may be pulled further by their own data.
//  * Conservative-boundary dilation (~1 tile, fixed): SlimSAM
//    boundaries land slightly INSIDE the true outline (feathers), so
//    both mechanisms widen by one tile — diffusion conductance for a
//    pair is the min same-side weight over the parallel pairs in the
//    adjacent rows/columns, and e is max-filtered over the 3x3 tile
//    neighborhood. Conditioning thus covers the tile row just
//    OUTSIDE the outline (where the stretch artifact lives), not only
//    tiles inside the conservative boundary.
export const PROB_LK_EDGE_STRENGTH = 1;
export const PROB_LK_EDGE_COV_K = 4;
// Per-tile gain/bias photometric compensation (gainBias slider,
// strength 0..1, default 0 = off, bit-identical). Brightness-constancy
// LK reads a photometric offset at a strong edge as motion: the tuft
// tile that motivated this (owlet DSC_4500 vs 4551, tile 97,42) slid
// along its aperture valley at the coarsest level while the cost at
// the neighbor flow was LOWER, and the debug counterfactual showed a
// +0.005 bias alone (gain ~1) removing the slide. Model per tile /
// level / IEKF iteration, at the current flow: ref ~ gain*warpedComp
// + bias, fit by robust-weighted ridge regression on the window
// samples (weights = the same residual-adaptive R, from the
// UNCORRECTED residual), regularized toward gain=1, bias=0 with prior
// stds below, then residuals corrected to ref-(gain*comp+bias) and
// gradients scaled by gain (d residual/d flow picks up the gain
// factor; the EIV noise-info term scales by gain^2 likewise) before
// accumulating A/b, with R recomputed from the corrected residual.
// This is a profile-likelihood approximation to augmenting the state
// with photometric nuisance parameters and marginalizing them.
// Strength s interpolates the fitted (gain,bias) toward (1,0):
// gain_s = 1+s(gain-1), bias_s = s*bias, so s=0.5 is half-compensation.
// Regularization is deliberately asymmetric: gain prior std 0.1 is
// conservative (a fitted 0.81 at the finest level may be blur
// attenuation masquerading as gain, and gain errors scale the whole
// data term), bias prior std 8 sigma is loose (the evidence is
// bias-driven, and a bias well above the noise floor is exactly the
// photometric offset being modeled). Hard caps keep a degenerate
// window from producing a wild correction. Flat/noisy tiles: comp is
// ~constant, gain/bias are unidentifiable, ridge keeps gain~1 and the
// corrected residuals ~0, and EIV already zeroes their information —
// they stay at the prior either way. Known tradeoff: on a clean
// straight edge (constant gradient), bias and normal-direction motion
// are unidentifiable from one window; full strength can absorb
// genuine normal motion into bias and leave the tile at its prior.
// That is why this is opt-in, default off.
export const PROB_LK_GAIN_BIAS = 0;
export const PROB_LK_GAIN_BIAS_GAIN_STD = 0.1;
export const PROB_LK_GAIN_BIAS_BIAS_STD_SIGMA = 8;
export const PROB_LK_GAIN_BIAS_GAIN_MIN = 0.65;
export const PROB_LK_GAIN_BIAS_GAIN_MAX = 1.55;
export const PROB_LK_GAIN_BIAS_BIAS_MAX = 0.05;

// Data-term debug capture (debugDataTerm option, inspector only): the
// influence overlay explains the PRIOR; this explains what the DATA
// term did, per tile. Layout of the returned typed arrays:
//  traj[li][tile] stride PROB_DEBUG_TRAJ_STRIDE, fields below — prior
//    mean entering the level, linearization point of the final IEKF
//    iteration, posterior mean leaving it, data-only estimate
//    (lin + A^-1 b from that final linearization, RAW pre-EIV A/b —
//    the EIV-shrunk A is often rank-1 at the finest level, which would
//    make data-only NaN exactly where it matters; raw vs posterior
//    also exposes the EIV/prior/clamp contribution. NaN when raw A is
//    near-singular, step capped at 64 level-0 px), raw A diagonal + b,
//    and cond = sqrt(eig1/eig2) of raw A (capped 999). Level-0 px.
//  clamped[li][tile] 1 when the final iteration's step hit the clamp.
//  Coarsest + finest levels only (slots): halves[slot][tile] — top /
//    bottom window-half split of the final linearization (raw,
//    pre-EIV): b_y, A_yy, residual RMS/mean, sample count per half.
//    Implied half flow fy ~ linFy + b_y/A_yy (approximate: ignores
//    x/y coupling and EIV shrink). For a tile straddling an outline
//    this separates background pull from subject pull.
//  costRobust / costSsd[slot][tile][offset] — per-sample mean data
//    cost vs dy offset from that level's prior fy (dx held at prior
//    fx), subsampled to <=6x6 window samples. Robust cost is the
//    potential implied by R: rho = (k^2/2) ln(1+(res/(k sigma))^2),
//    SSD is res^2/(2 sigma^2); both in sigma^2 units, comparable.
//    Answers whether the actual objective prefers the posterior, the
//    prior, or the neighbor flow — vs linearization/clamp artifacts.
//  gainBias[slot][tile] — counterfactual: least-squares gain/bias of
//    warped comp vs ref at prior flow (same subsample), then data-only
//    flow recomputed with gain/bias-corrected residuals (no EIV), AND
//    the uncorrected data-only flow from the SAME prior/subsamples
//    (rawDataFx/Fy) so the isolated gain/bias effect is apples-to-
//    apples (the traj data-only is final-linearization, full window).
//    Brightness/blur mismatch at a strong edge shifts LK; if the
//    corrected data fy moves toward the neighbors, that's implicated.
//    Note the cost curves above are the UNCOMPENSATED objective even
//    when gain/bias compensation is on; traj/halves reflect the
//    compensated A/b the update actually used.
// Cost: traj+clamped ~13 floats/tile/level; slots add ~10 + 2*11 + 4
// floats/tile. Measured at 23k tiles, 4 levels: 11.1 MB per captured
// frame and ~+60% probLK CPU time (cost curves dominate; VM numbers,
// hardware will be faster in absolute terms).
// Inspector captureStages path only; merges never enable it, and with
// it off the flow is bit-identical (unit-tested).
export const PROB_DEBUG_COST_OFFSETS = [-16, -8, -4, -2, -1, 0, 1, 2, 4, 8, 16];
export const PROB_DEBUG_TRAJ = {
  priorFx: 0, priorFy: 1, linFx: 2, linFy: 3, postFx: 4, postFy: 5,
  dataFx: 6, dataFy: 7, aXX: 8, aYY: 9, bX: 10, bY: 11, cond: 12,
};
export const PROB_DEBUG_TRAJ_STRIDE = 13;
export const PROB_DEBUG_HALVES = {
  topBy: 0, topAyy: 1, topRms: 2, topMean: 3,
  botBy: 4, botAyy: 5, botRms: 6, botMean: 7, topN: 8, botN: 9,
};
export const PROB_DEBUG_HALVES_STRIDE = 10;
export const PROB_DEBUG_GAINBIAS = {
  gain: 0, bias: 1, dataFx: 2, dataFy: 3, rawDataFx: 4, rawDataFy: 5,
};
export const PROB_DEBUG_GAINBIAS_STRIDE = 6;

// Data-only GN step A^-1 b, guarded: NaN when A is near-singular
// (eig2 < 1% of eig1 — aperture/flat, the data does not determine a
// 2D flow), magnitude capped at 64 level-0 px. Debug only.
function dataOnlyStep(axx, axy, ayy, bx, by) {
  const tr = axx + ayy, df = axx - ayy;
  const disc = Math.sqrt(df * df + 4 * axy * axy);
  const e1 = (tr + disc) / 2, e2 = Math.max((tr - disc) / 2, 0);
  if (!(e1 > 0) || e2 < 0.01 * e1) return [NaN, NaN];
  const det = axx * ayy - axy * axy;
  let dx = (ayy * bx - axy * by) / det;
  let dy = (axx * by - axy * bx) / det;
  const mag = Math.hypot(dx, dy);
  if (mag > 64) { dx *= 64 / mag; dy *= 64 / mag; }
  return [dx, dy];
}

function sampleBilinear(img, w, h, x, y) {
  const x0 = Math.min(w - 1, Math.max(0, Math.floor(x)));
  const y0 = Math.min(h - 1, Math.max(0, Math.floor(y)));
  const x1 = Math.min(w - 1, x0 + 1);
  const y1 = Math.min(h - 1, y0 + 1);
  const fx = Math.min(1, Math.max(0, x - x0));
  const fy = Math.min(1, Math.max(0, y - y0));
  const a = img[y0 * w + x0], b = img[y0 * w + x1];
  const c = img[y1 * w + x0], d = img[y1 * w + x1];
  return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy;
}

// Central-difference gradients of a plane, same dims.
function gradients(img, w, h) {
  const gx = new Float32Array(w * h);
  const gy = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    const yu = Math.max(0, y - 1) * w, yd = Math.min(h - 1, y + 1) * w, yc = y * w;
    for (let x = 0; x < w; x++) {
      const xl = Math.max(0, x - 1), xr = Math.min(w - 1, x + 1);
      gx[yc + x] = (img[yc + xr] - img[yc + xl]) / (xr - xl);
      gy[yc + x] = (img[yd + x] - img[yu + x]) / ((yd - yu) / w);
    }
  }
  return { gx, gy };
}


// Edge conductance from same-side weight w in [0,1]. w^strength is far
// too soft: over 256 diffusion iterations even c=0.2 leaks ~33% of
// influence mass across a boundary (ungated 42%), c=0.05 still 16%.
// Semantic boundaries need c<~0.01 to hold, so map sharply:
// c = exp(-4*strength * ((1-w)/w)^2) — w=0.9 => 0.95 (open),
// w=0.8 => 0.78, w=0.5 => 0.018 (leak ~7% vs 42% ungated),
// w=0.2 => ~0 (closed). w=1 => 1 exactly, so
// no-edge areas are bit-identical to ungated diffusion.
function edgeConductance(w, strength) {
  const ww = Math.min(1, Math.max(0, w));
  if (ww >= 1) return 1;
  if (ww <= 0) return 0;
  const r = (1 - ww) / ww;
  return Math.exp(-8 * strength * r * r);
}

/**
 * Confidence-weighted diffusion of a seed flow field: tiles with low
 * confidence blend toward their neighbors; confident tiles anchor.
 * `flow` Float32Array(nTiles*2) mutated copy returned; `conf` in [0,1].
 */
export function smoothSeedFlow(flow, conf, nTilesX, nTilesY, iterations = PROB_LK_SEED_ITERS, alphaScale = PROB_LK_SEED_ALPHA, edgeWeights = null, edgeStrength = 0) {
  const gated = edgeWeights && edgeStrength > 0;
  const cond = (w) => edgeConductance(w, edgeStrength);
  // Dilated same-side weights (conservative-boundary widening, above):
  // h pair (tx,ty) also sees h pairs at ty-1/ty+1; v pair sees tx-1/tx+1.
  const hCond = (tx, ty) => {
    let w = edgeWeights.hW[ty * (nTilesX - 1) + tx];
    if (ty > 0) w = Math.min(w, edgeWeights.hW[(ty - 1) * (nTilesX - 1) + tx]);
    if (ty < nTilesY - 1) w = Math.min(w, edgeWeights.hW[(ty + 1) * (nTilesX - 1) + tx]);
    return cond(w);
  };
  const vCond = (tx, ty) => {
    let w = edgeWeights.vW[ty * nTilesX + tx];
    if (tx > 0) w = Math.min(w, edgeWeights.vW[ty * nTilesX + tx - 1]);
    if (tx < nTilesX - 1) w = Math.min(w, edgeWeights.vW[ty * nTilesX + tx + 1]);
    return cond(w);
  };
  let cur = Float32Array.from(flow);
  let next = new Float32Array(cur.length);
  for (let it = 0; it < iterations; it++) {
    for (let ty = 0; ty < nTilesY; ty++) {
      for (let tx = 0; tx < nTilesX; tx++) {
        const i = ty * nTilesX + tx, o = i * 2;
        const alpha = alphaScale * (1 - conf[i]);
        if (alpha <= 0) { next[o] = cur[o]; next[o + 1] = cur[o + 1]; continue; }
        let sx = 0, sy = 0, n = 0, m = 0;
        // Neighbor weights: 1 ungated (arithmetic identical to the
        // original diffusion); w^strength when edge-gated. hW index
        // [ty*(nTilesX-1)+tx] joins (tx,ty)-(tx+1,ty); vW [ty*nTilesX+tx]
        // joins (tx,ty)-(tx,ty+1).
        const add = (oo, c) => { sx += c * cur[oo]; sy += c * cur[oo + 1]; n += c; m++; };
        if (tx > 0) add(o - 2, gated ? hCond(tx - 1, ty) : 1);
        if (tx < nTilesX - 1) add(o + 2, gated ? hCond(tx, ty) : 1);
        if (ty > 0) add(o - nTilesX * 2, gated ? vCond(tx, ty - 1) : 1);
        if (ty < nTilesY - 1) add(o + nTilesX * 2, gated ? vCond(tx, ty) : 1);
        if (n <= 0) { next[o] = cur[o]; next[o + 1] = cur[o + 1]; continue; }
        // ABSOLUTE conductance: divide by neighbor COUNT m, not by
        // conductance sum n. Normalizing by n only redistributed
        // diffusion among neighbors (total rate unchanged, leak through
        // any w>0 over 256 iters); dividing by m makes effective alpha
        // alpha*mean(c), self-weight absorbs the remainder, and crossing
        // a gated pair is genuinely slow. Ungated (all c=1, n=m) this is
        // bit-identical to the original normalized mean.
        next[o] = cur[o] + alpha * (sx / m - (n / m) * cur[o]);
        next[o + 1] = cur[o + 1] + alpha * (sy / m - (n / m) * cur[o + 1]);
      }
    }
    [cur, next] = [next, cur];
  }
  return cur;
}

/**
 * Exact seed-influence row for one tile: A_i where smoothedSeed_i =
 * sum_j A_ij * seed_j, A = smoothSeedFlow's linear operator. Computed
 * by adjoint (transpose) diffusion of a delta at tile i — the operator
 * is not symmetric (per-tile alpha, conductance-normalized neighbor
 * mean), so transpose coefficients are derived, not assumed:
 *   next_i = (1-a_i*n_i/m_i) cur_i + a_i * sum_j c_ij cur_j / m_i
 *   (m_i = neighbor count, n_i = conductance sum; absolute conductance)
 *   (A^T y)_j = sum_i y_i * coeff_ij
 * Entries are >= 0 and rows sum to 1 (convex combination) when every
 * tile diffuses; confident tiles (a_i=0) are identity rows.
 * Returns Float32Array(nTilesX*nTilesY).
 */
export function diffusionInfluence(conf, nTilesX, nTilesY, tx, ty, {
  iterations = PROB_LK_SEED_ITERS, alphaScale = PROB_LK_SEED_ALPHA,
  edgeWeights = null, edgeStrength = 0,
} = {}) {
  const gated = edgeWeights && edgeStrength > 0;
  const cond = (w) => edgeConductance(w, edgeStrength);
  const hC = new Float32Array(Math.max(0, (nTilesX - 1) * nTilesY)).fill(1);
  const vC = new Float32Array(Math.max(0, nTilesX * (nTilesY - 1))).fill(1);
  if (gated) {
    for (let y = 0; y < nTilesY; y++) for (let x = 0; x < nTilesX - 1; x++) {
      let w = edgeWeights.hW[y * (nTilesX - 1) + x];
      if (y > 0) w = Math.min(w, edgeWeights.hW[(y - 1) * (nTilesX - 1) + x]);
      if (y < nTilesY - 1) w = Math.min(w, edgeWeights.hW[(y + 1) * (nTilesX - 1) + x]);
      hC[y * (nTilesX - 1) + x] = cond(w);
    }
    for (let y = 0; y < nTilesY - 1; y++) for (let x = 0; x < nTilesX; x++) {
      let w = edgeWeights.vW[y * nTilesX + x];
      if (x > 0) w = Math.min(w, edgeWeights.vW[y * nTilesX + x - 1]);
      if (x < nTilesX - 1) w = Math.min(w, edgeWeights.vW[y * nTilesX + x + 1]);
      vC[y * nTilesX + x] = cond(w);
    }
  }
  // Per-tile alpha, conductance sum n_i, neighbor count m_i.
  const alpha = new Float32Array(nTilesX * nTilesY);
  const invN = new Float32Array(nTilesX * nTilesY);
  const selfK = new Float32Array(nTilesX * nTilesY);
  for (let y = 0; y < nTilesY; y++) for (let x = 0; x < nTilesX; x++) {
    const i = y * nTilesX + x;
    let n = 0, m = 0;
    if (x > 0) { n += hC[y * (nTilesX - 1) + x - 1]; m++; }
    if (x < nTilesX - 1) { n += hC[y * (nTilesX - 1) + x]; m++; }
    if (y > 0) { n += vC[(y - 1) * nTilesX + x]; m++; }
    if (y < nTilesY - 1) { n += vC[y * nTilesX + x]; m++; }
    alpha[i] = alphaScale * (1 - conf[i]);
    invN[i] = m > 0 ? 1 / m : 0;
    if (!n) alpha[i] = 0;
    selfK[i] = 1 - alpha[i] * n * invN[i];
  }
  let cur = new Float32Array(nTilesX * nTilesY);
  let next = new Float32Array(nTilesX * nTilesY);
  cur[ty * nTilesX + tx] = 1;
  for (let it = 0; it < iterations; it++) {
    next.fill(0);
    for (let y = 0; y < nTilesY; y++) for (let x = 0; x < nTilesX; x++) {
      const i = y * nTilesX + x, yi = cur[i];
      if (!yi) continue;
      const a = alpha[i];
      next[i] += yi * selfK[i];
      if (!a) continue;
      const k = yi * a * invN[i];
      if (x > 0) next[i - 1] += k * hC[y * (nTilesX - 1) + x - 1];
      if (x < nTilesX - 1) next[i + 1] += k * hC[y * (nTilesX - 1) + x];
      if (y > 0) next[i - nTilesX] += k * vC[(y - 1) * nTilesX + x];
      if (y < nTilesY - 1) next[i + nTilesX] += k * vC[y * nTilesX + x];
    }
    [cur, next] = [next, cur];
  }
  return cur;
}

/** Bilinear sample of a tile flow grid at fractional tile coords. */
export function sampleFlowGrid(flow, nTilesX, nTilesY, tx, ty) {
  const x0 = Math.min(nTilesX - 1, Math.max(0, Math.floor(tx)));
  const y0 = Math.min(nTilesY - 1, Math.max(0, Math.floor(ty)));
  const x1 = Math.min(nTilesX - 1, x0 + 1), y1 = Math.min(nTilesY - 1, y0 + 1);
  const fx = Math.min(1, Math.max(0, tx - x0)), fy = Math.min(1, Math.max(0, ty - y0));
  const o00 = (y0 * nTilesX + x0) * 2, o10 = (y0 * nTilesX + x1) * 2;
  const o01 = (y1 * nTilesX + x0) * 2, o11 = (y1 * nTilesX + x1) * 2;
  return [
    (flow[o00] * (1 - fx) + flow[o10] * fx) * (1 - fy) + (flow[o01] * (1 - fx) + flow[o11] * fx) * fy,
    (flow[o00 + 1] * (1 - fx) + flow[o10 + 1] * fx) * (1 - fy) + (flow[o01 + 1] * (1 - fx) + flow[o11 + 1] * fx) * fy,
  ];
}

/** Chain-prior prediction: neighbor posterior flow + velocity sampled at warped positions. */
export function chainPriorMean(fNeighbor, velocity, nTilesX, nTilesY, pitch, vmax = 12, velDecay = 1) {
  const out = Float32Array.from(fNeighbor);
  if (!velocity) return out;
  // Velocity is a difference of noisy per-tile posteriors: 3x3-smooth it,
  // sample unwarped (reference coordinates; warped sampling reads a scene
  // point ~|f|/pitch tiles away, growing with temporal distance), and
  // clamp per-tile magnitude so one bad tile cannot extrapolate wildly.
  const VMAX = vmax; // level-0 px for this hop (caller scales by gap)
  // Pass 1: 3x3-smoothed velocity into a scratch field.
  const sm = new Float32Array(nTilesX * nTilesY * 2);
  for (let ty = 0; ty < nTilesY; ty++) for (let tx = 0; tx < nTilesX; tx++) {
    let vx = 0, vy = 0, n = 0;
    for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
      const xx = tx + dx, yy = ty + dy;
      if (xx < 0 || xx >= nTilesX || yy < 0 || yy >= nTilesY) continue;
      const oo = (yy * nTilesX + xx) * 2;
      vx += velocity[oo]; vy += velocity[oo + 1]; n++;
    }
    const o = (ty * nTilesX + tx) * 2;
    sm[o] = vx / n; sm[o + 1] = vy / n;
  }
  // Pass 2: clamp each tile's velocity DEVIATION from the field median
  // (the global camera motion) to ±VMAX/3 per component, then the
  // magnitude clamp. Border tiles have out-of-frame windows whose data
  // cost ties under the OOB sentinel, so the prior decides there — an
  // unclamped local velocity saturates the magnitude clamp in the same
  // direction every hop and the flow runs away (~12px/step to ±600px
  // at the owlet frame edges by distance 51, vs ~+250px legit motion).
  // Legit per-step velocity variation (rotation/parallax) is ~±2px;
  // ±VMAX/3 = ±4px per step at the default VMAX scaling.
  const medOf = (c) => {
    const vals = new Float32Array(nTilesX * nTilesY);
    for (let i = 0; i < vals.length; i++) vals[i] = sm[i * 2 + c];
    vals.sort();
    return vals[vals.length >> 1];
  };
  const medX = medOf(0), medY = medOf(1);
  const DEV = VMAX / 3;
  for (let ty = 0; ty < nTilesY; ty++) for (let tx = 0; tx < nTilesX; tx++) {
    const i = ty * nTilesX + tx;
    const o = i * 2;
    // Border tiles' windows sample out-of-frame, so their data cost ties
    // and the prior decides unchecked: any constant velocity deviation
    // there accumulates linearly with temporal distance (the black
    // wedges creeping in from the edges on far frames). Border rings
    // get ZERO velocity deviation (median motion only — any constant
    // deviation, even ±1px/step, accumulates linearly over hops when
    // data cannot arbitrate); ring 2 gets DEV/4.
    const db = Math.min(tx, ty, nTilesX - 1 - tx, nTilesY - 1 - ty);
    const dev = DEV * Math.min(1, Math.max(0, (db - 1) / 4)); // ramp 0 at ring 1 -> full at ring 5 (hard steps create slope discontinuities)
    // Optional per-hop decay of the velocity DEVIATION from median
    // (velDecay = rho^gap from the caller): motion extrapolated without
    // data support (border tiles whose costs tie out-of-frame) decays
    // geometrically instead of integrating a constant bias into drift;
    // the median (global, data-supported) motion is not decayed.
    let vx = medX + Math.min(dev, Math.max(-dev, sm[o] - medX)) * velDecay;
    let vy = medY + Math.min(dev, Math.max(-dev, sm[o + 1] - medY)) * velDecay;
    const m = Math.hypot(vx, vy);
    if (m > VMAX) { vx *= VMAX / m; vy *= VMAX / m; }
    out[o] += vx; out[o + 1] += vy;
  }
  return out;
}

/**
 * Probabilistic LK refinement of one frame's tile flow.
 *
 * levels: coarse-to-fine array of { ref, comp, w, h, scale, tile } —
 *   ref/comp: Float32Array planes in normalized intensity (same units
 *     as `sigma`), padded guide-pyramid planes;
 *   scale: level px per level-0 px (level 0 => 1, next => 0.5, ...);
 *   tile: window size in level px (tileSizeArray[level]).
 * seedFlow: Float32Array(nTilesX*nTilesY*2), level-0 px.
 * sigma: expected brightness-constancy residual std (normalized units).
 *
 * Returns { flow, cov } — flow Float32Array level-0 px; cov
 * Float32Array(nTiles*3) posterior covariance [cxx, cxy, cyy] in
 * level-0 px^2 (the paper's uncertainty output; currently diagnostic).
 */
export function probLKRefine(levels, seedFlow, {
  nTilesX, nTilesY, sigma,
  processNoise = PROB_LK_PROCESS_NOISE,
  priorVar = PROB_LK_PRIOR_VAR,
  residualK = PROB_LK_RESIDUAL_K,
  iterations = PROB_LK_ITERS,
  windowSamples = PROB_LK_WINDOW_SAMPLES,
  confTrace0 = PROB_LK_CONF_TRACE0,
  seedAlpha = PROB_LK_SEED_ALPHA,
  seedIterations = PROB_LK_SEED_ITERS,
  clampPx = PROB_LK_CLAMP_PX,
  edgeWeights = null,
  edgeStrength = PROB_LK_EDGE_STRENGTH,
  gainBias = PROB_LK_GAIN_BIAS, // photometric compensation strength 0..1 (see PROB_LK_GAIN_BIAS)
  smoothSeed = true,
  onStage = null, // debug: ({kind:'probLKSeed'}|{kind:'probLK',level}, flowCopy)
  debugDataTerm = false, // debug: capture per-tile data-term diagnostic (see PROB_DEBUG_*)
  priorMeanTiles = null, // chain prior: Float32Array(nTiles*2) prior mean (replaces smoothed seed)
  priorCovTiles = null, // chain prior: Float32Array(nTiles*3) [cxx,cxy,cyy] prior cov
} = {}) {
  const nTiles = nTilesX * nTilesY;
  const sig = Math.max(sigma, 1e-6);
  const finest = levels[levels.length - 1];
  const gainBiasStrength = Math.min(1, Math.max(0, gainBias || 0));
  // Gain/bias sample scratch (null when off: the off path below is the
  // original single-pass accumulation, untouched arithmetic). Sized to
  // the largest window sample count over levels.
  let gbScratch = null;
  if (gainBiasStrength > 0) {
    let maxSamples = 0;
    for (const lv of levels) {
      const winTile = finest.tile * lv.scale;
      const stride = Math.max(1, Math.round(winTile / windowSamples));
      const perAxis = Math.floor((winTile - 1) / stride) + 1;
      maxSamples = Math.max(maxSamples, perAxis * perAxis);
    }
    gbScratch = {
      ref: new Float32Array(maxSamples), comp: new Float32Array(maxSamples),
      gx: new Float32Array(maxSamples), gy: new Float32Array(maxSamples),
      top: new Uint8Array(maxSamples),
    };
  }

  // Per-level reference gradients (paper averages ref/comp gradients,
  // eq. 60; reference-only matches sr_lk and halves the work — the
  // residual-adaptive R absorbs the asymmetry).
  const levelGrads = levels.map((lv) => gradients(lv.ref, lv.w, lv.h));

  // Seed confidence from finest-level Hessian trace per tile.
  let priorMean = Float32Array.from(seedFlow);
  let seedConf = null;
  if (smoothSeed) {
    const conf = new Float32Array(nTiles);
    seedConf = conf;
    const { gx, gy } = levelGrads[levelGrads.length - 1];
    const tile = finest.tile, pitch = tile / 2;
    const stride = Math.max(1, Math.round(tile / windowSamples));
    for (let ty = 0; ty < nTilesY; ty++) {
      for (let tx = 0; tx < nTilesX; tx++) {
        let trace = 0, n = 0;
        const x0 = tx * pitch, y0 = ty * pitch;
        for (let y = y0; y < y0 + tile; y += stride) {
          const yy = Math.min(finest.h - 1, Math.max(0, Math.round(y)));
          for (let x = x0; x < x0 + tile; x += stride) {
            const xx = Math.min(finest.w - 1, Math.max(0, Math.round(x)));
            const i = yy * finest.w + xx;
            trace += gx[i] * gx[i] + gy[i] * gy[i];
            n++;
          }
        }
        // Debias: pure-noise gradients have E|g|^2 = sigma^2/2 (central
        // differences of plane noise with residual std sigma); without
        // this, dark noisy tiles look "textured" to the confidence.
        const meanTrace = Math.max(0, (n ? trace / n : 0) - sig * sig / 2);
        conf[ty * nTilesX + tx] = meanTrace / (meanTrace + confTrace0);
      }
    }
    priorMean = smoothSeedFlow(priorMean, conf, nTilesX, nTilesY, seedIterations, seedAlpha, edgeWeights, edgeStrength);
  }

  if (onStage) onStage({ kind: 'probLKSeed' }, Float32Array.from(priorMean));
  // Chain prior FUSED with smoothed-seed prior (precision-weighted), not
  // replacing it: seed prior (mean=smoothed seed, cov=priorVar*I) anchors
  // against chain drift/overconfidence; chain prior (neighbor posterior
  // prediction, cov=priorCovTiles) disambiguates where it is confident.
  // Fused cov = (Ys+Yc)^-1, mean = cov*(Ys*seedMean + Yc*chainMean).
  let fusedCov = null;
  if (priorMeanTiles && priorCovTiles) {
    fusedCov = new Float32Array(nTiles * 3);
    const ys = 1 / Math.max(priorVar, 1e-9);
    for (let i = 0; i < nTiles; i++) {
      const o = i * 2, c = i * 3;
      let cxx = priorCovTiles[c], cxy = priorCovTiles[c + 1], cyy = priorCovTiles[c + 2];
      const det = cxx * cyy - cxy * cxy;
      if (!(det > 1e-12)) { cxx = Math.max(cxx, 1e-6); cyy = Math.max(cyy, 1e-6); cxy = 0; }
      const d2 = cxx * cyy - cxy * cxy;
      const yc00 = cyy / d2, yc01 = -cxy / d2, yc11 = cxx / d2;
      const y00 = ys + yc00, y01 = yc01, y11 = ys + yc11;
      const yd = y00 * y11 - y01 * y01;
      const f00 = y11 / yd, f01 = -y01 / yd, f11 = y00 / yd;
      fusedCov[c] = f00; fusedCov[c + 1] = f01; fusedCov[c + 2] = f11;
      const bx = ys * priorMean[o] + yc00 * priorMeanTiles[o] + yc01 * priorMeanTiles[o + 1];
      const by = ys * priorMean[o + 1] + yc01 * priorMeanTiles[o] + yc11 * priorMeanTiles[o + 1];
      let mx = f00 * bx + f01 * by;
      let my = f01 * bx + f11 * by;
      // Clamp fused deviation from seed: chain extrapolation error beyond
      // coarse-level LK capture range locks in wrong; seed is the anchor.
      const dx = mx - priorMean[o], dy = my - priorMean[o + 1];
      const dm = Math.hypot(dx, dy), DMAX = 10;
      if (dm > DMAX) { mx = priorMean[o] + dx * DMAX / dm; my = priorMean[o + 1] + dy * DMAX / dm; }
      priorMean[o] = mx;
      priorMean[o + 1] = my;
    }
    if (onStage) onStage({ kind: 'probLKChainPrior' }, Float32Array.from(priorMean));
  }

  // Per-tile edge proximity e in [0,1] (see PROB_LK_EDGE_COV_K):
  // 1 - min same-side weight over the tile's (up to) 4 neighbors.
  // Null when unconditioned, so strength 0 / no edge map is untouched.
  let edgeFactor = null;
  if (edgeWeights && edgeStrength > 0) {
    edgeFactor = new Float32Array(nTiles);
    for (let ty = 0; ty < nTilesY; ty++) {
      for (let tx = 0; tx < nTilesX; tx++) {
        let minW = 1;
        if (tx > 0) minW = Math.min(minW, edgeWeights.hW[ty * (nTilesX - 1) + tx - 1]);
        if (tx < nTilesX - 1) minW = Math.min(minW, edgeWeights.hW[ty * (nTilesX - 1) + tx]);
        if (ty > 0) minW = Math.min(minW, edgeWeights.vW[(ty - 1) * nTilesX + tx]);
        if (ty < nTilesY - 1) minW = Math.min(minW, edgeWeights.vW[ty * nTilesX + tx]);
        edgeFactor[ty * nTilesX + tx] = 1 - Math.min(1, Math.max(0, minW));
      }
    }
    // Dilate ~1 tile (conservative SlimSAM boundary, see header).
    const raw = Float32Array.from(edgeFactor);
    for (let ty = 0; ty < nTilesY; ty++) {
      for (let tx = 0; tx < nTilesX; tx++) {
        let m = 0;
        for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
          const xx = tx + dx, yy = ty + dy;
          if (xx >= 0 && xx < nTilesX && yy >= 0 && yy < nTilesY) {
            m = Math.max(m, raw[yy * nTilesX + xx]);
          }
        }
        edgeFactor[ty * nTilesX + tx] = m;
      }
    }
  }
  const covScale = (i) => edgeFactor ? 1 + edgeStrength * PROB_LK_EDGE_COV_K * edgeFactor[i] : 1;

  // Data-term debug capture allocation (null when off; every capture
  // write below is guarded so the off path is untouched arithmetic).
  const dbgSlotLevels = levels.length > 1 ? [0, levels.length - 1] : [0];
  const dbg = debugDataTerm ? {
    levels: levels.map((lv) => lv.level ?? Math.round(Math.log2(1 / Math.max(lv.scale, 1e-6)))),
    scales: levels.map((lv) => lv.scale),
    offsets: Float32Array.from(PROB_DEBUG_COST_OFFSETS),
    traj: new Float32Array(levels.length * nTiles * PROB_DEBUG_TRAJ_STRIDE),
    trajStride: PROB_DEBUG_TRAJ_STRIDE,
    clamped: new Uint8Array(levels.length * nTiles),
    slotLevels: dbgSlotLevels, // indices into levels[]: [coarsest, finest]
    halves: new Float32Array(dbgSlotLevels.length * nTiles * PROB_DEBUG_HALVES_STRIDE),
    halvesStride: PROB_DEBUG_HALVES_STRIDE,
    costRobust: new Float32Array(dbgSlotLevels.length * nTiles * PROB_DEBUG_COST_OFFSETS.length),
    costSsd: new Float32Array(dbgSlotLevels.length * nTiles * PROB_DEBUG_COST_OFFSETS.length),
    gainBias: new Float32Array(dbgSlotLevels.length * nTiles * PROB_DEBUG_GAINBIAS_STRIDE),
    gainBiasStride: PROB_DEBUG_GAINBIAS_STRIDE,
    sigma: sig, residualK,
  } : null;
  const dbgSlotOf = (li) => dbg ? dbgSlotLevels.indexOf(li) : -1;

  // Cost-vs-dy curve + gain/bias counterfactual for one slot level,
  // evaluated at that level's prior mean (dx held at prior fx).
  // Subsampled to <=6x6 window samples/tile to bound capture cost.
  const captureDebugCost = (li, lv, gx, gy, prior, winTile, pitch) => {
    const slot = dbgSlotOf(li);
    if (slot < 0) return;
    const s = lv.scale;
    const strideC = Math.max(1, Math.ceil(winTile / 6));
    const offsets = PROB_DEBUG_COST_OFFSETS;
    const kSig = residualK * sig;
    const sx = new Float32Array(128), sy = new Float32Array(128);
    const sRef = new Float32Array(128), sGx = new Float32Array(128), sGy = new Float32Array(128);
    const sWarp0 = new Float32Array(128);
    for (let ty = 0; ty < nTilesY; ty++) {
      for (let tx = 0; tx < nTilesX; tx++) {
        const i = ty * nTilesX + tx, o = i * 2;
        const pfx = prior[o], pfy = prior[o + 1];
        let n = 0;
        const x0 = tx * pitch, y0 = ty * pitch;
        for (let y = y0; y < y0 + winTile && n < 128; y += strideC) {
          for (let x = x0; x < x0 + winTile && n < 128; x += strideC) {
            const xi = Math.min(lv.w - 1, Math.max(0, Math.round(x)));
            const yi = Math.min(lv.h - 1, Math.max(0, Math.round(y)));
            const idx = yi * lv.w + xi;
            sx[n] = x; sy[n] = y; sRef[n] = lv.ref[idx];
            sGx[n] = gx[idx] * s; sGy[n] = gy[idx] * s;
            n++;
          }
        }
        const cBase = (slot * nTiles + i) * offsets.length;
        for (let oi = 0; oi < offsets.length; oi++) {
          const fy = pfy + offsets[oi];
          let robust = 0, ssd = 0;
          for (let j = 0; j < n; j++) {
            const warped = sampleBilinear(lv.comp, lv.w, lv.h,
              sx[j] + pfx * s, sy[j] + fy * s);
            if (offsets[oi] === 0) sWarp0[j] = warped;
            const res = sRef[j] - warped;
            const rn = res / kSig;
            robust += 0.5 * residualK * residualK * Math.log1p(rn * rn);
            const rs = res / sig;
            ssd += 0.5 * rs * rs;
          }
          dbg.costRobust[cBase + oi] = n ? robust / n : NaN;
          dbg.costSsd[cBase + oi] = n ? ssd / n : NaN;
        }
        // Gain/bias counterfactual at prior flow: ref ~ gain*warped+bias.
        let sw = 0, sr = 0, sww = 0, swr = 0;
        for (let j = 0; j < n; j++) {
          sw += sWarp0[j]; sr += sRef[j];
          sww += sWarp0[j] * sWarp0[j]; swr += sWarp0[j] * sRef[j];
        }
        const detG = n * sww - sw * sw;
        let gain = 1, bias = n ? (sr - sw) / n : 0;
        if (n > 1 && detG > 1e-12) {
          gain = Math.min(4, Math.max(0.25, (n * swr - sw * sr) / detG));
          bias = (sr - gain * sw) / n;
        }
        let axx = 0, axy = 0, ayy = 0, bx = 0, by = 0;
        let rAxx = 0, rAxy = 0, rAyy = 0, rBx = 0, rBy = 0;
        for (let j = 0; j < n; j++) {
          const res = sRef[j] - (gain * sWarp0[j] + bias);
          const rn = res / kSig;
          const wgt = 1 / (sig * sig * (1 + rn * rn));
          axx += wgt * sGx[j] * sGx[j];
          axy += wgt * sGx[j] * sGy[j];
          ayy += wgt * sGy[j] * sGy[j];
          bx += wgt * sGx[j] * res;
          by += wgt * sGy[j] * res;
          // Uncorrected twin on the same prior/subsamples: the isolated
          // gain/bias effect is dataFy - rawDataFy, not traj vs this.
          const resRaw = sRef[j] - sWarp0[j];
          const rnRaw = resRaw / kSig;
          const wRaw = 1 / (sig * sig * (1 + rnRaw * rnRaw));
          rAxx += wRaw * sGx[j] * sGx[j];
          rAxy += wRaw * sGx[j] * sGy[j];
          rAyy += wRaw * sGy[j] * sGy[j];
          rBx += wRaw * sGx[j] * resRaw;
          rBy += wRaw * sGy[j] * resRaw;
        }
        const [dsx, dsy] = dataOnlyStep(axx, axy, ayy, bx, by);
        const [rdsx, rdsy] = dataOnlyStep(rAxx, rAxy, rAyy, rBx, rBy);
        const G = PROB_DEBUG_GAINBIAS;
        const gb = (slot * nTiles + i) * PROB_DEBUG_GAINBIAS_STRIDE;
        dbg.gainBias[gb + G.gain] = gain;
        dbg.gainBias[gb + G.bias] = bias;
        dbg.gainBias[gb + G.dataFx] = pfx + dsx;
        dbg.gainBias[gb + G.dataFy] = pfy + dsy;
        dbg.gainBias[gb + G.rawDataFx] = pfx + rdsx;
        dbg.gainBias[gb + G.rawDataFy] = pfy + rdsy;
      }
    }
  };

  // State: mean + covariance per tile. Prior at coarsest level.
  let mean = priorMean;
  const cov = new Float32Array(nTiles * 3);
  for (let i = 0; i < nTiles; i++) {
    if (fusedCov) {
      cov[i * 3] = fusedCov[i * 3] * covScale(i);
      cov[i * 3 + 1] = fusedCov[i * 3 + 1] * covScale(i);
      cov[i * 3 + 2] = fusedCov[i * 3 + 2] * covScale(i);
    } else {
      const pv = priorVar * covScale(i);
      cov[i * 3] = pv; cov[i * 3 + 2] = pv;
    }
  }

  for (let li = 0; li < levels.length; li++) {
    const lv = levels[li];
    const { gx, gy } = levelGrads[li];
    if (li > 0) {
      // Transition: prior mean = coarser posterior; covariance inflated
      // by process noise omega*I (paper eq. 54, in level-0 units).
      for (let i = 0; i < nTiles; i++) {
        const pn = processNoise * covScale(i);
        cov[i * 3] += pn;
        cov[i * 3 + 2] += pn;
      }
    }
    const prior = Float32Array.from(mean);
    const priorCov = Float32Array.from(cov);
    const s = lv.scale;
    // Window geometry must scale with the level, NOT use lv.tile:
    // tileSizeArray floors at 8, so at coarse levels lv.tile/2 is larger
    // than the true tile pitch in level px and window origins run off
    // the plane (clamping superimposes the field onto itself in the
    // upper-left quadrant(s)). True pitch = finest pitch * scale.
    const winTile = finest.tile * s;
    const pitch = winTile / 2;
    const stride = Math.max(1, Math.round(winTile / windowSamples));

    for (let iter = 0; iter < iterations; iter++) {
      for (let ty = 0; ty < nTilesY; ty++) {
        for (let tx = 0; tx < nTilesX; tx++) {
          const i = ty * nTilesX + tx, o = i * 2;
          const fx = mean[o], fy = mean[o + 1];
          // Information accumulation: Y = Y_prior + sum H^T R^-1 H,
          // y = y_prior + sum H^T R^-1 z, with pseudomeasurement
          // z = residual + H * f_current (paper eq. 63/70/71), i.e.
          // equivalently solve for delta = f - f_current:
          //   (Y_prior + A) delta = b - Y_prior (f_current - prior)
          // A = sum w g g^T, b = sum w g * residual, w = 1/R,
          // g = d residual / d flow (level-0 px) = -grad * scale...
          // sign: residual = ref - comp(x + f); d residual/df =
          // -grad_comp * s. Using ref gradients as the derivative
          // approx (as sr_lk), the GN step is +H^-1 sum grad*residual
          // with H = sum grad grad^T s^2. Keep that convention.
          let axx = 0, axy = 0, ayy = 0, bx = 0, by = 0, noiseInfo = 0;
          // Debug halves split (final iteration, coarsest/finest only):
          // raw per-half b_y / A_yy / residual stats, pre-EIV.
          const dbgHalves = dbg && iter === iterations - 1 && dbgSlotOf(li) >= 0;
          let hTopBy = 0, hTopAyy = 0, hTopRes = 0, hTopRes2 = 0, hTopN = 0;
          let hBotBy = 0, hBotAyy = 0, hBotRes = 0, hBotRes2 = 0, hBotN = 0;
          const x0 = tx * pitch, y0 = ty * pitch;
          if (gbScratch) {
            // Gain/bias compensation (see PROB_LK_GAIN_BIAS): collect
            // window samples at the current flow, ridge-fit
            // ref ~ gain*comp + bias with robust weights from the
            // uncorrected residual, then accumulate A/b from corrected
            // residuals with gain-scaled gradients and R recomputed
            // from the corrected residual.
            const { ref: sRef, comp: sComp, gx: sGx, gy: sGy, top: sTop } = gbScratch;
            let n = 0;
            let sw = 0, swc = 0, swr = 0, swcc = 0, swcr = 0;
            for (let y = y0; y < y0 + winTile; y += stride) {
              for (let x = x0; x < x0 + winTile; x += stride) {
                const xi = Math.min(lv.w - 1, Math.max(0, Math.round(x)));
                const yi = Math.min(lv.h - 1, Math.max(0, Math.round(y)));
                const idx = yi * lv.w + xi;
                const warped = sampleBilinear(lv.comp, lv.w, lv.h,
                  x + fx * s, y + fy * s);
                const res = lv.ref[idx] - warped;
                const rNorm = res / (residualK * sig);
                const wHat = 1 / (1 + rNorm * rNorm); // sigma^2 * (1/R)
                sRef[n] = lv.ref[idx]; sComp[n] = warped;
                sGx[n] = gx[idx] * s; sGy[n] = gy[idx] * s;
                sTop[n] = y < y0 + winTile / 2 ? 1 : 0;
                n++;
                sw += wHat; swc += wHat * warped; swr += wHat * lv.ref[idx];
                swcc += wHat * warped * warped; swcr += wHat * warped * lv.ref[idx];
              }
            }
            // Ridge toward (1, 0): objective sum wHat*(r-gain*c-bias)^2
            // + lamG*(gain-1)^2 + lamB*bias^2, lam in wHat units (see
            // constants). Solve the 2x2 normal equations.
            const lamG = (sig * sig)
              / (PROB_LK_GAIN_BIAS_GAIN_STD * PROB_LK_GAIN_BIAS_GAIN_STD);
            const lamB = 1 / (PROB_LK_GAIN_BIAS_BIAS_STD_SIGMA
              * PROB_LK_GAIN_BIAS_BIAS_STD_SIGMA);
            const m00 = swcc + lamG, m01 = swc, m11 = sw + lamB;
            const rhs0 = swcr + lamG, rhs1 = swr;
            const detG = m00 * m11 - m01 * m01;
            let gain = 1, bias = 0;
            if (detG > 1e-18) {
              gain = (m11 * rhs0 - m01 * rhs1) / detG;
              bias = (m00 * rhs1 - m01 * rhs0) / detG;
            }
            gain = Math.min(PROB_LK_GAIN_BIAS_GAIN_MAX,
              Math.max(PROB_LK_GAIN_BIAS_GAIN_MIN, gain));
            bias = Math.min(PROB_LK_GAIN_BIAS_BIAS_MAX,
              Math.max(-PROB_LK_GAIN_BIAS_BIAS_MAX, bias));
            gain = 1 + gainBiasStrength * (gain - 1);
            bias = gainBiasStrength * bias;
            for (let j = 0; j < n; j++) {
              const res = sRef[j] - (gain * sComp[j] + bias);
              const rNorm = res / (residualK * sig);
              const wgt = 1 / (sig * sig * (1 + rNorm * rNorm));
              const gxv = gain * sGx[j], gyv = gain * sGy[j];
              axx += wgt * gxv * gxv;
              axy += wgt * gxv * gyv;
              ayy += wgt * gyv * gyv;
              noiseInfo += wgt * sig * sig * 0.25 * s * s * gain * gain;
              bx += wgt * gxv * res;
              by += wgt * gyv * res;
              if (dbgHalves) {
                if (sTop[j]) {
                  hTopBy += wgt * gyv * res; hTopAyy += wgt * gyv * gyv;
                  hTopRes += res; hTopRes2 += res * res; hTopN++;
                } else {
                  hBotBy += wgt * gyv * res; hBotAyy += wgt * gyv * gyv;
                  hBotRes += res; hBotRes2 += res * res; hBotN++;
                }
              }
            }
          } else {
            for (let y = y0; y < y0 + winTile; y += stride) {
              for (let x = x0; x < x0 + winTile; x += stride) {
                const xi = Math.min(lv.w - 1, Math.max(0, Math.round(x)));
                const yi = Math.min(lv.h - 1, Math.max(0, Math.round(y)));
                const idx = yi * lv.w + xi;
                const warped = sampleBilinear(lv.comp, lv.w, lv.h,
                  x + fx * s, y + fy * s);
                const res = lv.ref[idx] - warped;
                const rNorm = res / (residualK * sig);
                const wgt = 1 / (sig * sig * (1 + rNorm * rNorm));
                const gxv = gx[idx] * s, gyv = gy[idx] * s;
                axx += wgt * gxv * gxv;
                axy += wgt * gxv * gyv;
                ayy += wgt * gyv * gyv;
                // Noise debias (see seed confidence): E[g g^T] for pure
                // plane noise is (sigma^2/4) I per axis in level-0 units
                // (gradient scaled by s). Subtracting it keeps noise-only
                // tiles from accumulating spurious information — without
                // this, H^T R^-1 H in a dark flat tile rivals real detail
                // and the posterior chases noise exactly like plain LK.
                noiseInfo += wgt * sig * sig * 0.25 * s * s;
                bx += wgt * gxv * res;
                by += wgt * gyv * res;
                if (dbgHalves) {
                  if (y < y0 + winTile / 2) {
                    hTopBy += wgt * gyv * res; hTopAyy += wgt * gyv * gyv;
                    hTopRes += res; hTopRes2 += res * res; hTopN++;
                  } else {
                    hBotBy += wgt * gyv * res; hBotAyy += wgt * gyv * gyv;
                    hBotRes += res; hBotRes2 += res * res; hBotN++;
                  }
                }
              }
            }
          }
          // Raw (pre-EIV) A/b snapshot for the data-term diagnostic.
          const dbgRaw = (dbg && iter === iterations - 1)
            ? [axx, axy, ayy, bx, by] : null;
          // Errors-in-variables correction: gradients are noisy too.
          // A_raw includes expected noise information noiseInfo*I, and
          // b's noise is consistent with A_raw, not with the signal
          // part — so shrink both in A_raw's eigenbasis: eigenvalue
          // lambda -> max(lambda - noiseInfo, 0), and b's component
          // along that eigenvector by the same ratio. Flat noisy tile:
          // both eigenvalues ~ noiseInfo, A_eff ~ 0, b_shrunk ~ 0,
          // posterior = prior. Textured: lambda >> noiseInfo, ordinary
          // LK. Aperture: normal eigenvalue survives, tangential dies.
          {
            const tr = axx + ayy, df = axx - ayy;
            const disc = Math.sqrt(df * df + 4 * axy * axy);
            const l1 = (tr + disc) / 2, l2 = Math.max((tr - disc) / 2, 0);
            // eigenvector for l1
            let vx = axy, vy = l1 - axx;
            if (Math.abs(vx) + Math.abs(vy) < 1e-12) { vx = 1; vy = 0; }
            const vn = Math.hypot(vx, vy); vx /= vn; vy /= vn;
            const e1 = Math.max(l1 - noiseInfo, 0), e2 = Math.max(l2 - noiseInfo, 0);
            const b1 = vx * bx + vy * by;          // along v
            const b2 = -vy * bx + vx * by;         // along v-perp
            const s1 = l1 > 1e-12 ? e1 / l1 : 0;
            const s2 = l2 > 1e-12 ? e2 / l2 : 0;
            bx = vx * s1 * b1 - vy * s2 * b2;
            by = vy * s1 * b1 + vx * s2 * b2;
            axx = e1 * vx * vx + e2 * vy * vy;
            ayy = e1 * vy * vy + e2 * vx * vx;
            axy = (e1 - e2) * vx * vy;
          }
          // Prior precision Y_prior = P_prior^-1.
          const pxx = priorCov[i * 3], pxy = priorCov[i * 3 + 1], pyy = priorCov[i * 3 + 2];
          const pdet = Math.max(pxx * pyy - pxy * pxy, 1e-12);
          const yxx = pyy / pdet, yxy = -pxy / pdet, yyy = pxx / pdet;
          const mxx = yxx + axx, mxy = yxy + axy, myy = yyy + ayy;
          const dxPrior = fx - prior[o], dyPrior = fy - prior[o + 1];
          const rx = bx - (yxx * dxPrior + yxy * dyPrior);
          const ry = by - (yxy * dxPrior + yyy * dyPrior);
          const det = Math.max(mxx * myy - mxy * mxy, 1e-12);
          let ddx = (myy * rx - mxy * ry) / det;
          let ddy = (mxx * ry - mxy * rx) / det;
          // Clamp per-iteration step (level-0 px) like sr_lk's clamp:
          // IEKF relinearization handles the rest; wild steps mean the
          // linearization broke, not that flow really jumps.
          const clamp = clampPx / Math.max(s, 0.125);
          const dbgClamped = dbg && (Math.abs(ddx) > clamp || Math.abs(ddy) > clamp);
          ddx = Math.min(clamp, Math.max(-clamp, ddx));
          ddy = Math.min(clamp, Math.max(-clamp, ddy));
          mean[o] = fx + ddx;
          mean[o + 1] = fy + ddy;
          if (iter === iterations - 1) {
            if (dbg) {
              const F = PROB_DEBUG_TRAJ;
              const t = (li * nTiles + i) * PROB_DEBUG_TRAJ_STRIDE;
              const [dsx, dsy] = dataOnlyStep(dbgRaw[0], dbgRaw[1], dbgRaw[2], dbgRaw[3], dbgRaw[4]);
              dbg.traj[t + F.priorFx] = prior[o];
              dbg.traj[t + F.priorFy] = prior[o + 1];
              dbg.traj[t + F.linFx] = fx;
              dbg.traj[t + F.linFy] = fy;
              dbg.traj[t + F.postFx] = mean[o];
              dbg.traj[t + F.postFy] = mean[o + 1];
              dbg.traj[t + F.dataFx] = fx + dsx;
              dbg.traj[t + F.dataFy] = fy + dsy;
              dbg.traj[t + F.aXX] = dbgRaw[0];
              dbg.traj[t + F.aYY] = dbgRaw[2];
              dbg.traj[t + F.bX] = dbgRaw[3];
              dbg.traj[t + F.bY] = dbgRaw[4];
              {
                const trR = dbgRaw[0] + dbgRaw[2], dfR = dbgRaw[0] - dbgRaw[2];
                const discR = Math.sqrt(dfR * dfR + 4 * dbgRaw[1] * dbgRaw[1]);
                const e1R = (trR + discR) / 2, e2R = Math.max((trR - discR) / 2, 0);
                dbg.traj[t + F.cond] = e2R > 0
                  ? Math.min(999, Math.sqrt(e1R / e2R)) : 999;
              }
              dbg.clamped[li * nTiles + i] = dbgClamped ? 1 : 0;
              const slot = dbgSlotOf(li);
              if (slot >= 0) {
                const Hf = PROB_DEBUG_HALVES;
                const hb = (slot * nTiles + i) * PROB_DEBUG_HALVES_STRIDE;
                dbg.halves[hb + Hf.topBy] = hTopBy;
                dbg.halves[hb + Hf.topAyy] = hTopAyy;
                dbg.halves[hb + Hf.topRms] = hTopN ? Math.sqrt(hTopRes2 / hTopN) : NaN;
                dbg.halves[hb + Hf.topMean] = hTopN ? hTopRes / hTopN : NaN;
                dbg.halves[hb + Hf.botBy] = hBotBy;
                dbg.halves[hb + Hf.botAyy] = hBotAyy;
                dbg.halves[hb + Hf.botRms] = hBotN ? Math.sqrt(hBotRes2 / hBotN) : NaN;
                dbg.halves[hb + Hf.botMean] = hBotN ? hBotRes / hBotN : NaN;
                dbg.halves[hb + Hf.topN] = hTopN;
                dbg.halves[hb + Hf.botN] = hBotN;
              }
            }
            // Posterior covariance = Y_post^-1.
            cov[i * 3] = myy / det;
            cov[i * 3 + 1] = -mxy / det;
            cov[i * 3 + 2] = mxx / det;
          }
        }
      }
    }
    if (dbg) captureDebugCost(li, lv, gx, gy, prior, winTile, pitch);
    if (onStage) {
      const level = lv.level ?? Math.round(Math.log2(1 / Math.max(lv.scale, 1e-6)));
      onStage({ kind: 'probLK', level }, Float32Array.from(mean));
    }
  }
  // Debug surfaces (diagnostic only): seed confidence, dilated edge
  // proximity e (null when unconditioned), posterior cov as before.
  const priorVarTiles = new Float32Array(nTiles);
  for (let i = 0; i < nTiles; i++) {
    priorVarTiles[i] = ((fusedCov ? (fusedCov[i*3]+fusedCov[i*3+2])/2 : priorVar) + processNoise * Math.max(0, levels.length - 1)) * covScale(i);
  }
  return { flow: mean, cov, conf: seedConf, edgeE: edgeFactor, priorVarTiles, debugData: dbg };
}
