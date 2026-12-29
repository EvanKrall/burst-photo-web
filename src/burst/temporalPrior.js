// Temporal-chain prior for the 'pyramid+temporalPrior' aligner: the pyramid
// search stays the primary search (stock kernels, stock scoring), but each
// comparison frame is aligned outward from the reference in temporal order
// and the temporal neighbor's posterior flow predicts where this frame's
// search should be centered and (weakly, saturatingly) scored — the
// probLK chain-prior idea (probLK.js) transplanted into the discrete
// pyramid matcher. Reference-adjacent frames DO get the chain prior in its
// proper form: the reference posterior is a delta at zero flow, so one
// prediction step gives a zero-centered prior with process-noise variance
// (temporalRefSigmaL0 — large, because that "prediction error" is the full
// inter-frame motion, not a velocity-extrapolation residual). It enters
// through the scoring term only: centering stays stock full-depth (which
// already starts at zero at the coarsest level), because seeding shallow
// at zero would cap capture at the residual range around zero and lose
// exactly the large first-hop motion the prior must not shrink. Their
// posteriors then seed the chain and provide the first velocity estimate.
//
// Where the prior enters, and the over-conditioning budget
// ----------------------------------------------------------
// The same prior evidence can be spent in three places: (1) search
// CENTERING (the seed grid / corrected parent field decides which
// candidates each level evaluates), (2) candidate SCORING (a penalty term
// added to the data cost at every level), and (3) the optional SR-LK
// refinement. Spent naively at full strength in all three, at every level
// and every LK iteration, the prior is effectively exponentiated: level
// picks made under the prior become the next level's centers AND the
// scoring reference, so one neighbor prediction can outweigh the frame's
// own data many times over — exactly the lock-in failure (wrong neighbor
// flow, dragged subject boundary, accumulated chain drift) the feature
// must avoid. The countermeasures implemented here, per place:
//
// 1. Centering is free of charge but bounded: the seed level is chosen by
//    the usual residual-capture rule (affineSeedLevel), so the search
//    window around the prediction still spans the configured residual
//    distance; centering alone adds no penalty term.
// 2. Scoring spends the prior ONCE as a budget: `weight` is a TOTAL
//    capped penalty (fraction of the tile's best data cost, via the
//    saturating rho = 1−exp(−d²/σ²) form the edge-prior kernels use),
//    split across the active pyramid levels with geometric decay
//    (levelPriorWeights) — levels do not each get the full weight.
//    The cap means strong data always overrides: the prior can only
//    break ties and veto implausible jumps, never outvote clear evidence.
//    Sigma inflates with temporal gap (priorSigmaL0), and the velocity
//    prediction reuses probLK's smoothed/clamped chainPriorMean, so a
//    stale or extrapolated neighbor is a wide, weak prior, not a sharp one.
// 3. SR-LK uses the prior's SLOPE only: the tile warp model becomes
//    flow + ∇prior·(x−center), i.e. the prior supplies the local
//    deformation shape inside the tile window while the LK translation
//    (the value) is fit purely to this frame's data. No value penalty is
//    added in the LK objective at all, and because each iteration
//    optimizes the same objective, iterations do not compound the prior.
//    (For reference-adjacent frames the prior slope is the zero field's —
//    no shape to contribute — so the slope comes from the frame's own
//    pyramid grid instead.)
//
// Affine-first innovation form (plan.affineFirst + this aligner): the
// global affine supplies each frame's A_f (a level-0 flow grid; the
// existing GPU/CPU global-affine estimator, see computeAffineFlowGrids-
// Level0 in align.js). The chain state then stores the innovation
// I = flow - A_f and its velocity, and the prior prediction is
// A_f + predicted innovation — scoring compares candidates against that
// affine-inclusive grid, the search seeds at the affine residual level
// centered on it (reference hop included), and the slope-LK slope comes
// from it. Sigma is the innovation scale (priorSigmaL0) on every hop:
// the affine has already absorbed the global inter-frame motion whose
// uncertainty the large reference-hop sigma (temporalRefSigmaL0) exists
// to cover. ICM's innovation-difference form is unchanged (the prior
// grids it subtracts are now affine-inclusive). With affineFirst off,
// A_f is absent and every path above is exactly as before. Residual
// double-counting: none in scoring/seeding — the affine evidence enters
// only through A_f (centering + prior mean), the chain evidence only
// through the innovation prediction; the one overlap is that a neighbor
// innovation measured against its own A_nb is extrapolated onto A_f,
// which is the intended transfer, not a second spend of A_nb itself.
//
// Deliberately NOT done (further countermeasures, available if the chain
// proves too sticky in practice): edge-gating the velocity smoothing
// (probLK does this for its seed diffusion; here the saturating cap plus
// data term carry boundary tiles), per-tile prior covariance from the
// neighbor's matcher margins (the matcher discards its score surface —
// see probLK.js header), and a backward smoothing pass (results chained
// forward/backward from the reference could be averaged where both
// directions predict a frame; that would double-spend the same evidence
// again unless the weights are halved).
//
// Pure JS (mesh_warp.js / segment_prior.js / probLK.js chain prediction
// only): unit-testable in Node (test/temporal_prior.mjs).

import { fractionToL0, sampleGridShift } from '../mesh_warp.js';
import { tileWindowFractions } from '../segment_prior.js';
import { chainPriorMean } from './probLK.js';

// Total prior penalty budget across all active pyramid levels, as a
// fraction of a tile's best data cost (the saturating rho caps each
// level's contribution at its share). 0.3 ≈ the edge prior's effective
// per-level cap is NOT exceeded in total despite being spent per level.
export const TEMPORAL_PRIOR_WEIGHT = 0.3;
// Prior sigma at gap 1, level-0 px (before gap inflation). The rho term
// reaches half its cap at |candidate − prior| ≈ 1.18σ.
export const TEMPORAL_PRIOR_SIGMA0 = 2.0;
// Per-step sigma growth (level-0 px, added in quadrature per temporal
// step of gap): a frame 3 steps from its processed neighbor predicts
// with sqrt(σ0² + 3·1²), not σ0.
export const TEMPORAL_PRIOR_SIGMA_STEP = 1.0;
// Reference-hop process noise (level-0 px per temporal step, linear in
// gap — the velocity itself is unknown, so uncertainty grows with the
// accumulated motion, not its square root): the std of one step of
// absolute inter-frame motion. Typical handheld bursts move tens of
// level-0 px per frame; 24 keeps the zero-centered prior a tie-breaker
// in flat tiles without fighting real first-hop motion (the saturating
// rho is already flat well inside one step of motion at this sigma).
export const TEMPORAL_PRIOR_REF_SIGMA_STEP = 24;
// Geometric decay of the scoring budget from the coarsest active level
// (the seed level, where the search is most prior-shaped) to the finest.
export const TEMPORAL_PRIOR_LEVEL_DECAY = 0.5;
// Spatial smoothness (ICM refinement, icm_refine_tile kernel in
// kernels.js): after each level's pick, checkerboard sweeps re-pick each
// tile from {own, 4-neighbors, temporal prior, neighbor median} minimizing
// recomputed data cost + Σ_j w_ij·rho(Δinnovation) with the total budget
// split geometrically across active levels (levelPriorWeights, like the
// temporal scoring budget — both saturating, so strong data wins). The
// pairwise term uses INNOVATION differences (f−tp_i)−(f_j−tp_j) when a
// temporal prior grid exists at that level (fits cleanly: the prior
// already encodes legitimate spatial flow variation from camera motion/
// parallax, so smoothness penalizes only deviation *change*), plain flow
// differences otherwise. Sigma follows the edge-prior convention
// (1.25 level px at every level). Tiles invalid at the prior flow
// (majority-OOB windows, see TILE_VALID_MIN_AREA_FRAC below) are excluded
// from the neighbor list entirely — no candidate, no median member, no
// pairwise term — while an invalid center tile may still adopt a valid
// neighbor or the prior candidate.
export const TEMPORAL_SMOOTH_SIGMA = 1.25;
// Checkerboard sweeps per level (each sweep = both parities): enough for
// a nonsense patch to be overrun from its boundary at coarse levels
// (1 coarse tile ≈ several fine tiles of propagation per sweep).
export const TEMPORAL_SMOOTH_SWEEPS = 4;
// In-search spatial prior (find_best_tile_alignment_temporal, gated by
// the same smoothness slider): candidates additionally pay a saturating
// penalty for their innovation (candidate - prior) deviating from the
// median neighbor innovation of the corrected parent field — valid
// neighbors only, same-side only when an edge map gates (weight > 0.5).
// Budget: this spends TEMPORAL_SPATIAL_PRIOR_SHARE of each level's
// smoothness share DURING the pick; ICM keeps the remaining share
// after the pick. Total smoothness spend per level is unchanged (one
// budget, split in-search vs post-pick), both terms saturating.
// temporalPriorOptions.spatialAdditive (default on, sweep winner)
// spends the in-search share ON TOP of a full ICM share instead (total
// 1+SHARE× per level), and spatialPrior:false disables the in-search
// term entirely.
export const TEMPORAL_SPATIAL_PRIOR_SHARE = 0.5;
// Fold barrier (ICM, and the in-search spatial prior when enabled via
// temporalPriorOptions.foldInSearch): candidates pay a saturating
// penalty per neighbor-ordering violation — warped tile positions must
// stay monotonic (tile i must not cross its left/right/up/down
// neighbor's warped position; violation = how far past the neighbor it
// lands, in level px, vs the tile pitch). Weighted by the same-side
// edge weight (free fold across a semantic edge), valid neighbors only,
// sigma = TEMPORAL_SMOOTH_SIGMA. Saturating, so true occlusions whose
// relative motion exceeds a pitch can still fold, at a bounded cost.
// Budget: multiplier on the ICM pairwise scale (TEMPORAL_FOLD_PENALTY_K
// × pair_k × bestData per neighbor term); the in-search term rides the
// spatial share's scale the same way. foldPenalty:false disables both.
export const TEMPORAL_FOLD_PENALTY_K = 1.0;
// Distribution ICM (mean-field/BP over candidate distributions,
// kernels.js dist_*): replaces candidate-adoption ICM behind
// temporalPriorOptions.distIcm (default on) when smoothness > 0 and a
// temporal prior is active. Support is the union (distUnion, default
// on): own 5x5 residuals + neighbor MAP/mean-implied positions +
// prior + neighbor median (35 slots, built pre-sweep); messages are
// products (log-sums) over the neighbor's full support with the same
// saturating innovation kernel + fold barrier, edge-gated, valid
// neighbors only; damping 0.5 (distDamping), temperature anchored to
// the noise model (distTempScale, default 1). Output is the posterior
// mean rounded to the level grid (distOutput:'map' for MAP; the LK
// stage then recovers subpixel). Measured on owlet TP+affine s1:
// union+mean beat both candidate ICM and 25-slot BP on det<0, slope
// and NE-region folds at hops 20/51 (see kernels/align comments).
// Per-tile validity for the chain state and ICM: a tile is VALID iff, at
// its chosen flow, its window center lands inside the (unpadded) comp
// frame AND at least this fraction of the window's area overlaps the
// frame. Border tiles whose windows sample mostly padding tie on the
// sentinel data cost and their picks are prior-decided garbage; measured
// on owlet, that garbage (stored as posterior/innovation/velocity) is
// what creeps inward hop by hop. Invalid tiles are excluded from chain
// prediction inputs and velocity (velocity zeroed at store), from ICM
// neighbor candidates/median/pairwise terms, and their prior is
// re-initialized (affine A_f when present, else the valid-tile median)
// with no stale velocity — see computeTileValidity below and the
// temporalPrior branch in align.js. The threshold is deliberately
// measured on owlet (TP+affine, hops 20/51): 0.9 + overwrite beat 0.5
// and each lever alone on det<0 overall/edge at both hops — tiles whose
// windows are <90% in-bounds still tie on sentinel costs often enough to
// contaminate the chain at the lenient threshold.
// temporalPriorOptions.validMinAreaFrac overrides the threshold per call
// (align.js); validOverwrite (also an option there, default on) replaces
// invalid tiles' returned flow with the re-init prior at chain-store.
export const TILE_VALID_MIN_AREA_FRAC = 0.9;

/**
 * Validity mask (Uint8Array, 1=valid) for a flow grid at one pyramid
 * level. `texels` are flows in that level's px (any numeric array);
 * tile centers use the standard level geometry ((tx+1)·tile/2 in level
 * px -> sensor via cumDownscale, minus pad), window half-extent is
 * tileLevelPx·cumDownscale/2 sensor px, frame bounds are the unpadded
 * [0,frameW)×[0,frameH) sensor rect.
 */
export function computeTileValidity(texels, gridW, gridH, { tileLevelPx, cumDownscale, padX, padY, frameW, frameH, minAreaFrac = TILE_VALID_MIN_AREA_FRAC }) {
  const valid = new Uint8Array(gridW * gridH);
  const half = tileLevelPx * cumDownscale / 2;
  const winArea = (2 * half) * (2 * half);
  for (let ty = 0; ty < gridH; ty++) {
    const cy = cumDownscale * ((ty + 1) * tileLevelPx / 2) + cumDownscale / 2 - 0.5 - padY;
    for (let tx = 0; tx < gridW; tx++) {
      const cx = cumDownscale * ((tx + 1) * tileLevelPx / 2) + cumDownscale / 2 - 0.5 - padX;
      const o = (ty * gridW + tx) * 2;
      const sx = cx + texels[o] * cumDownscale;
      const sy = cy + texels[o + 1] * cumDownscale;
      if (sx < 0 || sy < 0 || sx >= frameW || sy >= frameH) continue;
      const ox = Math.min(sx + half, frameW) - Math.max(sx - half, 0);
      const oy = Math.min(sy + half, frameH) - Math.max(sy - half, 0);
      if (ox > 0 && oy > 0 && (ox * oy) / winArea >= minAreaFrac) valid[ty * gridW + tx] = 1;
    }
  }
  return valid;
}

/**
 * Per-component median of a 2-comp grid over VALID tiles only (the
 * re-initialization value for invalid tiles in the plain, non-affine
 * form). Falls back to the all-tile median when no tile is valid.
 */
export function validComponentMedians(grid, valid) {
  const n = valid.length;
  const medOf = (c, useValid) => {
    const vals = [];
    for (let i = 0; i < n; i++) if (!useValid || valid[i]) vals.push(grid[i * 2 + c]);
    if (!vals.length) return 0;
    vals.sort((a, b) => a - b);
    return vals[vals.length >> 1];
  };
  const anyValid = valid.some((v) => v);
  return [medOf(0, anyValid), medOf(1, anyValid)];
}
// Clamp on prior slope components (LK px of flow per LK px of position):
// a fold in the predicted field must not fold the LK warp model.
export const TEMPORAL_PRIOR_GRAD_CLAMP = 0.75;

export const TEMPORAL_PRIOR_DEFAULTS = Object.freeze({
  weight: TEMPORAL_PRIOR_WEIGHT,
  sigma: TEMPORAL_PRIOR_SIGMA0,
  lk: true,
  velocity: true,
});

/**
 * Per-level prior weights splitting the total budget across the active
 * levels (seed level → finest), geometric decay from the coarsest active
 * level. Returns Float64Array(activeLevels) indexed by depth (0 = the
 * coarsest active level); shares sum to `totalWeight` (up to fp error).
 */
export function levelPriorWeights(totalWeight, activeLevels, decay = TEMPORAL_PRIOR_LEVEL_DECAY) {
  const n = Math.max(0, Math.floor(activeLevels) || 0);
  const out = new Float64Array(n);
  if (!n || !(totalWeight > 0)) return out;
  let sum = 0;
  for (let d = 0; d < n; d++) sum += decay ** d;
  for (let d = 0; d < n; d++) out[d] = (totalWeight * (decay ** d)) / sum;
  return out;
}

/** Prior sigma (level-0 px) for a prediction `gap` temporal steps away. */
export function priorSigmaL0(sigma0, gap, step = TEMPORAL_PRIOR_SIGMA_STEP) {
  const s0 = Math.max(0.05, sigma0 || TEMPORAL_PRIOR_SIGMA0);
  const g = Math.max(1, Math.round(gap) || 1);
  return Math.sqrt(s0 * s0 + g * step * step);
}

/**
 * Process-noise sigma (level-0 px) for a zero-centered prior `gap` steps
 * from the reference: sqrt(σ0² + (gap·REF_SIGMA_STEP)²). This is the
 * chain-prediction covariance of the reference delta propagating one
 * step (mean stays zero, variance grows by the motion innovation) —
 * deliberately NOT priorSigmaL0, whose σ0 is a velocity-extrapolation
 * residual scale an order of magnitude smaller.
 */
export function temporalRefSigmaL0(sigma0, gap, step = TEMPORAL_PRIOR_REF_SIGMA_STEP) {
  const s0 = Math.max(0.05, sigma0 || TEMPORAL_PRIOR_SIGMA0);
  const g = Math.max(1, Math.round(gap) || 1);
  return Math.sqrt(s0 * s0 + (g * step) * (g * step));
}

/**
 * Predicted prior flow (level-0 px, Float32Array) for the next frame
 * outward: the neighbor posterior plus its (gap/dir-scaled, 3×3-smoothed,
 * magnitude-clamped) velocity — probLK's chainPriorMean, shared verbatim.
 * `velocity` is per single temporal step in the outward direction sign
 * convention of the caller (see align.js: (flow − nbFlow)/(gap·dir)).
 */
export function predictTemporalPrior(nbFlow, velocity, gap, dir, nTilesX, nTilesY, pitchL0, enabled = true) {
  if (!enabled || !velocity) return Float32Array.from(nbFlow);
  const scaled = Float32Array.from(velocity, (v) => v * gap * dir);
  // Velocity-deviation decay rho^gap (rho=0.85/step): extrapolated motion
  // unsupported by data (border tiles) decays geometrically instead of
  // integrating into drift; see chainPriorMean.
  return chainPriorMean(nbFlow, scaled, nTilesX, nTilesY, pitchL0, 12 * gap, 0.85 ** Math.max(1, Math.round(gap) || 1));
}

/**
 * Resample a level-0 prior flow grid onto one pyramid level's tile grid:
 * bilinear value at each level tile's window center (tileWindowFractions,
 * unclamped), converted to that level's px and rounded to integers (the
 * find-best kernel's buffers are vec2<i32>). `geom0` is a gridGeomFrom()
 * level-0 geom; `levelGeom` is {gridW, gridH, tileSize, cumDownscale,
 * frameW, frameH, padX, padY} for the target level.
 */
export function resamplePriorLevel(predictedL0, geom0, levelGeom) {
  const { gridW, gridH, cumDownscale } = levelGeom;
  const g = {
    gridW, gridH, tileSize: levelGeom.tileSize, downscale: cumDownscale,
    frameW: levelGeom.frameW, frameH: levelGeom.frameH,
    padX: levelGeom.padX, padY: levelGeom.padY,
  };
  const out = new Int32Array(gridW * gridH * 2);
  const toLevel = geom0.downscale / cumDownscale;
  for (let ty = 0; ty < gridH; ty++) {
    for (let tx = 0; tx < gridW; tx++) {
      const r = tileWindowFractions(tx, ty, g);
      const p = fractionToL0((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2, geom0);
      const [dx, dy] = sampleGridShift(predictedL0, geom0, p.x, p.y);
      const o = (ty * gridW + tx) * 2;
      out[o] = Math.round(dx * toLevel);
      out[o + 1] = Math.round(dy * toLevel);
    }
  }
  return out;
}

/**
 * Per-level prior grids + scoring parameters for one frame's search:
 * levels[seedLevel..0] resampled from the prediction, each with its
 * budget share of `totalWeight` and sigma2 (= 2σ² in that level's px,
 * the rho convention of the find-best kernels). `levelGeoms` is indexed
 * by pyramid level (entries may be null above the seed level).
 */
export function buildTemporalPriorLevels(predictedL0, geom0, levelGeoms, seedLevel, totalWeight, sigmaL0) {
  const active = seedLevel + 1;
  const weights = levelPriorWeights(totalWeight, active);
  const levels = {};
  for (let level = seedLevel; level >= 0; level--) {
    const lg = levelGeoms[level];
    if (!lg) throw new Error(`buildTemporalPriorLevels: missing level geom ${level}`);
    const sigmaLevelPx = Math.max(0.05, (sigmaL0 * geom0.downscale) / lg.cumDownscale);
    levels[level] = {
      texels: resamplePriorLevel(predictedL0, geom0, lg),
      w: lg.gridW, h: lg.gridH,
      weight: weights[seedLevel - level],
      sigma2: 2 * sigmaLevelPx * sigmaLevelPx,
    };
  }
  return { levels, weights };
}

/**
 * Per-tile prior flow gradients for the slope-adjusted SR-LK kernel:
 * central differences of the (LK-plane px) flow grid, one vec4 per tile
 * [dPx/dx, dPx/dy, dPy/dx, dPy/dy] (dimensionless), components clamped to
 * ±clampGrad. `pitchLK` is the node pitch in LK-plane px.
 */
export function priorSlopeGradients(gridLK, gridW, gridH, pitchLK, clampGrad = TEMPORAL_PRIOR_GRAD_CLAMP) {
  const out = new Float32Array(gridW * gridH * 4);
  const at = (tx, ty, c) => gridLK[(ty * gridW + tx) * 2 + c] || 0;
  const clampG = (v) => Math.min(clampGrad, Math.max(-clampGrad, Number.isFinite(v) ? v : 0));
  for (let ty = 0; ty < gridH; ty++) {
    for (let tx = 0; tx < gridW; tx++) {
      const xl = Math.max(0, tx - 1), xr = Math.min(gridW - 1, tx + 1);
      const yu = Math.max(0, ty - 1), yd = Math.min(gridH - 1, ty + 1);
      const dxDen = Math.max(1, xr - xl) * pitchLK;
      const dyDen = Math.max(1, yd - yu) * pitchLK;
      const o = (ty * gridW + tx) * 4;
      out[o] = clampG((at(xr, ty, 0) - at(xl, ty, 0)) / dxDen);
      out[o + 1] = clampG((at(tx, yd, 0) - at(tx, yu, 0)) / dyDen);
      out[o + 2] = clampG((at(xr, ty, 1) - at(xl, ty, 1)) / dxDen);
      out[o + 3] = clampG((at(tx, yd, 1) - at(tx, yu, 1)) / dyDen);
    }
  }
  return out;
}
