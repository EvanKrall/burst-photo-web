// CPU checks for the temporal-chain prior helpers (src/burst/temporalPrior.js)
// behind the 'pyramid+temporalPrior' aligner: prior budget splitting across
// levels (the anti-over-conditioning single-spend rule), gap-inflated sigma,
// velocity prediction, per-level prior resampling, and the slope gradients
// fed to the slope-adjusted SR-LK kernel.
// Run: node test/temporal_prior.mjs

import {
  levelPriorWeights, priorSigmaL0, temporalRefSigmaL0, predictTemporalPrior,
  resamplePriorLevel, buildTemporalPriorLevels, priorSlopeGradients,
  computeTileValidity, validComponentMedians, TILE_VALID_MIN_AREA_FRAC,
  TEMPORAL_PRIOR_DEFAULTS, TEMPORAL_SMOOTH_SIGMA, TEMPORAL_SMOOTH_SWEEPS, TEMPORAL_SPATIAL_PRIOR_SHARE,
} from '../src/burst/temporalPrior.js';
import { gridGeomFrom } from '../src/segment_prior.js';

let failures = 0;
const check = (label, ok, detail = '') => {
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${label}${detail ? ` — ${detail}` : ''}`);
  if (!ok) failures++;
};
const near = (a, b, tol = 1e-9) => Math.abs(a - b) <= tol;

// ---- budget splitting: shares sum to the TOTAL weight, geometric decay ----
{
  const w = levelPriorWeights(0.3, 4);
  const sum = [...w].reduce((a, b) => a + b, 0);
  check('levelPriorWeights sums to the total budget', near(sum, 0.3, 1e-12), `sum=${sum}`);
  check('levelPriorWeights decays geometrically from the coarsest active level',
    near(w[1] / w[0], 0.5, 1e-12) && near(w[3] / w[0], 0.125, 1e-12),
    [...w].map((v) => v.toFixed(4)).join(','));
  const one = levelPriorWeights(0.3, 1);
  check('levelPriorWeights single level gets the full budget', near(one[0], 0.3, 1e-12));
  check('levelPriorWeights zero/empty edge cases',
    levelPriorWeights(0, 4).every((v) => v === 0) && levelPriorWeights(0.3, 0).length === 0);
}

// ---- gap-inflated sigma ----
{
  check('priorSigmaL0 at gap 1', near(priorSigmaL0(2, 1), Math.sqrt(5), 1e-12),
    `${priorSigmaL0(2, 1)}`);
  check('priorSigmaL0 grows with gap', priorSigmaL0(2, 4) > priorSigmaL0(2, 2)
    && near(priorSigmaL0(2, 4), Math.sqrt(8), 1e-12), `${priorSigmaL0(2, 4)}`);
  check('priorSigmaL0 floors a zero sigma', priorSigmaL0(0, 1) >= 0.05);
  // Reference hop: zero-centered prior, process noise = absolute inter-frame
  // motion scale (linear in gap), NOT the extrapolation-residual scale.
  check('temporalRefSigmaL0 at gap 1 is the large step scale',
    near(temporalRefSigmaL0(2, 1), Math.sqrt(4 + 24 * 24), 1e-12),
    `${temporalRefSigmaL0(2, 1)}`);
  check('temporalRefSigmaL0 grows linearly with gap and dwarfs priorSigmaL0',
    near(temporalRefSigmaL0(2, 3), Math.sqrt(4 + 72 * 72), 1e-12)
    && temporalRefSigmaL0(2, 1) > priorSigmaL0(2, 1) * 5);
}

// ---- velocity prediction (constant fields: smoothing/clamp are identity) ----
{
  const GW = 6, GH = 5, n = GW * GH;
  const nb = new Float32Array(n * 2), vel = new Float32Array(n * 2);
  for (let i = 0; i < n; i++) { nb[i * 2] = 10; nb[i * 2 + 1] = -4; vel[i * 2] = 1.5; vel[i * 2 + 1] = 0.5; }
  const p1 = predictTemporalPrior(nb, vel, 1, 1, GW, GH, 8, true);
  check('predictTemporalPrior adds one step of velocity',
    near(p1[0], 11.5, 1e-6) && near(p1[1], -3.5, 1e-6), `${p1[0]},${p1[1]}`);
  const pGap = predictTemporalPrior(nb, vel, 3, -1, GW, GH, 8, true);
  check('predictTemporalPrior scales by gap*dir',
    near(pGap[0], 10 - 4.5, 1e-6) && near(pGap[1], -4 - 1.5, 1e-6), `${pGap[0]},${pGap[1]}`);
  const pOff = predictTemporalPrior(nb, vel, 2, 1, GW, GH, 8, false);
  check('predictTemporalPrior disabled = neighbor flow as-is',
    near(pOff[0], 10, 1e-12) && near(pOff[1], -4, 1e-12));
  const pNone = predictTemporalPrior(nb, null, 2, 1, GW, GH, 8, true);
  check('predictTemporalPrior null velocity = neighbor flow as-is',
    near(pNone[0], 10, 1e-12) && near(pNone[1], -4, 1e-12));
}

// ---- geometry shared by the resampling checks ----
const geom0 = gridGeomFrom({
  gridW: 8, gridH: 6, tileSize: 16, downscale: 2, frameW: 128, frameH: 96, padX: 16, padY: 16,
});
const constGrid = (dx, dy) => {
  const g = new Float32Array(8 * 6 * 2);
  for (let i = 0; i < 48; i++) { g[i * 2] = dx; g[i * 2 + 1] = dy; }
  return g;
};

// ---- per-level resampling ----
{
  const level0Geom = { gridW: 8, gridH: 6, tileSize: 16, cumDownscale: 2, frameW: 128, frameH: 96, padX: 16, padY: 16 };
  const out = resamplePriorLevel(constGrid(3, -2), geom0, level0Geom);
  let ok = out.length === 96;
  for (let i = 0; i < out.length; i += 2) ok &&= out[i] === 3 && out[i + 1] === -2;
  check('resamplePriorLevel constant field at level 0 = rounded texels', ok);

  // Coarser level (cum 4, tileSize halved, half the grid): l0 px -> level px halved.
  const level1Geom = { gridW: 4, gridH: 3, tileSize: 8, cumDownscale: 4, frameW: 128, frameH: 96, padX: 16, padY: 16 };
  const out1 = resamplePriorLevel(constGrid(4, -3), geom0, level1Geom);
  ok = out1.length === 24;
  // 4 l0 px * (2/4) = 2 level px; -3 * 0.5 = -1.5 -> rounds to -1/-2 (Math.round ties to +inf: -1)
  for (let i = 0; i < out1.length; i += 2) ok &&= out1[i] === 2 && out1[i + 1] === -1;
  check('resamplePriorLevel converts l0 px to level px', ok, JSON.stringify([...out1.slice(0, 4)]));

  // Linear field sampled at level-0 node centers reproduces node values.
  const lin = new Float32Array(48 * 2);
  for (let ty = 0; ty < 6; ty++) for (let tx = 0; tx < 8; tx++) {
    const o = (ty * 8 + tx) * 2;
    lin[o] = tx - 3; lin[o + 1] = ty * 0.5;
  }
  const outLin = resamplePriorLevel(lin, geom0, level0Geom);
  ok = true;
  for (let ty = 0; ty < 6; ty++) for (let tx = 0; tx < 8; tx++) {
    const o = (ty * 8 + tx) * 2;
    ok &&= outLin[o] === tx - 3 && outLin[o + 1] === Math.round(ty * 0.5);
  }
  check('resamplePriorLevel at node centers = node texels (linear field)', ok);
}

// ---- buildTemporalPriorLevels: weights + sigma2 conversion ----
{
  const levelGeoms = [
    { level: 0, gridW: 8, gridH: 6, tileSize: 16, cumDownscale: 2, frameW: 128, frameH: 96, padX: 16, padY: 16 },
    { level: 1, gridW: 4, gridH: 3, tileSize: 8, cumDownscale: 4, frameW: 128, frameH: 96, padX: 16, padY: 16 },
    { level: 2, gridW: 2, gridH: 2, tileSize: 4, cumDownscale: 8, frameW: 128, frameH: 96, padX: 16, padY: 16 },
  ];
  const { levels, weights } = buildTemporalPriorLevels(constGrid(2, 1), geom0, levelGeoms, 2, 0.3, 2);
  const wsum = [...weights].reduce((a, b) => a + b, 0);
  check('buildTemporalPriorLevels weights sum to total', near(wsum, 0.3, 1e-12), `${wsum}`);
  check('buildTemporalPriorLevels per-level weight shares decay coarse->fine',
    near(levels[2].weight, weights[0], 1e-12) && near(levels[0].weight, weights[2], 1e-12)
    && levels[2].weight > levels[1].weight && levels[1].weight > levels[0].weight,
    `L2=${levels[2].weight} L1=${levels[1].weight} L0=${levels[0].weight}`);
  // sigma2 = 2σ_level² with σ_level = σ_l0 * ds0/cum: σ_l0=2, ds0=2 ->
  // level0 (cum2): σ=2 -> 8; level1 (cum4): σ=1 -> 2; level2 (cum8): σ=0.5 -> 0.5
  check('buildTemporalPriorLevels sigma2 converts l0 sigma to level px',
    near(levels[0].sigma2, 8, 1e-12) && near(levels[1].sigma2, 2, 1e-12) && near(levels[2].sigma2, 0.5, 1e-12),
    `${levels[0].sigma2}/${levels[1].sigma2}/${levels[2].sigma2}`);
  check('buildTemporalPriorLevels grid dims + texel counts',
    levels[0].w === 8 && levels[1].w === 4 && levels[2].w === 2
    && levels[0].texels.length === 96 && levels[2].texels.length === 8);
}

// ---- slope gradients for the slope-adjusted LK kernel ----
{
  const GW = 8, GH = 6, pitch = 4; // LK px between nodes
  const grad = (fn) => {
    const g = new Float32Array(GW * GH * 2);
    for (let ty = 0; ty < GH; ty++) for (let tx = 0; tx < GW; tx++) {
      const [x, y] = fn(tx, ty), o = (ty * GW + tx) * 2;
      g[o] = x; g[o + 1] = y;
    }
    return priorSlopeGradients(g, GW, GH, pitch);
  };
  const zero = grad(() => [3, -2]);
  check('priorSlopeGradients of a constant field is zero', [...zero].every((v) => v === 0));
  // dx grows 0.5 LK px per node -> slope 0.5/pitch per px, interior-exact.
  const lin = grad((tx, ty) => [tx * 0.5, ty * -0.25]);
  const c = (4 * GW + 4) * 4; // interior tile (4,4)
  check('priorSlopeGradients linear field (central differences)',
    near(lin[c], 0.5 / pitch, 1e-9) && near(lin[c + 1], 0, 1e-9)
    && near(lin[c + 2], 0, 1e-9) && near(lin[c + 3], -0.25 / pitch, 1e-9),
    `${lin[c]},${lin[c + 1]},${lin[c + 2]},${lin[c + 3]}`);
  const steep = grad((tx) => [tx * 100, 0]);
  check('priorSlopeGradients clamps fold-scale slopes',
    [...steep].every((v) => Math.abs(v) <= 0.75 + 1e-12));
}

// ---- spatial smoothness (ICM) constants + budget shares ----
{
  check('TEMPORAL_SMOOTH_SIGMA/SWEEPS defaults (edge-prior sigma, 4 sweeps)',
    TEMPORAL_SMOOTH_SIGMA === 1.25 && TEMPORAL_SMOOTH_SWEEPS === 4);
  check('TEMPORAL_SPATIAL_PRIOR_SHARE is 0.5 (in-search spatial prior vs ICM split of each level smoothness share)',
    TEMPORAL_SPATIAL_PRIOR_SHARE === 0.5);
  const shares = levelPriorWeights(1.0, 4);
  const s = [...shares].reduce((a, b) => a + b, 0);
  check('smoothness budget shares sum to the slider weight, decay coarse->fine',
    near(s, 1.0, 1e-12) && shares[0] > shares[3] * 4,
    [...shares].map((v) => v.toFixed(3)).join(','));
}

// ---- tile validity (chain-store / ICM exclusion) ----
{
  check('TILE_VALID_MIN_AREA_FRAC is 0.9 (center in-bounds + >=90% window in-bounds; sweep winner over 0.5)',
    TILE_VALID_MIN_AREA_FRAC === 0.9);
  // 128x128 sensor frame, cum 2, level tile 32 (sensor window 64, half 32),
  // pad 0: tile centers at sensor 32.5 / 64.5 / 96.5 per axis.
  const geom = { tileLevelPx: 32, cumDownscale: 2, padX: 0, padY: 0, frameW: 128, frameH: 128 };
  const constFlow = (fx, fy) => {
    const g = new Float32Array(3 * 3 * 2);
    for (let i = 0; i < 9; i++) { g[i * 2] = fx; g[i * 2 + 1] = fy; }
    return g;
  };
  const zero = computeTileValidity(constFlow(0, 0), 3, 3, geom);
  check('validity: zero flow all valid', [...zero].every((v) => v === 1), [...zero].join(''));
  const shifted = computeTileValidity(constFlow(-20, 0), 3, 3, { ...geom, minAreaFrac: 0.5 }); // -40 sensor px, at the 0.5 threshold
  check('validity: center pushed OOB invalid, next tile in', shifted[0] === 0 && shifted[1] === 1 && shifted[2] === 1,
    [...shifted].join(''));
  const edgeIn = computeTileValidity(constFlow(-16, 0), 3, 3, { ...geom, minAreaFrac: 0.5 }); // center 0.5, area frac ~0.504
  check('validity: center just in-bounds at >=50% area is valid', edgeIn[0] === 1, `tile0=${edgeIn[0]}`);
  const edge92 = computeTileValidity(constFlow(-16, 0), 3, 3, { ...geom, minAreaFrac: 0.9 });
  check('validity: same tile invalid at 0.9 threshold', edge92[0] === 0, `tile0=${edge92[0]}`);
  const cornerOut = computeTileValidity(constFlow(-16, -16), 3, 3, geom); // fracX*fracY ~0.26
  check('validity: corner tile below 50% area invalid despite center in-bounds', cornerOut[0] === 0, `tile0=${cornerOut[0]}`);
  const med = validComponentMedians(new Float32Array([1, 2, 100, 200, 3, 4, 5, 6]), new Uint8Array([1, 0, 1, 1]));
  check('validComponentMedians excludes invalid tiles', near(med[0], 3) && near(med[1], 4), `${med}`);
  const medAll = validComponentMedians(new Float32Array([1, 2, 100, 200, 3, 4, 5, 6]), new Uint8Array([0, 0, 0, 0]));
  check('validComponentMedians falls back to all-tile median when none valid', near(medAll[0], 5) && near(medAll[1], 6), `${medAll}`);
}

console.log(failures ? `\n${failures} FAILURE(S)` : '\nALL CHECKS PASSED');
process.exit(failures ? 1 : 0);
