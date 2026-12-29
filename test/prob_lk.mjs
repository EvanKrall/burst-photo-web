// CPU checks for probabilistic LK (src/burst/probLK.js): IEKF over
// resolution levels (Wang & Micheli, arXiv:2611.39873) adapted per-tile.
// Key properties: textured tiles recover known shift; flat/noisy tiles
// stay near the (smoothed) prior instead of chasing noise; aperture
// tiles update only the normal component.

let failures = 0;
function check(name, cond, detail = '') {
  console.log(`${cond ? 'PASS' : 'FAIL'}  ${name}${detail ? ' — ' + detail : ''}`);
  if (!cond) failures++;
}

const { probLKRefine, chainPriorMean, smoothSeedFlow, diffusionInfluence,
  PROB_DEBUG_TRAJ, PROB_DEBUG_HALVES, PROB_DEBUG_GAINBIAS } = await import('../src/burst/probLK.js');

// Deterministic RNG.
let rngState = 123456789;
function rand() {
  rngState = (rngState * 1103515245 + 12345) & 0x7fffffff;
  return rngState / 0x7fffffff;
}
function gauss() { return (rand() + rand() + rand() - 1.5) * 0.8165; }

// Multi-octave value noise texture, sampled analytically so comp can be
// an exact shifted version.
function texture(x, y) {
  return 0.5
    + 0.16 * Math.sin(x * 0.031 + y * 0.017)
    + 0.12 * Math.sin(x * -0.011 + y * 0.043 + 1.7)
    + 0.08 * Math.sin((x + y) * 0.071 + 0.6)
    + 0.05 * Math.sin(x * 0.13 - y * 0.09 + 3.1);
}

const W = 256, H = 192, TILE = 32;
const nTilesX = W / (TILE / 2) - 1, nTilesY = H / (TILE / 2) - 1;

function makeLevels(refFn, compFn) {
  // levels coarse -> fine, scales 0.25 / 0.5 / 1, tile halves per level
  // (floored like deriveAlignmentSetup).
  const levels = [];
  for (const scale of [0.25, 0.5, 1]) {
    const w = Math.round(W * scale), h = Math.round(H * scale);
    const ref = new Float32Array(w * h), comp = new Float32Array(w * h);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      ref[y * w + x] = refFn(x / scale, y / scale);
      comp[y * w + x] = compFn(x / scale, y / scale);
    }
    levels.push({ ref, comp, w, h, scale, tile: Math.max(8, TILE * scale) });
  }
  return levels;
}

function seedAll(dx, dy) {
  const s = new Float32Array(nTilesX * nTilesY * 2);
  for (let i = 0; i < nTilesX * nTilesY; i++) { s[i * 2] = dx; s[i * 2 + 1] = dy; }
  return s;
}
function flowStats(flow, pred) {
  let n = 0, meanErr = 0, varSum = 0;
  const vals = [];
  for (let ty = 0; ty < nTilesY; ty++) for (let tx = 0; tx < nTilesX; tx++) {
    if (!pred(tx, ty)) continue;
    const o = (ty * nTilesX + tx) * 2;
    vals.push([flow[o], flow[o + 1]]);
  }
  const mx = vals.reduce((a, v) => a + v[0], 0) / vals.length;
  const my = vals.reduce((a, v) => a + v[1], 0) / vals.length;
  for (const [x, y] of vals) varSum += (x - mx) ** 2 + (y - my) ** 2;
  return { mx, my, std: Math.sqrt(varSum / vals.length), n: vals.length };
}
const interior = (tx, ty) => tx >= 2 && ty >= 2 && tx < nTilesX - 2 && ty < nTilesY - 2;

// 1. Textured everywhere, true shift (3.2, -1.7), seed at (2, -1):
// data should pull flow to truth.
{
  const levels = makeLevels(
    (x, y) => texture(x, y),
    (x, y) => texture(x - 3.2, y + 1.7));
  const { flow, cov } = probLKRefine(levels, seedAll(2, -1),
    { nTilesX, nTilesY, sigma: 0.01 });
  const st = flowStats(flow, interior);
  const err = Math.hypot(st.mx - 3.2, st.my + 1.7);
  check('textured: recovers known shift', err < 0.35,
    `mean=(${st.mx.toFixed(2)},${st.my.toFixed(2)}) err=${err.toFixed(3)}px`);
  check('textured: posterior cov small', cov[(5 * nTilesX + 5) * 3] < 1,
    `cxx=${cov[(5 * nTilesX + 5) * 3].toFixed(3)}`);
}

// 2. Flat + noise right half, textured left half. Seed nonsense in the
// flat half (random +-20px, like pyramid block matching winning on
// noise). Prior smoothing + IEKF should leave flat tiles near the
// textured side's flow, with far lower variance than the seed.
{
  const noiseSigma = 0.01;
  const levels = makeLevels(
    (x, y) => (x < W / 2 ? texture(x, y) : 0.3 + gauss() * noiseSigma),
    (x, y) => (x - 3 < W / 2 ? texture(x - 3, y + 1) : 0.3 + gauss() * noiseSigma));
  const seed = seedAll(3, -1);
  for (let ty = 0; ty < nTilesY; ty++) for (let tx = 0; tx < nTilesX; tx++) {
    if (tx * (TILE / 2) > W / 2) {
      const o = (ty * nTilesX + tx) * 2;
      seed[o] = (rand() - 0.5) * 40;
      seed[o + 1] = (rand() - 0.5) * 40;
    }
  }
  const seedStats = flowStats(seed, (tx, ty) => interior(tx, ty) && tx * 16 > W / 2 + 32);
  const { flow, cov } = probLKRefine(levels, seed,
    { nTilesX, nTilesY, sigma: noiseSigma * 1.5 });
  const flat = flowStats(flow, (tx, ty) => interior(tx, ty) && tx * 16 > W / 2 + 32);
  check('flat/noisy: flow variance collapses vs nonsense seed',
    flat.std < seedStats.std * 0.25,
    `seed std=${seedStats.std.toFixed(1)}px -> probLK std=${flat.std.toFixed(2)}px`);
  check('flat/noisy: mean near textured-side flow',
    Math.hypot(flat.mx - 3, flat.my + 1) < 2.5,
    `mean=(${flat.mx.toFixed(2)},${flat.my.toFixed(2)})`);
  const flatTile = (5 * nTilesX + (nTilesX - 4)) * 3;
  const texTile = (5 * nTilesX + 4) * 3;
  check('flat/noisy: posterior cov larger than textured',
    cov[flatTile] > cov[texTile] * 4,
    `flat cxx=${cov[flatTile].toFixed(2)} textured cxx=${cov[texTile].toFixed(3)}`);
}

// 3. Aperture: vertical stripes (gradient only in x), true shift
// (2.5, 4) — y is unobservable. x should update to truth, y stay at
// prior seed.
{
  const levels = makeLevels(
    (x, y) => 0.5 + 0.2 * Math.sin(x * 0.09),
    (x, y) => 0.5 + 0.2 * Math.sin((x - 2.5) * 0.09));
  const { flow } = probLKRefine(levels, seedAll(1.5, 0.5),
    { nTilesX, nTilesY, sigma: 0.005 });
  const st = flowStats(flow, interior);
  check('aperture: normal (x) component recovers', Math.abs(st.mx - 2.5) < 0.4,
    `mx=${st.mx.toFixed(2)}`);
  check('aperture: tangential (y) stays at prior', Math.abs(st.my - 0.5) < 0.4,
    `my=${st.my.toFixed(2)} (true 4, unobservable)`);
}

// 4. Pure flat, zero seed, noise only: flow stays ~0 (no noise chasing).
{
  const levels = makeLevels(
    () => 0.4 + gauss() * 0.01,
    () => 0.4 + gauss() * 0.01);
  const { flow } = probLKRefine(levels, seedAll(0, 0),
    { nTilesX, nTilesY, sigma: 0.015 });
  const st = flowStats(flow, interior);
  check('flat/noise only: flow stays near zero', st.std < 0.5 && Math.hypot(st.mx, st.my) < 0.5,
    `mean=(${st.mx.toFixed(2)},${st.my.toFixed(2)}) std=${st.std.toFixed(2)}`);
}

// 5. Small tile (16) regression: tileSizeArray floors at 8, so coarse
// levels have tile=8 while scale keeps halving. Window origins must
// scale with level, else coarse updates map onto wrong tiles
// (field superimposed on itself in upper-left quadrants). Spatially
// varying true shift catches mis-mapping that uniform shift cannot.
{
  const T2 = 16, nTx2 = W / (T2 / 2) - 1, nTy2 = H / (T2 / 2) - 1;
  const shiftAt = (x, y) => [2 + 3 * x / W, -1 + 2 * y / H];
  const levels = [];
  for (const scale of [0.125, 0.25, 0.5, 1]) {
    const w = Math.round(W * scale), h = Math.round(H * scale);
    const ref = new Float32Array(w * h), comp = new Float32Array(w * h);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const X = x / scale, Y = y / scale, [dx, dy] = shiftAt(X, Y);
      ref[y * w + x] = texture(X, Y);
      comp[y * w + x] = texture(X - dx, Y - dy);
    }
    levels.push({ ref, comp, w, h, scale, tile: Math.max(8, T2 * scale) });
  }
  const seed = new Float32Array(nTx2 * nTy2 * 2);
  for (let i = 0; i < nTx2 * nTy2; i++) { seed[i * 2] = 3.5; seed[i * 2 + 1] = 0; }
  const { flow } = probLKRefine(levels, seed, { nTilesX: nTx2, nTilesY: nTy2, sigma: 0.01 });
  let err = 0, n = 0;
  for (let ty = 2; ty < nTy2 - 2; ty++) for (let tx = 2; tx < nTx2 - 2; tx++) {
    const cx = (tx + 1) * (T2 / 2), cy = (ty + 1) * (T2 / 2);
    const [dx, dy] = shiftAt(cx, cy), o = (ty * nTx2 + tx) * 2;
    err += Math.hypot(flow[o] - dx, flow[o + 1] - dy); n++;
  }
  check('small-tile floored levels: spatially varying shift recovered',
    err / n < 0.5, `meanErr=${(err / n).toFixed(3)}px`);
}


// 6. Tuning options: explicit defaults reproduce implicit defaults
// bit-identically; seedAlpha=0 disables seed smoothing (flat area keeps
// nonsense seed variance vs smoothed).
{
  const levels = makeLevels(
    (x, y) => x < W / 2 ? texture(x, y) : 0.5,
    (x, y) => x < W / 2 ? texture(x - 2, y + 1) : 0.5);
  const seed = seedAll(2, -1);
  for (let ty = 0; ty < nTilesY; ty++) for (let tx = Math.floor(nTilesX / 2); tx < nTilesX; tx++) {
    const o = (ty * nTilesX + tx) * 2;
    seed[o] = 2 + 8 * Math.sin(tx * 12.9898 + ty * 78.233);
    seed[o + 1] = -1 + 8 * Math.cos(tx * 26.651 + ty * 11.135);
  }
  const base = probLKRefine(levels, seed, { nTilesX, nTilesY, sigma: 0.01 }).flow;
  const explicit = probLKRefine(levels, seed, { nTilesX, nTilesY, sigma: 0.01,
    processNoise: 0.25, priorVar: 4, residualK: 3, iterations: 2,
    windowSamples: 16, confTrace0: 2e-4, seedAlpha: 0.6,
    seedIterations: 256, clampPx: 4 }).flow;
  let identical = base.length === explicit.length;
  for (let i = 0; i < base.length; i++) if (base[i] !== explicit[i]) identical = false;
  check('explicit default options = implicit defaults (bit-identical)', identical);
  const noSmooth = probLKRefine(levels, seed, { nTilesX, nTilesY, sigma: 0.01, seedAlpha: 0 }).flow;
  const flat = (tx) => tx > nTilesX * 0.75;
  const stBase = flowStats(base, flat), stNo = flowStats(noSmooth, flat);
  check('seedAlpha=0 keeps flat-area seed variance',
    stNo.std > stBase.std * 3, `smoothed std=${stBase.std.toFixed(2)} unsmoothed std=${stNo.std.toFixed(2)}`);
}

// 7. SlimSAM edge-conditioned prior: bg texture stationary, fg
// half-plane (y>100) moving up 6px, pyramid-like seed (bg rows 0,
// fg rows -6). The tile row just above the boundary (ty=5, window
// 80-112) is pulled toward fg motion by diffusion across the edge +
// edge-gradient data; with same-side weights vW=0 across the boundary
// it must stay closer to bg motion. Strength 0 = bit-identical to
// no edge weights.
{
  const mk = (scale) => {
    const w = Math.round(W * scale), h = Math.round(H * scale);
    const ref = new Float32Array(w * h), comp = new Float32Array(w * h);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const X = x / scale, Y = y / scale;
      ref[y * w + x] = texture(X, Y) + (Y > 100 ? 0.35 : 0);
      comp[y * w + x] = texture(X, Y > 94 ? Y + 6 : Y) + (Y > 94 ? 0.35 : 0);
    }
    return { ref, comp, w, h, scale, tile: Math.max(8, TILE * scale) };
  };
  const levels = [mk(0.25), mk(0.5), mk(1)];
  const seed = new Float32Array(nTilesX * nTilesY * 2);
  for (let ty = 0; ty < nTilesY; ty++) for (let tx = 0; tx < nTilesX; tx++) {
    seed[(ty * nTilesX + tx) * 2 + 1] = ty >= 6 ? -6 : 0;
  }
  const hW = new Float32Array((nTilesX - 1) * nTilesY).fill(1);
  const vW = new Float32Array(nTilesX * (nTilesY - 1)).fill(1);
  for (let tx = 0; tx < nTilesX; tx++) vW[5 * nTilesX + tx] = 0;
  const rowFy = (flow, ty) => {
    const v = [];
    for (let tx = 3; tx < nTilesX - 3; tx++) v.push(flow[(ty * nTilesX + tx) * 2 + 1]);
    v.sort((a, b) => a - b);
    return v[v.length >> 1];
  };
  const plain = probLKRefine(levels, seed, { nTilesX, nTilesY, sigma: 0.01 }).flow;
  const edge = probLKRefine(levels, seed, { nTilesX, nTilesY, sigma: 0.01,
    edgeWeights: { hW, vW }, edgeStrength: 1 }).flow;
  const off = probLKRefine(levels, seed, { nTilesX, nTilesY, sigma: 0.01,
    edgeWeights: { hW, vW }, edgeStrength: 0 }).flow;
  let identical = plain.length === off.length;
  for (let i = 0; i < plain.length; i++) if (plain[i] !== off[i]) identical = false;
  check('edge strength 0 = plain probLK (bit-identical)', identical);
  check('edge-conditioned prior: boundary bg tile stays near bg motion',
    Math.abs(rowFy(edge, 5)) < Math.abs(rowFy(plain, 5)) - 0.5,
    `ty5 fy plain=${rowFy(plain, 5).toFixed(2)} edge=${rowFy(edge, 5).toFixed(2)} (truth 0)`);
  check('edge-conditioned prior: fg interior still recovers fg motion',
    Math.abs(rowFy(edge, 7) + 6) < 0.5, `ty7 fy=${rowFy(edge, 7).toFixed(2)} (truth -6)`);
}

// 7. Debug stages: seed (smoothed) then each level coarse->fine, and
// debug surfaces returned; onStage absent = same flow.
{
  const levels = makeLevels((x, y) => texture(x, y), (x, y) => texture(x - 3.2, y + 1.7));
  const stages = [];
  const r = probLKRefine(levels, seedAll(2, -1),
    { nTilesX, nTilesY, sigma: 0.01, onStage: (d, f) => stages.push({ ...d, n: f.length }) });
  const kinds = stages.map((s) => s.kind === 'probLKSeed' ? 'seed' : `L${s.level}`);
  check('debug stages seed+L2+L1+L0 in order',
    kinds.join(',') === 'seed,L2,L1,L0' && stages.every((s) => s.n === nTilesX * nTilesY * 2),
    kinds.join(','));
  check('debug conf returned, edgeE null unconditioned',
    r.conf?.length === nTilesX * nTilesY && r.edgeE === null);
  const r2 = probLKRefine(levels, seedAll(2, -1), { nTilesX, nTilesY, sigma: 0.01 });
  let same = true;
  for (let i = 0; i < r.flow.length; i++) if (r.flow[i] !== r2.flow[i]) same = false;
  check('onStage does not change flow', same);
}


// 6. Tile influence: adjoint diffusion row is exact.
{
  const w = 20, h = 14, n = w * h;
  const conf = new Float32Array(n), seed = new Float32Array(n * 2);
  for (let i = 0; i < n; i++) { conf[i] = rand(); seed[i * 2] = rand() * 10 - 5; seed[i * 2 + 1] = rand() * 10 - 5; }
  const hW = new Float32Array((w - 1) * h), vW = new Float32Array(w * (h - 1));
  for (let i = 0; i < hW.length; i++) hW[i] = rand();
  for (let i = 0; i < vW.length; i++) vW[i] = rand();
  const opts = { iterations: 64, alphaScale: 0.45, edgeWeights: { hW, vW }, edgeStrength: 1.5 };
  const smoothed = smoothSeedFlow(seed, conf, w, h, opts.iterations, opts.alphaScale, opts.edgeWeights, opts.edgeStrength);
  let maxErr = 0, rowSumErr = 0;
  for (const [tx, ty] of [[0, 0], [10, 7], [19, 13], [3, 11]]) {
    const row = diffusionInfluence(conf, w, h, tx, ty, opts);
    let dotX = 0, dotY = 0, sum = 0;
    for (let i = 0; i < n; i++) { dotX += row[i] * seed[i * 2]; dotY += row[i] * seed[i * 2 + 1]; sum += row[i]; }
    const o = (ty * w + tx) * 2;
    maxErr = Math.max(maxErr, Math.abs(dotX - smoothed[o]), Math.abs(dotY - smoothed[o + 1]));
    rowSumErr = Math.max(rowSumErr, Math.abs(sum - 1));
  }
  check('influence adjoint exact vs diffusion', maxErr < 1e-4, `maxErr=${maxErr.toExponential(2)}`);
  check('influence rows sum to 1', rowSumErr < 1e-5, `err=${rowSumErr.toExponential(2)}`);
  // Confident tile: identity row.
  const conf2 = new Float32Array(n).fill(0); conf2[7 * w + 10] = 1;
  const row2 = diffusionInfluence(conf2, w, h, 10, 7, { iterations: 256 });
  check('confident tile influence is identity', Math.abs(row2[7 * w + 10] - 1) < 1e-6,
    `self=${row2[7 * w + 10].toFixed(4)}`);
}

// 7. Edge-gated diffusion must not leak across semantic boundary.
{
  const W = 60, H = 40, conf = new Float32Array(W * H).fill(0);
  const leak = (wgt) => {
    const hW = new Float32Array((W - 1) * H).fill(1), vW = new Float32Array(W * (H - 1)).fill(1);
    for (let y = 0; y < H; y++) hW[y * (W - 1) + 29] = wgt;
    const row = diffusionInfluence(conf, W, H, 28, 20,
      { iterations: 256, alphaScale: 0.45, edgeWeights: { hW, vW }, edgeStrength: 1 });
    let cross = 0;
    for (let y = 0; y < H; y++) for (let x = 30; x < W; x++) cross += row[y * W + x];
    return cross;
  };
  check('edge gate w=0: no cross-boundary influence', leak(0) < 1e-6, `leak=${leak(0).toExponential(2)}`);
  check('edge gate w=0.2: leak ~0 (was 33% normalized-soft)', leak(0.2) < 0.01, `leak=${leak(0.2).toFixed(4)}`);
  check('edge gate w=0.5: leak small vs ungated', leak(0.5) < 0.12 && leak(1) > 0.35,
    `w0.5=${leak(0.5).toFixed(3)} ungated=${leak(1).toFixed(3)}`);
  // Ungated diffusion bit-identical to strength 0 with weights present.
  const seed = new Float32Array(W * H * 2);
  for (let i = 0; i < seed.length; i++) seed[i] = rand() * 10 - 5;
  const hW = new Float32Array((W - 1) * H).fill(0.3), vW = new Float32Array(W * (H - 1)).fill(0.3);
  const a = smoothSeedFlow(seed, conf, W, H, 256, 0.45, null, 0);
  const b = smoothSeedFlow(seed, conf, W, H, 256, 0.45, { hW, vW }, 0);
  const c = smoothSeedFlow(seed, conf, W, H, 256, 0.45,
    { hW: new Float32Array((W - 1) * H).fill(1), vW: new Float32Array(W * (H - 1)).fill(1) }, 1);
  let identical = true;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i] || a[i] !== c[i]) identical = false;
  check('ungated / strength-0 / all-w=1 diffusion bit-identical', identical);
}

// 6. confTrace0 / seedIterations actually reach the core (slider plumbing
// regression: stale debug showed conf unchanged at trace0=1e-7).
{
  const levels = makeLevels((x, y) => texture(x, y), (x, y) => texture(x - 2, y + 1));
  const lo = probLKRefine(levels, seedAll(2, -1), { nTilesX, nTilesY, sigma: 0.01, confTrace0: 1e-7 });
  const hi = probLKRefine(levels, seedAll(2, -1), { nTilesX, nTilesY, sigma: 0.01, confTrace0: 1e-2 });
  const mean = (a) => a.reduce((x, y) => x + y, 0) / a.length;
  check('confTrace0 slider reaches core: conf responds',
    mean(lo.conf) > mean(hi.conf) + 0.1,
    `conf mean trace0=1e-7 ${mean(lo.conf).toFixed(3)} vs 1e-2 ${mean(hi.conf).toFixed(3)}`);
}

// 8. Data-term debug capture: off = bit-identical flow; on a scene
// whose data pulls fy up (-6) from a zero seed, trajectory / data-only
// / cost argmin must all say so, at coarsest and finest levels.
{
  const levels = makeLevels((x, y) => texture(x, y), (x, y) => texture(x, y + 6));
  const off = probLKRefine(levels, seedAll(0, 0), { nTilesX, nTilesY, sigma: 0.01 });
  const on = probLKRefine(levels, seedAll(0, 0),
    { nTilesX, nTilesY, sigma: 0.01, debugDataTerm: true });
  let identical = off.debugData === null;
  for (let i = 0; i < off.flow.length; i++) if (off.flow[i] !== on.flow[i]) identical = false;
  check('debugDataTerm off/on: flow bit-identical, null when off', identical);
  const dt = on.debugData, F = PROB_DEBUG_TRAJ;
  const tile = 5 * nTilesX + 5, nTiles = nTilesX * nTilesY;
  const traj = (li, f) => dt.traj[(li * nTiles + tile) * dt.trajStride + f];
  const last = dt.levels.length - 1;
  check('data-term traj: prior fy ~0, posterior pulled up at finest',
    Math.abs(traj(0, F.priorFy)) < 1 && traj(last, F.postFy) < -4,
    `prior=${traj(0, F.priorFy).toFixed(2)} postL0=${traj(last, F.postFy).toFixed(2)}`);
  check('data-term data-only fy near truth -6 (coarsest + finest)',
    Math.abs(traj(0, F.dataFy) + 6) < 2.5 && Math.abs(traj(last, F.dataFy) + 6) < 1.5,
    `coarse=${traj(0, F.dataFy).toFixed(2)} fine=${traj(last, F.dataFy).toFixed(2)}`);
  // Cost curve at coarsest slot (prior fy ~0, truth -6): argmin offset
  // negative, cost there below cost at prior dy (offset 0). At the
  // finest slot the prior already converged, so cost@0 must beat the
  // neighbor-like offset +8 instead.
  const cBaseC = (0 * nTiles + tile) * dt.offsets.length;
  const cBaseF = ((dt.slotLevels.length - 1) * nTiles + tile) * dt.offsets.length;
  const argmin = (arr, base) => {
    let b = 0;
    for (let k = 1; k < dt.offsets.length; k++) if (arr[base + k] < arr[base + b]) b = k;
    return b;
  };
  const zeroIdx = dt.offsets.indexOf(0);
  const rb = argmin(dt.costRobust, cBaseC), sb = argmin(dt.costSsd, cBaseC);
  check('data-term cost argmin dy negative at coarsest, beats prior (robust + SSD)',
    dt.offsets[rb] < 0 && dt.offsets[sb] < 0
      && dt.costRobust[cBaseC + rb] < dt.costRobust[cBaseC + zeroIdx]
      && dt.costSsd[cBaseC + sb] < dt.costSsd[cBaseC + zeroIdx],
    `robust argmin dy=${dt.offsets[rb]} ssd argmin dy=${dt.offsets[sb]}`);
  const plus8 = dt.offsets.indexOf(8);
  check('data-term cost at finest: converged prior beats +8 offset',
    dt.costRobust[cBaseF + zeroIdx] < dt.costRobust[cBaseF + plus8]
      && dt.costSsd[cBaseF + zeroIdx] < dt.costSsd[cBaseF + plus8],
    `robust @0=${dt.costRobust[cBaseF + zeroIdx].toFixed(2)} @+8=${dt.costRobust[cBaseF + plus8].toFixed(2)}`);
}

// 9. Window halves split: top half stationary, bottom half moving up
// (-6); the straddling tile row (ty=5, window y 80..112, boundary 96)
// must attribute the pull to the bottom half.
{
  const levels = makeLevels(
    (x, y) => texture(x, y),
    (x, y) => (y < 96 ? texture(x, y) : texture(x, y + 6)));
  const { debugData: dt } = probLKRefine(levels, seedAll(0, 0),
    { nTilesX, nTilesY, sigma: 0.01, debugDataTerm: true });
  const F = PROB_DEBUG_TRAJ, Hf = PROB_DEBUG_HALVES;
  const tile = 5 * nTilesX + 5, nTiles = nTilesX * nTilesY;
  const last = dt.levels.length - 1, slot = dt.slotLevels.length - 1;
  const linFy = dt.traj[(last * nTiles + tile) * dt.trajStride + F.linFy];
  const hb = (slot * nTiles + tile) * dt.halvesStride;
  const topFy = linFy + dt.halves[hb + Hf.topBy] / dt.halves[hb + Hf.topAyy];
  const botFy = linFy + dt.halves[hb + Hf.botBy] / dt.halves[hb + Hf.botAyy];
  check('halves split: bottom half pulls up, top half ~stationary',
    botFy < -2 && topFy > botFy + 2 && topFy > -3,
    `top fy~${topFy.toFixed(2)} bot fy~${botFy.toFixed(2)} (linFy=${linFy.toFixed(2)})`);
  check('halves split: counts + residual stats captured',
    dt.halves[hb + Hf.topN] > 0 && dt.halves[hb + Hf.botN] > 0
      && Number.isFinite(dt.halves[hb + Hf.topRms]),
    `topN=${dt.halves[hb + Hf.topN]} botN=${dt.halves[hb + Hf.botN]}`);
}

// 10. Gain/bias counterfactual + aperture guard: comp with gain 1.3 /
// bias +0.05 must fit gain ~1/1.3; vertical-stripe aperture tile must
// report data-only NaN (near-singular A), not a fabricated flow.
{
  const levels = makeLevels(
    (x, y) => texture(x, y),
    (x, y) => 0.55 + 1.3 * (texture(x, y + 6) - 0.5));
  const { debugData: dt } = probLKRefine(levels, seedAll(0, 0),
    { nTilesX, nTilesY, sigma: 0.01, debugDataTerm: true });
  const G = PROB_DEBUG_GAINBIAS;
  const tile = 5 * nTilesX + 5, nTiles = nTilesX * nTilesY;
  const slot = dt.slotLevels.length - 1;
  const gb = (slot * nTiles + tile) * dt.gainBiasStride;
  check('gain/bias counterfactual recovers inverse gain',
    dt.gainBias[gb + G.gain] > 0.6 && dt.gainBias[gb + G.gain] < 0.95
      && Number.isFinite(dt.gainBias[gb + G.dataFy]),
    `gain=${dt.gainBias[gb + G.gain].toFixed(2)} bias=${dt.gainBias[gb + G.bias].toFixed(3)} gainDataFy=${dt.gainBias[gb + G.dataFy].toFixed(2)}`);
  check('gain/bias raw twin: same prior/subsamples, corrected closer to truth',
    Number.isFinite(dt.gainBias[gb + G.rawDataFy])
      && Math.abs(dt.gainBias[gb + G.dataFy] + 6) < Math.abs(dt.gainBias[gb + G.rawDataFy] + 6),
    `rawFy=${dt.gainBias[gb + G.rawDataFy].toFixed(2)} corrFy=${dt.gainBias[gb + G.dataFy].toFixed(2)} (truth -6)`);
  const apLevels = makeLevels(
    (x) => 0.5 + 0.2 * Math.sin(x * 0.09),
    (x) => 0.5 + 0.2 * Math.sin((x - 2.5) * 0.09));
  const ap = probLKRefine(apLevels, seedAll(1.5, 0.5),
    { nTilesX, nTilesY, sigma: 0.005, debugDataTerm: true });
  const F = PROB_DEBUG_TRAJ;
  const last = ap.debugData.levels.length - 1;
  const dataFy = ap.debugData.traj[(last * nTiles + tile) * ap.debugData.trajStride + F.dataFy];
  const cond = ap.debugData.traj[(last * nTiles + tile) * ap.debugData.trajStride + F.cond];
  check('aperture: data-only NaN + large cond', Number.isNaN(dataFy) && cond >= 10,
    `dataFy=${dataFy} cond=${cond.toFixed(0)}`);
}

// 11. Gain/bias compensation (opt-in, default off): fg half-plane
// moving up 6 with seed at truth; a photometric mismatch on comp
// pulls interior fg tiles off truth when off, compensation must
// materially recover them; clean scene not degraded; flat/noisy
// with a bias offset stays at prior either way; strength 0 is
// bit-identical to the default.
{
  const mkLevels = (photo) => {
    const levels = [];
    for (const scale of [0.125, 0.25, 0.5, 1]) {
      const w = Math.round(W * scale), h = Math.round(H * scale);
      const ref = new Float32Array(w * h), comp = new Float32Array(w * h);
      for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
        const X = x / scale, Y = y / scale;
        ref[y * w + x] = texture(X, Y) + (Y > 100 ? 0.35 : 0);
        comp[y * w + x] = photo(texture(X, Y > 94 ? Y + 6 : Y) + (Y > 94 ? 0.35 : 0));
      }
      levels.push({ ref, comp, w, h, scale, tile: Math.max(8, TILE * scale) });
    }
    return levels;
  };
  const seed = new Float32Array(nTilesX * nTilesY * 2);
  for (let ty = 0; ty < nTilesY; ty++) for (let tx = 0; tx < nTilesX; tx++) {
    seed[(ty * nTilesX + tx) * 2 + 1] = ty >= 6 ? -6 : 0;
  }
  const rowFy = (flow, ty) => {
    const v = [];
    for (let tx = 3; tx < nTilesX - 3; tx++) v.push(flow[(ty * nTilesX + tx) * 2 + 1]);
    v.sort((a, b) => a - b);
    return v[v.length >> 1];
  };
  const run = (levels, gainBias) => probLKRefine(levels, seed,
    { nTilesX, nTilesY, sigma: 0.005, gainBias }).flow;
  // Bias offset: interior fg row (ty=8, truth -6) dragged toward 0 off.
  const biasLevels = mkLevels((v) => v - 0.03);
  const biasOff = run(biasLevels, 0), biasOn = run(biasLevels, 1);
  const biasDefault = probLKRefine(biasLevels, seed, { nTilesX, nTilesY, sigma: 0.005 }).flow;
  let identical = true;
  for (let i = 0; i < biasOff.length; i++) if (biasOff[i] !== biasDefault[i]) identical = false;
  check('gainBias 0 = default (bit-identical)', identical);
  check('gain/bias: bias offset recovery (fg interior)',
    Math.abs(rowFy(biasOn, 8) + 6) < Math.abs(rowFy(biasOff, 8) + 6) - 1,
    `row8 fy off=${rowFy(biasOff, 8).toFixed(2)} on=${rowFy(biasOn, 8).toFixed(2)} (truth -6)`);
  // Gain mismatch: interior fg overshoots badly off, recovered on.
  const gainLevels = mkLevels((v) => 0.5 + 1.25 * (v - 0.5));
  const gainOff = run(gainLevels, 0), gainOn = run(gainLevels, 1);
  check('gain/bias: gain mismatch recovery (fg interior)',
    Math.abs(rowFy(gainOn, 8) + 6) < 1 && Math.abs(rowFy(gainOff, 8) + 6) > 3,
    `row8 fy off=${rowFy(gainOff, 8).toFixed(2)} on=${rowFy(gainOn, 8).toFixed(2)} (truth -6)`);
  // Clean: genuine shift, no mismatch — compensation must not degrade.
  const cleanLevels = mkLevels((v) => v);
  const cleanOff = run(cleanLevels, 0), cleanOn = run(cleanLevels, 1);
  check('gain/bias: clean scene not degraded',
    Math.abs(rowFy(cleanOn, 8) + 6) < 0.25 && Math.abs(rowFy(cleanOn, 6) + 6) < 0.25,
    `row6 fy off=${rowFy(cleanOff, 6).toFixed(2)} on=${rowFy(cleanOn, 6).toFixed(2)}`
    + ` row8 off=${rowFy(cleanOff, 8).toFixed(2)} on=${rowFy(cleanOn, 8).toFixed(2)}`);
  // Flat/noisy with a frame bias offset: stays at prior either way.
  const flatLevels = makeLevels(
    () => 0.3 + gauss() * 0.01,
    () => 0.27 + gauss() * 0.01);
  for (const s of [0, 1]) {
    const { flow } = probLKRefine(flatLevels, seedAll(0, 0),
      { nTilesX, nTilesY, sigma: 0.015, gainBias: s });
    const st = flowStats(flow, interior);
    check(`gain/bias: flat/noisy+bias stays at prior (strength ${s})`,
      st.std < 0.5 && Math.hypot(st.mx, st.my) < 0.5,
      `mean=(${st.mx.toFixed(3)},${st.my.toFixed(3)}) std=${st.std.toFixed(3)}`);
  }
}


// Chain prior: priorMeanTiles/priorCovTiles replace smoothed-seed prior.
{
  const levels = makeLevels((x, y) => texture(x, y), (x, y) => texture(x - 3.2, y + 1.7));
  const tight = new Float32Array(nTilesX * nTilesY * 3);
  const loose = new Float32Array(nTilesX * nTilesY * 3);
  for (let i = 0; i < nTilesX * nTilesY; i++) { tight[i*3]=tight[i*3+2]=1e-6; loose[i*3]=loose[i*3+2]=1e4; }
  const a = probLKRefine(levels, seedAll(0,0), { nTilesX, nTilesY, sigma: 0.01, priorMeanTiles: seedAll(3.2,-1.7), priorCovTiles: tight });
  const sta = flowStats(a.flow, interior);
  check('chain prior tight cov: flow held at prior mean', Math.hypot(sta.mx-3.2, sta.my+1.7) < 0.05, `mean=(${sta.mx.toFixed(2)},${sta.my.toFixed(2)})`);
  const b = probLKRefine(levels, seedAll(0,0), { nTilesX, nTilesY, sigma: 0.01, priorMeanTiles: seedAll(0,0), priorCovTiles: loose });
  const stb = flowStats(b.flow, interior);
  check('chain prior loose cov: data wins', Math.hypot(stb.mx-3.2, stb.my+1.7) < 0.2, `mean=(${stb.mx.toFixed(2)},${stb.my.toFixed(2)})`);
  const pm = chainPriorMean(seedAll(10, 5), seedAll(0.5, -0.25), nTilesX, nTilesY, 16);
  check('chainPriorMean adds velocity', Math.abs(pm[0]-10.5)<1e-6 && Math.abs(pm[1]-4.75)<1e-6);
  // Median-deviation clamp (edge runaway fix): a lone velocity spike is
  // clamped to median + vmax/3, not the magnitude cap. Border-ring ramp
  // (ee6c640): dev allowance ramps 0 at ring 1 to full at ring 5, so the
  // center tile of a 9x9 grid (ring 4) gets 3/4 * DEV = 3 (not full 4):
  // center = median 1 + 3 = 4, decayed (0.5) = 1 + 1.5 = 2.5.
  {
    const GW = 9, GH = 9, nn = GW * GH;
    const vel = new Float32Array(nn * 2), zero = new Float32Array(nn * 2);
    for (let i = 0; i < nn; i++) vel[i * 2] = 1;
    vel[(4 * GW + 4) * 2] = 100;
    const out = chainPriorMean(zero, vel, GW, GH, 16, 12);
    const c = (4 * GW + 4) * 2;
    check('chainPriorMean median-deviation clamp on velocity spike',
      Math.abs(out[c] - 4) < 1e-4 && Math.abs(out[0] - 1) < 1e-4,
      `center=${out[c].toFixed(2)} corner=${out[0].toFixed(2)} (expect 4 / 1, ramped DEV at ring 4)`);
    const outDecay = chainPriorMean(zero, vel, GW, GH, 16, 12, 0.5);
    check('chainPriorMean velocity-deviation decay',
      Math.abs(outDecay[c] - 2.5) < 1e-4 && Math.abs(outDecay[0] - 1) < 1e-4,
      `center=${outDecay[c].toFixed(2)} corner=${outDecay[0].toFixed(2)} (expect 2.5 / 1)`);
  }
}

console.log(failures ? `\n${failures} FAILURES` : '\nALL CHECKS PASSED');
process.exit(failures ? 1 : 0);
