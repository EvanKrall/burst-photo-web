// CPU-part checks for the LK-Reloaded port (src/lkr_host.js) — the burst noise
// fit, the coherent MHC start image, the grid→affine fit and FinishLook.
// These run headless in Node (no GPU needed); the WGSL solver kernels are
// covered by `npm run smoke`.
import {
  noiseSigma, noiseAB, mhcCoherent, demosaicBilinear, upsampleBilinear,
  fitAffine, finishLook, meanPreserve, shadowWeight, binnedGrey, greyMedian,
} from '../src/lkr_host.js';
import { lkrPriorScale } from '../src/merge_lkreloaded.js';

let failures = 0;
const check = (label, ok, detail = '') => {
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${label}${detail ? ` — ${detail}` : ''}`);
  if (!ok) failures++;
};

// deterministic PRNG (mulberry32)
function rng(seed) {
  let a = seed >>> 0;
  return () => {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
function gauss(rnd) {   // Box-Muller
  return Math.sqrt(-2 * Math.log(rnd() + 1e-12)) * Math.cos(2 * Math.PI * rnd());
}

// ---- noiseSigma: white Gaussian noise of known σ on a flat frame ----------
{
  const W = 512, H = 512, sigma = 0.02;
  const rnd = rng(42);
  const raw = new Float32Array(W * H);
  for (let i = 0; i < raw.length; i++) raw[i] = 0.25 + gauss(rnd) * sigma;
  const est = noiseSigma(raw, H, W, [0, 1, 1, 2]);
  check('noiseSigma: recovers σ of white Gaussian noise within 10%',
    Math.abs(est - sigma) / sigma < 0.10, `σ=${sigma}, est=${est.toFixed(5)}`);
  // GBRG CFA must give the same estimate (different green quads)
  const est2 = noiseSigma(raw, H, W, [1, 2, 0, 1]);
  check('noiseSigma: CFA-independent', Math.abs(est2 - est) / est < 0.05, `est=${est2.toFixed(5)}`);
}

// ---- noiseAB: Poisson-Gaussian var = a·x + b ------------------------------
{
  const W = 640, H = 640;
  const aTrue = 0.02, bTrue = 2e-6;
  const rnd = rng(7);
  const raw = new Float32Array(W * H);
  for (let y = 0; y < H; y++)
    for (let x = 0; x < W; x++) {
      const level = 0.05 + 0.8 * (x / W);   // horizontal gradient 0.05..0.85
      raw[y * W + x] = level + gauss(rnd) * Math.sqrt(Math.max(aTrue * level + bTrue, 1e-12));
    }
  const { a, b } = noiseAB(raw, H, W, [0, 1, 1, 2]);
  const relA = Math.abs(a - aTrue) / aTrue;
  check('noiseAB: recovers shot-noise slope a within 30%',
    relA < 0.30 && a >= 0, `a=${a.toExponential(2)} vs ${aTrue.toExponential(2)}`);
  check('noiseAB: read-noise intercept b is small and non-negative',
    b >= 0 && b < 1e-4, `b=${b.toExponential(2)} vs ${bTrue.toExponential(2)}`);
  // degenerate input (tiny frame) falls back cleanly
  const tiny = new Float32Array(64 * 64).fill(0.1);
  const deg = noiseAB(tiny, 64, 64, [0, 1, 1, 2]);
  check('noiseAB: degenerate input → a=0, small b', deg.a === 0 && deg.b <= 1e-4,
    `a=${deg.a}, b=${deg.b.toExponential(2)}`);
}

// ---- mhcCoherent: constant invariance + channel sanity --------------------
{
  const W = 32, H = 32;
  const raw = new Float32Array(W * H).fill(0.3);
  const rgb = mhcCoherent(raw, H, W, [0, 1, 1, 2]);
  let maxDev = 0;
  for (let i = 0; i < W * H; i++) {
    maxDev = Math.max(maxDev, Math.abs(rgb[i] - 0.3), Math.abs(rgb[W * H + i] - 0.3), Math.abs(rgb[2 * W * H + i] - 0.3));
  }
  check('mhcCoherent: constant frame stays constant', maxDev < 1e-5, `max dev=${maxDev.toExponential(2)}`);
  // an R-site frame: red plane carries the sample, green/blue interpolated ≥ 0
  const rFrame = new Float32Array(W * H);
  for (let y = 0; y < H; y++)
    for (let x = 0; x < W; x++) rFrame[y * W + x] = ((y & 1) << 1 | (x & 1)) === 0 ? 0.8 : 0.0;
  const rgb2 = mhcCoherent(rFrame, H, W, [0, 1, 1, 2]);
  let okR = true, okG = true;
  for (let i = 0; i < W * H; i++) {
    if (rgb2[i] < -1e-5 || rgb2[i] > 4) okR = false;
    if (rgb2[W * H + i] < -1e-5 || rgb2[W * H + i] > 4) okG = false;
  }
  check('mhcCoherent: saturated-red mosaic → bounded non-negative RGB', okR && okG);
}

// ---- demosaicBilinear + upsampleBilinear: constant + grid -----------------
{
  const W = 16, H = 16;
  const raw = new Float32Array(W * H).fill(0.5);
  const rgb = demosaicBilinear(raw, H, W, [0, 1, 1, 2]);
  let ok = true;
  for (let i = 0; i < W * H * 3; i++) if (Math.abs(rgb[i] - 0.5) > 1e-6) ok = false;
  check('demosaicBilinear: constant invariance', ok);
  const up = upsampleBilinear(rgb, 3, H, W, 2);
  check('upsampleBilinear: 2× size', up.length === 3 * 32 * 32);
  ok = true;
  for (let i = 0; i < up.length; i++) if (Math.abs(up[i] - 0.5) > 1e-6) ok = false;
  check('upsampleBilinear: constant invariance', ok);
}

// ---- fitAffine: recovers a known affine from noisy grid samples -----------
{
  // true motion: q = A u + t with small rotation + zoom + shift (LR px)
  const A = [1.002, 0.0015, -2.4, -0.001, 0.998, 1.7];
  const samples = [];
  const rnd = rng(11);
  for (let ty = 0; ty < 40; ty++)
    for (let tx = 0; tx < 64; tx++) {
      const u = [tx * 16 + 8, ty * 16 + 8];
      const q = [A[0] * u[0] + A[1] * u[1] + A[2], A[3] * u[0] + A[4] * u[1] + A[5]];
      samples.push([u, [q[0] + gauss(rnd) * 0.5, q[1] + gauss(rnd) * 0.5]]);
    }
  const fit = fitAffine(samples);
  // slope errors scale with the sample coordinates (~1024 px), so judge by
  // the prediction residual at scene points, not raw parameter deltas
  let maxResid = 0;
  for (const [u] of samples) {
    const qx = fit[0] * u[0] + fit[1] * u[1] + fit[2];
    const qy = fit[3] * u[0] + fit[4] * u[1] + fit[5];
    maxResid = Math.max(maxResid,
      Math.hypot(qx - (A[0] * u[0] + A[1] * u[1] + A[2]), qy - (A[3] * u[0] + A[4] * u[1] + A[5])));
  }
  check('fitAffine: recovers affine within 0.1 px (0.5px-noisy samples)', maxResid < 0.1,
    `max residual=${maxResid.toExponential(2)} px`);
  // identity in → identity out
  const id = fitAffine([[0, 0], [1, 1]]);
  check('fitAffine: identity samples → identity',
    id.every((v, i) => Math.abs(v - [1, 0, 0, 0, 1, 0][i]) < 1e-5));
  check('fitAffine: degenerate sample count → identity',
    fitAffine([[0, 0]]).every((v, i) => Math.abs(v - [1, 0, 0, 0, 1, 0][i]) < 1e-9));
}

// ---- meanPreserve: prior mean shift is undone by the low-pass correction --
{
  const H = 32, W = 32, HW = H * W;
  const z = new Float32Array(3 * HW).fill(0.2);
  const x = new Float32Array(3 * HW).fill(0.25);   // prior lifted the mean by 0.05
  meanPreserve(z, x, H, W, 4);
  let mean = 0;
  for (let i = 0; i < HW; i++) mean += x[i];
  mean /= HW;
  check('meanPreserve: pulls a lifted prior mean back toward the data mean',
    Math.abs(mean - 0.2) < 0.005, `mean=${mean.toFixed(4)} (target 0.2)`);
}

// ---- shadowWeight: dark areas weigh 1, mid-grey weighs 0 ------------------
{
  const H = 32, W = 32, HW = H * W;
  const z = new Float32Array(3 * HW);
  for (let i = 0; i < HW; i++) { z[i] = 0.004; z[HW + i] = 0.004; z[2 * HW + i] = 0.004; }
  const sDark = shadowWeight(z, H, W, { noiseA: 0.02, noiseB: 1e-6, wb: [1, 1, 1] });
  check('shadowWeight: deep shadow → weight 1', Math.min(...sDark) > 0.99);
  for (let i = 0; i < HW; i++) { z[i] = 0.18; z[HW + i] = 0.18; z[2 * HW + i] = 0.18; }
  const sMid = shadowWeight(z, H, W, { noiseA: 0.02, noiseB: 1e-6, wb: [1, 1, 1] });
  check('shadowWeight: mid-grey → weight 0', Math.max(...sMid) < 0.01);
}

// ---- finishLook: highlight desaturation neutralizes clipped whites --------
{
  const H = 8, W = 8, HW = H * W;
  const z = new Float32Array(3 * HW).fill(0.5);
  const x = new Float32Array(3 * HW);
  for (let i = 0; i < HW; i++) { x[i] = 1.2; x[HW + i] = 0.9; x[2 * HW + i] = 0.6; }
  finishLook(z, x, H, W, { notch: false, grain: 0, clip: 0.98, highlightDesat: true, shadowChroma: 0, shadowBoost: 0, wb: [1, 1, 1] });
  let maxSpread = 0;
  for (let i = 0; i < HW; i++) {
    const mn = Math.min(x[i], x[HW + i], x[2 * HW + i]);
    if (mn > 0.9 * 0.98) maxSpread = Math.max(maxSpread,
      Math.max(Math.abs(x[i] - x[HW + i]), Math.abs(x[HW + i] - x[2 * HW + i])));
  }
  check('finishLook: fully-clipped pixels desaturate toward neutral',
    maxSpread < 1e-6, `max channel spread=${maxSpread.toExponential(2)}`);
}

// ---- notch: removes Bayer-period FALSE COLOUR, keeps flat chroma ----------
{
  const H = 64, W = 64, HW = H * W;
  const base = new Float32Array(3 * HW).fill(0.4);
  const x = base.slice();
  for (let y = 0; y < H; y++)
    for (let xx = 0; xx < W; xx++) {
      const i = y * W + xx;
      // false colour: the red plane carries a (-1)^x CFA-sampling zipper the
      // other channels don't have (the chroma notch's actual use case —
      // luminance zipper is left alone unless frames were rejected)
      x[i] += (xx & 1) ? 0.03 : -0.03;
    }
  finishLook(base, x, H, W, { notch: true, grain: 0, clip: 0.98, highlightDesat: false, shadowChroma: 0, shadowBoost: 0, wb: [1, 1, 1] });
  let amp = 0;
  for (let y = 2; y < H - 2; y++)
    for (let xx = 2; xx < W - 2; xx++) {
      const i = y * W + xx;
      amp = Math.max(amp, Math.abs(x[i] - x[i - 1]));
    }
  // chroma notch alone: the chroma share (75%) of the zipper goes, leaving
  // the luma share (25% × ±0.03 → 0.015 adjacent-difference)
  check('finishLook: Bayer-period notch removes the false-colour (chroma) zipper share',
    amp < 0.015 + 2e-3, `zipper amp after chroma notch=${amp.toFixed(4)} (luma share expected)`);
  // luma notch (gated on rejected frames like the C++): removes the rest
  const ns = new Float32Array(HW).fill(2);
  finishLook(base, x, H, W, { notch: true, grain: 0, clip: 0.98, highlightDesat: false, shadowChroma: 0, shadowBoost: 0, wb: [1, 1, 1] }, ns);
  let amp2 = 0;
  for (let y = 2; y < H - 2; y++)
    for (let xx = 2; xx < W - 2; xx++) {
      const i = y * W + xx;
      amp2 = Math.max(amp2, Math.abs(x[i] - x[i - 1]));
    }
  check('finishLook: luma notch (rejected-frames gate) removes the rest',
    amp2 < 1e-4, `zipper amp after luma notch=${amp2.toFixed(4)}`);
}

// ---- binnedGrey + greyMedian: exposure-gain estimator ---------------------
{
  const W = 256, H = 256;
  const mk = (level) => {
    const d = new Uint16Array(W * H);
    for (let i = 0; i < d.length; i++) d[i] = Math.round(64 + level * (1023 - 64));
    return d;
  };
  const g1 = binnedGrey(mk(0.2), W, 0, 0, W / 4, H / 4, 4, [64, 64, 64, 64], 1023);
  const g2 = binnedGrey(mk(0.25), W, 0, 0, W / 4, H / 4, 4, [64, 64, 64, 64], 1023);
  const m1 = greyMedian(g1), m2 = greyMedian(g2);
  check('binnedGrey+greyMedian: binned level matches the source level',
    Math.abs(m1 - 0.2) < 0.01 && Math.abs(m2 - 0.25) < 0.01, `${m1.toFixed(3)}, ${m2.toFixed(3)}`);
  check('greyMedian: exposure gain ratio comes out right',
    Math.abs(m2 / m1 - 1.25) < 0.02, `ratio=${(m2 / m1).toFixed(3)}`);
}

// ---- lkrPriorScale: NR 13 is unity, stronger denoise at higher NR ---------
{
  check('lkrPriorScale: NR 13 → 1.0', lkrPriorScale(13) === 1);
  check('lkrPriorScale: higher NR = stronger prior (bigger σ² → bigger Wiener threshold), 2× per 10 steps',
    Math.abs(lkrPriorScale(23) - 2) < 1e-9 && Math.abs(lkrPriorScale(3) - 0.5) < 1e-9
    && lkrPriorScale(0) < lkrPriorScale(8) && lkrPriorScale(8) < lkrPriorScale(13)
    && lkrPriorScale(13) < lkrPriorScale(20));
}

// ---- gridAffineSeed / localFieldSeed: coarse motion seeds -----------------
// Geometry mirrors a padded 768×768 frame at tileSize 16 (searchDistance ≥ 32):
// node pitch 16 sensor px, flows stored in half-res texels (downscale 2). Big
// enough that a 512-px solve tile at gx=gy=128 stays inside the grid.
{
  const { gridAffineSeed, localFieldSeed } =
    await import('../src/merge_lkreloaded.js');
  const padX = 16, padY = 16;
  const geom = { nTilesX: 47, nTilesY: 47, halfTile: 16, downscale: 2 };
  const TILE = { gx: 128, gy: 128, tileEdge: 512, block: 16, nblocks: 32 };

  // seeded TOTAL motion at a block = affine prediction p(u) + dloc(u), and the
  // model needs q = u − d ⟺ p(u) + dloc(u) = −d(u). That invariant is what
  // every check below asserts (block-wise), plus the decomposition sanity of
  // the affine itself for the clean cases.
  const totalAt = (field, A, bx, by) => {
    const ulx = (bx + 0.5) * TILE.block, uly = (by + 0.5) * TILE.block;
    const px = (A[0] - 1) * ulx + A[1] * uly + (A[0] * TILE.gx + A[1] * TILE.gy + A[2] - TILE.gx);
    const py = A[3] * ulx + (A[4] - 1) * uly + (A[3] * TILE.gx + A[4] * TILE.gy + A[5] - TILE.gy);
    const o = (by * TILE.nblocks + bx) * 2;
    return [px + field[o], py + field[o + 1]];
  };
  const seed = (tex, A, extra = {}) =>
    localFieldSeed(tex, A, geom, { ...TILE, padX, padY, localSeedMax: 32, ...extra });

  // (a) pure translation d = (6, −2): affine seed must be I − d and the local
  // seed must vanish (the affine already explains uniform motion).
  const texT = new Int32Array(geom.nTilesX * geom.nTilesY * 2);
  for (let i = 0; i < geom.nTilesX * geom.nTilesY; i++) {
    texT[i * 2] = 3; texT[i * 2 + 1] = -1;   // texels: 6px, −2px at downscale 2
  }
  const AT = gridAffineSeed(texT, geom, padX, padY);
  check('gridAffineSeed: pure translation → I − d (±1e-6)',
    Math.abs(AT[0] - 1) < 1e-6 && Math.abs(AT[1]) < 1e-6 && Math.abs(AT[2] + 6) < 1e-6
    && Math.abs(AT[3]) < 1e-6 && Math.abs(AT[4] - 1) < 1e-6 && Math.abs(AT[5] - 2) < 1e-6,
    `A=[${AT.map((v) => v.toFixed(4)).join(', ')}]`);
  const dT = seed(texT, AT);
  let dmax = 0;
  for (const v of dT) dmax = Math.max(dmax, Math.abs(v));
  check('localFieldSeed: uniform motion seeds a ZERO field (sign + node pitch correct)',
    dmax < 1e-6, `max |dloc|=${dmax.toExponential(2)} (bug regime seeded 2d = 12px)`);

  // (b) rotation: flow field of a rigid −θ comp→ref map about the frame
  // center, d = (I − R⁻¹)·u (warp convention). The affine seed must recover θ
  // and the per-block seeds stay at grid-quantization level.
  const theta = 2 * Math.PI / 180;
  const c = Math.cos(theta), s = Math.sin(theta);
  const cx = 383.5, cy = 383.5;   // unpadded frame center
  const texR = new Int32Array(geom.nTilesX * geom.nTilesY * 2);
  for (let ty = 0; ty < geom.nTilesY; ty++)
    for (let tx = 0; tx < geom.nTilesX; tx++) {
      const ux = (tx + 1) * geom.halfTile - 0.5 - padX;
      const uy = (ty + 1) * geom.halfTile - 0.5 - padY;
      const dx0 = ux - cx, dy0 = uy - cy;
      // q = R⁻¹ u ⇒ u − d = R⁻¹ u ⇒ d = (I − R⁻¹)u; R⁻¹ = [c, s; −s, c]
      const dx = (1 - c) * dx0 - s * dy0;
      const dy = s * dx0 + (1 - c) * dy0;
      const o = (ty * geom.nTilesX + tx) * 2;
      texR[o] = Math.round(dx / geom.downscale);
      texR[o + 1] = Math.round(dy / geom.downscale);
    }
  const AR = gridAffineSeed(texR, geom, padX, padY);
  const rotDeg = Math.atan2(AR[3], AR[0]) * 180 / Math.PI;   // comp→ref map: −θ
  check('gridAffineSeed: rotation seed recovers −θ (±0.15°, no pitch doubling)',
    Math.abs(rotDeg + 2) < 0.15, `rot=${rotDeg.toFixed(3)}° (bug regime gave −3.35°)`);
  const dR = seed(texR, AR);
  let rmax = 0, rtot = 0;
  for (let by = 0; by < TILE.nblocks; by++)
    for (let bx = 0; bx < TILE.nblocks; bx++) {
      const [tx_, ty_] = totalAt(dR, AR, bx, by);
      rmax = Math.max(rmax, Math.abs(dR[(by * TILE.nblocks + bx) * 2]),
        Math.abs(dR[(by * TILE.nblocks + bx) * 2 + 1]));
      rtot = Math.max(rtot, Math.abs(tx_), Math.abs(ty_));
    }
  check('localFieldSeed: rotation field mostly absorbed by the affine (|seed| ≤ 2 px)',
    rmax <= 2.0, `max |dloc|=${rmax.toFixed(3)} px`);
  // total seeded motion must reproduce −d = (R⁻¹ − I)u up to quantization
  let rotTotal = 0;
  for (let by = 0; by < TILE.nblocks; by += 4)
    for (let bx = 0; bx < TILE.nblocks; bx += 4) {
      const ulx = (bx + 0.5) * 16 + TILE.gx, uly = (by + 0.5) * 16 + TILE.gy;
      const wx = (c - 1) * (ulx - cx) + s * (uly - cy);   // (R⁻¹ − I)u .x
      const wy = -s * (ulx - cx) + (c - 1) * (uly - cy);
      const [ex, ey] = totalAt(dR, AR, bx, by);
      rotTotal = Math.max(rotTotal, Math.hypot(ex - wx, ey - wy));
    }
  check('localFieldSeed: rotation total seeded motion = −d everywhere (±2 px quantization)',
    rotTotal <= 2.0, `max err=${rotTotal.toFixed(3)} px`);

  // (c) tracked subject: background 0, subject rows (node ty ≥ 4) +14 px.
  // Whatever constant/linear mix the LS affine lands on, the seeded TOTAL
  // motion must be −d per block: ≈ 0 in the background, ≈ −14 in the subject.
  const shiftX = 14;
  const subjY0 = 4;
  const texS = new Int32Array(geom.nTilesX * geom.nTilesY * 2);
  for (let ty = 0; ty < geom.nTilesY; ty++)
    for (let tx = 0; tx < geom.nTilesX; tx++) {
      const o = (ty * geom.nTilesX + tx) * 2;
      texS[o] = ty >= subjY0 ? Math.round(shiftX / geom.downscale) : 0;
    }
  const AS = gridAffineSeed(texS, geom, padX, padY);
  check('gridAffineSeed: subject/background mix stays a small perturbation of I',
    Math.abs(AS[0] - 1) < 0.2 && Math.abs(AS[4] - 1) < 0.2 && Math.abs(AS[2]) < shiftX,
    `A=[${AS.map((v) => +v.toFixed(3)).join(', ')}]`);
  // whichever way the LS splits the step field, the seeded TOTAL motion must
  // be −d per block: ≈ 0 inside the background, ≈ −14 inside the subject.
  const dSbg = seed(texS, AS, { gx: 128, gy: 0 });    // tile fully in background rows
  const dSsj = seed(texS, AS, { gx: 128, gy: 128 });  // tile fully in subject rows
  const bgErr = Math.hypot(...totalAt(dSbg, AS, 8, 1));     // sensor y ≈ 40 → background
  const subjErr = Math.hypot(...totalAt(dSsj, AS, 16, 28)); // sensor y ≈ 568 → subject
  check('localFieldSeed: background blocks seed ≈ −0 (total motion)', bgErr < 1.5, `err=${bgErr.toFixed(3)} px`);
  check('localFieldSeed: subject blocks seed ≈ −14 (total motion — full differential reaches the solver)',
    Math.abs(subjErr - shiftX) < 1.5, `|err|=${subjErr.toFixed(3)} px (sign-flip regime seeded the wrong way)`);

  // (d) localSeedMax clamps pathological flows
  const texX = new Int32Array(geom.nTilesX * geom.nTilesY * 2).fill(1000); // 2000 px
  const dX = localFieldSeed(texX, [1, 0, 0, 0, 1, 0], geom,
    { ...TILE, padX, padY, localSeedMax: 12, nblocks: 32 });
  let xmax = 0;
  for (const v of dX) xmax = Math.max(xmax, Math.abs(v));
  check('localFieldSeed: clamps to ±localSeedMax', xmax <= 12 && xmax > 0, `max=${xmax}`);
}

console.log(failures === 0 ? '\nAll LK-Reloaded CPU checks passed.' : `\n${failures} check(s) FAILED.`);
process.exit(failures === 0 ? 0 : 1);
