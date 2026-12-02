// Site-frequency luma budget: how much of a start image's interpolation
// error is site-aligned vs how much REAL texture sits at the same carrier.
// Run: node test/tools/lkr_site_luma_budget.mjs
// Result (2025): ~2% of the 20 DN rms interpolation error is site-aligned,
// while ~103 DN rms of genuine texture sits at the carrier — a luma site
// notch costs ~50:1. The chroma/luma asymmetry that decides the design.
import { notchBayerPeriod } from '../../src/lkr_host.js';

// 1/f^1.5 spectrum scene, band-limited well below the HR Nyquist, so that
// energy AT the site carrier (period 4 HR px = 1/8 cyc/px) is ordinary
// texture, not a special term — the realistic case.
const H = 512, W = 512, s = 2, WHITE = 4095, BLACK = 64;
const rnd = (() => { let x = 12345; return () => ((x = (x * 1103515245 + 12345) & 0x7fffffff) / 0x7fffffff); })();
const F = new Float64Array(H * W), PH = new Float64Array(H * W);
for (let i = 0; i < H * W; i++) PH[i] = rnd() * 2 * Math.PI;
for (let fy = 0; fy < H; fy++) for (let fx = 0; fx < W; fx++) {
  const ky = Math.min(fy, H - fy), kx = Math.min(fx, W - fx);
  const k = Math.hypot(kx, ky) || 1;
  const kc = W / 4;                               // site carrier in HR cycles
  F[fy * W + fx] = (k >= W / 3) ? 0 : (kc / k) ** 1.5;   // band-limit to 2/3 Nyquist, 1/f^1.5
}
// inverse DFT via two real passes is overkill; build the scene directly in
// space instead: sum of ~400 random band-limited sinusoids with 1/f^1.5 amps
const scene = new Float64Array(H * W);
const amps = [];
for (let t = 0; t < 400; t++) {
  const ang = rnd() * 2 * Math.PI, f = (W / 3) * Math.sqrt(rnd());   // sqrt → uniform in k-space area
  amps.push({ kx: f * Math.cos(ang), ky: f * Math.sin(ang), a: (W / 4 / Math.max(f, 1)) ** 1.5, p: rnd() * 2 * Math.PI });
}
let norm = 0;
for (const a of amps) norm += a.a * a.a / 2;
for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
  let v = 0;
  for (const a of amps) v += a.a * Math.cos(2 * Math.PI * (a.kx * x + a.ky * y) / W + a.p);
  scene[y * W + x] = 0.5 + 0.18 * v / Math.sqrt(norm);
}
// start image: scene sampled at HR grid through a half-pixel-shifted tent on
// the G lattice (what quincunx interpolation does) — coarse: tent at +0.5
const L = new Float32Array(H * W);
const tent = (x, y) => {
  const x0 = Math.floor(x - 0.5), y0 = Math.floor(y - 0.5);
  let a = 0;
  for (let dy = 0; dy <= 1; dy++) for (let dx = 0; dx <= 1; dx++) {
    const fx = 1 - Math.abs(x - 0.5 - (x0 + dx)), fy = 1 - Math.abs(y - 0.5 - (y0 + dy));
    a += scene[y0 + dy >= 0 && y0 + dy < H && x0 + dx >= 0 && x0 + dx < W ? (y0 + dy) * W + (x0 + dx) : 0] * Math.max(0, fx) * Math.max(0, fy);
  }
  return a;
};
for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) L[y * W + x] = tent(x + 0.5, y);

const dn = (v) => (v * (WHITE - BLACK)).toFixed(2);
const rms = (P, Q) => { let s2 = 0, n = 0; for (let i = 0; i < H * W; i++) { const d = P[i] - Q[i]; s2 += d * d; n++; } return Math.sqrt(s2 / n); };
// proper quadrature site-carrier amplitude: demodulate, lowpass (comb-zero
// kernel) to get the envelope, and report its RMS — the quantity the notch
// removes. Same math as the notch itself, reconstruction-only.
const siteEnv = (P) => {
  const N = Float32Array.from(P);
  notchBayerPeriod(N, H, W, s);
  return rms(P, N);   // what the notch removed = the site-aligned energy
};
console.log(`scene rms                                       ${dn(Math.sqrt(rms(scene, new Float64Array(H * W)) ** 2))} DN`);
console.log(`start image interpolation error vs scene         ${dn(rms(L, scene))} DN rms`);
console.log(`  of which site-aligned (removed by the notch)   ${dn(siteEnv(L))} DN rms`);
console.log(`scene's own site-aligned energy (real texture)  ${dn(siteEnv(scene))} DN rms`);
console.log(`notched start image error vs scene              ${dn(rms((() => { const N = Float32Array.from(L); notchBayerPeriod(N, H, W, s); return N; })(), scene))} DN rms`);
