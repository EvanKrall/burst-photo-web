// Forward-model transfer function of the LK solver's U_k = D B W (s=2) vs
// subpixel phase — bilinear vs bicubic warp kernels. Run: node test/tools/lkr_forward_mtf.mjs
// Result (2025): bilinear is phase-invariant to <0.3% below LR Nyquist (exact
// tent integration); bicubic buys nothing and is not the transpose of a
// proper averaging operator. The luma site pattern is NOT a warp artifact.
// Transfer function of the LK forward model U_k = D B W_pk for s=2, as a
// function of subpixel phase f, for the bilinear warp and a bicubic one.
// U maps HR z (period-N) to one LR sample per 2 HR px; the LR "pixel" value
// for a sinusoid z[n] = cos(w n + phi) is measured; the amplitude ratio vs
// the ideal (continuous aperture-integrated, phase-matched) response shows
// the phase-dependent modulation that creates the site pattern.
const N = 4096;

// cubic convolution (Keys, a = -0.5: Catmull-Rom)
function cubicW(f, a = -0.5) {
  const w = [0, 0, 0, 0];
  w[0] = ((a + 2) * f - (a + 3)) * f * f + 1;        // offset -1..0 → center at f
  w[1] = a * (f + 1) ** 3 - 5 * a * (f + 1) ** 2 + 8 * a * (f + 1) - 4 * a; // not used directly
  return w;
}
// Keys kernel as function of distance t >= 0
function keys(t, a = -0.5) {
  if (t < 1) return ((a + 2) * t - (a + 3)) * t * t + 1;
  if (t < 2) return a * (t ** 3 - 5 * t * t + 8 * t - 4);
  return 0;
}
function sampleBilinear(z, x) {
  const x0 = Math.floor(x), f = x - x0;
  return z[((x0 % N) + N) % N] * (1 - f) + z[(((x0 + 1) % N) + N) % N] * f;
}
function sampleBicubic(z, x) {
  const x0 = Math.floor(x), f = x - x0;
  let s = 0;
  for (let d = -1; d <= 2; d++) s += keys(Math.abs(f - d)) * z[(((x0 + d) % N) + N) % N];
  return s;
}
// LR sample at HR-sub-position u = j + (ox+0.5)/s, warp by phase f (shift),
// integrate the aperture: average of s×s bilinear/bicubic samples.
function lrSample(z, j, s, f, samp, axis = 'x') {
  let acc = 0;
  for (let oy = 0; oy < s; oy++) for (let ox = 0; ox < s; ox++) {
    const u = j + (ox + 0.5) / s;      // 1D: oy ignored
    acc += samp(z, u + f);
  }
  return acc / (s * s) * s;             // compensate 1D vs 2D count (s terms in x)
}

console.log('frequency   phase  bilin   bicubic   (amplitude of LR sample relative to HR amplitude)');
for (const cycles of [1, 4, 8, 16, 32, 64, 128, 256, 512, 1024]) {
  const w = (2 * Math.PI * cycles) / N;
  const z = new Float64Array(N);
  for (let n = 0; n < N; n++) z[n] = Math.cos(w * n);
  const row = [];
  for (const f of [0, 0.125, 0.25, 0.375, 0.5]) {
    // measure the complex amplitude at the LR site sequence j = 0,1,2...
    let cr = 0, ci = 0, cnt = 0;
    const M = 512;
    for (let j = 0; j < M; j++) {
      const v = lrSample(z, j * 2, 2, f, sampleBilinear);   // LR pixel pitch = 2 HR px
      cr += v * Math.cos(w * 2 * j); ci += v * Math.sin(w * 2 * j); cnt++;
    }
    const b = (2 / cnt) * Math.hypot(cr, ci);
    cr = 0; ci = 0;
    for (let j = 0; j < M; j++) {
      const v = lrSample(z, j * 2, 2, f, sampleBicubic);
      cr += v * Math.cos(w * 2 * j); ci += v * Math.sin(w * 2 * j); cnt++;
    }
    const c = (2 / cnt) * Math.hypot(cr, ci);
    row.push({ f, b, c });
  }
  const fmt = (v) => v.toFixed(3).padStart(7);
  console.log(`${String(cycles).padStart(5)} ${(cycles / N * 2).toFixed(3)}  ` + row.map((r) => `f=${r.f}:${fmt(r.b)}/${fmt(r.c)}`).join('  '));
}
console.log('\nLR Nyquist = 1024 cycles (period 4 HR px = the site carrier); HR Nyquist = 2048.');
