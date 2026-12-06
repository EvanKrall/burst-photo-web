// Encode-only benchmark for src/ljpeg.js, for iterating on the hot loop.
// Run: node test/tools/ljpeg_bench.mjs [width] [height] [runs]
// Prints median total / histogram / entropy-encode milliseconds and stream size.

import { encodeLosslessJPEG } from '../../src/ljpeg.js';

const W = Number(process.argv[2]) || 4096;
const H = Number(process.argv[3]) || 2832;
const RUNS = Number(process.argv[4]) || 5;

let a = 1;
const rand = () => {
  a |= 0; a = (a + 0x6d2b79f5) | 0;
  let t = Math.imul(a ^ (a >>> 15), 1 | a);
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
};
const px = new Uint16Array(W * H * 3);
for (let y = 0; y < H; y++) {
  for (let x = 0; x < W; x++) {
    const i = (y * W + x) * 3;
    const tex = Math.round(60 * Math.sin(x * 0.021) * Math.cos(y * 0.017));
    for (let c = 0; c < 3; c++) {
      const v = 200 + (x / W) * 900 + (y / H) * 600 * (c === 1 ? 1.05 : 1) + tex + (rand() - 0.5) * 32;
      px[i + c] = v < 0 ? 0 : v > 4000 ? 4000 : Math.round(v);
    }
  }
}

const median = (xs) => xs.slice().sort((p, q) => p - q)[xs.length >> 1];
const totals = [], hists = [], encodes = [];
let size = 0;
for (let r = 0; r < RUNS; r++) {
  const p = {};
  const t = performance.now();
  size = encodeLosslessJPEG(px, { width: W, height: H, components: 3, predictor: 1, profile: p }).length;
  totals.push(performance.now() - t);
  hists.push(p['ljpeg.histogram']);
  encodes.push(p['ljpeg.encode']);
}
const n = W * H * 3;
console.log(`${W}×${H} (${(n / 1e6).toFixed(1)} Msamples), ${size} B (${(size / (n * 2) * 100).toFixed(1)}% of raw), median of ${RUNS}`);
console.log(`total   ${median(totals).toFixed(0)} ms  ${(median(totals) * 1e6 / n).toFixed(2)} ns/sample`);
console.log(`hist    ${median(hists).toFixed(0)} ms  ${(median(hists) * 1e6 / n).toFixed(2)} ns/sample`);
console.log(`encode  ${median(encodes).toFixed(0)} ms  ${(median(encodes) * 1e6 / n).toFixed(2)} ns/sample`);
