// Phase-level benchmark of the linear-DNG write path (src/dng_writer.js →
// src/ljpeg.js) on a full-size super-resolution merge output.
//
// Run: node test/tools/dng_bench.mjs [width] [height] [noise] [workers]
// Defaults match the reported desktop case (~104 Mpx → 625 MB raw → ~229 MB DNG).
// workers=0 (default) lets the encoder pick hardwareConcurrency - 1 (max 8).
//
// The synthetic frame is a smooth per-channel gradient plus texture and noise,
// the shape of a super-resolution merge output; entropy-coding cost depends on
// the residual distribution, so a pure gradient would be unrealistically cheap.
// On the worker-parallel path the thumbnail phases overlap ljpeg, so the phase
// percentages can sum past 100%.

import { writeDNG } from '../../src/dng_writer.js';

const W = Number(process.argv[2]) || 12288;
const H = Number(process.argv[3]) || 8480;
const NOISE = Number(process.argv[4]) || 8;
const WORKERS = Number(process.argv[5]) || 0; // 0 = auto

function rng(seed) {
  let a = seed >>> 0;
  return () => {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

console.log(`generating ${W}×${H} linear RGB (${(W * H * 6 / 1e6).toFixed(1)} MB raw)…`);
const rand = rng(1);
const pixels = new Uint16Array(W * H * 3);
for (let y = 0; y < H; y++) {
  const gy = (y / H) * 600;
  for (let x = 0; x < W; x++) {
    const i = (y * W + x) * 3;
    const tex = Math.round(60 * Math.sin(x * 0.021) * Math.cos(y * 0.017));
    const gx = (x / W) * 900;
    for (let c = 0; c < 3; c++) {
      const grad = gx + gy * (c === 1 ? 1.05 : c === 2 ? 0.9 : 1);
      const v = 200 + grad + tex + (rand() - 0.5) * 2 * NOISE;
      pixels[i + c] = v < 0 ? 0 : v > 4000 ? 4000 : Math.round(v);
    }
  }
}

const meta = {
  width: W, height: H,
  blackLevel: [200, 203, 205], whiteLevel: 4000,
  colorMatrix: [0.9505, 0, -0.0006, 0.3181, 0.7288, 0.0248, 0.0447, -0.0178, 0.9622],
  whiteBalance: [2.0, 1, 1.5, 1],
  orientation: 1, make: 'BenchCam', model: 'LinearRGB', linear: true,
  exif: { exposureTime: 0.01, iso: 400, fNumber: 2.8, focalLength: 35, captureTime: '2026-01-01T12:00:00' },
};

const profile = {};
const t0 = performance.now();
const dng = await writeDNG(pixels, meta, { profile, workers: WORKERS });
const total = performance.now() - t0;

const ordered = Object.entries(profile).sort((a, b) => b[1] - a[1]);
console.log(`\nDNG written in ${total.toFixed(0)} ms — ${(dng.length / 1e6).toFixed(1)} MB ` +
  `(${(dng.length / (W * H * 6) * 100).toFixed(1)}% of raw)\n`);
let accounted = 0;
for (const [name, ms] of ordered) {
  accounted += ms;
  console.log(`${name.padEnd(26)} ${ms.toFixed(1).padStart(8)} ms  ${(100 * ms / total).toFixed(1).padStart(5)}%`);
}
console.log(`${'(outer total)'.padEnd(26)} ${total.toFixed(1).padStart(8)} ms  ${(100 * total / total).toFixed(1).padStart(5)}%`);
const covered = (profile['ljpeg.total'] || 0) + (profile['thumbnail.total'] || 0);
console.log(`${'(overlap/unaccounted)'.padEnd(26)} ${(total - covered).toFixed(1).padStart(8)} ms` +
  (total - covered < 0 ? '  (negative = ljpeg and thumbnail phases overlap)' : ''));
