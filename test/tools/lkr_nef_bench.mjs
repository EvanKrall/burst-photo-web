// Real-NEF benchmark for the LK-Reloaded merge — K-scaling on actual sensor
// bursts (the synthetic bench test/tools/lkr_bench.mjs answers the same
// question on gradient scenes).
//
// Usage:
//   node test/tools/lkr_nef_bench.mjs --dir ~/Downloads \
//     --first 40 --count 20 --ks 1,3,8,20 [--crop 2048x1536] [--zoom 1] [--prior]
//
// Decodes the NEFs in the page (flashraw worker pool, same as the app), then
// runs alignMergeLkr with options.profile timing. Prints decode time, coarse
// alignment time and the median per-tile phase breakdown per K.
// Requires: Google Chrome at the default macOS path (override via CHROME_BIN),
// headed (headless hides navigator.gpu).

import { createServer } from 'node:http';
import { readFile, stat } from 'node:fs/promises';
import { createReadStream } from 'node:fs';
import { extname, join, normalize } from 'node:path';
import { homedir } from 'node:os';
import { fileURLToPath } from 'node:url';
import puppeteer from 'puppeteer-core';

// ---- CLI args ----------------------------------------------------------
const args = {};
for (let i = 2; i < process.argv.length; i++) {
  const m = process.argv[i].match(/^--([a-zA-Z]+)(?:=(.*))?$/);
  if (m) args[m[1]] = m[2] ?? process.argv[++i] ?? true;
}
const nefDir = (args.dir || '~/Downloads').replace(/^~/, homedir());
const first = Number(args.first ?? 40);
const count = Number(args.count ?? 20);
const ks = (args.ks || '1,3,8,20').split(',').map((s) => Number(s)).filter((n) => n > 0);
const zoom = Number(args.zoom ?? 1);
const prior = args.prior === true || args.prior === 'true';
const crop = args.crop ? args.crop.split('x').map(Number) : null;   // WxH centered
const iterations = args.iterations ? Number(args.iterations) : null;

const names = Array.from({ length: count }, (_, i) => `DSC_45${String(first + i).padStart(2, '0')}.NEF`);

const root = fileURLToPath(new URL('../..', import.meta.url));
const port = 8129;
const chromePath = process.env.CHROME_BIN ||
  '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';

const MIME = {
  '.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8', '.wasm': 'application/wasm',
  '.json': 'application/json; charset=utf-8',
};

const server = createServer(async (req, res) => {
  try {
    let p = decodeURIComponent(new URL(req.url, 'http://x').pathname);
    if (p.startsWith('/nef/')) {
      // stream an absolute-path NEF (bench only; the app reads File objects)
      const file = join(nefDir, normalize(p.slice(5)).replace(/^(\.\.[/\\])+/, ''));
      const st = await stat(file);
      res.writeHead(200, { 'Content-Type': 'application/octet-stream', 'Content-Length': st.size });
      createReadStream(file).pipe(res);
      return;
    }
    if (p === '/') p = '/index.html';
    const file = normalize(join(root, p));
    if (!file.startsWith(root)) throw new Error('traversal');
    const data = await readFile(file);
    if (!res.headersSent) {
      res.writeHead(200, { 'Content-Type': MIME[extname(file)] || 'application/octet-stream' });
      res.end(data);
    }
  } catch (e) {
    if (!res.headersSent) res.writeHead(404);
    res.end(String(e));
  }
}).listen(port);
await new Promise((r) => server.on('listening', r));

const browser = await puppeteer.launch({
  executablePath: chromePath,
  headless: false,
  args: ['--window-size=900,700', '--enable-unsafe-webgpu'],
});

try {
  const page = await browser.newPage();
  page.on('console', (m) => { const t = m.text(); if (!t.startsWith('    ')) console.log('  [page]', t); });
  page.on('pageerror', (e) => console.log('  [pageexception]', String(e).slice(0, 300)));
  await page.goto(`http://localhost:${port}/`, { waitUntil: 'load' });

  const out = await page.evaluate(async ({ names, ks, zoom, prior, crop, iterations }) => {
    const { initGPU, GPUContext } = await import('/src/gpu.js');
    const { WGSL } = await import('/src/kernels.js');
    const { alignMergeLkr } = await import('/src/merge_lkreloaded.js');
    const { decodeRaw, cropBayerFrame } = await import('/src/raw.js');

    const { adapter, device } = await initGPU();
    const gpu = new GPUContext(device);
    gpu.setShaderModule(WGSL);
    const info = await gpu.module.getCompilationInfo();
    const errors = info.messages.filter((m) => m.type === 'error').map((m) => m.message);
    if (errors.length) return { stage: 'wgsl-compile', errors };

    // ---- decode the burst (flashraw worker pool, as the app does) -------
    const tDecode0 = performance.now();
    const frames = [];
    for (const name of names) {
      const t0 = performance.now();
      const buf = await fetch(`/nef/${name}`).then((r) => r.arrayBuffer());
      const f = await decodeRaw(buf, name);
      frames.push({ ...f, fetchMs: performance.now() - t0 });
      console.log(`    decoded ${name} ${f.width}x${f.height} in ${((performance.now() - t0) / 1000).toFixed(1)}s`);
    }
    const decodeMs = performance.now() - tDecode0;
    console.log(`    decode total ${names.length} frames: ${(decodeMs / 1000).toFixed(1)}s`);

    if (crop) {
      const W = frames[0].width, H = frames[0].height;
      const cw = Math.min(crop[0], W), ch = Math.min(crop[1], H);
      const rect = { x0: (W - cw) / 2, y0: (H - ch) / 2, x1: (W + cw) / 2, y1: (H + ch) / 2 };
      for (let i = 0; i < frames.length; i++) frames[i] = cropBayerFrame(frames[i], rect, { minSize: 64 });
      console.log(`    cropped to ${frames[0].width}x${frames[0].height}`);
    }
    const dims = `${frames[0].width}x${frames[0].height}`;

    const median = (a) => { const b = [...a].sort((x, y) => x - y); return b[b.length >> 1] ?? 0; };
    const mean = (a) => (a.length ? a.reduce((p, q) => p + q, 0) / a.length : 0);

    const runK = async (K) => {
      const sub = frames.slice(0, K);
      const tiles = [];
      let noiseMs = 0, alignMs = 0;
      const t0 = performance.now();
      const res = await alignMergeLkr(gpu, sub, {
        tileSize: 16, searchDistance: 32, zoom, noiseReduction: 13,
        dctPrior: prior, profile: true, ...(iterations ? { lkrIterations: iterations } : {}),
      }, (p) => {
        if (p.stage === 'noise') noiseMs = performance.now() - t0;
        if (p.stage === 'coarse-align') console.log(`    K=${K} coarse-align…`);
        if (p.stage === 'lkr' && p.timings) {
          tiles.push({ mergeMs: p.timings.mergeMs, loadMs: p.timings.prepareMs, ...(p.timings.phases || {}) });
          if ((p.frame % 12) === 0) console.log(`    K=${K} tile ${p.frame}/${p.total} merge=${p.timings.mergeMs.toFixed(0)}ms`);
        }
      });
      alignMs = res.timings.alignMs;
      const wall = performance.now() - t0;
      const agg = {};
      for (const key of ['loadMs', 'initMs', 'seedMs', 'solveMs', 'finishMs', 'blendMs',
        'allocMs', 'boundMs', 'loopMs', 'readbackMs']) {
        agg[key] = +median(tiles.map((t) => t[key] ?? 0)).toFixed(1);
      }
      agg.mergeMsMedian = +median(tiles.map((t) => t.mergeMs)).toFixed(1);
      agg.mergeMsMean = +mean(tiles.map((t) => t.mergeMs)).toFixed(0);
      return { K, tiles: tiles.length, wallMs: +wall.toFixed(0), alignMs: +alignMs.toFixed(0),
        noiseMs: +noiseMs.toFixed(0), outW: res.width, outH: res.height, agg };
    };

    const runs = [];
    for (const K of ks) {
      console.log(`    running K=${K}…`);
      runs.push(await runK(K));
      console.log(`    K=${K} done: wall=${(runs.at(-1).wallMs / 1000).toFixed(1)}s`);
    }
    return { stage: 'done', adapter: `${adapter.info?.vendor || '?'} ${adapter.info?.architecture || ''}`,
      dims, decodeMs: +decodeMs.toFixed(0), runs };
  }, { names, ks, zoom, prior, crop, iterations });

  if (out.stage === 'wgsl-compile') {
    console.log('WGSL COMPILE ERRORS:');
    for (const e of out.errors) console.log('  ' + e);
  } else {
    console.log(`\nadapter: ${out.adapter}   burst dims: ${out.dims}   decode: ${(out.decodeMs / 1000).toFixed(1)}s\n`);
    const cols = ['mergeMsMedian', 'loadMs', 'initMs', 'seedMs', 'solveMs', 'allocMs', 'boundMs', 'loopMs', 'readbackMs', 'finishMs', 'blendMs'];
    console.log('K tiles noiseMs alignMs wallMs | ' + cols.join(' | ') + '  (ms, median per tile)');
    for (const r of out.runs) {
      console.log(`${String(r.K).padStart(3)} ${String(r.tiles).padStart(4)} ${String(r.noiseMs).padStart(7)} ${String(r.alignMs).padStart(7)} ${String(r.wallMs).padStart(7)} | `
        + cols.map((c) => String(r.agg[c]).padStart(6)).join(' | '));
    }
    console.log('\nper-tile phases: load = CPU tile crop+normalize (O(K)), init = MHC demosaic + upsample (CPU),');
    console.log('seed = affine/local-field seeding, solve = solveTile (alloc = buffer creation, bound = L-bound,');
    console.log('loop = HQS encode, readback = final readbacks incl. GPU wait), finish = shadow+FinishLook (CPU),');
    console.log('blend = feather accumulate (CPU). noise = the burst noise fit, align = coarse alignment.');
  }
} finally {
  await browser.close();
  server.close();
}
