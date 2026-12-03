// Per-tile phase benchmark for the LK-Reloaded merge — answers "why does
// per-tile time barely depend on the number of input frames?".
//
// Runs synthetic bursts (K = 3/10/30/100 frames, 1536x1024 LR) through
// alignMergeLkr at 2x with options.profile timing collection, and prints the
// median per-tile phase breakdown (load / demosaic-init / seed / solve
// {alloc, L-bound, HQS loop, readback} / finish / blend).
//
// Usage: node test/tools/lkr_bench.mjs
// Requires: Google Chrome at the default macOS path (override via CHROME_BIN),
// headed (headless hides navigator.gpu).

import { createServer } from 'node:http';
import { readFile } from 'node:fs/promises';
import { extname, join, normalize } from 'node:path';
import { fileURLToPath } from 'node:url';
import puppeteer from 'puppeteer-core';

const root = fileURLToPath(new URL('../..', import.meta.url));
const port = 8127;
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
    if (p === '/') p = '/index.html';
    const file = normalize(join(root, p));
    if (!file.startsWith(root)) throw new Error('traversal');
    const data = await readFile(file);
    if (!res.headersSent) {
      res.writeHead(200, { 'Content-Type': MIME[extname(file)] || 'application/octet-stream' });
      res.end(data);
    }
  } catch {
    if (!res.headersSent) res.writeHead(404);
    res.end();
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
  page.on('console', (m) => console.log('  [page]', m.text()));
  page.on('pageerror', (e) => console.log('  [pageexception]', String(e).slice(0, 300)));
  await page.goto(`http://localhost:${port}/`, { waitUntil: 'load' });

  const out = await page.evaluate(async () => {
    const { initGPU, GPUContext } = await import('/src/gpu.js');
    const { WGSL } = await import('/src/kernels.js');
    const { alignMergeLkr } = await import('/src/merge_lkreloaded.js');

    const { adapter, device } = await initGPU();
    const gpu = new GPUContext(device);
    gpu.setShaderModule(WGSL);
    const info = await gpu.module.getCompilationInfo();
    const errors = info.messages.filter((m) => m.type === 'error').map((m) => m.message);
    if (errors.length) return { stage: 'wgsl-compile', errors };

    // ---- synthetic RGGB burst, 1536x1024 LR (12 solve tiles at 512/32),
    // hand-tremor-like shifts of +-2 px + sensor noise -------------------
    const W = 1536, H = 1024, BLACK = [64, 64, 64, 64], WHITE = 1023;
    const mkFrame = (dx = 0, dy = 0, noise = 8, seed = 1) => {
      const data = new Uint16Array(W * H);
      let s = seed >>> 0 || 1;
      const rnd = () => {
        s |= 0; s = (s + 0x6D2B79F5) | 0;
        let t = Math.imul(s ^ (s >>> 15), 1 | s);
        t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
      };
      for (let y = 0; y < H; y++)
        for (let x = 0; x < W; x++) {
          const cell = (y % 2) * 2 + (x % 2);
          const xs = Math.min(Math.max(x - dx, 0), W - 1);
          const ys = Math.min(Math.max(y - dy, 0), H - 1);
          let signal = 120 + 8 * Math.sin(xs * 0.021) * Math.cos(ys * 0.017)
            + 40 * Math.sin(xs * 0.083 + 1.3) * Math.sin(ys * 0.071 + 0.7)
            + 15 * Math.sin((xs + ys) * 0.19);
          if (noise) signal += (rnd() + rnd() + rnd() + rnd() - 2) * noise;
          data[y * W + x] = Math.max(0, Math.min(WHITE - 1, Math.round(BLACK[cell] + signal)));
        }
      return { width: W, height: H, data, blackLevel: BLACK, whiteLevel: WHITE, cfa: [0, 1, 1, 2], name: `synth(${dx},${dy})` };
    };

    const median = (a) => { const b = [...a].sort((x, y) => x - y); return b[(b.length >> 1)] ?? 0; };
    const mean = (a) => (a.length ? a.reduce((p, q) => p + q, 0) / a.length : 0);

    const runK = async (K, dctPrior) => {
      const shifts = [];
      const frames = [mkFrame(0, 0, 8, 1)];
      for (let k = 1; k < K; k++) {
        const dx = ((k * 7) % 5) - 2, dy = ((k * 5) % 5) - 2;
        shifts.push([dx, dy]);
        frames.push(mkFrame(dx, dy, 8, k * 131 + 7));
      }
      const tiles = [];
      const t0 = performance.now();
      const res = await alignMergeLkr(gpu, frames, {
        tileSize: 16, searchDistance: 32, zoom: 2, noiseReduction: 13,
        dctPrior, profile: true,
      }, (p) => {
        if (p.stage === 'lkr' && p.timings) {
          tiles.push({ mergeMs: p.timings.mergeMs, prepareMs: p.timings.prepareMs, ...(p.timings.phases || {}) });
          if ((p.frame % 6) === 0) console.log(`    K=${K} tile ${p.frame}/${p.total} merge=${p.timings.mergeMs.toFixed(0)}ms`);
        }
        if (p.stage === 'coarse-align') console.log(`    K=${K} coarse-align…`);
      });
      const wall = performance.now() - t0;
      const agg = {};
      for (const key of ['prepareMs', 'initMs', 'seedMs', 'solveMs', 'finishMs', 'blendMs',
        'allocMs', 'boundMs', 'loopMs', 'readbackMs']) {
        agg[key] = +median(tiles.map((t) => t[key] ?? 0)).toFixed(1);
      }
      agg.mergeMsMedian = +median(tiles.map((t) => t.mergeMs)).toFixed(1);
      agg.mergeMsMean = +mean(tiles.map((t) => t.mergeMs)).toFixed(1);
      return { K, dctPrior, wallMs: +wall.toFixed(0), tiles: tiles.length, outW: res.width, agg };
    };

    const runs = [];
    for (const [K, prior] of [[3, false], [10, false], [10, true], [30, false], [100, false]]) {
      console.log(`  running K=${K} prior=${prior}…`);
      runs.push(await runK(K, prior));
      console.log(`  K=${K} done: wall=${(runs.at(-1).wallMs / 1000).toFixed(1)}s`);
    }
    return { stage: 'done', adapter: `${adapter.info?.vendor || '?'} ${adapter.info?.architecture || ''}`, runs };
  });

  if (out.stage === 'wgsl-compile') {
    console.log('WGSL COMPILE ERRORS:');
    for (const e of out.errors) console.log('  ' + e);
  } else {
    console.log(`\nadapter: ${out.adapter}\n`);
    const cols = ['mergeMsMedian', 'prepareMs', 'initMs', 'seedMs', 'solveMs', 'allocMs', 'boundMs', 'loopMs', 'readbackMs', 'finishMs', 'blendMs', 'wallMs'];
    console.log('K prior tiles | ' + cols.join(' | ') + '  (ms, median per tile)');
    for (const r of out.runs) {
      console.log(`${r.K.toString().padStart(3)} ${r.dctPrior ? 'on ' : 'off'} ${String(r.tiles).padStart(4)}  | `
        + cols.map((c) => String(r.agg[c]).padStart(c === 'wallMs' ? 7 : 6)).join(' | '));
    }
    console.log('\nper-tile phases: prepare = tile load (O(K)), init = MHC demosaic + 2x upsample + site-chroma notch (CPU),');
    console.log('seed = affine/local-field seeding, solve = solveTile (alloc = GPU buffer creation, bound = L-bound incl. first');
    console.log('GPU sync, loop = HQS encode, readback = final readbacks incl. remaining GPU wait), finish = shadow+FinishLook (CPU),');
    console.log('blend = feather accumulate (CPU).');
  }
} finally {
  await browser.close();
  server.close();
}
