// Micro-benchmark for the LKR merge's per-tile CPU primitives (lkr_host.js):
// MHC demosaic, bilinear upsample, notchBayerPeriod (period 1 / site scale),
// shadowWeight, finishLook — the K-independent per-tile stages.
//
// Usage: node test/tools/lkr_host_bench.mjs

import { createServer } from 'node:http';
import { readFile } from 'node:fs/promises';
import { extname, join, normalize } from 'node:path';
import { fileURLToPath } from 'node:url';
import puppeteer from 'puppeteer-core';

const root = fileURLToPath(new URL('../..', import.meta.url));
const port = 8128;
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
  page.on('pageerror', (e) => console.log('  [pageexception]', String(e).slice(0, 300)));
  await page.goto(`http://localhost:${port}/`, { waitUntil: 'load' });

  const out = await page.evaluate(async () => {
    const { mhcCoherent, demosaicBilinear, upsampleBilinear, shadowWeight, finishLook, notchBayerPeriod } =
      await import('/src/lkr_host.js');

    // one 512-LR tile, RGGB, plausible content
    const n = 512, HN = 1024;
    const raw = new Uint16Array(n * n);
    for (let y = 0; y < n; y++)
      for (let x = 0; x < n; x++)
        raw[y * n + x] = 120 + 40 * Math.sin(x * 0.083 + 1.3) * Math.sin(y * 0.071 + 0.7)
          + 15 * Math.sin((x + y) * 0.19);
    const cfa = [0, 1, 1, 2], wb = [1.8, 1, 1.4];

    const t = (f, reps = 5) => {
      f();   // warm
      const v = [];
      for (let i = 0; i < reps; i++) { const t0 = performance.now(); f(); v.push(performance.now() - t0); }
      return Math.min(...v);
    };
    const ms = {};

    ms.mhc512 = t(() => mhcCoherent(raw, n, n, cfa));
    ms.bilinear512 = t(() => demosaicBilinear(raw, n, n, cfa));
    const rgb = mhcCoherent(raw, n, n, cfa);
    ms.upsample2x3 = t(() => upsampleBilinear(rgb, 3, n, n, 2));

    const plane = () => { const p = new Float32Array(HN * HN); for (let i = 0; i < p.length; i++) p[i] = Math.sin(i * 0.01) * 0.1; return p; };
    ms.notchPeriod1_1024 = t(() => notchBayerPeriod(plane(), HN, HN, 1));
    ms.notchSite2_1024 = t(() => notchBayerPeriod(plane(), HN, HN, 2));

    const z = new Float32Array(3 * HN * HN).fill(0.15);
    const x = z.slice();
    ms.shadow1024 = t(() => shadowWeight(z, HN, HN, { noiseA: 0.0, noiseB: 4e-4, wb }));
    const shadow = shadowWeight(z, HN, HN, { noiseA: 0.0, noiseB: 4e-4, wb });
    const ns = new Float32Array(HN * HN).fill(1.0);
    const pLook = { notch: true, grain: 0, clip: 0.98, highlightDesat: true, shadowChroma: 0.7, shadowBoost: 0, wb, equalizeStrength: 0.25, site: 2 };
    ms.finishLook1024 = t(() => { const xx = x.slice(); finishLook(z, xx, HN, HN, pLook, ns, shadow); });
    ms.finishLook1024_noNs = t(() => { const xx = x.slice(); finishLook(z, xx, HN, HN, pLook, null, shadow); });

    return ms;
  });

  console.log('\nLKR per-tile CPU primitives (ms, min of 5, Apple GPU machine):');
  for (const [k, v] of Object.entries(out)) console.log(`  ${k.padEnd(24)} ${v.toFixed(1)}`);
} finally {
  await browser.close();
  server.close();
}
