// X-Trans spatial-merge diagnostic: merge a synthetic Fuji-style burst (reference +
// (12,12)-shifted comparison, 36-position CFA, per-position black levels) and dump the
// level-0 alignment grid plus a spatial error map of the merged output vs the reference.
// Useful for telling port bugs (interior misalignment) from the block matcher's inherent
// border-tile behavior (error bands near the frame edges — see test/smoke.browser.mjs T17).
// Run: node test/diag.xtrans.mjs

import { createServer } from 'node:http';
import { readFile } from 'node:fs/promises';
import { extname, join, normalize } from 'node:path';
import { fileURLToPath } from 'node:url';
import puppeteer from 'puppeteer-core';

const root = fileURLToPath(new URL('..', import.meta.url));
const port = 8129;
const MIME = { '.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript', '.wasm': 'application/wasm', '.json': 'application/json' };
const server = createServer(async (req, res) => {
  try {
    let p = decodeURIComponent(new URL(req.url, 'http://x').pathname);
    if (p === '/') p = '/index.html';
    const file = normalize(join(root, p));
    if (!file.startsWith(root)) throw new Error('traversal');
    const data = await readFile(file);
    res.writeHead(200, { 'Content-Type': MIME[extname(file)] || 'application/octet-stream' });
    res.end(data);
  } catch { res.writeHead(404); res.end(); }
}).listen(port);
await new Promise((r) => server.on('listening', r));

const browser = await puppeteer.launch({
  executablePath: process.env.CHROME_BIN || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  headless: false,
  args: ['--window-size=900,700', '--enable-unsafe-webgpu'],
});

try {
  const page = await browser.newPage();
  page.on('pageerror', (e) => console.log('  [pageexception]', String(e).slice(0, 300)));
  await page.goto(`http://localhost:${port}/`, { waitUntil: 'load' });
  const out = await page.evaluate(async () => {
    const { initGPU, GPUContext } = await import('/src/gpu.js');
    const { WGSL } = await import('/src/kernels.js');
    const { alignMergeSpatial } = await import('/src/pipeline.js');
    const { device } = await initGPU();
    const gpu = new GPUContext(device);
    gpu.setShaderModule(WGSL);

    const WXT = 384, HXT = 256, WHITE_XT = 4095;
    const XT_BLACK = new Array(36).fill(0).map((_, i) => 180 + 3 * i);
    const XT_CFA = [1,1,2,1,1,0, 2,0,1,0,2,1, 1,1,2,1,1,0, 1,1,0,1,1,2, 0,2,1,2,0,1, 1,1,0,1,1,2];
    const sceneXT = (x, y) => 600 + 900 * x / WXT + 400 * y / HXT
      + 150 * Math.sin(x * 0.35) * Math.cos(y * 0.3)
      + 60 * Math.sin(x * 0.11 + y * 0.07)
      + 25 * (((Math.sin(x * 12.9898 + y * 78.233) * 43758.5453) % 1));
    const mk = (dx = 0, dy = 0) => {
      const data = new Uint16Array(WXT * HXT);
      for (let y = 0; y < HXT; y++) for (let x = 0; x < WXT; x++) {
        data[y * WXT + x] = Math.max(0, Math.min(WHITE_XT - 1, Math.round(XT_BLACK[(y % 6) * 6 + (x % 6)]
          + sceneXT(Math.min(Math.max(x - dx, 0), WXT - 1), Math.min(Math.max(y - dy, 0), HXT - 1)))));
      }
      return { width: WXT, height: HXT, mosaic: 6, data, blackLevel: XT_BLACK, whiteLevel: WHITE_XT,
        cfa: XT_CFA, name: `xt(${dx},${dy})` };
    };
    const ref = mk();
    const { performInspection } = await import('/src/inspect.js');
    const sess = await performInspection(gpu, [ref, mk(12, 12)], { tileSize: 16, searchDistance: 32, refIdx: 0 }, null);
    const texels = sess.frame(1).texels;
    const gw = sess.tileInfo.w, gh = sess.tileInfo.h;
    const gridLines = [];
    for (let ty = 0; ty < gh; ty++) {
      gridLines.push(Array.from({ length: gw }, (_, tx) => `(${texels[(ty * gw + tx) * 2]},${texels[(ty * gw + tx) * 2 + 1]})`).join(' '));
    }
    sess.destroy();
    const r = await alignMergeSpatial(gpu, [ref, mk(12, 12)], { tileSize: 16, searchDistance: 32, noiseReduction: 13 }, null);
    // error map: 32x32 blocks
    const BX = 12, BY = 8;
    const map = [];
    for (let by = 0; by < BY; by++) {
      const row = [];
      for (let bx = 0; bx < BX; bx++) {
        let sum = 0, max = 0, n = 0;
        for (let y = by * (HXT / BY); y < (by + 1) * (HXT / BY); y++) {
          for (let x = bx * (WXT / BX); x < (bx + 1) * (WXT / BX); x++) {
            const d = Math.abs(r.pixels[y * WXT + x] - ref.data[y * WXT + x]);
            sum += d; max = Math.max(max, d); n++;
          }
        }
        row.push(`${(sum / n).toFixed(0)}/${max.toFixed(0)}`);
      }
      map.push(row.join(' '));
    }
    // column profile of mean error
    const colProfile = [];
    for (let x0 = 0; x0 < WXT; x0 += 32) {
      let sum = 0, n = 0;
      for (let y = 0; y < HXT; y++) for (let x = x0; x < Math.min(x0 + 32, WXT); x++) {
        sum += Math.abs(r.pixels[y * WXT + x] - ref.data[y * WXT + x]); n++;
      }
      colProfile.push(`x${x0}-${x0 + 31}: ${(sum / n).toFixed(1)}`);
    }
    const rowProfile = [];
    for (let y0 = 0; y0 < HXT; y0 += 32) {
      let sum = 0, n = 0;
      for (let y = y0; y < Math.min(y0 + 32, HXT); y++) for (let x = 0; x < WXT; x++) {
        sum += Math.abs(r.pixels[y * WXT + x] - ref.data[y * WXT + x]); n++;
      }
      rowProfile.push(`y${y0}-${y0 + 31}: ${(sum / n).toFixed(1)}`);
    }
    return { grid: gridLines.join('\n'), map: map.join('\n'), colProfile: colProfile.join(', '), rowProfile: rowProfile.join(', ') };
  });
  console.log('alignment grid (level-0 px):\n' + out.grid);
  console.log('error map (mean/max per block):\n' + out.map);
  console.log('col profile:', out.colProfile);
  console.log('row profile:', out.rowProfile);
} finally {
  await browser.close();
  server.close();
}
