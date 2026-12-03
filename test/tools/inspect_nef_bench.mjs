// Inspection-align benchmark — the performInspection pass ("Inspect
// alignment first") on a real NEF burst: per-frame align time (prepare +
// pyramid search + grid readback).
//
// Usage: node test/tools/inspect_nef_bench.mjs --first 40 --count 20
// Requires: Google Chrome (headed; override via CHROME_BIN).

import { createServer } from 'node:http';
import { readFile, stat } from 'node:fs/promises';
import { createReadStream } from 'node:fs';
import { extname, join, normalize } from 'node:path';
import { homedir } from 'node:os';
import { fileURLToPath } from 'node:url';
import puppeteer from 'puppeteer-core';

const args = {};
for (let i = 2; i < process.argv.length; i++) {
  const m = process.argv[i].match(/^--([a-zA-Z]+)(?:=(.*))?$/);
  if (m) args[m[1]] = m[2] ?? process.argv[++i] ?? true;
}
const nefDir = (args.dir || '~/Downloads').replace(/^~/, homedir());
const first = Number(args.first ?? 40);
const count = Number(args.count ?? 20);
const names = Array.from({ length: count }, (_, i) => `DSC_45${String(first + i).padStart(2, '0')}.NEF`);

const root = fileURLToPath(new URL('../..', import.meta.url));
const port = 8131;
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
  page.on('pageerror', (e) => console.log('  [pageexception]', String(e).slice(0, 300)));
  await page.goto(`http://localhost:${port}/`, { waitUntil: 'load' });

  const out = await page.evaluate(async ({ names }) => {
    const { initGPU, GPUContext } = await import('/src/gpu.js');
    const { WGSL } = await import('/src/kernels.js');
    const { performInspection } = await import('/src/inspect.js');
    const { decodeRaw } = await import('/src/raw.js');

    const { adapter, device } = await initGPU();
    const gpu = new GPUContext(device);
    gpu.setShaderModule(WGSL);
    const info = await gpu.module.getCompilationInfo();
    const errors = info.messages.filter((m) => m.type === 'error').map((m) => m.message);
    if (errors.length) return { stage: 'wgsl-compile', errors };

    const frames = [];
    for (const name of names) {
      const buf = await fetch(`/nef/${name}`).then((r) => r.arrayBuffer());
      frames.push(await decodeRaw(buf, name));
      console.log(`    decoded ${name}`);
    }

    const perFrame = [];
    const session = await performInspection(gpu, frames, { tileSize: 16, searchDistance: 32, refIdx: 0 },
      (p) => { if (p.stage === 'align' && p.ms !== undefined) perFrame.push(+p.ms.toFixed(0)); });
    const med = (a) => [...a].sort((x, y) => x - y)[a.length >> 1] ?? 0;
    // grid dims + a tile-sanity stat so a broken align doesn't pass silently
    const f0 = session.frame(session.comparisonFrames()[0].idx);
    let gridMaxAbs = -1;
    if (f0) { for (const v of f0.texels) { const a = Math.abs(v); if (a > gridMaxAbs) gridMaxAbs = a; } }
    return {
      stage: 'done', adapter: `${adapter.info?.vendor || '?'} ${adapter.info?.architecture || ''}`,
      totalMs: +session.timings.totalMs.toFixed(0),
      medFrameMs: med(session.timings.perFrameMs),
      perFrameTail: session.timings.perFrameMs.slice(-4).map((v) => +v.toFixed(0)),
      gridW: session.tileInfo.w, gridH: session.tileInfo.h,
      gridMaxAbs,
    };
  }, { names });

  if (out.stage === 'wgsl-compile') {
    console.log('WGSL COMPILE ERRORS:');
    for (const e of out.errors) console.log('  ' + e);
  } else {
    console.log(`\nadapter: ${out.adapter}`);
    console.log(`performInspection: ${names.length} frames — total ${(out.totalMs / 1000).toFixed(1)} s, `
      + `median ${out.medFrameMs} ms/frame, tail ${out.perFrameTail.join(', ')} ms`);
    console.log(`grid ${out.gridW}×${out.gridH}, max |texel| (frame 1) = ${out.gridMaxAbs}`);
  }
} finally {
  await browser.close();
  server.close();
}
