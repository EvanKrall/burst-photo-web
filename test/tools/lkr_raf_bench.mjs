// Real-RAF end-to-end check for the LK-Reloaded merge on Fujifilm X-Trans
// bursts — decode (flashraw worker pool, same as the app), optional crop,
// alignMergeLkr, linear-DNG write (the app's payload path) and a developed
// PNG preview (the app's flashraw develop chain) for eyeballing.
//
// Usage:
//   node test/tools/lkr_raf_bench.mjs --dir '~/Downloads/Fuji RAWs/ISO500' \
//     --first 3940 --count 4 --crop 1536x1024 [--zoom 1|2] [--prior] \
//     [--out /tmp/lkr-xtrans]
//
// Requires: Google Chrome at the default macOS path (override via CHROME_BIN),
// headed (headless hides navigator.gpu).

import { createServer } from 'node:http';
import { readFile, stat, mkdir, writeFile } from 'node:fs/promises';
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
const dir = (args.dir || '~/Downloads/Fuji RAWs/ISO500').replace(/^~/, homedir());
const first = Number(args.first ?? 3940);
const count = Number(args.count ?? 4);
const zoom = Number(args.zoom ?? 1);
const prior = args.prior === true || args.prior === 'true';
const crop = args.crop ? args.crop.split('x').map(Number) : [1536, 1024];
const outDir = args.out || '/tmp/lkr-xtrans';

const names = Array.from({ length: count }, (_, i) => `DSCF${first + i}.RAF`);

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
      // stream an absolute-path RAW file (bench only; the app reads File objects)
      const file = join(dir, normalize(p.slice(5)).replace(/^(\.\.[/\\])+/, ''));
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

let failures = 0;
const check = (label, ok, detail = '') => {
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${label}${detail ? ` — ${detail}` : ''}`);
  if (!ok) failures++;
};

try {
  const page = await browser.newPage();
  page.on('console', (m) => { const t = m.text(); if (!t.startsWith('    ')) console.log('  [page]', t); });
  page.on('pageerror', (e) => console.log('  [pageexception]', String(e).slice(0, 300)));
  await page.goto(`http://localhost:${port}/`, { waitUntil: 'load' });

  const out = await page.evaluate(async ({ names, zoom, prior, crop }) => {
    const { initGPU, GPUContext } = await import('/src/gpu.js');
    const { WGSL } = await import('/src/kernels.js');
    const { alignMergeLkr } = await import('/src/merge_lkreloaded.js');
    const { decodeRaw, cropBayerFrame, developBayer } = await import('/src/raw.js');
    const { writeDNG } = await import('/src/dng_writer.js');

    const { adapter, device } = await initGPU();
    const gpu = new GPUContext(device);
    gpu.setShaderModule(WGSL);
    const info = await gpu.module.getCompilationInfo();
    const errors = info.messages.filter((m) => m.type === 'error').map((m) => `${m.message} (L${m.lineNum})`);
    if (errors.length) return { stage: 'wgsl-compile', errors };

    // ---- decode the burst (flashraw worker pool, as the app does) -------
    const frames = [];
    for (const name of names) {
      const t0 = performance.now();
      const buf = await fetch(`/nef/${name}`).then((r) => r.arrayBuffer());
      const f = await decodeRaw(buf, name);
      frames.push(f);
      console.log(`    decoded ${name} ${f.width}x${f.height} mosaic=${f.mosaic} ` +
        `cfa[0..5]=${f.cfa.slice(0, 6).join('')} black[0]=${f.blackLevel[0]} white=${f.whiteLevel} ` +
        `in ${((performance.now() - t0) / 1000).toFixed(1)}s`);
    }
    const ref = frames[0];
    const M = ref.mosaic ?? 2;

    if (crop) {
      const W = ref.width, H = ref.height;
      const cw = Math.min(crop[0], W), ch = Math.min(crop[1], H);
      const rect = { x0: Math.round((W - cw) / 2), y0: Math.round((H - ch) / 2), x1: Math.round((W + cw) / 2), y1: Math.round((H + ch) / 2) };
      for (let i = 0; i < frames.length; i++) frames[i] = cropBayerFrame(frames[i], rect, { minSize: 64 });
      console.log(`    cropped to ${frames[0].width}x${frames[0].height} at (${rect.x0},${rect.y0})`);
    }

    // per-channel mean black pedestal (the app's srBlack3, generalized)
    const sum = [0, 0, 0], cnt = [0, 0, 0];
    for (let i = 0; i < ref.cfa.length; i++) { const c = Math.min(2, Math.max(0, ref.cfa[i] | 0)); sum[c] += ref.blackLevel[i]; cnt[c] += 1; }
    const black3 = sum.map((s, c) => s / Math.max(1, cnt[c]));

    const t0 = performance.now();
    const res = await alignMergeLkr(gpu, frames, {
      tileSize: 16, searchDistance: 32, zoom, noiseReduction: 13, dctPrior: prior,
    }, (p) => {
      if (p.stage === 'lkr' && p.frame % 8 === 0) console.log(`    tile ${p.frame}/${p.total}`);
    });
    const wallMs = performance.now() - t0;

    let nonFinite = 0, minV = Infinity, maxV = -Infinity;
    for (const v of res.pixels) {
      if (!Number.isFinite(v)) nonFinite++;
      else { minV = Math.min(minV, v); maxV = Math.max(maxV, v); }
    }
    const motionSummary = res.motions.map((m) => `(${m.tx.toFixed(2)},${m.ty.toFixed(2)})`).join(' ');

    // linear DNG exactly like the app's payload path
    const dng = await writeDNG(res.pixels, {
      width: res.width, height: res.height,
      blackLevel: black3, linear: true, whiteLevel: ref.whiteLevel,
      cfa: ref.cfa, colorMatrix: ref.colorMatrix,
      whiteBalance: ref.whiteBalance, whiteBalanceApplied: ref.whiteBalanceApplied,
      orientation: ref.orientation, make: ref.make, model: ref.model,
      exif: {},
    });

    // developed preview through the app's flashraw chain (linear → no demosaic needed)
    const prev = await developBayer(dng, { demosaic: 'auto' });
    const cnv = document.createElement('canvas');
    cnv.width = prev.width; cnv.height = prev.height;
    const ctx = cnv.getContext('2d');
    const imgData = ctx.createImageData(prev.width, prev.height);
    imgData.data.set(prev.rgba.subarray(0, prev.width * prev.height * 4));
    ctx.putImageData(imgData, 0, 0);
    const png = cnv.toDataURL('image/png').split(',')[1];

    return {
      stage: 'done',
      adapter: `${adapter.info?.vendor || '?'} ${adapter.info?.architecture || ''}`,
      mosaic: M, dims: `${frames[0].width}x${frames[0].height}`,
      outDims: `${res.width}x${res.height}`, zoom: res.zoom,
      noise: res.noise, wallMs: Math.round(wallMs),
      nonFinite, minV: +minV.toFixed(1), maxV: +maxV.toFixed(1),
      motionSummary, black3,
      dngMB: +(dng.length / 1e6).toFixed(1),
      dngB64: u8ToB64(new Uint8Array(dng)),
      png,
    };
  }, { names, zoom, prior, crop });

  if (out.stage === 'wgsl-compile') {
    console.log('WGSL COMPILE ERRORS:');
    for (const e of out.errors) console.log('  ' + e);
    failures++;
  } else {
    check(`decoded ${names.length} X-Trans frames (mosaic ${out.mosaic})`, out.mosaic === 6);
    check('merge produced finite output', out.nonFinite === 0,
      `range ${out.minV}..${out.maxV}, dims ${out.outDims} (zoom ${out.zoom}), wall ${(out.wallMs / 1000).toFixed(1)}s`);
    check('solver motion field is small and consistent (static-camera burst, |t| < 2 px)',
      out.motionSummary && [...out.motionSummary.matchAll(/\((-?\d+\.\d+),(-?\d+\.\d+)\)/g)].every((m) => Math.hypot(+m[1], +m[2]) < 2),
      out.motionSummary?.slice(0, 120));
    check('linear DNG written', out.dngMB > 0, `${out.dngMB} MB`);
    await mkdir(outDir, { recursive: true });
    const bytes = Buffer.from(out.dngB64, 'base64');
    const dngPath = join(outDir, `lkr_xtrans_${zoom}x.dng`);
    await writeFile(dngPath, bytes);
    console.log(`DNG → ${dngPath}`);
    if (out.png) {
      const pngPath = join(outDir, `lkr_xtrans_${zoom}x_preview.png`);
      await writeFile(pngPath, Buffer.from(out.png, 'base64'));
      console.log(`preview → ${pngPath}`);
    }
    console.log('noise:', JSON.stringify(out.noise));
    console.log('black3:', JSON.stringify(out.black3));
  }
} finally {
  await browser.close();
  server.close();
}
console.log(failures === 0 ? '\nRAF BENCH PASSED' : `\n${failures} CHECK(S) FAILED`);
process.exit(failures === 0 ? 0 : 1);

// chunked base64 (String.fromCharCode(...big) blows the call stack)
function u8ToB64(u8) {
  let s = '';
  const CH = 0x8000;
  for (let i = 0; i < u8.length; i += CH) {
    s += String.fromCharCode.apply(null, u8.subarray(i, i + CH));
  }
  return btoa(s);
}
