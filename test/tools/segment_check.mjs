// SlimSAM subject-segmentation check: decode one RAW file in-browser, develop
// it half-size, downscale to 1024px, prompt SlimSAM at a point (fractions),
// and save an overlay PNG (mask tinted red) + print mask stats. Use to eyeball
// segmentation quality/timing before trusting it in the app's reference pick.
//
// Usage: node test/tools/segment_check.mjs --dir <folder> <file> --point 0.555,0.417 [--box x0,y0,x1,y1] [--out png]
// Requires: Google Chrome (WebGPU tried first by the segmenter; WASM fallback).

import { createServer } from 'node:http';
import { readFile, stat, writeFile } from 'node:fs/promises';
import { createReadStream } from 'node:fs';
import { extname, join, normalize } from 'node:path';
import { homedir } from 'node:os';
import { fileURLToPath } from 'node:url';
import puppeteer from 'puppeteer-core';

const args = {};
let file = null;
for (let i = 2; i < process.argv.length; i++) {
  const m = process.argv[i].match(/^--([a-zA-Z]+)(?:=(.*))?$/);
  if (!m) { file = process.argv[i]; continue; }
  args[m[1]] = m[2] ?? (process.argv[i + 1] && !process.argv[i + 1].startsWith('--') ? process.argv[++i] : true);
}
const dir = String(args.dir || '~/Downloads').replace(/^~/, homedir());
if (!file) { console.error('usage: segment_check.mjs --dir <folder> <file> --point x,y [--box x0,y0,x1,y1] [--out png]'); process.exit(2); }
const [cx, cy] = String(args.point || '0.5,0.5').split(',').map(Number);
const box = args.box ? Object.fromEntries(['x0', 'y0', 'x1', 'y1'].map((k, i) => [k, Number(String(args.box).split(',')[i])])) : null;
const outPath = args.out || `/private/var/folders/7l/3wh_362d4ll81k7qvshvkblm0000gn/T/opencode/${file.replace(/\.[^.]+$/, '')}_seg.png`;

const root = fileURLToPath(new URL('../..', import.meta.url));
const port = 8134;
const chromePath = process.env.CHROME_BIN || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const MIME = {
  '.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8', '.wasm': 'application/wasm', '.json': 'application/json; charset=utf-8',
};
const server = createServer(async (req, res) => {
  try {
    let p = decodeURIComponent(new URL(req.url, 'http://x').pathname);
    if (p.startsWith('/nef/')) {
      const f = join(dir, normalize(p.slice(5)).replace(/^(\.\.[/\\])+/, ''));
      const st = await stat(f);
      res.writeHead(200, { 'Content-Type': 'application/octet-stream', 'Content-Length': st.size });
      createReadStream(f).pipe(res);
      return;
    }
    if (p === '/') p = '/index.html';
    const f = normalize(join(root, p));
    if (!f.startsWith(root)) throw new Error('traversal');
    const data = await readFile(f);
    res.writeHead(200, { 'Content-Type': MIME[extname(f)] || 'application/octet-stream' });
    res.end(data);
  } catch (e) {
    if (!res.headersSent) res.writeHead(404);
    res.end(String(e));
  }
}).listen(port);
await new Promise((r) => server.on('listening', r));

const browser = await puppeteer.launch({
  executablePath: chromePath, headless: false,
  args: ['--window-size=1100,800', '--enable-unsafe-webgpu'],
});
try {
  const page = await browser.newPage();
  page.on('console', (msg) => console.log('  [page]', msg.text().slice(0, 200)));
  page.on('pageerror', (e) => console.log('  [pageexception]', String(e).slice(0, 300)));
  await page.goto(`http://localhost:${port}/`, { waitUntil: 'load' });
  const out = await page.evaluate(async ({ file, cx, cy, box }) => {
    const t0 = performance.now();
    const { decodeRaw, developBayer } = await import('/src/raw.js');
    const { downsampleRGBA } = await import('/src/viz.js');
    const { segmentSubject } = await import('/src/segment.js');
    const buf = await fetch(`/nef/${file}`).then((r) => r.arrayBuffer());
    const frame = await decodeRaw(buf, file);
    const dev = await developBayer(frame, { demosaic: 'half-size' });
    const W = 1024, H = Math.round(W * dev.height / dev.width);
    const small = downsampleRGBA(dev.rgba, dev.width, dev.height, W, H);
    const tDev = performance.now();
    const progress = [];
    const seg = await segmentSubject(
      { rgba: small.rgba, width: W, height: H },
      { cx, cy, box },
      { onProgress: (e) => { if (e.status === 'progress' && e.progress != null) progress.push(Math.round(e.progress)); } },
    );
    const tSeg = performance.now();
    if (!seg) return { stage: 'segment-failed', devMs: tDev - t0, segMs: tSeg - tDev, progress };
    // composite overlay: tint mask pixels toward red
    const rgba = new Uint8ClampedArray(small.rgba);
    for (let i = 0; i < seg.width * seg.height; i++) {
      if (seg.mask[i]) {
        const o = i * 4;
        rgba[o] = rgba[o] * 0.45 + 255 * 0.55;
        rgba[o + 1] = rgba[o + 1] * 0.45;
        rgba[o + 2] = rgba[o + 2] * 0.45;
      }
    }
    const cv = new OffscreenCanvas(seg.width, seg.height);
    cv.getContext('2d').putImageData(new ImageData(rgba, seg.width, seg.height), 0, 0);
    const blob = await cv.convertToBlob({ type: 'image/png' });
    const b64 = await new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(String(reader.result).split(',')[1]);
      reader.onerror = () => reject(reader.error);
      reader.readAsDataURL(blob);
    });
    return {
      stage: 'done', devMs: tDev - t0, segMs: tSeg - tDev,
      score: seg.score, coverage: seg.coverage, bbox: seg.bbox, device: seg.device,
      maskW: seg.width, maskH: seg.height, overlayB64: b64, progress,
    };
  }, { file, cx, cy, box });

  if (out.stage === 'done') {
    await writeFile(outPath, Buffer.from(out.overlayB64, 'base64'));
    console.log(`\n${file}: point(${cx},${cy})${box ? ' box prompt' : ''}`);
    console.log(`  decode+develop ${out.devMs.toFixed(0)}ms, segment ${out.segMs.toFixed(0)}ms (device ${out.device})`);
    console.log(`  score=${out.score?.toFixed(3)} coverage=${(out.coverage * 100).toFixed(1)}% bbox=${JSON.stringify(out.bbox)} mask=${out.maskW}x${out.maskH}`);
    if (out.progress?.length) console.log(`  download progress events: ${out.progress.length} (last ${out.progress[out.progress.length - 1]}%)`);
    console.log(`  overlay → ${outPath}`);
  } else {
    console.log('segmentation failed:', out);
  }
} finally {
  await browser.close();
  server.close();
}
