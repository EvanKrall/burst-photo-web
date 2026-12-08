// AF-area detection check: run src/af_area.js detectAfAreaRoi (bundled WASM
// exiftool, in-browser) over a set of RAW files and print the boxes. Use to
// verify a new maker's tags/coordinates before trusting them in the app.
//
// Usage: node test/tools/af_check.mjs --dir <folder> <file1> [file2...]
//        node test/tools/af_check.mjs --dir <folder> --prefix DSCF39 --first 72 --count 12 --ext RAF
// Requires: Google Chrome (headed; override via CHROME_BIN).

import { createServer } from 'node:http';
import { readFile, stat } from 'node:fs/promises';
import { createReadStream } from 'node:fs';
import { extname, join, normalize } from 'node:path';
import { homedir } from 'node:os';
import { fileURLToPath } from 'node:url';
import puppeteer from 'puppeteer-core';

const args = {};
const files = [];
for (let i = 2; i < process.argv.length; i++) {
  const m = process.argv[i].match(/^--([a-zA-Z]+)(?:=(.*))?$/);
  if (!m) { files.push(process.argv[i]); continue; }
  args[m[1]] = m[2] ?? (process.argv[i + 1] && !process.argv[i + 1].startsWith('--') ? process.argv[++i] : true);
}
const nefDir = (args.dir || '~/Downloads').replace(/^~/, homedir());
if (args.prefix) {
  const first = Number(args.first ?? 0), count = Number(args.count ?? 1), ext = args.ext || 'NEF';
  for (let k = 0; k < count; k++) files.push(`${args.prefix}${String(first + k).padStart(2, '0')}.${ext}`);
}
if (!files.length) { console.error('usage: af_check.mjs --dir <folder> <file...>'); process.exit(2); }

const root = fileURLToPath(new URL('../..', import.meta.url));
const port = 8133;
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
    res.writeHead(200, { 'Content-Type': MIME[extname(file)] || 'application/octet-stream' });
    res.end(data);
  } catch (e) {
    if (!res.headersSent) res.writeHead(404);
    res.end(String(e));
  }
}).listen(port);
await new Promise((r) => server.on('listening', r));

const browser = await puppeteer.launch({
  executablePath: chromePath, headless: false,
  args: ['--window-size=900,700', '--enable-unsafe-webgpu'],
});
try {
  const page = await browser.newPage();
  page.on('pageerror', (e) => console.log('  [pageexception]', String(e).slice(0, 300)));
  await page.goto(`http://localhost:${port}/`, { waitUntil: 'load' });
  const out = await page.evaluate(async (names) => {
    const { detectAfAreaRoi } = await import('/src/af_area.js');
    const results = [];
    for (const name of names) {
      const buf = await fetch(`/nef/${name}`).then((r) => r.arrayBuffer());
      const roi = await detectAfAreaRoi(name, new Blob([buf]));
      results.push({ name, roi });
    }
    return results;
  }, files);
  for (const r of out) {
    console.log(r.roi
      ? `${r.name}: x ${r.roi.x0.toFixed(3)}–${r.roi.x1.toFixed(3)}, y ${r.roi.y0.toFixed(3)}–${r.roi.y1.toFixed(3)}`
      : `${r.name}: (no AF roi)`);
  }
} finally {
  await browser.close();
  server.close();
}
