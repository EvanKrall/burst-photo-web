// Diagnostic: run a REAL raw burst (NEF/DNG/…) through the actual UI — file input →
// decode → alignment inspection → auto-merge with the super-resolution algorithm at the
// requested zoom and noise reduction → Download DNG — and copy the result to a known path.
// Nothing is mocked: this is exactly the path a user takes in the browser.
//
// Usage: node test/diag.sr.nefburst.mjs <input dir | glob> <zoom 1|2|3> <NR 0..23> <out.dng> [maxFrames]
//   e.g. node test/diag.sr.nefburst.mjs "~/Downloads/untitled folder" 2 0 /tmp/nr0_2x.dng
// Requires: Google Chrome at the default macOS path (override via CHROME_BIN).

import { createServer } from 'node:http';
import { copyFileSync, mkdtempSync, readdirSync, statSync } from 'node:fs';
import { readFile } from 'node:fs/promises';
import { extname, join, normalize, resolve } from 'node:path';
import { tmpdir, homedir } from 'node:os';
import { fileURLToPath } from 'node:url';
import { launchTestBrowser } from './browser.mjs';

const [inArg, zoomArg, nrArg, outArg, maxArg] = process.argv.slice(2);
if (!inArg || !zoomArg || !nrArg || !outArg) {
  console.error('usage: node test/diag.sr.nefburst.mjs <input dir|glob> <zoom 1|2|3> <NR 0..23> <out.dng> [maxFrames]');
  process.exit(2);
}
const zoom = Number(zoomArg), nr = Number(nrArg);
const inPath = resolve(inArg.replace(/^~(?=$|\/)/, homedir()));
let files = statSync(inPath).isDirectory()
  ? readdirSync(inPath).filter((f) => /\.(dng|nef|nrw|arw|cr2|cr3|raf|rw2|orf|pef|iiq)$/i.test(f)).sort().map((f) => join(inPath, f))
  : [inPath];
if (maxArg) files = files.slice(0, Number(maxArg));
console.log(`burst: ${files.length} frames, zoom ${zoom}×, NR ${nr} → ${outArg}`);

const root = fileURLToPath(new URL('..', import.meta.url));
const port = 8125;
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

const browser = await launchTestBrowser({ windowSize: [1280, 900] });
const downloadDir = mkdtempSync(join(tmpdir(), 'bpw-nefburst-download-'));
const cdp = await browser.target().createCDPSession();
await cdp.send('Browser.setDownloadBehavior', { behavior: 'allow', downloadPath: downloadDir, eventsEnabled: true });
const waitForDownload = (timeoutMs) => new Promise((resolve, reject) => {
  const cleanup = () => { clearTimeout(timer); cdp.off('Browser.downloadProgress', onProgress); };
  const onProgress = (e) => {
    if (e.state === 'completed') { cleanup(); resolve(readdirSync(downloadDir)); }
    else if (e.state === 'canceled') { cleanup(); reject(new Error('download was canceled')); }
  };
  const timer = setTimeout(() => { cleanup(); reject(new Error(`download did not complete within ${timeoutMs} ms`)); }, timeoutMs);
  cdp.on('Browser.downloadProgress', onProgress);
});

const pageErrors = [];
let exitCode = 1;
let page;
try {
  page = await browser.newPage();
  page.on('pageerror', (e) => pageErrors.push(String(e).slice(0, 300)));
  await page.setViewport({ width: 1280, height: 900 });
  await page.goto(`http://localhost:${port}/`, { waitUntil: 'load' });
  // settings BEFORE the burst is loaded: the auto-merge (inspect-first off) reads the
  // selects when the alignment finishes; no auto-download — the DNG is fetched explicitly
  await page.evaluate((z, n) => {
    localStorage.removeItem('burst-photo-web-settings-v1');
    document.getElementById('autoDownload').checked = false;
    document.getElementById('inspectFirst').checked = false;
    const algo = document.getElementById('mergeAlgorithm');
    if (z === 3) {
      // no sr3 preset in the main menu: the Custom combo is the sr3 preset
      // (SR-LK aligner + Wronski R̂ trust + Wronski gather at 3×)
      algo.value = 'custom';
      document.getElementById('planAlign').value = 'pyramid+srLK';
      document.getElementById('planTrust').value = 'srRhat';
      document.getElementById('planMerge').value = 'sr-gather';
      document.getElementById('planZoom').value = '3';
    } else {
      algo.value = `sr${z}`;
    }
    const nrSel = document.getElementById('noiseReduction');
    nrSel.value = String(n);
  }, zoom, nr);
  const t0 = Date.now();
  const input = await page.$('#fileInput');
  await input.uploadFile(...files);   // dispatches the change event itself
  console.log(`loaded ${files.length} files into the page; waiting for alignment + auto-merge…`);
  await page.waitForFunction(() => {
    const b = document.getElementById('inspMergedMode');
    return b && !b.hidden && b.classList.contains('active') && document.getElementById('actionBtn')?.textContent === 'Download DNG';
  }, { timeout: 20 * 60 * 1000 });
  const elapsed = ((Date.now() - t0) / 1000).toFixed(1);
  const info = await page.evaluate(() => {
    const text = document.getElementById('log').textContent;
    const lines = text.split('\n');
    return {
      merge: lines.find((l) => /Merging .* frames \(/.test(l)),
      summary: lines.find((l) => l.includes('SNR ≈')),
      lk: lines.filter((l) => l.includes('LK flow median')),
      ref: (lines.find((l) => /reference/i.test(l) && /DSC|frame/i.test(l)) || '').trim(),
      downloadName: window.__inspector.mergedResult?.downloadName,
      view: window.__inspector.infoText,
    };
  });
  console.log(`merge finished in ${elapsed} s`);
  console.log('  ' + (info.merge || '').trim());
  console.log('  ' + (info.summary || '').trim());
  console.log('  ' + info.lk.map((l) => l.trim()).join('\n  '));
  console.log('  download: ' + info.downloadName);
  const dlPromise = waitForDownload(180000);
  await page.click('#actionBtn');
  const downloaded = await dlPromise;
  const src = join(downloadDir, downloaded[0]);
  copyFileSync(src, outArg);
  console.log(`saved ${outArg} (${(statSync(outArg).size / 1e6).toFixed(1)} MB)`);
  if (pageErrors.length) console.log('page errors:', pageErrors.slice(0, 5).join(' | '));
  exitCode = 0;
} catch (err) {
  console.log('FAILED —', String(err?.stack || err).slice(0, 1500));
  if (pageErrors.length) console.log('page errors:', pageErrors.slice(0, 6).join('\n  '));
  try {
    const tail = await page.evaluate(() => document.getElementById('log').textContent.split('\n').slice(-12).join('\n'));
    console.log('log tail:\n' + tail);
  } catch {}
} finally {
  await browser.close();
  server.close();
}
process.exit(exitCode);
