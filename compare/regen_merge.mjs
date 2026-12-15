// Headless merge harness for compare/make_assets.py `regenerate`.
//
// Decodes a burst of NEFs in headless Chrome (flashraw, same as the app and
// test/tools/lkr_nef_bench.mjs), runs the app's own mergeBurst for each
// requested job (spatial/frequency at several NR values, optionally sr2/lkr2),
// writes DNGs with the app's writeDNG, and downloads them to --out.
//
// Usage:
//   node compare/regen_merge.mjs --dir ~/Downloads \
//     --names DSC_0330.NEF,DSC_0331.NEF,... --ref DSC_0331.NEF \
//     --spec spatial:0,spatial:13,frequency:23 [--also-sr-lkr] \
//     --out <dngDir> [--tile 32] [--search 64]
//
// Spec tokens: `spatial:<nr>`, `frequency:<nr>`, `sr2[:<nr>]`, `lkr2[:<nr>]`.
// Output filenames: regen_<algo>_nr<nr>.dng, regen_sr2x_nr<nr>.dng, regen_lkr2x_nr<nr>.dng.
// Requires Google Chrome at the default macOS path (CHROME_BIN overrides),
// headless by default (CHROME_HEADFUL=1 for foreground).

import { createServer } from 'node:http';
import { readFile, stat } from 'node:fs/promises';
import { createReadStream, readdirSync, rmSync, existsSync } from 'node:fs';
import { extname, join, normalize } from 'node:path';
import { homedir } from 'node:os';
import { fileURLToPath } from 'node:url';
import { launchTestBrowser } from '../test/browser.mjs';

const args = {};
for (let i = 2; i < process.argv.length; i++) {
  const m = process.argv[i].match(/^--([a-zA-Z-]+)(?:=(.*))?$/);
  if (m) args[m[1]] = m[2] ?? process.argv[++i] ?? true;
}
const burstDir = String(args.dir || '~/Downloads').replace(/^~/, homedir());
const names = String(args.names || '').split(',').map((s) => s.trim()).filter(Boolean);
const refName = String(args.ref || names[1] || names[0]);
const outDir = String(args.out || 'regen-dng');
const tileSize = Number(args.tile || 32);
const searchDistance = Number(args.search || 64);
const jobs = String(args.spec || '').split(',').map((s) => s.trim()).filter(Boolean).map((tok) => {
  const [a, nrStr] = tok.split(':');
  const nr = nrStr ? Number(nrStr) : 13;
  if (a === 'sr2') return { algo: 'sr', zoom: 2, nr, file: `regen_sr2x_nr${nr}.dng` };
  if (a === 'lkr2') return { algo: 'lkr', zoom: 2, nr, file: `regen_lkr2x_nr${nr}.dng` };
  // orchestrator plan names: spatial->fast, frequency->hq (filenames keep spec names)
  const algo = a === 'spatial' ? 'fast' : a === 'frequency' ? 'hq' : a;
  return { algo, zoom: 1, nr, file: `regen_${a}_nr${nr}.dng` };
});
if (!names.length || !jobs.length) {
  console.error('usage: regen_merge.mjs --dir DIR --names a.NEF,b.NEF --ref a.NEF --spec spatial:0,... --out DIR');
  process.exit(2);
}

const root = fileURLToPath(new URL('..', import.meta.url));
const port = 8137;
const MIME = {
  '.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8', '.wasm': 'application/wasm',
  '.json': 'application/json; charset=utf-8',
};
const server = createServer(async (req, res) => {
  try {
    let p = decodeURIComponent(new URL(req.url, 'http://x').pathname);
    if (p.startsWith('/nef/')) {
      const file = join(burstDir, normalize(p.slice(5)).replace(/^(\.\.[/\\])+/, ''));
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
    res.writeHead(404);
    res.end(String(e));
  }
}).listen(port);
await new Promise((r) => server.on('listening', r));

const browser = await launchTestBrowser({ windowSize: [900, 700], protocolTimeout: 25 * 60 * 1000 });
const failures = [];
try {
  const page = await browser.newPage();
  page.on('console', (m) => console.log('  [page]', m.text()));
  page.on('pageerror', (e) => console.log('  [pageexception]', String(e).slice(0, 500)));

  // Route blob downloads into --out and wait per job (e2e.inspector pattern).
  const browserCDP = await page.target().createCDPSession();
  await browserCDP.send('Browser.setDownloadBehavior', {
    behavior: 'allow', downloadPath: join(outDir), eventsEnabled: true,
  });
  const waitForDownload = (file, timeoutMs = 25 * 60 * 1000) => new Promise((resolve, reject) => {
    const timer = setTimeout(() => { cleanup(); reject(new Error(`download ${file} timed out`)); }, timeoutMs);
    const cleanup = () => { clearTimeout(timer); browserCDP.off('Browser.downloadProgress', onProgress); };
    const onProgress = (ev) => {
      if (ev.state === 'completed' && ev.totalBytes > 0) { cleanup(); resolve(ev); }
      if (ev.state === 'canceled') { cleanup(); reject(new Error('download canceled')); }
    };
    browserCDP.on('Browser.downloadProgress', onProgress);
  });

  await page.goto(`http://localhost:${port}/`, { waitUntil: 'load' });

  // Decode the burst once; reference frame first (merge order, as in main.js).
  const setup = await page.evaluate(async ({ names, refName }) => {
    const { initGPU, GPUContext } = await import('/src/gpu.js');
    const { WGSL } = await import('/src/kernels.js');
    const { decodeRaw } = await import('/src/raw.js');
    const { adapter, device } = await initGPU();
    const gpu = new GPUContext(device);
    gpu.setShaderModule(WGSL);
    const info = await gpu.module.getCompilationInfo();
    const errors = info.messages.filter((m) => m.type === 'error').map((m) => m.message);
    if (errors.length) return { stage: 'wgsl-compile', errors };
    const decoded = [];
    for (const name of names) {
      const t0 = performance.now();
      const buf = await fetch(`/nef/${encodeURIComponent(name)}`).then((r) => r.arrayBuffer());
      const f = await decodeRaw(buf, name);
      decoded.push(f);
      console.log(`decoded ${name} ${f.width}x${f.height} in ${((performance.now() - t0) / 1000).toFixed(1)}s`);
    }
    const refIdx = decoded.findIndex((f) => f.name === refName);
    const frames = refIdx > 0
      ? [decoded[refIdx], ...decoded.filter((_, i) => i !== refIdx)]
      : decoded;
    window.__regen = { gpu, frames };
    return { stage: 'done', adapter: `${adapter.info?.vendor || '?'} ${adapter.info?.architecture || ''}`,
      dims: `${frames[0].width}x${frames[0].height}`, ref: frames[0].name, count: frames.length };
  }, { names, refName });
  if (setup.stage !== 'done') throw new Error(`setup failed: ${JSON.stringify(setup.errors || setup)}`);
  console.log(`setup: ${setup.count} frames ${setup.dims}, reference ${setup.ref} (${setup.adapter})`);

  for (const job of jobs) {
    const target = join(outDir, job.file);
    if (existsSync(target)) rmSync(target);
    console.log(`job ${job.file}: merge ${job.algo} nr=${job.nr} zoom=${job.zoom} ...`);
    const t0 = Date.now();
    const res = await page.evaluate(async ({ algo, zoom, nr, file, tileSize, searchDistance }) => {
      const { planForAlgorithm, mergeBurst } = await import('/src/burst/orchestrator.js');
      const { writeDNG } = await import('/src/dng_writer.js');
      const { gpu, frames } = window.__regen;
      const plan = planForAlgorithm(algo, zoom);
      const result = await mergeBurst(gpu, frames, plan, {
        tileSize, searchDistance, noiseReduction: nr, zoom, dctPrior: false,
      }, (p) => console.log(`  ${p.stage} ${p.frame}/${p.total}`));
      // DNG metadata exactly as src/main.js builds the payload (linear vs mosaic).
      const refMeta = frames[0];
      const isLinear = (result.plan?.output ?? plan.output) === 'linearRGB';
      const srBlack3 = isLinear
        ? (() => {
            const sum = [0, 0, 0], cnt = [0, 0, 0];
            const m = refMeta.mosaic ?? 2;
            const cfa = Array.isArray(refMeta.cfa) && refMeta.cfa.length === m * m ? refMeta.cfa : [0, 1, 1, 2];
            for (let i = 0; i < cfa.length; i++) {
              const c = Math.min(2, Math.max(0, cfa[i] | 0));
              sum[c] += refMeta.blackLevel[i]; cnt[c] += 1;
            }
            return sum.map((s, c) => s / Math.max(1, cnt[c]));
          })()
        : null;
      const n = frames.length;
      const exposureTimes = frames.map((f) => f.exif?.exposureTime).filter((t) => Number.isFinite(t) && t > 0);
      const exif = {
        exposureTime: exposureTimes.length === n ? exposureTimes.reduce((a, b) => a + b, 0) : null,
        iso: Number.isFinite(refMeta.exif?.iso) && refMeta.exif.iso > 0 ? refMeta.exif.iso / n : null,
        fNumber: refMeta.exif?.fNumber ?? null,
        focalLength: refMeta.exif?.focalLength ?? null,
        captureTime: refMeta.exif?.captureTime ?? null,
      };
      const dngBytes = await writeDNG(result.pixels, {
        width: result.width, height: result.height,
        blackLevel: isLinear ? srBlack3 : refMeta.blackLevel,
        linear: isLinear, whiteLevel: refMeta.whiteLevel, cfa: refMeta.cfa,
        colorMatrix: refMeta.colorMatrix, whiteBalance: refMeta.whiteBalance,
        whiteBalanceApplied: refMeta.whiteBalanceApplied, orientation: refMeta.orientation,
        make: refMeta.make, model: refMeta.model, exif,
      }, { compression: isLinear ? 'ljpeg' : 'none' });
      const blob = new Blob([dngBytes], { type: 'image/x-adobe-dng' });
      const a = document.createElement('a');
      a.href = URL.createObjectURL(blob);
      a.download = file;
      a.click();
      return { width: result.width, height: result.height, ms: result.timings?.totalMs ?? null, bytes: dngBytes.length };
    }, { ...job, tileSize, searchDistance });
    await waitForDownload(job.file);
    const st = await stat(target);
    console.log(`  ${job.file}: ${res.width}x${res.height}, ${(st.size / 1e6).toFixed(1)} MB, ${((Date.now() - t0) / 1000).toFixed(1)}s wall`);
  }
  console.log('regen merges done:', readdirSync(outDir).join(', '));
} catch (e) {
  failures.push(String(e));
  console.error('FAILED:', e);
} finally {
  await browser.close();
  server.close();
}
process.exit(failures.length ? 1 : 0);
