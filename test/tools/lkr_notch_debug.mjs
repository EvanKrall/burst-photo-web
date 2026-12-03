// Step-by-step diagnostic for the lk_notch_* kernels: builds the notch
// scratch, dispatches each stage separately with readbacks in between, and
// prints plane statistics so the broken stage is visible directly.
//
// Usage: node test/tools/lkr_notch_debug.mjs

import { createServer } from 'node:http';
import { readFile } from 'node:fs/promises';
import { extname, join, normalize } from 'node:path';
import { fileURLToPath } from 'node:url';
import puppeteer from 'puppeteer-core';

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
    const { initGPU, GPUContext } = await import('/src/gpu.js');
    const { WGSL } = await import('/src/kernels.js');
    const { makeNotchScratch, notchPlane, notchParams, hotParams } = await import('/src/merge_lkreloaded.js');

    const { adapter, device } = await initGPU();
    const gpu = new GPUContext(device);
    gpu.setShaderModule(WGSL);
    const info = await gpu.module.getCompilationInfo();
    const errors = info.messages.filter((m) => m.type === 'error').map((m) => m.message);
    if (errors.length) return { stage: 'wgsl-compile', errors };

    const stats = (a) => {
      let mn = Infinity, mx = -Infinity, sum = 0;
      for (const v of a) { mn = Math.min(mn, v); mx = Math.max(mx, v); sum += Math.abs(v); }
      return `min=${mn} max=${mx} mean|.|=${(sum / a.length).toFixed(6)}`;
    };
    const HN = 16, HW = HN * HN;
    const nsc = makeNotchScratch(gpu, HN, 2);
    const add = (entry, res, gx, gy = 1, gz = 1) => gpu.dispatch(entry, res, [gx, gy, gz]);
    const np = (o) => ({ buffer: notchParams({ hw: HW, w: HN, h: HN, period: 1, ...o }) });

    // test plane: smooth + (-1)^x zipper
    const src = new Float32Array(HW);
    for (let y = 0; y < HN; y++)
      for (let x = 0; x < HN; x++)
        src[y * HN + x] = 0.3 + 0.1 * Math.sin(x * 0.11) * Math.cos(y * 0.07) + ((x & 1) ? 0.02 : -0.02);

    // build carriers first (real modes 0..2 + site modes), then verify c1[0]
    nsc.build({ add });
    const c0 = new Float32Array(await gpu.readBack(nsc.c1[0].buf, HW * 4));

    // stage-by-stage mode 0: mod → box H → box V → sub, readback between
    const buf = gpu.storageFromData('lkr-ndbg', src);
    add('lk_notch_mod', [{ buffer: buf }, { buffer: nsc.c1[0].buf }, { buffer: nsc.c1[0].buf },
      { buffer: nsc.t0.buf }, { buffer: nsc.t1.buf }, np({ complex: 0, sr: 1, sq: 0 })], Math.ceil(HW / 256), 1, 1);
    const t0a = new Float32Array(await gpu.readBack(nsc.t0.buf, HW * 4));
    add('lk_notch_box', [{ buffer: nsc.t0.buf }, { buffer: nsc.t2.buf }, np({ axis: 0 })], HN / 16, HN / 16, 1);
    const t2a = new Float32Array(await gpu.readBack(nsc.t2.buf, HW * 4));
    add('lk_notch_box', [{ buffer: nsc.t2.buf }, { buffer: nsc.t0.buf }, np({ axis: 1 })], HN / 16, HN / 16, 1);
    const t0b = new Float32Array(await gpu.readBack(nsc.t0.buf, HW * 4));
    add('lk_notch_sub', [{ buffer: buf }, { buffer: nsc.t0.buf }, { buffer: nsc.t1.buf },
      { buffer: nsc.c1[0].buf }, { buffer: nsc.c1[0].buf }, np({ complex: 0 })], Math.ceil(HW / 256), 1, 1);
    const got = new Float32Array(await gpu.readBack(buf, HW * 4));

    const want = src.slice();
    // CPU single-mode reference: m = P·sg; box; P -= boxed·sg (mode 0 = (-1)^x)
    {
      const sg = (x) => ((x & 1) ? -1 : 1);
      const refl = (i, n) => (i < 0 ? -i : (i >= n ? 2 * n - 2 - i : i));
      const k = [1 / 16, 4 / 16, 6 / 16, 4 / 16, 1 / 16];
      const m = new Float32Array(HW), t = new Float32Array(HW);
      for (let i = 0; i < HW; i++) m[i] = want[i] * sg(i % HN);
      for (let y = 0; y < HN; y++) for (let x = 0; x < HN; x++) {
        let s = 0;
        for (let d = -2; d <= 2; d++) s += k[d + 2] * m[y * HN + refl(x + d, HN)];
        t[y * HN + x] = s;
      }
      for (let y = 0; y < HN; y++) for (let x = 0; x < HN; x++) {
        let s = 0;
        for (let d = -2; d <= 2; d++) s += k[d + 2] * t[refl(y + d, HN) * HN + x];
        want[y * HN + x] -= s * sg(x);
      }
    }
    let maxD = 0, meanD = 0;
    for (let i = 0; i < HW; i++) { const d = Math.abs(got[i] - want[i]); maxD = Math.max(maxD, d); meanD += d; }

    // ---- replicate the T12 shape: 64x64, full notchPlane(period 1), CPU want,
    // with per-mode GPU snapshots to find which mode diverges ----
    const N = 64, NW = N * N;
    const nsc2 = makeNotchScratch(gpu, N, 2);
    const src2 = new Float32Array(NW);
    for (let y = 0; y < N; y++)
      for (let x = 0; x < N; x++) {
        const i = y * N + x;
        src2[i] = 0.3 + 0.1 * Math.sin(x * 0.11 + 1) * Math.cos(y * 0.07)
          + ((x & 1) ? 0.02 : -0.02)
          + (((x + y) & 1) ? 0.013 : -0.013);
      }
    const buf2 = gpu.storageFromData('lkr-ndbg2', src2);
    nsc2.build({ add });
    const snapshots = [];
    const sgOf = (m, x, y) => (m === 1 ? ((y & 1) ? -1 : 1) : m === 2 ? (((x + y) & 1) ? -1 : 1) : ((x & 1) ? -1 : 1));
    const refl = (i, n) => (i < 0 ? -i : (i >= n ? 2 * n - 2 - i : i));
    const kk = [1 / 16, 4 / 16, 6 / 16, 4 / 16, 1 / 16];
    for (let m = 0; m < 3; m++) {
      add('lk_notch_mod', [{ buffer: buf2 }, { buffer: nsc2.c1[m].buf }, { buffer: nsc2.c1[m].buf },
        { buffer: nsc2.t0.buf }, { buffer: nsc2.t1.buf },
        { buffer: notchParams({ hw: NW, w: N, h: N, period: 1, complex: 0, sr: 1, sq: 0 }) }], Math.ceil(NW / 256), 1, 1);
      add('lk_notch_box', [{ buffer: nsc2.t0.buf }, { buffer: nsc2.t2.buf },
        { buffer: notchParams({ hw: NW, w: N, h: N, period: 1, axis: 0 }) }], N / 16, N / 16, 1);
      add('lk_notch_box', [{ buffer: nsc2.t2.buf }, { buffer: nsc2.t0.buf },
        { buffer: notchParams({ hw: NW, w: N, h: N, period: 1, axis: 1 }) }], N / 16, N / 16, 1);
      add('lk_notch_sub', [{ buffer: buf2 }, { buffer: nsc2.t0.buf }, { buffer: nsc2.t1.buf },
        { buffer: nsc2.c1[m].buf }, { buffer: nsc2.c1[m].buf },
        { buffer: notchParams({ hw: NW, w: N, h: N, period: 1, complex: 0 }) }], Math.ceil(NW / 256), 1, 1);
      snapshots.push([...new Float32Array(await gpu.readBack(buf2, NW * 4)).slice(0, 4)]);
    }
    // CPU per-mode reference states
    const want2 = src2.slice();
    const cpuStates = [];
    {
      const t = new Float32Array(NW);
      for (let m = 0; m < 3; m++) {
        const mm = new Float32Array(NW);
        for (let i = 0; i < NW; i++) mm[i] = want2[i] * sgOf(m, i % N, (i / N) | 0);
        for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
          let s = 0;
          for (let d = -2; d <= 2; d++) s += kk[d + 2] * mm[y * N + refl(x + d, N)];
          t[y * N + x] = s;
        }
        for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
          let s = 0;
          for (let d = -2; d <= 2; d++) s += kk[d + 2] * t[refl(y + d, N) * N + x];
          want2[y * N + x] -= s * sgOf(m, x, y);
        }
        cpuStates.push(want2.slice(0, 4));
      }
    }
    const got2 = new Float32Array(await gpu.readBack(buf2, NW * 4));
    let m2 = 0, x2 = 0;
    for (let i = 0; i < NW; i++) { const d = Math.abs(got2[i] - want2[i]); x2 = Math.max(x2, d); m2 += d; }

    return {
      stage: 'mode0-step',
      c0: stats(c0),
      t0a: stats(t0a), t2a: stats(t2a), t0b: stats(t0b), got: stats(got),
      gotHead: [...got.slice(0, 6)], wantHead: [...want.slice(0, 6)],
      meanD: meanD / HW, maxD,
      seq: { snapshots, cpuStates, gpuFinal: [...got2.slice(0, 4)], wantFinal: [...want2.slice(0, 4)], meanD2: m2 / NW, maxD2: x2 },
    };
  });

  console.log(JSON.stringify(out, null, 1));
} finally {
  await browser.close();
  server.close();
}
