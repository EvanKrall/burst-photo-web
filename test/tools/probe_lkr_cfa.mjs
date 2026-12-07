// Probe: dispatches the REAL lk_resid and lk_load kernels on tiny X-Trans
// problems and reads the results back — verifies the cfa36 uniform table
// (tight packing!), the mosaic-aware lkChanOf, and the 36 per-position
// black/ws tables end to end. Grey synthetic scenes cannot catch a scrambled
// CFA table, so this probe is the color-correctness pin for the kernel side
// (the smoke test's T18 colored-scene check pins the merge level).
//
// Usage: node test/tools/probe_lkr_cfa.mjs
import { createServer } from 'node:http';
import { readFile } from 'node:fs/promises';
import { extname, join } from 'node:path';
import puppeteer from 'puppeteer-core';
const root = '/Users/meatmanek/Dropbox/code/burst-photo-web';
const port = 8137;
const chromePath = process.env.CHROME_BIN ||
  '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const MIME = { '.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8', '.mjs': 'text/javascript; charset=utf-8', '.wasm': 'application/wasm' };
const server = createServer(async (req, res) => {
  let p = decodeURIComponent(new URL(req.url, 'http://x').pathname);
  if (p === '/') p = '/index.html';
  try {
    const data = await readFile(join(root, p));
    res.writeHead(200, { 'Content-Type': MIME[extname(p)] || 'application/octet-stream' });
    res.end(data);
  } catch { res.writeHead(404); res.end(); }
}).listen(port);
await new Promise((r) => server.on('listening', r));
const browser = await puppeteer.launch({ executablePath: chromePath, headless: false, args: ['--window-size=600,400', '--enable-unsafe-webgpu'] });
try {
  const page = await browser.newPage();
  await page.goto(`http://localhost:${port}/`, { waitUntil: 'load' });
  const out = await page.evaluate(async () => {
    const { initGPU, GPUContext, packUniforms } = await import('/src/gpu.js');
    const { WGSL } = await import('/src/kernels.js');
    const { adapter, device } = await initGPU();
    const gpu = new GPUContext(device);
    gpu.setShaderModule(WGSL);
    const info = await gpu.module.getCompilationInfo();
    const errs = info.messages.filter((m) => m.type === 'error').map((m) => `${m.message} L${m.lineNum}`);
    if (errs.length) return { errs };

    const XT_CFA = [1,1,2,1,1,0, 2,0,1,0,2,1, 1,1,2,1,1,0, 1,1,0,1,1,2, 0,2,1,2,0,1, 1,1,0,1,1,2];
    const n = 12, s = 1, K = 1;
    const HW = n * n;

    // z: 3 planar planes, plane c = 100·(c+1) → U(z) at LR (i,j) must be
    // 100·(chan+1) where chan = XT_CFA[(i%6)*6 + (j%6)] (identity motion, s=1)
    const z = new Float32Array(3 * HW);
    for (let c = 0; c < 3; c++) z.fill(100 * (c + 1), c * HW, (c + 1) * HW);
    const y = new Float32Array(K * HW).fill(0);
    const p = new Float32Array([1, 0, 0, 0, 1, 0]);   // identity affine
    const dloc = new Float32Array(K * 8);
    const params = packUniforms(
      ['i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'i32',
       'i32', 'i32', 'i32', 'i32', 'i32',
       'f32', 'f32', 'f32', 'f32', 'f32', 'f32', 'f32', 'f32',
       'f32', 'f32', 'f32', 'f32', 'i32', 'i32', 'i32',
       'i32', ...Array(3).fill('i32'), ...Array(36).fill('i32')],
      [n, n, s, K, n, n, 0, 1,   // mode 1: r = U z
       XT_CFA[0], XT_CFA[1], XT_CFA[2], XT_CFA[3], 0,
       0, 0, 33554432, 1 / 33554432, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
       6, 0, 0, 0, ...XT_CFA]);

    const zBuf = gpu.storageFromData('probe-z', z);
    const yBuf = gpu.storageFromData('probe-y', y);
    const pBuf = gpu.storageFromData('probe-p', p);
    const dBuf = gpu.storageFromData('probe-d', dloc);
    const rBuf = gpu.zeros('probe-r', K * HW * 4);
    gpu.dispatch('lk_resid', [
      { buffer: zBuf }, { buffer: yBuf }, { buffer: pBuf },
      { buffer: rBuf }, { buffer: dBuf }, { buffer: params },
    ], [1, 1, 1]);
    const r = new Float32Array(await gpu.readBack(rBuf, K * HW * 4));
    let bad = 0, worst = '';
    for (let i = 0; i < n; i++)
      for (let j = 0; j < n; j++) {
        const chan = XT_CFA[(i % 6) * 6 + (j % 6)];
        const expect = 100 * (chan + 1);
        const got = r[i * n + j];
        if (Math.abs(got - expect) > 1e-3) { bad++; if (bad <= 3) worst += ` (${i},${j}): want ${expect} got ${got.toFixed(1)}`; }
      }

    // lk_load probe: raw mosaic (two samples per u32), per-position black/ws
    // ... and the REAL-DATA consistency test: y = the normalized T18-style
    // crop, z[chan(i,j)] = y[i,j] (the exact-start condition) → U z must
    // reproduce y exactly at identity motion (interior).
    const W = 48, H = 48;
    const XT_BLACK2 = new Array(36).fill(0).map((_, i2) => 180 + 3 * i2);
    const scene2 = (xq, yq) => 20 + 3.0 * xq + 2.0 * yq + 10 * Math.sin(xq * 0.35) * Math.cos(yq * 0.3);
    const raw16 = new Uint16Array(W * H);
    for (let yq = 0; yq < H; yq++)
      for (let xq = 0; xq < W; xq++)
        raw16[yq * W + xq] = XT_BLACK2[(yq % 6) * 6 + (xq % 6)] + Math.round(scene2(xq + 128, yq));
    const black2 = Array.from({ length: 36 }, (_, i2) => 180 + 3 * i2);
    const blackSum2 = [0, 0, 0], blackCnt2 = [0, 0, 0];
    for (let i2 = 0; i2 < 36; i2++) { const c2 = Math.min(2, XT_CFA[i2] | 0); blackSum2[c2] += black2[i2]; blackCnt2[c2]++; }
    const black3v = blackSum2.map((v, c2) => v / blackCnt2[c2]);
    const loadBlack2 = Array.from({ length: 36 }, (_, cell) => black3v[Math.min(2, XT_CFA[cell] | 0)]);
    const wsV = Array.from({ length: 36 }, (_, cell) => Math.max(1, 4095 - black3v[Math.min(2, XT_CFA[cell] | 0)]));
    const yNorm = new Float32Array(W * H);
    for (let yq = 0; yq < H; yq++)
      for (let xq = 0; xq < W; xq++) {
        const cell = (yq % 6) * 6 + (xq % 6);
        yNorm[yq * W + xq] = (raw16[yq * W + xq] - loadBlack2[cell]) / wsV[cell];
      }
    const zNorm = new Float32Array(3 * W * H);
    for (let yq = 0; yq < H; yq++)
      for (let xq = 0; xq < W; xq++) {
        const chan = XT_CFA[(yq % 6) * 6 + (xq % 6)];
        zNorm[chan * W * H + yq * W + xq] = yNorm[yq * W + xq];
      }
    const paramsReal = packUniforms(
      ['i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'i32',
       'i32', 'i32', 'i32', 'i32', 'i32',
       'f32', 'f32', 'f32', 'f32', 'f32', 'f32', 'f32', 'f32',
       'f32', 'f32', 'f32', 'f32', 'i32', 'i32', 'i32',
       'i32', ...Array(3).fill('i32'), ...Array(36).fill('i32')],
      [H, W, 1, 1, H, W, 16, 0,   // kOff = 16 like the merge
       XT_CFA[0], XT_CFA[1], XT_CFA[2], XT_CFA[3], 0,
       0.5, 1.0, 33554432, 1 / 33554432, 1e-9, 0, 0.98, 0.1, 0, 0, 0, 1, 0, 0, 0,
       6, 0, 0, 0, ...XT_CFA]);
    const zR = gpu.storageFromData('probe-zr', zNorm);
    const yR = gpu.storageFromData('probe-yr', yNorm);
    const pR = gpu.storageFromData('probe-pr', new Float32Array([1, 0, 0, 0, 1, 0]));
    const rR = gpu.zeros('probe-rr', W * H * 4);
    const dR2 = gpu.storageFromData('probe-dr', new Float32Array(64));
    gpu.dispatch('lk_resid', [
      { buffer: zR }, { buffer: yR }, { buffer: pR },
      { buffer: rR }, { buffer: dR2 }, { buffer: paramsReal },
    ], [1, 1, 1]);
    const rr = new Float32Array(await gpu.readBack(rR, W * H * 4));
    let badR = 0, worstR = '';
    for (let yq = 1; yq < H - 1; yq++)
      for (let xq = 1; xq < W - 1; xq++) {
        const v = rr[yq * W + xq];
        if (Math.abs(v) > 1e-6) { badR++; if (badR <= 3) worstR += ` (${xq},${yq}): ${v.toExponential(2)}`; }
      }

    const raw = new Uint16Array(W * H);
    const black = Array.from({ length: 36 }, (_, i2) => 180 + 3 * i2);
    for (let yq = 0; yq < H; yq++)
      for (let xq = 0; xq < W; xq++)
        raw[yq * W + xq] = 300 + ((yq % 6) * 6 + (xq % 6));   // encode cell id in the value
    const rawPacked = new Uint32Array((W * H) >> 1);
    for (let i2 = 0; i2 < rawPacked.length; i2++) rawPacked[i2] = raw[2 * i2] | (raw[2 * i2 + 1] << 16);
    const rawBuf = gpu.storageFromData('probe-raw', rawPacked);
    const yLoad = gpu.zeros('probe-yl', 4 * W * H);
    const ws = Array.from({ length: 36 }, () => 1000);
    const loadParams = packUniforms(
      ['i32', 'i32', 'i32', 'i32', 'i32', 'i32',
       'f32', 'f32', 'f32', 'f32', 'f32', 'f32', 'f32', 'f32',
       'f32', 'f32', 'i32', 'i32', 'i32', 'i32',
       'i32', ...Array(3).fill('i32'), ...Array(72).fill('f32')],
      [W, H, 0, 0, W, 0,
       black[0], black[1], black[2], black[3],
       ws[0], ws[1], ws[2], ws[3], 1.0, 2.0, 0, 0, 0, 0,
       6, 0, 0, 0, ...black, ...ws]);
    gpu.dispatch('lk_load', [{ buffer: rawBuf }, { buffer: yLoad }, { buffer: loadParams }], [3, 3, 1]);
    const yl = new Float32Array(await gpu.readBack(yLoad, 4 * W * H));
    let badLoad = 0, worstLoad = '';
    for (let i2 = 0; i2 < H; i2++)
      for (let j2 = 0; j2 < W; j2++) {
        const cell = (i2 % 6) * 6 + (j2 % 6);
        const expect = (300 + cell - black[cell]) / 1000;
        const got = yl[i2 * W + j2];
        if (Math.abs(got - expect) > 1e-4) { badLoad++; if (badLoad <= 3) worstLoad += ` (${i2},${j2}): want ${expect.toFixed(3)} got ${got.toFixed(3)}`; }
      }

    for (const b of [zBuf, yBuf, pBuf, dBuf, rBuf, rawBuf, yLoad, zR, yR, pR, rR, dR2]) b.destroy?.();
    return { bad, worst, badLoad, worstLoad, badR, worstR };
  });
  console.log(JSON.stringify(out));
} finally { await browser.close(); server.close(); }
