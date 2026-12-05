// One-off probe: replicate alignTextureEx level-by-level on the real X-Trans crop
// and dump, per level: the median flow, the per-level winning candidate, and the
// 25-candidate diff profile at center tiles — to see where the flow chain locks
// onto a false peak (true shift ≈ (20,11) sensor px; levels [6,2,2,2], texels
// 6/12/24/48 sensor px → true per-level argmin ≈ (3,2)/(2,1)/(1,0)/(0,0)).
import { createServer } from 'node:http';
import { readFile, stat } from 'node:fs/promises';
import { createReadStream } from 'node:fs';
import { extname, join, normalize } from 'node:path';
import { homedir } from 'node:os';
import { fileURLToPath } from 'node:url';
import puppeteer from 'puppeteer-core';

const dir = '~/Downloads/Fuji RAWs/ISO500'.replace(/^~/, homedir());
const names = ['DSCF3940.RAF', 'DSCF3941.RAF'];
const crop = [1536, 1024];
const root = fileURLToPath(new URL('../..', import.meta.url));
const port = 8139;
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
  const out = await page.evaluate(async ({ names, crop }) => {
    const { initGPU, GPUContext } = await import('/src/gpu.js');
    const { WGSL } = await import('/src/kernels.js');
    const { packUniforms } = await import('/src/gpu.js');
    const { decodeRaw, cropBayerFrame } = await import('/src/raw.js');
    const { prepareFrame, buildPyramid, deriveAlignmentSetup, groups } = await import('/src/pipeline.js');

    const { adapter, device } = await initGPU();
    const gpu = new GPUContext(device);
    gpu.setShaderModule(WGSL);

    const frames = [];
    for (const name of names) frames.push(await decodeRaw(await fetch(`/nef/${name}`).then((r) => r.arrayBuffer()), name));
    const ref = frames[0];
    const W = ref.width, H = ref.height;
    const cw = Math.min(crop[0], W), ch = Math.min(crop[1], H);
    const rect = { x0: Math.round((W - cw) / 2), y0: Math.round((H - ch) / 2), x1: Math.round((W + cw) / 2), y1: Math.round((H + ch) / 2) };
    for (let i = 0; i < frames.length; i++) frames[i] = cropBayerFrame(frames[i], rect, { minSize: 64 });

    const mosaic = frames[0].mosaic ?? 2;
    const setup = deriveAlignmentSetup(frames[0].width, frames[0].height, 16, 32, mosaic);
    const lines = [];
    lines.push(`frame ${frames[0].width}x${frames[0].height} levels [${setup.downscaleFactorArray}] tiles [${setup.tileSizeArray}]`);

    const blackMean = (f) => f.blackLevel.reduce((p, q) => p + q, 0) / f.blackLevel.length;
    const refPadded = await prepareFrame(gpu, frames[0], setup.padX, setup.padY);
    const compPadded = await prepareFrame(gpu, frames[1], setup.padX, setup.padY);
    const refPyramid = buildPyramid(gpu, refPadded, setup.downscaleFactorArray, blackMean(frames[0]));
    const compPyramid = buildPyramid(gpu, compPadded, setup.downscaleFactorArray, blackMean(frames[1]));

    const median = (arr) => { const a = [...arr].sort((x, y) => x - y); return a[Math.floor(a.length / 2)]; };

    // replicate the chain with per-level readbacks
    let curAlign = { buf: gpu.zeros('align-0', 16), w: 1, h: 1 };
    for (let i = setup.nLevels - 1; i >= 0; i--) {
      const tile = setup.tileSizeArray[i];
      const refLayer = refPyramid[i], compLayer = compPyramid[i];
      const nTx = Math.floor(refLayer.w / (tile / 2)) - 1;
      const nTy = Math.floor(refLayer.h / (tile / 2)) - 1;
      const nPos1d = 5, nPos2d = 25;
      const downscale = i < setup.nLevels - 1 ? setup.downscaleFactorArray[i + 1] : 0;
      const useSsd = i !== 0 ? 1 : 0;

      // upsample prev to this level's grid
      const upBuf = gpu.zeros('align-up', nTx * nTy * 8);
      gpu.dispatch('upsample_nearest_i32',
        [{ buffer: curAlign.buf }, { buffer: upBuf },
         { buffer: packUniforms(['i32', 'i32', 'i32', 'i32', 'f32', 'f32'],
           [curAlign.w, curAlign.h, nTx, nTy, nTx / curAlign.w, nTy / curAlign.h]) }],
        groups(nTx, nTy));

      const corrected = gpu.zeros('align-corr', nTx * nTy * 8);
      gpu.dispatch('correct_upsampling_error',
        [{ buffer: refLayer.buf }, { buffer: compLayer.buf }, { buffer: upBuf }, { buffer: corrected },
         { buffer: packUniforms(['i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'i32'],
           [compLayer.w, compLayer.h, nTx, nTy, tile, downscale, useSsd]) }],
        groups(nTx, nTy));

      const diffBuf = gpu.zeros('tile-diff', nTx * nTy * nPos2d * 4);
      gpu.dispatch('compute_tile_differences25',
        [{ buffer: refLayer.buf }, { buffer: compLayer.buf }, { buffer: corrected }, { buffer: diffBuf },
         { buffer: packUniforms(['i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'i32'],
           [compLayer.w, compLayer.h, nTx, nTy, tile, 2, downscale, useSsd]) }],
        [nTx, nTy, 1]);

      const next = gpu.zeros('align-cur', nTx * nTy * 8);
      gpu.dispatch('find_best_tile_alignment',
        [{ buffer: diffBuf }, { buffer: corrected }, { buffer: next },
         { buffer: packUniforms(['i32', 'i32', 'i32', 'i32', 'i32'], [nTx, nTy, nPos1d, 2, downscale]) }],
        groups(nTx, nTy));

      const al = new Int32Array(await gpu.readBack(next, nTx * nTy * 8));
      const fxs = [], fys = [];
      for (let t = 0; t < nTx * nTy; t++) { fxs.push(al[t * 2]); fys.push(al[t * 2 + 1]); }
      lines.push(`L${i} (tile ${tile}, texel ${setup.downscaleFactorArray.slice(0, i + 1).reduce((a, b) => a * b)} sensor px, grid ${nTx}x${nTy}, downscale ${downscale}): ` +
        `median flow (${median(fxs)}, ${median(fys)})  mean (${(fxs.reduce((a, b) => a + b, 0) / fxs.length).toFixed(2)}, ${(fys.reduce((a, b) => a + b, 0) / fys.length).toFixed(2)})`);

      // diff profile at a few tiles (center + corners): best candidate + diff at (0,0)
      const diffs = new Float32Array(await gpu.readBack(diffBuf, nTx * nTy * nPos2d * 4));
      const prof = [];
      for (const [tx, ty] of [[nTx >> 1, nTy >> 1], [nTx >> 2, nTy >> 2], [(3 * nTx) >> 2, (3 * nTy) >> 2]]) {
        const o = (ty * nTx + tx) * 25;
        let best = 0;
        for (let c = 1; c < 25; c++) if (diffs[o + c] < diffs[o + best]) best = c;
        const up = new Int32Array(await gpu.readBack(corrected, nTx * nTy * 8));
        const base = [up[(ty * nTx + tx) * 2] * downscale, up[(ty * nTx + tx) * 2 + 1] * downscale];
        const d00 = diffs[o + 2 * 5 + 2]; // candidate (dx,dy)=(0,0)
        prof.push(`tile(${tx},${ty}): won (dx,dy)=(${best % 5 - 2},${(best / 5 | 0) - 2}) d=${diffs[o + best].toFixed(0)} | (0,0) d=${d00.toFixed(0)} | base(${base})`);
      }
      lines.push('   ' + prof.join('  ||  '));

      curAlign.buf.destroy();
      curAlign = { buf: next, w: nTx, h: nTy };
      upBuf.destroy(); corrected.destroy(); diffBuf.destroy();
    }
    curAlign.buf.destroy();
    refPadded.buf.destroy(); compPadded.buf.destroy();
    for (const p of refPyramid.slice(1)) p.buf.destroy();
    for (const p of compPyramid.slice(1)) p.buf.destroy();
    return { lines };
  }, { names, crop });
  for (const l of out.lines) console.log('  ' + l);
} finally {
  await browser.close();
  server.close();
}
