// GPU checks for the LK-Reloaded merge (src/merge_lkreloaded.js + the lk_*
// WGSL kernels): compiles the shader module and runs the solver on synthetic
// bursts on a real GPU (headed Chrome — headless hides navigator.gpu).
//
// Usage: node test/lkr.gpu.mjs   (starts its own server on :8124)
// Requires: Google Chrome at the default macOS path (override via CHROME_BIN).

import { createServer } from 'node:http';
import { readFile } from 'node:fs/promises';
import { extname, join, normalize } from 'node:path';
import { fileURLToPath } from 'node:url';
import puppeteer from 'puppeteer-core';

const root = fileURLToPath(new URL('..', import.meta.url));
const port = 8124;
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

let failures = 0;
const check = (label, ok, detail = '') => {
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${label}${detail ? ` — ${detail}` : ''}`);
  if (!ok) failures++;
};

try {
  const page = await browser.newPage();
  page.on('console', (m) => { if (m.type() === 'error') console.log('  [page error]', m.text().slice(0, 300)); });
  page.on('pageerror', (e) => console.log('  [pageexception]', String(e).slice(0, 300)));
  await page.goto(`http://localhost:${port}/`, { waitUntil: 'load' });

  const out = await page.evaluate(async () => {
    const { initGPU, GPUContext } = await import('/src/gpu.js');
    const { WGSL } = await import('/src/kernels.js');
    const { alignMergeLkr } = await import('/src/merge_lkreloaded.js');

    const { adapter, device } = await initGPU();
    const gpu = new GPUContext(device);
    gpu.setShaderModule(WGSL);
    const info = await gpu.module.getCompilationInfo();
    const errors = info.messages
      .filter((m) => m.type === 'error')
      .map((e) => `L${e.lineNum}:${e.linePos} ${e.message}`);
    if (errors.length) return { stage: 'wgsl-compile', errors };

    // ---- synthetic RGGB burst, 64x64, black 64, white 1023 (same scene as
    // the smoke test: smooth gradient + sinusoids, no sensor noise) ----
    const W = 64, H = 64, BLACK = [64, 64, 64, 64], WHITE = 1023;
    const mkFrame = (dx = 0, dy = 0, noise = 0, seed = 1) => {
      const data = new Uint16Array(W * H);
      let s = seed >>> 0 || 1;
      const rnd = () => {
        s |= 0; s = (s + 0x6D2B79F5) | 0;
        let t = Math.imul(s ^ (s >>> 15), 1 | s);
        t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
      };
      for (let y = 0; y < H; y++)
        for (let x = 0; x < W; x++) {
          const cell = (y % 2) * 2 + (x % 2);
          const xs = Math.min(Math.max(x - dx, 0), W - 1);
          const ys = Math.min(Math.max(y - dy, 0), H - 1);
          let signal = 20 + 3.0 * xs + 2.0 * ys + 10 * Math.sin(xs * 0.35) * Math.cos(ys * 0.3);
          if (noise) signal += (rnd() + rnd() + rnd() + rnd() - 2) * noise;
          data[y * W + x] = Math.max(0, Math.min(WHITE - 1, Math.round(BLACK[cell] + signal)));
        }
      return { width: W, height: H, data, blackLevel: BLACK, whiteLevel: WHITE, cfa: [0, 1, 1, 2], name: `synth(${dx},${dy})` };
    };

    // per-channel comparison against the reference Bayer samples at 1×
    // (output = camera-linear RGB on the sensor grid, black pedestal re-added)
    const channelErr = (result, ref, margin = 8) => {
      const cellCh = (x, y) => {
        const cell = (y % 2) * 2 + (x % 2);
        return cell === 0 ? 0 : cell === 3 ? 2 : 1;
      };
      let sum = 0, max = 0, n = 0, nonFinite = 0;
      for (let y = margin; y < H - margin; y++)
        for (let x = margin; x < W - margin; x++) {
          const ch = cellCh(x, y);
          const v = result.pixels[(y * W + x) * 3 + ch];
          if (!Number.isFinite(v)) { nonFinite++; continue; }
          const d = Math.abs(v - ref.data[y * W + x]);
          sum += d; max = Math.max(max, d); n++;
        }
      return { mean: sum / n, max, nonFinite };
    };

    const opts = { tileSize: 16, searchDistance: 32, zoom: 1, noiseReduction: 13 };
    const ref = mkFrame();
    const t = {};

    // T1: identical frames, prior on — the solver converges to the data
    const r1 = await alignMergeLkr(gpu, [ref, mkFrame()], { ...opts, dctPrior: true }, null);
    t.identicalPrior = channelErr(r1, ref);

    // T2: identical frames, prior off — pure data-term reconstruction
    const r2 = await alignMergeLkr(gpu, [ref, mkFrame()], { ...opts, dctPrior: false }, null);
    t.identicalNoPrior = channelErr(r2, ref);

    // T3: (2,1)-shifted comparison — the affine refinement must absorb it
    const r3 = await alignMergeLkr(gpu, [ref, mkFrame(2, 1)], { ...opts, dctPrior: true }, null);
    t.shifted = channelErr(r3, ref);

    // T4: deterministic across runs (fixed-point adjoint accumulation)
    const r1b = await alignMergeLkr(gpu, [ref, mkFrame()], { ...opts, dctPrior: true }, null);
    let drift = 0;
    for (let i = 0; i < r1.pixels.length; i++) drift = Math.max(drift, Math.abs(r1.pixels[i] - r1b.pixels[i]));
    t.deterministic = drift === 0;

    // T5: 2× zoom dims + finiteness
    const r5 = await alignMergeLkr(gpu, [ref, mkFrame()], { ...opts, zoom: 2, dctPrior: true }, null);
    t.zoom2 = {
      w: r5.width, h: r5.height,
      nonFinite: [...r5.pixels].filter((v) => !Number.isFinite(v)).length,
      max: Math.max(...r5.pixels),
    };

    // T6: a noisy comparison frame — averaging + robustness keep the merge
    // close to the clean reference (and finite)
    const r6 = await alignMergeLkr(gpu, [ref, mkFrame(0, 0, 30, 99)], { ...opts, dctPrior: true }, null);
    t.noisy = channelErr(r6, ref);

    // T7: GBRG CFA honoured (the whole solver chain reads the CFA uniforms)
    const refG = { ...mkFrame(), cfa: [1, 2, 0, 1] };
    const mkGBRG = (dx = 0) => ({ ...mkFrame(dx), cfa: [1, 2, 0, 1] });
    const r7 = await alignMergeLkr(gpu, [refG, mkGBRG()], { ...opts, dctPrior: true }, null);
    {
      const cellCh = (x, y) => {
        const cell = (y % 2) * 2 + (x % 2);
        return refG.cfa[cell] === 0 ? 0 : refG.cfa[cell] === 2 ? 2 : 1;
      };
      let sum = 0, max = 0, n = 0, nonFinite = 0;
      for (let y = 8; y < H - 8; y++)
        for (let x = 8; x < W - 8; x++) {
          const ch = cellCh(x, y);
          const v = r7.pixels[(y * W + x) * 3 + ch];
          if (!Number.isFinite(v)) { nonFinite++; continue; }
          const d = Math.abs(v - refG.data[y * W + x]);
          sum += d; max = Math.max(max, d); n++;
        }
      t.gbrg = { mean: sum / n, max, nonFinite };
    }

    // T7b: solver diagnostics — on identical frames with the prior OFF the data
    // fit converges to the frames exactly, so the solver motion must stay at
    // identity (affine ≈ I, zero local field) and the robust weights must stay
    // at 1 (residual ≈ 0 → normalized residual² ≈ 0 → Cauchy weight ≈ 1).
    // (With the prior ON the Gauss-Newton legitimately tilts the affine to
    // explain the prior's smoothing against the degenerate noise floor of the
    // noise-free synthetic — the diagnostics make that visible.)
    const d2 = r2.lkrDiagnostics;
    let affDev = 0, dlocMax = 0, wtMin = 1;
    if (d2) {
      const nb = Math.ceil(d2.tileEdge / d2.block) ** 2;
      for (let ti = 0; ti < d2.tiles.length; ti++) {
        for (let k = 0; k < 2; k++) {
          const o = (ti * 2 + k) * 6;
          affDev = Math.max(affDev, Math.abs(d2.affine[o] - 1), Math.abs(d2.affine[o + 1]),
            Math.abs(d2.affine[o + 3]), Math.abs(d2.affine[o + 4] - 1),
            Math.abs(d2.affine[o + 2]) / 8, Math.abs(d2.affine[o + 5]) / 8);
          for (let b = 0; b < nb; b++) {
            dlocMax = Math.max(dlocMax, Math.abs(d2.dloc[(ti * 2 + k) * nb * 2 + b * 2]), Math.abs(d2.dloc[(ti * 2 + k) * nb * 2 + b * 2 + 1]));
            wtMin = Math.min(wtMin, d2.wt[(ti * 2 + k) * nb + b]);
          }
        }
      }
    }
    t.diag = { present: !!d2, tiles: d2?.tiles.length, affDev, dlocMax, wtMin };

    // T8: inspection-grid reuse (prealigned) produces the same result as a
    // fresh alignment — the coarse affine fit consumes the same grids
    const { performInspection } = await import('/src/inspect.js');
    const session = await performInspection(gpu, [ref, mkFrame(2, 1)], { tileSize: 16, searchDistance: 32, refIdx: 0 }, null);
    const grids = [null, (() => {
      const f = session.frameList.find((f) => !f.isRef);
      return { texels: f.texels, w: session.tileInfo.w, h: session.tileInfo.h };
    })()];
    const rFresh = await alignMergeLkr(gpu, [ref, mkFrame(2, 1)], opts, null);
    const rReuse = await alignMergeLkr(gpu, [ref, mkFrame(2, 1)], { ...opts, prealigned: grids }, null);
    let reuseDelta = 0;
    for (let i = 0; i < rFresh.pixels.length; i++) reuseDelta = Math.max(reuseDelta, Math.abs(rFresh.pixels[i] - rReuse.pixels[i]));
    t.reuseMaxDelta = reuseDelta;
    session.destroy();

    return {
      stage: 'done',
      adapter: `${adapter.info?.vendor || '?'} ${adapter.info?.architecture || ''}`,
      t,
      timings: r1.timings,
      noise: r1.noise,
      params: r1.params,
    };
  });

  if (out.stage === 'wgsl-compile') {
    console.log('WGSL COMPILE ERRORS:');
    for (const e of out.errors) console.log('  ' + e);
    failures++;
  } else {
    const t = out.t;
    check('WebGPU adapter', true, out.adapter);
    check('T1 identical frames + DCT prior: all interior samples finite', t.identicalPrior.nonFinite === 0,
      `nonFinite=${t.identicalPrior.nonFinite}`);
    check('T1 identical frames + prior ≈ reference samples (mean < 5, max < 25)',
      t.identicalPrior.mean < 5 && t.identicalPrior.max < 25,
      `mean=${t.identicalPrior.mean?.toFixed(2)} max=${t.identicalPrior.max}`);
    check('T2 identical frames, no prior ≈ reference samples (mean < 5, max < 25)',
      t.identicalNoPrior.nonFinite === 0 && t.identicalNoPrior.mean < 5 && t.identicalNoPrior.max < 25,
      `mean=${t.identicalNoPrior.mean?.toFixed(2)} max=${t.identicalNoPrior.max}`);
    check('T3 (2,1)-shifted frame absorbed by the affine refinement (mean < 8, max < 40)',
      t.shifted.nonFinite === 0 && t.shifted.mean < 8 && t.shifted.max < 40,
      `mean=${t.shifted.mean?.toFixed(2)} max=${t.shifted.max}`);
    check('T4 merge is deterministic across runs', t.deterministic, `maxDrift=${t.deterministic ? 0 : '>0'}`);
    check('T5 2× zoom output is 128×128 RGB, finite, in range',
      t.zoom2.w === 128 && t.zoom2.h === 128 && t.zoom2.nonFinite === 0 && t.zoom2.max <= 1023,
      JSON.stringify(t.zoom2));
    check('T6 noisy comparison frame: merge stays finite and close (mean < 10, max < 50)',
      t.noisy.nonFinite === 0 && t.noisy.mean < 10 && t.noisy.max < 50,
      `mean=${t.noisy.mean?.toFixed(2)} max=${t.noisy.max}`);
    check('T7 GBRG CFA honoured (channels ≈ samples)', t.gbrg.nonFinite === 0 && t.gbrg.mean < 6,
      `mean=${t.gbrg.mean?.toFixed(2)} max=${t.gbrg.max}`);
    check('T8 prealigned-grid reuse ≈ fresh alignment (max delta < 4 code values)',
      t.reuseMaxDelta < 4, `maxDelta=${t.reuseMaxDelta}`);
    check('T7b solver diagnostics: identity motion + full weights on identical frames',
      t.diag.present && t.diag.affDev < 5e-3 && t.diag.dlocMax < 0.5 && t.diag.wtMin > 0.9,
      `affDev=${t.diag.affDev?.toExponential(2)} dlocMax=${t.diag.dlocMax?.toFixed(3)} wtMin=${t.diag.wtMin?.toFixed(3)}`);
    console.log('timings:', JSON.stringify(out.timings));
    console.log('noise fit:', JSON.stringify(out.noise, (k, v) => typeof v === 'number' ? +v.toPrecision(4) : v));
    console.log('params:', JSON.stringify(out.params));
  }
} catch (err) {
  console.log('FAIL  lkr gpu test crashed —', String(err?.stack || err).slice(0, 1500));
  failures++;
} finally {
  await browser.close();
  server.close();
}
console.log(failures === 0 ? '\nLK-RELOADED GPU TEST PASSED' : `\n${failures} CHECK(S) FAILED`);
process.exit(failures === 0 ? 0 : 1);
