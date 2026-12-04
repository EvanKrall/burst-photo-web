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
    const { initGPU, GPUContext, packUniforms } = await import('/src/gpu.js');
    const { WGSL } = await import('/src/kernels.js');
    const { alignMergeLkr, makeNotchScratch, notchPlane, notchParams, hotParams } =
      await import('/src/merge_lkreloaded.js');
    const { notchBayerPeriod } = await import('/src/lkr_host.js');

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

    // ---- large-motion regressions (the seed-fix tests; 128x128 burst with
    // searchDistance 16 → 3 pyramid levels, alignment range ±28 px). The
    // texture has energy at every pyramid scale (periods ~128/57/30 px) so
    // the coarse levels lock on instead of sliding on the smooth ramp — a
    // low-contrast fine-only texture makes the pyramid itself fail, which is
    // a fixture artifact, not a solver property.
    const W2 = 128, H2 = 128;
    const base2 = (x, y) =>
      128 + 0.3 * x + 0.2 * y
      + 60 * Math.sin(x * 0.049 + 1.3) * Math.sin(y * 0.053 + 0.7)
      + 30 * Math.sin(x * 0.11 + 0.5) * Math.cos(y * 0.13 + 2.1)
      + 15 * Math.sin((x + y) * 0.21);
    const mk2 = (sample) => {
      const data = new Uint16Array(W2 * H2);
      for (let y = 0; y < H2; y++)
        for (let x = 0; x < W2; x++) {
          const cell = (y % 2) * 2 + (x % 2);
          data[y * W2 + x] = Math.max(0, Math.min(WHITE - 1, Math.round(BLACK[cell] + sample(x, y))));
        }
      return { width: W2, height: H2, data, blackLevel: BLACK, whiteLevel: WHITE, cfa: [0, 1, 1, 2] };
    };
    const at2 = (x, y) => base2(Math.min(Math.max(x, 0), W2 - 1), Math.min(Math.max(y, 0), H2 - 1));
    const ref2 = mk2(base2);
    const opts2 = { tileSize: 16, searchDistance: 16, zoom: 1, noiseReduction: 13 };
    const errVs = (result, region) => {
      let sum = 0, max = 0, n = 0, nonFinite = 0;
      const cellCh = (x, y) => { const c = (y % 2) * 2 + (x % 2); return c === 0 ? 0 : c === 3 ? 2 : 1; };
      for (let y = region.y0; y < region.y1; y++)
        for (let x = region.x0; x < region.x1; x++) {
          const v = result.pixels[(y * W2 + x) * 3 + cellCh(x, y)];
          if (!Number.isFinite(v)) { nonFinite++; continue; }
          const d = Math.abs(v - ref2.data[y * W2 + x]);
          sum += d; max = Math.max(max, d); n++;
        }
      return { mean: sum / n, max, nonFinite };
    };
    // final solver motion (sensor px) per 16-px block: (A−I)·u + t + dloc of
    // the last-solved tile — the same quantity lkrMotionAt computes
    const blockMotions = (diag, k) => {
      const nb = Math.ceil(diag.tileEdge / diag.block);
      const out = [];
      const t0 = 0; // 128-px frame → exactly one solve tile
      for (let by = 0; by < nb; by++)
        for (let bx = 0; bx < nb; bx++) {
          const ux = (bx + 0.5) * diag.block, uy = (by + 0.5) * diag.block;
          const o = (t0 * 2 + k) * 6;
          const dx = (diag.affine[o] - 1) * ux + diag.affine[o + 1] * uy + diag.affine[o + 2];
          const dy = diag.affine[o + 3] * ux + (diag.affine[o + 4] - 1) * uy + diag.affine[o + 5];
          const bi = (t0 * 2 + k) * nb * nb + by * nb + bx;
          const seedMag = Math.hypot(diag.seedDloc[bi * 2], diag.seedDloc[bi * 2 + 1]);
          out.push({ bx, by, seedMag, dx: dx + diag.dloc[bi * 2], dy: dy + diag.dloc[bi * 2 + 1] });
        }
      return out;
    };

    // T9: large uniform shift (12, −6) — the seeds must start the solve
    // aligned; GN only polishes sub-pixel residue. Both frames carry real
    // noise so a rejected comparison (reference-only fallback) is measurable:
    // a used comparison halves the noise, a rejected one leaves it standing.
    const mkNoisy = (sample, seed) => {
      const f = mk2(sample);
      let st = seed >>> 0 || 1;
      const rnd = () => { st |= 0; st = (st + 0x6D2B79F5) | 0; let t = Math.imul(st ^ (st >>> 15), 1 | st); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
      for (let y = 0; y < H2; y++)
        for (let x = 0; x < W2; x++) {
          const cell = (y % 2) * 2 + (x % 2);
          const n = (rnd() + rnd() + rnd() + rnd() - 2) * 40; // ~N(0, 40²/3)
          f.data[y * W2 + x] = Math.max(0, Math.min(WHITE - 1, Math.round(f.data[y * W2 + x] + n)));
        }
      return f;
    };
    const noiseMean = (() => { // mean |noise| of one noisy frame vs the clean scene
      const f = mkNoisy(base2, 555);
      let s = 0;
      for (let y = 16; y < H2 - 16; y++) for (let x = 16; x < W2 - 16; x++) s += Math.abs(f.data[y * W2 + x] - Math.round(BLACK[(y % 2) * 2 + (x % 2)] + base2(x, y)));
      return s / ((H2 - 32) * (W2 - 32));
    })();
    const errVsClean = (result, region) => {
      let sum = 0, n = 0;
      const cellCh = (x, y) => { const c = (y % 2) * 2 + (x % 2); return c === 0 ? 0 : c === 3 ? 2 : 1; };
      for (let y = region.y0; y < region.y1; y++)
        for (let x = region.x0; x < region.x1; x++) {
          sum += Math.abs(result.pixels[(y * W2 + x) * 3 + cellCh(x, y)] - Math.round(BLACK[(y % 2) * 2 + (x % 2)] + base2(x, y)));
          n++;
        }
      return sum / n;
    };
    const r9 = await alignMergeLkr(gpu,
      [mkNoisy(base2, 11), mkNoisy((x, y) => at2(x - 12, y + 6), 22)],
      { ...opts2, dctPrior: false }, null);
    t.noiseFloor = noiseMean;
    t.largeShiftMerged = errVsClean(r9, { x0: 16, y0: 16, x1: W2 - 16, y1: H2 - 16 });
    t.largeShift = errVs(r9, { x0: 16, y0: 16, x1: W2 - 16, y1: H2 - 16 });

    // T11: solver-warped thumbnails — frame 1's content resampled through the
    // solver's final motion must land on the reference scene (this is the sign
    // check: a flipped total would sample comp at twice the displacement and
    // miss by ~2·12 px of texture). Compared against the CLEAN scene analytic.
    t.lkrWarped = (() => {
      const lw = r9.lkrWarped;
      if (!lw || lw.length !== 2 || lw[0] !== null) return { present: false };
      const th = lw[1];
      if (!th || !th.values.every(Number.isFinite)) return { present: true, finite: false };
      let sum = 0, n = 0;
      for (let ty = 0; ty < th.height; ty++)
        for (let tx = 0; tx < th.width; tx++) {
          const sx = ((tx + 0.5) * W2) / th.width - 0.5;
          const sy = ((ty + 0.5) * H2) / th.height - 0.5;
          const clean = Math.round(BLACK[(Math.round(sy) % 2) * 2 + (Math.round(sx) % 2)] + base2(sx, sy));
          sum += Math.abs(th.values[ty * th.width + tx] - clean); n++;
        }
      return { present: true, finite: true, w: th.width, h: th.height, max: th.max > 0,
               meanErr: sum / n };
    })();
    t.largeShiftMotion = (() => {
      const ms = blockMotions(r9.lkrDiagnostics, 1);
      let maxDev = 0, sum = 0, n = 0;
      for (const m of ms) {
        if (m.seedMag > 3) continue;   // non-consensus band: junk edge nodes / motion boundaries
        maxDev = Math.max(maxDev, Math.hypot(m.dx + 12, m.dy - 6));
        sum += Math.hypot(m.dx + 12, m.dy - 6); n++;
      }
      return { max: maxDev, mean: sum / n };
    })();

    // T10: tracked subject — bottom half of the comparison frame moved +14 px
    // against the background. Both halves must end up aligned (the failure
    // mode this fixes: the subject rejected → reference-dominated output).
    const r10 = await alignMergeLkr(gpu,
      [mkNoisy(base2, 33), mkNoisy((x, y) => y >= 64 ? at2(x - 14, y) : at2(x, y), 44)],
      { ...opts2, dctPrior: false }, null);
    t.subjectTopMerged = errVsClean(r10, { x0: 16, y0: 20, x1: W2 - 16, y1: 54 });
    t.subjectBottomMerged = errVsClean(r10, { x0: 16, y0: 74, x1: W2 - 16, y1: 108 });
    t.subjectTop = errVs(r10, { x0: 16, y0: 20, x1: W2 - 16, y1: 54 });
    t.subjectBottom = errVs(r10, { x0: 16, y0: 74, x1: W2 - 16, y1: 108 });
    t.subjectMotion = (() => {
      const ms = blockMotions(r10.lkrDiagnostics, 1);
      const dev = (want) => {
        let m = 0, sum = 0, n = 0;
        for (const b of ms) {
          if (b.seedMag > 3) continue;   // non-consensus band
          if (b.by >= want.lo && b.by < want.hi) {
            m = Math.max(m, Math.abs(b.dx - want.dx), Math.abs(b.dy - want.dy));
            sum += Math.hypot(b.dx - want.dx, b.dy - want.dy); n++;
          }
        }
        return { max: m, mean: n ? sum / n : 99 };
      };
      return { top: dev({ lo: 1, hi: 4, dx: 0, dy: 0 }), bottom: dev({ lo: 4, hi: 7, dx: -14, dy: 0 }) };
    })();

    // T12: the GPU notch kernels (lk_notch_*) reproduce the CPU reference
    // notchBayerPeriod on a plane carrying smooth content + a Bayer-period
    // zipper + a diagonal Bayer component + a site-scale stripe — notched at
    // period 1 and at the site scale. The merge runs its start-image clean
    // and finishLook's notches through these kernels.
    {
      const HNn = 64, HWn = HNn * HNn;
      const mkPlane = (seed) => {
        const p = new Float32Array(HWn);
        for (let y = 0; y < HNn; y++)
          for (let xx = 0; xx < HNn; xx++) {
            const i = y * HNn + xx;
            p[i] = 0.3 + 0.1 * Math.sin(xx * 0.11 + seed) * Math.cos(y * 0.07)
              + ((xx & 1) ? 0.02 : -0.02)                         // (-1)^x zipper
              + (((xx + y) & 1) ? 0.013 : -0.013)                 // diagonal Bayer component
              + (seed > 1 ? ((xx % 4) < 2 ? 0.01 : -0.01) : 0);   // site-scale stripe (period 4)
          }
        return p;
      };
      const nsc = makeNotchScratch(gpu, HNn, 2);
      const cmp = async (period) => {
        const src = mkPlane(period);
        const want = src.slice();
        notchBayerPeriod(want, HNn, HNn, period);
        const buf = gpu.storageFromData('lkr-ntest', src);
        const b = {   // dispatch shim: same add() surface as LkBatcher
          add: (entry, res, gx, gy = 1, gz = 1) => gpu.dispatch(entry, res, [gx, gy, gz]),
        };
        nsc.build(b);
        notchPlane(b, nsc, buf, period);
        const got = new Float32Array(await gpu.readBack(buf, HWn * 4));
        buf.destroy();
        let maxD = 0, meanD = 0;
        for (let i = 0; i < HWn; i++) { const d = Math.abs(got[i] - want[i]); maxD = Math.max(maxD, d); meanD += d; }
        return { maxD, meanD: meanD / HWn };
      };
      t.notchP1 = await cmp(1);
      t.notchSite = await cmp(2);
      nsc.destroy();
    }

    // T13: the clip-halo keep as GPU kernels — hot count, 7×7 dilate, and
    // restore of the PRE-notch values inside the halo, everything else left
    // alone (finishLook's halo section; the merge runs this in solveTile).
    {
      const HNn = 64, HWn = HNn * HNn, level = 0.92 * 0.98;
      const pre = new Float32Array(3 * HWn).fill(0.3);
      pre[30 * HNn + 30] = 0.95; pre[HWn + 30 * HNn + 30] = 0.95;   // one hot pixel
      const xbuf = gpu.storageFromData('lkr-thalo-x', new Float32Array(3 * HWn).fill(0.1));  // "notched"
      const kbuf = gpu.storageFromData('lkr-thalo-k', pre);
      const halo = gpu.makeBuffer('lkr-thalo-h', HWn * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC);
      const hotn = gpu.makeBuffer('lkr-thalo-n', 16, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC);
      const hp = { buffer: hotParams({ hw: HWn, w: HNn, h: HNn, level }) };
      gpu.dispatch('lk_hot_count', [{ buffer: kbuf }, { buffer: hotn }, hp], [Math.ceil(HWn / 256), 1, 1]);
      const cnt = new Uint32Array(await gpu.readBack(hotn, 4))[0];
      gpu.dispatch('lk_halo_dilate', [{ buffer: kbuf }, { buffer: halo }, hp], [HNn / 16, HNn / 16, 1]);
      gpu.dispatch('lk_halo_restore', [{ buffer: kbuf }, { buffer: halo }, { buffer: xbuf }, hp], [Math.ceil(HWn / 256), 1, 1]);
      const got = new Float32Array(await gpu.readBack(xbuf, 3 * HWn * 4));
      const bits = new Uint32Array(await gpu.readBack(halo, HWn * 4));
      const restF = new Float32Array([0.1])[0];   // f32(0.1) — compare like for like
      let nHalo = 0, bad = 0;
      for (let i = 0; i < HWn; i++) {
        if (bits[i]) nHalo++;
        for (let c = 0; c < 3; c++) {
          const want = bits[i] ? pre[c * HWn + i] : restF;
          if (got[c * HWn + i] !== want) bad++;
        }
      }
      t.halo = { cnt, nHalo, bad };
      xbuf.destroy(); kbuf.destroy(); halo.destroy(); hotn.destroy();
    }

    // T14: compute_tile_differences25 ≡ compute_tile_differences — the
    // 25-candidate fast path vs the generic kernel on identical inputs, at
    // tile sizes 8/16/32 (the pipeline's set), with prev shifts that push
    // many comp windows out of frame (sentinel path) and textured planes.
    {
      const Wl = 512, Hl = 384;
      const rndA = (() => { let s = 987654321 >>> 0; return () => { s = (s * 1103515245 + 12345) & 0x7fffffff; return s / 0x7fffffff; }; })();
      const refP = new Float32Array(Wl * Hl), compP = new Float32Array(Wl * Hl);
      for (let y = 0; y < Hl; y++)
        for (let x = 0; x < Wl; x++) {
          const v = 0.25 + 0.2 * Math.sin(x * 0.11) * Math.cos(y * 0.13) + 0.1 * Math.sin((x + y) * 0.31) + rndA() * 0.02;
          refP[y * Wl + x] = v;
          const xs = Math.min(Math.max(x - 3, 0), Wl - 1), ys = Math.min(Math.max(y - 2, 0), Hl - 1);
          compP[y * Wl + x] = 0.25 + 0.2 * Math.sin(xs * 0.11) * Math.cos(ys * 0.13) + 0.1 * Math.sin((xs + ys) * 0.31) + rndA() * 0.02;
        }
      const refB = gpu.storageFromData('lkr-a25-ref', refP);
      const compB = gpu.storageFromData('lkr-a25-comp', compP);
      const res = { maxAbs: 0, maxRel: 0, argminMismatch: 0, tiles: 0 };
      for (const tile of [8, 16, 32]) {
        const nx = Math.floor(Wl / (tile / 2)) - 1, ny = Math.floor(Hl / (tile / 2)) - 1;
        // prev grid: random small shifts so candidate bases differ per tile;
        // large values push windows OOB to exercise the sentinel path
        const prev = new Int32Array(nx * ny * 2);
        for (let i = 0; i < nx * ny; i++) { prev[2 * i] = Math.round(rndA() * 8 - 4); prev[2 * i + 1] = Math.round(rndA() * 8 - 4); }
        const prevB = gpu.storageFromData('lkr-a25-prev', prev);
        const diffBytes = nx * ny * 25 * 4;
        const diffG = gpu.makeBuffer('lkr-a25-diff-g', diffBytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC);
        const diff25 = gpu.makeBuffer('lkr-a25-diff-25', diffBytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC);
        const uni = { buffer: packUniforms(['i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'i32'],
          [Wl, Hl, nx, ny, tile, 2, 1, 1]) };   // downscale 1, weight_ssd 1 (L2) — both modes share the formula
        gpu.dispatch('compute_tile_differences',
          [{ buffer: refB }, { buffer: compB }, { buffer: prevB }, { buffer: diffG }, uni],
          [Math.ceil(nx / 8), Math.ceil(ny / 8), 25]);
        gpu.dispatch('compute_tile_differences25',
          [{ buffer: refB }, { buffer: compB }, { buffer: prevB }, { buffer: diff25 }, uni],
          [nx, ny, 1]);
        const g = new Float32Array(await gpu.readBack(diffG, diffBytes));
        const f = new Float32Array(await gpu.readBack(diff25, diffBytes));
        let maxAbs = 0, maxVal = 0, mismatch = 0;
        for (let ti = 0; ti < nx * ny; ti++) {
          let gMin = Infinity, gArg = 0, fMin = Infinity, fArg = 0;
          for (let c = 0; c < 25; c++) {
            const gv = g[ti * 25 + c], fv = f[ti * 25 + c];
            maxAbs = Math.max(maxAbs, Math.abs(gv - fv));
            maxVal = Math.max(maxVal, Math.abs(gv));
            if (gv < gMin) { gMin = gv; gArg = c; }
            if (fv < fMin) { fMin = fv; fArg = c; }
          }
          if (gArg !== fArg) mismatch++;
        }
        res.tiles += nx * ny;
        res.maxAbs = Math.max(res.maxAbs, maxAbs);
        res.maxRel = Math.max(res.maxRel, maxAbs / Math.max(maxVal, 1e-9));
        res.argminMismatch += mismatch;
        prevB.destroy(); diffG.destroy(); diff25.destroy();
      }
      refB.destroy(); compB.destroy();
      t.align25 = res;
    }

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
    check('T9 large uniform shift (12, −6): merged output beats the noise floor (noise averaging proves the frame was used)',
      t.largeShiftMerged < t.noiseFloor * 0.97,
      `merged=${t.largeShiftMerged?.toFixed(2)} vs noiseFloor=${t.noiseFloor?.toFixed(2)}`);
    check('T9 solver motion converges to −d at consensus blocks (mean dev < 3.5 px, max < 7 px)',
      t.largeShiftMotion.mean < 3.5 && t.largeShiftMotion.max < 7,
      `mean=${t.largeShiftMotion.mean?.toFixed(3)} max=${t.largeShiftMotion.max?.toFixed(3)} px`);
    check('T11 solver-warped thumbnail: present, finite, and lands on the reference scene (mean err < noise floor)',
      t.lkrWarped.present && t.lkrWarped.finite && t.lkrWarped.max && t.lkrWarped.meanErr < t.noiseFloor,
      `dims=${t.lkrWarped.w}×${t.lkrWarped.h} meanErr=${t.lkrWarped.meanErr?.toFixed(2)} vs floor=${t.noiseFloor?.toFixed(2)}`);
    check('T10 tracked subject, top half: merged output beats the noise floor',
      t.subjectTopMerged < t.noiseFloor * 0.97,
      `merged=${t.subjectTopMerged?.toFixed(2)} vs noiseFloor=${t.noiseFloor?.toFixed(2)}`);
    check('T10 tracked subject, bottom half merged too (beats the noise floor)',
      t.subjectBottomMerged < t.noiseFloor * 0.97,
      `merged=${t.subjectBottomMerged?.toFixed(2)} vs noiseFloor=${t.noiseFloor?.toFixed(2)}`);
    check('T10 solver motion field splits subject/background (top < 3.5 px, bottom < 3.5 px mean dev)',
      t.subjectMotion.top.mean < 3.5 && t.subjectMotion.bottom.mean < 3.5,
      `top=${t.subjectMotion.top.mean?.toFixed(3)} bottom=${t.subjectMotion.bottom.mean?.toFixed(3)} px`);
    check('T7b solver diagnostics: identity motion + full weights on identical frames',
      t.diag.present && t.diag.affDev < 5e-3 && t.diag.dlocMax < 0.5 && t.diag.wtMin > 0.9,
      `affDev=${t.diag.affDev?.toExponential(2)} dlocMax=${t.diag.dlocMax?.toFixed(3)} wtMin=${t.diag.wtMin?.toFixed(3)}`);
    check('T12 GPU notch kernels ≡ CPU notchBayerPeriod at period 1 (mean < 1e-5, max < 5e-5)',
      t.notchP1.meanD < 1e-5 && t.notchP1.maxD < 5e-5,
      `mean=${t.notchP1.meanD?.toExponential(2)} max=${t.notchP1.maxD?.toExponential(2)}`);
    check('T12 GPU notch kernels ≡ CPU notchBayerPeriod at site scale 2 (mean < 1e-5, max < 5e-5)',
      t.notchSite.meanD < 1e-5 && t.notchSite.maxD < 5e-5,
      `mean=${t.notchSite.meanD?.toExponential(2)} max=${t.notchSite.maxD?.toExponential(2)}`);
    check('T13 clip-halo keep: 1 hot pixel, 7×7 = 49 halo pixels, pre-notch values restored exactly',
      t.halo.cnt === 1 && t.halo.nHalo === 49 && t.halo.bad === 0,
      `cnt=${t.halo.cnt} nHalo=${t.halo.nHalo} bad=${t.halo.bad}`);
    check('T14 tile-differences25 ≡ generic kernel (scores to float rounding, same argmin)',
      t.align25.maxRel < 1e-5 && t.align25.argminMismatch === 0,
      `tiles=${t.align25.tiles} maxAbs=${t.align25.maxAbs?.toExponential(2)} `
        + `maxRel=${t.align25.maxRel?.toExponential(2)} argminMismatch=${t.align25.argminMismatch}`);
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
