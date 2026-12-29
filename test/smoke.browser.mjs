// Browser smoke test: compiles the WGSL module and runs a numerical end-to-end
// pipeline check in a WebGPU-capable Chrome (headless by default; CHROME_HEADFUL=1 for foreground).
//
// Usage: node test/smoke.browser.mjs        (starts its own server on :8123)
// Requires: Google Chrome at the default macOS path (override via CHROME_BIN).

import { createServer } from 'node:http';
import { readFile } from 'node:fs/promises';
import { extname, join, normalize } from 'node:path';
import { fileURLToPath } from 'node:url';
import { launchTestBrowser } from './browser.mjs';

const root = fileURLToPath(new URL('..', import.meta.url));
const port = 8123;

const MIME = {
  '.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8', '.wasm': 'application/wasm',
  '.json': 'application/json; charset=utf-8',
};

// static server (same semantics as server.mjs)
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

const browser = await launchTestBrowser({ windowSize: [900, 700] });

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
    const { alignMergeSpatial } = await import('/src/pipeline.js');
    const { performInspection } = await import('/src/inspect.js');
    const { alignmentVariationInRoi } = await import('/src/viz.js');
    const { writeDNG } = await import('/src/dng_writer.js');

    const { adapter, device } = await initGPU();
    const gpu = new GPUContext(device);
    gpu.setShaderModule(WGSL);
    const info = await gpu.module.getCompilationInfo();
    const errors = info.messages
      .filter((m) => m.type === 'error')
      .map((e) => `L${e.lineNum}:${e.linePos} ${e.message}`);
    if (errors.length) return { stage: 'wgsl-compile', errors };

    // ---- synthetic RGGB burst, 64x64, black level 64, white 1023 ----
    const W = 64, H = 64, BLACK = [64, 64, 64, 64], WHITE = 1023;
    const mkFrame = (dx = 0, dy = 0) => {
      const data = new Uint16Array(W * H);
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) {
          const cell = (y % 2) * 2 + (x % 2);
          // smooth gradient + slow 2D variation; samples are far from clipping
          const xs = Math.min(Math.max(x - dx, 0), W - 1);
          const ys = Math.min(Math.max(y - dy, 0), H - 1);
          const signal = 20 + 3.0 * xs + 2.0 * ys + 10 * Math.sin(xs * 0.35) * Math.cos(ys * 0.3);
          data[y * W + x] = Math.max(0, Math.min(WHITE - 1, Math.round(BLACK[cell] + signal)));
        }
      }
      return { width: W, height: H, data, blackLevel: BLACK, whiteLevel: WHITE, cfa: [0, 1, 1, 2], colorMatrix: [0.9505, 0, -0.0006, 0.3181, 0.7288, 0.0248, 0.0447, -0.0178, 0.9622], whiteBalance: [2.1, 1, 1.9, 1], orientation: 1, make: 'TestCam', model: 'PoC-1', name: `synth(${dx},${dy})` };
    };

    const opts = { tileSize: 16, searchDistance: 32, noiseReduction: 13 };

    // test 1: identical frames → output ≈ reference (weights saturate at 1, alignment is identity)
    const ref = mkFrame();
    const r1 = await alignMergeSpatial(gpu, [ref, mkFrame()], opts, null);
    let finite = true, maxDiffInterior = 0;
    const interior = { x0: 12, x1: W - 12, y0: 12, y1: H - 12 };
    for (let y = interior.y0; y < interior.y1; y++) {
      for (let x = interior.x0; x < interior.x1; x++) {
        const v = r1.pixels[y * W + x];
        if (!Number.isFinite(v)) finite = false;
        maxDiffInterior = Math.max(maxDiffInterior, Math.abs(v - ref.data[y * W + x]));
      }
    }

    // test 2: comp shifted by (2,1) → alignment should mostly undo it; output stays
    // close to ref (loose threshold: integer half-res alignment + warp blending)
    const r2 = await alignMergeSpatial(gpu, [ref, mkFrame(2, 1)], opts, null);
    let maxDiffShifted = 0, finite2 = true;
    for (let y = interior.y0; y < interior.y1; y++) {
      for (let x = interior.x0; x < interior.x1; x++) {
        const v = r2.pixels[y * W + x];
        if (!Number.isFinite(v)) finite2 = false;
        maxDiffShifted = Math.max(maxDiffShifted, Math.abs(v - ref.data[y * W + x]));
      }
    }
    // what an unaligned average would give on this gradient (shift error 2px * ~3/px)
    const unalignedBaseline = 2 * 3.0 + 1 * 2.0;

    // ---- tests 3-5: alignment inspection --------------------------------
    // Synthetic 128x128 burst with a textured subject region; comparison frames are
    // (a) identical, (b) shifted by a known (4, 2) sensor px, (c) wildly different noise.
    const WI = 128, HI = 128;
    // smooth gradient + multi-scale sines + deterministic high-frequency detail (like real
    // image texture — without the detail term, tile costs tie across shifts on a pure gradient)
    const texture = (x, y) => {
      const detail = (Math.sin(x * 12.9898 + y * 78.233) * 43758.5453) % 1;
      return 20 + 3.0 * x + 2.0 * y + 10 * Math.sin(x * 0.35) * Math.cos(y * 0.3) + 4 * Math.sin(x * 0.11 + y * 0.07) + 22 * detail;
    };
    const mkFrameI = (dx = 0, dy = 0, seed = 0) => {
      const data = new Uint16Array(WI * HI);
      for (let y = 0; y < HI; y++) {
        for (let x = 0; x < WI; x++) {
          const xs = Math.min(Math.max(x - dx, 0), WI - 1);
          const ys = Math.min(Math.max(y - dy, 0), HI - 1);
          const noise = seed ? ((Math.sin(x * 12.9898 + y * 78.233 + seed) * 43758.5453) % 1) * 12 : 0;
          data[y * WI + x] = Math.max(0, Math.min(WHITE - 1, Math.round(BLACK[(y % 2) * 2 + (x % 2)] + texture(xs, ys) + noise)));
        }
      }
      return { width: WI, height: HI, data, blackLevel: BLACK, whiteLevel: WHITE, cfa: [0, 1, 1, 2], colorMatrix: [0.9505, 0, -0.0006, 0.3181, 0.7288, 0.0248, 0.0447, -0.0178, 0.9622], whiteBalance: [2.1, 1, 1.9, 1], orientation: 1, make: 'TestCam', model: 'PoC-1', name: `synth(${dx},${dy},${seed})` };
    };
    // a frame with a locally displaced subject block (moving subject), aligned background:
    // the ROI alignment-variation score must distinguish it from rigidly shifted frames
    const mkSubject = () => {
      const f = mkFrameI();
      for (let y = 44; y < 84; y++) {
        for (let x = 44; x < 84; x++) {
          const cell = (y % 2) * 2 + (x % 2);
          f.data[y * WI + x] = Math.max(0, Math.min(WHITE - 1, Math.round(BLACK[cell] + texture(x - 6, y - 4))));
        }
      }
      f.name = 'subject';
      return f;
    };

    // order: ref (explicit refIdx 0), shifted by a known (4, 2) sensor px, identical, subject motion
    const burst = [mkFrameI(), mkFrameI(4, 2), mkFrameI(), mkSubject()];
    const session = await performInspection(gpu, burst, { tileSize: 16, searchDistance: 32, refIdx: 0 }, null);

    // T3: the shifted frame's alignment field should report ~(2, 1) level-0 px (= (4, 2)
    // sensor px) in the interior; border tiles legitimately differ (the synthetic shift is
    // clamped at the edges, so border tiles see unmoved content)
    const shifted = session.frame(1);
    const gw = session.tileInfo.w, gh = session.tileInfo.h;
    const interiorDx = [], interiorDy = [];
    for (let ty = 1; ty < gh - 1; ty++) {
      for (let tx = 1; tx < gw - 1; tx++) {
        const i = (ty * gw + tx) * 2;
        interiorDx.push(shifted.texels[i]);
        interiorDy.push(shifted.texels[i + 1]);
      }
    }
    interiorDx.sort((a, b) => a - b);
    interiorDy.sort((a, b) => a - b);
    const median = (arr) => arr.length % 2 ? arr[arr.length >> 1] : 0.5 * (arr[(arr.length >> 1) - 1] + arr[arr.length >> 1]);
    const meanDx = median(interiorDx);
    const meanDy = median(interiorDy);

    // T4: ROI alignment-variation score — near-rigid frames score low, noisy/shift-mismatched score high
    const roi = { x0: 0.25, y0: 0.25, x1: 0.75, y1: 0.75 };
    const vIdentical = session.alignmentVariation(2, roi);
    const vShifted = session.alignmentVariation(1, roi);
    const vSubject = session.alignmentVariation(3, roi);

    // T5: calibration — brightness match of the noisy frame should be ~unit (same exposure),
    // shared scale computed, warped thumbnail data present
    await session.calibrate(null);
    const matchNoisy = session.matchCache.get(3);
    const matchShifted = session.matchCache.get(1);

    // T6: render the shifted frame in each mode end-to-end (warped / difference / original)
    // — frame 1, whose alignment field is non-trivial (the identical frame's field is legitimately all-black)
    const renders = {};
    for (const mode of ['alignment', 'difference', 'original', 'warped', 'reference']) {
      const r = await session.renderFrame(1, {
        mode, alignmentScale: session.alignmentScale, outWidth: 64, outHeight: 64,
        diffGain: 4, diffWhiteOverride: null, matchExposure: true,
        subject: { kind: 'box', roi: { x0: 0.25, y0: 0.25, x1: 0.75, y1: 0.75 } },
      });
      const px = r.bitmap.rgba;
      let nonBlack = 0;
      for (let i = 0; i < px.length; i += 4) if (px[i] + px[i + 1] + px[i + 2] > 12) nonBlack++;
      renders[mode] = { nonBlackRatio: nonBlack / (px.length / 4), info: r.info };
    }

    // T6b: the Robustness (mask) view — each merge algorithm's keep/discard weights,
    // computed on demand from the session's retained grids. The bit-identical frame
    // (idx 2) must weight 1 everywhere in every algorithm; the displaced-subject frame
    // (idx 3) must lose weight somewhere; dims are per algorithm (quad grid / tile grid).
    const t6m = {};
    {
      const meanWeight = (b) => {
        let sum = 0;
        for (let i = 0; i < b.rgba.length; i += 4) sum += (b.rgba[i] + b.rgba[i + 1] + b.rgba[i + 2]) / 3;
        return sum / (b.rgba.length / 4) / 255;
      };
      for (const [algo, dims] of [['fast', '64×64'], ['hq', '10×10'], ['sr', '64×64']]) {
        const rId = await session.renderFrame(2, { mode: 'mask', algorithm: algo, noiseReduction: 13 });
        const rSub = await session.renderFrame(3, { mode: 'mask', algorithm: algo, noiseReduction: 13 });
        t6m[algo] = {
          dims: `${rId.bitmap.width}×${rId.bitmap.height}`, dimsOk: rId.bitmap.width === +dims.split('×')[0] && rId.bitmap.height === +dims.split('×')[1],
          identical: meanWeight(rId.bitmap), subject: meanWeight(rSub.bitmap), info: rId.info,
        };
      }
      const rRef = await session.renderFrame(0, { mode: 'mask', algorithm: 'fast', noiseReduction: 13 });
      t6m.ref = { mean: meanWeight(rRef.bitmap) };
    }

    // T6c: the alignment view must render the warp's exact bilinear field. Compare the
    // GPU bitmap against a CPU mirror of align_field_rgba8's math (warp_bayer's grid
    // coordinates and weights, box-average, flow wheel) at EVERY output pixel.
    const t6c = {};
    {
      const r = await session.renderFrame(1, { mode: 'alignment', alignmentScale: session.alignmentScale, outWidth: 128, outHeight: 96 });
      const ti = session.tileInfo;
      const halfTile = ti.downscale === 2 ? ti.tileSize : ti.downscale * ti.tileSize;
      const inW = session.width + 2 * session.padX, inH = session.height + 2 * session.padY;
      const texels = session.frame(1).texels;
      const shiftAt = (sx, sy) => {
        const xg = (sx + 0.5) / halfTile - 1, yg = (sy + 0.5) / halfTile - 1;
        const x0 = Math.min(((Math.max(0, Math.floor(xg)) + 0.1) | 0), ti.w - 1);
        const y0 = Math.min(((Math.max(0, Math.floor(yg)) + 0.1) | 0), ti.h - 1);
        const x1 = Math.max(Math.min(((Math.min(Math.ceil(xg), ti.w - 1) + 0.1) | 0), ti.w - 1), 0);
        const y1 = Math.max(Math.min(((Math.min(Math.ceil(yg), ti.h - 1) + 0.1) | 0), ti.h - 1), 0);
        const wx = ((sx % halfTile) + 0.5) / (2 * halfTile);
        const wy = ((sy % halfTile) + 0.5) / (2 * halfTile);
        const t = (gy, gx) => { const i = (gy * ti.w + gx) * 2; return [texels[i], texels[i + 1]]; };
        const a0 = t(y0, x0), a1 = t(y0, x1), a2 = t(y1, x0), a3 = t(y1, x1);
        return [
          (1 - wx) * (1 - wy) * a0[0] + wx * (1 - wy) * a1[0] + (1 - wx) * wy * a2[0] + wx * wy * a3[0],
          (1 - wx) * (1 - wy) * a0[1] + wx * (1 - wy) * a1[1] + (1 - wx) * wy * a2[1] + wx * wy * a3[1],
        ];
      };
      const rgba = r.bitmap.rgba;
      let maxDev = 0;
      for (let oy = 0; oy < r.bitmap.height; oy++) {
        for (let ox = 0; ox < r.bitmap.width; ox++) {
          const bx0 = Math.floor(ox * inW / r.bitmap.width);
          const bx1 = Math.max(Math.floor((ox + 1) * inW / r.bitmap.width), bx0 + 1);
          const by0 = Math.floor(oy * inH / r.bitmap.height);
          const by1 = Math.max(Math.floor((oy + 1) * inH / r.bitmap.height), by0 + 1);
          let sdx = 0, sdy = 0;
          for (let y = by0; y < by1; y++) {
            for (let x = bx0; x < bx1; x++) { const s = shiftAt(x, y); sdx += s[0]; sdy += s[1]; }
          }
          const dx = sdx / ((by1 - by0) * (bx1 - bx0)), dy = sdy / ((by1 - by0) * (bx1 - bx0));
          const hue = (Math.atan2(dy, dx) + Math.PI) / (2 * Math.PI);
          const mag = Math.min(Math.max(Math.hypot(dx, dy) / session.alignmentScale, 0), 1);
          const k = Math.floor(hue * 6), f = hue * 6 - k;
          let cr, cg, cb;
          if (k < 0.5) { cr = 1; cg = f; cb = 0; }
          else if (k < 1.5) { cr = 1 - f; cg = 1; cb = 0; }
          else if (k < 2.5) { cr = 0; cg = 1; cb = f; }
          else if (k < 3.5) { cr = 0; cg = 1 - f; cb = 1; }
          else if (k < 4.5) { cr = f; cg = 0; cb = 1; }
          else { cr = 1; cg = 0; cb = 1 - f; }
          const o = (oy * r.bitmap.width + ox) * 4;
          maxDev = Math.max(maxDev,
            Math.abs(rgba[o] - Math.round(255 * cr * mag)),
            Math.abs(rgba[o + 1] - Math.round(255 * cg * mag)),
            Math.abs(rgba[o + 2] - Math.round(255 * cb * mag)));
        }
      }
      t6c.maxDev = maxDev;
    }

    // T7: rendering the REFERENCE frame in difference mode (with brightness match + subject,
    // so subjectMatch/globalMatch run) must not clobber the retained reference plane — the
    // match helpers used to destroy the caller-owned refCropped buffer, blacking out every
    // subsequent render that reads it (reference/original modes, all further diff renders).
    const t7 = {};
    {
      const common = {
        alignmentScale: session.alignmentScale, outWidth: 64, outHeight: 64,
        diffGain: 4, diffWhiteOverride: null, matchExposure: true,
        subject: { kind: 'box', roi: { x0: 0.25, y0: 0.25, x1: 0.75, y1: 0.75 } },
      };
      const nb = (r) => {
        const px = r.bitmap.rgba;
        let n = 0;
        for (let i = 0; i < px.length; i += 4) if (px[i] + px[i + 1] + px[i + 2] > 12) n++;
        return n / (px.length / 4);
      };
      t7.refDiff = nb(await session.renderFrame(0, { mode: 'difference', ...common }));
      t7.refAfter = nb(await session.renderFrame(0, { mode: 'reference', ...common }));
      t7.origAfter = nb(await session.renderFrame(0, { mode: 'original', ...common }));
      t7.diffAfter = nb(await session.renderFrame(1, { mode: 'difference', ...common }));
      t7.warpedAfter = nb(await session.renderFrame(1, { mode: 'warped', ...common }));
    }

    // T8: merging with an inspection session's retained alignment grids must produce
    // pixel-identical output to a full align+merge — the grids are the exact texels
    // alignTextureEx computes, so reuse must only skip the pyramid search
    const t8 = {};
    let t9 = null;
    {
      const frames8 = [mkFrame(0, 0), mkFrame(2, 1), mkFrame(-1, 2)];
      const r8full = await alignMergeSpatial(gpu, frames8, opts, null);
      const session8 = await performInspection(gpu, frames8,
        { tileSize: opts.tileSize, searchDistance: opts.searchDistance, refIdx: 0 }, null);
      const prealigned = frames8.map((_, i) => {
        const f = session8.frameList.find((fr) => fr.idx === i);
        return f && !f.isRef ? { texels: f.texels, w: session8.tileInfo.w, h: session8.tileInfo.h } : null;
      });
      const t0 = performance.now();
      const r8reuse = await alignMergeSpatial(gpu, frames8, { ...opts, prealigned }, null);
      t8.reuseMs = performance.now() - t0;
      let maxDelta = 0;
      for (let i = 0; i < r8full.pixels.length; i++) {
        maxDelta = Math.max(maxDelta, Math.abs(r8full.pixels[i] - r8reuse.pixels[i]));
      }
      t8.identical = r8full.pixels.length === r8reuse.pixels.length && maxDelta === 0;
      t8.maxDelta = maxDelta;
      // Block-windowed merge (region-update path): pixels inside the rect
      // must be bit-identical to the full reuse merge.
      const blkRect8 = { x0: 8, y0: 8, x1: 40, y1: 40 };
      const r8block = await alignMergeSpatial(gpu, frames8, { ...opts, prealigned, blockRect: blkRect8 }, null);
      let blkDelta = 0;
      for (let y = blkRect8.y0; y < blkRect8.y1; y++) {
        for (let x = blkRect8.x0; x < blkRect8.x1; x++) {
          blkDelta = Math.max(blkDelta, Math.abs(r8full.pixels[y * W + x] - r8block.pixels[y * W + x]));
        }
      }
      t8.blockMaxDelta = blkDelta;
      // grid dims must line up with what the merge derives (otherwise warpWithGrid throws)
      t8.gridDims = `${session8.tileInfo.w}×${session8.tileInfo.h}`;

      // T9: the merged result can be rendered as a session view (the inspector's "Merged"
      // tab): flashraw-developed RGB (the fixture's warm as-shot WB must show as channel
      // spread), cached per output size and across selected frames
      session8.mergedResult = {
        pixels: r8reuse.pixels, width: r8reuse.width, height: r8reuse.height,
        dngBytes: await writeDNG(r8reuse.pixels, {
          width: r8reuse.width, height: r8reuse.height, blackLevel: BLACK, whiteLevel: WHITE,
          cfa: [0, 1, 1, 2], colorMatrix: [0.9505, 0, -0.0006, 0.3181, 0.7288, 0.0248, 0.0447, -0.0178, 0.9622],
          whiteBalance: [2.1, 1, 1.9, 1], orientation: 1, make: 'TestCam', model: 'PoC-1',
        }),
        blackLevel: BLACK, whiteLevel: WHITE,
        cfa: [0, 1, 1, 2], colorMatrix: [0.9505, 0, -0.0006, 0.3181, 0.7288, 0.0248, 0.0447, -0.0178, 0.9622],
        whiteBalance: [2.1, 1, 1.9, 1], orientation: 1, make: 'TestCam', model: 'PoC-1',
        count: frames8.length, name: 'synth',
      };
      const m1 = await session8.renderFrame(0, { mode: 'merged', outWidth: 32, outHeight: 32 });
      const m2 = await session8.renderFrame(1, { mode: 'merged', outWidth: 32, outHeight: 32 }); // cache hit
      const stats = (b) => {
        let litN = 0, colored = 0;
        for (let i = 0; i < b.rgba.length; i += 4) {
          if (b.rgba[i] + b.rgba[i + 1] + b.rgba[i + 2] > 12) litN++;
          const mx = Math.max(b.rgba[i], b.rgba[i + 1], b.rgba[i + 2]), mn = Math.min(b.rgba[i], b.rgba[i + 1], b.rgba[i + 2]);
          if (mx - mn > 10) colored++;
        }
        return { lit: litN / (b.rgba.length / 4), colored: colored / (b.rgba.length / 4) };
      };
      const st = stats(m1.bitmap);
      t9 = { lit: st.lit, colored: st.colored, cached: m1.bitmap === m2.bitmap, info: m1.info };
      session8.destroy();
    }
    session.destroy();

    // ---- T10-T14: frequency-domain merge (Burst Photo "Higher quality" port) ----
    const t10 = {};
    {
      const { alignMergeFrequencyDomain, deriveFrequencySetup, frequencyMergeParams } =
        await import('/src/merge_frequency.js');
      const { Plane } = await import('/src/pipeline.js');

      // T10a: geometry derivation matches the Swift padding math
      // (W=256, tile 32 → tileFactor 64 → pad_align 28 → pad_merge 12 → canvas 288 = 18 tiles)
      const fa = { tileSizeArray: [32, 16], nLevels: 2, downscaleFactorArray: [2, 2] };
      const f256 = deriveFrequencySetup(256, 256, fa);
      t10.geometry = f256;
      t10.geometryOk = f256.canvasW === 288 && f256.canvasH === 288 && f256.nTilesX === 18 && f256.padMergeX === 12;
      t10.paramsOk = (() => {
        const p = frequencyMergeParams(13);
        // robustness_rev = 0.5·(26.5-13) = 6.75 → 2^0.75, read = (2^3.25)^1.6, mmn = 1.3^4.25
        const eps = (a, b) => Math.abs(a - b) < 1e-9 * Math.max(1, b);
        return eps(p.robustnessNorm, Math.pow(2, 0.75))
          && eps(p.readNoise, Math.pow(Math.pow(2, 3.25), 1.6))
          && eps(p.maxMotionNorm, Math.pow(1.3, 4.25));
      })();

      // T10b: FFT pair — backward(forward(x)) == window·x on a 2×2-tile random plane
      {
        const TW = 16, TH = 16;
        const rgba = new Float32Array(TW * TH * 4);
        for (let i = 0; i < TW * TH * 4; i++) rgba[i] = 500 + 3000 * ((Math.sin(i * 12.9898) * 43758.5453) % 1);
        const inBuf = gpu.storageFromData('fft-in', rgba);
        const ftBuf = gpu.zeros('fft-ft', TW * 2 * TH * 16);
        const outBuf = gpu.zeros('fft-out', TW * TH * 16);
        gpu.dispatch('forward_fft',
          [{ buffer: inBuf }, { buffer: ftBuf }, { buffer: packUniforms(['i32', 'i32', 'i32', 'i32', 'f32'], [TW, TW * 2, 2, 2, 0]) }],
          [1, 1, 1]);
        gpu.dispatch('backward_fft',
          [{ buffer: ftBuf }, { buffer: outBuf }, { buffer: packUniforms(['i32', 'i32', 'i32', 'i32', 'f32'], [TW, TW * 2, 2, 2, 64]) }],
          [1, 1, 1]);
        await device.queue.onSubmittedWorkDone();
        const round = new Float32Array(await gpu.readBack(outBuf, TW * TH * 16));
        let maxErr = 0;
        const wv = (d) => 0.5 - 0.5 * Math.cos(Math.PI * (d + 0.5) / 4);
        for (let y = 0; y < TH; y++) for (let x = 0; x < TW; x++) {
          const w = wv(x % 8) * wv(y % 8);
          for (let ch = 0; ch < 4; ch++) {
            const i = (y * TW + x) * 4 + ch;
            maxErr = Math.max(maxErr, Math.abs(round[i] - w * rgba[i]));
          }
        }
        t10.fftRoundTrip = maxErr;
        inBuf.destroy(); ftBuf.destroy(); outBuf.destroy();
      }

      // T10c: place → rgba → bayer round trip preserves values
      {
        const SW = 64, SH = 64, CW = 96, CH = 96, OX = 12, OY = 20;
        const src = new Float32Array(SW * SH);
        for (let i = 0; i < src.length; i++) src[i] = 100 + ((i * 7919) % 900);
        const srcBuf = gpu.storageFromData('place-in', src);
        const canvas = new Plane(gpu.zeros('place-canvas', CW * CH * 4), CW, CH);
        gpu.dispatch('place_f32',
          [{ buffer: srcBuf }, { buffer: canvas.buf },
           { buffer: packUniforms(['i32', 'i32', 'i32', 'i32', 'i32', 'i32'], [SW, SH, CW, CH, OX, OY]) }],
          [Math.ceil(CW / 8), Math.ceil(CH / 8), 1]);
        const rgbaP = new Plane(gpu.zeros('place-rgba', CW * CH * 4), CW / 2, CH / 2);
        gpu.dispatch('convert_to_rgba',
          [{ buffer: canvas.buf }, { buffer: rgbaP.buf },
           { buffer: packUniforms(['i32', 'i32', 'i32'], [CW, CW / 2, CH / 2]) }],
          [Math.ceil(CW / 16), Math.ceil(CH / 16), 1]);
        const back = new Plane(gpu.zeros('place-back', CW * CH * 4), CW, CH);
        gpu.dispatch('convert_to_bayer',
          [{ buffer: rgbaP.buf }, { buffer: back.buf },
           { buffer: packUniforms(['i32'], [CW]) }],
          [Math.ceil(CW / 16), Math.ceil(CH / 16), 1]);
        await device.queue.onSubmittedWorkDone();
        const out = new Float32Array(await gpu.readBack(back.buf, CW * CH * 4));
        let maxErr = 0;
        for (let y = 0; y < SH; y++) for (let x = 0; x < SW; x++) {
          maxErr = Math.max(maxErr, Math.abs(out[(y + OY) * CW + (x + OX)] - src[y * SW + x]));
        }
        let zeroOk = true;
        for (let y = 0; y < CH; y++) for (let x = 0; x < CW; x++) {
          const inSrc = x >= OX && x < OX + SW && y >= OY && y < OY + SH;
          if (!inSrc && out[y * CW + x] !== 0) zeroOk = false;
        }
        t10.placeRgbaBayer = { maxErr, zeroOk };
        srcBuf.destroy(); canvas.buf.destroy(); rgbaP.buf.destroy(); back.buf.destroy();
      }

      // T11: full frequency merge — identical frames reproduce the reference
      // (tight on a constant image: only plumbing noise; the textured burst additionally
      // exercises Burst Photo's deconvolution sharpening, so it gets loose bounds)
      const flat = (v) => {
        const data = new Uint16Array(W * H);
        for (let i = 0; i < data.length; i++) data[i] = v;
        return { width: W, height: H, data, blackLevel: BLACK, whiteLevel: WHITE, name: `flat${v}` };
      };
      const rf = flat(800);
      const rFlat = await alignMergeFrequencyDomain(gpu, [rf, flat(800)], opts, null);
      let flatMax = 0;
      for (let y = 8; y < H - 8; y++) for (let x = 8; x < W - 8; x++) {
        flatMax = Math.max(flatMax, Math.abs(rFlat.pixels[y * W + x] - 800));
      }
      t10.flatIdentical = flatMax;

      const refF = mkFrame();
      const rIdent = await alignMergeFrequencyDomain(gpu, [refF, mkFrame()], opts, null);
      let identMax = 0, identSum = 0, identN = 0;
      for (let y = 8; y < H - 8; y++) for (let x = 8; x < W - 8; x++) {
        const d = Math.abs(rIdent.pixels[y * W + x] - refF.data[y * W + x]);
        identMax = Math.max(identMax, d); identSum += d; identN++;
      }
      t10.identical = { max: identMax, mean: identSum / identN };

      // T12: shifted comparison frame — the sub-pixel alignment must track it much
      // better than a no-alignment merge would (interior mean |diff|)
      const noAlign = (dx, dy) => {
        let sum = 0, n = 0;
        const f = mkFrame(dx, dy);
        for (let y = 8; y < H - 8; y++) for (let x = 8; x < W - 8; x++) {
          sum += Math.abs(f.data[y * W + x] - refF.data[y * W + x]); n++;
        }
        return sum / n;
      };
      const rShift = await alignMergeFrequencyDomain(gpu, [refF, mkFrame(2, 1)], opts, null);
      let shiftSum = 0, shiftN = 0, shiftMax = 0;
      for (let y = 8; y < H - 8; y++) for (let x = 8; x < W - 8; x++) {
        const d = Math.abs(rShift.pixels[y * W + x] - refF.data[y * W + x]);
        shiftSum += d; shiftN++; shiftMax = Math.max(shiftMax, d);
      }
      t10.shifted = { mean: shiftSum / shiftN, max: shiftMax, unalignedMean: noAlign(2, 1) };

      // T13: merging twice must be deterministic (read-modify-write kernels must not race)
      const rAgain = await alignMergeFrequencyDomain(gpu, [refF, mkFrame(2, 1)], opts, null);
      let drift = 0;
      for (let i = 0; i < rShift.pixels.length; i++) drift = Math.max(drift, Math.abs(rShift.pixels[i] - rAgain.pixels[i]));
      t10.deterministic = drift === 0;

      // T14: fresh alignment vs inspection-session grids → bit-identical output
      const framesF = [mkFrame(0, 0), mkFrame(2, 1), mkFrame(-1, 2)];
      const sessionF = await performInspection(gpu, framesF,
        { tileSize: opts.tileSize, searchDistance: opts.searchDistance, refIdx: 0 }, null);
      const grids = framesF.map((_, i) => {
        const f = sessionF.frameList.find((fr) => fr.idx === i);
        return f && !f.isRef ? { texels: f.texels, w: sessionF.tileInfo.w, h: sessionF.tileInfo.h } : null;
      });
      const rFresh = await alignMergeFrequencyDomain(gpu, framesF, opts, null);
      const rReuse = await alignMergeFrequencyDomain(gpu, framesF, { ...opts, prealigned: grids }, null);
      let reuseDelta = 0;
      for (let i = 0; i < rFresh.pixels.length; i++) reuseDelta = Math.max(reuseDelta, Math.abs(rFresh.pixels[i] - rReuse.pixels[i]));
      t10.reuseIdentical = reuseDelta === 0;
      sessionF.destroy();

      // T14b: striped streaming (frameLoader; CORE 32 / HALO 16 forced) on the
      // (2,1)-shifted burst — dims/length exact, tracks like the full merge,
      // and accurate AT the core seam (y=32), not just in band interiors.
      // The loader honours the {y0,y1} range (like main.js's OPFS range
      // read) and counts ranged loads; T17 below covers the full-frame
      // loader fallback path.
      {
        const framesSt = [mkFrame(), mkFrame(2, 1)];
        let rangedLoads = 0;
        const rSt = await alignMergeFrequencyDomain(gpu, framesSt,
          { ...opts, _stripCore: 32, _stripHalo: 16, frameLoader: async (slot, range) => {
            if (!range) return framesSt[slot];
            rangedLoads++;
            const f = framesSt[slot];
            return { ...f, height: range.y1 - range.y0, data: f.data.slice(range.y0 * W, range.y1 * W) };
          } }, null);
        let sum = 0, n = 0, max = 0, seamSum = 0, seamN = 0;
        for (let y = 8; y < H - 8; y++) for (let x = 8; x < W - 8; x++) {
          const d = Math.abs(rSt.pixels[y * W + x] - framesSt[0].data[y * W + x]);
          sum += d; n++; max = Math.max(max, d);
          if (Math.abs(y - 32) <= 3) { seamSum += d; seamN++; }
        }
        t10.striped = {
          w: rSt.width, h: rSt.height, len: rSt.pixels.length,
          mean: sum / n, max, seamMean: seamSum / seamN,
          unalignedMean: noAlign(2, 1),
          timingsOk: Array.isArray(rSt.timings.iterationsMs) && rSt.timings.iterationsMs.length === 4,
          freqOk: !!rSt.freq && rSt.freq.canvasW % 16 === 0,
          rangedLoads,
        };

        // OPFS streamed output (SR precedent): same striped merge with
        // outDir — pixels stay on disk, bytes identical to the resident
        // run, and writeDNGFromOpfs assembles a Bayer DNG from the file
        const dir = await navigator.storage.getDirectory();
        const framesOp = [mkFrame(), mkFrame(2, 1)];
        const rOp = await alignMergeFrequencyDomain(gpu, framesOp,
          { ...opts, _stripCore: 32, _stripHalo: 16, outDir: dir, frameLoader: async (slot) => framesOp[slot] }, null);
        const opPx = new Uint16Array(await rOp.outputFile.arrayBuffer());
        let mism = 0;
        for (let i = 0; i < rSt.pixels.length; i++) if (opPx[i] !== rSt.pixels[i]) mism++;
        const { writeDNGFromOpfs } = await import('/src/dng_writer.js');
        const blob = await writeDNGFromOpfs(rOp.outputFile, {
          width: W, height: H, blackLevel: BLACK, whiteLevel: WHITE, linear: false,
          cfa: [0, 1, 1, 2], colorMatrix: [0.9505, 0, -0.0006, 0.3181, 0.7288, 0.0248, 0.0447, -0.0178, 0.9622],
          whiteBalance: [2.1, 1, 1.9, 1], orientation: 1, make: 'TestCam', model: 'PoC-1',
        }, { compression: 'none' });
        const head = new Uint8Array(await blob.slice(0, 2).arrayBuffer());
        t10.striped.opfs = { pixelsNull: rOp.pixels === null, size: rOp.outputFile?.size, mismatches: mism };
        t10.striped.streamedDng = { size: blob.size, magic: head[0] };
      }
    }

    // ---- T15: super-resolution merge (Wronski 2019 port) ----
    const t15 = {};
    {
      const { alignMergeSuperres } = await import('/src/merge_superres.js');

      // T15a: identical frames at 1× — RGB output at W×H, each channel close to
      // the corresponding Bayer samples (the black pedestal is retained)
      const refS = mkFrame();
      const srOpts = { tileSize: 16, searchDistance: 32, zoom: 1 };
      const rs1 = await alignMergeSuperres(gpu, [refS, mkFrame()], srOpts, null);
      t15.dims1 = { w: rs1.width, h: rs1.height, len: rs1.pixels.length, rgbLen: W * H * 3 };
      let dSum = 0, dMax = 0, dN = 0, nonFinite = 0;
      const cellOf = (x, y) => (y % 2) * 2 + (x % 2);
      for (let y = 8; y < H - 8; y++) {
        for (let x = 8; x < W - 8; x++) {
          const cell = cellOf(x, y);
          const ch = cell === 0 ? 0 : cell === 3 ? 2 : 1; // RGGB: cell0=R, cells 1/2=G, cell3=B
          const expected = refS.data[y * W + x];
          const v = rs1.pixels[(y * W + x) * 3 + ch];
          if (!Number.isFinite(v)) nonFinite++;
          const d = Math.abs(v - expected);
          dSum += d; dMax = Math.max(dMax, d); dN++;
        }
      }
      t15.identical1x = { mean: dSum / dN, max: dMax, nonFinite };

      // T15b: deterministic across runs
      const rs1b = await alignMergeSuperres(gpu, [refS, mkFrame()], srOpts, null);
      let drift = 0;
      for (let i = 0; i < rs1.pixels.length; i++) drift = Math.max(drift, Math.abs(rs1.pixels[i] - rs1b.pixels[i]));
      t15.deterministic = drift === 0;
      // T15a2: a frame whose padded plane has NON-ZERO padding (the 64×64 frames
      // above pad to nothing, which hides plane-stride bugs). With identical frames
      // at 1× every output pixel has exactly one R and one B sample in its gather
      // window, so those channels must reproduce the reference's Bayer samples
      // bit-exactly; G averages up to three samples and only needs to stay close.
      const scene = (x, y) => 20 + 3.0 * x + 2.0 * y + 10 * Math.sin(x * 0.35) * Math.cos(y * 0.3) + 4 * Math.sin(x * 0.11 + y * 0.07)
        + 8 * Math.sin(x * 0.9) * Math.sin(y * 0.8);   // sub-pixel-sensitive mid frequencies
      // (run for RGGB and GBRG — the merge must honour the CFA uniforms)
      {
        const { deriveAlignmentSetup } = await import('/src/pipeline.js');
        const W2 = 100, H2 = 60;
        const setup = deriveAlignmentSetup(W2, H2, srOpts.tileSize, srOpts.searchDistance);
        t15.padded = { padX: setup.padX, padY: setup.padY, perCfa: {} };
        for (const cfa of [[0, 1, 1, 2], [1, 1, 2, 0]]) { // RGGB, GBRG
          const mkPad = () => {
            const data = new Uint16Array(W2 * H2);
            for (let y = 0; y < H2; y++) for (let x = 0; x < W2; x++) {
              const s = scene(x, y);
              data[y * W2 + x] = Math.max(0, Math.min(WHITE - 1, Math.round(BLACK[cellOf(x, y)] + s)));
            }
            return { width: W2, height: H2, data, blackLevel: BLACK, whiteLevel: WHITE, cfa, name: 'padded' };
          };
          const refP = mkPad();
          const rp = await alignMergeSuperres(gpu, [refP, mkPad()], srOpts, null);
          let maxRB = 0, sumG = 0, nG = 0;
          for (let y = 4; y < H2 - 4; y++) for (let x = 4; x < W2 - 4; x++) {
            const cell = cellOf(x, y);
            const ch = cfa[cell];
            const v = rp.pixels[(y * W2 + x) * 3 + ch];
            if (ch === 1) { sumG += Math.abs(v - refP.data[y * W2 + x]); nG++; }
            else maxRB = Math.max(maxRB, Math.abs(v - refP.data[y * W2 + x]));
          }
          t15.padded.perCfa[cfa.join('')] = { maxRB, meanG: sumG / nG };
        }
      }

      // T15g: kernel orientation — the narrow axis of Ω must be PERPENDICULAR to
      // the local edge (paper Fig. 7: anisotropy is what suppresses zipper
      // artifacts). A transposed Ω makes a wide-across / narrow-along kernel that
      // blurs across edges and lattice-locks the along-edge selection (the 2×
      // sawtooth/crosshatch seen on real bursts).
      {
        const n = 32;
        const mkGuide = (f) => {
          const g = new Float32Array(n * n * 4);
          // large amplitudes so λ1 ≫ d_tr and the anisotropic detail branch of
          // the kernel law is exercised (D → 0)
          for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) { g[(y * n + x) * 4 + 3] = f(x, y) * WHITE; }
          return gpu.storageFromData('sr-tensor-guide', g);
        };
        const out = gpu.zeros('sr-tensor-out', n * n * 16);
        const run = (guide) => {
          gpu.dispatch('sr_tensor',
            [{ buffer: guide }, { buffer: out },
             { buffer: packUniforms(['i32', 'i32', 'f32', 'f32', 'f32', 'f32', 'f32', 'f32', 'f32', 'f32'],
               [n, n, 0.25, 3.0, 0.71, 1.0, 4.0, 2.0, 0.0, 1.0]) }],   // w_min = 0: the raw law; grad_scale 1 (Bayer)
            [Math.ceil(n / 8), Math.ceil(n / 8), 1]);
        };
        // edge pixels: those with a dominant tensor eigenvalue well above the flat floor
        // expectedNarrow: unit vector along the gradient; avoid: pixels where the
        // forward-difference tensor is inherently ill-defined (grating crests)
        const oriented = async (expectedNarrow, avoid = () => false) => {
          const o = new Float32Array(await gpu.readBack(out, n * n * 16));
          let l1Max = 0;
          for (let i = 0; i < n * n; i++) { const xx = o[4 * i], yy = o[4 * i + 1], xy = o[4 * i + 2]; l1Max = Math.max(l1Max, 0.5 * (xx + yy + Math.hypot(yy - xx, 2 * xy))); }
          let worst = 0, checked = 0;
          for (let i = 0; i < n * n; i++) {
            const px = i % n, py = (i / n) | 0;
            if (px < 1 || px > n - 2 || py < 1 || py > n - 2) continue;   // clamped 3×3 window at the border
            if (avoid(px, py)) continue;
            const xx = o[4 * i], yy = o[4 * i + 1], xy = o[4 * i + 2];
            const help = Math.sqrt((yy - xx) ** 2 + 4 * xy * xy);
            const l2 = 0.5 * (xx + yy - help), l1 = 0.5 * (xx + yy + help);
            if (l1 < 1e-2 * l1Max || (l1 - l2) / (l1 + l2) < 0.5) continue;   // grating extrema / flat: undefined direction
            let ex, ey; // eigenvector for λ (smallest): (xx−λ) vx + xy vy = 0
            if (Math.abs(xy) > 1e-12 * Math.max(l1, 1e-20)) { ex = xy; ey = l2 - xx; } else { ex = xx < yy ? 1 : 0; ey = xx < yy ? 0 : 1; }
            const nrm = Math.hypot(ex, ey) || 1; ex /= nrm; ey /= nrm;
            const dot = Math.abs(ex * expectedNarrow[0] + ey * expectedNarrow[1]);
            worst = Math.max(worst, 1 - dot); checked++;
          }
          return { worst, checked };
        };
        // smooth sinusoidal gratings (period 16): a well-defined gradient
        // direction at every pixel, unlike a discrete 45° staircase whose corner
        // gradients see axis-aligned rungs
        const grating = (f) => mkGuide((x, y) => 0.5 + 0.3 * Math.sin(2 * Math.PI * f(x, y) / 16));
        run(grating((x) => x));                                         // vertical bands → gradient along x
        const vert = await oriented([1, 0]);
        run(grating((x, y) => y));                                      // horizontal bands → gradient along y
        const horiz = await oriented([0, 1]);
        // crests of sin(2π(x±y)/16) sit on x±y ≡ 4 (mod 8): the corner gradients
        // there straddle the crest and disagree in sign, so the orientation is
        // undefined by construction — exclude a 2-px band around them
        const crest = (k) => { const m = ((k - 4) % 8 + 8) % 8; return m <= 2 || m >= 6; };
        run(grating((x, y) => x + y));                                  // 45° bands → gradient along (1,1)/√2
        const diag = await oriented([Math.SQRT1_2, Math.SQRT1_2], (x, y) => crest(x + y));
        run(grating((x, y) => x - y));                                  // −45° bands → gradient along (1,−1)/√2
        const diag2 = await oriented([Math.SQRT1_2, -Math.SQRT1_2], (x, y) => crest(x - y));
        t15.orientation = { vert, horiz, diag, diag2 };
      }

      // T15h: noise-scale law — the GAT must be applied per raw sample BEFORE
      // quad averaging (reference: gat() then average_bayer_quads()). With the
      // correct per-sample model (4× the guide fit) the post-GAT guide has
      // σ = 0.5, so pure noise yields λ1 ≈ 1 and the kernel law's D lands in the
      // wide isotropic denoise regime. Underestimating the model 4× (equivalent
      // to GAT-ing the quad average with its own fit — the old behavior) leaves
      // guide noise at σ = 1, λ1 ≈ 4, D → 0: narrow, randomly-oriented kernels
      // that smear noise into topo-map contours on real bursts.
      {
        const Wg = 128, Hg = 128, WHITEg = 1023, v0 = 0.3;
        const alphaTrue = 1e-3, betaTrue = 1e-4;      // per-sample noise model
        // deterministic Gaussian noise with σ² = α_true·v + β_true at brightness v0
        let seed = 1234567;
        const rand = () => { seed = (seed * 1103515245 + 12345) & 0x7fffffff; return seed / 0x7fffffff; };
        const gauss = () => Math.sqrt(-2 * Math.log(rand() + 1e-12)) * Math.cos(2 * Math.PI * rand());
        const sigma = Math.sqrt(alphaTrue * v0 + betaTrue);
        const plane = new Float32Array(Wg * Hg);
        for (let i = 0; i < plane.length; i++) plane[i] = Math.max(0, (v0 + sigma * gauss()) * WHITEg);
        const pbuf = gpu.storageFromData('sr-gg-plane', plane);
        const gw2 = Wg / 2, gh2 = Hg / 2;
        const gg = gpu.zeros('sr-gg-out', gw2 * gh2 * 16);
        const om = gpu.zeros('sr-gg-omega', gw2 * gh2 * 16);
        const rggb = [0, 1, 1, 2];
        const guideUni = (a, b) => packUniforms(
          ['i32', 'i32', 'i32', 'i32', 'i32', 'i32', ...Array(2).fill('i32'), ...Array(36).fill('i32'), 'f32', 'f32', 'f32', 'i32'],
          [Wg, Hg, 0, 0, 2, 2, 0, 0, ...Array.from({ length: 36 }, (_, i) => rggb[i % 4]), a, b, WHITEg, 0]);   // block=period=2 (Bayer); lut_bins=0 → unit gains
        const dummyLut = gpu.storageFromData('sr-gg-lut', new Float32Array(4).fill(1));
        const tensorUni = packUniforms(['i32', 'i32', 'f32', 'f32', 'f32', 'f32', 'f32', 'f32', 'f32', 'f32'],
          [gw2, gh2, 0.25, 3.0, 0.71, 1.0, 4.0, 2.0, 0.0, 1.0]);   // w_min = 0: the raw law; grad_scale 1 (Bayer)
        const runScale = async (alphaS, betaS) => {
          gpu.dispatch('sr_guide_gat', [{ buffer: pbuf }, { buffer: gg }, { buffer: guideUni(alphaS, betaS) }, { buffer: dummyLut }], [gw2 / 8, gh2 / 8, 1]);
          gpu.dispatch('sr_tensor', [{ buffer: gg }, { buffer: om }, { buffer: tensorUni }], [gw2 / 8, gh2 / 8, 1]);
          const o = new Float32Array(await gpu.readBack(om, gw2 * gh2 * 16));
          const traces = [], ratios = [];
          for (let i = 0; i < gw2 * gh2; i++) {
            const xx = o[4 * i], yy = o[4 * i + 1], xy = o[4 * i + 2];
            const help = Math.hypot(yy - xx, 2 * xy);
            const k1s = 0.5 * (xx + yy - help), k2s = 0.5 * (xx + yy + help);   // squared kernel widths
            traces.push((xx + yy) / 2);
            ratios.push(k2s / Math.max(k1s, 1e-12));
          }
          const med = (a) => { const s = a.slice().sort((p, q) => p - q); return s[s.length >> 1]; };
          return { medTrace: med(traces), medRatio: med(ratios) };
        };
        const good = await runScale(alphaTrue, betaTrue);              // correct per-sample model
        const bad = await runScale(alphaTrue / 4, betaTrue / 4);       // 4× underestimated (old scale)
        // correct: near-isotropic (median k2²/k1² ≤ 2.5) and at least as wide
        // as the mis-scaled variant; wrong (D → 0 detail branch): extreme
        // random anisotropy from the 4-sample tensor, median ratio ≥ 4
        t15.noiseScale = { good, bad };
      }

      // T15i: the Noise reduction select drives the SR kernel scale — NR 13 (the
      // default) reproduces the paper's tuned widths; effective widths shrink/grow
      // symmetrically around it (2^((NR−13)/10)) for BOTH branches of the law.
      // k_detail carries the scale; k_denoise is a ratio under it, so the
      // effective denoise width is their product.
      {
        const base = rs1.kernelParams;
        const lo = (await alignMergeSuperres(gpu, [refS, mkFrame()], { ...srOpts, noiseReduction: 0 }, null)).kernelParams;
        const hi = (await alignMergeSuperres(gpu, [refS, mkFrame()], { ...srOpts, noiseReduction: 23 }, null)).kernelParams;
        t15.nrScale = {
          base_kd: base.k_detail, lo_kd: lo.k_detail, hi_kd: hi.k_detail,
          base_kn: base.k_denoise, lo_kn: lo.k_denoise, hi_kn: hi.k_denoise,
          base_dn: base.k_detail * base.k_denoise,
          lo_dn: lo.k_detail * lo.k_denoise, hi_dn: hi.k_detail * hi.k_denoise,
        };
      }

      // T15j: the kernel σ floor (KERNEL_SIGMA_MIN). NR 0 drives k_detail to
      // 0.1015 → 0.05 px across coherent edges, where exp(−d²/2σ²) underflows
      // for every neighbor and a channel is left without support whenever the
      // frames' nearest sites share a color (complementary-color lattice).
      // (a) every Ω texel has both eigenvalues ≥ σ_min²;
      // (b) at 1× the center-color channel of an R or B site is still bit-exact:
      //     the output grid sits on sensor-pixel CORNERS (output ox ↔ scene ox),
      //     so the 3×3 window holds exactly one R/B sample (a G site shares its
      //     corner with a diagonal G at the same distance → their mean, which is
      //     the least interpolation a Bayer mosaic allows);
      // (c) at 2× every output channel is a convex combination of that color's
      //     samples in the gather window — a zero-support channel emits 0,
      //     outside [min, max].
      {
        const rN0 = await alignMergeSuperres(gpu, [refS, mkFrame()], { ...srOpts, noiseReduction: 0, debug: true }, null);
        let maxD = 0, checkedRB = 0;
        const cellOf0 = (x, y) => (y % 2) * 2 + (x % 2);
        for (let y = 2; y < H - 2; y++) for (let x = 2; x < W - 2; x++) {
          const cell = cellOf0(x, y);
          if (cell === 1 || cell === 2) continue;   // G: two corner-sharing G sites
          const ch = cell === 0 ? 0 : 2;
          checkedRB++;
          maxD = Math.max(maxD, Math.abs(rN0.pixels[(y * W + x) * 3 + ch] - refS.data[y * W + x]));
        }
        t15.nr0Exact = { maxD, checkedRB };
        const om = rN0.debug.omega;
        let minEig = Infinity;
        for (let i = 0; i < om.length; i += 4) {
          const tr = om[i] + om[i + 1];
          const det = om[i] * om[i + 1] - om[i + 2] * om[i + 2];
          const eig = 0.5 * (tr - Math.sqrt(Math.max(tr * tr - 4 * det, 0)));
          minEig = Math.min(minEig, eig);
        }
        t15.nr0MinEig = minEig;

        const rN0z2 = await alignMergeSuperres(gpu, [refS, mkFrame()], { ...srOpts, zoom: 2, noiseReduction: 0 }, null);
        let outOfRange = 0, checked = 0;
        const chOf = (x, y) => { const c = cellOf0(x, y); return c === 0 ? 0 : c === 3 ? 2 : 1; };
        for (let oy = 2; oy < rN0z2.height - 3; oy++) for (let ox = 2; ox < rN0z2.width - 3; ox++) {
          const cj = Math.floor(ox / 2 - 0.25), ci = Math.floor(oy / 2 - 0.25);
          for (let ch = 0; ch < 3; ch++) {
            let lo = Infinity, hi = -Infinity;
            for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
              if (chOf(cj + dx, ci + dy) !== ch) continue;
              const v = refS.data[(ci + dy) * W + (cj + dx)];
              lo = Math.min(lo, v); hi = Math.max(hi, v);
            }
            const o = rN0z2.pixels[(oy * rN0z2.width + ox) * 3 + ch];
            checked++;
            if (o < lo - 1 || o > hi + 1) outOfRange++;
          }
        }
        t15.nr0Zoom2Support = { outOfRange, checked };
      }

      // T15c: subpixel flow — a comp frame sampled at a (−0.5, −0.5) sensor-px
      // offset must yield a refined flow of ≈ (+0.25, +0.25) level-0 px (the
      // integer pyramid search alone cannot see sub-pixel shifts)
      const mkShiftFrame = (ox, oy) => {
        const data = new Uint16Array(W * H);
        for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
          data[y * W + x] = Math.max(0, Math.min(WHITE - 1, Math.round(BLACK[cellOf(x, y)] + scene(x - ox, y - oy))));
        }
        return { width: W, height: H, data, blackLevel: BLACK, whiteLevel: WHITE, cfa: [0, 1, 1, 2], name: `shift(${ox},${oy})` };
      };
      const rsHalf = await alignMergeSuperres(gpu, [mkShiftFrame(0, 0), mkShiftFrame(0.5, 0.5)], srOpts, null);
      const fl = rsHalf.flows[0];
      const med = (arr) => { const s = [...arr].sort((a, b) => a - b); return s[s.length >> 1]; };
      const mfx = [], mfy = [];
      for (let k = 0; k < fl.texels.length; k += 2) { mfx.push(fl.texels[k]); mfy.push(fl.texels[k + 1]); }
      t15.subpixelFlow = { mx: med(mfx), my: med(mfy) };

      // T15d: 2× zoom — dims double and the merged result tracks a known
      // sub-pixel-shifted burst closer than a bilinear upscale of the reference
      const z = 2;
      const rs2 = await alignMergeSuperres(gpu, [mkShiftFrame(0, 0), mkShiftFrame(0.5, 0.5)], { ...srOpts, zoom: z }, null);
      t15.dims2 = { w: rs2.width, h: rs2.height };
      // ground-truth green signal at each output site's scene position
      const sceneAt = (xo, oy2) => scene((xo + 0.5) / z - 0.5, (oy2 + 0.5) / z - 0.5);
      let srErr = 0, srN = 0;
      for (let y = 16; y < rs2.height - 16; y++) {
        for (let x = 16; x < rs2.width - 16; x += 2) { // green channel every other px is plenty
          const v = rs2.pixels[(y * rs2.width + x) * 3 + 1];
          srErr += Math.abs(v - BLACK[1] - sceneAt(x, y)); srN++; // output keeps the black pedestal
        }
      }
      srErr /= srN;
      // bilinear upscale of the reference green (nearest same-color samples per site →
      // use the raw reference, bilinear in x then y on the R-grid would mix colors, so
      // compare against nearest-neighbor upscale of green samples — the honest baseline
      let nnErr = 0;
      for (let y = 16; y < rs2.height - 16; y++) {
        for (let x = 16; x < rs2.width - 16; x += 2) {
          const sx = Math.min(W - 1, Math.max(0, Math.round((x + 0.5) / z - 0.5)));
          const sy = Math.min(H - 1, Math.max(0, Math.round((y + 0.5) / z - 0.5)));
          nnErr += Math.abs(refS.data[sy * W + sx] - BLACK[cellOf(sx, sy)] - sceneAt(x, y));
        }
      }
      nnErr /= srN;
      t15.zoom2 = { srErr, nnErr };

      // T15d2: fractional zooms (1.4× / 1.5×) — dims are round(W·z), the
      // merge still tracks the true scene at (o+0.5)/z−0.5 and beats NN
      t15.fracZoom = {};
      for (const zf of [1.4, 1.5]) {
        const rsZ = await alignMergeSuperres(gpu, [mkShiftFrame(0, 0), mkShiftFrame(0.5, 0.5)], { ...srOpts, zoom: zf }, null);
        const ow = rsZ.width, oh = rsZ.height;
        let e = 0, ne = 0, n = 0, nf = 0;
        for (let y = 16; y < oh - 16; y++) {
          for (let x = 16; x < ow - 16; x += 2) {
            const sx = (x + 0.5) / zf - 0.5, sy = (y + 0.5) / zf - 0.5;
            const v = rsZ.pixels[(y * ow + x) * 3 + 1];
            if (!Number.isFinite(v)) nf++;
            e += Math.abs(v - BLACK[1] - scene(sx, sy)); n++;
            const nx = Math.min(W - 1, Math.max(0, Math.round(sx))), ny = Math.min(H - 1, Math.max(0, Math.round(sy)));
            ne += Math.abs(refS.data[ny * W + nx] - BLACK[cellOf(nx, ny)] - scene(sx, sy));
          }
        }
        t15.fracZoom[zf] = { w: ow, h: oh, expW: Math.round(W * zf), expH: Math.round(H * zf), srErr: e / n, nnErr: ne / n, nonFinite: nf, zoomEcho: rsZ.zoom };
      }

      // T15d3: striped streaming (frameLoader) at a fractional zoom — dims
      // round(W·z)×round(H·z), finite, and accurate AT the band seams (the
      // yPhase lattice correction), not just in band interiors
      {
        const zf = 1.4;
        const framesSt = [mkShiftFrame(0, 0), mkShiftFrame(0.5, 0.5)];
        const rsSt = await alignMergeSuperres(gpu, framesSt,
          { ...srOpts, zoom: zf, _stripCore: 32, _stripHalo: 16, frameLoader: async (slot) => framesSt[slot] }, null);
        const ow = rsSt.width, oh = rsSt.height;
        const seamRow = Math.round(32 * zf); // first output row of band 2's core
        let e = 0, n = 0, se = 0, sn = 0, nf2 = 0;
        for (let y = 16; y < oh - 16; y++) {
          for (let x = 16; x < ow - 16; x += 2) {
            const sx = (x + 0.5) / zf - 0.5, sy = (y + 0.5) / zf - 0.5;
            const v = rsSt.pixels[(y * ow + x) * 3 + 1];
            if (!Number.isFinite(v)) nf2++;
            const d = Math.abs(v - BLACK[1] - scene(sx, sy));
            e += d; n++;
            if (Math.abs(y - seamRow) <= 3) { se += d; sn++; }
          }
        }
        t15.fracStriped = { w: ow, h: oh, expW: Math.round(W * zf), expH: Math.round(H * zf), srErr: e / n, seamErr: sn ? se / sn : null, nonFinite: nf2, len: rsSt.pixels.length, expLen: ow * oh * 3 };
      }

      // T15e: a wildly noisy comparison frame must not poison the merge (finite output)
      const noisy = mkFrame(2, 1);
      for (let i = 0; i < noisy.data.length; i++) {
        noisy.data[i] = Math.max(0, Math.min(WHITE - 1, noisy.data[i] + Math.round(((Math.sin(i * 12.9898) * 43758.5453) % 1) * 300)));
      }
      const rsN = await alignMergeSuperres(gpu, [refS, noisy], srOpts, null);
      let nf = 0;
      for (let i = 0; i < rsN.pixels.length; i++) if (!Number.isFinite(rsN.pixels[i])) nf++;
      t15.noisyFinite = nf;

      // T15f: inspection-grid reuse == fresh alignment (bit-identical), like the
      // other two pipelines
      const framesS = [mkFrame(0, 0), mkFrame(2, 1), mkFrame(-1, 2)];
      const sessionS = await performInspection(gpu, framesS,
        { tileSize: srOpts.tileSize, searchDistance: srOpts.searchDistance, refIdx: 0 }, null);
      const gridsS = framesS.map((_, i) => {
        const f = sessionS.frameList.find((fr) => fr.idx === i);
        return f && !f.isRef ? { texels: f.texels, w: sessionS.tileInfo.w, h: sessionS.tileInfo.h } : null;
      });
      const rSrFresh = await alignMergeSuperres(gpu, framesS, srOpts, null);
      const rSrReuse = await alignMergeSuperres(gpu, framesS, { ...srOpts, prealigned: gridsS }, null);
      let srReuseDelta = 0;
      for (let i = 0; i < rSrFresh.pixels.length; i++) srReuseDelta = Math.max(srReuseDelta, Math.abs(rSrFresh.pixels[i] - rSrReuse.pixels[i]));
      t15.reuseIdentical = srReuseDelta === 0;
      t15.snr = rs1.noise.snr;

      // T15-reg: SR alignment regularization toggles (smoothness prior,
      // slope robustness, high-pass alignment, exposure compensation, LK
      // damping) — each alone and all together must produce finite output
      // and finite flows on the shifted burst.
      t15.reg = {};
      for (const [name, extra] of [
        ['slope', { srSlopeRobustness: true }],
        ['no-jacobian', { srDisableJacobian: true }],
        ['hf-before', { srHfMerge: true, srHfBlur: '4', srHfWhen: 'before' }],
        ['hf-after', { srHfMerge: true, srHfBlur: '4', srHfWhen: 'after' }],
        ['hf-recombine', { srHfMerge: true, srHfBlur: '4', srHfWhen: 'after', srHfRecombine: true }],
        ['hf-box-large', { srHfMerge: true, srHfBlur: '32', srHfKernel: 'box', srHfWhen: 'before', srHfRecombine: true }],
        ['all', { srSlopeRobustness: true, srDisableJacobian: true, srHfMerge: true, srHfWhen: 'after' }],
      ]) {
        const r = await alignMergeSuperres(gpu, framesS, { ...srOpts, ...extra }, null);
        let bad = 0;
        for (const v of r.pixels) if (!Number.isFinite(v)) bad++;
        for (const f of r.flows) for (const v of f.texels) if (!Number.isFinite(v)) bad++;
        t15.reg[name] = bad;
      }

      // T15k: per-frame merge diagnostics (payload.srDiagnostics — the inspector's
      // Contribution / Weights / Σ Weights views). The 64-px frames are narrower than
      // the 1024 diagnostic-width target → D = 1, so the planes are exact readbacks
      // of the merge accumulators: the per-frame planes must re-sum to the stored
      // totals, and Σ num / Σ den must reproduce the merged output. The two frames
      // of rs1 are IDENTICAL (zero flow, robustness 1 on both) → every frame must
      // carry exactly half the total weight per channel.
      const dg = rs1.srDiagnostics;
      t15.diag = null;
      if (dg) {
        const nT = dg.w * dg.h;
        const sumDen = new Float64Array(nT * 4);
        const sumNum = new Float64Array(nT * 4);
        let denMin = Infinity, nonFiniteDg = 0;
        for (const fr of dg.frames) {
          for (let i = 0; i < nT * 4; i++) {
            sumDen[i] += fr.den[i]; sumNum[i] += fr.num[i];
            if (!Number.isFinite(fr.num[i]) || !Number.isFinite(fr.den[i])) nonFiniteDg++;
            if (fr.den[i] < denMin) denMin = fr.den[i];
          }
        }
        let denResidual = 0, ratioErr = 0, ratioN = 0;
        for (let i = 0; i < nT * 4; i++) denResidual = Math.max(denResidual, Math.abs(sumDen[i] - dg.totalDen[i]));
        // Σnum/Σden vs the output: interior texels where all 3 channels have support
        for (let y = 8; y < dg.h - 8; y++) {
          for (let x = 8; x < dg.w - 8; x++) {
            const t = (y * dg.w + x) * 4;
            let ok = true;
            for (let c = 0; c < 3; c++) if (dg.totalDen[t + c] < 1e-6) ok = false;
            if (!ok) continue;
            for (let c = 0; c < 3; c++) {
              const v = sumNum[t + c] / dg.totalDen[t + c];
              const p = rs1.pixels[(y * rs1.width + x) * 3 + c];
              ratioErr = Math.max(ratioErr, Math.abs(v - p));
              ratioN++;
            }
          }
        }
        const half = dg.frames[1];
        let halfErr = 0;
        for (let i = 0; i < nT * 3; i++) halfErr = Math.max(halfErr, Math.abs(half.den[i] * 2 - dg.totalDen[i]));
        t15.diag = {
          framesN: dg.frames.length, w: dg.w, h: dg.h, D: dg.D,
          nonFiniteDg, denMin, denResidual, ratioErr, ratioN, halfErr,
          whites: dg.white, totalGe0: denMin >= 0,
        };
      }

      // T15l: the inspector's full-resolution recompute (zoomed diagnostics views)
      // must reproduce the merge's own accumulators exactly — rebuilt Ω, retained
      // refined flows, rebuilt robustness. At 64 px the overview planes are D = 1
      // (already full resolution), so the fit (overview) and zoomed (recomputed)
      // weights renders must agree to the byte.
      try {
        const framesL = [refS, mkFrame()];
        const sessionL = await performInspection(gpu, framesL,
          { tileSize: srOpts.tileSize, searchDistance: srOpts.searchDistance, refIdx: 0 }, null);
        sessionL.mergedResult = {
          width: rs1.width, height: rs1.height, crop: null,
          kernelParams: rs1.kernelParams,
          mergeContext: { frameIndices: framesL.map((_, i) => i), zoom: 1 },
          srDiagnostics: rs1.srDiagnostics,
        };
      const checkPair = async (key, idx, mode) => {
        const fit = await sessionL.renderFrame(idx, { mode, outWidth: 64, outHeight: 64, alignmentScale: 4 });
        const hi = await sessionL.renderFrame(idx, { mode, outWidth: 64, outHeight: 64, alignmentScale: 4, crop: { x: 0, y: 0, w: 1, h: 1 } });
        let maxDiff = 0;
        for (let i = 0; i < fit.bitmap.rgba.length; i++) maxDiff = Math.max(maxDiff, Math.abs(fit.bitmap.rgba[i] - hi.bitmap.rgba[i]));
        t15[key] = {
          maxDiff,
          hiIsHiRes: hi.info.includes('full-resolution recompute'),
          fitIsOverview: fit.info.includes('overview plane'),
          hiNonBlack: [...hi.bitmap.rgba.filter((_, i) => i % 4 !== 3)].some((v) => v > 0),
        };
      };
      await checkPair('hires', 1, 'weights');            // comparison frame (the original T15l)
      await checkPair('hiresRef', 0, 'weights');         // slot 0: zero-grid binding (createBindGroup bug)
      await checkPair('hiresSumWeights', 1, 'sumweights'); // all-frame band accumulation
      sessionL.destroy();
      } catch (err) {
        // keep already-collected pair results; tag the failure on whichever key is missing
        t15.hires = t15.hires || {};
        t15.hires.error = String(err && err.stack || err);
        for (const k of ['hires', 'hiresRef', 'hiresSumWeights']) if (!t15[k]) t15[k] = { error: t15.hires.error };
      }

      // T15m: the gather's area (Jacobian) factor — sr_merge's den must equal an
      // independent JS reimplementation of the weighted gather × clamped det(I + ∇flow):
      // uniform flow (area ≡ 1), a compression ramp (area 0.25 exactly), a folded ramp
      // (det < 0 → clamped to SR_AREA_MIN), and a stretch ramp (det 1.75 → clamped to
      // SR_AREA_MAX = 1: stretch never upweights). Validates the gradient math, scales,
      // uniform packing and both clamps end to end.
      try {
        const { srMergeDispatch, SR_AREA_MIN, SR_AREA_MAX } = await import('/src/merge_superres.js');
        const { Plane } = await import('/src/pipeline.js');
        const W = 32, H = 32, OUT = 64, guideN = 16 * 16;
        const cfa = [0, 1, 1, 2];
        const plane = { buf: gpu.storageFromData('t15m-plane', new Float32Array(W * H).fill(500)) };
        const mkFill = (x, y, z) => { const a = new Float32Array(guideN * 4); for (let i = 0; i < guideN; i++) { a[i * 4] = x; a[i * 4 + 1] = y; a[i * 4 + 2] = z; a[i * 4 + 3] = 0; } return a; };
        const omega = { buf: gpu.storageFromData('t15m-omega', mkFill(0.0625, 0.0625, 0)) };
        const rob = { buf: gpu.storageFromData('t15m-rob', mkFill(1, 1, 1)) };
        const p = { W, H, padX: 0, padY: 0, outW: OUT, zoom: 2, nTilesX: 2, nTilesY: 2,
          tileSensor: 16, downscale: 6, guideW: 16, guideH: 16, isRef: 0, mosaic: 2,
          cfa, radius: 1, x0: 0, x1: OUT };
        const runCase = async (corners, extra = {}) => {
          const grid = { buf: gpu.storageFromData('t15m-grid', corners) };
          const num = new Plane(gpu.zeros('t15m-num', OUT * OUT * 16), OUT, OUT);
          const den = new Plane(gpu.zeros('t15m-den', OUT * OUT * 16), OUT, OUT);
          srMergeDispatch(gpu, plane, grid, omega, rob, num, den, { ...p, ...extra }, { y0: 0, y1: OUT });
          const denF = new Float32Array(await gpu.readBack(den.buf, OUT * OUT * 16));
          num.buf.destroy(); den.buf.destroy(); grid.buf.destroy();
          return denF;
        };
        const mk = (ax, ay, bx, by, cx, cy, dx, dy) => new Float32Array([ax, ay, bx, by, cx, cy, dx, dy]);
        // corner X values are in L0 px; the per-sensor gradient = coef·downscale/ts.
        // −2 l0 → −0.75/sensor → area 0.25; −8 l0 → −3/sensor → det −2 → clamp.
        const denA = await runCase(mk(0, 0, 0, 0, 0, 0, 0, 0));      // uniform flow → area ≡ 1
        const denB = await runCase(mk(0, 0, -2, 0, 0, 0, -2, 0));    // sensor ∂Fx/∂sx = −0.75 → area 0.25
        const denC = await runCase(mk(0, 0, -8, 0, 0, 0, -8, 0));    // det = −2 → clamped to min
        const denD = await runCase(mk(0, 0, 2, 0, 0, 0, 2, 0));      // det = 1.75 → clamped to SR_AREA_MAX (1)
        // disabled correction (srDisableJacobian): bounds pinned to 1 → the
        // compress/fold ramps keep full weight (area ≡ 1, like uniform flow)
        const noArea = { areaMin: 1, areaMax: 1 };
        const denNoJacB = await runCase(mk(0, 0, -2, 0, 0, 0, -2, 0), noArea);
        const denNoJacC = await runCase(mk(0, 0, -8, 0, 0, 0, -8, 0), noArea);
        // independent JS gather (R channel: cfa sites at (even,even); Ω = 0.0625·I → z = 8·d²)
        const ref = (coef, area) => {
          const out = new Float32Array(OUT * OUT);
          for (let oy = 0; oy < OUT; oy++) {
            const sy = (oy + 0.5) / 2 - 0.5;
            for (let ox = 0; ox < OUT; ox++) {
              const sx = (ox + 0.5) / 2 - 0.5;
              const gu = Math.min(Math.max((sx + 0.5) / 16 - 1, 0), 1);
              const mx = sx + coef * 6 * gu, my = sy;
              let s = 0;
              const ci = Math.floor(my), cj = Math.floor(mx);
              for (let di = -1; di <= 1; di++) for (let dj = -1; dj <= 1; dj++) {
                const iy = ci + di, ix = cj + dj;
                if (iy < 0 || iy >= H || ix < 0 || ix >= W) continue;
                if (((iy % 2) * 2 + (ix % 2)) !== 0) continue;
                const dx = ix + 0.5 - mx, dy = iy + 0.5 - my;
                s += Math.exp(-8 * (dx * dx + dy * dy));
              }
              out[oy * OUT + ox] = area * s;
            }
          }
          return out;
        };
        const maxRel = (den, expected) => {
          let m = 0;
          for (let i = 0; i < OUT * OUT; i++) { const r = expected[i]; if (r > 1e-6) m = Math.max(m, Math.abs(den[i * 4] - r) / r); }
          return m;
        };
        t15.area = {
          uniform: +maxRel(denA, ref(0, 1)).toFixed(6),
          compress: +maxRel(denB, ref(-2, 0.25)).toFixed(6),
          folded: +maxRel(denC, ref(-8, SR_AREA_MIN)).toFixed(6),
          stretch: +maxRel(denD, ref(2, SR_AREA_MAX)).toFixed(6),
          disabledCompress: +maxRel(denNoJacB, ref(-2, 1)).toFixed(6),
          disabledFolded: +maxRel(denNoJacC, ref(-8, 1)).toFixed(6),
          areaMin: SR_AREA_MIN,
          areaMax: SR_AREA_MAX,
        };
      } catch (err) {
        t15.area = { error: String(err && err.stack || err).slice(0, 300) };
      }

      // T15n: non-zero alignment padding (padX, padY) in sr_robust + sr_merge flow
      // grid lookups — tile (1, 1) sits at padded sensor (2·tileSensor, 2·tileSensor)
      // = unpadded (16, 16) when padX = padY = tileSensor = 16.
      try {
        const { srMergeDispatch } = await import('/src/merge_superres.js');
        const { Plane } = await import('/src/pipeline.js');
        const Wp = 32, Hp = 32, padX = 16, padY = 16, tileSensor = 16, downscale = 2;
        const ntx = 3, nty = 3, block = 2, gw = Wp / block, gh = Hp / block;
        const cfa = [0, 1, 1, 2];
        // tiles with tx >= 1 && ty >= 1 have flow = (1, 0) l0-px (= +2 sensor px);
        // border tiles (tx == 0 || ty == 0) have (0, 0).
        const flowArr = new Float32Array(ntx * nty * 2);
        for (let ty = 1; ty < nty; ty++) for (let tx = 1; tx < ntx; tx++) {
          flowArr[(ty * ntx + tx) * 2] = 1.0;
        }
        const flowBuf = gpu.storageFromData('t15n-flow', flowArr);
        const sArr = new Float32Array(ntx * nty * 2);
        for (let i = 0; i < ntx * nty; i++) sArr[i * 2] = 1.0;
        const sBuf = gpu.storageFromData('t15n-s', sArr);
        // refMeans has a bright Gaussian bump at unpadded (16, 16) (guide (8, 8));
        // compMeans has the matching bump at (18, 16) (guide (9, 8)) — only aligned
        // when sr_robust adds padX/padY to look up tile (1, 1)'s (1, 0) l0-px shift.
        const mkMeans = (cx) => {
          const a = new Float32Array(gw * gh * 4);
          for (let y = 0; y < gh; y++) for (let x = 0; x < gw; x++) {
            const v = 500 + 2000 * Math.exp(-((x - cx) ** 2 + (y - 8) ** 2) / 2);
            const i = (y * gw + x) * 4;
            a[i] = v; a[i + 1] = v; a[i + 2] = v; a[i + 3] = v;
          }
          return a;
        };
        const refM = gpu.storageFromData('t15n-refm', mkMeans(8));
        const refV = gpu.storageFromData('t15n-refv', new Float32Array(gw * gh * 4).fill(10));
        const movM = gpu.storageFromData('t15n-movm', mkMeans(9));
        const robOut = new Plane(gpu.zeros('t15n-rob', gw * gh * 16), gw, gh);
        gpu.dispatch('sr_robust',
          [{ buffer: refM }, { buffer: refV }, { buffer: movM }, { buffer: flowBuf }, { buffer: sBuf }, { buffer: robOut.buf },
           { buffer: packUniforms(['i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'f32', 'f32', 'f32', 'f32', 'i32', 'i32', 'f32'],
             [gw, gh, ntx, nty, tileSensor, downscale, block, 1e-5, 1e-6, 4095, 0.12, padX, padY, 0]) }],
          [Math.ceil(gw / 8), Math.ceil(gh / 8), 1]);
        const robF = new Float32Array(await gpu.readBack(robOut.buf, gw * gh * 16));
        const robAtCenter = robF[(8 * gw + 8) * 4];

        // sr_merge at zoom 1: padded plane with intensity = unpadded x + 100.
        // At ox = 16, oy = 16 (sx = 16, sy = 16), tile (1, 1) shifts mx = 16 + 2 = 18.
        const wp = Wp + 2 * padX, hp = Hp + 2 * padY;
        const planeArr = new Float32Array(wp * hp);
        for (let iy = 0; iy < Hp; iy++) for (let ix = 0; ix < Wp; ix++) {
          planeArr[(iy + padY) * wp + (ix + padX)] = ix + 100;
        }
        const planeBuf = { buf: gpu.storageFromData('t15n-plane', planeArr) };
        const omArr = new Float32Array(gw * gh * 4);
        for (let i = 0; i < gw * gh; i++) { omArr[i * 4] = 0.0625; omArr[i * 4 + 1] = 0.0625; }
        const omBuf = { buf: gpu.storageFromData('t15n-omega', omArr) };
        const onesRob = { buf: gpu.storageFromData('t15n-ones', new Float32Array(gw * gh * 4).fill(1)) };
        const num = new Plane(gpu.zeros('t15n-num', Wp * Hp * 16), Wp, Hp);
        const den = new Plane(gpu.zeros('t15n-den', Wp * Hp * 16), Wp, Hp);
        srMergeDispatch(gpu, planeBuf, { buf: flowBuf }, omBuf, onesRob, num, den, {
          W: Wp, H: Hp, padX, padY, outW: Wp, zoom: 1, nTilesX: ntx, nTilesY: nty,
          tileSensor, downscale, guideW: gw, guideH: gh, isRef: 0, mosaic: 2,
          cfa, radius: 1, x0: 0, x1: Wp,
        }, { y0: 0, y1: Hp });
        const numF = new Float32Array(await gpu.readBack(num.buf, Wp * Hp * 16));
        const denF = new Float32Array(await gpu.readBack(den.buf, Wp * Hp * 16));
        const ci = (16 * Wp + 16) * 4;
        // R channel at (16, 16) has unique site at ix = 18 (center 18.5), so num/den == 118.0
        const mergedR = numF[ci] / denF[ci];
        for (const b of [flowBuf, sBuf, refM, refV, movM, robOut.buf, planeBuf.buf, omBuf.buf, onesRob.buf, num.buf, den.buf]) b.destroy();
        t15.padFlow = { robAtCenter: +robAtCenter.toFixed(4), mergedR: +mergedR.toFixed(4) };
      } catch (err) {
        t15.padFlow = { error: String(err && err.stack || err).slice(0, 300) };
      }

      // T15o: Jacobian toggle diagnostics bounds retained in srDiagnostics
      // (default (0.05, 1), pinned (1, 1) when srDisableJacobian is on) — the
      // inspector's hi-res recompute replays these.
      try {
        const rJacOn = await alignMergeSuperres(gpu, [refS, mkFrame()], srOpts, null);
        const rJacOff = await alignMergeSuperres(gpu, [refS, mkFrame()], { ...srOpts, srDisableJacobian: true }, null);
        t15.jacDiag = {
          on: { min: rJacOn.srDiagnostics?.areaMin ?? null, max: rJacOn.srDiagnostics?.areaMax ?? null },
          off: { min: rJacOff.srDiagnostics?.areaMin ?? null, max: rJacOff.srDiagnostics?.areaMax ?? null },
        };
      } catch (err) {
        t15.jacDiag = { error: String(err && err.stack || err).slice(0, 300) };
      }

      // T15p: HF-only SR merge (srHfMerge). Direct sr_hf_plane check: impulses
      // on a red site (4,4) and a green site (5,4) — the red site's HF must be
      // reduced by its same-colour blur (impulse in its own average, sparse
      // red taps → blurred 619, HF ≈381), the green site's less so (denser
      // same-colour taps → blurred 324, HF ≈676; crucially the RED impulse
      // does not leak into the green blur), and a neighbouring red site must
      // go negative. With zero flow, before/after warp modes are identical.
      // Then full merges in both modes must be finite, differ from the raw
      // merge, and record their HF params.
      try {
        const { srHfPlane, srHfBoxPlane } = await import('/src/merge_superres.js');
        const HW = 16;
        const arr = new Float32Array(HW * HW);
        arr[4 * HW + 4] = 1000; // R site (RGGB cell 0)
        arr[4 * HW + 5] = 1000; // G site (cell 1)
        const inPlane = { buf: gpu.storageFromData('t15p-in', arr), w: HW, h: HW };
        const flowBuf = gpu.storageFromData('t15p-flow', new Float32Array(2 * 2 * 2));
        const hfParams = { W: HW, H: HW, padX: 0, padY: 0, mosaic: 2, cfa: [0, 1, 1, 2], nTilesX: 2, nTilesY: 2, tileSensor: 16, guideBlock: 2, radius: 2, sigma: 1 };
        const outB = srHfPlane(gpu, inPlane, { buf: flowBuf }, { ...hfParams, when: 'before' });
        const hfB = new Float32Array(await gpu.readBack(outB.buf, HW * HW * 4));
        outB.buf.destroy();
        const outA = srHfPlane(gpu, inPlane, { buf: flowBuf }, { ...hfParams, when: 'after' });
        const hfA = new Float32Array(await gpu.readBack(outA.buf, HW * HW * 4));
        outA.buf.destroy();
        const outL = srHfPlane(gpu, inPlane, { buf: flowBuf }, { ...hfParams, when: 'before', lf: true });
        const lfB = new Float32Array(await gpu.readBack(outL.buf, HW * HW * 4));
        outL.buf.destroy();
        inPlane.buf.destroy(); flowBuf.destroy();
        let baDiff = 0;
        for (let i = 0; i < hfB.length; i++) baDiff = Math.max(baDiff, Math.abs(hfB[i] - hfA[i]));
        const rHfB = await alignMergeSuperres(gpu, [refS, mkFrame()], { ...srOpts, srHfMerge: true, srHfBlur: '4', srHfWhen: 'before' }, null);
        const rHfA = await alignMergeSuperres(gpu, [refS, mkFrame()], { ...srOpts, srHfMerge: true, srHfBlur: '4', srHfWhen: 'after' }, null);
        const rHfR = await alignMergeSuperres(gpu, [refS, mkFrame()], { ...srOpts, srHfMerge: true, srHfBlur: '4', srHfWhen: 'after', srHfRecombine: true }, null);
        // 3-box path at sigma 1 (box halfwidth 2 sensor px = 1 sublattice step):
        // kernel per axis [1,3,6,7,6,3,1]/27 over same-colour sites step 2
        const inBox = { buf: gpu.storageFromData('t15p-inbox', arr), w: HW, h: HW };
        const outBox = srHfBoxPlane(gpu, inBox, { ...hfParams, sigma: 1 });
        const hfBox = new Float32Array(await gpu.readBack(outBox.buf, HW * HW * 4));
        outBox.buf.destroy();
        const outBoxLf = srHfBoxPlane(gpu, inBox, { ...hfParams, sigma: 1, lf: true });
        const lfBox = new Float32Array(await gpu.readBack(outBoxLf.buf, HW * HW * 4));
        outBoxLf.buf.destroy();
        inBox.buf.destroy();
        const rHfBox = await alignMergeSuperres(gpu, [refS, mkFrame()], { ...srOpts, srHfMerge: true, srHfBlur: '32', srHfKernel: 'box', srHfWhen: 'before', srHfRecombine: true }, null);
        let bad = 0, maxDiffRaw = 0, hfSum = 0, recSum = 0, rawSum = 0, boxRecSum = 0;
        for (let i = 0; i < rHfB.pixels.length; i++) {
          if (!Number.isFinite(rHfB.pixels[i]) || !Number.isFinite(rHfA.pixels[i]) || !Number.isFinite(rHfR.pixels[i]) || !Number.isFinite(rHfBox.pixels[i])) bad++;
          hfSum += rHfB.pixels[i];
          recSum += rHfR.pixels[i];
          boxRecSum += rHfBox.pixels[i];
          rawSum += rs1.pixels[i];
          maxDiffRaw = Math.max(maxDiffRaw, Math.abs(rHfB.pixels[i] - rs1.pixels[i]));
        }
        t15.hf = {
          hfRed: +hfB[4 * HW + 4].toFixed(1),
          hfGreen: +hfB[4 * HW + 5].toFixed(1),
          hfRedNeighbour: +hfB[4 * HW + 2].toFixed(1),
          beforeAfterZeroFlowDiff: +baDiff.toFixed(4),
          nonFinite: bad,
          maxDiffRaw,
          hfMean: +(hfSum / rHfB.pixels.length).toFixed(1), // white 1023: pedestal 511.5
          lfRed: +lfB[4 * HW + 4].toFixed(1), // LF+HF at the red impulse = input 1000
          recMean: +(recSum / rHfR.pixels.length).toFixed(1),
          rawMean: +(rawSum / rs1.pixels.length).toFixed(1),
          diagBefore: rHfB.srDiagnostics?.hf ?? null,
          diagAfter: rHfA.srDiagnostics?.hf ?? null,
          diagOff: rs1.srDiagnostics?.hf ?? null,
          hfBoxRed: +hfBox[4 * HW + 4].toFixed(1),
          lfBoxRed: +lfBox[4 * HW + 4].toFixed(1),
          hfBoxMax: +Math.max(...hfBox).toFixed(1),
          hfBoxRedNeighbour: +hfBox[4 * HW + 2].toFixed(1),
          boxRecMean: +(boxRecSum / rHfBox.pixels.length).toFixed(1),
          diagBox: rHfBox.srDiagnostics?.hf ?? null,
        };
        // HF display modes (InspectorSession.renderFrame hfDisplay param):
        // warped view with srHfMerge on — 'lf' preserves the mean, 'hf-grey'
        // centres on 128, 'hf-reflf' differs from the normal warped view
        sessionS.setSrOptions({ srHfMerge: true, srHfBlur: '4' });
        const chanMean = (bmp) => {
          const m = [0, 0, 0]; let n = 0;
          for (let i = 0; i < bmp.rgba.length; i += 4) { m[0] += bmp.rgba[i]; m[1] += bmp.rgba[i + 1]; m[2] += bmp.rgba[i + 2]; n++; }
          return m.map((v) => v / n);
        };
        const dispMeans = {};
        let reflfDiff = 0;
        const bmpNormal = (await sessionS.renderFrame(1, { mode: 'warped', outWidth: 64, outHeight: 64, hfDisplay: 'normal' })).bitmap;
        dispMeans.normal = chanMean(bmpNormal);
        for (const dm of ['lf', 'hf-grey', 'hf-reflf']) {
          const bmp = (await sessionS.renderFrame(1, { mode: 'warped', outWidth: 64, outHeight: 64, hfDisplay: dm })).bitmap;
          dispMeans[dm] = chanMean(bmp);
          if (dm === 'hf-reflf') {
            for (let i = 0; i < bmp.rgba.length; i++) reflfDiff = Math.max(reflfDiff, Math.abs(bmp.rgba[i] - bmpNormal.rgba[i]));
          }
        }
        t15.hfDisplay = {
          normal: dispMeans.normal.map((v) => +v.toFixed(1)),
          lf: dispMeans.lf.map((v) => +v.toFixed(1)),
          grey: dispMeans['hf-grey'].map((v) => +v.toFixed(1)),
          reflf: dispMeans['hf-reflf'].map((v) => +v.toFixed(1)),
          reflfDiff,
        };
      } catch (err) {
        t15.hf = { error: String(err && err.stack || err).slice(0, 400) };
      }
      sessionS.destroy();
    }

    // ---- T16: LK-Reloaded merge (Lecouat 2021 port) ----
    const t16 = {};
    {
      const { alignMergeLkr } = await import('/src/merge_lkreloaded.js');
      const lkrOpts = { tileSize: 16, searchDistance: 32, zoom: 1, noiseReduction: 13 };
      const errVs = (result, refFrame) => {
        const cellCh = (x, y) => {
          const cell = (y % 2) * 2 + (x % 2);
          return cell === 0 ? 0 : cell === 3 ? 2 : 1;
        };
        let sum = 0, max = 0, n = 0, nonFinite = 0;
        for (let y = 8; y < H - 8; y++)
          for (let x = 8; x < W - 8; x++) {
            const v = result.pixels[(y * W + x) * 3 + cellCh(x, y)];
            if (!Number.isFinite(v)) { nonFinite++; continue; }
            const d = Math.abs(v - refFrame.data[y * W + x]);
            sum += d; max = Math.max(max, d); n++;
          }
        return { mean: sum / n, max, nonFinite };
      };
      const rlk1 = await alignMergeLkr(gpu, [ref, mkFrame()], { ...lkrOpts, dctPrior: true }, null);
      t16.prior = errVs(rlk1, ref);
      const rlk2 = await alignMergeLkr(gpu, [ref, mkFrame()], { ...lkrOpts, dctPrior: false }, null);
      t16.noPrior = errVs(rlk2, ref);
      const rlk3 = await alignMergeLkr(gpu, [ref, mkFrame(2, 1)], lkrOpts, null);
      t16.shifted = errVs(rlk3, ref);
      const rlk1b = await alignMergeLkr(gpu, [ref, mkFrame()], { ...lkrOpts, dctPrior: true }, null);
      let lkrDrift = 0;
      for (let i = 0; i < rlk1.pixels.length; i++) lkrDrift = Math.max(lkrDrift, Math.abs(rlk1.pixels[i] - rlk1b.pixels[i]));
      t16.deterministic = lkrDrift === 0;
      const rlk5 = await alignMergeLkr(gpu, [ref, mkFrame()], { ...lkrOpts, zoom: 2 }, null);
      t16.zoom2 = { w: rlk5.width, h: rlk5.height, bad: [...rlk5.pixels].filter((v) => !Number.isFinite(v)).length };
      // prealigned-grid reuse: the coarse affine fit consumes the inspection grids
      const sessionL = await performInspection(gpu, [ref, mkFrame(2, 1)], { tileSize: 16, searchDistance: 32, refIdx: 0 }, null);
      const gridsL = [null, (() => {
        const f = sessionL.frameList.find((f) => !f.isRef);
        return { texels: f.texels, w: sessionL.tileInfo.w, h: sessionL.tileInfo.h };
      })()];
      const rLkFresh = await alignMergeLkr(gpu, [ref, mkFrame(2, 1)], lkrOpts, null);
      const rLkReuse = await alignMergeLkr(gpu, [ref, mkFrame(2, 1)], { ...lkrOpts, prealigned: gridsL }, null);
      let lkReuseDelta = 0;
      for (let i = 0; i < rLkFresh.pixels.length; i++) lkReuseDelta = Math.max(lkReuseDelta, Math.abs(rLkFresh.pixels[i] - rLkReuse.pixels[i]));
      t16.reuseMaxDelta = lkReuseDelta;
      // Block-windowed merge: pixels inside the rect identical to the full reuse merge
      const blkRectL = { x0: 8, y0: 8, x1: 40, y1: 40 };
      const rLkBlock = await alignMergeLkr(gpu, [ref, mkFrame(2, 1)],
        { ...lkrOpts, prealigned: gridsL, blockRect: blkRectL }, null);
      let lkBlockDelta = 0;
      for (let y = blkRectL.y0; y < blkRectL.y1; y++) {
        for (let x = blkRectL.x0; x < blkRectL.x1; x++) {
          for (let c = 0; c < 3; c++) {
            const i = (y * W + x) * 3 + c;
            lkBlockDelta = Math.max(lkBlockDelta, Math.abs(rLkReuse.pixels[i] - rLkBlock.pixels[i]));
          }
        }
      }
      t16.blockMaxDelta = lkBlockDelta;
      sessionL.destroy();
    }

    // ---- T17: X-Trans (6x6 CFA) — spatial + frequency merges, inspection reuse ----
    // Synthetic Fuji-style burst: canonical 36-position CFA, 36 per-position black
    // levels, frames shifted in whole mosaic cells (the X-Trans warp shifts samples by
    // multiples of 6 — a 6x6 sensor-px shift maps to a clean (1,1) level-0 shift).
    const t17 = {};
    {
      const WXT = 384, HXT = 256, WHITE_XT = 4095;
      const XT_BLACK = new Array(36).fill(0).map((_, i) => 180 + 3 * i);
      const XT_CFA = [1,1,2,1,1,0, 2,0,1,0,2,1, 1,1,2,1,1,0, 1,1,0,1,1,2, 0,2,1,2,0,1, 1,1,0,1,1,2];
      const sceneXT = (x, y) => 600 + 900 * x / WXT + 400 * y / HXT
        + 150 * Math.sin(x * 0.35) * Math.cos(y * 0.3)
        + 60 * Math.sin(x * 0.11 + y * 0.07)
        + 25 * (((Math.sin(x * 12.9898 + y * 78.233) * 43758.5453) % 1));
      const mkFrameXT = (dx = 0, dy = 0, value = null) => {
        const data = new Uint16Array(WXT * HXT);
        for (let y = 0; y < HXT; y++) {
          for (let x = 0; x < WXT; x++) {
            data[y * WXT + x] = value ?? Math.max(0, Math.min(WHITE_XT - 1,
              Math.round(XT_BLACK[(y % 6) * 6 + (x % 6)] + sceneXT(Math.min(Math.max(x - dx, 0), WXT - 1), Math.min(Math.max(y - dy, 0), HXT - 1)))));
          }
        }
        return { width: WXT, height: HXT, mosaic: 6, data, blackLevel: XT_BLACK, whiteLevel: WHITE_XT,
                 cfa: XT_CFA, colorMatrix: [0.9505, 0, -0.0006, 0.3181, 0.7288, 0.0248, 0.0447, -0.0178, 0.9622],
                 whiteBalance: [2.1, 1, 1.9, 1], orientation: 1, make: 'Fujifilm', model: 'X-T PoC',
                 name: `xt(${dx},${dy})` };
      };
      // interior window for the diff stats: the block matcher's border tiles
      // legitimately degenerate on this synthetic ramp (their ±2 re-search can't recover
      // from a bad coarse seed — correct_upsampling_error's toward-center neighbor
      // clamps to the tile itself at the frame edge, Swift-verbatim), leaving error
      // bands within ~2 tiles of every frame edge; the interior aligns exactly. Assert
      // on the measured-exact interior (2-tile inset all around).
      const interiorXT = { x0: 64, x1: WXT - 96, y0: 96, y1: HXT - 96 };
      const diffStats = (result, refFrame) => {
        let sum = 0, max = 0, n = 0, nonFinite = 0;
        for (let y = interiorXT.y0; y < interiorXT.y1; y++) {
          for (let x = interiorXT.x0; x < interiorXT.x1; x++) {
            const v = result.pixels[y * WXT + x];
            if (!Number.isFinite(v)) { nonFinite++; continue; }
            const d = Math.abs(v - refFrame.data[y * WXT + x]);
            sum += d; max = Math.max(max, d); n++;
          }
        }
        return { mean: sum / n, max, nonFinite };
      };
      const xtOpts = { tileSize: 16, searchDistance: 32, noiseReduction: 13 };

      // XT-spatial: identical frames reproduce the reference (weights saturate)
      const xtRef = mkFrameXT();
      const rxt1 = await alignMergeSpatial(gpu, [xtRef, mkFrameXT()], xtOpts, null);
      t17.spatialIdentical = diffStats(rxt1, xtRef);

      // XT-spatial: a (12,12)-shifted comparison is aligned back. (12,12) = (2,2) at
      // level 0 and (1,1) at the coarse level — integer at every pyramid depth, like the
      // Bayer tests' (4,2). A (6,6) shift is a HALF-pixel shift at the coarse level and
      // legitimately strands some border tiles there (the ±2 re-search can't reach the
      // truth from a wrong coarse seed) — inherent to the block matcher, not the port;
      // the interior still aligns (verified in the diagnostics).
      const xtShift = mkFrameXT(12, 12);
      const rxt2 = await alignMergeSpatial(gpu, [xtRef, xtShift], xtOpts, null);
      t17.spatialShifted = diffStats(rxt2, xtRef);
      let un = 0, unN = 0;
      for (let y = interiorXT.y0; y < interiorXT.y1; y++) for (let x = interiorXT.x0; x < interiorXT.x1; x++) {
        un += Math.abs(xtShift.data[y * WXT + x] - xtRef.data[y * WXT + x]); unN++;
      }
      t17.spatialUnalignedMean = un / unN;

      // XT-inspection: the session sees a (1,1) level-0 shift on the shifted frame,
      // and its retained grids make the merge bit-identical to a fresh align+merge
      const sessionXT = await performInspection(gpu, [xtRef, xtShift, mkFrameXT()],
        { tileSize: xtOpts.tileSize, searchDistance: xtOpts.searchDistance, refIdx: 0 }, null);
      {
        const texels = sessionXT.frame(1).texels;
        const gw2 = sessionXT.tileInfo.w, gh2 = sessionXT.tileInfo.h;
        const dxs = [], dys = [];
        for (let ty = 1; ty < gh2 - 1; ty++) for (let tx = 1; tx < gw2 - 1; tx++) {
          dxs.push(texels[(ty * gw2 + tx) * 2]); dys.push(texels[(ty * gw2 + tx) * 2 + 1]);
        }
        const med = (a) => { const s = a.slice().sort((p, q) => p - q); return a.length % 2 ? s[s.length >> 1] : 0.5 * (s[(s.length >> 1) - 1] + s[s.length >> 1]); };
        t17.grid = { w: gw2, h: gh2, downscale: sessionXT.tileInfo.downscale, medDx: med(dxs), medDy: med(dys) };
      }
      const gridsXT = [xtRef, xtShift, mkFrameXT()].map((f, i) => {
        const fr = sessionXT.frameList.find((g) => g.idx === i);
        return fr && !fr.isRef ? { texels: fr.texels, w: sessionXT.tileInfo.w, h: sessionXT.tileInfo.h } : null;
      });
      const rxtFresh = await alignMergeSpatial(gpu, [xtRef, xtShift, mkFrameXT()], xtOpts, null);
      const rxtReuse = await alignMergeSpatial(gpu, [xtRef, xtShift, mkFrameXT()], { ...xtOpts, prealigned: gridsXT }, null);
      let xtReuseDelta = 0;
      for (let i = 0; i < rxtFresh.pixels.length; i++) xtReuseDelta = Math.max(xtReuseDelta, Math.abs(rxtFresh.pixels[i] - rxtReuse.pixels[i]));
      t17.reuseIdentical = xtReuseDelta === 0;
      t17.reuseMaxDelta = xtReuseDelta;
      sessionXT.destroy();

      // XT-frequency: identical frames reproduce the reference; a (6,6)-shifted frame
      // tracks; inspection-grid reuse stays bit-identical
      const { alignMergeFrequencyDomain } = await import('/src/merge_frequency.js');
      const flatXT = (v) => {
        const f = mkFrameXT();
        f.data.fill(v);
        f.name = `xtflat${v}`;
        return f;
      };
      const rxf1 = await alignMergeFrequencyDomain(gpu, [flatXT(800), flatXT(800)], xtOpts, null);
      t17.freqFlat = diffStats(rxf1, flatXT(800));
      const rxf2 = await alignMergeFrequencyDomain(gpu, [xtRef, xtShift], xtOpts, null);
      t17.freqShifted = diffStats(rxf2, xtRef);
      let unF = 0, unFN = 0;
      for (let y = interiorXT.y0; y < interiorXT.y1; y++) for (let x = interiorXT.x0; x < interiorXT.x1; x++) {
        unF += Math.abs(xtShift.data[y * WXT + x] - xtRef.data[y * WXT + x]); unFN++;
      }
      t17.freqUnalignedMean = unF / unFN;
      const sessionXF = await performInspection(gpu, [xtRef, xtShift, mkFrameXT()],
        { tileSize: xtOpts.tileSize, searchDistance: xtOpts.searchDistance, refIdx: 0 }, null);
      const gridsXF = [xtRef, xtShift, mkFrameXT()].map((f, i) => {
        const fr = sessionXF.frameList.find((g) => g.idx === i);
        return fr && !fr.isRef ? { texels: fr.texels, w: sessionXF.tileInfo.w, h: sessionXF.tileInfo.h } : null;
      });
      const rxfFresh = await alignMergeFrequencyDomain(gpu, [xtRef, xtShift, mkFrameXT()], xtOpts, null);
      const rxfReuse = await alignMergeFrequencyDomain(gpu, [xtRef, xtShift, mkFrameXT()], { ...xtOpts, prealigned: gridsXF }, null);
      let xfReuseDelta = 0;
      for (let i = 0; i < rxfFresh.pixels.length; i++) xfReuseDelta = Math.max(xfReuseDelta, Math.abs(rxfFresh.pixels[i] - rxfReuse.pixels[i]));
      t17.freqReuseIdentical = xfReuseDelta === 0;
      sessionXF.destroy();

      // XT-frequency striped: frameLoader with period-48 bands (lcm(16,6)) on
      // the (12,12)-shifted burst — tracks like the full merge, accurate at seams
      {
        const framesXSt = [xtRef, xtShift];
        const rxSt = await alignMergeFrequencyDomain(gpu, framesXSt,
          { ...xtOpts, _stripCore: 48, _stripHalo: 48, frameLoader: async (slot) => framesXSt[slot] }, null);
        t17.freqStriped = diffStats(rxSt, xtRef);
        t17.freqStriped.dims = { w: rxSt.width, h: rxSt.height, len: rxSt.pixels.length };
        let ss = 0, sn = 0;
        for (let y = interiorXT.y0; y < interiorXT.y1; y++) {
          const seam = [48, 96, 144, 192].some((sy) => Math.abs(y - sy) <= 3);
          if (!seam) continue;
          for (let x = interiorXT.x0; x < interiorXT.x1; x++) {
            ss += Math.abs(rxSt.pixels[y * WXT + x] - xtRef.data[y * WXT + x]); sn++;
          }
        }
        t17.freqStriped.seamMean = sn ? ss / sn : null;
        t17.freqStriped.unalignedMean = t17.freqUnalignedMean;
      }
    }

    // ---- T18: LK-Reloaded on X-Trans (6x6 CFA) ----
    // The solver's forward model reads each mosaic sample from its own color's
    // HR plane (the paper's U = D·B·W on any mosaic). The honest baseline is
    // the SAME scene through a Bayer-sampled burst: every check asserts the
    // X-Trans merge behaves like the proven Bayer one (plus exact-convergence
    // and CFA-table pins of its own).
    const t18 = {};
    {
      const { alignMergeLkr } = await import('/src/merge_lkreloaded.js');
      const WXT = 384, HXT = 256, WHITE_XT = 4095;
      const XT_BLACK = new Array(36).fill(0).map((_, i) => 180 + 3 * i);
      const XT_CFA = [1,1,2,1,1,0, 2,0,1,0,2,1, 1,1,2,1,1,0, 1,1,0,1,1,2, 0,2,1,2,0,1, 1,1,0,1,1,2];
      const sceneXT = (x, y) => 600 + 900 * x / WXT + 400 * y / HXT
        + 150 * Math.sin(x * 0.35) * Math.cos(y * 0.3)
        + 60 * Math.sin(x * 0.11 + y * 0.07)
        + 25 * (((Math.sin(x * 12.9898 + y * 78.233) * 43758.5453) % 1));
      const colorShift = [300, 150, 0];   // per-channel offsets: a grey scene cannot catch a scrambled CFA table
      const mkFrameM = (mosaic, dx = 0, dy = 0) => {
        const cfa = mosaic === 6 ? XT_CFA : [0, 1, 1, 2];
        const m = mosaic;
        const data = new Uint16Array(WXT * HXT);
        for (let y = 0; y < HXT; y++)
          for (let x = 0; x < WXT; x++) {
            const cell = (y % m) * m + (x % m);
            const sx = Math.min(Math.max(x - dx, 0), WXT - 1);
            const sy = Math.min(Math.max(y - dy, 0), HXT - 1);
            data[y * WXT + x] = Math.max(0, Math.min(WHITE_XT - 1,
              Math.round(200 + sceneXT(sx, sy) + colorShift[cfa[cell]])));
          }
        return { width: WXT, height: HXT, mosaic, data, blackLevel: new Array(m * m).fill(200), whiteLevel: WHITE_XT,
                 cfa, colorMatrix: [0.9505, 0, -0.0006, 0.3181, 0.7288, 0.0248, 0.0447, -0.0178, 0.9622],
                 whiteBalance: [2.1, 1, 1.9, 1], orientation: 1, make: 'Fujifilm', model: 'X-T PoC',
                 name: `t18m${mosaic}(${dx},${dy})` };
      };
      // per-channel error vs the reference SAMPLE at that pixel's CFA site
      const errVsXT = (result, refFrame) => {
        const m = refFrame.mosaic;
        let sum = 0, max = 0, n = 0, nonFinite = 0;
        for (let y = 16; y < HXT - 16; y++)
          for (let x = 16; x < WXT - 16; x++) {
            const v = result.pixels[(y * WXT + x) * 3 + refFrame.cfa[(y % m) * m + (x % m)]];
            if (!Number.isFinite(v)) { nonFinite++; continue; }
            const d = Math.abs(v - refFrame.data[y * WXT + x]);
            sum += d; max = Math.max(max, d); n++;
          }
        return { mean: sum / n, max, nonFinite };
      };
      const lkrOptsXT = { tileSize: 16, searchDistance: 32, zoom: 1, noiseReduction: 13 };
      const xtRefL = mkFrameM(6);
      const byRefL = mkFrameM(2);

      // colored scene (per-channel offsets): each channel must return its OWN
      // offset — the cfa36-table pin — and behave like Bayer on the same scene
      {
        const xcol = await alignMergeLkr(gpu, [mkFrameM(6, 0, 0), mkFrameM(6, 0, 0)], { ...lkrOptsXT, dctPrior: false }, null);
        const bcol = await alignMergeLkr(gpu, [mkFrameM(2, 0, 0), mkFrameM(2, 0, 0)], { ...lkrOptsXT, dctPrior: false }, null);
        t18.colored = { xt: errVsXT(xcol, mkFrameM(6, 0, 0)), by: errVsXT(bcol, mkFrameM(2, 0, 0)) };
      }

      const xlk1 = await alignMergeLkr(gpu, [xtRefL, mkFrameM(6)], { ...lkrOptsXT, dctPrior: true }, null);
      const blk1 = await alignMergeLkr(gpu, [byRefL, mkFrameM(2)], { ...lkrOptsXT, dctPrior: true }, null);
      t18.prior = { xt: errVsXT(xlk1, xtRefL), by: errVsXT(blk1, byRefL) };
      const xlk2 = await alignMergeLkr(gpu, [xtRefL, mkFrameM(6)], { ...lkrOptsXT, dctPrior: false }, null);
      t18.noPrior = errVsXT(xlk2, xtRefL);
      const xlk3 = await alignMergeLkr(gpu, [xtRefL, mkFrameM(6, 12, 12)], lkrOptsXT, null);
      const blk3 = await alignMergeLkr(gpu, [byRefL, mkFrameM(2, 12, 12)], lkrOptsXT, null);
      t18.shifted = { xt: errVsXT(xlk3, xtRefL), by: errVsXT(blk3, byRefL) };
      const xlk1b = await alignMergeLkr(gpu, [xtRefL, mkFrameM(6)], { ...lkrOptsXT, dctPrior: true }, null);
      let drift = 0;
      for (let i = 0; i < xlk1.pixels.length; i++) drift = Math.max(drift, Math.abs(xlk1.pixels[i] - xlk1b.pixels[i]));
      t18.deterministic = drift === 0;
      const xlk5 = await alignMergeLkr(gpu, [xtRefL, mkFrameM(6)], { ...lkrOptsXT, zoom: 2 }, null);
      t18.zoom2 = { w: xlk5.width, h: xlk5.height,
                    bad: [...xlk5.pixels].filter((v) => !Number.isFinite(v)).length };
      // inspection-grid reuse: the coarse affine fit consumes the session grids
      const sessionXL = await performInspection(gpu, [xtRefL, mkFrameM(6, 12, 12)],
        { tileSize: 16, searchDistance: 32, refIdx: 0 }, null);
      const gridsXL = [null, (() => {
        const f = sessionXL.frameList.find((f) => !f.isRef);
        return { texels: f.texels, w: sessionXL.tileInfo.w, h: sessionXL.tileInfo.h };
      })()];
      const xFresh = await alignMergeLkr(gpu, [xtRefL, mkFrameM(6, 12, 12)], lkrOptsXT, null);
      const xReuse = await alignMergeLkr(gpu, [xtRefL, mkFrameM(6, 12, 12)], { ...lkrOptsXT, prealigned: gridsXL }, null);
      let reuseDelta = 0;
      for (let i = 0; i < xFresh.pixels.length; i++) reuseDelta = Math.max(reuseDelta, Math.abs(xFresh.pixels[i] - xReuse.pixels[i]));
      t18.reuseMaxDelta = reuseDelta;
      // the solver's own motion field must have absorbed the (12,12) shift —
      // the median final affine translation over CONSENSUS tiles (mean robust
      // weight > 0.5), like the Bayer T10/T9 checks
      const diag = xFresh.lkrDiagnostics;
      let reTx = null;
      if (diag) {
        const { gridAffineSeed } = await import('/src/merge_lkreloaded.js');
        const A = gridAffineSeed(diag.grids[1], { nTilesX: 7, nTilesY: 5, halfTile: 96, downscale: 6, paddedW: 384, paddedH: 288 }, 0, 16);
        reTx = { tx: +A[2].toFixed(2), ty: +A[5].toFixed(2), A11: +A[0].toFixed(4) };
      }
      if (diag) {
        const K = diag.affine.length / (diag.tiles.length * 6);
        const txs = [], tys = [];
        for (let ti = 0; ti < diag.tiles.length; ti++) {
          let wMean = 0;
          for (let b = 0; b < diag.nblocks * diag.nblocks; b++) wMean += diag.wt[(ti * K + 1) * diag.nblocks * diag.nblocks + b];
          wMean /= diag.nblocks * diag.nblocks;
          if (wMean > 0.5) {
            txs.push(diag.affine[(ti * K + 1) * 6 + 2]);
            tys.push(diag.affine[(ti * K + 1) * 6 + 5]);
          }
        }
        const med = (a) => { const s2 = a.slice().sort((p, q) => p - q); return a.length % 2 ? s2[s2.length >> 1] : 0.5 * (s2[(s2.length >> 1) - 1] + s2[s2.length >> 1]); };
        t18.motion = { tx: med(txs), ty: med(tys), consensusTiles: txs.length,
                       allTx: txs.map((v) => +v.toFixed(1)), allTy: tys.map((v) => +v.toFixed(1)),
                       seedTx: +diag.seedAffine.slice(6, 12)[2].toFixed(2),
                       seedTy: +diag.seedAffine.slice(6, 12)[5].toFixed(2),
                       dlocMax: +Math.max(...Array.from(diag.dloc.slice(diag.dloc.length / 2)).map(Math.abs)).toFixed(2),
                       gridDx: Array.from(diag.grids[1]).filter((_, i) => i % 2 === 0).map((v) => +v.toFixed(1)),
                       gridDy: Array.from(diag.grids[1]).filter((_, i) => i % 2 === 1).map((v) => +v.toFixed(1)),
                       recomputeTx: reTx };
      }
      sessionXL.destroy();
    }

    // ---- T19: Wronski super-resolution on X-Trans (6x6 CFA) ----
    // Same synthetic Fuji-style burst as T17/T18. The SR merge is driven by the
    // mosaic² CFA table end to end (guide cell means, gather color lookup, grid
    // lookups on the mosaic-scaled pyramid), so the checks pin: per-site channel
    // reproduction, the CFA-table orientation (per-channel-offset scene), flow
    // magnitude + merge quality on a shifted frame, determinism, inspection-grid
    // reuse and 2× zoom.
    const t19 = {};
    {
      const { alignMergeSuperres } = await import('/src/merge_superres.js');
      const WXT = 384, HXT = 256, WHITE_XT = 4095;
      // UNIFORM black levels here (unlike T17/T18's 180+3i spread): the merge
      // averages raw samples across CFA cells, so a per-position black spread
      // leaks straight into single-sample comparison (the output declares the
      // per-channel mean pedestal — the same convention as the Bayer path, and
      // real Fuji per-position blacks vary by only a few levels). Uniform
      // blacks isolate what T19 measures: the CFA mapping and the geometry.
      const XT_BLACK = new Array(36).fill(200);
      const XT_CFA = [1,1,2,1,1,0, 2,0,1,0,2,1, 1,1,2,1,1,0, 1,1,0,1,1,2, 0,2,1,2,0,1, 1,1,0,1,1,2];
      const sceneXT = (x, y) => 600 + 900 * x / WXT + 400 * y / HXT
        + 150 * Math.sin(x * 0.35) * Math.cos(y * 0.3)
        + 60 * Math.sin(x * 0.11 + y * 0.07)
        + 25 * (((Math.sin(x * 12.9898 + y * 78.233) * 43758.5453) % 1));
      const colorShift = [300, 150, 0];   // per-channel offsets: a grey scene cannot catch a scrambled CFA table
      // 'smooth' mode: a gentle linear ramp + per-color offsets — the strict
      // channel pin. A linear ramp is all but invariant under the same-color
      // neighbour averaging the X-Trans merge performs (unlike the textured
      // scene's per-site hash noise), while a scrambled CFA table still swaps
      // colors → error = the 150–300-level offset differences.
      const mkFrameXTS = (dx = 0, dy = 0, colored = false, mode = 'textured') => {
        const data = new Uint16Array(WXT * HXT);
        for (let y = 0; y < HXT; y++)
          for (let x = 0; x < WXT; x++) {
            const cell = (y % 6) * 6 + (x % 6);
            const off = colored ? colorShift[XT_CFA[cell]] : 0;
            const base = mode === 'smooth'
              ? 400 + 0.8 * Math.min(Math.max(x - dx, 0), WXT - 1) + 0.5 * Math.min(Math.max(y - dy, 0), HXT - 1)
              : sceneXT(Math.min(Math.max(x - dx, 0), WXT - 1), Math.min(Math.max(y - dy, 0), HXT - 1));
            data[y * WXT + x] = Math.max(0, Math.min(WHITE_XT - 1, Math.round(XT_BLACK[cell] + base + off)));
          }
        return { width: WXT, height: HXT, mosaic: 6, data, blackLevel: XT_BLACK, whiteLevel: WHITE_XT,
                 cfa: XT_CFA, colorMatrix: [0.9505, 0, -0.0006, 0.3181, 0.7288, 0.0248, 0.0447, -0.0178, 0.9622],
                 whiteBalance: [2.1, 1, 1.9, 1], orientation: 1, make: 'Fujifilm', model: 'X-T PoC',
                 name: `xt-sr(${dx},${dy})` };
      };
      // interior window: the block matcher's border tiles legitimately degenerate
      // on this synthetic ramp (same caveat as T17) — assert on the interior
      const interiorXTS = { x0: 64, x1: WXT - 96, y0: 96, y1: HXT - 96 };
      // per-channel error vs the reference SAMPLE at each pixel's CFA site
      const errVsSiteXTS = (result, refFrame) => {
        let sum = 0, max = 0, n = 0, nonFinite = 0;
        for (let y = interiorXTS.y0; y < interiorXTS.y1; y++)
          for (let x = interiorXTS.x0; x < interiorXTS.x1; x++) {
            const v = result.pixels[(y * WXT + x) * 3 + refFrame.cfa[(y % 6) * 6 + (x % 6)]];
            if (!Number.isFinite(v)) { nonFinite++; continue; }
            const d = Math.abs(v - refFrame.data[y * WXT + x]);
            sum += d; max = Math.max(max, d); n++;
          }
        return { mean: sum / n, max, nonFinite };
      };
      const srOptsXT = { tileSize: 16, searchDistance: 32, zoom: 1 };
      const xtRefS = mkFrameXTS();

      // identical frames reproduce the reference samples at every site
      const rsXT1 = await alignMergeSuperres(gpu, [xtRefS, mkFrameXTS()], srOptsXT, null);
      t19.identical = errVsSiteXTS(rsXT1, xtRefS);
      t19.dims1 = { w: rsXT1.width, h: rsXT1.height };

      // deterministic across runs
      const rsXT1b = await alignMergeSuperres(gpu, [xtRefS, mkFrameXTS()], srOptsXT, null);
      let drift = 0;
      for (let i = 0; i < rsXT1.pixels.length; i++) drift = Math.max(drift, Math.abs(rsXT1.pixels[i] - rsXT1b.pixels[i]));
      t19.deterministic = drift === 0;

      // smooth per-color scene: each output channel must carry its OWN CFA-table
      // offset and reproduce the ramp (the strict cfa36 pin — a transposed /
      // wrong-phase table swaps R/B and explodes by the offset differences)
      const rsXC = await alignMergeSuperres(gpu, [mkFrameXTS(0, 0, true, 'smooth'), mkFrameXTS(0, 0, true, 'smooth')], srOptsXT, null);
      t19.colored = errVsSiteXTS(rsXC, mkFrameXTS(0, 0, true, 'smooth'));

      // (12,12) shift = (4,4) LK-plane px (3-px planes): the LK-refined flow must report that
      // magnitude and the merge must land far below the unaligned baseline —
      // this is the canary for the mosaic-scaled grid pitch (tileSensor)
      const xtShiftS = mkFrameXTS(12, 12);
      const rsXT2 = await alignMergeSuperres(gpu, [xtRefS, xtShiftS], srOptsXT, null);
      t19.shifted = errVsSiteXTS(rsXT2, xtRefS);
      {
        const tx = [], ty = [];
        const tex = rsXT2.flows[0].texels;
        for (let k = 0; k < tex.length; k += 2) { tx.push(tex[k]); ty.push(tex[k + 1]); }
        const med = (a) => { const s = a.slice().sort((p, q) => p - q); return s[s.length >> 1]; };
        t19.flow = { medDx: med(tx), medDy: med(ty) };
      }
      let un = 0, unN = 0;
      for (let y = interiorXTS.y0; y < interiorXTS.y1; y++)
        for (let x = interiorXTS.x0; x < interiorXTS.x1; x++) {
          un += Math.abs(xtShiftS.data[y * WXT + x] - xtRefS.data[y * WXT + x]); unN++;
        }
      t19.unalignedMean = un / unN;

      // inspection-grid reuse must be bit-identical to the fresh alignment
      const sessionXS = await performInspection(gpu, [xtRefS, xtShiftS],
        { tileSize: srOptsXT.tileSize, searchDistance: srOptsXT.searchDistance, refIdx: 0 }, null);
      const gridsXS = [null, (() => {
        const f = sessionXS.frameList.find((g) => !g.isRef);
        return { texels: f.texels, w: sessionXS.tileInfo.w, h: sessionXS.tileInfo.h };
      })()];
      const rsXReuse = await alignMergeSuperres(gpu, [xtRefS, xtShiftS], { ...srOptsXT, prealigned: gridsXS }, null);
      let reuseDelta = 0;
      for (let i = 0; i < rsXT2.pixels.length; i++) reuseDelta = Math.max(reuseDelta, Math.abs(rsXT2.pixels[i] - rsXReuse.pixels[i]));
      t19.reuseIdentical = reuseDelta === 0;
      sessionXS.destroy();

      // 2× zoom
      const rsXT3 = await alignMergeSuperres(gpu, [xtRefS, mkFrameXTS()], { ...srOptsXT, zoom: 2 }, null);
      t19.zoom2 = { w: rsXT3.width, h: rsXT3.height,
                    bad: [...rsXT3.pixels].filter((v) => !Number.isFinite(v)).length };
    }

    // ---- T20: composable-plan hybrids (weighted-average operator) ----
    const t20 = {};
    {
      const { mergeBurst, makePlan } = await import('/src/burst/orchestrator.js');
      const errInterior = (res, refF) => {
        let sum = 0, max = 0, n = 0, bad = 0;
        for (let y = interior.y0; y < interior.y1; y++) {
          for (let x = interior.x0; x < interior.x1; x++) {
            const v = res.pixels[y * W + x];
            if (!Number.isFinite(v)) bad++;
            const d = Math.abs(v - refF.data[y * W + x]);
            sum += d; max = Math.max(max, d); n++;
          }
        }
        return { mean: sum / n, max, nonFinite: bad };
      };
      const combos = {
        waSpatialInt: makePlan({ align: 'pyramid', trust: 'spatial', merge: 'weighted-average' }),
        waSrLKFloatSpatial: makePlan({ align: 'pyramid+srLK', trust: 'spatial', merge: 'weighted-average' }),
        waFreqTrust: makePlan({ align: 'pyramid', trust: 'freqMismatch', merge: 'weighted-average' }),
        waSrTrust: makePlan({ align: 'pyramid', trust: 'srRhat', merge: 'weighted-average' }),
        roundedSrLKToSpatial: makePlan({ align: 'pyramid+srLK', trust: 'spatial', merge: 'spatial-pairwise' }),
        roundedGnToFreq: makePlan({ align: 'pyramid+gnRefine', trust: 'freqMismatch', merge: 'freq-wiener' }),
        affineToSpatial: makePlan({ align: 'pyramid+affineLocal', trust: 'spatial', merge: 'spatial-pairwise' }),
        affineToFreq: makePlan({ align: 'pyramid+affineLocal', trust: 'freqMismatch', merge: 'freq-wiener' }),
        affineToWeighted: makePlan({ align: 'pyramid+affineLocal', trust: 'spatial', merge: 'weighted-average' }),
        probLKToSpatial: makePlan({ align: 'pyramid+probLK', trust: 'spatial', merge: 'spatial-pairwise' }),
        probLKToWeighted: makePlan({ align: 'pyramid+probLK', trust: 'spatial', merge: 'weighted-average' }),
        temporalToSpatial: makePlan({ align: 'pyramid+temporalPrior', trust: 'spatial', merge: 'spatial-pairwise' }),
        temporalToWeighted: makePlan({ align: 'pyramid+temporalPrior', trust: 'spatial', merge: 'weighted-average' }),
      };
      for (const [name, plan] of Object.entries(combos)) {
        const idRes = await mergeBurst(gpu, [ref, mkFrame()], plan, opts, null);
        const shRes = await mergeBurst(gpu, [ref, mkFrame(2, 1)], plan, opts, null);
        t20[name] = { identical: errInterior(idRes, ref), shifted: errInterior(shRes, ref), plan: idRes.plan?.merge };
      }
      // determinism: same combo twice -> bit-identical
      const d1 = await mergeBurst(gpu, [ref, mkFrame(2, 1)], combos.waSpatialInt, opts, null);
      const d2 = await mergeBurst(gpu, [ref, mkFrame(2, 1)], combos.waSpatialInt, opts, null);
      let drift = 0;
      for (let i = 0; i < d1.pixels.length; i++) drift = Math.max(drift, Math.abs(d1.pixels[i] - d2.pixels[i]));
      t20.deterministic = drift === 0;
      // moved-subject rejection under foreign (spatial) trust in the generic combiner
      const subj = mkSubject();
      const waSubj = await mergeBurst(gpu, [burst[0], subj], combos.waSpatialInt, { tileSize: 16, searchDistance: 32, noiseReduction: 13 }, null);
      let waErr = 0, naiveErr = 0, n = 0;
      for (let y = 44; y < 84; y++) {
        for (let x = 44; x < 84; x++) {
          const rv = burst[0].data[y * WI + x];
          waErr += Math.abs(waSubj.pixels[y * WI + x] - rv);
          naiveErr += Math.abs((rv + subj.data[y * WI + x]) / 2 - rv);
          n++;
        }
      }
      t20.subject = { waErr: waErr / n, naiveErr: naiveErr / n };
    }

    // ---- T21: reference trial (sharp challenger vs center baseline) ----
    const t21 = {};
    {
      // High-frequency-dominated texture (per-pixel white-noise detail ≫ the
      // smooth gradient): the regime where a blurred target's cost minima go
      // shallow and tile argmins flip. (The smooth T3 texture above locks
      // perfectly even blurred — real foliage/hair-like detail is the case
      // that matters.) 384px so the tile grid has enough tiles for stable
      // median/p90 roughness statistics.
      const W2 = 384, H2 = 384;
      const hash2 = (x, y) => {
        let h = (Math.imul(x, 374761393) + Math.imul(y, 668265263)) >>> 0;
        h = Math.imul(h ^ (h >>> 13), 1274126177) >>> 0;
        return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
      };
      const texN = (x, y) => 150 + 0.5 * x + 0.35 * y + 900 * hash2(x, y);
      const mkFrameN = (dx = 0, dy = 0) => {
        const data = new Uint16Array(W2 * H2);
        for (let y = 0; y < H2; y++) {
          for (let x = 0; x < W2; x++) {
            const xs = Math.min(Math.max(x - dx, 0), W2 - 1);
            const ys = Math.min(Math.max(y - dy, 0), H2 - 1);
            data[y * W2 + x] = Math.max(0, Math.min(WHITE - 1, Math.round(BLACK[(y % 2) * 2 + (x % 2)] + texN(xs, ys))));
          }
        }
        return { width: W2, height: H2, data, blackLevel: BLACK, whiteLevel: WHITE, cfa: [0, 1, 1, 2], colorMatrix: [0.9505, 0, -0.0006, 0.3181, 0.7288, 0.0248, 0.0447, -0.0178, 0.9622], whiteBalance: [2.1, 1, 1.9, 1], orientation: 1, make: 'TestCam', model: 'PoC-1', name: `synthN(${dx},${dy})` };
      };
      // a motion-blurred frame: the texture averaged over a (2r+1)² window
      const mkBlurFrame = (r = 2) => {
        const data = new Uint16Array(W2 * H2);
        for (let y = 0; y < H2; y++) {
          for (let x = 0; x < W2; x++) {
            let s = 0, n = 0;
            for (let dy = -r; dy <= r; dy++) {
              for (let dx = -r; dx <= r; dx++) {
                const xx = Math.min(W2 - 1, Math.max(0, x + dx));
                const yy = Math.min(H2 - 1, Math.max(0, y + dy));
                s += texN(xx, yy); n++;
              }
            }
            data[y * W2 + x] = Math.max(0, Math.min(WHITE - 1, Math.round(BLACK[(y % 2) * 2 + (x % 2)] + s / n)));
          }
        }
        return { width: W2, height: H2, data, blackLevel: BLACK, whiteLevel: WHITE, cfa: [0, 1, 1, 2], colorMatrix: [0.9505, 0, -0.0006, 0.3181, 0.7288, 0.0248, 0.0447, -0.0178, 0.9622], whiteBalance: [2.1, 1, 1.9, 1], orientation: 1, make: 'TestCam', model: 'PoC-1', name: 'blurred' };
      };
      const trialOpts = { tileSize: 16, searchDistance: 32 };
      // center (2) blurred, challenger (1) sharp: the trial must displace the center
      const burstA = [mkFrameN(), mkFrameN(4, 2), mkBlurFrame(2), mkFrameN(-2, 2), mkFrameN()];
      const sessA = await performInspection(gpu, burstA, { ...trialOpts, refCandidates: [2, 1] }, null);
      t21.blurredCenter = { refIdx: sessA.refIdx, selection: sessA.refSelection, trialMs: sessA.timings.trialMs };
      // the winner's probe grids are reused: bit-identical to a fresh explicit run
      const sessFresh = await performInspection(gpu, burstA, { ...trialOpts, refIdx: 1 }, null);
      const ta = sessA.refIdx === 1 ? sessA.frame(0)?.texels : null;
      const tb = sessFresh.frame(0)?.texels;
      let maxDelta = null;
      if (ta && tb && ta.length === tb.length) {
        maxDelta = 0;
        for (let i = 0; i < ta.length; i++) maxDelta = Math.max(maxDelta, Math.abs(ta[i] - tb[i]));
      }
      t21.blurredCenter.probeReuseMaxDelta = maxDelta;
      t21.explicitSkipsTrial = sessFresh.refSelection === null;
      sessA.destroy(); sessFresh.destroy();
      // all-sharp burst: both candidates align cleanly, the center baseline stays
      const burstB = [mkFrameN(), mkFrameN(4, 2), mkFrameN(), mkFrameN(-2, 2), mkFrameN()];
      const sessB = await performInspection(gpu, burstB, { ...trialOpts, refCandidates: [2, 1] }, null);
      t21.calm = { refIdx: sessB.refIdx, selection: sessB.refSelection };
      sessB.destroy();
      // subject-rect trial: center blurred ONLY inside the rect (focus-plane
      // miss on the subject), sharp everywhere else; challenger sharp. The
      // global trial must keep the center (the blur is ~4% of tiles, under
      // the p90/margin radar); the ROI trial must switch to the challenger.
      const mkRoiBlurFrame = () => {
        const f = mkFrameN();
        const data = new Uint16Array(f.data);
        const rx0 = Math.floor(0.4 * W2), rx1 = Math.ceil(0.6 * W2);
        const ry0 = Math.floor(0.3 * H2), ry1 = Math.ceil(0.5 * H2);
        for (let y = ry0; y < ry1; y++) {
          for (let x = rx0; x < rx1; x++) {
            let s = 0, n = 0;
            for (let dy = -2; dy <= 2; dy++) {
              for (let dx = -2; dx <= 2; dx++) {
                const xx = Math.min(W2 - 1, Math.max(0, x + dx));
                const yy = Math.min(H2 - 1, Math.max(0, y + dy));
                s += texN(xx, yy); n++;
              }
            }
            data[y * W2 + x] = Math.max(0, Math.min(WHITE - 1, Math.round(BLACK[(y % 2) * 2 + (x % 2)] + s / n)));
          }
        }
        return { ...f, data, name: 'roiBlurred' };
      };
      const burstC = [mkFrameN(), mkFrameN(4, 2), mkRoiBlurFrame(), mkFrameN(-2, 2), mkFrameN()];
      const roiRect = { x0: 0.4, y0: 0.3, x1: 0.6, y1: 0.5 };
      const sessC = await performInspection(gpu, burstC, { ...trialOpts, refCandidates: [2, 1], roi: roiRect }, null);
      t21.roiTrial = { refIdx: sessC.refIdx, selection: sessC.refSelection };
      sessC.destroy();
      const sessD = await performInspection(gpu, burstC, { ...trialOpts, refCandidates: [2, 1] }, null);
      t21.roiTrialGlobal = { refIdx: sessD.refIdx, selection: sessD.refSelection };
      sessD.destroy();
      // bbox-align trial ("Best alignment" reference mode): every frame is a
      // candidate; the subject bbox (expanded to tile boundaries) is cropped
      // out of every frame and each candidate's crop is trial-aligned
      // against every other frame's crop with the merge's own search, scored
      // by the total trimmed-mean per-tile residual — lowest total wins
      // outright. The trial roi sits INSIDE the blurred rect so the grown
      // crop is (mostly) blurred content: the rect-blurred frame must have
      // the highest total (its blur mismatch raises every tile of every pair
      // it participates in) and must lose.
      const sessE = await performInspection(gpu, burstC,
        { ...trialOpts, refCandidates: [0, 1, 2, 3, 4], refAlignTrial: { roi: { x0: 0.45, y0: 0.35, x1: 0.55, y1: 0.45 } } }, null);
      t21.bboxTrial = { refIdx: sessE.refIdx, selection: sessE.refSelection };
      sessE.destroy();
      // degenerate bbox (outside the frame): the trial is skipped and the
      // seed candidate (candidates[0]) stays the reference
      const sessF = await performInspection(gpu, burstC,
        { ...trialOpts, refCandidates: [0, 1, 2, 3, 4], refAlignTrial: { roi: { x0: 1.2, y0: 0.1, x1: 1.4, y1: 0.9 } } }, null);
      t21.bboxTrialDegenerate = { refIdx: sessF.refIdx, selection: sessF.refSelection };
      sessF.destroy();
    }

    // ---- T22: pyramid edge prior (pyramid+edgePrior core) ----
    const t22 = {};
    {
      const { computeEdgePriorGrids } = await import('/src/burst/align.js');
      const frames22 = [mkFrame(0, 0), mkFrame(2, 1)];
      // Strength 0 => pairK 0 in BOTH prior kernels (correction + pick):
      // the one-pass prior path degenerates to the plain search and grids
      // must be bit-identical to a plain inspection of the same burst.
      const onesEdge = { edge: new Float32Array(W * H).fill(1), width: W, height: H };
      const gridsZero = await computeEdgePriorGrids(gpu, frames22,
        { tileSize: opts.tileSize, searchDistance: opts.searchDistance, edgeMap: onesEdge, strength: 0 });
      const sess22 = await performInspection(gpu, frames22,
        { tileSize: opts.tileSize, searchDistance: opts.searchDistance, refIdx: 0 }, null);
      const plainTex = sess22.frameList.find((f) => f.idx === 1)?.texels;
      let zeroMaxDelta = Infinity;
      if (plainTex && gridsZero[1]) {
        zeroMaxDelta = 0;
        for (let i = 0; i < plainTex.length; i++) zeroMaxDelta = Math.max(zeroMaxDelta, Math.abs(plainTex[i] - gridsZero[1].texels[i]));
      }
      t22.zeroWeightMaxDelta = zeroMaxDelta;
      t22.dims = gridsZero[1] ? `${gridsZero[1].w}×${gridsZero[1].h}` : null;
      sess22.destroy();
      // A strong vertical boundary at mid-frame with high prior strength:
      // the search must still find the true (2,1) sensor shift (median
      // level-0 texel ≈ (1, 0.5)) — data that clearly supports a flow wins.
      const strongEdge = { edge: new Float32Array(W * H), width: W, height: H };
      for (let y = 0; y < H; y++) for (const x of [W / 2 - 1, W / 2, W / 2 + 1]) strongEdge.edge[y * W + x] = 1;
      const gridsEdge = await computeEdgePriorGrids(gpu, frames22,
        { tileSize: opts.tileSize, searchDistance: opts.searchDistance, edgeMap: strongEdge, strength: 4 });
      const tex = gridsEdge[1]?.texels;
      const medOf = (off) => {
        if (!tex) return NaN;
        const v = [];
        for (let i = off; i < tex.length; i += 2) v.push(tex[i]);
        v.sort((a, b) => a - b);
        return v[v.length >> 1];
      };
      t22.strongMedian = [medOf(0), medOf(1)];

      // T22b: align_field_rgba8 X-Trans geometry. Synthetic 16×16 grid with
      // dx = 2·tx (brightness ramp), rendered at scale 30: under correct
      // warp_xtrans placement (tile_width 96, centers on the normalized
      // span of a 768px padded frame) the right edge samples tile 15
      // (dx≈30, full saturation); under warp_bayer math at half_tile=96 the
      // right edge would only reach tile ~7 (dx≈14, half brightness) — the
      // "upper-left quadrant" bug this guards.
      {
        const GN = 16;
        const gtex = new Float32Array(GN * GN * 2); // align_field_rgba8 reads vec2<f32>
        for (let ty = 0; ty < GN; ty++) for (let tx = 0; tx < GN; tx++) {
          gtex[(ty * GN + tx) * 2] = tx * 2;
        }
        const gridBuf2 = gpu.storageFromData('af8-test-grid', gtex);
        const outBuf2 = gpu.zeros('af8-test-out', 256 * 256 * 4);
        gpu.dispatch('align_field_rgba8',
          [{ buffer: gridBuf2 }, { buffer: outBuf2 },
           { buffer: packUniforms(['i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'f32', 'f32', 'f32'],
             [768, 768, 256, 256, GN, GN, 96, 1, 30, 0, 0]) }],
          [32, 32, 1]);
        const packed2 = new Uint32Array(await gpu.readBack(outBuf2, 256 * 256 * 4));
        outBuf2.destroy(); gridBuf2.destroy();
        const brightAt = (ox, oy) => {
          const v = packed2[oy * 256 + ox];
          return Math.max(v & 255, (v >> 8) & 255, (v >> 16) & 255);
        };
        t22.af8Left = brightAt(2, 128);
        t22.af8Center = brightAt(128, 128);
        // ox=240 (sensor ~720, just inside tile 15's center): warp_xtrans
        // averages mostly tile 15 (dx≈30 → near saturation); Bayer math at
        // half_tile=96 would sample tile ~6.5 (dx≈13, half brightness). The
        // extreme edge (ox=250) is dimmer by design: the nonexistent tile
        // 16 contributes zero shift with weight, exactly as the warp does.
        t22.af8Right = brightAt(240, 128);
      }
    }

    // ---- T26: alignment stage capture (inspector Alignment stage slider) ----
    // Plain pyramid stages ride on the inspection session's frame entries;
    // the affine-seeded compute adds the global-affine seed as stage 0;
    // computeRoundedRefinedGrids(captureStages) records each srLK / GN
    // refinement iteration. The final stage must reproduce the final grid
    // bit-exactly (capture must not perturb the search).
    const t26 = {};
    {
      const { computeRoundedRefinedGrids, computeAffineSeededPyramidGrids } = await import('/src/burst/align.js');
      const eqArr = (a, b) => !!a && !!b && a.length === b.length && a.every((v, i) => v === b[i]);
      const frames26 = [mkFrameI(), mkFrameI(4, 2)];
      const sess26 = await performInspection(gpu, frames26,
        { tileSize: 16, searchDistance: 32, refIdx: 0 }, null);
      const f26 = sess26.frame(1);
      // 128px @ tile16/search32 -> 2 levels: pick@1, corrected@0, pick@0
      // (the plain coarsest corrected grid is upsampled zeros — skipped)
      t26.pyramidStages = (f26.stages ?? []).map((s) => `${s.kind}@${s.level}`);
      t26.lastIsFinal = eqArr(f26.stages?.[f26.stages.length - 1]?.texels, f26.texels);
      t26.listLabels = sess26.stageListFor(1).map((s) => s.label);
      // Display scaling: 'corrected' texels are PARENT-level px (copied
      // verbatim by the upsampler) — displayed at level-0 scale they must
      // match the neighbouring pick stages' medians, not sit at half.
      {
        const dispOf = (kindLevel) => {
          const li = sess26.stageListFor(1).findIndex((s) => `${s.kind}@${s.level}` === kindLevel);
          return li >= 0 ? sess26.stageDisplayTexels(1, li) : null;
        };
        const medVec = (arr) => {
          if (!arr) return [NaN, NaN];
          const xs = [], ys = [];
          for (let i = 0; i < arr.length; i += 2) { xs.push(arr[i]); ys.push(arr[i + 1]); }
          xs.sort((a, b) => a - b); ys.sort((a, b) => a - b);
          return [xs[xs.length >> 1], ys[ys.length >> 1]];
        };
        t26.pick1Median = medVec(dispOf('pick@1'));
        t26.corrected0Median = medVec(dispOf('corrected@0'));
        t26.finalMedian = medVec(dispOf('pick@0'));
      }
      const rFin = await sess26.renderFrame(1, { mode: 'alignment', alignmentScale: sess26.alignmentScale, outWidth: 128, outHeight: 128 });
      const rStg = await sess26.renderFrame(1, { mode: 'alignment', alignmentScale: sess26.alignmentScale, outWidth: 128, outHeight: 128, stageIdx: 0 });
      const sumPx = (b) => { let s = 0; for (let i = 0; i < b.rgba.length; i++) s += b.rgba[i]; return s; };
      t26.stageInfo = rStg.info;
      t26.stageRendersDiffer = sumPx(rStg.bitmap) !== sumPx(rFin.bitmap);
      // Warped tab honors the same stageIdx: warp by the stage grid.
      const rWFin = await sess26.renderFrame(1, { mode: 'warped', alignmentScale: sess26.alignmentScale, outWidth: 128, outHeight: 128 });
      const rWStg = await sess26.renderFrame(1, { mode: 'warped', alignmentScale: sess26.alignmentScale, outWidth: 128, outHeight: 128, stageIdx: 0 });
      t26.warpedStageInfo = rWStg.info;
      t26.warpedStageDiffers = sumPx(rWStg.bitmap) !== sumPx(rWFin.bitmap);
      const pre26 = frames26.map((_, i) => i === 0 ? null
        : { texels: f26.texels, w: sess26.tileInfo.w, h: sess26.tileInfo.h });
      sess26.destroy();

      const seeded26 = await computeAffineSeededPyramidGrids(gpu, frames26,
        { tileSize: 16, searchDistance: 32, captureStages: true });
      t26.seededKinds = (seeded26[1].stages ?? []).map((s) => (s.level != null ? `${s.kind}@${s.level}` : s.kind));
      t26.seededLastIsFinal = eqArr(seeded26[1].stages?.[seeded26[1].stages.length - 1]?.texels, seeded26[1].texels);

      for (const [key, align] of [['sr', 'pyramid+srLK'], ['gn', 'pyramid+gnRefine']]) {
        const grids = await computeRoundedRefinedGrids(gpu, frames26, {
          align, tileSize: 16, searchDistance: 32, prealigned: pre26, floatGrids: true, captureStages: true,
        });
        const sts = grids[1]?.stages ?? [];
        let maxDelta = Infinity;
        const last = sts[sts.length - 1]?.texels;
        if (last && grids[1]) {
          maxDelta = 0;
          for (let i = 0; i < last.length; i++) maxDelta = Math.max(maxDelta, Math.abs(last[i] - grids[1].texels[i]));
        }
        t26[`${key}Stages`] = sts.map((s) => `${s.kind}${s.iter}`);
        t26[`${key}LastDelta`] = maxDelta;
      }
    }

    // ---- T27: temporalPrior chain pyramid (pyramid+temporalPrior core) ----
    // Three frames with steadily increasing shift ((0,0), (4,2), (8,4)
    // sensor px): frame 2 aligns stock against the reference, frame 3's
    // search is seeded/scored by frame 2's velocity-predicted posterior and
    // refined by the slope-adjusted LK — both must land on the true shift.
    // Weight 0 (seeded stock search) and LK off (integer picks) variants
    // must not degrade the result either.
    const t27 = {};
    {
      const { computeRoundedRefinedGrids } = await import('/src/burst/align.js');
      const frames27 = [mkFrameI(), mkFrameI(4, 2), mkFrameI(8, 4)];
      const medVec = (arr) => {
        if (!arr) return [NaN, NaN];
        const xs = [], ys = [];
        for (let i = 0; i < arr.length; i += 2) { xs.push(arr[i]); ys.push(arr[i + 1]); }
        xs.sort((a, b) => a - b); ys.sort((a, b) => a - b);
        return [xs[xs.length >> 1], ys[ys.length >> 1]];
      };
      const run27 = (temporalPriorOptions, extra = {}) => computeRoundedRefinedGrids(gpu, frames27, {
        align: 'pyramid+temporalPrior', tileSize: 16, searchDistance: 32,
        floatGrids: true, captureStages: true, temporalPriorOptions, ...extra,
      });
      const grids27 = await run27({ weight: 0.3, sigma: 2, lk: true, velocity: true });
      t27.frame2Median = medVec(grids27[1]?.texels);
      t27.frame3Median = medVec(grids27[2]?.texels);
      const sts27 = grids27[2]?.stages ?? [];
      t27.stageKinds = sts27.map((s) => (s.iter ? `${s.kind}${s.iter}` : `${s.kind}@${s.level}`));
      let maxDelta27 = Infinity;
      const last27 = sts27[sts27.length - 1]?.texels;
      if (last27 && grids27[2]) {
        maxDelta27 = 0;
        for (let i = 0; i < last27.length; i++) maxDelta27 = Math.max(maxDelta27, Math.abs(last27[i] - grids27[2].texels[i]));
      }
      t27.lastDelta = maxDelta27;
      const gridsNoLK = await run27({ weight: 0.3, sigma: 2, lk: false, velocity: true });
      t27.noLKFrame3Median = medVec(gridsNoLK[2]?.texels);
      const gridsW0 = await run27({ weight: 0, sigma: 2, lk: true, velocity: true });
      t27.w0Frame3Median = medVec(gridsW0[2]?.texels);
      // Affine-first innovation form: per-frame global affine A_f carries
      // the (4,2)->(8,4) sensor-px shifts, the chain predicts only the
      // residual innovation — both frames must still land on the shifts.
      const gridsAff = await run27({ weight: 0.3, sigma: 2, lk: true, velocity: true }, { affineFirst: true });
      t27.affineFrame2Median = medVec(gridsAff[1]?.texels);
      t27.affineFrame3Median = medVec(gridsAff[2]?.texels);
      // Smoothness 1: in-search spatial prior (half the level share) + ICM
      // (other half) — medians must still land on the true shifts.
      const gridsSm = await run27({ weight: 0.3, sigma: 2, lk: true, velocity: true, smoothness: 1 });
      t27.smoothFrame2Median = medVec(gridsSm[1]?.texels);
      t27.smoothFrame3Median = medVec(gridsSm[2]?.texels);
    }

    // ---- T28: temporalPrior spatial smoothness ICM ----
    // (a) flat block in a shifted frame: pyramid picks there are
    // arbitrary; ICM (neighbors/median candidates, tied data costs)
    // must pull the block interior to the coherent neighbor flow,
    // while a textured tile keeps its own flow in both runs.
    // (b) two-motion halves (+2 / −2 l0 px) with a vertical SlimSAM
    // edge line: edge-gated ICM must preserve the step across the
    // boundary better than ungated ICM.
    const t28 = {};
    {
      const { computeRoundedRefinedGrids } = await import('/src/burst/align.js');
      const ref28 = mkFrameI();
      const compFlat = mkFrameI(4, 2);
      for (let y = 48; y < 80; y++) for (let x = 48; x < 80; x++) {
        compFlat.data[y * WI + x] = BLACK[(y % 2) * 2 + (x % 2)] + 400;
      }
      const compTwo = mkFrameI(4, 2);
      for (let y = 0; y < HI; y++) for (let x = 64; x < WI; x++) {
        const cell = (y % 2) * 2 + (x % 2);
        const xs = Math.min(Math.max(x + 4, 0), WI - 1), ys = Math.min(Math.max(y - 2, 0), HI - 1);
        compTwo.data[y * WI + x] = Math.max(0, Math.min(WHITE - 1, Math.round(BLACK[cell] + texture(xs, ys))));
      }
      const edge28 = new Float32Array(WI * HI);
      for (let y = 0; y < HI; y++) { edge28[y * WI + 63] = 1; edge28[y * WI + 64] = 1; }
      const edgeMap28 = { edge: edge28, width: WI, height: HI };
      const at28 = (g, tx, ty) => [g.texels[(ty * g.w + tx) * 2], g.texels[(ty * g.w + tx) * 2 + 1]];
      const run28 = (frames, smoothness, edgeMap = null) => computeRoundedRefinedGrids(gpu, frames, {
        align: 'pyramid+temporalPrior', tileSize: 16, searchDistance: 32,
        floatGrids: true, temporalIndices: frames.map((_, i) => i),
        ...(edgeMap ? { edgeMap } : {}),
        temporalPriorOptions: { weight: 0.3, sigma: 2, lk: false, velocity: true, smoothness },
      });
      const flatOff = await run28([ref28, compFlat], 0);
      const flatOn = await run28([ref28, compFlat], 1);
      t28.flatOffCenter = at28(flatOff[1], 3, 3);
      t28.flatOnCenter = at28(flatOn[1], 3, 3);
      t28.flatOffGrid = Array.from(flatOff[1].texels);
      t28.flatOnGrid = Array.from(flatOn[1].texels);
      t28.flatOffTex = at28(flatOff[1], 0, 0);
      t28.flatOnTex = at28(flatOn[1], 0, 0);
      const twoUngated = await run28([ref28, compTwo], 1);
      const twoGated = await run28([ref28, compTwo], 1, edgeMap28);
      t28.twoUngatedL = at28(twoUngated[1], 3, 3); t28.twoUngatedR = at28(twoUngated[1], 4, 3);
      t28.twoGatedL = at28(twoGated[1], 3, 3); t28.twoGatedR = at28(twoGated[1], 4, 3);
      t28.twoGatedL2 = at28(twoGated[1], 2, 3);
    }

    // ---- T25: SlimSAM-embedding coarse levels (pyramid+slimsamEmb core) ----
    // Synthetic 256x256 burst (3 pyramid levels at tile 32 / search 32); the
    // comp frame is the ref shifted by (16, 8) sensor px = (8, 4) level-0 px.
    // The embedding fields are a seeded random 32x32 token field and its exact
    // (2, 1)-token shift, so the coarse embedding levels must lock the shift
    // and the fine intensity levels keep it.
    const t25 = {};
    {
      const { computeSlimSamEmbGrids } = await import('/src/slimsam_align.js');
      const FW = 256, FH = 256;
      const tex24 = (x, y) => {
        const detail = (Math.sin(x * 127.1 + y * 311.7) * 43758.5453) % 1;
        return Math.min(WHITE - 260, Math.round(80 + 0.8 * x + 0.6 * y + 10 * Math.sin(x * 0.35) * Math.cos(y * 0.3) + 150 * detail));
      };
      const mkFrame25 = (dx = 0, dy = 0) => {
        const data = new Uint16Array(FW * FH);
        for (let y = 0; y < FH; y++) for (let x = 0; x < FW; x++) {
          const xs = Math.min(Math.max(x - dx, 0), FW - 1), ys = Math.min(Math.max(y - dy, 0), FH - 1);
          data[y * FW + x] = BLACK[(y % 2) * 2 + (x % 2)] + tex24(xs, ys);
        }
        return { width: FW, height: FH, data, blackLevel: BLACK, whiteLevel: WHITE, cfa: [0, 1, 1, 2], colorMatrix: [0.9505, 0, -0.0006, 0.3181, 0.7288, 0.0248, 0.0447, -0.0178, 0.9622], whiteBalance: [2.1, 1, 1.9, 1], orientation: 1, make: 'TestCam', model: 'PoC-1', name: `t25(${dx},${dy})` };
      };
      const TW25 = 32, TH25 = 32, K25 = 8;
      let seed25 = 1234567;
      const rand25 = () => { seed25 = (seed25 * 1103515245 + 12345) & 0x7fffffff; return seed25 / 0x7fffffff * 2 - 1; };
      const refTok = new Float32Array(TW25 * TH25 * K25);
      for (let n = 0; n < TW25 * TH25; n++) {
        let norm = 0;
        for (let c = 0; c < K25; c++) { const v = rand25(); refTok[n * K25 + c] = v; norm += v * v; }
        norm = Math.sqrt(norm) || 1;
        for (let c = 0; c < K25; c++) refTok[n * K25 + c] /= norm;
      }
      const compTok = new Float32Array(TW25 * TH25 * K25);
      for (let y = 0; y < TH25; y++) for (let x = 0; x < TW25; x++) {
        const sy = Math.min(TH25 - 1, Math.max(0, y - 1)), sx = Math.min(TW25 - 1, Math.max(0, x - 2));
        compTok.set(refTok.subarray((sy * TW25 + sx) * K25, (sy * TW25 + sx) * K25 + K25), (y * TW25 + x) * K25);
      }
      const fields25 = [
        { data: refTok, width: TW25, height: TH25, channels: K25 },
        { data: compTok, width: TW25, height: TH25, channels: K25 },
      ];
      const frames25 = [mkFrame25(), mkFrame25(16, 8)];
      const medOf = (tex, off) => {
        if (!tex) return NaN;
        const v = [];
        for (let i = off; i < tex.length; i += 2) v.push(tex[i]);
        v.sort((a, b) => a - b);
        return v[v.length >> 1];
      };
      const grids25 = await computeSlimSamEmbGrids(gpu, frames25,
        { tileSize: 32, searchDistance: 32, embeddingFields: fields25, embeddingLevels: 3 });
      const tex25 = grids25?.[1]?.texels;
      t25.dims = grids25?.[1] ? `${grids25[1].w}×${grids25[1].h}` : null;
      t25.median = [medOf(tex25, 0), medOf(tex25, 1)];
      const sess25 = await performInspection(gpu, frames25,
        { tileSize: 32, searchDistance: 32, refIdx: 0, slimSamEmbProvider: async (idx) => fields25[idx] }, null);
      t25.sessionSlim = !!sess25.slimSamEmb;
      const stex25 = sess25.frameList.find((f) => f.idx === 1)?.texels;
      t25.sessionMedian = [medOf(stex25, 0), medOf(stex25, 1)];
      sess25.destroy();
    }

    // ---- T23: robustness override blending kernels ----
    const t23 = {};
    {
      const { uploadRobustnessPlanes, applyRobustnessBlend, applyRobustnessBlendVec4, applyRobustnessMismatch } = await import('/src/burst/trust.js');
      const { Plane } = await import('/src/burst/planes.js');
      const { blendRobustnessWeight } = await import('/src/robustness.js');
      const TW = 8, TH = 4, TN = TW * TH;
      const mkOv = () => ({
        strength: Float32Array.from({ length: TN }, (_, i) => [0, 0.5, 1, 0.25][i % 4]),
        value: Float32Array.from({ length: TN }, (_, i) => [1, 0, 0.5, 0.75][i % 4]),
        width: TW, height: TH, version: 0, painted: true, rect: null,
      });
      const sOf = (i) => [0, 0.5, 1, 0.25][i % 4];
      const vOf = (i) => [1, 0, 0.5, 0.75][i % 4];
      // scalar blend, full + windowed
      {
        const w0 = Float32Array.from({ length: TN }, (_, i) => (i % 7) / 6 * 0.8 + 0.1);
        const plane = new Plane(gpu.storageFromData('t23-w', w0), TW, TH);
        const up = uploadRobustnessPlanes(gpu, mkOv(), TW, TH, 't23');
        applyRobustnessBlend(gpu, plane, up);
        up.destroy();
        const got = new Float32Array(await gpu.readBack(plane.buf, TN * 4));
        plane.buf.destroy();
        t23.scalarMaxDelta = Math.max(...got.map((g, i) => Math.abs(g - blendRobustnessWeight(w0[i], sOf(i), vOf(i)))));
      }
      {
        const w0 = Float32Array.from({ length: TN }, (_, i) => (i % 7) / 6 * 0.8 + 0.1);
        const plane = new Plane(gpu.storageFromData('t23-w2', w0), TW, TH);
        const up = uploadRobustnessPlanes(gpu, mkOv(), TW, TH, 't23w');
        applyRobustnessBlend(gpu, plane, up, { x0: 2, y0: 1, x1: 5, y1: 3 });
        up.destroy();
        const got = new Float32Array(await gpu.readBack(plane.buf, TN * 4));
        plane.buf.destroy();
        let outsideOk = true;
        for (let y = 0; y < TH; y++) for (let x = 0; x < TW; x++) {
          const inside = x >= 2 && x < 5 && y >= 1 && y < 3;
          const i = y * TW + x;
          if (!inside && got[i] !== w0[i]) outsideOk = false;
          if (inside && Math.abs(got[i] - blendRobustnessWeight(w0[i], sOf(i), vOf(i))) > 1e-6) outsideOk = false;
        }
        t23.windowOk = outsideOk;
      }
      // vec4 blend (SR robustness plane shape)
      {
        const w0 = Float32Array.from({ length: TN }, (_, i) => (i % 5) / 4);
        const data = new Float32Array(TN * 4);
        for (let i = 0; i < TN; i++) { data[i * 4] = data[i * 4 + 1] = data[i * 4 + 2] = w0[i]; data[i * 4 + 3] = 7; }
        const plane = new Plane(gpu.storageFromData('t23-rob', data), TW, TH, 'vec4f');
        const up = uploadRobustnessPlanes(gpu, mkOv(), TW, TH, 't23v');
        applyRobustnessBlendVec4(gpu, plane, up);
        up.destroy();
        const got = new Float32Array(await gpu.readBack(plane.buf, TN * 16));
        plane.buf.destroy();
        let maxDelta = 0, wOk = true;
        for (let i = 0; i < TN; i++) {
          const want = blendRobustnessWeight(w0[i], sOf(i), vOf(i));
          maxDelta = Math.max(maxDelta, Math.abs(got[i * 4] - want), Math.abs(got[i * 4 + 1] - want), Math.abs(got[i * 4 + 2] - want));
          if (got[i * 4 + 3] !== 7) wOk = false;
        }
        t23.vec4MaxDelta = maxDelta;
        t23.vec4PreservesW = wOk;
      }
      // mismatch transform (frequency trust)
      {
        const m0 = Float32Array.from({ length: TN }, (_, i) => [0.1, 0.12, 0.25, 0.35][i % 4]);
        const plane = new Plane(gpu.storageFromData('t23-mm', m0), TW, TH);
        const up = uploadRobustnessPlanes(gpu, mkOv(), TW, TH, 't23m');
        applyRobustnessMismatch(gpu, plane, up);
        up.destroy();
        const got = new Float32Array(await gpu.readBack(plane.buf, TN * 4));
        plane.buf.destroy();
        let maxDelta = 0;
        for (let i = 0; i < TN; i++) {
          const w = Math.min(1, Math.max(0, 1 - 10 * (m0[i] - 0.2)));
          const w2 = (1 - sOf(i)) * w + sOf(i) * vOf(i);
          maxDelta = Math.max(maxDelta, Math.abs(got[i] - (0.2 + (1 - w2) / 10)));
        }
        t23.mismatchMaxDelta = maxDelta;
      }
      // Operator-level: solid-color frames make overrides observable.
      // WA + trust 'none': exclude comp everywhere -> ref-only center.
      // Spatial pairwise: comp differs everywhere (computed weight ~0);
      // include comp everywhere -> averaged center.
      {
        const { mergeBurst } = await import('/src/burst/orchestrator.js');
        const SW = 64, SH = 48;
        const solid = (sig) => {
          const data = new Uint16Array(SW * SH);
          for (let i = 0; i < data.length; i++) data[i] = 64 + sig;
          return {
            width: SW, height: SH, data, mosaic: 2, blackLevel: [64, 64, 64, 64],
            whiteLevel: 65535, cfa: [0, 1, 1, 2], whiteBalance: [1, 1, 1, 1],
            colorMatrix: [1, 0, 0, 0, 1, 0, 0, 0, 1], orientation: 1, linear: false,
          };
        };
        const framesS = [solid(200), solid(800)];
        const centerPx = (pixels) => pixels[(SH >> 1) * SW + (SW >> 1)];
        const fullOv = (v) => ({
          strength: new Float32Array(SW * SH).fill(1),
          value: new Float32Array(SW * SH).fill(v),
          width: SW, height: SH, version: 0, painted: true, rect: null,
        });
        const waPlan = { algorithm: 'custom', align: 'pyramid', trust: 'none', merge: 'weighted-average', output: 'mosaic', zoom: 1 };
        const waBase = await mergeBurst(gpu, framesS, waPlan,
          { tileSize: 32, searchDistance: 64, noiseReduction: 13, robustnessOverrides: [null, null] }, null);
        const waExcl = await mergeBurst(gpu, framesS, waPlan,
          { tileSize: 32, searchDistance: 64, noiseReduction: 13, robustnessOverrides: [null, fullOv(0)] }, null);
        t23.waBaseCenter = centerPx(waBase.pixels);
        t23.waExcludeCenter = centerPx(waExcl.pixels);
        const spPlan = { algorithm: 'fast', align: 'pyramid', trust: 'spatial', merge: 'spatial-pairwise', output: 'mosaic', zoom: 1 };
        const spBase = await mergeBurst(gpu, framesS, spPlan,
          { tileSize: 32, searchDistance: 64, noiseReduction: 13, robustnessOverrides: [null, null] }, null);
        const spIncl = await mergeBurst(gpu, framesS, spPlan,
          { tileSize: 32, searchDistance: 64, noiseReduction: 13, robustnessOverrides: [null, fullOv(1)] }, null);
        t23.spBaseCenter = centerPx(spBase.pixels);
        t23.spIncludeCenter = centerPx(spIncl.pixels);
      }
    }

    // ---- T24: automatic burst detection (coarse pyramid pair scoring) ----
    const t24 = {};
    {
      const { detectBurstRuns, scoreFramePair, runAlignmentStats, detectionFrameFromRgba } = await import('/src/burst/detect.js');
      const detOpts = { tileSize: 16, searchDistance: 32 };
      // Scene A: the same textured scene, shifted a little per frame.
      const A = [mkFrameI(0, 0), mkFrameI(4, 2), mkFrameI(2, 1), mkFrameI(-2, 1)];
      // A genuinely unrelated frame: seeded white noise on a reversed ramp.
      const other = mkFrameI(0, 0);
      const hash = (x, y) => {
        const v = Math.sin(x * 91.7 + y * 47.3 + 5.1) * 43758.5453;
        return v - Math.floor(v);
      };
      for (let y = 0; y < HI; y++) {
        for (let x = 0; x < WI; x++) {
          const cell = (y % 2) * 2 + (x % 2);
          other.data[y * WI + x] = Math.max(0, Math.min(WHITE - 1, Math.round(BLACK[cell] + 80 + 900 * hash(x, y))));
        }
      }
      other.name = 'unrelated';
      const identical = await scoreFramePair(gpu, A[0], A[0], detOpts);
      const shifted = await scoreFramePair(gpu, A[0], A[1], detOpts);
      const unrelated = await scoreFramePair(gpu, A[0], other, detOpts);
      t24.alignBasic = {
        identical: identical.align, shifted: shifted.align, unrelated: unrelated.align,
        unrelatedFraction: unrelated.inlierFraction, shiftedFraction: shifted.inlierFraction,
        unrelatedCoverage: unrelated.coverage, shiftedCoverage: shifted.coverage,
      };
      const p13 = await scoreFramePair(gpu, A[1], A[2], detOpts);
      const p14 = await scoreFramePair(gpu, A[1], A[3], detOpts);
      t24.pair13Align = p13.align; t24.pair13Fraction = p13.inlierFraction; t24.pair13Coverage = p13.coverage;
      t24.pair14Align = p14.align;
      // unrelated frame in the middle of scene A: the run must bridge it
      const frames24 = [A[0], A[1], other, A[2], A[3]];
      const res = await detectBurstRuns(gpu, frames24.length, {
        ...detOpts, maxGapSeconds: 60,
        decode: async (i) => frames24[i],
      });
      t24.runs = res.runs.map((r) => ({
        indices: r.indices, excluded: r.excluded, meanAlign: runAlignmentStats(r)?.mean ?? null,
      }));
      // a capture-time gap longer than the limit must split the pair
      const timed = [
        { ...A[0], exif: { captureTime: '2024:05:01 12:00:00' } },
        { ...A[1], exif: { captureTime: '2024:05:01 12:00:10' } },
      ];
      const resT = await detectBurstRuns(gpu, 2, {
        ...detOpts, maxGapSeconds: 1, decode: async (i) => timed[i],
      });
      t24.timeSplitRuns = resT.runs.length;
      // preview-shaped detection frames (luma synthesized from RGBA, as the
      // folder scan produces from embedded previews) score through the same
      // GPU pair path: shifted scene high, unrelated scene low
      const mkRgba = (dx = 0, dy = 0) => {
        const rgba = new Uint8ClampedArray(WI * HI * 4);
        for (let y = 0; y < HI; y++) {
          for (let x = 0; x < WI; x++) {
            const xs = Math.min(Math.max(x - dx, 0), WI - 1);
            const ys = Math.min(Math.max(y - dy, 0), HI - 1);
            const v = Math.max(0, Math.min(255, Math.round(texture(xs, ys) / 2)));
            const o = (y * WI + x) * 4;
            rgba[o] = v; rgba[o + 1] = v; rgba[o + 2] = v; rgba[o + 3] = 255;
          }
        }
        return rgba;
      };
      const pfA = detectionFrameFromRgba(mkRgba(), WI, HI, { name: 'preview-a' });
      const pfB = detectionFrameFromRgba(mkRgba(4, 2), WI, HI, { name: 'preview-b' });
      const pfOther = detectionFrameFromRgba(mkRgba(0, 0).map((v, i) => (i % 4 === 3 ? 255 : Math.round(255 * hash(i % WI, (i / WI) | 0)))), WI, HI, { name: 'preview-other' });
      t24.previewAlign = (await scoreFramePair(gpu, pfA, pfB, detOpts)).align;
      const pfOtherScore = await scoreFramePair(gpu, pfA, pfOther, detOpts);
      t24.previewOtherAlign = pfOtherScore.align;
      t24.previewOtherFraction = pfOtherScore.inlierFraction;
      t24.previewOtherCoverage = pfOtherScore.coverage;
      // inspector align-variation scenarios on the coarse grid (center-half
      // subject region vs full frame), to calibrate the detection gate
      const mkRotatedI = (deg) => {
        const th = (deg * Math.PI) / 180, cos = Math.cos(th), sin = Math.sin(th);
        const cx = (WI - 1) / 2, cy = (HI - 1) / 2;
        const data = new Uint16Array(WI * HI);
        for (let y = 0; y < HI; y++) {
          for (let x = 0; x < WI; x++) {
            const rx = x - cx, ry = y - cy;
            const sx = Math.min(WI - 1, Math.max(0, Math.round(cx + rx * cos + ry * sin)));
            const sy = Math.min(HI - 1, Math.max(0, Math.round(cy - rx * sin + ry * cos)));
            data[y * WI + x] = Math.max(0, Math.min(WHITE - 1, Math.round(BLACK[(y % 2) * 2 + (x % 2)] + texture(sx, sy))));
          }
        }
        return { width: WI, height: HI, data, blackLevel: BLACK, whiteLevel: WHITE, cfa: [0, 1, 1, 2], colorMatrix: [0.9505, 0, -0.0006, 0.3181, 0.7288, 0.0248, 0.0447, -0.0178, 0.9622], whiteBalance: [2.1, 1, 1.9, 1], orientation: 1, make: 'TestCam', model: 'PoC-1', name: 'rotated' };
      };
      const mkBlurredI = () => {
        const data = new Uint16Array(WI * HI);
        for (let y = 0; y < HI; y++) {
          for (let x = 0; x < WI; x++) {
            let s = 0, n = 0;
            for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
              const xx = Math.min(WI - 1, Math.max(0, x + dx));
              const yy = Math.min(HI - 1, Math.max(0, y + dy));
              s += texture(xx, yy); n++;
            }
            data[y * WI + x] = Math.max(0, Math.min(WHITE - 1, Math.round(BLACK[(y % 2) * 2 + (x % 2)] + s / n)));
          }
        }
        return { width: WI, height: HI, data, blackLevel: BLACK, whiteLevel: WHITE, cfa: [0, 1, 1, 2], colorMatrix: [0.9505, 0, -0.0006, 0.3181, 0.7288, 0.0248, 0.0447, -0.0178, 0.9622], whiteBalance: [2.1, 1, 1.9, 1], orientation: 1, make: 'TestCam', model: 'PoC-1', name: 'blurred' };
      };
      t24.align = {};
      for (const [name, fr] of [['identical', A[0]], ['shifted', A[1]], ['rotated', mkRotatedI(2)], ['blurred', mkBlurredI()], ['unrelated', other]]) {
        const s = await scoreFramePair(gpu, A[0], fr, detOpts);
        t24.align[name] = { align: s.align, inlierFraction: s.inlierFraction, coverage: s.coverage };
      }
      // subject-motion at realistic scale: 512px frame, subject block well
      // inside the center half displaced by (12,8) sensor px — interior
      // tiles of both populations dominate boundary tiles, so the dominant
      // (background) population is a majority and the pair links. (At 128px
      // the block is nearly all boundary tiles and no population forms.)
      const texBig = (x, y) => {
        const detail = (Math.sin(x * 12.9898 + y * 78.233) * 43758.5453) % 1;
        return 20 + 0.75 * x + 0.5 * y + 10 * Math.sin(x * 0.0875) * Math.cos(y * 0.075) + 4 * Math.sin(x * 0.0275 + y * 0.0175) + 22 * detail;
      };
      const mkBigFrame = (subject = false) => {
        const BW = 512, BH = 512;
        const data = new Uint16Array(BW * BH);
        for (let y = 0; y < BH; y++) {
          for (let x = 0; x < BW; x++) {
            const inBlock = subject && x >= 192 && x < 320 && y >= 192 && y < 320;
            const xs = inBlock ? x - 12 : x, ys = inBlock ? y - 8 : y;
            data[y * BW + x] = Math.max(0, Math.min(WHITE - 1, Math.round(BLACK[(y % 2) * 2 + (x % 2)] + texBig(xs, ys))));
          }
        }
        return { width: BW, height: BH, data, blackLevel: BLACK, whiteLevel: WHITE, cfa: [0, 1, 1, 2], colorMatrix: [0.9505, 0, -0.0006, 0.3181, 0.7288, 0.0248, 0.0447, -0.0178, 0.9622], whiteBalance: [2.1, 1, 1.9, 1], orientation: 1, make: 'TestCam', model: 'PoC-1', name: subject ? 'bigSubject' : 'bigRef' };
      };
      const sSubj = await scoreFramePair(gpu, mkBigFrame(false), mkBigFrame(true), detOpts);
      t24.align.subject = { align: sSubj.align, inlierFraction: sSubj.inlierFraction, coverage: sSubj.coverage };
      // tracking shot at realistic scale: camera pans to follow a centered
      // subject — the subject stays put in frame while the background
      // shifts by (10,0) sensor px. Neither population need be a majority
      // (the block is a large share of the center-half inner tiles, with
      // boundary tiles split between the motions); the pair must link via
      // two-population coverage.
      const mkTrackFrame = () => {
        const BW = 512, BH = 512;
        const data = new Uint16Array(BW * BH);
        for (let y = 0; y < BH; y++) {
          for (let x = 0; x < BW; x++) {
            const inBlock = x >= 166 && x < 346 && y >= 166 && y < 346;
            const xs = inBlock ? x : Math.min(BW - 1, x + 10);
            data[y * BW + x] = Math.max(0, Math.min(WHITE - 1, Math.round(BLACK[(y % 2) * 2 + (x % 2)] + texBig(xs, y))));
          }
        }
        return { width: BW, height: BH, data, blackLevel: BLACK, whiteLevel: WHITE, cfa: [0, 1, 1, 2], colorMatrix: [0.9505, 0, -0.0006, 0.3181, 0.7288, 0.0248, 0.0447, -0.0178, 0.9622], whiteBalance: [2.1, 1, 1.9, 1], orientation: 1, make: 'TestCam', model: 'PoC-1', name: 'tracking' };
      };
      const sTrack = await scoreFramePair(gpu, mkBigFrame(false), mkTrackFrame(), detOpts);
      t24.align.tracking = { align: sTrack.align, inlierFraction: sTrack.inlierFraction, coverage: sTrack.coverage };
    }

    return {
      stage: 'done',
      adapter: `${adapter.info?.vendor || '?'} ${adapter.info?.architecture || ''}`,
      t1: { finite, maxDiffInterior },
      t2: { finite: finite2, maxDiffShifted, unalignedBaseline },
      timings: r1.timings,
      t3: { meanDx, meanDy, tileInfo: session.tileInfo },
      t4: { vIdentical, vShifted, vSubject },
      t5: { matchNoisy, matchShifted, medianDiffMean: session.medianDiffMean, calibrated: session.calibrated,
            progress: session.calibrationProgress },
      t6: renders,
      t6c,
      t6m,
      t8,
      t9,
      t7,
      t10,
      t15,
      t16,
      t17,
      t18,
      t19,
      t20,
      t21,
      t22,
      t23,
      t24,
      t25,
      t26,
      t27,
      t28,
    };
  });

  if (out.stage === 'wgsl-compile') {
    console.log('WGSL COMPILE ERRORS:');
    for (const e of out.errors) console.log('  ' + e);
    failures++;
  } else {
    check('WebGPU adapter', true, out.adapter);
    check('T1 identical frames: all interior samples finite', out.t1.finite);
    check('T1 output ≈ reference in interior (< 6 levels)', out.t1.maxDiffInterior < 6,
      `maxDiff=${out.t1.maxDiffInterior}`);
    check('T2 shifted comp: all interior samples finite', out.t2.finite);
    check(`T2 aligned output closer to ref than unaligned (${out.t2.unalignedBaseline} levels)`,
      out.t2.maxDiffShifted < out.t2.unalignedBaseline,
      `maxDiff=${out.t2.maxDiffShifted.toFixed(0)} vs baseline ${out.t2.unalignedBaseline}`);
    check('T2 aligned output tight (< 25 levels)', out.t2.maxDiffShifted < 25,
      `maxDiff=${out.t2.maxDiffShifted.toFixed(0)}`);
    console.log('timings:', JSON.stringify(out.timings));

    // ---- inspection ----
    check('T3 shifted frame interior alignment ≈ (2,1) l0-px',
      Math.abs(out.t3.meanDx - 2) <= 0.6 && Math.abs(out.t3.meanDy - 1) <= 0.6,
      `median interior shift (${out.t3.meanDx}, ${out.t3.meanDy}) l0-px, grid ${out.t3.tileInfo.w}x${out.t3.tileInfo.h}`);
    check('T3 alignment grid has tiles', out.t3.tileInfo.w >= 4 && out.t3.tileInfo.h >= 4,
      `${out.t3.tileInfo.w}x${out.t3.tileInfo.h}`);
    // Since correct_upsampling_error was ported, the rigidly shifted frame aligns perfectly
    // uniformly inside the ROI (variation 0, like the identical frame) — the metric's signal
    // is now the contrast against the non-rigid subject-motion frame (second check).
    check('T4 ROI variation: rigid frames uniform (identical & shifted ≈ 0)', out.t4.vIdentical <= 0.01 && out.t4.vShifted <= 0.01,
      `identical=${out.t4.vIdentical.toFixed(2)} shifted=${out.t4.vShifted.toFixed(2)}`);
    check('T4 ROI variation: rigid < subject motion', out.t4.vIdentical < out.t4.vSubject && out.t4.vShifted < out.t4.vSubject,
      `identical=${out.t4.vIdentical.toFixed(2)} shifted=${out.t4.vShifted.toFixed(2)} subject=${out.t4.vSubject.toFixed(2)}`);
    check('T5 calibration completed', out.t5.calibrated && out.t5.progress === 3,
      `progress=${out.t5.progress} medianDiffMean=${out.t5.medianDiffMean?.toFixed(2)}`);
    check('T5 brightness match ≈ unit gain for uniform exposure',
      Math.abs(out.t5.matchNoisy.gain - 1) < 0.15,
      `noisy gain=${out.t5.matchNoisy.gain.toFixed(3)} offset=${out.t5.matchNoisy.offset.toFixed(1)}`);
    console.log('T5 shifted match:', JSON.stringify(out.t5.matchShifted));
    for (const [mode, r] of Object.entries(out.t6)) {
      check(`T6 render ${mode}: non-trivial output`, r.nonBlackRatio > 0.1,
        `nonBlack=${(r.nonBlackRatio * 100).toFixed(0)}% — ${r.info.slice(0, 80)}`);
    }
    check('T6c alignment view == CPU mirror of the warp bilinear field', out.t6c.maxDev <= 2,
      `max channel deviation ${out.t6c.maxDev}`);
    for (const [algo, m] of Object.entries(out.t6m)) {
      if (algo === 'ref') continue;
      check(`T6b ${algo} mask: dims`, m.dimsOk, `dims=${m.dims}`);
      check(`T6b ${algo} mask: identical frame weights 1 everywhere`, m.identical > 0.995,
        `identical=${m.identical?.toFixed(4)} — ${m.info.slice(0, 70)}`);
      check(`T6b ${algo} mask: displaced subject loses weight`, m.subject < m.identical,
        `subject=${m.subject?.toFixed(4)} < identical=${m.identical?.toFixed(4)}`);
    }
    check('T6b mask: reference frame renders all-white (weight 1)', out.t6m.ref.mean === 1,
      `mean=${out.t6m.ref.mean}`);
    check('T8 reuse-merge output is pixel-identical to a full align+merge', out.t8.identical,
      `maxDelta=${out.t8.maxDelta} grid=${out.t8.gridDims} reuseMs=${out.t8.reuseMs?.toFixed(0)}`);
    check('T8 block-windowed merge is pixel-identical inside the block',
      out.t8.blockMaxDelta === 0, `blockMaxDelta=${out.t8.blockMaxDelta}`);
    check('T9 merged view renders developed RGB (cached across frames)',
      out.t9 && out.t9.lit > 0.1 && out.t9.colored > 0.02 && out.t9.cached,
      `lit=${((out.t9?.lit || 0) * 100).toFixed(0)}% colored=${((out.t9?.colored || 0) * 100).toFixed(0)}% cached=${out.t9?.cached} — ${(out.t9?.info || '').slice(0, 60)}`);
    check('T7 ref difference render produces output', out.t7.refDiff > 0.1,
      `nonBlack=${(out.t7.refDiff * 100).toFixed(0)}%`);
    for (const k of ['refAfter', 'origAfter', 'diffAfter', 'warpedAfter']) {
      check(`T7 renders after a ref difference render stay non-black (${k})`, out.t7[k] > 0.1,
        `nonBlack=${(out.t7[k] * 100).toFixed(0)}%`);
    }

    // ---- frequency-domain merge (T10) ----
    check('T10 geometry derivation matches the Swift padding math', out.t10.geometryOk,
      `canvas=${out.t10.geometry?.canvasW}×${out.t10.geometry?.canvasH} tiles=${out.t10.geometry?.nTilesX} padMerge=${out.t10.geometry?.padMergeX}`);
    check('T10 robustness parameter derivation matches the Swift formulas', out.t10.paramsOk,
      JSON.stringify(out.t10));
    check('T10 FFT pair round trip (backward∘forward == window·x) < 0.05', out.t10.fftRoundTrip < 0.05,
      `maxErr=${out.t10.fftRoundTrip?.toExponential(2)}`);
    check('T10 place/rgba/bayer round trip preserves values, zero fill intact',
      out.t10.placeRgbaBayer && out.t10.placeRgbaBayer.maxErr < 1e-2 && out.t10.placeRgbaBayer.zeroOk,
      `maxErr=${out.t10.placeRgbaBayer?.maxErr} zeroOk=${out.t10.placeRgbaBayer?.zeroOk}`);
    check('T11 frequency merge, constant identical frames reproduce the reference (< 3)',
      out.t10.flatIdentical < 3, `maxDiff=${out.t10.flatIdentical}`);
    check('T11 frequency merge, textured identical frames stay close (mean < 4, max < 40)',
      out.t10.identical.mean < 4 && out.t10.identical.max < 40,
      `mean=${out.t10.identical.mean?.toFixed(2)} max=${out.t10.identical.max}`);
    check('T12 frequency merge tracks a (2,1)-shifted frame much better than no alignment',
      out.t10.shifted.mean < out.t10.shifted.unalignedMean * 0.5 && out.t10.shifted.mean < 12,
      `merged mean=${out.t10.shifted.mean?.toFixed(1)} vs unaligned ${out.t10.shifted.unalignedMean?.toFixed(1)} (max ${out.t10.shifted.max})`);
    check('T13 frequency merge is deterministic across runs', out.t10.deterministic);
    check('T14 frequency merge: fresh alignment == inspection-grid reuse (bit-identical)',
      out.t10.reuseIdentical);
    check('T14b frequency striped merge: dims exact, tracks shifted frame, accurate at the y=32 seam',
      out.t10.striped.w === 64 && out.t10.striped.h === 64 && out.t10.striped.len === 64 * 64
      && out.t10.striped.mean < out.t10.striped.unalignedMean * 0.5
      && out.t10.striped.seamMean < 2 * out.t10.striped.mean + 1
      && out.t10.striped.timingsOk && out.t10.striped.freqOk
      && out.t10.striped.rangedLoads === 4 // 2 bands × 2 slots, all ranged
      && out.t10.striped.opfs.pixelsNull && out.t10.striped.opfs.size === 64 * 64 * 2 && out.t10.striped.opfs.mismatches === 0
      && out.t10.striped.streamedDng.size > 4096 && out.t10.striped.streamedDng.magic === 73, // 'I' of TIFF 'II'
      JSON.stringify(out.t10.striped));
    console.log('T10 details:', JSON.stringify(out.t10, (k, v) => typeof v === 'number' ? +v.toFixed(4) : v));

    // ---- super-resolution merge (T15) ----
    check('T15 padded plane (non-zero padX/padY) keeps R/B bit-exact vs the reference samples, RGGB + GBRG',
      out.t15.padded.padX > 0 && out.t15.padded.padY > 0
      && Object.values(out.t15.padded.perCfa).every((r) => r.maxRB === 0 && r.meanG < 6),
      JSON.stringify(out.t15.padded));
    check('T15i Noise reduction drives the SR kernel scale (2^((NR-13)/10))',
      (() => {
        const { base_kd, lo_kd, hi_kd, base_kn, lo_kn, hi_kn, base_dn, lo_dn, hi_dn } = out.t15.nrScale;
        const rLo = 2 ** ((0 - 13) / 10), rHi = 2 ** ((23 - 13) / 10);
        const near = (a, b) => Math.abs(a - b) < 1e-3 * Math.max(1, b);
        // k_detail carries the scale; k_denoise is a ratio (unchanged), and the
        // effective denoise width k_detail·k_denoise scales linearly with it.
        return near(lo_kd, base_kd * rLo) && near(hi_kd, base_kd * rHi) &&
               near(lo_kn, base_kn) && near(hi_kn, base_kn) &&
               near(lo_dn, base_dn * rLo) && near(hi_dn, base_dn * rHi);
      })(),
      JSON.stringify(out.t15.nrScale, (k, v) => typeof v === 'number' ? +v.toFixed(4) : v));
    check('T15j kernel σ floor: every Ω eigenvalue ≥ KERNEL_SIGMA_MIN² at NR 0',
      out.t15.nr0MinEig >= 0.25 * 0.25 - 1e-5, `minEig=${out.t15.nr0MinEig}`);
    check('T15j NR 0 keeps R/B center channels bit-exact at 1× (σ floor ≈ no blur)',
      out.t15.nr0Exact.maxD === 0 && out.t15.nr0Exact.checkedRB > 1000, JSON.stringify(out.t15.nr0Exact));
    check('T15j NR 0 at 2×: every channel is a convex combination of its gather-window samples (no zero support)',
      out.t15.nr0Zoom2Support.outOfRange === 0, JSON.stringify(out.t15.nr0Zoom2Support));
    check('T15h GAT-before-decimation keeps noise kernels wide + isotropic',
      out.t15.noiseScale.good.medRatio <= 2.5 && out.t15.noiseScale.bad.medRatio >= 4 &&
      out.t15.noiseScale.good.medTrace >= out.t15.noiseScale.bad.medTrace,
      `good trace=${out.t15.noiseScale.good.medTrace.toFixed(3)} ratio=${out.t15.noiseScale.good.medRatio.toFixed(2)} | bad trace=${out.t15.noiseScale.bad.medTrace.toFixed(3)} ratio=${out.t15.noiseScale.bad.medRatio.toFixed(2)}`);
    check('T15 kernel anisotropy: the narrow axis of Ω is perpendicular to the edge (vertical, horizontal, ±45° gratings)',
      ['vert', 'horiz', 'diag', 'diag2'].every((k) => out.t15.orientation[k].checked >= 4 && out.t15.orientation[k].worst < 0.02),
      JSON.stringify(out.t15.orientation, (k, v) => typeof v === 'number' ? +v.toFixed(4) : v));
    check('T15 1× output is RGB at W×H',
      out.t15.dims1.w === 64 && out.t15.dims1.h === 64 && out.t15.dims1.len === out.t15.dims1.rgbLen,
      JSON.stringify(out.t15.dims1));
    check('T15 1× identical frames: no non-finite samples', out.t15.identical1x.nonFinite === 0,
      `nonFinite=${out.t15.identical1x.nonFinite}`);
    check('T15 1× identical frames: channels ≈ Bayer samples (mean < 6, max < 40)',
      out.t15.identical1x.mean < 6 && out.t15.identical1x.max < 40,
      `mean=${out.t15.identical1x.mean?.toFixed(2)} max=${out.t15.identical1x.max?.toFixed(1)} (SNR est ${out.t15.snr?.toFixed(1)} dB)`);
    check('T15 merge is deterministic across runs', out.t15.deterministic);
    check('T15 LK refines a 0.5 px sub-pixel shift to ≈ (0.25, 0.25) level-0 px',
      Math.abs(out.t15.subpixelFlow.mx - 0.25) < 0.15 && Math.abs(out.t15.subpixelFlow.my - 0.25) < 0.15,
      `median flow (${out.t15.subpixelFlow.mx?.toFixed(3)}, ${out.t15.subpixelFlow.my?.toFixed(3)}) l0-px`);
    check('T15 2× output dims double', out.t15.dims2.w === 128 && out.t15.dims2.h === 128,
      JSON.stringify(out.t15.dims2));
    check('T15 2× merge beats nearest-neighbor upscale against the true sub-pixel scene',
      out.t15.zoom2.srErr < out.t15.zoom2.nnErr,
      `SR err=${out.t15.zoom2.srErr?.toFixed(2)} vs NN err=${out.t15.zoom2.nnErr?.toFixed(2)}`);
    check('T15 fractional zooms (1.4×/1.5×): dims round(W·z), zoom echoed, beats NN vs true scene',
      [1.4, 1.5].every((z) => { const r = out.t15.fracZoom?.[z]; return r && r.w === r.expW && r.h === r.expH && r.zoomEcho === z && r.nonFinite === 0 && r.srErr < r.nnErr; }),
      JSON.stringify(out.t15.fracZoom, (k, v) => typeof v === 'number' ? +v.toFixed(3) : v));
    check('T15 striped fractional zoom: dims/length exact, finite, accurate at band seams (yPhase)',
      (() => { const r = out.t15.fracStriped; return r && r.w === r.expW && r.h === r.expH && r.len === r.expLen && r.nonFinite === 0 && r.seamErr !== null && r.seamErr < 2 * r.srErr + 1; })(),
      JSON.stringify(out.t15.fracStriped, (k, v) => typeof v === 'number' ? +v.toFixed(3) : v));
    check('T15 noisy comparison frame keeps the merge finite', out.t15.noisyFinite === 0,
      `nonFinite=${out.t15.noisyFinite}`);
    check('T15 super-res: fresh alignment == inspection-grid reuse (bit-identical)', out.t15.reuseIdentical);
    check('T15-reg SR regularization toggles: finite pixels/flows (each + all)',
      Object.values(out.t15.reg ?? {}).every((v) => v === 0), JSON.stringify(out.t15.reg));
    check('T15k per-frame merge diagnostics: per-frame planes re-sum to the totals, Σnum/Σden reproduces the output, identical frames split weights 50/50',
      out.t15.diag && out.t15.diag.framesN === 2 && out.t15.diag.w === out.t15.dims1.w && out.t15.diag.h === out.t15.dims1.h && out.t15.diag.D === 1
        && out.t15.diag.nonFiniteDg === 0 && out.t15.diag.totalGe0
        && out.t15.diag.denResidual < 0.5 && out.t15.diag.ratioErr <= 1.0 && out.t15.diag.ratioN > 0
        && out.t15.diag.halfErr < 0.01,
      JSON.stringify(out.t15.diag));
    check('T15l full-res diagnostics recompute (zoomed view) == the merge accumulators (fit overview), rendered via the recompute path',
      out.t15.hires && !out.t15.hires.error && out.t15.hires.hiIsHiRes && out.t15.hires.fitIsOverview
        && out.t15.hires.hiNonBlack && out.t15.hires.maxDiff <= 1,
      JSON.stringify(out.t15.hires));
    for (const key of ['hiresRef', 'hiresSumWeights']) {
      const r = out.t15[key];
      check(`T15l ${key === 'hiresRef' ? 'reference frame (slot 0)' : 'Σ Weights (all-frame band)'} recompute == the merge accumulators, rendered via the recompute path`,
        r && !r.error && r.hiIsHiRes && r.fitIsOverview && r.hiNonBlack && r.maxDiff <= 1,
        JSON.stringify(r));
    }
    check('T15m gather area (Jacobian) factor (downscale 6): den == independent JS gather × clamped area (uniform / compress×0.25 / folded→min / stretch→max=1)',
      out.t15.area && !out.t15.area.error && out.t15.area.uniform < 2e-3 && out.t15.area.compress < 2e-3 && out.t15.area.folded < 2e-3 && out.t15.area.stretch < 2e-3 && out.t15.area.areaMax === 1
        && out.t15.area.disabledCompress < 2e-3 && out.t15.area.disabledFolded < 2e-3,
      JSON.stringify(out.t15.area));
    check('T15n padded flow-grid lookup (padX/padY = 16): sr_robust + sr_merge read tile (1,1) at unpadded center (16,16)',
      out.t15.padFlow && !out.t15.padFlow.error && out.t15.padFlow.robAtCenter > 0.85 && Math.abs(out.t15.padFlow.mergedR - 118) < 0.05,
      JSON.stringify(out.t15.padFlow));
    check('T15o Jacobian diagnostics bounds retained (default (0.05,1), disabled (1,1))',
      out.t15.jacDiag && !out.t15.jacDiag.error
        && out.t15.jacDiag.on.min === 0.05 && out.t15.jacDiag.on.max === 1
        && out.t15.jacDiag.off.min === 1 && out.t15.jacDiag.off.max === 1,
      JSON.stringify(out.t15.jacDiag));
    check('T15p HF-only SR merge: same-colour blur (red impulse reduced most, green less, red neighbour negative), before=after at zero flow, both modes finite + recorded',
      out.t15.hf && !out.t15.hf.error && out.t15.hf.nonFinite === 0
        && out.t15.hf.hfRed > 300 && out.t15.hf.hfRed < 460
        && out.t15.hf.hfGreen > 600 && out.t15.hf.hfGreen < 750 && out.t15.hf.hfGreen > out.t15.hf.hfRed + 200
        && out.t15.hf.hfRedNeighbour < -40
        && out.t15.hf.beforeAfterZeroFlowDiff === 0
        && out.t15.hf.maxDiffRaw > 10
        && out.t15.hf.hfMean > 470 && out.t15.hf.hfMean < 550
        && Math.abs(out.t15.hf.lfRed + out.t15.hf.hfRed - 1000) < 2
        && Math.abs(out.t15.hf.recMean - out.t15.hf.rawMean) < 25
        && out.t15.hf.hfBoxRed > 850 && out.t15.hf.hfBoxRedNeighbour < -30
        && out.t15.hf.lfBoxRed > 30 && out.t15.hf.lfBoxRed < 120 && Math.abs(out.t15.hf.lfBoxRed + out.t15.hf.hfBoxRed - 1000) < 2
        && Math.abs(out.t15.hf.boxRecMean - out.t15.hf.rawMean) < 25
        && out.t15.hf.diagBox?.kernel === 'box' && out.t15.hf.diagBox?.radius === 32 && out.t15.hf.diagBox?.recombine === true
        && out.t15.hf.diagBefore?.when === 'before' && out.t15.hf.diagBefore?.radius === 4 && out.t15.hf.diagBefore?.sigma === 2
        && out.t15.hf.diagAfter?.when === 'after'
        && out.t15.hf.diagOff === null,
      JSON.stringify(out.t15.hf));
    check('T15p HF display modes (warped): LF preserves mean, HF+grey centres ~128, HF+refLF differs from normal',
      out.t15.hfDisplay && !out.t15.hfDisplay.error
        && out.t15.hfDisplay.lf.every((v, i) => Math.abs(v - out.t15.hfDisplay.normal[i]) < 12)
        && out.t15.hfDisplay.grey.every((v) => v > 118 && v < 138)
        && out.t15.hfDisplay.reflfDiff > 1,
      JSON.stringify(out.t15.hfDisplay));
    console.log('T15 details:', JSON.stringify(out.t15, (k, v) => typeof v === 'number' ? +v.toFixed(4) : v));

    // ---- LK-Reloaded merge (T16) ----
    check('T16 identical frames + sliding-DCT prior ≈ reference samples (mean < 6, max < 30)',
      out.t16.prior.nonFinite === 0 && out.t16.prior.mean < 6 && out.t16.prior.max < 30,
      `mean=${out.t16.prior.mean?.toFixed(2)} max=${out.t16.prior.max}`);
    check('T16 identical frames, no prior, converge to the data exactly (mean == 0)',
      out.t16.noPrior.nonFinite === 0 && out.t16.noPrior.mean < 0.5,
      `mean=${out.t16.noPrior.mean?.toFixed(3)} max=${out.t16.noPrior.max}`);
    check('T16 (2,1)-shifted frame absorbed by the affine Gauss-Newton refinement',
      out.t16.shifted.nonFinite === 0 && out.t16.shifted.mean < 8 && out.t16.shifted.max < 40,
      `mean=${out.t16.shifted.mean?.toFixed(2)} max=${out.t16.shifted.max}`);
    check('T16 merge is deterministic across runs (fixed-point adjoint)', out.t16.deterministic);
    check('T16 2× zoom output is 128×128 RGB, finite',
      out.t16.zoom2.w === 128 && out.t16.zoom2.h === 128 && out.t16.zoom2.bad === 0,
      JSON.stringify(out.t16.zoom2));
    check('T16 prealigned-grid reuse ≈ fresh alignment (max delta < 4)',
      out.t16.reuseMaxDelta < 4, `maxDelta=${out.t16.reuseMaxDelta}`);
    check('T16 block-windowed merge is pixel-identical inside the block',
      out.t16.blockMaxDelta === 0, `blockMaxDelta=${out.t16.blockMaxDelta}`);
    console.log('T16 details:', JSON.stringify(out.t16, (k, v) => typeof v === 'number' ? +v.toFixed(4) : v));

    // ---- X-Trans (6x6 CFA) merges (T17) ----
    check('T17 spatial: identical X-Trans frames reproduce the reference (finite, max < 6)',
      out.t17.spatialIdentical.nonFinite === 0 && out.t17.spatialIdentical.max < 6,
      `mean=${out.t17.spatialIdentical.mean?.toFixed(2)} max=${out.t17.spatialIdentical.max} nonFinite=${out.t17.spatialIdentical.nonFinite}`);
    check('T17 spatial: (12,12)-shifted frame aligned far below the unaligned baseline',
      out.t17.spatialShifted.nonFinite === 0
      && out.t17.spatialShifted.mean < 2 && out.t17.spatialShifted.max < 8,
      `mean=${out.t17.spatialShifted.mean?.toFixed(2)} max=${out.t17.spatialShifted.max} vs unaligned mean ${out.t17.spatialUnalignedMean?.toFixed(1)}`);
    check('T17 inspection: (12,12)-shifted frame reports a (2,2) level-0 shift on a mosaic-scaled grid',
      out.t17.grid.w >= 4 && out.t17.grid.h >= 4 && out.t17.grid.downscale === 6
      && Math.abs(out.t17.grid.medDx - 2) <= 0.6 && Math.abs(out.t17.grid.medDy - 2) <= 0.6,
      `grid ${out.t17.grid.w}x${out.t17.grid.h} downscale=${out.t17.grid.downscale}, median shift (${out.t17.grid.medDx}, ${out.t17.grid.medDy}) l0-px`);
    check('T17 spatial: fresh alignment == inspection-grid reuse (bit-identical)', out.t17.reuseIdentical,
      `maxDelta=${out.t17.reuseMaxDelta}`);
    check('T17 frequency: identical X-Trans frames reproduce the reference (finite, max < 3)',
      out.t17.freqFlat.nonFinite === 0 && out.t17.freqFlat.max < 3,
      `mean=${out.t17.freqFlat.mean?.toFixed(2)} max=${out.t17.freqFlat.max} nonFinite=${out.t17.freqFlat.nonFinite}`);
    check('T17 frequency: (12,12)-shifted frame tracks much better than no alignment',
      out.t17.freqShifted.nonFinite === 0
      && out.t17.freqShifted.mean < out.t17.freqUnalignedMean * 0.5
      && out.t17.freqShifted.mean < 14,
      `mean=${out.t17.freqShifted.mean?.toFixed(2)} vs unaligned ${out.t17.freqUnalignedMean?.toFixed(1)} (max ${out.t17.freqShifted.max})`);
    check('T17 frequency: fresh alignment == inspection-grid reuse (bit-identical)', out.t17.freqReuseIdentical);
    check('T17 frequency striped: dims exact, (12,12) shift tracks, accurate at period-48 seams',
      out.t17.freqStriped.dims.w === 384 && out.t17.freqStriped.dims.h === 256
      && out.t17.freqStriped.dims.len === 384 * 256
      && out.t17.freqStriped.nonFinite === 0
      && out.t17.freqStriped.mean < out.t17.freqStriped.unalignedMean * 0.5
      && out.t17.freqStriped.seamMean !== null && out.t17.freqStriped.seamMean < 2 * out.t17.freqStriped.mean + 1,
      JSON.stringify(out.t17.freqStriped));
    console.log('T17 details:', JSON.stringify(out.t17, (k, v) => typeof v === 'number' ? +v.toFixed(4) : v));

    // ---- LK-Reloaded on X-Trans (T18) ----
    check('T18 colored scene: each CFA site returns its own channel (mean < 1.5 — the cfa36 table pin)',
      out.t18.colored.xt.nonFinite === 0 && out.t18.colored.xt.mean < 1.5,
      `xt=${out.t18.colored.xt.mean} (bayer=${out.t18.colored.by.mean})`);
    check('T18 identical frames + sliding-DCT prior runs sane on X-Trans (finite, mean < 40)',
      out.t18.prior.xt.nonFinite === 0 && out.t18.prior.xt.mean < 40,
      `xt=${out.t18.prior.xt.mean?.toFixed(2)} (bayer=${out.t18.prior.by.mean?.toFixed(2)} — the DCT prior strength on X-Trans is not yet tuned, see README)`);
    check('T18 identical frames, no prior, converge to the data at every CFA site (mean < 1.5)',
      out.t18.noPrior.nonFinite === 0 && out.t18.noPrior.mean < 1.5,
      `mean=${out.t18.noPrior.mean?.toFixed(3)} max=${out.t18.noPrior.max}`);
    check('T18 (12,12)-shifted frame absorbed by the affine Gauss-Newton refinement (finite, mean < 12)',
      out.t18.shifted.xt.nonFinite === 0 && out.t18.shifted.xt.mean < 12,
      `xt=${out.t18.shifted.xt.mean?.toFixed(2)} (bayer=${out.t18.shifted.by.mean?.toFixed(2)})`);
    check('T18 solver motion field reports the absorbed shift at consensus tiles (−12,−12 ± 2 px)',
      out.t18.motion && out.t18.motion.consensusTiles > 0
      && Math.abs(out.t18.motion.tx + 12) < 2 && Math.abs(out.t18.motion.ty + 12) < 2,
      JSON.stringify(out.t18.motion));
    check('T18 merge is deterministic across runs (fixed-point adjoint)', out.t18.deterministic);
    check('T18 2× zoom output is 768×512 RGB, finite',
      out.t18.zoom2.w === 768 && out.t18.zoom2.h === 512 && out.t18.zoom2.bad === 0,
      JSON.stringify(out.t18.zoom2));
    check('T18 prealigned-grid reuse ≈ fresh alignment (max delta < 4)',
      out.t18.reuseMaxDelta < 4, `maxDelta=${out.t18.reuseMaxDelta}`);
    console.log('T18 details:', JSON.stringify(out.t18, (k, v) => typeof v === 'number' ? +v.toFixed(4) : v));

    // ---- Wronski super-resolution on X-Trans (T19) ----
    // NOTE on the textured-scene threshold: unlike Bayer (where the 3×3
    // gather's same-color sites all sit ≥ 2.5 px² from the scene point, so the
    // center sample dominates and the output reproduces single samples), the
    // X-Trans table has SAME-COLOR horizontal/vertical neighbours at the
    // center's own distance (√0.5 px) — the merge legitimately averages those
    // pairs, so single-sample comparison floors around ~9 mean / ~58 max on
    // this high-frequency scene even for an ideal kernel. The strict channel
    // pin therefore runs on a smooth per-color scene (below); a scrambled CFA
    // table fails EITHER check by an order of magnitude.
    check('T19 smooth per-color scene: each channel reproduces its ramp + own CFA-table offset (mean < 3 — the cfa36 pin)',
      out.t19.colored.nonFinite === 0 && out.t19.colored.mean < 3,
      `mean=${out.t19.colored.mean?.toFixed(2)} max=${out.t19.colored.max?.toFixed(1)}`);
    check('T19 1× identical textured X-Trans frames track the reference (interior, mean < 16 — the pair-averaging floor is ~9; unaligned is 98)',
      out.t19.identical.nonFinite === 0 && out.t19.identical.mean < 16,
      `mean=${out.t19.identical.mean?.toFixed(2)} max=${out.t19.identical.max?.toFixed(1)} dims=${out.t19.dims1.w}×${out.t19.dims1.h}`);
    check('T19 (12,12)-shifted frame: LK flow reports (±4,±4) LK-plane px and the merge beats the unaligned baseline',
      Math.abs(Math.abs(out.t19.flow.medDx) - 4) <= 0.5 && Math.abs(Math.abs(out.t19.flow.medDy) - 4) <= 0.5
      && out.t19.shifted.nonFinite === 0 && out.t19.shifted.mean < out.t19.unalignedMean * 0.5,
      `flow=(${out.t19.flow.medDx},${out.t19.flow.medDy}) lk-px, merged mean=${out.t19.shifted.mean?.toFixed(2)} vs unaligned ${out.t19.unalignedMean?.toFixed(1)}`);
    check('T19 merge is deterministic across runs', out.t19.deterministic);
    check('T19 inspection-grid reuse is bit-identical to fresh alignment', out.t19.reuseIdentical);
    check('T19 2× zoom output is 768×512 RGB, finite',
      out.t19.zoom2.w === 768 && out.t19.zoom2.h === 512 && out.t19.zoom2.bad === 0,
      JSON.stringify(out.t19.zoom2));
    console.log('T19 details:', JSON.stringify(out.t19, (k, v) => typeof v === 'number' ? +v.toFixed(4) : v));
    check('T20 weighted-average + spatial trust (int warp): identical reproduces ref, shifted tracks',
      out.t20.waSpatialInt.identical.nonFinite === 0 && out.t20.waSpatialInt.identical.mean < 3
      && out.t20.waSpatialInt.shifted.mean < 5,
      JSON.stringify(out.t20.waSpatialInt));
    check('T20 weighted-average + SR-LK float field + spatial trust (packed warp): identical exact, shifted tracks',
      out.t20.waSrLKFloatSpatial.identical.nonFinite === 0 && out.t20.waSrLKFloatSpatial.identical.mean < 3
      && out.t20.waSrLKFloatSpatial.shifted.mean < 8,
      JSON.stringify(out.t20.waSrLKFloatSpatial));
    check('T20 weighted-average + freq-mismatch trust: identical reproduces ref, shifted tracks',
      out.t20.waFreqTrust.identical.nonFinite === 0 && out.t20.waFreqTrust.identical.mean < 3
      && out.t20.waFreqTrust.shifted.mean < 6,
      JSON.stringify(out.t20.waFreqTrust));
    check('T20 weighted-average + SR R-hat trust: identical reproduces ref, shifted tracks',
      out.t20.waSrTrust.identical.nonFinite === 0 && out.t20.waSrTrust.identical.mean < 3
      && out.t20.waSrTrust.shifted.mean < 8,
      JSON.stringify(out.t20.waSrTrust));
    check('T20 rounded srLK float -> spatial-pairwise: identical reproduces ref, shifted tracks',
      out.t20.roundedSrLKToSpatial.identical.nonFinite === 0 && out.t20.roundedSrLKToSpatial.identical.mean < 3
      && out.t20.roundedSrLKToSpatial.shifted.mean < 5,
      JSON.stringify(out.t20.roundedSrLKToSpatial));
    check('T20 rounded gnRefine float -> freq-wiener: identical reproduces ref, shifted tracks',
      out.t20.roundedGnToFreq.identical.nonFinite === 0 && out.t20.roundedGnToFreq.identical.mean < 3
      && out.t20.roundedGnToFreq.shifted.mean < 6,
      JSON.stringify(out.t20.roundedGnToFreq));
    check('T20 affine-local sampled -> spatial-pairwise: identical reproduces ref, shifted tracks',
      out.t20.affineToSpatial.identical.nonFinite === 0 && out.t20.affineToSpatial.identical.mean < 3
      && out.t20.affineToSpatial.shifted.mean < 5,
      JSON.stringify(out.t20.affineToSpatial));
    check('T20 affine-local sampled -> freq-wiener: identical reproduces ref, shifted tracks',
      out.t20.affineToFreq.identical.nonFinite === 0 && out.t20.affineToFreq.identical.mean < 3
      && out.t20.affineToFreq.shifted.mean < 6,
      JSON.stringify(out.t20.affineToFreq));
    check('T20 affine-local sampled -> weighted-average (packed warp): identical reproduces ref, shifted tracks',
      out.t20.affineToWeighted.identical.nonFinite === 0 && out.t20.affineToWeighted.identical.mean < 3
      && out.t20.affineToWeighted.shifted.mean < 8,
      JSON.stringify(out.t20.affineToWeighted));
    check('T20 temporalPrior rounded -> spatial-pairwise: identical reproduces ref, shifted tracks',
      out.t20.temporalToSpatial.identical.nonFinite === 0 && out.t20.temporalToSpatial.identical.mean < 3
      && out.t20.temporalToSpatial.shifted.mean < 5,
      JSON.stringify(out.t20.temporalToSpatial));
    check('T20 temporalPrior sampled -> weighted-average (packed warp): identical reproduces ref, shifted tracks',
      out.t20.temporalToWeighted.identical.nonFinite === 0 && out.t20.temporalToWeighted.identical.mean < 3
      && out.t20.temporalToWeighted.shifted.mean < 8,
      JSON.stringify(out.t20.temporalToWeighted));
    check('T20 weighted-average merge is deterministic', out.t20.deterministic === true);
    check('T20 weighted-average rejects a moved subject better than a naive average',
      out.t20.subject.waErr < out.t20.subject.naiveErr * 0.6,
      `waErr=${out.t20.subject.waErr?.toFixed(2)} naive=${out.t20.subject.naiveErr?.toFixed(2)}`);
    console.log('T20 details:', JSON.stringify(out.t20));
    // ---- reference trial (T21) ----
    {
      const selA = out.t21.blurredCenter.selection;
      const scoreA = (idx) => selA?.results?.find((r) => r.idx === idx)?.score;
      check('T21 trial: sharp challenger displaces a blurred center reference',
        out.t21.blurredCenter.refIdx === 1 && selA?.switched === true
        && scoreA(1) < scoreA(2),
        `ref=${out.t21.blurredCenter.refIdx} centerRough=${scoreA(2)?.toFixed(3)} sharpRough=${scoreA(1)?.toFixed(3)}`);
      check('T21 trial: winner probe grids reused bit-identically in the full pass',
        out.t21.blurredCenter.probeReuseMaxDelta === 0,
        `maxDelta=${out.t21.blurredCenter.probeReuseMaxDelta}`);
      check('T21 trial: all-sharp burst keeps the center baseline (no switch on clean fields)',
        out.t21.calm.refIdx === 2 && out.t21.calm.selection?.switched === false,
        `ref=${out.t21.calm.refIdx} scores=${JSON.stringify(out.t21.calm.selection?.results?.map((r) => +r.score.toFixed(3)))}`);
      check('T21 trial: explicit refIdx skips the trial (refSelection null)',
        out.t21.explicitSkipsTrial === true);
      {
        const selR = out.t21.roiTrial?.selection;
        const scoreR = (idx) => selR?.results?.find((r) => r.idx === idx)?.score;
        check('T21 ROI trial: subject-blurred center displaced by sharp challenger',
          out.t21.roiTrial?.refIdx === 1 && selR?.switched === true && selR?.roiUsed === true
          && scoreR(1) < scoreR(2),
          `ref=${out.t21.roiTrial?.refIdx} centerRoiRough=${scoreR(2)?.toFixed(3)} sharpRoiRough=${scoreR(1)?.toFixed(3)}`);
        check('T21 ROI trial: same burst under a global trial keeps the center',
          out.t21.roiTrialGlobal?.refIdx === 2 && out.t21.roiTrialGlobal?.selection?.switched === false,
          `ref=${out.t21.roiTrialGlobal?.refIdx}`);
      }
      {
        const selB = out.t21.bboxTrial?.selection;
        const totalB = (idx) => selB?.results?.find((r) => r.idx === idx)?.score;
        check('T21 bbox trial: rect-blurred frame has the highest total residual and loses outright',
          out.t21.bboxTrial?.refIdx !== 2 && selB?.mode === 'bbox-align'
          && totalB(2) > totalB(out.t21.bboxTrial?.refIdx),
          `ref=${out.t21.bboxTrial?.refIdx} totals=${JSON.stringify(selB?.results?.map((r) => +r.score.toFixed(2)))}`);
        check('T21 bbox trial: each candidate scored over n−1 crop alignments',
          (selB?.results ?? []).every((r) => r.pairs === 4),
          `pairs=${JSON.stringify(selB?.results?.map((r) => r.pairs))}`);
        check('T21 bbox trial: degenerate bbox skips the trial, seed candidate stays',
          out.t21.bboxTrialDegenerate?.selection?.skipped !== undefined
          && out.t21.bboxTrialDegenerate?.refIdx === 0,
          `ref=${out.t21.bboxTrialDegenerate?.refIdx} sel=${JSON.stringify(out.t21.bboxTrialDegenerate?.selection)}`);
      }
      console.log('T21 details:', JSON.stringify(out.t21));
    }
    if (out.t22) {
      check('T22 edge-prior kernels: strength 0 reproduces the plain pyramid grids bit-exactly',
        out.t22.zeroWeightMaxDelta === 0, `maxDelta=${out.t22.zeroWeightMaxDelta} dims=${out.t22.dims}`);
      check('T22 edge-prior search: strong boundary + strength 4 still finds the true shift',
        Math.abs(out.t22.strongMedian[0] - 1) <= 0.6 && Math.abs(out.t22.strongMedian[1] - 0.5) <= 0.6,
        `median=${JSON.stringify(out.t22.strongMedian)}`);
      check('T22 align-field X-Trans geometry: full grid spanned (no 2x quadrant compression)',
        out.t22.af8Left < 40 && out.t22.af8Right > 180
        && out.t22.af8Center > 70 && out.t22.af8Center < 190 && out.t22.af8Right > out.t22.af8Center + 40,
        `left=${out.t22.af8Left} center=${out.t22.af8Center} right=${out.t22.af8Right}`);
      console.log('T22 details:', JSON.stringify(out.t22));
    }
    if (out.t26) {
      check('T26 stages: plain pyramid captures pick/corrected per level, last = final grid bit-exactly',
        JSON.stringify(out.t26.pyramidStages) === JSON.stringify(['pick@1', 'corrected@0', 'pick@0'])
          && out.t26.lastIsFinal === true
          && out.t26.listLabels.length === 3,
        JSON.stringify(out.t26.pyramidStages));
      check('T26 stages: corrected stage displays at parent-unit scale (median matches pick@1, not half)',
        Math.abs(out.t26.corrected0Median[0] - out.t26.pick1Median[0]) <= 0.6
          && Math.abs(out.t26.corrected0Median[1] - out.t26.pick1Median[1]) <= 0.6
          && Math.abs(out.t26.corrected0Median[0] - out.t26.finalMedian[0]) <= 0.6,
        `corrected0=${JSON.stringify(out.t26.corrected0Median)} pick1=${JSON.stringify(out.t26.pick1Median)} final=${JSON.stringify(out.t26.finalMedian)}`);
      check('T26 stages: stage-0 render differs from final and names the stage',
        out.t26.stageRendersDiffer === true && /stage: pyramid level 1/.test(out.t26.stageInfo ?? ''),
        out.t26.stageInfo);
      check('T26 stages: Warped tab warps by the stage grid (differs from final, names the stage)',
        out.t26.warpedStageDiffers === true && /stage: pyramid level 1/.test(out.t26.warpedStageInfo ?? ''),
        out.t26.warpedStageInfo);
      check('T26 stages: affine-seeded capture leads with corrected/pick chain (affine seed when fit passes), last = final',
        out.t26.seededLastIsFinal === true && out.t26.seededKinds.length >= 4
          && out.t26.seededKinds[out.t26.seededKinds.length - 1] === 'pick@0',
        JSON.stringify(out.t26.seededKinds));
      check('T26 stages: srLK + gnRefine record 3 iterations each, last = final float grid',
        JSON.stringify(out.t26.srStages) === JSON.stringify(['srLK1', 'srLK2', 'srLK3'])
          && JSON.stringify(out.t26.gnStages) === JSON.stringify(['gnRefine1', 'gnRefine2', 'gnRefine3'])
          && out.t26.srLastDelta < 1e-3 && out.t26.gnLastDelta < 1e-3,
        `sr=${JSON.stringify(out.t26.srStages)} gn=${JSON.stringify(out.t26.gnStages)} d=${out.t26.srLastDelta}/${out.t26.gnLastDelta}`);
      console.log('T26 details:', JSON.stringify(out.t26));
    }
    if (out.t27) {
      const medNear = (m, x, y) => Math.abs(m[0] - x) <= 0.6 && Math.abs(m[1] - y) <= 0.6;
      check('T27 temporalPrior: chain frames land on true shifts (2,1) and (4,2) l0 px',
        medNear(out.t27.frame2Median, 2, 1) && medNear(out.t27.frame3Median, 4, 2),
        `f2=${JSON.stringify(out.t27.frame2Median)} f3=${JSON.stringify(out.t27.frame3Median)}`);
      check('T27 temporalPrior: stages carry temporal picks + LK iters, last = final grid',
        out.t27.stageKinds.some((k) => k.startsWith('temporalPick')) && out.t27.lastDelta < 1e-3,
        `${JSON.stringify(out.t27.stageKinds)} d=${out.t27.lastDelta}`);
      check('T27 temporalPrior: LK off and weight 0 still land on (4,2) (no degradation)',
        medNear(out.t27.noLKFrame3Median, 4, 2) && medNear(out.t27.w0Frame3Median, 4, 2),
        `noLK=${JSON.stringify(out.t27.noLKFrame3Median)} w0=${JSON.stringify(out.t27.w0Frame3Median)}`);
      check('T27 temporalPrior + affineFirst (innovation form): frames land on true shifts (2,1) and (4,2) l0 px',
        medNear(out.t27.affineFrame2Median, 2, 1) && medNear(out.t27.affineFrame3Median, 4, 2),
        `affineF2=${JSON.stringify(out.t27.affineFrame2Median)} affineF3=${JSON.stringify(out.t27.affineFrame3Median)}`);
      check('T27 temporalPrior smoothness1 (in-search spatial prior + ICM split): frames land on true shifts',
        medNear(out.t27.smoothFrame2Median, 2, 1) && medNear(out.t27.smoothFrame3Median, 4, 2),
        `smoothF2=${JSON.stringify(out.t27.smoothFrame2Median)} smoothF3=${JSON.stringify(out.t27.smoothFrame3Median)}`);
      console.log('T27 details:', JSON.stringify(out.t27));
    }
    if (out.t28) {
      const errC = (f) => Math.max(Math.abs(f[0] - 2), Math.abs(f[1] - 1));
      const countTruth = (arr) => { let n = 0; for (let i = 0; i < arr.length; i += 2) if (arr[i] === 2 && arr[i + 1] === 1) n++; return n; };
      const truthOff = countTruth(out.t28.flatOffGrid), truthOn = countTruth(out.t28.flatOnGrid);
      check('T28 ICM: flat block corrected (truth-tile count rises sharply)',
        truthOn >= truthOff + 8,
        `truth tiles off=${truthOff} on=${truthOn} center off=${JSON.stringify(out.t28.flatOffCenter)} on=${JSON.stringify(out.t28.flatOnCenter)}`);
      check('T28 ICM: textured tile keeps own flow (smooth on/off)',
        errC(out.t28.flatOnTex) <= 1.5 && errC(out.t28.flatOffTex) <= 1.5,
        `off=${JSON.stringify(out.t28.flatOffTex)} on=${JSON.stringify(out.t28.flatOnTex)}`);
      const jumpU = out.t28.twoUngatedR[0] - out.t28.twoUngatedL[0];
      const jumpG = out.t28.twoGatedR[0] - out.t28.twoGatedL[0];
      check('T28 ICM: edge gate does not degrade two-motion step (left flow preserved)',
        Math.abs(jumpG) >= Math.abs(jumpU) && Math.abs(out.t28.twoGatedL2[0] - 2) <= 1.5,
        `ungated jump=${jumpU.toFixed(2)} gated jump=${jumpG.toFixed(2)} gatedL2=${JSON.stringify(out.t28.twoGatedL2)} L=${JSON.stringify(out.t28.twoGatedL)} R=${JSON.stringify(out.t28.twoGatedR)}`);
      console.log('T28 details:', JSON.stringify(out.t28));
    }
    if (out.t23) {
      check('T23 robustness blend (scalar): GPU matches CPU blend bit-exactly',
        out.t23.scalarMaxDelta < 1e-6, `maxDelta=${out.t23.scalarMaxDelta}`);
      check('T23 robustness blend (scalar window): only the window changes',
        out.t23.windowOk === true);
      check('T23 robustness blend (vec4): xyz blended, w preserved',
        out.t23.vec4MaxDelta < 1e-6 && out.t23.vec4PreservesW === true,
        `maxDelta=${out.t23.vec4MaxDelta} wPreserved=${out.t23.vec4PreservesW}`);
      check('T23 robustness mismatch transform: reproduces blended weight under the ramp',
        out.t23.mismatchMaxDelta < 1e-6, `maxDelta=${out.t23.mismatchMaxDelta}`);
      check('T23 merge override (weighted-average, trust none): exclude -> ref-only center',
        out.t23.waExcludeCenter < 350 && out.t23.waBaseCenter > 450,
        `base=${out.t23.waBaseCenter} exclude=${out.t23.waExcludeCenter}`);
      check('T23 merge override (spatial): include forces differing comp into the average',
        out.t23.spIncludeCenter > out.t23.spBaseCenter + 150 && out.t23.spBaseCenter < 350,
        `base=${out.t23.spBaseCenter} include=${out.t23.spIncludeCenter}`);
      console.log('T23 details:', JSON.stringify(out.t23));
    }
    if (out.t24) {
      check('T24 identical frames: align variation ≈ 0', out.t24.alignBasic.identical < 0.5,
        `align=${out.t24.alignBasic.identical?.toFixed(3)}`);
      check('T24 rigidly shifted pair: align variation ≈ 0 despite the shift', out.t24.alignBasic.shifted < 0.5,
        `align=${out.t24.alignBasic.shifted?.toFixed(3)}`);
      check('T24 unrelated frame: two populations cover only a minority',
        out.t24.alignBasic.unrelatedCoverage < 0.7 && out.t24.alignBasic.shiftedCoverage >= 0.7,
        `unrelatedCov=${out.t24.alignBasic.unrelatedCoverage?.toFixed(3)} shiftedCov=${out.t24.alignBasic.shiftedCoverage?.toFixed(3)}`);
      check('T24 half-texel rigid pair links under the gate (tile flips are noise, not scatter)',
        out.t24.pair13Align <= 2.0 && out.t24.pair13Coverage >= 0.7 && out.t24.pair13Align > out.t24.pair14Align,
        `pair13=${out.t24.pair13Align?.toFixed(3)} (cov ${out.t24.pair13Coverage?.toFixed(2)}) pair14=${out.t24.pair14Align?.toFixed(3)}`);
      check('T24 a non-matching frame in the middle is bridged, not a run break',
        out.t24.runs.length === 1 && out.t24.runs[0].indices.length === 5
        && out.t24.runs[0].excluded.join(',') === '2' && out.t24.runs[0].meanAlign <= 2.0,
        JSON.stringify(out.t24.runs));
      check('T24 capture-time gap splits a pair', out.t24.timeSplitRuns === 0,
        `runs=${out.t24.timeSplitRuns}`);
      check('T24 preview-shaped frames: shifted links, unrelated does not',
        out.t24.previewAlign < 0.5 && out.t24.previewOtherCoverage < 0.7,
        `preview=${out.t24.previewAlign?.toFixed(3)} unrelatedCov=${out.t24.previewOtherCoverage?.toFixed(3)}`);
      check('T24 align scenarios: rotated/blurred/subject/tracking link via two-population coverage, unrelated does not',
        out.t24.align.rotated.coverage >= 0.7 && out.t24.align.blurred.coverage >= 0.7
        && out.t24.align.subject.coverage >= 0.7 && out.t24.align.tracking.coverage >= 0.7
        && out.t24.align.unrelated.coverage < 0.7,
        `rotated=${out.t24.align.rotated.coverage?.toFixed(2)} blurred=${out.t24.align.blurred.coverage?.toFixed(2)} subject=${out.t24.align.subject.coverage?.toFixed(2)} tracking=${out.t24.align.tracking.coverage?.toFixed(2)} (pop1 ${out.t24.align.tracking.inlierFraction?.toFixed(2)}) unrelatedCov=${out.t24.align.unrelated.coverage?.toFixed(3)}`);
      console.log('T24 details:', JSON.stringify(out.t24));
    }
    if (out.t25) {
      check('T25 slimsamEmb grids: (16,8) sensor shift locks at median (8,4) level-0 px',
        Math.abs(out.t25.median[0] - 8) <= 0.6 && Math.abs(out.t25.median[1] - 4) <= 0.6,
        `median=${JSON.stringify(out.t25.median)} dims=${out.t25.dims}`);
      check('T25 slimsamEmb inspection: provider fields engage (session.slimSamEmb) and lock the shift',
        out.t25.sessionSlim === true
        && Math.abs(out.t25.sessionMedian[0] - 8) <= 0.6 && Math.abs(out.t25.sessionMedian[1] - 4) <= 0.6,
        `slim=${out.t25.sessionSlim} median=${JSON.stringify(out.t25.sessionMedian)}`);
      console.log('T25 details:', JSON.stringify(out.t25));
    }
  }
} catch (err) {
  console.log('FAIL  smoke test crashed —', String(err?.stack || err).slice(0, 1200));
  failures++;
} finally {
  await browser.close();
  server.close();
}
console.log(failures === 0 ? '\nSMOKE TEST PASSED' : `\n${failures} CHECK(S) FAILED`);
process.exit(failures === 0 ? 0 : 1);
