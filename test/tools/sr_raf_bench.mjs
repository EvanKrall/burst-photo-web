// Real-RAF end-to-end check for the Wronski super-resolution merge on Fujifilm
// X-Trans bursts — decode (flashraw worker pool, same as the app), optional
// crop, alignMergeSuperres, linear-DNG write (the app's payload path) and a
// developed PNG preview (the app's flashraw develop chain) for eyeballing.
//
// Usage:
//   node test/tools/sr_raf_bench.mjs --dir '~/Downloads/Fuji RAWs/ISO500' \
//     --first 3940 --count 4 --crop 1536x1024 [--zoom 1|2|3] [--nr 13] \
//     [--out /tmp/sr-xtrans]
//
// Requires: Google Chrome at the default macOS path (override via CHROME_BIN),
// headed (headless hides navigator.gpu).

import { createServer } from 'node:http';
import { readFile, stat, mkdir, writeFile } from 'node:fs/promises';
import { createReadStream } from 'node:fs';
import { extname, join, normalize } from 'node:path';
import { homedir } from 'node:os';
import { fileURLToPath } from 'node:url';
import puppeteer from 'puppeteer-core';

const args = {};
for (let i = 2; i < process.argv.length; i++) {
  const m = process.argv[i].match(/^--([a-zA-Z]+)(?:=(.*))?$/);
  // a boolean flag is any token not followed by a non-flag value (e.g. --diag)
  if (m) args[m[1]] = m[2] ?? (process.argv[i + 1] && !process.argv[i + 1].startsWith('--') ? process.argv[++i] : true);
}
const dir = (args.dir || '~/Downloads/Fuji RAWs/ISO500').replace(/^~/, homedir());
const first = Number(args.first ?? 3940);
const count = Number(args.count ?? 4);
const zoom = Number(args.zoom ?? 1);
const nr = Number(args.nr ?? 13);
const crop = args.crop ? args.crop.split('x').map(Number) : [1536, 1024];
// optional crop ORIGIN (raw sensor px, default centers the crop) — e.g. the region
// with the merge artifact being investigated; cropBayerFrame snaps to the CFA phase
const cropOrigin = args.cropxy ? args.cropxy.split(',').map(Number) : null;
const outDir = args.out || '/tmp/sr-xtrans';

const names = Array.from({ length: count }, (_, i) => `DSCF${first + i}.RAF`);

const root = fileURLToPath(new URL('../..', import.meta.url));
const port = 8132;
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
      // stream an absolute-path RAW file (bench only; the app reads File objects)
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
    if (!res.headersSent) {
      res.writeHead(200, { 'Content-Type': MIME[extname(file)] || 'application/octet-stream' });
      res.end(data);
    }
  } catch (e) {
    if (!res.headersSent) res.writeHead(404);
    res.end(String(e));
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
  page.on('console', (m) => { const t = m.text(); if (!t.startsWith('    ')) console.log('  [page]', t); });
  page.on('pageerror', (e) => console.log('  [pageexception]', String(e).slice(0, 300)));
  await page.goto(`http://localhost:${port}/`, { waitUntil: 'load' });

  const out = await page.evaluate(async ({ names, zoom, nr, crop, cropOrigin, diag, machine }) => {
    const { initGPU, GPUContext } = await import('/src/gpu.js');
    const { WGSL } = await import('/src/kernels.js');
    const { alignMergeSuperres } = await import('/src/merge_superres.js');
    const { decodeRaw, cropBayerFrame, developPreview } = await import('/src/raw.js');
    const { writeDNG } = await import('/src/dng_writer.js');

    const { adapter, device } = await initGPU();
    const gpu = new GPUContext(device);
    gpu.setShaderModule(WGSL);
    const info = await gpu.module.getCompilationInfo();
    const errors = info.messages.filter((m) => m.type === 'error').map((m) => `${m.message} (L${m.lineNum})`);
    if (errors.length) return { stage: 'wgsl-compile', errors };

    // ---- decode the burst (flashraw worker pool, as the app does) -------
    const frames = [];
    for (const name of names) {
      const t0 = performance.now();
      const buf = await fetch(`/nef/${name}`).then((r) => r.arrayBuffer());
      const f = await decodeRaw(buf, name);
      frames.push(f);
      console.log(`    decoded ${name} ${f.width}x${f.height} mosaic=${f.mosaic} ` +
        `cfa[0..5]=${f.cfa.slice(0, 6).join('')} black[0]=${f.blackLevel[0]} white=${f.whiteLevel} ` +
        `in ${((performance.now() - t0) / 1000).toFixed(1)}s`);
    }
    const ref = frames[0];
    const M = ref.mosaic ?? 2;

    if (crop) {
      const W = ref.width, H = ref.height;
      const cw = Math.min(crop[0], W), ch = Math.min(crop[1], H);
      const rect = cropOrigin
        ? { x0: cropOrigin[0], y0: cropOrigin[1], x1: cropOrigin[0] + cw, y1: cropOrigin[1] + ch }
        : { x0: Math.round((W - cw) / 2), y0: Math.round((H - ch) / 2), x1: Math.round((W + cw) / 2), y1: Math.round((H + ch) / 2) };
      for (let i = 0; i < frames.length; i++) frames[i] = cropBayerFrame(frames[i], rect, { minSize: 64 }) ?? frames[i];
      console.log(`    cropped to ${frames[0].width}x${frames[0].height} at (${rect.x0},${rect.y0})`);
    }

    // per-channel mean black pedestal (the app's srBlack3, generalized)
    const sum = [0, 0, 0], cnt = [0, 0, 0];
    for (let i = 0; i < ref.cfa.length; i++) { const c = Math.min(2, Math.max(0, ref.cfa[i] | 0)); sum[c] += ref.blackLevel[i]; cnt[c] += 1; }
    const black3 = sum.map((s, c) => s / Math.max(1, cnt[c]));

    const t0 = performance.now();
    const res = await alignMergeSuperres(gpu, frames, {
      tileSize: 16, searchDistance: 32, zoom, noiseReduction: nr,
      debug: machine,
    }, (p) => {
      if (p.timings) console.log(`    ${p.stage} ${p.frame}/${p.total} — ${p.timings.totalMs.toFixed(0)} ms`);
    });
    const wallMs = performance.now() - t0;

    let nonFinite = 0, minV = Infinity, maxV = -Infinity;
    for (const v of res.pixels) {
      if (!Number.isFinite(v)) nonFinite++;
      else { minV = Math.min(minV, v); maxV = Math.max(maxV, v); }
    }
    const med = (a) => { const s = a.slice().sort((p, q) => p - q); return s.length ? s[s.length >> 1] : 0; };
    const lkScale = M === 6 ? 3 : M;   // SR flows are LK-plane px (guideBlock sensor px)
    const flowSummary = res.flows.map((fl) => {
      const tx = [], ty = [];
      for (let k = 0; k < fl.texels.length; k += 2) { tx.push(fl.texels[k]); ty.push(fl.texels[k + 1]); }
      return { dx: med(tx) * lkScale, dy: med(ty) * lkScale };   // sensor px
    });

    // Independently measure each frame's content shift vs the reference (green-plane
    // SAD: coarse 48-px-texel search over ±384 sensor px, then 6-px-texel refinement)
    // — the same canary the LKR bench uses. Sign convention: measured (dx,dy) =
    // content offset of frame k vs ref; the SR merge samples the aligned frame at
    // scene + flow, so flow·M should track +measured.
    const gf = (f, pool) => {
      const gw = Math.floor(f.width / (M * pool)), gh = Math.floor(f.height / (M * pool));
      const acc = new Float64Array(gw * gh), n = new Float64Array(gw * gh);
      const fx = f.x0 ?? 0, fy = f.y0 ?? 0;
      for (let y = 0; y < f.height; y++) {
        const cy = ((y + fy) % M) * M;
        for (let x = 0; x < f.width; x++) {
          if (f.cfa[cy + ((x + fx) % M)] !== 1) continue;   // green sites only
          const gi = Math.floor(y / (M * pool)) * gw + Math.floor(x / (M * pool));
          acc[gi] += f.data[y * f.width + x]; n[gi]++;
        }
      }
      const g = new Float32Array(gw * gh);
      for (let i = 0; i < g.length; i++) g[i] = acc[i] / (n[i] || 1);
      return { g, gw, gh };
    };
    const meanSub = (p) => { let mu = 0; for (const v of p) mu += v; mu /= p.length; return p.map((v) => v - mu); };
    const sadAt = (A, aw, ah, B, bw, bh, dx, dy) => {
      const x0 = Math.max(0, -dx), x1 = Math.min(bw, aw - dx);
      const y0 = Math.max(0, -dy), y1 = Math.min(bh, ah - dy);
      if (x1 - x0 < bw * 0.5 || y1 - y0 < bh * 0.5) return Infinity;
      let s = 0;
      for (let y = y0; y < y1; y++) {
        const ao = y * aw + x0, bo = (y + dy) * bw + x0 + dx;
        for (let x = x0; x < x1; x++) s += Math.abs(A[ao + x] - B[bo + x]);
      }
      return s / ((x1 - x0) * (y1 - y0));
    };
    const measureShift = (frame) => {
      const r8 = gf(frames[0], 8), t8 = gf(frame, 8);
      const A8 = meanSub(r8.g), B8 = meanSub(t8.g);
      let coarse = [Infinity, 0, 0];
      for (let dy = -8; dy <= 8; dy++) for (let dx = -8; dx <= 8; dx++) {
        const s = sadAt(A8, r8.gw, r8.gh, B8, t8.gw, t8.gh, dx, dy);
        if (s < coarse[0]) coarse = [s, dx, dy];
      }
      const r1 = gf(frames[0], 1), t1 = gf(frame, 1);
      const A1 = meanSub(r1.g), B1 = meanSub(t1.g);
      let fine = [Infinity, 0, 0];
      for (let dy = coarse[2] * 8 - 10; dy <= coarse[2] * 8 + 10; dy++)
        for (let dx = coarse[1] * 8 - 10; dx <= coarse[1] * 8 + 10; dx++) {
          const s = sadAt(A1, r1.gw, r1.gh, B1, t1.gw, t1.gh, dx, dy);
          if (s < fine[0]) fine = [s, dx, dy];
        }
      return { x: fine[1] * M, y: fine[2] * M, coarse: coarse.slice(1) };   // texel = M sensor px
    };
    const truths = [];
    for (let k = 1; k < frames.length; k++) truths.push(measureShift(frames[k]));

    // chunked base64 (String.fromCharCode(...big) blows the call stack) — must
    // live INSIDE the evaluate callback: it runs in the page, not this module
    const u8ToB64 = (u8) => {
      let s = '';
      const CH = 0x8000;
      for (let i = 0; i < u8.length; i += CH) {
        s += String.fromCharCode.apply(null, u8.subarray(i, i + CH));
      }
      return btoa(s);
    };

    // linear DNG exactly like the app's payload path
    const dng = await writeDNG(res.pixels, {
      width: res.width, height: res.height,
      blackLevel: black3, linear: true, whiteLevel: ref.whiteLevel,
      cfa: ref.cfa, colorMatrix: ref.colorMatrix,
      whiteBalance: ref.whiteBalance, whiteBalanceApplied: ref.whiteBalanceApplied,
      orientation: ref.orientation, make: ref.make, model: ref.model,
      exif: {},
    });

    // developed preview through the app's flashraw chain (linear → no demosaic needed;
    // developPreview for DNG BYTES — developBayer would re-encode the bytes as if
    // they were a frame record and build a garbage/0-length temp DNG)
    const prev = await developPreview(dng, { demosaic: 'auto' });
    const cnv = document.createElement('canvas');
    cnv.width = prev.width; cnv.height = prev.height;
    const ctx = cnv.getContext('2d');
    const imgData = ctx.createImageData(prev.width, prev.height);
    imgData.data.set(prev.rgba.subarray(0, prev.width * prev.height * 4));
    ctx.putImageData(imgData, 0, 0);
    const png = cnv.toDataURL('image/png').split(',')[1];

    // per-frame merge diagnostics (payload.srDiagnostics — the inspector's
    // Contribution / Weights / Σ Weights views) as PNGs for eyeballing: which frame
    // contributed what where, and per-channel weight imbalance (the RGB-stripe/dot
    // signal). Slots are merge order (slot 0 = reference).
    let diagPngs = null;
    if (res.srDiagnostics && diag) {
      const { srDiagRGBBitmap } = await import('/src/viz.js');
      const dg = res.srDiagnostics;
      const toPng = (plane, white) => {
        const bmp = srDiagRGBBitmap(plane, dg.w, dg.h, white);
        const c2 = document.createElement('canvas');
        c2.width = dg.w; c2.height = dg.h;
        c2.getContext('2d').putImageData(new ImageData(bmp.rgba, dg.w, dg.h), 0, 0);
        return c2.toDataURL('image/png').split(',')[1];
      };
      diagPngs = { w: dg.w, h: dg.h, D: dg.D, white: dg.white, images: [] };
      dg.frames.forEach((fr, slot) => {
        diagPngs.images.push({ name: `slot${String(slot).padStart(2, '0')}_contribution.png`, b64: toPng(fr.num, dg.white.contribution) });
        diagPngs.images.push({ name: `slot${String(slot).padStart(2, '0')}_weights.png`, b64: toPng(fr.den, dg.white.weights) });
      });
      diagPngs.images.push({ name: 'sumweights.png', b64: toPng(dg.totalDen, dg.white.sumWeights) });
    }

    // --machine: dump the guide-grid machinery behind the weights — the retained
    // per-frame flow grids (JSON + hue PNG at 8 canvas px per node) and the Ω
    // kernel field (per guide texel: kernel σ₁/σ₂ in raw px + orientation). Small
    // causes → large footprints live HERE, not in per-pixel stretching.
    let machineDump = null;
    if (machine) {
      const bmpToPng = (bmp) => {
        const c2 = document.createElement('canvas');
        c2.width = bmp.width; c2.height = bmp.height;
        c2.getContext('2d').putImageData(new ImageData(bmp.rgba, bmp.width, bmp.height), 0, 0);
        return c2.toDataURL('image/png').split(',')[1];
      };
      const machineImages = [];
      const flowJson = [];
      const dg = res.srDiagnostics;
      if (dg?.flows?.length) {
        const { srFlowBitmap, srFlowWhite } = await import('/src/viz.js');
        const white = srFlowWhite(dg.flows);
        dg.flows.forEach((fl, k) => {
          machineImages.push({
            name: `slot${String(k + 1).padStart(2, '0')}_flow.png`,
            b64: bmpToPng(srFlowBitmap(fl, {
              frameW: frames[0].width, frameH: frames[0].height, zoom: res.zoom,
              padX: res.debug.padX, padY: res.debug.padY,
              tileSensor: res.debug.tileSize, downscale: frames[0].mosaic === 6 ? 3 : (frames[0].mosaic ?? 2), // SR flows are LK-plane px
              outFullW: res.width, outFullH: res.height,
            }, fl.w * 12, fl.h * 12, { white })),
          });
          flowJson.push({ slot: k + 1, w: fl.w, h: fl.h, texels: Array.from(fl.texels) });
        });
      }
      let omegaDump = null;
      if (res.debug?.omega) {
        const dbg = res.debug;
        const om = dbg.omega;
        const n = dbg.guideW * dbg.guideH;
        const lam1 = new Float32Array(n), lam2 = new Float32Array(n), hue = new Float32Array(n);
        for (let i = 0; i < n; i++) {
          const xx = om[i * 4], yy = om[i * 4 + 1], xy = om[i * 4 + 2];
          const tr = xx + yy, disc = Math.sqrt(Math.max(tr * tr / 4 - (xx * yy - xy * xy), 0));
          lam1[i] = Math.sqrt(Math.max(tr / 2 + disc, 0));    // kernel σ along the major axis (raw px)
          lam2[i] = Math.sqrt(Math.max(tr / 2 - disc, 0));
          hue[i] = (Math.atan2(2 * xy, xx - yy) + Math.PI) / (2 * Math.PI);
        }
        const pct = (a, p) => { const s = a.slice().sort((x, y) => x - y); return s[Math.min(s.length - 1, Math.floor(s.length * p))] || 0; };
        const w1 = Math.max(pct(lam1, 0.995), 1e-6), w2 = Math.max(pct(lam2, 0.995), 1e-6);
        const gray = (lam, w) => {
          const rgba = new Uint8ClampedArray(n * 4);
          for (let i = 0; i < n; i++) { const g = 255 * Math.min(lam[i] / w, 1); rgba[i * 4] = g; rgba[i * 4 + 1] = g; rgba[i * 4 + 2] = g; rgba[i * 4 + 3] = 255; }
          return { rgba, width: dbg.guideW, height: dbg.guideH };
        };
        const orient = () => {
          const rgba = new Uint8ClampedArray(n * 4);
          for (let i = 0; i < n; i++) {
            const h = hue[i] * 6, k = Math.floor(h) % 6, f = h - Math.floor(h);
            const seg = [[1, f, 0], [1 - f, 1, 0], [0, 1, f], [0, 1 - f, 1], [f, 0, 1], [1, 0, 1 - f]][k];
            rgba[i * 4] = 255 * seg[0]; rgba[i * 4 + 1] = 255 * seg[1]; rgba[i * 4 + 2] = 255 * seg[2]; rgba[i * 4 + 3] = 255;
          }
          return { rgba, width: dbg.guideW, height: dbg.guideH };
        };
        machineImages.push(
          { name: 'omega_sigma1.png', b64: bmpToPng(gray(lam1, w1)) },
          { name: 'omega_sigma2.png', b64: bmpToPng(gray(lam2, w2)) },
          { name: 'omega_orientation.png', b64: bmpToPng(orient()) },
        );
        omegaDump = {
          guideW: dbg.guideW, guideH: dbg.guideH,
          sigma1: { median: +pct(lam1, 0.5).toFixed(3), p995: +w1.toFixed(3), max: +pct(lam1, 1).toFixed(3) },
          sigma2: { median: +pct(lam2, 0.5).toFixed(3), p995: +w2.toFixed(3), max: +pct(lam2, 1).toFixed(3) },
        };
      }
      machineDump = { flows: flowJson, omega: omegaDump, images: machineImages };
    }

    return {
      stage: 'done',
      adapter: `${adapter.info?.vendor || '?'} ${adapter.info?.architecture || ''}`,
      mosaic: M, dims: `${frames[0].width}x${frames[0].height}`,
      outDims: `${res.width}x${res.height}`, zoom: res.zoom,
      noise: res.noise, kernelParams: res.kernelParams, wallMs: Math.round(wallMs),
      nonFinite, minV: +minV.toFixed(1), maxV: +maxV.toFixed(1),
      flowSummary, truths, black3,
      dngMB: +(dng.length / 1e6).toFixed(1),
      dngB64: u8ToB64(new Uint8Array(dng)),
      png,
      diagPngs,
      machineDump,
    };
  }, { names, zoom, nr, crop, cropOrigin, diag: !!args.diag, machine: !!args.machine });

  if (out.stage === 'wgsl-compile') {
    console.log('WGSL COMPILE ERRORS:');
    for (const e of out.errors) console.log('  ' + e);
    failures++;
  } else {
    check(`decoded ${names.length} X-Trans frames (mosaic ${out.mosaic})`, out.mosaic === 6);
    check('merge produced finite output', out.nonFinite === 0,
      `range ${out.minV}..${out.maxV}, dims ${out.outDims} (zoom ${out.zoom}), wall ${(out.wallMs / 1000).toFixed(1)}s`);
    // Tolerance ±15 sensor px: the SR flow summary is the MEDIAN over per-tile
    // LK-refined texels while the measured shift is one global green-plane SAD
    // (quantized to 6-px texels) — on a handheld burst with non-rigid motion
    // those estimators legitimately disagree by ~1-2 level-0 px. The canary's
    // job is catching order-of-magnitude errors (wrong seed/pitch/units), which
    // land hundreds of px off.
    const flowOK = out.truths?.length === out.flowSummary?.length &&
      out.truths.every((t, i) => Math.abs(out.flowSummary[i].dx - t.x) < 15 && Math.abs(out.flowSummary[i].dy - t.y) < 15);
    check('LK-refined flow tracks the independently measured inter-frame shifts (±15 sensor px — handheld burst, median-vs-global estimators)',
      flowOK,
      out.flowSummary?.map((f, i) => `flow (${f.dx.toFixed(1)},${f.dy.toFixed(1)}) vs measured (${out.truths[i]?.x},${out.truths[i]?.y})`).join(' '));
    check('linear DNG written', out.dngMB > 0, `${out.dngMB} MB`);
    await mkdir(outDir, { recursive: true });
    const bytes = Buffer.from(out.dngB64, 'base64');
    const dngPath = join(outDir, `sr_xtrans_${zoom}x.dng`);
    await writeFile(dngPath, bytes);
    console.log(`DNG → ${dngPath}`);
    if (out.png) {
      const pngPath = join(outDir, `sr_xtrans_${zoom}x_preview.png`);
      await writeFile(pngPath, Buffer.from(out.png, 'base64'));
      console.log(`preview → ${pngPath}`);
    }
    if (out.diagPngs) {
      console.log(`diagnostics: ${out.diagPngs.w}×${out.diagPngs.h} planes (÷${out.diagPngs.D}), whites ${JSON.stringify(out.diagPngs.white)}`);
      for (const img of out.diagPngs.images) {
        await writeFile(join(outDir, img.name), Buffer.from(img.b64, 'base64'));
      }
      console.log(`${out.diagPngs.images.length} diagnostic PNGs → ${outDir}`);
    }
    console.log('noise:', JSON.stringify(out.noise));
    console.log('kernelParams:', JSON.stringify(out.kernelParams));
    console.log('black3:', JSON.stringify(out.black3));
    console.log('flows (sensor px):', out.flowSummary.map((f) => `(${f.dx.toFixed(2)},${f.dy.toFixed(2)})`).join(' '));
    console.log('measured shifts (sensor px):', out.truths.map((t) => `(${t.x},${t.y})`).join(' '));
    if (out.machineDump) {
      for (const img of out.machineDump.images) {
        await writeFile(join(outDir, img.name), Buffer.from(img.b64, 'base64'));
      }
      const { images, ...machineJson } = out.machineDump;
      await writeFile(join(outDir, 'machine.json'), JSON.stringify(machineJson));
      console.log(`machine dump: ${images.length} PNGs + machine.json → ${outDir}`);
      if (machineJson.omega) {
        console.log('Ω kernel σ (raw px):', JSON.stringify(machineJson.omega));
      }
      for (const fl of machineJson.flows ?? []) {
        const dxs = [], dys = [];
        for (let k = 0; k < fl.texels.length; k += 2) { dxs.push(fl.texels[k]); dys.push(fl.texels[k + 1]); }
        const rng = (a) => `[${Math.min(...a).toFixed(2)} .. ${Math.max(...a).toFixed(2)}]`;
        console.log(`  flow slot${String(fl.slot).padStart(2, '0')} (${fl.w}×${fl.h} nodes, l0-px): dx ${rng(dxs)} dy ${rng(dys)}`);
      }
    }
  }
} finally {
  await browser.close();
  server.close();
}
console.log(failures === 0 ? '\nSR RAF BENCH PASSED' : `\n${failures} CHECK(S) FAILED`);
process.exit(failures === 0 ? 0 : 1);