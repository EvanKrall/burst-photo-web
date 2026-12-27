// Browser check of the Mesh warp panel: loads a synthetic 3-frame burst
// (reference + a locally displaced subject block + a plain frame identical
// to the reference, whose own algorithmic shift is ~0 everywhere — it proves
// pins seed/change per frame) through the real UI,
// draws a warp-local mask with the panel's Box tool (subject selection
// must stay untouched), drags a control pin in the Warped view (grid
// changes inside the mask, unchanged far outside it), then creates a
// second warp, drags there too, and deletes it (grid restores).
// Run: node test/mesh_warp_e2e.mjs   (standalone, like test/lkr.gpu.mjs)

import { createServer } from 'node:http';
import { readFile, writeFile, mkdtemp } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { extname, join, normalize } from 'node:path';
import { fileURLToPath } from 'node:url';
import { launchTestBrowser } from './browser.mjs';
import { writeDNG } from '../src/dng_writer.js';

const root = fileURLToPath(new URL('..', import.meta.url));
const port = 8131;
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
    res.writeHead(200, { 'Content-Type': MIME[extname(file)] || 'application/octet-stream' });
    res.end(data);
  } catch {
    res.writeHead(404);
    res.end();
  }
}).listen(port);
await new Promise((r) => server.on('listening', r));

let failures = 0;
const check = (label, ok, detail = '') => {
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${label}${detail ? ` — ${detail}` : ''}`);
  if (!ok) failures++;
};

// Synthetic burst (same generator as test/e2e.inspector.mjs): reference +
// a frame whose central subject block is displaced by (16, 12) sensor px.
const W = 256, H = 256, BLACK = [200, 204, 200, 206], WHITE = 4000;
const texture = (x, y) => {
  const detail = (Math.sin(x * 127.1 + y * 311.7) * 43758.5453) % 1;
  return Math.min(WHITE - 260, Math.round(80 + 3.0 * x + 2.0 * y + 10 * Math.sin(x * 0.35) * Math.cos(y * 0.3) + 150 * detail));
};
const mkPixels = (dx = 0, dy = 0) => {
  const pixels = new Uint16Array(W * H);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const cell = (y % 2) * 2 + (x % 2);
      const xs = Math.min(Math.max(x - dx, 0), W - 1), ys = Math.min(Math.max(y - dy, 0), H - 1);
      pixels[y * W + x] = BLACK[cell] + texture(xs, ys);
    }
  }
  return pixels;
};
const mkSubject = () => {
  const pixels = mkPixels();
  for (let y = 64; y < 192; y++) {
    for (let x = 64; x < 192; x++) {
      const cell = (y % 2) * 2 + (x % 2);
      pixels[y * W + x] = BLACK[cell] + texture(x - 16, y - 12);
    }
  }
  return pixels;
};
const dngOptions = {
  width: W, height: H, blackLevel: BLACK, whiteLevel: WHITE, cfa: [0, 1, 1, 2],
  colorMatrix: [0.9505, 0, -0.0006, 0.3181, 0.7288, 0.0248, 0.0447, -0.0178, 0.9622],
  orientation: 1, make: 'TestCam', model: 'PoC-1', whiteBalance: [2.1, 1, 1.9, 1],
  exif: { exposureTime: 0.032, iso: 25, fNumber: 4, focalLength: 50, captureTime: '2024-06-01T12:00:00Z' },
};
const files = {
  'a_ref.dng': Buffer.from(await writeDNG(mkPixels(), dngOptions, { thumbnail: null })).toString('base64'),
  'd_subject.dng': Buffer.from(await writeDNG(mkSubject(), dngOptions, { thumbnail: null })).toString('base64'),
  // Plain comparison frame (identical pixels to the reference): its own
  // algorithmic alignment is ~0, unlike the subject frame's displaced block.
  'z_plain.dng': Buffer.from(await writeDNG(mkPixels(), dngOptions, { thumbnail: null })).toString('base64'),
};

const browser = await launchTestBrowser({ windowSize: [1280, 900] });
const pageErrors = [];
try {
  const page = await browser.newPage();
  page.on('pageerror', (e) => pageErrors.push(String(e).slice(0, 300)));
  await page.setViewport({ width: 1280, height: 900 });
  await page.goto(`http://localhost:${port}/`, { waitUntil: 'load' });
  await page.evaluate(() => {
    localStorage.setItem('burst-photo-web-settings-v1', JSON.stringify({ inspectFirst: true }));
    localStorage.removeItem('bpw.meshPanelOpen');
  });
  await page.goto(`http://localhost:${port}/`, { waitUntil: 'load' });
  await page.evaluate((filesB64) => {
    document.getElementById('autoDownload').checked = false;
    const toBytes = (b64) => Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
    const dt = new DataTransfer();
    for (const [name, b64] of Object.entries(filesB64)) {
      dt.items.add(new File([toBytes(b64)], name, { type: 'image/x-adobe-dng' }));
    }
    const input = document.getElementById('fileInput');
    input.files = dt.files;
    input.dispatchEvent(new Event('change', { bubbles: true }));
  }, files);
  await page.waitForSelector('#inspectorPane:not([hidden])', { timeout: 120000 });
  await page.waitForFunction(() => window.__inspector?.session?.calibrated === true, { timeout: 120000 });

  const dragFrac = async (u0, v0, u1, v1) => {
    const geom = await page.evaluate(([a, b, c, d]) => {
      const insp = window.__inspector;
      const box = insp.el.overlay.getBoundingClientRect();
      const rect = insp.fittedRect();
      const at = (u, v) => ({ x: box.x + rect.x + u * rect.w, y: box.y + rect.y + v * rect.h });
      return { from: at(a, b), to: at(c, d) };
    }, [u0, v0, u1, v1]);
    await page.mouse.move(geom.from.x, geom.from.y);
    await page.mouse.down();
    await page.mouse.move(geom.to.x, geom.to.y, { steps: 8 });
    await page.mouse.up();
  };

  // Select the comparison frame, set a SUBJECT box (must survive mesh-mask
  // editing untouched), Warped tab, open the mesh panel (Warp 1 created).
  const setup = await page.evaluate(() => {
    const insp = window.__inspector;
    const comp = insp.session.comparisonFrames()[0];
    insp.rowClicked(comp.idx, false, false);
    insp.setRoi({ x0: 0.2, y0: 0.2, x1: 0.8, y1: 0.8 });
    insp.setMode('warped');
    insp.setMeshPanelOpen(true);
    return {
      compIdx: comp.idx,
      otherIdx: insp.session.comparisonFrames().find((f) => f.idx !== comp.idx)?.idx ?? -1,
      meshOpen: insp.state.meshPanelOpen,
      mode: insp.state.mode,
      nWarps: insp.meshWarps.length,
      texels: Array.from(insp.session.frame(comp.idx).texels),
      subjectRoi: { ...insp.state.roi },
    };
  });
  check('setup: comparison frame, mesh panel open with NO warp by default',
    setup.meshOpen && setup.mode === 'warped' && setup.nWarps === 0, JSON.stringify(setup));
  // First explicit pin click auto-creates the warp (no New press needed):
  // drag a throwaway pin, verify warp+pin exist, then clear back to clean.
  await dragFrac(0.45, 0.45, 0.48, 0.47);
  await page.waitForFunction(
    (idx) => {
      const insp = window.__inspector;
      const warp = insp._activeMeshWarp();
      return insp.meshWarps.length === 1
        && (warp?.points?.length ?? 0) === 1;
    },
    { timeout: 60000 }, setup.compIdx);
  check('first pin click auto-creates Warp 1 and places the pin', true);
  await page.evaluate(() => window.__inspector.clearMeshWarp());
  await page.waitForFunction(
    (idx) => (window.__inspector._activeMeshWarp()?.points?.length ?? 0) === 0,
    { timeout: 60000 }, setup.compIdx);
  await page.waitForFunction(
    () => window.__inspector._renderedMode === 'warped' && !window.__inspector.renderBusy,
    { timeout: 60000 });

  // Draw the warp-local mask with the panel Box tool, then verify the
  // subject selection did not move.
  await page.evaluate(() => window.__inspector.setMeshTool('box'));
  await dragFrac(0.35, 0.35, 0.65, 0.65);
  await page.waitForFunction(
    () => window.__inspector._activeMeshWarp()?.mask?.kind === 'box',
    { timeout: 60000 });
  const maskState = await page.evaluate(() => {
    const insp = window.__inspector;
    return {
      warpMask: insp._activeMeshWarp()?.mask,
      subjectRoi: insp.state.roi,
      subjectSource: insp.state.subjectSource,
    };
  });
  check('box tool set the warp mask, subject selection untouched',
    maskState.warpMask?.kind === 'box'
      && Math.abs(maskState.subjectRoi.x0 - 0.2) < 1e-9 && Math.abs(maskState.subjectRoi.x1 - 0.8) < 1e-9,
    JSON.stringify(maskState));

  // Pins tool: drag a pin at (0.50, 0.50) -> (0.53, 0.48).
  await page.evaluate(() => window.__inspector.setMeshTool('pins'));
  await dragFrac(0.5, 0.5, 0.53, 0.48);
  await page.waitForFunction(
    (idx) => {
      const warp = window.__inspector._activeMeshWarp();
      return (warp?.points?.length ?? 0) === 1
        && window.__inspector.session.frameData.has(idx);
    },
    { timeout: 60000 }, setup.compIdx);
  const afterDrag = await page.evaluate((idx) => {
    const insp = window.__inspector;
    const warp = insp._activeMeshWarp();
    const pins = warp?.points ?? [];
    const f = insp.session.frame(idx);
    return {
      pins: pins.map((p) => { const t = insp._meshPinTarget(p, idx); return { u: +p.u.toFixed(3), v: +p.v.toFixed(3), dx: +t.dx.toFixed(1), dy: +t.dy.toFixed(1) }; }),
      texels: Array.from(f.texels),
      isFloat: f.texels instanceof Float32Array,
    };
  }, setup.compIdx);
  check('drag created one pin with a real absolute target',
    afterDrag.pins.length === 1 && Math.hypot(afterDrag.pins[0].dx, afterDrag.pins[0].dy) > 2
      && afterDrag.isFloat,
    JSON.stringify(afterDrag.pins));
  const base = setup.texels, now = afterDrag.texels;
  let changed = 0, maxMove = 0;
  for (let i = 0; i < base.length; i += 2) {
    if (Math.abs(now[i] - base[i]) > 1e-4 || Math.abs(now[i + 1] - base[i + 1]) > 1e-4) changed++;
    maxMove = Math.max(maxMove, Math.hypot(now[i] - base[i], now[i + 1] - base[i + 1]));
  }
  check('grid changed inside the warp mask', changed > 0, `changedTiles=${changed}`);
  // The 2-tile feather legitimately bleeds a little onto the corner tile of
  // this coarse 7x7 grid; it must stay tiny next to the largest in-mask move.
  const cornerMove = Math.hypot(now[0] - base[0], now[1] - base[1]);
  check('corner tile ~untouched vs large in-mask move',
    cornerMove < 0.5 && maxMove > 5 * cornerMove && maxMove > 1,
    `corner=${cornerMove.toFixed(3)} max=${maxMove.toFixed(2)}`);

  // Clear pins restores the original grid exactly (warp + mask stay).
  await page.evaluate(() => window.__inspector.clearMeshWarp());
  await page.waitForFunction(
    (idx) => {
      const warp = window.__inspector._activeMeshWarp();
      return (warp?.points?.length ?? 0) === 0
        && window.__inspector.session.frame(idx).meshBaseTexels == null;
    },
    { timeout: 60000 }, setup.compIdx);
  const cleared = await page.evaluate((idx, baseTex) => {
    const cur = window.__inspector.session.frame(idx).texels;
    let same = cur.length === baseTex.length;
    for (let i = 0; i < cur.length && same; i++) same = cur[i] === baseTex[i];
    return same;
  }, setup.compIdx, base);
  check('Clear pins restores the original grid bit-for-bit', cleared);

  // Second warp (whole frame): drag a pin there, then delete the warp —
  // the grid must fall back to the base (Warp 1 has no pins left).
  await page.evaluate(() => document.getElementById('inspMeshNew').click());
  const twoWarps = await page.evaluate(() => ({
    n: window.__inspector.meshWarps.length,
    activePins: window.__inspector._activeMeshWarp()?.points?.length ?? -1,
  }));
  check('New creates Warp 2 and activates it', twoWarps.n === 2 && twoWarps.activePins === 0, JSON.stringify(twoWarps));
  await dragFrac(0.5, 0.5, 0.48, 0.52);
  await page.waitForFunction(
    (idx) => {
      const insp = window.__inspector;
      const warp = insp._activeMeshWarp();
      return (warp?.points?.length ?? 0) === 1 && insp.session.frameData.has(idx);
    },
    { timeout: 60000 }, setup.compIdx);
  const secondChanged = await page.evaluate((idx, baseTex) => {
    const cur = window.__inspector.session.frame(idx).texels;
    let diff = 0;
    for (let i = 0; i < cur.length; i += 2) if (Math.abs(cur[i] - baseTex[i]) > 1e-4) diff++;
    return diff;
  }, setup.compIdx, base);
  check('second warp drag changed the grid', secondChanged > 0, `diff=${secondChanged}`);
  await page.evaluate(() => document.getElementById('inspMeshDelete').click());
  await page.waitForFunction(
    (idx, baseTex) => {
      const cur = window.__inspector.session.frame(idx).texels;
      if (cur.length !== baseTex.length) return false;
      for (let i = 0; i < cur.length; i++) if (cur[i] !== baseTex[i]) return false;
      return window.__inspector.meshWarps.length === 1;
    },
    { timeout: 60000 }, setup.compIdx, base);
  check('deleting Warp 2 restores the base grid', true);

  // Shared SlimSAM tooling: hover preview + click applies to the active
  // warp's mask (subject selection untouched), same as Select/Refinement.
  const iconCount = await page.evaluate(() => document.querySelectorAll('#inspMeshTools svg').length);
  check('mesh tool selector uses the shared icon set', iconCount === 6, `icons=${iconCount}`);
  await page.evaluate(() => window.__inspector.setMeshTool('slimsam'));
  const centerPt = await page.evaluate(() => {
    const insp = window.__inspector;
    const box = insp.el.overlay.getBoundingClientRect();
    const rect = insp.fittedRect();
    return { x: box.x + rect.x + 0.5 * rect.w, y: box.y + rect.y + 0.5 * rect.h };
  });
  await page.mouse.move(centerPt.x, centerPt.y);
  await page.waitForFunction(() => window.__inspector._segPreviewSeg != null, { timeout: 30000 });
  await page.mouse.down();
  await page.mouse.up();
  await page.waitForFunction(
    () => window.__inspector._activeMeshWarp()?.mask?.kind === 'mask',
    { timeout: 60000 });
  const segState = await page.evaluate(() => ({
    maskKind: window.__inspector._activeMeshWarp()?.mask?.kind,
    subjectRoi: window.__inspector.state.roi,
  }));
  check('SlimSAM hover+click set the warp mask, subject untouched',
    segState.maskKind === 'mask' && Math.abs(segState.subjectRoi.x0 - 0.2) < 1e-9,
    JSON.stringify(segState));

  // Regression: painting on a reused seg must update the DISPLAYED tint
  // (the tint canvas is cached per seg object; without invalidation the
  // stroke visibly vanishes on release while the data underneath changes).
  const covBeforePaint = await page.evaluate(() => window.__inspector._activeMeshWarp()?.mask?.seg?.coverage ?? null);
  await page.evaluate(() => window.__inspector.setMeshTool('erase'));
  await dragFrac(0.5, 0.5, 0.65, 0.5);
  await page.waitForFunction(
    (prev) => (window.__inspector._activeMeshWarp()?.mask?.seg?.coverage ?? 1) < prev,
    { timeout: 60000 }, covBeforePaint);
  const tintCheck = await page.evaluate(() => {
    const insp = window.__inspector;
    const seg = insp._activeMeshWarp()?.mask?.seg;
    if (!seg) return { ok: false };
    const tint = insp._tintCanvasFor(seg);
    const ctx = tint.getContext('2d');
    const img = ctx.getImageData(0, 0, tint.width, tint.height).data;
    let tintPx = 0;
    for (let i = 3; i < img.length; i += 4) if (img[i] === 255) tintPx++;
    let dataPx = 0;
    const data = seg.mask ?? seg.data;
    for (let i = 0; i < data.length; i++) if (data[i]) dataPx++;
    return { ok: tintPx === dataPx, tintPx, dataPx };
  });
  check('erase stroke on SlimSAM mask updates the displayed tint',
    tintCheck.ok && covBeforePaint != null, JSON.stringify({ ...tintCheck, covBeforePaint }));

  // Regression: a seg mask must resolve to a nonzero alpha grid — a pin on
  // it must actually move the alignment grid (box masks always worked;
  // seg masks once resolved to all-zero coverage and silently no-opped).
  await page.evaluate(() => window.__inspector.setMeshTool('pins'));
  await dragFrac(0.5, 0.5, 0.53, 0.48);
  await page.waitForFunction(
    (idx) => {
      const warp = window.__inspector._activeMeshWarp();
      return (warp?.points?.length ?? 0) >= 1
        && window.__inspector.session.frameData.has(idx);
    },
    { timeout: 60000 }, setup.compIdx);
  const segPinChanged = await page.evaluate((idx, baseTex) => {
    const cur = window.__inspector.session.frame(idx).texels;
    let diff = 0;
    for (let i = 0; i < cur.length; i++) if (Math.abs(cur[i] - baseTex[i]) > 1e-4) diff++;
    return diff;
  }, setup.compIdx, base);
  check('pin on a SlimSAM seg mask warps the grid', segPinChanged > 0, `changedValues=${segPinChanged}`);

  // Regression: after a mesh warp the session texels are Float32Array, but
  // the Alignment kernel reads vec2<i32> — uploading the float bytes raw
  // reinterprets them as huge integers and saturates the whole field
  // (patchy/garbage colors). The upload must round (roundTexels).
  await page.evaluate(() => window.__inspector.setMode('alignment'));
  await page.waitForFunction(() => window.__inspector._renderedMode === 'alignment' && !window.__inspector.renderBusy, { timeout: 60000 });
  const alignSat = await page.evaluate(() => {
    const bmp = window.__inspector.currentBitmap;
    const { rgba, width: w, height: h } = bmp;
    let sat = 0, n = 0;
    for (let y = 0; y < h; y += 7) {
      for (let x = 0; x < w; x += 7) {
        const o = (y * w + x) * 4;
        if (rgba[o] === 255 && rgba[o + 1] >= 150 && rgba[o + 2] === 0) sat++;
        n++;
      }
    }
    return sat / n;
  });
  check('Alignment view renders mesh-warped float field (not saturated)',
    alignSat < 0.2, `saturatedFraction=${alignSat.toFixed(3)}`);

  // ---- Per-tab pin semantics: Reference/Alignment move only the anchor
  // (shift unchanged), Original sets the offset inversely (anchor fixed)
  // with a reference patch on hover/drag, Robustness shows pins greyed
  // and inert, Merged behaves like Reference (through its crop mapping).
  const pinNow = () => page.evaluate((idx) => {
    const insp = window.__inspector;
    const pins = insp._activeMeshWarp()?.points ?? [];
    const p = pins[0];
    if (!p) return null;
    const t = insp._meshPinTarget(p, idx);
    return { u: p.u, v: p.v, dx: t.dx, dy: t.dy, n: pins.length };
  }, setup.compIdx);
  const waitPinSettled = () => page.waitForFunction(
    (idx) => (window.__inspector._activeMeshWarp()?.points?.length ?? 0) >= 1
      && window.__inspector.session.frameData.has(idx),
    { timeout: 60000 }, setup.compIdx);

  await page.evaluate(() => { window.__inspector.setMeshTool('pins'); window.__inspector.setMode('reference'); });
  await page.waitForFunction(() => window.__inspector._renderedMode === 'reference' && !window.__inspector.renderBusy, { timeout: 60000 });
  const refBefore = await pinNow();
  await dragFrac(refBefore.u, refBefore.v, refBefore.u + 0.07, refBefore.v + 0.03);
  await waitPinSettled();
  const refAfter = await pinNow();
  check('Reference tab drag moves the anchor only (shift unchanged)',
    refAfter && Math.abs(refAfter.u - (refBefore.u + 0.07)) < 0.01
      && Math.abs(refAfter.v - (refBefore.v + 0.03)) < 0.01
      && refAfter.dx === refBefore.dx && refAfter.dy === refBefore.dy,
    JSON.stringify({ refBefore, refAfter }));

  await page.evaluate(() => window.__inspector.setMode('alignment'));
  await page.waitForFunction(() => window.__inspector._renderedMode === 'alignment' && !window.__inspector.renderBusy, { timeout: 60000 });
  const alBefore = await pinNow();
  await dragFrac(alBefore.u, alBefore.v, alBefore.u - 0.06, alBefore.v - 0.02);
  await waitPinSettled();
  const alAfter = await pinNow();
  check('Alignment tab drag moves the anchor only (reference-space view)',
    alAfter && Math.abs(alAfter.u - (alBefore.u - 0.06)) < 0.01
      && Math.abs(alAfter.v - (alBefore.v - 0.02)) < 0.01
      && alAfter.dx === alBefore.dx && alAfter.dy === alBefore.dy,
    JSON.stringify({ alBefore, alAfter }));

  await page.evaluate(() => window.__inspector.setMode('original'));
  await page.waitForFunction(() => window.__inspector._renderedMode === 'original' && !window.__inspector.renderBusy, { timeout: 60000 });
  const pinDisplay = () => page.evaluate((idx) => {
    const insp = window.__inspector;
    const p = insp._activeMeshWarp()?.points?.[0];
    if (!p) return null;
    const rect = insp.fittedRect();
    const pos = insp._meshPinDisplayPos(p, rect, idx);
    const box = insp.el.overlay.getBoundingClientRect();
    return { fu: pos.fu, fv: pos.fv, x: box.x + pos.x, y: box.y + pos.y };
  }, setup.compIdx);
  const origDisp = await pinDisplay();
  const origBefore = await pinNow();
  const otherSnap = () => page.evaluate((oidx) => {
    const insp = window.__inspector;
    if (oidx < 0) return null;
    const f = insp.session.frame(oidx);
    const p = insp._activeMeshWarp()?.points?.[0];
    const t = p ? insp._meshPinTarget(p, oidx) : null;
    return { texels: Array.from(f.texels), t: t ? [t.dx, t.dy] : null };
  }, setup.otherIdx);
  const otherBefore = await otherSnap();
  await dragFrac(origDisp.fu, origDisp.fv, origDisp.fu + 0.06, origDisp.fv + 0.02);
  await waitPinSettled();
  const origAfter = await pinNow();
  check('Original tab drag sets the offset inversely (anchor fixed)',
    origAfter && origAfter.u === origBefore.u && origAfter.v === origBefore.v
      && Math.abs((origAfter.dx - origBefore.dx) - 0.06 * 256) < 6
      && Math.abs((origAfter.dy - origBefore.dy) - 0.02 * 256) < 6,
    JSON.stringify({ origBefore, origAfter, origDisp }));

  // Per-frame targets: an Original drag (anchor fixed) must not touch the
  // other comparison frame's target or grid at all.
  const otherAfter = await otherSnap();
  check('Original drag affects only the drag frame (other frame untouched)',
    !otherBefore || (JSON.stringify(otherAfter.texels) === JSON.stringify(otherBefore.texels)
      && otherAfter.t[0] === otherBefore.t[0] && otherAfter.t[1] === otherBefore.t[1]),
    JSON.stringify({ otherBefore: otherBefore.t, otherAfter: otherAfter?.t }));

  // Medoid registration frozen during an Original pin drag: the session
  // medoid stays at its drag-start value while the drag's own field is
  // changing the live grid, and clears on release.
  const medDisp = await pinDisplay();
  const medAtDragStart = await page.evaluate((idx) =>
    window.__inspector._meshOriginalMedoidSensor(idx), setup.compIdx);
  await page.mouse.move(medDisp.x, medDisp.y);
  await page.mouse.down();
  await page.mouse.move(medDisp.x + 14, medDisp.y + 8, { steps: 4 });
  const frozenState = await page.evaluate((idx) => {
    const insp = window.__inspector;
    return {
      frozen: insp.session._frozenMedoid,
      sensorNow: insp._meshOriginalMedoidSensor(idx),
      ds: insp.session.tileInfo.downscale,
    };
  }, setup.compIdx);
  await page.mouse.up();
  const clearedMedoid = await page.evaluate(() => window.__inspector.session._frozenMedoid);
  check('Original pin drag freezes the medoid registration',
    frozenState.frozen?.idx === setup.compIdx
      && Math.abs(frozenState.frozen.dx * frozenState.ds - medAtDragStart[0]) < 1e-6
      && Math.abs(frozenState.frozen.dy * frozenState.ds - medAtDragStart[1]) < 1e-6
      && Math.abs(frozenState.sensorNow[0] - medAtDragStart[0]) < 1e-6
      && Math.abs(frozenState.sensorNow[1] - medAtDragStart[1]) < 1e-6
      && clearedMedoid == null,
    JSON.stringify({ medAtDragStart, frozenState, clearedMedoid }));

  // Hovering the pin in Original shows the reference patch circle there.
  const hoverPt = await pinDisplay();
  await page.mouse.move(hoverPt.x, hoverPt.y);
  await page.waitForFunction(() => window.__inspector._meshHoverPin.index === 0, { timeout: 30000 });
  const patchOpaque = await page.waitForFunction((idx) => {
    const insp = window.__inspector;
    if (!insp._meshReferencePatchCanvas() || insp._meshHoverPin.index !== 0) return false;
    const p = insp._activeMeshWarp()?.points?.[0];
    if (!p) return false;
    const cv = insp.el.overlay;
    const dpr = cv.width / cv.clientWidth;
    const pos = insp._meshPinDisplayPos(p, insp.fittedRect(), idx);
    const R = 40 * dpr;
    const x0 = Math.max(0, Math.floor(pos.x * dpr - R)), y0 = Math.max(0, Math.floor(pos.y * dpr - R));
    const img = cv.getContext('2d').getImageData(x0, y0, Math.ceil(2 * R), Math.ceil(2 * R)).data;
    let opaque = 0;
    for (let yy = 0; yy < 2 * R; yy += 3) {
      for (let xx = 0; xx < 2 * R; xx += 3) {
        if (Math.hypot(xx - R, yy - R) > R) continue;
        if (img[(yy * Math.ceil(2 * R) + xx) * 4 + 3] > 200) opaque++;
      }
    }
    return opaque > 300;
  }, { timeout: 60000 }, setup.compIdx);
  check('Original tab hover shows the reference patch circle at the pin', !!patchOpaque);

  // Regression: the patch canvas must NOT share the single-slot view-
  // overlay cache — with the toolbar overlay on 'refEdges', borrowing the
  // slot for the patch 'reference' canvas ping-ponged full-frame reloads
  // (lumaEdgeBitmap every redraw) and locked up the page. Both canvases
  // must stay cached simultaneously and the main thread stay responsive.
  const prevOverlayKind = await page.evaluate(() => window.__inspector.state.overlayKind);
  await page.evaluate(() => {
    const insp = window.__inspector;
    insp.state.overlayKind = 'refEdges';
    insp.refreshToolbar();
    insp.drawOverlay();
  });
  const rp2 = await pinDisplay();
  await page.mouse.move(rp2.x, rp2.y);
  await page.waitForFunction(() => {
    const insp = window.__inspector;
    return !!insp._meshRefPatchCache?.canvas
      && [...insp._viewOverlayCache.entries()].some(([k, v]) => k.startsWith('refEdges:') && !!v);
  }, { timeout: 60000 });
  await new Promise((r) => setTimeout(r, 800)); // let any ping-pong spin up
  const coexist = await page.evaluate(async () => {
    const insp = window.__inspector;
    const rafTicks = await new Promise((res) => {
      let n = 0;
      const t0 = performance.now();
      const tick = () => { n++; if (performance.now() - t0 < 300) requestAnimationFrame(tick); else res(n); };
      requestAnimationFrame(tick);
    });
    return {
      patch: !!insp._meshRefPatchCache?.canvas,
      edges: [...insp._viewOverlayCache.entries()].some(([k, v]) => k.startsWith('refEdges:') && !!v),
      hover: insp._meshHoverPin.index === 0,
      rafTicks,
    };
  });
  check('Original patch coexists with refEdges overlay (no reload ping-pong)',
    coexist.patch && coexist.edges && coexist.hover && coexist.rafTicks > 5,
    JSON.stringify(coexist));

  // Key flip-flop hardening: alternating overlay sizes (fit vs crop render
  // params) must not queue a full-frame edge computation per flip —
  // single-flight + per-key caching bounds it to one load per size.
  const flipCheck = await page.evaluate(async () => {
    const insp = window.__inspector;
    const saved = insp._lastRenderParams;
    let starts = 0;
    const origStart = insp._viewOverlayStartLoad.bind(insp);
    insp._viewOverlayStartLoad = (...a) => { starts++; return origStart(...a); };
    for (let i = 0; i < 8; i++) {
      insp._lastRenderParams = { ...saved, outWidth: i % 2 ? 640 : 800, outHeight: i % 2 ? 640 : 800 };
      insp.drawOverlay();
      await new Promise((r) => setTimeout(r, 30));
    }
    await new Promise((r) => setTimeout(r, 1200));
    const keys = [...insp._viewOverlayCache.keys()].filter((k) => k.startsWith('refEdges:'));
    insp._viewOverlayStartLoad = origStart;
    insp._lastRenderParams = saved;
    insp.scheduleRender();
    return { starts, keys };
  });
  check('overlay key flip-flop cannot queue repeated edge computations',
    flipCheck.starts <= 3 && flipCheck.keys.length >= 2, JSON.stringify(flipCheck));
  await page.evaluate((prev) => {
    const insp = window.__inspector;
    insp.state.overlayKind = prev;
    insp.refreshToolbar();
    insp.drawOverlay();
  }, prevOverlayKind);
  await page.mouse.move(hoverPt.x + 220, hoverPt.y + 160);

  // Robustness tab: pins greyed, completely inert.
  await page.evaluate(() => window.__inspector.setMode('mask'));
  await page.waitForFunction(() => window.__inspector._renderedMode === 'mask' && !window.__inspector.renderBusy, { timeout: 120000 });
  const robBefore = await pinNow();
  const robDisp = await pinDisplay();
  await dragFrac(robDisp.fu, robDisp.fv, robDisp.fu + 0.05, robDisp.fv + 0.05);
  await new Promise((r) => setTimeout(r, 600));
  const robAfter = await pinNow();
  const greyCheck = await page.evaluate((idx) => {
    const insp = window.__inspector;
    const p = insp._activeMeshWarp()?.points?.[0];
    if (!p) return { ok: false };
    const cv = insp.el.overlay;
    const dpr = cv.width / cv.clientWidth;
    const pos = insp._meshPinDisplayPos(p, insp.fittedRect(), idx);
    const R = Math.ceil(11 * dpr);
    const x0 = Math.max(0, Math.floor(pos.x * dpr - R)), y0 = Math.max(0, Math.floor(pos.y * dpr - R));
    const w = Math.ceil(2 * R);
    const img = cv.getContext('2d').getImageData(x0, y0, w, w).data;
    let grey = 0, orange = 0;
    for (let yy = 0; yy < w; yy++) {
      for (let xx = 0; xx < w; xx++) {
        if (Math.hypot(xx - R, yy - R) > R) continue;
        const o = (yy * w + xx) * 4;
        const [r, g, b, a] = [img[o], img[o + 1], img[o + 2], img[o + 3]];
        if (a > 150 && Math.abs(r - g) <= 25 && Math.abs(g - b) <= 25 && r > 60 && r < 215) grey++;
        if (a > 150 && r > 200 && g > 120 && g < 225 && b < 130) orange++;
      }
    }
    return { ok: insp._meshPinKind() === null && insp._meshCtl() === null, grey, orange };
  }, setup.compIdx);
  check('Robustness tab: pins greyed and inert',
    robAfter && robAfter.u === robBefore.u && robAfter.v === robBefore.v
      && robAfter.dx === robBefore.dx && robAfter.dy === robBefore.dy && robAfter.n === robBefore.n
      && greyCheck.ok && greyCheck.grey > 20 && greyCheck.orange < 5,
    JSON.stringify({ robBefore, robAfter, greyCheck }));

  // Merged tab (real render from a stand-in result built off the reference
  // frame): same anchor-only semantics as Reference. onRemerge is nulled
  // so the stand-in never enters the region re-merge path.
  await page.evaluate(() => {
    const insp = window.__inspector;
    insp.onRemerge = null;
    const refIn = insp.session.framesIn[insp.session.refIdx];
    insp.setMerged({ ...refIn, pixels: refIn.data, count: 2 });
  });
  await page.waitForFunction(() => window.__inspector._renderedMode === 'merged' && !window.__inspector.renderBusy, { timeout: 60000 });
  const merBefore = await pinNow();
  await dragFrac(merBefore.u, merBefore.v, merBefore.u + 0.04, merBefore.v + 0.02);
  await waitPinSettled();
  const merAfter = await pinNow();
  check('Merged tab drag moves the anchor only (shift unchanged)',
    merAfter && Math.abs(merAfter.u - (merBefore.u + 0.04)) < 0.01
      && Math.abs(merAfter.v - (merBefore.v + 0.02)) < 0.01
      && merAfter.dx === merBefore.dx && merAfter.dy === merBefore.dy,
    JSON.stringify({ merBefore, merAfter }));

  // Crop mapping round-trip (helper level): a cropped Merged view anchors
  // pins through (ref fraction * full size - crop origin) / crop size.
  const cropCheck = await page.evaluate((idx) => {
    const insp = window.__inspector;
    const prev = insp.mergedResult.crop;
    insp.mergedResult.crop = { x0: 64, y0: 32, x1: 192, y1: 160, fullWidth: 256, fullHeight: 256 };
    const p = insp._activeMeshWarp()?.points?.[0];
    const disp = insp._meshPinDisplayPos(p, { x: 0, y: 0, w: 1000, h: 1000 }, idx);
    const back = insp._meshRefFracFromDisplay(disp.fu, disp.fv);
    insp.mergedResult.crop = prev;
    return { fu: disp.fu, fv: disp.fv, backU: back.u, backV: back.v, u: p.u, v: p.v };
  }, setup.compIdx);
  check('Merged crop mapping round-trips pin fractions',
    Math.abs(cropCheck.backU - cropCheck.u) < 1e-9 && Math.abs(cropCheck.backV - cropCheck.v) < 1e-9
      && cropCheck.fu > 0 && cropCheck.fu < 1.1,
    JSON.stringify(cropCheck));

  // Pins are frame-global: one shared list (same objects) whatever frame
  // is selected, and drawn + hit-testable with the REFERENCE frame
  // selected (Warped and Original alike).
  const pinDiscOrange = () => page.evaluate((idx) => {
    const insp = window.__inspector;
    const warp = insp._activeMeshWarp();
    const pins = insp._meshWarpPins(warp);
    const p = pins[0];
    if (!p) return { ok: false };
    const rect = insp.fittedRect();
    const pos = insp._meshPinDisplayPos(p, rect, insp.state.selectedIdx, 0);
    const hit = insp._meshHitPin({ x: pos.x, y: pos.y }, rect);
    const cv = insp.el.overlay;
    const dpr = cv.width / cv.clientWidth;
    const R = Math.ceil(11 * dpr);
    const x0 = Math.max(0, Math.floor(pos.x * dpr - R)), y0 = Math.max(0, Math.floor(pos.y * dpr - R));
    const w = Math.ceil(2 * R);
    const img = cv.getContext('2d').getImageData(x0, y0, w, w).data;
    let orange = 0;
    for (let yy = 0; yy < w; yy++) {
      for (let xx = 0; xx < w; xx++) {
        if (Math.hypot(xx - R, yy - R) > R) continue;
        const o = (yy * w + xx) * 4;
        if (img[o + 3] > 150 && img[o] > 200 && img[o + 1] > 120 && img[o + 1] < 225 && img[o + 2] < 130) orange++;
      }
    }
    return {
      ok: true, n: pins.length, hit, orange,
      isRef: insp.state.selectedIdx === insp.session.refIdx,
      u: p.u, v: p.v,
    };
  }, setup.compIdx);
  await page.evaluate(() => {
    const insp = window.__inspector;
    insp.setMode('warped');
    insp.rowClicked(insp.session.refIdx, false, false);
  });
  await page.waitForFunction(() => window.__inspector._renderedMode === 'warped' && !window.__inspector.renderBusy, { timeout: 60000 });
  const refWarpedVis = await pinDiscOrange();
  check('pins shown with reference frame selected (Warped)',
    refWarpedVis.ok && refWarpedVis.isRef && refWarpedVis.n >= 1 && refWarpedVis.hit === 0 && refWarpedVis.orange > 10,
    JSON.stringify(refWarpedVis));
  await page.evaluate(() => window.__inspector.setMode('original'));
  await page.waitForFunction(() => window.__inspector._renderedMode === 'original' && !window.__inspector.renderBusy, { timeout: 60000 });
  const refOrigVis = await pinDiscOrange();
  check('pins shown with reference frame selected (Original)',
    refOrigVis.ok && refOrigVis.isRef && refOrigVis.hit === 0 && refOrigVis.orange > 10,
    JSON.stringify(refOrigVis));
  const sharedPins = await page.evaluate((compIdx) => {
    const insp = window.__inspector;
    const warp = insp._activeMeshWarp();
    const p0 = warp.points[0];
    const n = warp.points.length;
    insp.rowClicked(insp.session.refIdx, false, false);
    const onRef = insp._meshWarpPins(warp) === warp.points && warp.points[0] === p0;
    insp.rowClicked(compIdx, false, false);
    return { n, onRef, sameAfter: warp.points[0] === p0 && insp._meshWarpPins(warp) === warp.points, lenAfter: warp.points.length };
  }, setup.compIdx);
  check('pin list shared across frames (same objects on ref and comparison)',
    sharedPins.onRef && sharedPins.sameAfter && sharedPins.lenAfter === sharedPins.n && sharedPins.n >= 1,
    JSON.stringify(sharedPins));

  // ---- Pin seeding from the SELECTED aligner's original alignment:
  // under a refined display plan (pyramid+srLK) a fresh pin's shift must
  // come from the refined alignment computed off the pre-mesh base, not
  // from the pyramid seed grid the base snapshot holds.
  await page.evaluate(() => {
    const insp = window.__inspector;
    insp.setMode('warped');
    insp.session.setDisplayPlan({ align: 'pyramid+srLK' });
  });
  const seedSpot = await page.evaluate(async (idx) => {
    const insp = window.__inspector;
    await insp.session.meshOriginalAlignTexels(idx);
    const pins = insp._activeMeshWarp()?.points ?? [];
    let best = null;
    for (let u = 0.15; u <= 0.85; u += 0.05) {
      for (let v = 0.15; v <= 0.85; v += 0.05) {
        if (pins.some((p) => Math.hypot(p.u - u, p.v - v) < 0.07)) continue;
        const o = insp.session.meshOriginalShiftAt(idx, u, v);
        const b = insp.session.meshBaseShiftAt(idx, u, v);
        const d = Math.hypot(o[0] - b[0], o[1] - b[1]);
        if (!best || d > best.d) best = { u, v, d };
      }
    }
    return best;
  }, setup.compIdx);
  check('setup: refined original alignment differs from pyramid seed somewhere',
    seedSpot && seedSpot.d > 1.5, JSON.stringify(seedSpot));

  // Regression: under a refined display plan the mesh field must OVERRIDE
  // the display refinement, not feed it as a seed — a re-refined one-pin
  // (constant) field came out patchy inside the mask. With the one
  // existing pin, display texels at alpha=1 nodes must be a single value.
  const uniformDisp = await page.evaluate(async (idx) => {
    const insp = window.__inspector;
    const warp = insp._activeMeshWarp();
    const alpha = insp._meshAlphaFor(warp);
    const disp = await insp.session.displayTexels(idx);
    const dxs = new Set(), dys = new Set();
    let n = 0;
    for (let i = 0; i < alpha.length; i++) {
      if (alpha[i] === 1) { dxs.add(disp[2 * i]); dys.add(disp[2 * i + 1]); n++; }
    }
    return { n, ndx: dxs.size, ndy: dys.size, pins: warp.points.length };
  }, setup.compIdx);
  check('refined display plan: one-pin mesh field uniform inside mask',
    uniformDisp.pins === 1 && uniformDisp.n > 0 && uniformDisp.ndx === 1 && uniformDisp.ndy === 1,
    JSON.stringify(uniformDisp));
  // Regression: the FLOAT display texels (subpixel Warped view + Alignment
  // kernel) must carry the TPS result as-is — _applyMeshWarpSpecs used to
  // roundTexels() the spec-applied grid for BOTH maps, quantizing the field
  // per texel (stairstep plateaus with one-texel lerps). Inside the mask
  // the float texels must equal the pin's fractional l0 target exactly,
  // while the rounded map stays integer.
  const floatDisp = await page.evaluate(async (idx) => {
    const insp = window.__inspector;
    const warp = insp._activeMeshWarp();
    const alpha = insp._meshAlphaFor(warp);
    const pin = warp.points[0];
    const t = insp._meshPinTarget(pin, idx);
    const ds = insp.session.tileInfo.downscale;
    const tx = t.dx / ds, ty = t.dy / ds; // sensor px -> l0 texels
    const dispF = await insp.session.displayFloatTexels(idx);
    const dispR = await insp.session.displayTexels(idx);
    let n = 0, maxErrF = 0, fracF = 0, intR = true;
    for (let i = 0; i < alpha.length; i++) {
      if (alpha[i] !== 1) continue;
      n++;
      maxErrF = Math.max(maxErrF, Math.abs(dispF[2 * i] - tx), Math.abs(dispF[2 * i + 1] - ty));
      if (Math.abs(dispF[2 * i] - Math.round(dispF[2 * i])) > 0.01
        || Math.abs(dispF[2 * i + 1] - Math.round(dispF[2 * i + 1])) > 0.01) fracF++;
      if (dispR[2 * i] !== Math.round(dispR[2 * i]) || dispR[2 * i + 1] !== Math.round(dispR[2 * i + 1])) intR = false;
    }
    return { n, maxErrF, fracF, intR, tx, ty, isFloat: dispF instanceof Float32Array };
  }, setup.compIdx);
  check('refined display plan: float texels inside mask equal the fractional TPS target (not quantized)',
    floatDisp.n > 0 && floatDisp.isFloat && floatDisp.maxErrF < 1e-3 && floatDisp.fracF > 0 && floatDisp.intR,
    JSON.stringify(floatDisp));
  const seedClick = await page.evaluate(([uu, vv]) => {
    const insp = window.__inspector;
    const box = insp.el.overlay.getBoundingClientRect();
    const rect = insp.fittedRect();
    return { x: box.x + rect.x + uu * rect.w, y: box.y + rect.y + vv * rect.h };
  }, [seedSpot.u, seedSpot.v]);
  const pinsBeforeSeed = await page.evaluate((idx) =>
    window.__inspector._activeMeshWarp()?.points?.length ?? 0, setup.compIdx);
  await page.mouse.move(seedClick.x, seedClick.y);
  await page.mouse.down();
  await page.mouse.up(); // quick click: pin lands stationary once the seed resolves
  await page.waitForFunction(
    (idx, n) => (window.__inspector._activeMeshWarp()?.points?.length ?? 0) > n,
    { timeout: 120000 }, setup.compIdx, pinsBeforeSeed);
  const seeded = await page.evaluate((idx, spot) => {
    const insp = window.__inspector;
    const pins = insp._activeMeshWarp()?.points ?? [];
    let np = null, bd = Infinity;
    for (const p of pins) {
      const d = Math.hypot(p.u - spot.u, p.v - spot.v);
      if (d < bd) { bd = d; np = p; }
    }
    const t = insp._meshPinTarget(np, idx);
    const o = insp.session.meshOriginalShiftAt(idx, np.u, np.v);
    const b = insp.session.meshBaseShiftAt(idx, np.u, np.v);
    // EVERY comparison frame seeds from its OWN original alignment (the
    // local deformation differs per frame — the plain frame's shift at
    // this anchor is ~0, the subject frame's is not)
    let maxOwn = 0, nFrames = 0;
    const own = {};
    for (const f of insp.session.comparisonFrames()) {
      const tf = insp._meshPinTarget(np, f.idx);
      const of = insp.session.meshOriginalShiftAt(f.idx, np.u, np.v);
      const d = Math.hypot(tf.dx - of[0], tf.dy - of[1]);
      own[f.idx] = +d.toFixed(3);
      maxOwn = Math.max(maxOwn, d); nFrames++;
    }
    return {
      pin: { u: np.u, v: np.v, dx: t.dx, dy: t.dy },
      dOrig: Math.hypot(t.dx - o[0], t.dy - o[1]),
      dBase: Math.hypot(t.dx - b[0], t.dy - b[1]),
      maxOwn, nFrames, own,
    };
  }, setup.compIdx, seedSpot);
  check('fresh pin seeds each frame from its own selected-aligner original alignment, not the pyramid seed',
    seeded.dOrig < 0.75 && seeded.dBase > 1.5 && seeded.maxOwn < 0.75 && seeded.nFrames >= 2,
    JSON.stringify({ seedSpot, seeded }));

  // SR merge: LK refinement must not run inside the mesh mask — the merged
  // flow there equals the mesh seed flow exactly; outside it still refines.
  await page.select('#mergeAlgorithm', 'sr1');
  await page.waitForFunction(() => {
    const b = document.getElementById('actionBtn');
    return b && !b.disabled;
  }, { timeout: 60000 });
  await page.click('#actionBtn');
  await page.waitForFunction(
    () => window.__inspector.mergedResult?.srDiagnostics?.flows?.length
      === window.__inspector.session.comparisonFrames().length,
    { timeout: 600000 });
  const srBlend = await page.evaluate((idx) => {
    const insp = window.__inspector;
    const alpha = insp.session.meshCombinedAlphaGrid();
    const pos = insp.session.comparisonFrames().findIndex((f) => f.idx === idx);
    const flow = insp.mergedResult.srDiagnostics.flows[pos].texels; // LK-plane px (Bayer: lkRatio 1)
    const seed = insp.session.frame(idx).texels; // level-0 mesh grid
    let maxIn = 0, nIn = 0, maxOutDiff = 0, nOut = 0;
    for (let i = 0; i < alpha.length; i++) {
      const d = Math.max(Math.abs(flow[2 * i] - seed[2 * i]), Math.abs(flow[2 * i + 1] - seed[2 * i + 1]));
      if (alpha[i] === 1) { maxIn = Math.max(maxIn, d); nIn++; }
      else if (alpha[i] === 0) { maxOutDiff = Math.max(maxOutDiff, d); nOut++; }
    }
    return { maxIn, nIn, maxOutDiff, nOut, flowLen: flow.length, alphaLen: alpha.length };
  }, setup.compIdx);
  // (The synthetic seg mask covers the whole 7x7 grid, so there are no
  // alpha=0 nodes in-scene; the alpha=0 passthrough is unit-checked.)
  check('SR merge skips LK refinement inside mesh mask (flow == seed)',
    srBlend.maxIn < 1e-3 && srBlend.nIn > 0,
    JSON.stringify(srBlend));

  // Regression: adjusting pins must refresh an existing Merged result via
  // the background region update. Live drag moves apply texels immediately,
  // so the pointer-up (final) apply diffs empty — the inspector accumulates
  // the changed-tile union across the drag and flushes it on final (deferred
  // to pendingRemerge off the Merged tab, flushed when entering it). The
  // real main.js handler is replaced with a capture stub here (its pipeline
  // is covered by the inspector e2e region-update checks).
  await page.evaluate(() => {
    const insp = window.__inspector;
    insp.setMode('warped');
    window.__remergeRects = [];
    insp.onRemerge = (rect) => { window.__remergeRects.push(rect); return true; };
  });
  await page.waitForFunction(() => window.__inspector._renderedMode === 'warped' && !window.__inspector.renderBusy, { timeout: 60000 });
  const pin0 = await page.evaluate(() => {
    const p = window.__inspector._activeMeshWarp()?.points?.[0];
    return p ? { u: p.u, v: p.v } : null;
  });
  const pinDest = { u: Math.min(0.92, pin0.u + 0.07), v: Math.min(0.92, pin0.v + 0.03) };
  await dragFrac(pin0.u, pin0.v, pinDest.u, pinDest.v);
  await page.waitForFunction(() => !!window.__inspector.pendingRemerge, { timeout: 60000 });
  const deferred = await page.evaluate(() => ({
    calls: window.__remergeRects.length, pending: window.__inspector.pendingRemerge,
  }));
  await page.evaluate(() => window.__inspector.setMode('merged'));
  await page.waitForFunction(
    () => window.__inspector._renderedMode === 'merged' && window.__remergeRects.length === 1,
    { timeout: 60000 });
  const flushed = await page.evaluate(() => ({
    rect: window.__remergeRects[0], pending: window.__inspector.pendingRemerge,
  }));
  check('pin drag queues Merged region update (deferred off-tab, flushed on Merged tab, covers drag)',
    deferred.calls === 0 && !!deferred.pending
    && !!flushed.rect && !flushed.pending
    && flushed.rect.x1 > flushed.rect.x0 && flushed.rect.y1 > flushed.rect.y0
    && flushed.rect.x0 < pinDest.u * W && flushed.rect.x1 > pin0.u * W
    && flushed.rect.y0 < pinDest.v * H && flushed.rect.y1 > pin0.v * H,
    JSON.stringify({ pin0, pinDest, deferred, flushed }));

  // Fine tune pins: with the checkbox on, a pin drag moves the pin only
  // 1/10 as far as the drag (puppet semantics in the Warped tab).
  await page.evaluate(() => { window.__inspector.setMode('warped'); window.__inspector.setMeshTool('pins'); });
  await page.waitForFunction(() => window.__inspector._renderedMode === 'warped' && !window.__inspector.renderBusy, { timeout: 60000 });
  const ftBefore = await page.evaluate(() => {
    const p = window.__inspector._activeMeshWarp()?.points?.[0];
    return p ? { u: p.u, v: p.v } : null;
  });
  await page.click('#inspMeshFineTune');
  const ftDrag = { du: 0.1, dv: 0.05 };
  await dragFrac(ftBefore.u, ftBefore.v, Math.min(0.92, ftBefore.u + ftDrag.du), Math.min(0.92, ftBefore.v + ftDrag.dv));
  await waitPinSettled();
  const ftAfter = await page.evaluate(() => {
    const insp = window.__inspector;
    const p = insp._activeMeshWarp()?.points?.[0];
    return {
      u: p?.u, v: p?.v,
      on: insp.state.meshFineTune,
      checked: document.getElementById('inspMeshFineTune')?.checked,
      stored: localStorage.getItem('bpw.meshFineTune'),
    };
  });
  check('fine tune pins: drag moves pin 1/10 as far (and persists)',
    ftAfter.on && ftAfter.checked && ftAfter.stored === '1'
    && Math.abs((ftAfter.u - ftBefore.u) - ftDrag.du * 0.1) < 0.004
    && Math.abs((ftAfter.v - ftBefore.v) - ftDrag.dv * 0.1) < 0.004,
    JSON.stringify({ ftBefore, ftAfter }));
  await page.click('#inspMeshFineTune'); // restore off

  // Save state (v2): JSON with inputs/checked/reference/merge settings/warps
  // (mask as embedded PNG), refinement overrides, robustness planes and the
  // subject selection — still no pixel data.
  const saved = await page.evaluate(async (otherIdx) => {
    const insp = window.__inspector;
    if (otherIdx >= 0) insp.state.excluded.add(otherIdx);
    const obj = insp.saveStateJson();
    if (otherIdx >= 0) insp.state.excluded.delete(otherIdx);
    const m = obj.meshWarps?.[0]?.mask;
    let pngW = 0, pngH = 0;
    if (m?.png) {
      const img = new Image();
      await new Promise((res, rej) => { img.onload = res; img.onerror = rej; img.src = m.png; });
      pngW = img.naturalWidth; pngH = img.naturalHeight;
    }
    const btn = document.getElementById('inspMeshSaveState');
    const bar = document.getElementById('inspMergeBar');
    const inBarFirst = !!btn && bar?.firstElementChild === btn;
    return { obj, pngW, pngH, inBarFirst };
  }, setup.otherIdx);
  const so = saved.obj;
  const sjson = JSON.stringify(so);
  const refIn = so.inputs?.find((i) => i.index === so.reference?.index);
  const otherIn = so.inputs?.find((i) => i.index === setup.otherIdx);
  const compIn = so.inputs?.find((i) => i.index === setup.compIdx);
  const w0 = so.meshWarps?.[0];
  const p0 = w0?.points?.[0];
  check('save state JSON: inputs/reference/merge/warps, mask PNG, omissions',
    saved.inBarFirst
    && so.format === 'burst-photo-web/state' && so.version === 2
    && !!so.subject && so.refinements && typeof so.refinements === 'object'
    && so.robustness && typeof so.robustness === 'object'
    && !Number.isNaN(Date.parse(so.savedAt))
    && so.inputs?.length === 3 && so.inputs.every((i) => typeof i.name === 'string' && i.name.length > 0)
    && refIn?.isReference === true && refIn.name === so.reference.name
    && (setup.otherIdx < 0 || (otherIn?.included === false && compIn?.included === true))
    && so.merge?.settings?.mergeAlgorithm === 'sr1' && !!so.merge?.plan
    && !!so.merge?.settings?.tileSize && !!so.merge?.settings?.searchDistance
    && w0?.mask?.kind === 'mask' && w0.mask.png?.startsWith('data:image/png;base64,')
    && saved.pngW === w0.mask.width && saved.pngH === w0.mask.height
    && saved.pngW === W && saved.pngH === H // masks are input-frame resolution now
    && typeof p0?.perFrame?.[String(setup.compIdx)]?.dx === 'number'
    && (setup.otherIdx < 0 || typeof p0?.perFrame?.[String(setup.otherIdx)]?.dy === 'number')
    && !('subjectMask' in so)
    && !sjson.includes('"texels"') && !sjson.includes('"pixels"'),
    JSON.stringify({ inputs: so.inputs, reference: so.reference, mask: { kind: w0?.mask?.kind, w: w0?.mask?.width, h: w0?.mask?.height, pngLen: w0?.mask?.png?.length }, pngW: saved.pngW, settings: so.merge?.settings }));

  // Optimize pins (LK over the whole mask): perturb the first pin's target
  // for the setup frame by +6 sensor px, compute the expected optimum by
  // running the optimizer module directly from that state, then click the
  // Optimize button — the pin must land on the same optimum (wiring proof;
  // recovery correctness is headless-proven in test/mesh_warp.mjs).
  const optExpect = await page.evaluate(async (idx) => {
    const insp = window.__inspector;
    const warp = insp._activeMeshWarp();
    const p = warp?.points?.[0];
    if (!p) return null;
    const t = insp._meshEnsurePinTarget(p, idx);
    t.dx += 6; // perturb
    insp._meshApplyScope({ final: true });
    const mod = await import('/src/mesh_warp.js');
    const ref = insp._devLuma((await insp.session.photoSource('reference', insp.session.refIdx, null))?.dev);
    const comp = insp._devLuma((await insp.session.photoSource('original', idx, null))?.dev);
    const pts = insp.session._meshPointsToL0(insp._meshPointsForFrame(warp, idx));
    const res = mod.optimizePinShifts({
      refLuma: ref?.luma, compLuma: comp?.luma, width: comp?.width, height: comp?.height,
      geom: insp.session._meshGeom(), points: pts, alphaGrid: insp._meshAlphaFor(warp),
      baseTexels: insp.session.ensureMeshBase(idx),
      lambdaRel: ((warp.smoothness ?? 5) / 100) * 0.05,
    });
    const ds = insp.session.tileInfo.downscale;
    return {
      dx: res.points[0].dx * ds, dy: res.points[0].dy * ds,
      rmsB: res.rmsBefore, rmsA: res.rmsAfter, samples: res.samples,
    };
  }, setup.compIdx);
  await page.click('#inspMeshOptimize');
  await page.waitForFunction(
    () => !document.getElementById('inspMeshOptimize')?.disabled
      && !window.__inspector._meshOptimizing,
    { timeout: 120000 });
  const optAfter = await page.evaluate((idx) => {
    const insp = window.__inspector;
    const p = insp._activeMeshWarp()?.points?.[0];
    const t = p ? insp._meshPinTarget(p, idx) : null;
    return t ? { dx: t.dx, dy: t.dy } : null;
  }, setup.compIdx);
  check('optimize pins button lands on the LK optimum (and improves RMS)',
    !!optExpect && !!optAfter
    && optExpect.rmsA <= optExpect.rmsB && optExpect.samples > 0
    && Math.abs(optAfter.dx - optExpect.dx) < 0.5
    && Math.abs(optAfter.dy - optExpect.dy) < 0.5,
    JSON.stringify({ optExpect, optAfter }));

  // Ctrl+click straight-line paint (shared selection-brush pipeline, mesh
  // mask here): after a normal paint stroke ends at A, Ctrl+click at B
  // paints a straight thick line from A to B — interior covered, the
  // perpendicular neighborhood outside the brush radius untouched.
  await page.evaluate(() => {
    const insp = window.__inspector;
    insp._addMeshWarp();
    const seg = insp._blankMask();
    insp._rasterizePolygon(seg.mask, seg.width, seg.height, [
      { u: 0.12, v: 0.12 }, { u: 0.22, v: 0.12 }, { u: 0.22, v: 0.22 }, { u: 0.12, v: 0.22 },
    ]);
    insp._setMeshMask(insp._activeMeshWarp(), { kind: 'mask', seg });
    insp.setMeshTool('paint');
  });
  await dragFrac(0.35, 0.4, 0.4, 0.4); // normal paint stroke ending at A
  const ctrlPt = await page.evaluate(() => {
    const insp = window.__inspector;
    const box = insp.el.overlay.getBoundingClientRect();
    const rect = insp.fittedRect();
    return { x: box.x + rect.x + 0.6 * rect.w, y: box.y + rect.y + 0.4 * rect.h };
  });
  await page.mouse.move(ctrlPt.x, ctrlPt.y);
  await page.keyboard.down('Control');
  await page.mouse.down();
  await page.mouse.up();
  await page.keyboard.up('Control');
  const lineRes = await page.evaluate(() => {
    const insp = window.__inspector;
    const warp = insp._activeMeshWarp();
    const seg = warp?.mask?.seg;
    const data = seg?.mask ?? seg?.data;
    if (!data) return null;
    const at = (u, v) => data[Math.floor(v * seg.height) * seg.width + Math.floor(u * seg.width)] > 0;
    return {
      mid: at(0.5, 0.4), a: at(0.4, 0.4), b: at(0.6, 0.4),
      off: at(0.5, 0.4 + 2 * insp.state.brush.size + 0.02),
      lastPaint: insp._lastPaintPoint,
    };
  });
  check('Ctrl+click paints a straight line from the last paint point (mesh mask)',
    !!lineRes && lineRes.mid && lineRes.a && lineRes.b && !lineRes.off
    && Math.abs(lineRes.lastPaint?.u - 0.6) < 0.01 && Math.abs(lineRes.lastPaint?.v - 0.4) < 0.01,
    JSON.stringify(lineRes));
  // macOS delivers Ctrl+click as a right click: the browser context menu
  // must be suppressed while a brush tool owns the overlay pointer.
  const menuSuppressed = await page.evaluate(() => {
    const ov = window.__inspector.el.overlay;
    const ev = new MouseEvent('contextmenu', { bubbles: true, cancelable: true, ctrlKey: true, clientX: 10, clientY: 10 });
    const notPrevented = ov.dispatchEvent(ev);
    return { prevented: ev.defaultPrevented, dispatchReturned: notPrevented };
  });
  check('context menu suppressed on the overlay while a brush tool is active',
    menuSuppressed.prevented && menuSuppressed.dispatchReturned === false, JSON.stringify(menuSuppressed));
  await page.evaluate(() => window.__inspector._deleteMeshWarp());

  // Load state: save (with one frame excluded), reload the app fresh,
  // then Load state → JSON → shuffled RAW files via the real file chooser.
  // Reference, exclusions, merge settings and the warps (mask + pins) must
  // be restored.
  const stateForLoad = await page.evaluate((oidx) => {
    const insp = window.__inspector;
    if (oidx >= 0) insp.state.excluded.add(oidx);
    const obj = insp.saveStateJson();
    if (oidx >= 0) insp.state.excluded.delete(oidx);
    return obj;
  }, setup.otherIdx);
  const tmpDir = await mkdtemp(join(tmpdir(), 'bpw-state-'));
  const tmpFiles = {};
  for (const [name, b64] of Object.entries(files)) {
    const p = join(tmpDir, name);
    await writeFile(p, Buffer.from(b64, 'base64'));
    tmpFiles[name] = p;
  }
  const statePath = join(tmpDir, 'state.json');
  await writeFile(statePath, JSON.stringify(stateForLoad));
  await page.goto(`http://localhost:${port}/`, { waitUntil: 'load' });
  await page.evaluate(() => {
    localStorage.setItem('burst-photo-web-settings-v1', JSON.stringify({ inspectFirst: true }));
  });
  await page.goto(`http://localhost:${port}/`, { waitUntil: 'load' });
  // Drive the intro-screen entry: click "load a saved state…", accept the
  // JSON chooser, then the frames chooser the handler opens next.
  // (Force the <input> picker path: Puppeteer's chooser interception makes
  // the FS Access pickers abort — the same seam pattern as __detectAfAreaRoi.)
  await page.evaluate(() => { delete window.showOpenFilePicker; delete window.showDirectoryPicker; });
  const jsonChooserP = page.waitForFileChooser({ timeout: 30000 }).catch(() => null);
  await page.click('#statePick');
  const jsonChooser = await jsonChooserP;
  const framesChooserP = page.waitForFileChooser({ timeout: 30000 }).catch(() => null);
  if (jsonChooser) await jsonChooser.accept([statePath]);
  else {
    const el = await page.$('#stateFileInput');
    await el.uploadFile(statePath);
  }
  const jsonOk = await page.waitForFunction(
    () => (document.getElementById('log')?.textContent ?? '').includes('State file loaded'),
    { timeout: 15000 }).then(() => true).catch(() => false);
  // The same guidance must be visible on the intro page itself (the
  // settings panel/log may be collapsed).
  const introMsg = await page.evaluate(() => document.getElementById('introStatus')?.textContent ?? '');
  const chooser = await framesChooserP;
  const shuffled = [tmpFiles['z_plain.dng'], tmpFiles['a_ref.dng'], tmpFiles['d_subject.dng']];
  if (chooser) await chooser.accept(shuffled);
  else {
    const el = await page.$('#stateFramesInput');
    await el.uploadFile(...shuffled);
  }
  await page.waitForSelector('#inspectorPane:not([hidden])', { timeout: 120000 });
  await page.waitForFunction(() => window.__inspector?.session?.calibrated === true, { timeout: 120000 });
  await page.waitForFunction(() => {
    const log = document.getElementById('log')?.textContent ?? '';
    return log.includes('Load state: restored') || log.includes('Load state: could not fully restore');
  }, { timeout: 30000 }).catch(() => null);
  const loaded = await page.evaluate((exp) => {
    const insp = window.__inspector;
    const w = insp.meshWarps?.[0];
    const p0 = w?.points?.[0];
    return {
      logMinH: parseFloat(getComputedStyle(document.getElementById('log')).minHeight),
      logTail: (document.getElementById('log')?.textContent ?? '').slice(-600),
      refIdx: insp.session.refIdx,
      refName: insp.session.frameList.find((f) => f.isRef)?.name,
      excluded: [...insp.state.excluded],
      algo: document.getElementById('mergeAlgorithm').value,
      warps: insp.meshWarps.length,
      maskKind: w?.mask?.kind, segW: w?.mask?.seg?.width, segLen: w?.mask?.seg?.data?.length,
      pf0: p0?.perFrame?.['0'], expPf0: exp.points[0].perFrame['0'],
      npins: w?.points?.length, expPins: exp.points.length,
    };
  }, stateForLoad.meshWarps[0]);
  check('load state: reference/exclusions/merge settings/warps restored',
    jsonOk && !!chooser && introMsg.includes('State file loaded') && loaded.logMinH >= 100
    && loaded.refIdx === stateForLoad.reference.index
    && loaded.refName === stateForLoad.reference.name
    && loaded.algo === 'sr1'
    && loaded.warps === stateForLoad.meshWarps.length
    && loaded.maskKind === 'mask' && loaded.segW === W && loaded.segLen === W * H
    && loaded.npins === loaded.expPins
    && Math.abs(loaded.pf0.dx - loaded.expPf0.dx) < 0.5
    && Math.abs(loaded.pf0.dy - loaded.expPf0.dy) < 0.5
    && (setup.otherIdx < 0 || loaded.excluded.includes(setup.otherIdx)),
    JSON.stringify({ loaded, expRef: stateForLoad.reference }));

  // Recently opened: the loaded burst is listed on the intro (range title,
  // persisted thumbnail), and clicking it reopens the burst (files matched
  // by name via the picker — FS APIs are seam-deleted in this section).
  // Fresh page load: the intro pane (and its recents) is the landing view.
  await page.goto(`http://localhost:${port}/`, { waitUntil: 'load' });
  await page.evaluate(() => { delete window.showOpenFilePicker; delete window.showDirectoryPicker; });
  await page.waitForSelector('#recents .recent-row', { timeout: 30000 });
  const recentsBefore = await page.evaluate(async () => {
    const rows = [...document.querySelectorAll('.recent-row')];
    const first = rows[0];
    const imgOk = await new Promise((res) => {
      const img = first?.querySelector('img');
      if (!img) return res(false);
      if (img.complete && img.naturalWidth > 0) return res(true);
      img.addEventListener('load', () => res(true), { once: true });
      setTimeout(() => res(img.naturalWidth > 0), 5000);
    });
    return {
      n: rows.length,
      title: first?.querySelector('.recent-title')?.textContent,
      thumbOk: imgOk,
      stored: JSON.parse(localStorage.getItem('bpw.recents.v1') ?? '[]').length,
    };
  });
  const recChooserP = page.waitForFileChooser({ timeout: 30000 }).catch(() => null);
  await page.click('.recent-row');
  const recChooser = await recChooserP;
  if (recChooser) await recChooser.accept(shuffled);
  else {
    const el = await page.$('#recentFramesInput');
    await el.uploadFile(...shuffled);
  }
  await page.waitForSelector('#inspectorPane:not([hidden])', { timeout: 120000 }).catch(() => null);
  const recAfter = await page.evaluate(async () => {
    const insp = window.__inspector;
    const stateKeys = await new Promise((res) => {
      const r = indexedDB.open('bpw-state-load', 1);
      r.onsuccess = () => {
        const tx = r.result.transaction('kv', 'readonly');
        const keys = tx.objectStore('kv').getAllKeys();
        keys.onsuccess = () => res(keys.result.filter((k) => String(k).startsWith('burstState-')).length);
        keys.onerror = () => res(-1);
      };
      r.onerror = () => res(-1);
    });
    const savedMerge = await new Promise((res) => {
      const r = indexedDB.open('bpw-state-load', 1);
      r.onsuccess = () => {
        const tx = r.result.transaction('kv', 'readonly');
        const keys = tx.objectStore('kv').getAllKeys();
        keys.onsuccess = () => {
          const k = keys.result.find((x) => String(x).startsWith('burstState-'));
          if (!k) return res(null);
          const g = r.result.transaction('kv', 'readonly').objectStore('kv').get(k);
          g.onsuccess = () => res(g.result?.merge?.settings ?? null);
          g.onerror = () => res(null);
        };
        keys.onerror = () => res(null);
      };
      r.onerror = () => res(null);
    }).catch(() => null);
    return {
      refName: insp?.session?.frameList?.find((f) => f.isRef)?.name,
      names: insp?.session?.frameList?.map((f) => f.name),
      warps: insp?.meshWarps?.length ?? 0,
      pins: insp?.meshWarps?.[0]?.points?.length ?? 0,
      algo: document.getElementById('mergeAlgorithm')?.value,
      stateKeys,
      savedMerge,
    };
  });
  check('recently opened: burst listed with thumbnail and reopens by filename',
    recentsBefore.n >= 1 && recentsBefore.stored >= 1 && recentsBefore.thumbOk
    && recentsBefore.title === 'a_ref.dng - z_plain.dng'
    && !!recChooser
    && recAfter.names?.length === 3
    && recAfter.names?.includes('d_subject.dng'),
    JSON.stringify({ recentsBefore, recAfter }));
  check('recently opened: restores the most recent autosaved state (warps + merge settings)',
    recAfter.stateKeys >= 1 && recAfter.warps === 1 && recAfter.pins >= 1 && recAfter.algo === 'sr1',
    JSON.stringify(recAfter));

  // URL fragment: the loaded burst is encoded as #burst=<stateKey>; a
  // reload restores it — silently with a granted folder handle, otherwise
  // deferred to the first click (no handles exist in this seam, so that
  // click reopens via the file chooser like the recents flow above).
  const burstHash = await page.evaluate(() => location.hash);
  check('loaded burst is encoded in the URL fragment (#burst=stateKey)',
    /^#burst=burstState-/.test(burstHash), burstHash);
  await page.reload({ waitUntil: 'load' });
  await page.evaluate(() => { delete window.showOpenFilePicker; delete window.showDirectoryPicker; });
  await page.waitForFunction(
    () => (document.getElementById('introStatus')?.textContent ?? '').includes('in its URL'),
    { timeout: 30000 });
  const retryChooserP = page.waitForFileChooser({ timeout: 60000 }).catch(() => null);
  await page.evaluate(() => window.dispatchEvent(new PointerEvent('pointerdown', { bubbles: true })));
  const retryChooser = await retryChooserP;
  if (retryChooser) await retryChooser.accept(shuffled);
  else { const el = await page.$('#recentFramesInput'); await el.uploadFile(...shuffled); }
  await page.waitForSelector('#inspectorPane:not([hidden])', { timeout: 120000 });
  await page.waitForFunction(() => window.__inspector?.session?.calibrated === true, { timeout: 120000 });
  const hashReloaded = await page.evaluate(() => ({
    hash: location.hash,
    warps: window.__inspector?.meshWarps?.length ?? 0,
    algo: document.getElementById('mergeAlgorithm')?.value,
  }));
  check('reload with burst fragment reopens the burst (autosaved state restored)',
    !!retryChooser && hashReloaded.hash === burstHash && hashReloaded.warps === 1 && hashReloaded.algo === 'sr1',
    JSON.stringify(hashReloaded));

  // State-reopened burst (never merged this session — no Merged tab/DNG):
  // the loaded state's settings seed the action button baseline, so changing
  // SR alignment settings flips Merge -> Re-process burst (and back).
  const stateBaselineBtn = await page.evaluate(() => {
    const btn = () => document.getElementById('actionBtn').textContent;
    const setToggle = (id, checked) => {
      const el = document.getElementById(id);
      el.checked = checked;
      el.dispatchEvent(new Event('change', { bubbles: true }));
    };
    const out = { before: btn() };
    for (const id of ['srSlopeRobustness', 'pyramidNcc']) {
      setToggle(id, true);
      out[id] = btn();
      setToggle(id, false);
      out[`${id}Restored`] = btn();
    }
    return out;
  });
  check('state-reopened burst: SR settings flip Merge <-> Re-process burst',
    stateBaselineBtn.before.startsWith('Merge ')
    && stateBaselineBtn.srSlopeRobustness === 'Re-process burst'
    && stateBaselineBtn.srSlopeRobustnessRestored === stateBaselineBtn.before
    && stateBaselineBtn.pyramidNcc === 'Re-process burst'
    && stateBaselineBtn.pyramidNccRestored === stateBaselineBtn.before,
    JSON.stringify(stateBaselineBtn));

  // Dropped folder: the Recently-opened entry must carry the real folder
  // name (the entry walk now tracks names + synthesizes relative paths),
  // not the generic 'Folder' fallback.
  await page.goto(`http://localhost:${port}/`, { waitUntil: 'load' });
  await page.evaluate((list) => {
    const fileEntries = list.map(({ name, b64 }) => {
      const bytes = Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
      return {
        isFile: true, isDirectory: false, name,
        file: (cb) => cb(new File([bytes], name)),
      };
    });
    let served = false;
    const dirEntry = {
      isDirectory: true, isFile: false, name: 'MyFolder',
      createReader: () => ({
        readEntries: (cb) => {
          if (!served) { served = true; cb(fileEntries); } else cb([]);
        },
      }),
    };
    const dt = new DataTransfer();
    dt.items.add(new File(['x'], 'dummy.dng'));
    DataTransferItem.prototype.webkitGetAsEntry = () => dirEntry;
    document.getElementById('stage').dispatchEvent(new DragEvent('drop', { dataTransfer: dt, bubbles: true, cancelable: true }));
  }, Object.entries(files).map(([name, b64]) => ({ name, b64 })));
  await page.waitForFunction(
    () => JSON.parse(localStorage.getItem('bpw.recents.v1') ?? '[]').some((e) => e.kind === 'folder' && e.title === 'MyFolder'),
    { timeout: 30000 }).catch(() => null);
  const folderRecent = await page.evaluate(() => {
    const list = JSON.parse(localStorage.getItem('bpw.recents.v1') ?? '[]');
    return {
      entry: list.find((e) => e.kind === 'folder'),
      all: list,
      logTail: (document.getElementById('log')?.textContent ?? '').slice(-400),
      runsHidden: document.getElementById('runsPane')?.hidden,
    };
  });
  check('folder drop records its real name in Recently opened',
    folderRecent.entry?.title === 'MyFolder' && folderRecent.entry?.count === 3,
    JSON.stringify(folderRecent.entry));

  // URL history: the folder load pushes #dir=, the auto-activated burst
  // pushes #burst=; browser Back returns to the directory's burst list,
  // Forward reopens the burst (already-open shortcut, no re-decode).
  await page.waitForSelector('#inspectorPane:not([hidden])', { timeout: 120000 });
  await page.waitForFunction(() => (location.hash || '').startsWith('#burst='), { timeout: 60000 });
  const afterFolderHash = await page.evaluate(() => location.hash);
  check('folder burst auto-load ends on a burst fragment (after the directory one)',
    afterFolderHash.startsWith('#burst=burstState-'), afterFolderHash);
  await page.goBack();
  await page.waitForFunction(
    () => !document.getElementById('runsPane')?.hidden && (location.hash || '').startsWith('#dir='),
    { timeout: 30000 });
  check('browser Back from the burst returns to the directory burst list', true);
  await page.goForward();
  await page.waitForFunction(
    () => !document.getElementById('inspectorPane')?.hidden && (location.hash || '').startsWith('#burst='),
    { timeout: 30000 });
  check('browser Forward reopens the burst from the directory list', true);

  // Settings-pane title is the homepage link: plain click shows the intro
  // pane and clears the fragment; Back then returns to the burst.
  await page.evaluate(() => document.getElementById('homeLink').click());
  await page.waitForFunction(
    () => !document.getElementById('intro')?.hidden && location.hash === '',
    { timeout: 30000 });
  check('settings title links back to the homepage (intro pane, fragment cleared)', true);
  await page.goBack();
  await page.waitForFunction(
    () => !document.getElementById('inspectorPane')?.hidden && (location.hash || '').startsWith('#burst='),
    { timeout: 30000 });
  check('browser Back after the homepage title link returns to the burst', true);

  // ---- comprehensive undo/redo (same document model as saved state) ----
  // Exclusion toggle: recorded, Undo button undoes it, redo reapplies.
  const hist0 = await page.evaluate(() => {
    const insp = window.__inspector;
    return { idx: insp.state.selectedIdx, roi: { ...insp.state.roi } };
  });
  await page.evaluate((idx) => window.__inspector.toggleIncluded(idx), hist0.idx);
  const histExcl = await page.evaluate((idx) => {
    const insp = window.__inspector;
    return {
      excluded: insp.state.excluded.has(idx),
      undoDis: document.getElementById('inspUndo').disabled,
      redoDis: document.getElementById('inspRedo').disabled,
    };
  }, hist0.idx);
  check('undo history: exclusion toggle recorded (Undo enabled, Redo disabled)',
    histExcl.excluded && histExcl.undoDis === false && histExcl.redoDis === true, JSON.stringify(histExcl));
  await page.click('#inspUndo');
  await page.waitForFunction((idx) => !window.__inspector.state.excluded.has(idx), { timeout: 30000 }, hist0.idx);
  const histExclUndone = await page.evaluate(() => ({
    redoDis: document.getElementById('inspRedo').disabled,
  }));
  check('undo button undoes the exclusion toggle (Redo now enabled)', histExclUndone.redoDis === false, JSON.stringify(histExclUndone));
  await page.evaluate(async () => { await window.__inspector.redo(); });
  await page.waitForFunction((idx) => window.__inspector.state.excluded.has(idx), { timeout: 30000 }, hist0.idx);
  await page.evaluate(async () => { await window.__inspector.undo(); });
  await page.waitForFunction((idx) => !window.__inspector.state.excluded.has(idx), { timeout: 30000 }, hist0.idx);
  check('redo reapplies the exclusion toggle (then undone again for a clean slate)', true);

  // Subject box: setRoi checkpointed; undo/redo round-trip.
  await page.evaluate(() => window.__inspector.setRoi({ x0: 0.1, y0: 0.1, x1: 0.4, y1: 0.4 }));
  const roiNew = await page.evaluate(() => window.__inspector.state.roi);
  await page.evaluate(async () => { await window.__inspector.undo(); });
  const roiUndone = await page.evaluate(() => window.__inspector.state.roi);
  await page.evaluate(async () => { await window.__inspector.redo(); });
  const roiRedone = await page.evaluate(() => window.__inspector.state.roi);
  await page.evaluate(async () => { await window.__inspector.undo(); });
  const roiBack = await page.evaluate(() => window.__inspector.state.roi);
  const roiEq = (a, b) => a && b && Math.abs(a.x0 - b.x0) < 1e-9 && Math.abs(a.x1 - b.x1) < 1e-9;
  check('undo/redo round-trips the subject box',
    roiEq(roiNew, { x0: 0.1, x1: 0.4 }) && roiEq(roiUndone, hist0.roi)
    && roiEq(roiRedone, { x0: 0.1, x1: 0.4 }) && roiEq(roiBack, hist0.roi),
    JSON.stringify({ roiNew, roiUndone, roiRedone, roiBack, hist0Roi: hist0.roi }));

  // Robustness paint (coverage commit path): undo clears, redo repaints.
  await page.evaluate((idx) => {
    const insp = window.__inspector;
    const cov = new Uint8Array(256 * 256);
    for (let y = 96; y < 160; y++) for (let x = 96; x < 160; x++) cov[y * 256 + x] = 1;
    insp._applyRobustCoverage(idx, cov, 256, 256, 'robustness test paint', 1);
  }, hist0.idx);
  const robCenter = () => page.evaluate((idx) => {
    const ov = window.__inspector.session.framesIn?.[idx]?.robustnessOverride;
    if (!ov?.painted) return null;
    const cx = (ov.width / 2) | 0, cy = (ov.height / 2) | 0;
    return ov.strength[cy * ov.width + cx];
  }, hist0.idx);
  const robPainted = await robCenter();
  await page.evaluate(async () => { await window.__inspector.undo(); });
  const robUndone = await page.evaluate((idx) => window.__inspector.session.framesIn?.[idx]?.robustnessOverride ?? null, hist0.idx);
  await page.evaluate(async () => { await window.__inspector.redo(); });
  const robRedone = await robCenter();
  check('undo/redo round-trips robustness paint (cleared, then repainted)',
    robPainted > 0.9 && robUndone === null && robRedone > 0.9,
    JSON.stringify({ robPainted, robUndone, robRedone }));

  // Mesh pin (real mouse drag): undo removes pin+warp, redo restores them.
  await page.evaluate(() => {
    const insp = window.__inspector;
    insp.setMode('warped');
    insp.setMeshPanelOpen(true);
  });
  await dragFrac(0.4, 0.4, 0.46, 0.44);
  await page.waitForFunction(
    () => (window.__inspector._activeMeshWarp()?.points?.length ?? 0) === 1,
    { timeout: 60000 });
  await page.evaluate(async () => { await window.__inspector.undo(); });
  const meshUndone = await page.evaluate(() => window.__inspector.meshWarps.length);
  await page.evaluate(async () => { await window.__inspector.redo(); });
  const meshRedone = await page.evaluate(() => ({
    warps: window.__inspector.meshWarps.length,
    pins: window.__inspector._activeMeshWarp()?.points?.length ?? 0,
  }));
  check('undo/redo round-trips a mesh pin drag (warp removed, then restored)',
    meshUndone === 0 && meshRedone.warps === 1 && meshRedone.pins === 1,
    JSON.stringify({ meshUndone, meshRedone }));

  // Saved-state v2: robustness + subject + mesh serialize, and a round-trip
  // through applyStateJson after mutating restores them all.
  const roundTrip = await page.evaluate(async (idx, roi0) => {
    const insp = window.__inspector;
    const obj = insp.buildStateJson();
    const robKeys = Object.keys(obj.robustness ?? {});
    await insp.undo(); // drop the mesh pin again
    const warpsAfterUndo = insp.meshWarps.length;
    await insp.applyStateJson(obj);
    const ov = insp.session.framesIn?.[idx]?.robustnessOverride;
    return {
      version: obj.version,
      hasSubject: !!obj.subject,
      robKeys,
      warpsAfterUndo,
      warps: insp.meshWarps.length,
      pins: insp._activeMeshWarp()?.points?.length ?? 0,
      robPainted: !!ov?.painted,
      roi: insp.state.roi,
      roi0,
    };
  }, hist0.idx, hist0.roi);
  check('saved state v2 round-trips (mesh + robustness + subject restored)',
    roundTrip.version === 2 && roundTrip.hasSubject && roundTrip.robKeys.length >= 1
    && roundTrip.warpsAfterUndo === 0 && roundTrip.warps === 1 && roundTrip.pins === 1
    && roundTrip.robPainted
    && Math.abs(roundTrip.roi.x0 - roundTrip.roi0.x0) < 1e-9,
    JSON.stringify(roundTrip));

  check('no page errors during mesh warp e2e', pageErrors.length === 0, pageErrors.slice(0, 3).join(' | '));
} catch (err) {
  console.log('FAIL  mesh warp e2e crashed —', String(err?.stack || err).slice(0, 1200));
  if (pageErrors.length) console.log('page errors:', pageErrors.slice(0, 6).join('\n  '));
  failures++;
} finally {
  await browser.close();
  server.close();
}
console.log(failures === 0 ? '\nMESH WARP E2E PASSED' : `\n${failures} CHECK(S) FAILED`);
process.exit(failures === 0 ? 0 : 1);
