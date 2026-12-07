// Safari checks — GROUPED SEPARATELY from the Chrome suites (npm test / e2e /
// smoke) because they need macOS Safari + safaridriver, which not every
// contributor has. Run explicitly:
//
//   npm run test:safari                 synthetic-event checks (GPU probe,
//                                       synthetic burst merge, gesture/wheel)
//   npm run safari:pinch-capture        interactive recorder (recorder.mjs):
//                                       records the REAL trackpad pinch event
//                                       stream in your own Safari window — a
//                                       driver-controlled window refuses
//                                       manual interaction, so capture cannot
//                                       happen through this harness.
//
// If safaridriver is missing or remote automation is disabled, this exits 0
// with a SKIP line instead of failing — it is opt-in tooling, not a gate.
//
// Why this exists: Safari's WebGPU rejected the app's WGSL module (uniform
// array stride), returning all-zero merge output while Chrome worked, and
// Safari pinch-to-zoom behaves differently (gesture* events + fractional
// ctrl+wheel deltas). These probes isolate WebGPU and the app's pipeline in
// the Safari engine.
//
// Usage: node test/safari/run.mjs

import { createServer } from 'node:http';
import { spawn } from 'node:child_process';
import { existsSync } from 'node:fs';
import { readFile } from 'node:fs/promises';
import { extname, join, normalize } from 'node:path';
import { fileURLToPath } from 'node:url';
import { writeDNG } from '../../src/dng_writer.js';

const root = fileURLToPath(new URL('../..', import.meta.url));
const SAFARIDRIVER = '/usr/bin/safaridriver';
const DRIVER_PORT = 4445;
const HTTP_PORT = 8125;

if (!existsSync(SAFARIDRIVER)) {
  console.log('SKIP  Safari tests: safaridriver not found (macOS Safari required)');
  process.exit(0);
}

// ---- static server for the app (same pattern as test/e2e.inspector.mjs) ----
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
});

// ---- minimal W3C WebDriver client over fetch (no new dependency) ----
let driverProc = null;
let base = null; // e.g. http://127.0.0.1:4445/wd/hub
let sessionId = null;

async function driverFetch(path, { method = 'GET', body = null } = {}) {
  const res = await fetch(`${base}${path}`, {
    method,
    headers: { 'Content-Type': 'application/json' },
    body: body === null ? undefined : JSON.stringify(body),
  });
  const text = await res.text();
  let json = null;
  try { json = JSON.parse(text); } catch { /* non-JSON */ }
  if (!res.ok) {
    const msg = json?.value?.message || json?.message || text.slice(0, 300);
    throw new Error(`WebDriver ${method} ${path} -> HTTP ${res.status}: ${msg}`);
  }
  return json;
}

async function waitForStatus(timeoutMs = 15000) {
  const t0 = Date.now();
  while (Date.now() - t0 < timeoutMs) {
    // safaridriver serves at /wd/hub on some versions, / on others — probe both
    for (const candidate of [`http://127.0.0.1:${DRIVER_PORT}/wd/hub`, `http://127.0.0.1:${DRIVER_PORT}`]) {
      try {
        const res = await fetch(`${candidate}/status`);
        if (res.ok) { base = candidate; return true; }
      } catch { /* not up yet */ }
    }
    await new Promise((r) => setTimeout(r, 250));
  }
  return false;
}

async function exec(script, args = []) {
  const json = await driverFetch(`/session/${sessionId}/execute/sync`, {
    method: 'POST', body: { script, args },
  });
  return json?.value;
}

async function waitForScript(script, { timeoutMs = 120000, label = 'condition' } = {}) {
  const t0 = Date.now();
  let lastErr = null;
  while (Date.now() - t0 < timeoutMs) {
    try {
      if (await exec(script)) return true;
    } catch (err) { lastErr = err; }
    await new Promise((r) => setTimeout(r, 500));
  }
  throw new Error(`timed out waiting for ${label}${lastErr ? ` (last error: ${lastErr.message})` : ''}`);
}

let failures = 0;
const check = (label, ok, detail = '') => {
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${label}${detail ? ` — ${detail}` : ''}`);
  if (!ok) failures++;
};
const skip = (label, detail = '') => console.log(`SKIP  ${label}${detail ? ` — ${detail}` : ''}`);

// ---- synthetic burst (mirrors test/e2e.inspector.mjs fixtures) ----
async function syntheticBurstBase64() {
  const W = 256, H = 256, BLACK = [200, 204, 200, 206], WHITE = 4000;
  const texture = (x, y) => {
    const detail = (Math.sin(x * 127.1 + y * 311.7) * 43758.5453) % 1;
    return Math.min(WHITE - 260, Math.round(80 + 3.0 * x + 2.0 * y + 10 * Math.sin(x * 0.35) * Math.cos(y * 0.3) + 150 * detail));
  };
  const mkPixels = (dx = 0, dy = 0) => {
    const pixels = new Uint16Array(W * H);
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      const cell = (y % 2) * 2 + (x % 2);
      const xs = Math.min(Math.max(x - dx, 0), W - 1), ys = Math.min(Math.max(y - dy, 0), H - 1);
      pixels[y * W + x] = BLACK[cell] + texture(xs, ys);
    }
    return pixels;
  };
  const opts = {
    width: W, height: H, blackLevel: BLACK, whiteLevel: WHITE, cfa: [0, 1, 1, 2],
    colorMatrix: [0.9505, 0, -0.0006, 0.3181, 0.7288, 0.0248, 0.0447, -0.0178, 0.9622],
    orientation: 1, make: 'TestCam', model: 'PoC-1', whiteBalance: [2.1, 1, 1.9, 1],
    exif: { exposureTime: 0.032, iso: 25, fNumber: 4, focalLength: 50, captureTime: '2024-06-01T12:00:00Z' },
  };
  const bursts = {
    'a_ref.dng': mkPixels(),
    'b_shifted.dng': mkPixels(4, 2),
    'c_identical.dng': mkPixels(),
    'd_subject.dng': mkPixels(),
  };
  return Object.fromEntries(await Promise.all(Object.entries(bursts).map(async ([name, pixels]) => [
    name, Buffer.from(await writeDNG(pixels, opts, { thumbnail: null })).toString('base64'),
  ])));
}

async function main() {
  await new Promise((r) => server.listen(HTTP_PORT, r));

  driverProc = spawn(SAFARIDRIVER, ['-p', String(DRIVER_PORT)], { stdio: ['ignore', 'pipe', 'pipe'] });
  let driverLog = '';
  driverProc.stdout?.on('data', (d) => { driverLog += d; });
  driverProc.stderr?.on('data', (d) => { driverLog += d; });

  if (!(await waitForStatus())) {
    skip('Safari tests: safaridriver did not come up', driverLog.trim().slice(0, 200));
    return;
  }

  // session creation fails when remote automation is off — treat as SKIP
  try {
    const json = await driverFetch('/session', {
      method: 'POST',
      body: { capabilities: { alwaysMatch: { browserName: 'safari' } } },
    });
    sessionId = json?.value?.sessionId || json?.sessionId;
    if (!sessionId) throw new Error('no sessionId in response');
  } catch (err) {
    skip('Safari tests: could not create a Safari session (enable Develop → Allow Remote Automation)', err.message.slice(0, 200));
    return;
  }

  const url = `http://127.0.0.1:${HTTP_PORT}/`;
  await driverFetch(`/session/${sessionId}/url`, { method: 'POST', body: { url } });
  // give the module script a moment to run
  await waitForScript(`return !!document.getElementById('fileInput')`, { timeoutMs: 30000, label: 'app shell' }).catch(() => {});

  // ---- 1. WebGPU probe: presence, limits, storage-buffer compute round-trip ----
  const gpu = await exec(`return (async () => {
    const out = { hasGpu: !!navigator.gpu };
    if (!out.hasGpu) return out;
    try {
      const adapter = await navigator.gpu.requestAdapter();
      out.hasAdapter = !!adapter;
      if (!adapter) return out;
      out.info = adapter.info ? { vendor: adapter.info.vendor, architecture: adapter.info.architecture, device: adapter.info.device, description: adapter.info.description } : null;
      const device = await adapter.requestDevice();
      const L = device.limits;
      out.limits = {
        maxBufferSize: L.maxBufferSize,
        maxStorageBufferBindingSize: L.maxStorageBufferBindingSize,
        maxBindGroups: L.maxBindGroups,
        maxStorageBuffersPerShaderStage: L.maxStorageBuffersPerShaderStage,
        maxComputeWorkgroupSizeX: L.maxComputeWorkgroupSizeX,
        maxComputeInvocationsPerWorkgroup: L.maxComputeInvocationsPerWorkgroup,
        maxTextureDimension2D: L.maxTextureDimension2D,
      };
      const errors = [];
      device.addEventListener('uncapturederror', (e) => errors.push(String(e.error?.message || e.error)));
      const N = 1024;
      const src = new Float32Array(N).map((_, i) => i + 1);
      const srcBuf = device.createBuffer({ size: N * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      const dstBuf = device.createBuffer({ size: N * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
      const stageBuf = device.createBuffer({ size: N * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      device.queue.writeBuffer(srcBuf, 0, src);
      const module = device.createShaderModule({ code: \`
        @group(0) @binding(0) var<storage, read> src: array<f32>;
        @group(0) @binding(1) var<storage, read_write> dst: array<f32>;
        @compute @workgroup_size(64)
        fn main(@builtin(global_invocation_id) id: vec3<u32>) { dst[id.x] = src[id.x] * 2.0 + 1.0; }\` });
      const pipeline = device.createComputePipeline({ layout: 'auto', compute: { module, entryPoint: 'main' } });
      const bind = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [
        { binding: 0, resource: { buffer: srcBuf } },
        { binding: 1, resource: { buffer: dstBuf } },
      ] });
      const enc = device.createCommandEncoder();
      const pass = enc.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bind);
      pass.dispatchWorkgroups(Math.ceil(N / 64));
      pass.end();
      enc.copyBufferToBuffer(dstBuf, 0, stageBuf, 0, N * 4);
      device.queue.submit([enc.finish()]);
      await stageBuf.mapAsync(GPUMapMode.READ);
      const got = new Float32Array(stageBuf.getMappedRange().slice(0));
      stageBuf.unmap();
      out.roundtripFirst = [...got.slice(0, 4)];
      out.roundtripMaxErr = Math.max(...[...got].map((v, i) => Math.abs(v - ((i + 1) * 2 + 1))));
      out.errors = errors;
    } catch (err) {
      out.error = String(err?.stack || err).slice(0, 500);
    }
    return out;
  })()`);

  console.log('GPU probe:', JSON.stringify(gpu, null, 1)?.slice(0, 2500));
  check('Safari exposes WebGPU adapter+device', !!gpu?.hasGpu && !!gpu?.hasAdapter && !gpu?.error,
    gpu?.error || '');
  check('Safari storage-buffer compute round-trip returns written values',
    Array.isArray(gpu?.roundtripFirst) && gpu.roundtripFirst[0] === 3 && gpu.roundtripFirst[3] === 9
      && gpu.roundtripMaxErr === 0 && (gpu.errors?.length ?? 0) === 0,
    `first=${JSON.stringify(gpu?.roundtripFirst)} maxErr=${gpu?.roundtripMaxErr} errors=${JSON.stringify(gpu?.errors)}`);

  // ---- 1b. app WGSL module compilation (a rejected module makes every
  // pipeline a silent no-op in Safari: buffers stay at their zero init) ----
  const compileInfo = await exec(`return (async () => {
    const { WGSL } = await import('/src/kernels.js');
    const adapter = await navigator.gpu.requestAdapter();
    const device = await adapter.requestDevice();
    const module = device.createShaderModule({ code: WGSL });
    const info = await module.getCompilationInfo();
    const trunc = (s) => String(s).slice(0, 400);
    const shape = (m) => ({ type: m.type, lineNum: m.lineNum, linePos: m.linePos, message: trunc(m.message) });
    return {
      messages: info.messages.map(shape),
      errors: info.messages.filter((m) => m.type === 'error').length,
    };
  })()`);
  console.log('app WGSL compilation:', JSON.stringify(compileInfo, null, 1)?.slice(0, 3000));
  check('app WGSL module compiles clean in Safari',
    (compileInfo?.errors ?? 1) === 0,
    `${compileInfo?.errors} error(s): ${compileInfo?.messages?.filter((m) => m.type === 'error').map((m) => `L${m.lineNum}:${m.linePos} ${m.message}`).join(' | ').slice(0, 600)}`);

  // ---- 2. synthetic burst through the real UI (inspect-first, then merge) ----
  const filesB64 = await syntheticBurstBase64();
  await exec(`localStorage.setItem('burst-photo-web-settings-v1', JSON.stringify({ inspectFirst: true, scrollToZoom: true }));
    document.getElementById('autoDownload').checked = false;
    return true;`);
  await driverFetch(`/session/${sessionId}/url`, { method: 'POST', body: { url } });
  await waitForScript(`return !!document.getElementById('fileInput')`, { timeoutMs: 30000, label: 'app shell after reload' }).catch(() => {});
  await exec(`{
    document.getElementById('autoDownload').checked = false;
    document.getElementById('inspectFirst').checked = true;
    const files = JSON.parse(JSON.stringify(arguments[0]));
    const toBytes = (b64) => Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
    const dt = new DataTransfer();
    for (const [name, b64] of Object.entries(files)) {
      dt.items.add(new File([toBytes(b64)], name, { type: 'image/x-adobe-dng' }));
    }
    const input = document.getElementById('fileInput');
    input.files = dt.files;
    input.dispatchEvent(new Event('change', { bubbles: true }));
    return true;
  }`, [filesB64]);

  await waitForScript(
    `return !document.getElementById('inspectorPane').hidden && document.querySelectorAll('.insp-row').length === 4`,
    { timeoutMs: 180000, label: 'inspector with 4 rows' });
  // let the first renders + calibration settle a bit
  await new Promise((r) => setTimeout(r, 3000));

  const inspection = await exec(`return (async () => {
    const insp = window.__inspector;
    if (!insp) return { error: 'no inspector' };
    const session = insp.session;
    const texelSum = () => {
      let s = 0;
      for (const f of session.frameList) if (f.texels) for (let i = 0; i < f.texels.length; i++) s += Math.abs(f.texels[i]);
      return s;
    };
    const renderStats = async (mode) => {
      const idx = session.frameList.find((f) => !f.isRef)?.idx ?? 0;
      const { bitmap } = await session.renderFrame(idx, { mode, outWidth: 64, outHeight: 64, alignmentScale: session.alignmentScale });
      let nonzero = 0, sum = 0;
      for (let i = 0; i < bitmap.rgba.length; i += 4) { if (bitmap.rgba[i] + bitmap.rgba[i+1] + bitmap.rgba[i+2] > 0) nonzero++; sum += bitmap.rgba[i]; }
      return { nonzero, total: bitmap.rgba.length / 4, sum };
    };
    return {
      texelAbsSum: texelSum(),
      alignment: await renderStats('alignment'),
      original: await renderStats('original'),
      warped: await renderStats('warped'),
    };
  })()`);

  console.log('inspection:', JSON.stringify(inspection)?.slice(0, 1200));
  check('inspection alignment texels are non-zero',
    (inspection?.texelAbsSum ?? 0) > 0, `texelAbsSum=${inspection?.texelAbsSum}`);
  check('alignment view renders non-black',
    (inspection?.alignment?.nonzero ?? 0) > 0, JSON.stringify(inspection?.alignment));
  check('original view renders non-black (control)',
    (inspection?.original?.nonzero ?? 0) > 0, JSON.stringify(inspection?.original));
  check('warped view renders non-black',
    (inspection?.warped?.nonzero ?? 0) > 0, JSON.stringify(inspection?.warped));

  // merge via the action button and inspect the merged pixels themselves
  await exec(`document.getElementById('actionBtn').click(); return true;`);
  await waitForScript(
    `return !!window.__inspector?.mergedResult && !document.getElementById('inspectorPane').hidden`,
    { timeoutMs: 180000, label: 'merged result' });
  await new Promise((r) => setTimeout(r, 2000));
  const merged = await exec(`return (async () => {
    const insp = window.__inspector;
    const m = insp?.mergedResult;
    if (!m) return { error: 'no merged result' };
    let nonzero = 0, max = 0, sum = 0;
    for (let i = 0; i < m.pixels.length; i++) { if (m.pixels[i]) nonzero++; if (m.pixels[i] > max) max = m.pixels[i]; sum += m.pixels[i]; }
    const session = insp.session;
    const idx = session.frameList.find((f) => !f.isRef)?.idx ?? 0;
    const mv = await session.renderFrame(idx, { mode: 'merged', outWidth: 64, outHeight: 64, alignmentScale: session.alignmentScale });
    let lit = 0;
    for (let i = 0; i < mv.bitmap.rgba.length; i += 4) if (mv.bitmap.rgba[i] + mv.bitmap.rgba[i+1] + mv.bitmap.rgba[i+2] > 0) lit++;
    return {
      width: m.width, height: m.height, count: m.count, downloadName: m.downloadName,
      nonzero, total: m.pixels.length, max, mean: sum / m.pixels.length,
      mergedViewLit: lit, mergedViewTotal: mv.bitmap.rgba.length / 4,
    };
  })()`);
  console.log('merged:', JSON.stringify(merged)?.slice(0, 1200));
  check('merged pixels are non-zero',
    (merged?.nonzero ?? 0) > 0 && (merged?.max ?? 0) > 0,
    `nonzero=${merged?.nonzero}/${merged?.total} max=${merged?.max}`);
  check('merged view renders non-black',
    (merged?.mergedViewLit ?? 0) > 0, `${merged?.mergedViewLit}/${merged?.mergedViewTotal}`);

  // zoom badge = true magnification (100% = 1 image px per device px; dpr matters here)
  const zoomPct = await exec(`return (() => {
    const insp = window.__inspector;
    const holder = document.getElementById('inspCanvasHolder');
    const badge = document.getElementById('inspZoomBadge');
    const wrap = document.getElementById('inspImageWrap');
    const imgW = insp.state.mode === 'merged' && insp.mergedResult ? insp.mergedResult.width : insp.session.width;
    const b = badge.getBoundingClientRect(), w = wrap.getBoundingClientRect();
    const ov = document.getElementById('inspOverlay');
    return {
      text: badge.textContent, dpr: window.devicePixelRatio || 1,
      expected: Math.round(holder.clientWidth / imgW * (window.devicePixelRatio || 1) * 100),
      parentId: badge.parentElement?.id,
      rightGap: (w.left + wrap.clientWidth) - b.right,
      bottomGap: (w.top + wrap.clientHeight) - b.bottom,
      overlayParentId: ov.parentElement?.id,
      clipOverflow: getComputedStyle(ov.parentElement).overflow,
    };
  })()`);
  check('zoom badge shows true magnification % (device px, incl. retina dpr)',
    Math.abs(parseFloat(zoomPct?.text) - zoomPct?.expected) <= Math.max(2, zoomPct.expected * 0.03),
    JSON.stringify(zoomPct));
  check('zoom badge pinned to viewer bottom-right as sibling of the scroller',
    zoomPct?.parentId === 'inspMain'
      && Math.abs(zoomPct.rightGap - 10) <= 1.5 && Math.abs(zoomPct.bottomGap - 10) <= 1.5
      && zoomPct.overlayParentId === 'inspOverlayClip' && zoomPct.clipOverflow === 'hidden',
    JSON.stringify(zoomPct));

  // ---- 3. pinch/wheel handling with synthetic events (real pinch stream: recorder.mjs) ----
  const wheelModes = await exec(`return (async () => {
    const insp = window.__inspector;
    const ov = document.getElementById('inspOverlay');
    const r = ov.getBoundingClientRect();
    const dispatchWheel = (opts) => {
      const ev = new WheelEvent('wheel', { bubbles: true, cancelable: true, clientX: r.left + r.width / 2, clientY: r.top + r.height / 2, ...opts });
      ov.dispatchEvent(ev);
      return { prevented: ev.defaultPrevented, ctrlKey: ev.ctrlKey, deltaY: ev.deltaY, deltaMode: ev.deltaMode, zoom: insp.state.zoom };
    };
    insp.setZoom(1);
    // wheel zoom previews during the burst and commits ~150ms after the last tick
    const dispatchZoom = async (opts) => {
      const r0 = dispatchWheel(opts);
      await new Promise((res) => setTimeout(res, 250));
      return { ...r0, zoom: insp.state.zoom };
    };
    const plain = await dispatchZoom({ deltaY: -120 });
    insp.setZoom(1);
    const ctrl = await dispatchZoom({ deltaY: -60, ctrlKey: true });
    insp.setZoom(1);
    // Safari gesture events (synthetic stand-ins carrying scale/coords)
    const fire = (type, scale) => {
      const ev = new Event(type, { bubbles: true, cancelable: true });
      if (scale !== undefined) ev.scale = scale;
      Object.assign(ev, { clientX: r.left + r.width / 2, clientY: r.top + r.height / 2 });
      ov.dispatchEvent(ev);
      return ev.defaultPrevented;
    };
    const badgeBefore = document.getElementById('inspZoomBadge').textContent;
    const preventedStart = fire('gesturestart');
    fire('gesturechange', 2.5);
    const badgeDuring = document.getElementById('inspZoomBadge').textContent; // debug off: unchanged
    const duringGesture = insp.state.zoom; // deferred until gestureend…
    const transformDuring = document.getElementById('inspCanvasHolder').style.transform; // …previewed via transform
    ov.dispatchEvent(new WheelEvent('wheel', { bubbles: true, cancelable: true, ctrlKey: true, deltaY: -40, clientX: r.left + r.width / 2, clientY: r.top + r.height / 2 }));
    const wheelDuringGesture = insp.state.zoom;
    fire('gestureend');
    const gestureZoom = insp.state.zoom;
    // touchscreen pinch (Pointer Events): startZoom × current/initial distance
    const firePointer = (type, id, x, y) => ov.dispatchEvent(new PointerEvent(type, {
      bubbles: true, cancelable: true, pointerId: id, pointerType: 'touch', clientX: x, clientY: y,
    }));
    insp.setZoom(1);
    firePointer('pointerdown', 11, r.left + r.width / 2 - 50, r.top + r.height / 2);
    firePointer('pointerdown', 12, r.left + r.width / 2 + 50, r.top + r.height / 2);
    firePointer('pointermove', 12, r.left + r.width / 2 + 150, r.top + r.height / 2);
    const touchPinchZoom = insp.state.zoom;
    firePointer('pointerup', 12, r.left + r.width / 2 + 150, r.top + r.height / 2);
    firePointer('pointerup', 11, r.left + r.width / 2 - 50, r.top + r.height / 2);
    insp.setZoom(1);
    return { plain, ctrl, preventedStart, duringGesture, transformDuring, gestureZoom, wheelDuringGesture, touchPinchZoom, badgeBefore, badgeDuring };
  })()`);
  console.log('wheel/gesture:', JSON.stringify(wheelModes)?.slice(0, 1200));
  check('plain wheel zooms (scroll-to-zoom on)', wheelModes?.plain?.zoom > 1 && wheelModes.plain.prevented === true);
  check('ctrl+wheel zooms', wheelModes?.ctrl?.zoom > 1 && wheelModes.ctrl.prevented === true);
  check('gesture events preview via transform, apply start × scale at gestureend, suppress ctrl+wheel',
    wheelModes?.preventedStart === true && wheelModes.duringGesture === 1
      && wheelModes.transformDuring === 'scale(2.5)'
      && wheelModes.wheelDuringGesture === 1 && wheelModes.gestureZoom === 2.5
      && wheelModes.touchPinchZoom === 2
      && wheelModes.badgeDuring === wheelModes.badgeBefore,
    JSON.stringify(wheelModes));

  // gesture preview at cropped zoom swaps in a full-frame bitmap (the crop
  // canvas alone would reveal black holder area when scaled down)
  const cropPreview = await exec(`return (async () => {
    const insp = window.__inspector;
    const ov = document.getElementById('inspOverlay');
    const holder = document.getElementById('inspCanvasHolder');
    const preview = document.getElementById('inspPreviewCanvas');
    const r = ov.getBoundingClientRect();
    const fire = (type, scale) => {
      const ev = new Event(type, { bubbles: true, cancelable: true });
      if (scale !== undefined) ev.scale = scale;
      Object.assign(ev, { clientX: r.left + r.width / 2, clientY: r.top + r.height / 2 });
      ov.dispatchEvent(ev);
    };
    insp.setZoom(4, { clientX: r.left + 100, clientY: r.top + 100 });
    for (let i = 0; i < 60 && !insp._renderedCrop; i++) await new Promise((res) => setTimeout(res, 100));
    const cropped = !!insp._renderedCrop;
    if (!insp.state.roi) insp.setRoi({ x0: 0.25, y0: 0.25, x1: 0.75, y1: 0.75 });
    fire('gesturestart', 1);
    // zoom out first: box edges outside at gesture start must paint during preview
    fire('gesturechange', 0.25);
    const wrapEl = document.getElementById('inspImageWrap');
    const full0 = insp.fittedRect();
    const rect0 = { x: full0.x - wrapEl.scrollLeft, y: full0.y - wrapEl.scrollTop, w: full0.w, h: full0.h };
    const pvx = r.width / 2, pvy = r.height / 2;
    const prect = { x: pvx + (rect0.x - pvx) * 0.25, y: pvy + (rect0.y - pvy) * 0.25, w: rect0.w * 0.25, h: rect0.h * 0.25 };
    const roiNow = insp.state.roi;
    const ex = prect.x + roiNow.x0 * prect.w;
    const ey = prect.y + ((roiNow.y0 + roiNow.y1) / 2) * prect.h;
    const dprOv = Math.min(window.devicePixelRatio || 1, 2);
    const ovCtx = ov.getContext('2d');
    let edgeAlpha = 0;
    for (let dy = -2; dy <= 2; dy++) for (let dx = -2; dx <= 2; dx++) {
      edgeAlpha = Math.max(edgeAlpha, ovCtx.getImageData(Math.round(ex * dprOv) + dx, Math.round(ey * dprOv) + dy, 1, 1).data[3]);
    }
    fire('gesturechange', 2);
    const immediateTransform = holder.style.transform; // preview must not wait for the swap
    for (let i = 0; i < 60 && preview.style.display !== 'block'; i++) await new Promise((res) => setTimeout(res, 100));
    const swapped = {
      display: preview.style.display, w: preview.width, transform: holder.style.transform,
      centerAlpha: preview.width > 1 ? preview.getContext('2d').getImageData(preview.width >> 1, preview.height >> 1, 1, 1).data[3] : 0,
    };
    fire('gestureend');
    const after = { zoom: insp.state.zoom, display: preview.style.display, transform: holder.style.transform };
    insp.setZoom(1);
    return { cropped, immediateTransform, swapped, after, edgeAlpha };
  })()`);
  check('gesture at cropped zoom previews with full-frame bitmap, clears at end',
    cropPreview?.cropped && cropPreview.edgeAlpha > 0 && cropPreview.immediateTransform === 'scale(2)'
      && cropPreview.swapped?.display === 'block' && cropPreview.swapped?.w > 0
      && cropPreview.swapped?.centerAlpha > 0 && cropPreview.swapped?.transform === 'scale(2)'
      && cropPreview.after?.zoom === 8 && cropPreview.after?.display === 'none' && cropPreview.after?.transform === '',
    JSON.stringify(cropPreview));

  // NOTE: recording a REAL trackpad pinch cannot happen through this
  // harness — a driver-controlled Safari window refuses manual interaction
  // ("stop the current automated test session"). Use the recorder instead:
  // npm run safari:pinch-capture (test/safari/recorder.mjs).
}

main()
  .catch((err) => {
    console.log('FAIL  Safari test crashed —', String(err?.stack || err).slice(0, 1200));
    failures++;
  })
  .finally(async () => {
    try { if (sessionId) await driverFetch(`/session/${sessionId}`, { method: 'DELETE' }); } catch { /* ignore */ }
    try { driverProc?.kill(); } catch { /* ignore */ }
    try { server.close(); } catch { /* ignore */ }
    console.log(failures === 0 ? '\nSAFARI TESTS PASSED (or skipped)' : `\n${failures} SAFARI CHECK(S) FAILED`);
    process.exit(failures === 0 ? 0 : 1);
  });
