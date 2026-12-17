// Regression test for the comparison page's viewer (compare/index.html):
// its scrolling/zooming must behave like the inspector's (src/inspector.js) —
// wheel-zoom at the cursor with the settle-commit preview, ctrl+wheel /
// Safari-gesture / touch pinch, scroll-to-scroll when "Scroll wheel zooms"
// is off, one-finger touch pan of the zoomed image, mouse drag pan,
// double-click reset, centre-preserving resizes, and synced grid panes.
//
// Usage: node test/compare.zoom.mjs   (starts its own server on :8141, headless)
// Requires: Google Chrome at the default macOS path (override via CHROME_BIN).

import { createServer } from 'node:http';
import { readFile } from 'node:fs/promises';
import { extname, join, normalize } from 'node:path';
import { fileURLToPath } from 'node:url';
import { launchTestBrowser } from './browser.mjs';

const root = fileURLToPath(new URL('..', import.meta.url));
const port = 8141;
const MIME = {
  '.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8', '.json': 'application/json; charset=utf-8',
  '.png': 'image/png', '.jpg': 'image/jpeg', '.avif': 'image/avif', '.mp4': 'video/mp4',
};
const server = createServer(async (req, res) => {
  try {
    let p = decodeURIComponent(new URL(req.url, 'http://x').pathname);
    if (p.endsWith('/')) p += 'index.html';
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
const pageErrors = [];

const browser = await launchTestBrowser({ windowSize: [1280, 900] });
try {
  const page = await browser.newPage();
  page.on('pageerror', (e) => pageErrors.push(String(e).slice(0, 300)));
  await page.setViewport({ width: 1280, height: 900 });
  await page.goto(`http://localhost:${port}/compare/index.html`, { waitUntil: 'load' });
  await page.waitForFunction(() =>
    typeof singlePane !== 'undefined' && singlePane && document.getElementById('holder').clientWidth > 0,
  { timeout: 15000 });
  await new Promise((r) => setTimeout(r, 800)); // let images/layout settle

  check('fit: holder fits the wrap at zoom 1 with no scroll',
    await page.evaluate(() => {
      const w = document.getElementById('wrap'), h = document.getElementById('holder');
      return state.zoom === 1 && h.clientWidth <= w.clientWidth && h.clientHeight <= w.clientHeight
        && w.scrollLeft === 0 && w.scrollTop === 0;
    }));

  // ---- real mouse wheel: transform preview commits after the settle ----
  {
    const box = await (await page.$('#wrap')).boundingBox();
    await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
    await page.mouse.wheel({ deltaY: -600 });
    await new Promise((r) => setTimeout(r, 450));
    const zoomed = await page.evaluate(() => {
      const w = document.getElementById('wrap'), h = document.getElementById('holder');
      const expected = Math.round(h.clientWidth / scene().width * (window.devicePixelRatio || 1) * 100);
      return {
        zoom: state.zoom, holderW: h.clientWidth, wrapW: w.clientWidth,
        badge: document.getElementById('zoomBadge').textContent, expected,
        transform: h.style.transform,
      };
    });
    const badgePct = parseFloat(zoomed.badge);
    check('real wheel zooms (settled commit), holder overflows, badge shows true %',
      zoomed.zoom > 2 && zoomed.holderW > zoomed.wrapW && zoomed.transform === ''
      && Math.abs(badgePct - zoomed.expected) <= Math.max(2, zoomed.expected * 0.03),
      JSON.stringify(zoomed));
    await page.evaluate(() => singlePane.setZoom(1));
    await new Promise((r) => setTimeout(r, 150));
  }

  // ---- wheel modes (synthetic, dispatched on the image like a user wheel) ----
  const wheelModes = await page.evaluate(async () => {
    const img = document.getElementById('imgA');
    const w = document.getElementById('wrap');
    const r = w.getBoundingClientRect();
    const dispatch = (opts) => {
      const e = new WheelEvent('wheel', {
        bubbles: true, cancelable: true,
        clientX: r.left + r.width / 2, clientY: r.top + r.height / 2, ...opts,
      });
      img.dispatchEvent(e);
      return { prevented: e.defaultPrevented };
    };
    const dispatchZoom = async (opts) => {
      const p = dispatch(opts);
      await new Promise((res) => setTimeout(res, 300)); // settle commit
      return { ...p, zoomAfter: state.zoom };
    };
    const ctl = document.getElementById('scrollToZoom');
    const setEnabled = (v) => { ctl.checked = v; ctl.dispatchEvent(new Event('change', { bubbles: true })); };
    singlePane.setZoom(1);
    const plainEnabled = await dispatchZoom({ deltaY: -120 });
    singlePane.setZoom(1);
    // Firefox mouse wheels: deltaMode 1 (lines, ~3/notch) must zoom like px
    const lineMode = await dispatchZoom({ deltaY: -3, deltaMode: 1 });
    singlePane.setZoom(1);
    setEnabled(false);
    const plainDisabled = dispatch({ deltaY: 240 });
    const pinchDisabled = await dispatchZoom({ deltaY: -60, ctrlKey: true });
    singlePane.setZoom(3);
    const before = { x: w.scrollLeft, y: w.scrollTop };
    const panDisabled = dispatch({ deltaX: 120, deltaY: 120 });
    const after = { x: w.scrollLeft, y: w.scrollTop };
    singlePane.setZoom(1);
    setEnabled(true);
    const pinchEnabled = await dispatchZoom({ deltaY: -60, ctrlKey: true });
    singlePane.setZoom(1);
    return { plainEnabled, plainDisabled, pinchDisabled, pinchEnabled, panDisabled, before, after, lineMode };
  });
  check('wheel: plain zooms only when enabled, ctrl-wheel (pinch) always zooms',
    wheelModes.plainEnabled.prevented && wheelModes.plainEnabled.zoomAfter > 1
    && !wheelModes.plainDisabled.prevented
    && wheelModes.pinchDisabled.prevented && wheelModes.pinchDisabled.zoomAfter > 1
    && wheelModes.pinchEnabled.prevented && wheelModes.pinchEnabled.zoomAfter > 1,
    JSON.stringify(wheelModes));
  check('wheel: deltaMode=1 (lines) zoom is not negligible', wheelModes.lineMode.zoomAfter > 1.05,
    JSON.stringify(wheelModes.lineMode));
  check('wheel option off: plain wheel pans the zoomed viewer',
    wheelModes.panDisabled.prevented && wheelModes.after.y > wheelModes.before.y
    && wheelModes.after.x > wheelModes.before.x,
    JSON.stringify(wheelModes.panDisabled));

  // ---- Safari gesture pinch: preview during, commit at gestureend ----
  const gesture = await page.evaluate(async () => {
    const w = document.getElementById('wrap');
    const r = w.getBoundingClientRect();
    const img = document.getElementById('imgA');
    const fire = (type, scale) => {
      const e = new Event(type, { bubbles: true, cancelable: true });
      if (scale !== undefined) e.scale = scale;
      Object.assign(e, { clientX: r.left + r.width / 2, clientY: r.top + r.height / 2 });
      img.dispatchEvent(e);
      return e.defaultPrevented;
    };
    singlePane.setZoom(1);
    const preventedStart = fire('gesturestart');
    fire('gesturechange', 2);
    const during = { zoom: state.zoom, transform: document.getElementById('holder').style.transform };
    img.dispatchEvent(new WheelEvent('wheel', {
      bubbles: true, cancelable: true, ctrlKey: true, deltaY: -40,
      clientX: r.left + r.width / 2, clientY: r.top + r.height / 2,
    }));
    const afterWheelDuring = state.zoom;
    fire('gesturechange', 3);
    fire('gestureend');
    const after = { zoom: state.zoom, transform: document.getElementById('holder').style.transform };
    singlePane.setZoom(1);
    return { preventedStart, during, afterWheelDuring, after };
  });
  check('Safari gesture pinch previews via transform, commits start×scale at gestureend',
    gesture.preventedStart && gesture.during.zoom === 1 && gesture.during.transform === 'scale(2)'
    && gesture.afterWheelDuring === 1 && gesture.after.zoom === 3 && gesture.after.transform === '',
    JSON.stringify(gesture));

  // ---- touch pinch, one-finger touch pan (zoomed), synthetic mouse pan ----
  const touch = await page.evaluate(async () => {
    const w = document.getElementById('wrap');
    const r = w.getBoundingClientRect();
    const img = document.getElementById('imgA');
    const fire = (type, id, x, y, ptype = 'touch') => img.dispatchEvent(new PointerEvent(type, {
      bubbles: true, cancelable: true, pointerId: id, pointerType: ptype, clientX: x, clientY: y,
      button: 0, isPrimary: id === 11,
    }));
    const pcx = r.left + r.width / 2, pcy = r.top + r.height / 2;
    singlePane.setZoom(1);
    fire('pointerdown', 11, pcx - 50, pcy);
    fire('pointerdown', 12, pcx + 50, pcy);
    fire('pointermove', 12, pcx + 150, pcy);
    const pinchZoom = state.zoom;
    fire('pointerup', 12, pcx + 150, pcy);
    fire('pointerup', 11, pcx - 50, pcy);
    // one finger pans the zoomed image (the inspector's panTouch;
    // regression: the pinch map's first entry used to block this)
    singlePane.setZoom(3);
    const before = { x: w.scrollLeft, y: w.scrollTop };
    fire('pointerdown', 21, pcx, pcy);
    fire('pointermove', 21, pcx - 80, pcy - 60);
    const duringPan = { x: w.scrollLeft, y: w.scrollTop };
    fire('pointerup', 21, pcx - 80, pcy - 60);
    // synthetic mouse drag pans too (and must not throw on capture)
    fire('pointerdown', 31, pcx, pcy, 'mouse');
    fire('pointermove', 31, pcx - 40, pcy - 30, 'mouse');
    const afterMouse = { x: w.scrollLeft, y: w.scrollTop };
    fire('pointerup', 31, pcx - 40, pcy - 30, 'mouse');
    singlePane.setZoom(1);
    return { pinchZoom, before, duringPan, afterMouse };
  });
  check('touch pinch zooms by finger-distance ratio', touch.pinchZoom === 2, JSON.stringify(touch.pinchZoom));
  check('one-finger touch pan scrolls the zoomed image',
    touch.duringPan.x >= touch.before.x + 70 && touch.duringPan.y >= touch.before.y + 50,
    JSON.stringify({ before: touch.before, duringPan: touch.duringPan }));
  check('mouse drag pan scrolls the zoomed image',
    touch.afterMouse.x >= touch.duringPan.x + 30 && touch.afterMouse.y >= touch.duringPan.y + 20,
    JSON.stringify({ duringPan: touch.duringPan, afterMouse: touch.afterMouse }));

  // ---- translated pinch: the content point caught between the fingers at
  // pinch start must stay between them as they spread AND translate ----
  const translated = await page.evaluate(async () => {
    const w = document.getElementById('wrap');
    const r = w.getBoundingClientRect();
    const img = document.getElementById('imgA');
    const fire = (type, id, x, y) => img.dispatchEvent(new PointerEvent(type, {
      bubbles: true, cancelable: true, pointerId: id, pointerType: 'touch', clientX: x, clientY: y, button: 0,
    }));
    singlePane.setZoom(1);
    const mid0 = { x: r.left + w.clientWidth / 2, y: r.top + w.clientHeight / 2 };
    const mid1 = { x: mid0.x + 70, y: mid0.y + 40 };
    const fracBefore = singlePane.contentFractionsAt(mid0.x, mid0.y);
    fire('pointerdown', 41, mid0.x - 50, mid0.y);
    fire('pointerdown', 42, mid0.x + 50, mid0.y);
    fire('pointermove', 41, mid1.x - 150, mid1.y);
    fire('pointermove', 42, mid1.x + 150, mid1.y);
    const out = { zoom: state.zoom, fracBefore, fracAfter: singlePane.contentFractionsAt(mid1.x, mid1.y) };
    fire('pointerup', 41, mid1.x - 150, mid1.y);
    fire('pointerup', 42, mid1.x + 150, mid1.y);
    singlePane.setZoom(1);
    return out;
  });
  check('translated touch pinch: start pixel ends under the moved midpoint',
    Math.abs(translated.zoom - 3) < 0.05
    && Math.abs(translated.fracAfter.x - translated.fracBefore.x) < 0.01
    && Math.abs(translated.fracAfter.y - translated.fracBefore.y) < 0.01,
    JSON.stringify(translated));

  // translated Safari gesture: commit keeps the gesturestart pixel under
  // the final pinch point
  const gestureTranslated = await page.evaluate(async () => {
    const w = document.getElementById('wrap');
    const r = w.getBoundingClientRect();
    const img = document.getElementById('imgA');
    const fireG = (type, scale, x, y) => {
      const e = new Event(type, { bubbles: true, cancelable: true });
      if (scale !== undefined) e.scale = scale;
      Object.assign(e, { clientX: x, clientY: y });
      img.dispatchEvent(e);
    };
    singlePane.setZoom(1);
    const midA = { x: r.left + w.clientWidth / 2, y: r.top + w.clientHeight / 2 };
    const midB = { x: midA.x + 70, y: midA.y + 40 };
    const fracBefore = singlePane.contentFractionsAt(midA.x, midA.y);
    fireG('gesturestart', 1, midA.x, midA.y);
    fireG('gesturechange', 3, midB.x, midB.y);
    fireG('gestureend', undefined, midB.x, midB.y);
    const out = { zoom: state.zoom, fracBefore, fracAfter: singlePane.contentFractionsAt(midB.x, midB.y) };
    singlePane.setZoom(1);
    return out;
  });
  check('translated gesture pinch: start pixel ends under the final pinch point',
    Math.abs(gestureTranslated.zoom - 3) < 0.05
    && Math.abs(gestureTranslated.fracAfter.x - gestureTranslated.fracBefore.x) < 0.01
    && Math.abs(gestureTranslated.fracAfter.y - gestureTranslated.fracBefore.y) < 0.01,
    JSON.stringify(gestureTranslated));

  // gesture preview itself must translate with the moving pinch point
  // (otherwise the tracked commit at gestureend lands as a visible snap)
  const gesturePreview = await page.evaluate(async () => {
    const w = document.getElementById('wrap');
    const r = w.getBoundingClientRect();
    const img = document.getElementById('imgA');
    const fireG = (type, scale, x, y) => {
      const e = new Event(type, { bubbles: true, cancelable: true });
      if (scale !== undefined) e.scale = scale;
      Object.assign(e, { clientX: x, clientY: y });
      img.dispatchEvent(e);
    };
    singlePane.setZoom(1);
    const midA = { x: r.left + w.clientWidth / 2, y: r.top + w.clientHeight / 2 };
    const midB = { x: midA.x + 70, y: midA.y + 40 };
    const fracBefore = singlePane.contentFractionsAt(midA.x, midA.y);
    fireG('gesturestart', 1, midA.x, midA.y);
    fireG('gesturechange', 2, midB.x, midB.y);
    const transformDuring = document.getElementById('holder').style.transform;
    fireG('gesturechange', 3, midB.x, midB.y);
    fireG('gestureend', undefined, midB.x, midB.y);
    const out = {
      transformDuring, zoom: state.zoom, fracBefore,
      fracAfter: singlePane.contentFractionsAt(midB.x, midB.y),
      transformAfter: document.getElementById('holder').style.transform,
    };
    singlePane.setZoom(1);
    return out;
  });
  const gp = /translate\(([-\d.]+)px, ([-\d.]+)px\) scale\(([-\d.]+)\)/.exec(gesturePreview.transformDuring || '');
  check('gesture preview translates with the pinch point (no snap at gestureend)',
    !!gp && Math.abs(parseFloat(gp[1]) - 70) < 1 && Math.abs(parseFloat(gp[2]) - 40) < 1
    && Math.abs(parseFloat(gp[3]) - 2) < 0.01
    && gesturePreview.zoom === 3 && gesturePreview.transformAfter === ''
    && Math.abs(gesturePreview.fracAfter.x - gesturePreview.fracBefore.x) < 0.01
    && Math.abs(gesturePreview.fracAfter.y - gesturePreview.fracBefore.y) < 0.01,
    JSON.stringify(gesturePreview));

  // wheel burst with a moving cursor: preview translates, commit tracks
  const wheelMoving = await page.evaluate(async () => {
    const w = document.getElementById('wrap');
    const r = w.getBoundingClientRect();
    const img = document.getElementById('imgA');
    const ctl = document.getElementById('scrollToZoom');
    ctl.checked = true; ctl.dispatchEvent(new Event('change', { bubbles: true }));
    singlePane.setZoom(1);
    const midA = { x: r.left + w.clientWidth / 2, y: r.top + w.clientHeight / 2 };
    const midB = { x: midA.x + 60, y: midA.y + 30 };
    const fracBefore = singlePane.contentFractionsAt(midA.x, midA.y);
    const fireW = (x, y) => img.dispatchEvent(new WheelEvent('wheel', {
      bubbles: true, cancelable: true, clientX: x, clientY: y, deltaY: -600,
    }));
    fireW(midA.x, midA.y);
    fireW(midB.x, midB.y); // same burst (<150ms settle), cursor moved
    const transformDuring = document.getElementById('holder').style.transform;
    await new Promise((res) => setTimeout(res, 400)); // settle commit
    const out = {
      transformDuring, zoom: state.zoom, fracBefore,
      fracAfter: singlePane.contentFractionsAt(midB.x, midB.y),
    };
    singlePane.setZoom(1);
    return out;
  });
  const wp = /translate\(([-\d.]+)px, ([-\d.]+)px\) scale\(([-\d.]+)\)/.exec(wheelMoving.transformDuring || '');
  check('wheel burst with moving cursor: preview translates and commit tracks',
    !!wp && Math.abs(parseFloat(wp[1]) - 60) < 1 && Math.abs(parseFloat(wp[2]) - 30) < 1
    && Math.abs(parseFloat(wp[3]) - wheelMoving.zoom) < 0.05
    && Math.abs(wheelMoving.fracAfter.x - wheelMoving.fracBefore.x) < 0.01
    && Math.abs(wheelMoving.fracAfter.y - wheelMoving.fracBefore.y) < 0.01,
    JSON.stringify(wheelMoving));

  // dual-driver arbitration (iOS Safari fires BOTH touch-pointer events
  // and gesture* for one two-finger pinch): touch started first, so it
  // owns the gesture — the gesture stream must not preview or commit on
  // top of the touch-driven layout (that double-applied scale/translation
  // and snapped at gestureend)
  const dual = await page.evaluate(async () => {
    const w = document.getElementById('wrap');
    const r = w.getBoundingClientRect();
    const img = document.getElementById('imgA');
    const fireT = (type, id, x, y) => img.dispatchEvent(new PointerEvent(type, {
      bubbles: true, cancelable: true, pointerId: id, pointerType: 'touch', clientX: x, clientY: y, button: 0,
    }));
    const fireG = (type, scale, x, y) => {
      const e = new Event(type, { bubbles: true, cancelable: true });
      if (scale !== undefined) e.scale = scale;
      Object.assign(e, { clientX: x, clientY: y });
      img.dispatchEvent(e);
    };
    singlePane.setZoom(1);
    const mid0 = { x: r.left + w.clientWidth / 2, y: r.top + w.clientHeight / 2 };
    const mid1 = { x: mid0.x + 70, y: mid0.y + 40 };
    const fracBefore = singlePane.contentFractionsAt(mid0.x, mid0.y);
    fireT('pointerdown', 51, mid0.x - 50, mid0.y);
    fireT('pointerdown', 52, mid0.x + 50, mid0.y); // touch pinch owns (dist 100)
    fireG('gesturestart', 1, mid0.x, mid0.y); // suppressed: no preview
    fireG('gesturechange', 2, mid0.x + 30, mid0.y + 20);
    fireT('pointermove', 51, mid1.x - 150, mid1.y);
    fireT('pointermove', 52, mid1.x + 150, mid1.y); // touch zoom 3
    const transformDuring = document.getElementById('holder').style.transform;
    fireG('gesturechange', 3, mid1.x, mid1.y);
    fireT('pointermove', 51, mid1.x - 125, mid1.y);
    fireT('pointermove', 52, mid1.x + 125, mid1.y); // touch zoom 2.5 (both axes overflow)
    fireG('gestureend', undefined, mid1.x, mid1.y); // suppressed: no commit
    const out = {
      transformDuring, zoom: state.zoom, fracBefore,
      fracAfter: singlePane.contentFractionsAt(mid1.x, mid1.y),
    };
    fireT('pointerup', 51, mid1.x - 125, mid1.y);
    fireT('pointerup', 52, mid1.x + 125, mid1.y);
    singlePane.setZoom(1);
    return out;
  });
  check('dual-driver (touch+gesture): touch owns, no gesture preview/commit fight',
    dual.transformDuring === '' && Math.abs(dual.zoom - 2.5) < 0.05
    && Math.abs(dual.fracAfter.x - dual.fracBefore.x) < 0.01
    && Math.abs(dual.fracAfter.y - dual.fracBefore.y) < 0.01,
    JSON.stringify(dual));

  // handover: touch driver dies mid-gesture (pointercancel, as iOS does
  // when Safari recognises the gesture) → gesture driver takes over from
  // the current zoom/point with no jump, and commits tracked
  const handover = await page.evaluate(async () => {
    const w = document.getElementById('wrap');
    const r = w.getBoundingClientRect();
    const img = document.getElementById('imgA');
    const fireT = (type, id, x, y) => img.dispatchEvent(new PointerEvent(type, {
      bubbles: true, cancelable: true, pointerId: id, pointerType: 'touch', clientX: x, clientY: y, button: 0,
    }));
    const fireG = (type, scale, x, y) => {
      const e = new Event(type, { bubbles: true, cancelable: true });
      if (scale !== undefined) e.scale = scale;
      Object.assign(e, { clientX: x, clientY: y });
      img.dispatchEvent(e);
    };
    singlePane.setZoom(1);
    const mid0 = { x: r.left + w.clientWidth / 2, y: r.top + w.clientHeight / 2 };
    const mid1 = { x: mid0.x + 70, y: mid0.y + 40 };
    const fracBefore = singlePane.contentFractionsAt(mid0.x, mid0.y);
    fireT('pointerdown', 61, mid0.x - 50, mid0.y);
    fireT('pointerdown', 62, mid0.x + 50, mid0.y);
    fireG('gesturestart', 1, mid0.x, mid0.y); // suppressed (touch owns)
    fireG('gesturechange', 3, mid0.x, mid0.y); // tracked only
    fireT('pointermove', 61, mid0.x - 150, mid0.y);
    fireT('pointermove', 62, mid0.x + 150, mid0.y); // touch zoom 3
    fireT('pointercancel', 61, mid0.x - 150, mid0.y); // driver dies → handover (base 3 @ scale 3)
    fireT('pointercancel', 62, mid0.x + 150, mid0.y);
    fireG('gesturechange', 6, mid1.x, mid1.y); // prospective 3 * 6/3 = 6
    const transformDuring = document.getElementById('holder').style.transform;
    fireG('gestureend', undefined, mid1.x, mid1.y);
    const out = {
      transformDuring, zoom: state.zoom, fracBefore,
      fracAfter: singlePane.contentFractionsAt(mid1.x, mid1.y),
    };
    singlePane.setZoom(1);
    return out;
  });
  const hp = /translate\(([-\d.]+)px, ([-\d.]+)px\) scale\(([-\d.]+)\)/.exec(handover.transformDuring || '');
  check('handover: pointercancel mid-gesture hands over to gesture driver seamlessly',
    !!hp && Math.abs(parseFloat(hp[1]) - 70) < 1 && Math.abs(parseFloat(hp[2]) - 40) < 1
    && Math.abs(parseFloat(hp[3]) - 2) < 0.05
    && Math.abs(handover.zoom - 6) < 0.05
    && Math.abs(handover.fracAfter.x - handover.fracBefore.x) < 0.01
    && Math.abs(handover.fracAfter.y - handover.fracBefore.y) < 0.01,
    JSON.stringify(handover));

  // ---- real-input pinch (CDP touch / ctrl-wheel through the browser's own
  // gesture pipeline — synthetic PointerEvents bypass touch-action and
  // pointercancel handling, so these go through Input.dispatchTouchEvent /
  // dispatchMouseEvent like a user's fingers/trackpad) ----
  {
    const cdp = await page.target().createCDPSession();
    await cdp.send('Emulation.setTouchEmulationEnabled', { enabled: true, maxTouchPoints: 5 });
    const touch = (type, pts) => cdp.send('Input.dispatchTouchEvent', { type, touchPoints: pts });
    const wrapCentre = () => page.evaluate(() => {
      const r = document.getElementById('wrap').getBoundingClientRect();
      return { x: r.left + r.width / 2, y: r.top + r.height / 2 };
    });
    const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

    // two-finger spread at fit: 50px → 300px finger distance = 6×
    await page.evaluate(() => singlePane.setZoom(1));
    {
      const c = await wrapCentre();
      await touch('touchStart', [{ x: c.x - 25, y: c.y, id: 1 }, { x: c.x + 25, y: c.y, id: 2 }]);
      for (let i = 1; i <= 10; i++) {
        const d = 25 + i * 12.5;
        await touch('touchMove', [{ x: c.x - d, y: c.y, id: 1 }, { x: c.x + d, y: c.y, id: 2 }]);
        await sleep(30);
      }
      await touch('touchEnd', []);
      await sleep(200);
    }
    const fitPinchZoom = await page.evaluate(() => state.zoom);
    check('real touch pinch zooms from fit by the finger-distance ratio',
      Math.abs(fitPinchZoom - 6) < 0.6, `zoom=${fitPinchZoom}`);

    // real translated pinch: spread 50px → 300px while both fingers move
    // (+70, +40) — the pixel caught at the start midpoint must end under
    // the moved midpoint (not stay anchored to the start point)
    await page.evaluate(() => singlePane.setZoom(1));
    {
      const c = await wrapCentre();
      const mid1 = { x: c.x + 70, y: c.y + 40 };
      const fracBefore = await page.evaluate((m) => singlePane.contentFractionsAt(m.x, m.y), c);
      await touch('touchStart', [{ x: c.x - 25, y: c.y, id: 1 }, { x: c.x + 25, y: c.y, id: 2 }]);
      for (let i = 1; i <= 10; i++) {
        const fx = c.x + 70 * i / 10, fy = c.y + 40 * i / 10, d = 25 + i * 12.5;
        await touch('touchMove', [{ x: fx - d, y: fy, id: 1 }, { x: fx + d, y: fy, id: 2 }]);
        await sleep(30);
      }
      await touch('touchEnd', []);
      await sleep(200);
      const out = await page.evaluate((m) => ({
        zoom: state.zoom, fracAfter: singlePane.contentFractionsAt(m.x, m.y),
      }), mid1);
      check('real touch pinch with finger translation tracks the midpoint',
        Math.abs(out.zoom - 6) < 0.6
        && Math.abs(out.fracAfter.x - fracBefore.x) < 0.015
        && Math.abs(out.fracAfter.y - fracBefore.y) < 0.015,
        JSON.stringify({ fracBefore, ...out }));
    }

    // pinch with one finger starting ON the split divider (its pointerdown
    // stops propagation, so a bubble-phase pinch tracker never sees it);
    // a single-finger divider drag must still move the divider afterwards
    await page.evaluate(() => { setMode('split'); singlePane.setZoom(1); });
    await sleep(400);
    const divPt = await page.evaluate(() => {
      const r = document.getElementById('divider').getBoundingClientRect();
      return { x: r.left + r.width / 2, y: r.top + r.height / 2 };
    });
    await touch('touchStart', [{ x: divPt.x, y: divPt.y, id: 1 }, { x: divPt.x + 40, y: divPt.y, id: 2 }]);
    for (let i = 1; i <= 8; i++) {
      await touch('touchMove', [{ x: divPt.x, y: divPt.y, id: 1 }, { x: divPt.x + 40 + i * 10, y: divPt.y, id: 2 }]);
      await sleep(30);
    }
    await touch('touchEnd', []);
    await sleep(200);
    const divPinchZoom = await page.evaluate(() => state.zoom);
    check('real touch pinch starting on the divider zooms (40px → 120px = 3×)',
      Math.abs(divPinchZoom - 3) < 0.5, `zoom=${divPinchZoom}`);
    const divBefore = await page.evaluate(() => state.divider);
    await page.evaluate(() => singlePane.setZoom(1));
    await sleep(200);
    const divPt2 = await page.evaluate(() => {
      const r = document.getElementById('divider').getBoundingClientRect();
      return { x: r.left + r.width / 2, y: r.top + r.height / 2 };
    });
    await touch('touchStart', [{ x: divPt2.x, y: divPt2.y, id: 1 }]);
    for (let i = 1; i <= 5; i++) {
      await touch('touchMove', [{ x: divPt2.x + i * 12, y: divPt2.y, id: 1 }]);
      await sleep(30);
    }
    await touch('touchEnd', []);
    await sleep(200);
    const divAfter = await page.evaluate(() => state.divider);
    check('single-finger touch drag still moves the divider',
      Math.abs(divAfter - divBefore) > 0.03, `divider ${divBefore} -> ${divAfter}`);
    await page.evaluate(() => { setMode('single'); singlePane.setZoom(1); });
    await sleep(300);

    // trackpad pinch: real ctrl+wheel — preview transform during the burst,
    // commit after the settle, and the browser's page zoom stays prevented
    try { await cdp.send('Emulation.setTouchEmulationEnabled', { enabled: false, maxTouchPoints: 1 }); } catch { /* mouse path works either way */ }
    {
      const c = await wrapCentre();
      for (let i = 0; i < 6; i++) {
        await cdp.send('Input.dispatchMouseEvent', {
          type: 'mouseWheel', x: c.x, y: c.y, deltaX: 0, deltaY: -40, modifiers: 2,
        });
        await sleep(50);
      }
      const during = await page.evaluate(() => ({
        zoom: state.zoom, transform: document.getElementById('holder').style.transform,
        vvScale: window.visualViewport ? window.visualViewport.scale : null,
      }));
      await sleep(450);
      const after = await page.evaluate(() => ({
        zoom: state.zoom, transform: document.getElementById('holder').style.transform,
      }));
      check('real trackpad pinch (ctrl-wheel) previews, commits on settle, page zoom prevented',
        during.zoom === 1 && during.transform.startsWith('scale(') && during.vvScale === 1
        && after.zoom > 3 && after.transform === '',
        JSON.stringify({ during, after }));
    }
    await page.evaluate(() => singlePane.setZoom(1));
    await sleep(200);
  }

  // ---- real mouse drag pan + double-click reset ----
  await page.evaluate(() => singlePane.setZoom(3));
  await new Promise((r) => setTimeout(r, 200));
  {
    const before = await page.evaluate(() => {
      const w = document.getElementById('wrap');
      return { x: w.scrollLeft, y: w.scrollTop };
    });
    const box = await (await page.$('#wrap')).boundingBox();
    await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
    await page.mouse.down();
    await page.mouse.move(box.x + box.width / 2 - 80, box.y + box.height / 2 - 60, { steps: 5 });
    await page.mouse.up();
    const after = await page.evaluate(() => {
      const w = document.getElementById('wrap');
      return { x: w.scrollLeft, y: w.scrollTop };
    });
    check('real mouse drag pans the zoomed image',
      after.x >= before.x + 70 && after.y >= before.y + 50,
      JSON.stringify({ before, after }));
    await page.mouse.click(box.x + box.width / 2, box.y + box.height / 2, { count: 2 });
    await new Promise((r) => setTimeout(r, 300));
    const zoomAfter = await page.evaluate(() => state.zoom);
    check('double-click resets zoom to fit', zoomAfter === 1, `zoom=${zoomAfter}`);
  }

  // ---- zoom anchor: the content point under the cursor stays put ----
  // (once the image overflows on both axes; on a fitting axis margin:auto
  // centering leaves no scroll range to hold the anchor, as in the inspector)
  const anchor = await page.evaluate(() => {
    const w = document.getElementById('wrap'), h = document.getElementById('holder');
    singlePane.setZoom(1);
    const r = w.getBoundingClientRect();
    const ax = r.left + w.clientWidth * 0.35, ay = r.top + w.clientHeight * 0.4;
    const fracAt = () => {
      const full = singlePane.fullCssSize();
      return {
        x: (ax - r.left + w.scrollLeft - h.offsetLeft) / full.w,
        y: (ay - r.top + w.scrollTop - h.offsetTop) / full.h,
      };
    };
    const step = (z) => { singlePane.setZoom(z, { clientX: ax, clientY: ay }); return fracAt(); };
    step(1); const f25 = step(2.5); const f4 = step(4); const f2 = step(2);
    singlePane.setZoom(1);
    return { f25, f4, f2 };
  });
  // (zooming back to 2 re-fits the width axis, where centering takes over
  // again — only the still-overflowing height axis must keep holding)
  check('zoom anchor holds once overflowing (no drift between zoom steps)',
    Math.abs(anchor.f4.x - anchor.f25.x) < 0.01 && Math.abs(anchor.f4.y - anchor.f25.y) < 0.01
    && Math.abs(anchor.f2.y - anchor.f4.y) < 0.01,
    JSON.stringify(anchor));

  // ---- resize keeps the viewport-centre content point ----
  // (regression: measuring the centre with the NEW client size against the
  // OLD holder size shifted it on every resize)
  await page.evaluate(() => {
    singlePane.setZoom(3);
    const w = document.getElementById('wrap');
    w.scrollLeft += 150; w.scrollTop += 100;
  });
  await new Promise((r) => setTimeout(r, 300));
  const centreBefore = await page.evaluate(() => singlePane.centerFractions());
  await page.setViewport({ width: 1000, height: 750 });
  await new Promise((r) => setTimeout(r, 600));
  const centreAfter = await page.evaluate(() => singlePane.centerFractions());
  await page.setViewport({ width: 1280, height: 900 });
  await new Promise((r) => setTimeout(r, 600));
  const centreBack = await page.evaluate(() => singlePane.centerFractions());
  const near2 = (a, b) => Math.abs(a.x - b.x) < 0.02 && Math.abs(a.y - b.y) < 0.02;
  check('window resize preserves the centre content point',
    near2(centreAfter, centreBefore) && near2(centreBack, centreBefore),
    JSON.stringify({ centreBefore, centreAfter, centreBack }));
  await page.evaluate(() => singlePane.setZoom(1));

  // ---- grid panes stay in sync through zoom and scroll ----
  const grid = await page.evaluate(async () => {
    setMode('grid');
    await new Promise((r) => setTimeout(r, 600));
    const panes = gridPanes.map((gp) => gp.pane);
    panes[0].setZoom(3);
    await new Promise((r) => setTimeout(r, 300));
    const afterZoom = panes.map((p) => p.wrap.scrollLeft);
    panes[0].wrap.scrollLeft += 50;
    panes[0].wrap.dispatchEvent(new Event('scroll', { bubbles: true }));
    await new Promise((r) => setTimeout(r, 400));
    const afterScroll = panes.map((p) => p.wrap.scrollLeft);
    setMode('single');
    await new Promise((r) => setTimeout(r, 400));
    singlePane.setZoom(1);
    return { n: panes.length, afterZoom, afterScroll };
  });
  const spread = (xs) => Math.max(...xs) - Math.min(...xs);
  check('grid panes sync zoom and scroll',
    grid.n > 1 && spread(grid.afterZoom) <= 1 && spread(grid.afterScroll) <= 1
    && grid.afterScroll[0] > grid.afterZoom[0] + 40,
    JSON.stringify(grid));

  check('no page errors during compare zoom test', pageErrors.length === 0,
    pageErrors.slice(0, 3).join(' | '));
} catch (err) {
  console.log('FAIL  compare zoom test crashed —', String(err?.stack || err).slice(0, 1200));
  failures++;
} finally {
  await browser.close();
  server.close();
}
console.log(failures === 0 ? '\nCOMPARE ZOOM TEST PASSED' : `\n${failures} CHECK(S) FAILED`);
process.exit(failures === 0 ? 0 : 1);
