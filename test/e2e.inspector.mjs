// End-to-end inspector test: generates a synthetic DNG burst, loads it through the real UI
// (file input → decode → alignment inspection → frame selection → merge → preview) in a
// WebGPU-capable Chrome, and verifies the inspector behavior end to end.
//
// Usage: node test/e2e.inspector.mjs   (starts its own server on :8124, headless by default)
// Requires: Google Chrome at the default macOS path (override via CHROME_BIN).

import { createServer } from 'node:http';
import { mkdtempSync, readdirSync, statSync } from 'node:fs';
import { readFile } from 'node:fs/promises';
import { extname, join, normalize } from 'node:path';
import { tmpdir } from 'node:os';
import { fileURLToPath } from 'node:url';
import { launchTestBrowser } from './browser.mjs';
import { writeDNG } from '../src/dng_writer.js';

const root = fileURLToPath(new URL('..', import.meta.url));
const port = 8124;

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

const browser = await launchTestBrowser({ windowSize: [1280, 900] });

// Route downloads into a temp dir and let the test wait for Chrome's 'completed'
// event: closing the browser while a download is still in flight pops the
// "Chrome is downloading — quit anyway?" dialog. Completing the download removes it.
const downloadDir = mkdtempSync(join(tmpdir(), 'bpw-e2e-download-'));
const browserCDP = await browser.target().createCDPSession();
await browserCDP.send('Browser.setDownloadBehavior', { behavior: 'allow', downloadPath: downloadDir, eventsEnabled: true });
// Resolves with the downloaded file names once Chrome reports the download completed.
const waitForDownload = (timeoutMs = 10000) => new Promise((resolve, reject) => {
  const cleanup = () => {
    clearTimeout(timer);
    browserCDP.off('Browser.downloadProgress', onProgress);
  };
  const onProgress = (e) => {
    if (e.state === 'completed') {
      cleanup();
      resolve(readdirSync(downloadDir));
    } else if (e.state === 'canceled') {
      cleanup();
      reject(new Error('download was canceled'));
    }
  };
  const timer = setTimeout(() => {
    cleanup();
    reject(new Error('download did not complete within 10 s'));
  }, timeoutMs);
  browserCDP.on('Browser.downloadProgress', onProgress);
});

let failures = 0;
const check = (label, ok, detail = '') => {
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${label}${detail ? ` — ${detail}` : ''}`);
  if (!ok) failures++;
};

// ---- synthetic burst: 256x256 RGGB DNGs (a 7x7 tile grid at the default tile size 32);
// ref, shifted by (4,2), identical, subject motion ----
const W = 256, H = 256, BLACK = [200, 204, 200, 206], WHITE = 4000;
const texture = (x, y) => {
  // classic hash coordinates (127.1, 311.7 — no spurious small-period aliasing, unlike
  // 12.9898/78.233 whose ~6 px ratio creates shift ties); amplitude near full range to make
  // tile costs discriminate shifts sharply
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
// a frame with a locally displaced subject block (moving subject): the block spans several
// alignment tiles and is displaced by a few tiles' worth of sensor pixels
// a frame with a locally displaced subject block (moving subject): the block spans a full
// tile region (tile = 64 sensor px at level 0) so its tiles must disagree with the rest.
// The displacement (16, 12) sensor px = (8, 6) level-0 px deliberately EXCEEDS the
// pyramid search's reach (±2 px per level → at most (6, 6) l0 from a (2, 2)-level-1
// lock), so the initial alignment gets the block wrong — the scenario the manual
// refinement ("Refine alignment") exists to fix.
const mkSubjectDNG = () => {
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
const bursts = {
  'a_ref.dng': mkPixels(),
  'b_shifted.dng': mkPixels(4, 2),
  'c_identical.dng': mkPixels(),
  'd_subject.dng': mkSubjectDNG(),
};
const dngBase64 = Object.fromEntries(await Promise.all(Object.entries(bursts).map(async ([name, pixels]) => [
  name, Buffer.from(await writeDNG(pixels, dngOptions, { thumbnail: null })).toString('base64'),
])));

const pageErrors = [];
try {
  const page = await browser.newPage();
  // uncaught page exceptions only — console resource 404s (vendored flashraw fallback) are expected in dev
  page.on('pageerror', (e) => pageErrors.push(String(e).slice(0, 300)));
  await page.setViewport({ width: 1280, height: 900 });

  // Wait for the inspector's render queue to drain instead of sleeping a fixed
  // interval: renders run through pumpRenders (renderBusy + spinner), so a
  // busy->idle cycle means the canvas/DOM reflect the last action. Actions
  // that trigger no render settle after a 100ms grace window (enough for a
  // just-dispatched handler to start its render). The 30s cap only guards a
  // wedged render; downstream checks then fail with their own detail.
  const settle = async () => {
    await page.evaluate(() => new Promise((resolve) => {
      let sawBusy = false;
      const t0 = performance.now();
      const iv = setInterval(() => {
        const i = window.__inspector;
        const s = document.getElementById('inspSpinner');
        const busy = !!(i?.renderBusy || i?.renderQueue?.length || (s && !s.hidden));
        if (busy) sawBusy = true;
        if (!busy && (sawBusy || performance.now() - t0 > 100)) { clearInterval(iv); resolve(); }
      }, 10);
      setTimeout(() => { clearInterval(iv); resolve(); }, 30000);
    }));
  };

  // fixed-height app shell (short viewport): the page itself must not scroll —
  // the settings panel and the stage scroll internally instead, and the
  // licence/source line lives in the intro's Credits, not in a page footer
  await page.goto(`http://localhost:${port}/`, { waitUntil: 'load' });
  await page.setViewport({ width: 1280, height: 480 });
  const shell = await page.evaluate(() => {
    const panel = document.getElementById('panel');
    const stage = document.getElementById('stage');
    const app = document.getElementById('app').getBoundingClientRect();
    const note = document.querySelector('#intro .license-note');
    return {
      bodyOverflowY: getComputedStyle(document.body).overflowY,
      appBottom: app.bottom, innerH: window.innerHeight,
      panelOverflowY: getComputedStyle(panel).overflowY,
      panelScrollable: panel.scrollHeight > panel.clientHeight,
      stageOverflowY: getComputedStyle(stage).overflowY,
      stageScrollable: stage.scrollHeight > stage.clientHeight,
      frameListOverflowY: getComputedStyle(document.getElementById('inspFrameList')).overflowY,
      footerGone: !document.getElementById('licenseFooter'),
      noteInIntro: !!note && note.textContent.includes('GNU GPL v3') && !!document.getElementById('sourceLink'),
    };
  });
  check('fixed-height shell: body does not scroll, panel/stage/frame-list scroll internally, licence note in intro Credits',
    shell.bodyOverflowY === 'hidden' && shell.appBottom <= shell.innerH
    && shell.panelOverflowY === 'auto' && shell.panelScrollable
    && shell.stageOverflowY === 'auto' && shell.stageScrollable
    && shell.frameListOverflowY === 'auto'
    && shell.footerGone && shell.noteInIntro,
    JSON.stringify(shell));
  // same shell stacked on a phone-sized viewport: panel capped and internally
  // scrollable, stage takes the remaining height, page still does not scroll
  await page.setViewport({ width: 390, height: 844 });
  const mobileShell = await page.evaluate(() => {
    const panel = document.getElementById('panel').getBoundingClientRect();
    const stage = document.getElementById('stage').getBoundingClientRect();
    const panelEl = document.getElementById('panel');
    return {
      bodyOverflowY: getComputedStyle(document.body).overflowY,
      panelBottom: panel.bottom, stageTop: stage.top, stageBottom: stage.bottom,
      innerH: window.innerHeight,
      panelScrollable: panelEl.scrollHeight > panelEl.clientHeight,
      stageScrollable: document.getElementById('stage').scrollHeight > document.getElementById('stage').clientHeight,
    };
  });
  check('mobile stacked shell: panel capped and scrollable, stage fills the rest, no page scroll',
    mobileShell.bodyOverflowY === 'hidden'
    && mobileShell.panelBottom <= mobileShell.stageTop
    && mobileShell.stageBottom <= mobileShell.innerH + 1
    && mobileShell.panelScrollable && mobileShell.stageScrollable,
    JSON.stringify(mobileShell));
  await page.setViewport({ width: 1280, height: 900 });

  // inject the synthetic burst through the file input (with auto-download off —
  // the default-on setting would otherwise save DNGs to ~/Downloads here); a fresh
  // page.goto each call also resets all app state and the log between passes
  const loadBurst = async (inspectFirstOn = false, files = dngBase64) => {
    await page.goto(`http://localhost:${port}/`, { waitUntil: 'load' });
    await page.evaluate((files, inspectFirstOn) => {
      document.getElementById('autoDownload').checked = false;
      // only force the flag ON — the default path relies on the app's own persisted
      // settings (the manual-inspection pass seeds localStorage with inspectFirst: true)
      if (inspectFirstOn) document.getElementById('inspectFirst').checked = true;
      const toBytes = (b64) => Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
      const dt = new DataTransfer();
      for (const [name, b64] of Object.entries(files)) {
        dt.items.add(new File([toBytes(b64)], name, { type: 'image/x-adobe-dng' }));
      }
      const input = document.getElementById('fileInput');
      input.files = dt.files;
      input.dispatchEvent(new Event('change', { bubbles: true }));
    }, files, inspectFirstOn);
  };

  // the settings panel auto-collapses once processing a stack finishes; reopen it
  // before driving settings controls (selects/clicks on a display:none panel fail)
  const expandPanel = async () => {
    const collapsed = await page.evaluate(() => document.getElementById('app').classList.contains('panel-collapsed'));
    if (collapsed) await page.click('#panelToggle');
  };

  // ---- pass 1: default flow — "Inspect alignment first" unchecked → auto-merge ----
  // the burst is still aligned and the alignment view still comes up, but the merge
  // ("Merge 4 of 4 images") starts automatically the moment alignment is done
  await loadBurst();
  await page.waitForFunction(() => {
    const b = document.querySelector('#inspModes button[data-mode="merged"]');
    return b && !b.hidden && b.classList.contains('active') && !document.getElementById('inspectorPane').hidden;
  }, { timeout: 120000 });
  const auto = await page.evaluate(() => {
    const text = document.getElementById('log').textContent;
    return {
      autoMergeLogged: text.includes('Auto-merge: running "Merge 4 of 4 images" now.'),
      reuse: text.includes('reusing the inspection alignment'),
      warpStages: (text.match(/warp\+merge \d+\//g) || []).length,
      alignStages: (text.match(/align\+merge \d+\//g) || []).length,
      rows: document.querySelectorAll('.insp-row').length,
      actionLabel: document.getElementById('actionBtn').textContent,
      action: document.getElementById('actionBtn').dataset.action,
    };
  });
  check('auto-merge: the merge starts automatically after alignment', auto.autoMergeLogged);
  check('auto-merge reuses the inspection alignment (warp stages, no align stages)',
    auto.reuse && auto.warpStages >= 1 && auto.alignStages === 0, JSON.stringify(auto));
  check('auto-merge returns to the inspector with the Merged view + Download DNG',
    auto.actionLabel === 'Download DNG' && auto.action === 'download' && auto.rows === 4, JSON.stringify(auto));
  // refinement panel starts collapsed (persisted bpw.refinePanelOpen unset -> closed)
  const panelDefault = await page.evaluate(() => ({
    collapsed: document.getElementById('inspRefinePanel').classList.contains('collapsed'),
    expanded: document.getElementById('inspRefinePanelHead').getAttribute('aria-expanded'),
  }));
  check('refinement panel starts collapsed by default',
    panelDefault.collapsed && panelDefault.expanded === 'false', JSON.stringify(panelDefault));

  // after the run the settings panel has auto-collapsed and the single bottom-right
  // button offers the download (settings still match the merge); touching a setting
  // flips it to "Re-process burst"
  await page.waitForFunction(() => document.getElementById('app').classList.contains('panel-collapsed'), { timeout: 30000 });
  const idleAction = await page.evaluate(() => {
    const b = document.getElementById('actionBtn');
    return {
      label: b.textContent, action: b.dataset.action, disabled: b.disabled,
      collapsed: document.getElementById('app').classList.contains('panel-collapsed'),
    };
  });
  check('idle after a run: panel auto-collapsed, action button offers Download DNG',
    idleAction.collapsed && idleAction.label === 'Download DNG' && idleAction.action === 'download' && !idleAction.disabled,
    JSON.stringify(idleAction));
  // the ▾ menu next to the action button offers a forced "Re-process burst"
  // even in this clean Download state (no setting changed since the merge,
  // so the main button itself would only download): clicking it re-runs the
  // merge — a second DNG is written — and lands back on Download DNG
  const dngWritesBefore = await page.evaluate(() =>
    (document.getElementById('log').textContent.match(/DNG written/g) || []).length);
  await page.click('#actionMenuBtn');
  const menuReprocess = await page.evaluate(() => {
    const el = document.getElementById('actionReprocess');
    return {
      label: el?.textContent, disabled: el?.disabled,
      menuHidden: document.getElementById('actionMenu').hidden,
    };
  });
  check('action menu offers an enabled Re-process burst in the clean Download DNG state',
    menuReprocess.label === 'Re-process burst' && !menuReprocess.disabled && !menuReprocess.menuHidden,
    JSON.stringify(menuReprocess));
  await page.click('#actionReprocess');
  await page.waitForFunction((before) => {
    const writes = (document.getElementById('log').textContent.match(/DNG written/g) || []).length;
    const b = document.getElementById('actionBtn');
    const mergedBtn = document.querySelector('#inspModes button[data-mode="merged"]');
    return writes > before && b.textContent === 'Download DNG' && b.dataset.action === 'download'
      && !b.disabled && !document.getElementById('inspectorPane').hidden
      && mergedBtn && mergedBtn.classList.contains('active');
  }, { timeout: 120000 }, dngWritesBefore);
  const forcedReprocess = await page.evaluate(() => ({
    writes: (document.getElementById('log').textContent.match(/DNG written/g) || []).length,
    actionLabel: document.getElementById('actionBtn').textContent,
    action: document.getElementById('actionBtn').dataset.action,
    menuHidden: document.getElementById('actionMenu').hidden,
  }));
  check('menu Re-process burst re-runs the merge with unchanged settings (new DNG, back to Download DNG)',
    forcedReprocess.writes > dngWritesBefore
      && forcedReprocess.actionLabel === 'Download DNG' && forcedReprocess.action === 'download'
      && forcedReprocess.menuHidden,
    JSON.stringify({ ...forcedReprocess, dngWritesBefore }));
  await expandPanel();
  const reopened = await page.evaluate(() =>
    !document.getElementById('app').classList.contains('panel-collapsed'));
  check('panel toggle reopens the collapsed panel', reopened);
  // Desktop chevron directions: the down-drawn chevron rotated — expanded
  // faces LEFT (stow direction), collapsed faces RIGHT ("open this way").
  // (Small screens keep down/up via the stacked-layout media query.)
  const chevDir = () => page.evaluate(() => {
    const m = getComputedStyle(document.querySelector('#panelToggle svg')).transform;
    const nums = m.match(/matrix\(([^)]+)\)/)?.[1].split(',').map(Number);
    return nums ? { c: nums[2], d: nums[3] } : { raw: m };
  });
  await page.waitForFunction(() => {
    const m = getComputedStyle(document.querySelector('#panelToggle svg')).transform;
    const nums = m.match(/matrix\(([^)]+)\)/)?.[1].split(',').map(Number);
    return nums && Math.abs(nums[2] + 1) < 0.1 && Math.abs(nums[3]) < 0.1;
  }, { timeout: 30000 });
  const chevOpen = await chevDir();
  await page.click('#panelToggle');
  await page.waitForFunction(() => {
    const m = getComputedStyle(document.querySelector('#panelToggle svg')).transform;
    const nums = m.match(/matrix\(([^)]+)\)/)?.[1].split(',').map(Number);
    return nums && Math.abs(nums[2] - 1) < 0.1 && Math.abs(nums[3]) < 0.1;
  }, { timeout: 30000 });
  const chevClosed = await chevDir();
  check('settings chevron faces left when open / right when collapsed (desktop)',
    Math.abs(chevOpen.c + 1) < 0.1 && Math.abs(chevOpen.d) < 0.1
    && Math.abs(chevClosed.c - 1) < 0.1 && Math.abs(chevClosed.d) < 0.1,
    JSON.stringify({ chevOpen, chevClosed }));
  await page.click('#panelToggle'); // restore expanded for the flow below
  // Error-shaped log lines reopen a collapsed settings panel at the log;
  // routine progress reported through console.warn must not.
  await page.click('#panelToggle');
  await page.waitForFunction(() => document.getElementById('app').classList.contains('panel-collapsed'), { timeout: 30000 });
  await page.evaluate(() => console.warn('[spatial] strip: frame 1 warped'));
  await new Promise((resolve) => setTimeout(resolve, 350));
  const progressStayedCollapsed = await page.evaluate(() => ({
    collapsed: document.getElementById('app').classList.contains('panel-collapsed'),
    logged: document.getElementById('log').textContent.includes('[spatial] strip: frame 1 warped'),
  }));
  check('progress-style console.warn does not reopen the collapsed settings panel',
    progressStayedCollapsed.collapsed && progressStayedCollapsed.logged,
    JSON.stringify(progressStayedCollapsed));
  await page.evaluate(() => {
    const err = new Error('A requested file or directory could not be found at the time an operation was processed.');
    err.name = 'NotFoundError';
    console.warn('reopening recent failed', err);
  });
  await page.waitForFunction(() => {
    const panel = document.getElementById('panel');
    const logEl = document.getElementById('log');
    const pr = panel.getBoundingClientRect();
    const lr = logEl.getBoundingClientRect();
    return !document.getElementById('app').classList.contains('panel-collapsed')
      && lr.bottom <= pr.bottom + 2 && lr.top >= pr.top - 2;
  }, { timeout: 30000 });
  const errorRevealState = await page.evaluate(() => {
    const panel = document.getElementById('panel');
    const logEl = document.getElementById('log');
    return {
      collapsed: document.getElementById('app').classList.contains('panel-collapsed'),
      panelScrollTop: panel.scrollTop,
      logInnerRemaining: logEl.scrollHeight - logEl.scrollTop - logEl.clientHeight,
      logged: logEl.textContent.includes('reopening recent failed'),
    };
  });
  check('error log reopens the settings panel and scrolls to the newest log line',
    !errorRevealState.collapsed && errorRevealState.panelScrollTop > 0
    && errorRevealState.logInnerRemaining < 4 && errorRevealState.logged,
    JSON.stringify(errorRevealState));
  // Custom (advanced)… inherits Alignment/Trust/Merge/Zoom from the preset
  // it was just switched from (sr1.5 → SR plan at 1.5×, then hq → freq plan).
  const planSel = () => page.evaluate(() => ({
    align: document.getElementById('planAlign').value,
    trust: document.getElementById('planTrust').value,
    merge: document.getElementById('planMerge').value,
    zoom: document.getElementById('planZoom').value,
  }));
  await page.select('#mergeAlgorithm', 'sr1.5');
  await page.select('#mergeAlgorithm', 'custom');
  const seededSr = await planSel();
  await page.select('#mergeAlgorithm', 'hq');
  await page.select('#mergeAlgorithm', 'custom');
  const seededHq = await planSel();
  await page.select('#mergeAlgorithm', 'fast'); // restore for the flow below
  check('Custom seeds Alignment/Trust/Merge/Zoom from the previous preset',
    seededSr.align === 'pyramid+srLK' && seededSr.trust === 'srRhat'
    && seededSr.merge === 'sr-gather' && seededSr.zoom === '1.5'
    && seededHq.align === 'pyramid' && seededHq.trust === 'freqMismatch'
    && seededHq.merge === 'freq-wiener' && seededHq.zoom === '1',
    JSON.stringify({ seededSr, seededHq }));
  // Pyramid NCC scoring stales the merge under every plan (incl. this Fast
  // plain-pyramid one): toggling it flips Download -> Re-process burst, and
  // restoring it flips back.
  const nccFlip = await page.evaluate(() => {
    const b = document.getElementById('actionBtn');
    const el = document.getElementById('pyramidNcc');
    const snap = () => ({ label: b.textContent, action: b.dataset.action });
    const before = snap();
    el.checked = !el.checked;
    el.dispatchEvent(new Event('change', { bubbles: true }));
    const on = snap();
    el.checked = !el.checked;
    el.dispatchEvent(new Event('change', { bubbles: true }));
    return { before, on, restored: snap() };
  });
  check('Pyramid NCC toggle flips Re-process burst <-> Download DNG (Fast plan)',
    nccFlip.before.label === 'Download DNG'
      && nccFlip.on.label === 'Re-process burst' && nccFlip.on.action === 'merge'
      && nccFlip.restored.label === 'Download DNG' && nccFlip.restored.action === 'download',
    JSON.stringify(nccFlip));
  await page.evaluate(() => {
    const el = document.getElementById('noiseReduction');
    el.value = '8';
    el.dispatchEvent(new Event('input', { bubbles: true }));
    el.dispatchEvent(new Event('change', { bubbles: true }));
  });
  const dirtyAction = await page.evaluate(() => {
    const b = document.getElementById('actionBtn');
    return { label: b.textContent, action: b.dataset.action, disabled: b.disabled };
  });
  check('changed setting flips the action button to Re-process burst',
    dirtyAction.label === 'Re-process burst' && dirtyAction.action === 'merge' && !dirtyAction.disabled,
    JSON.stringify(dirtyAction));

  // ---- pass 2: manual inspection — "Inspect alignment first" checked ----
  // persist the flag through the app's own settings storage and start from a clean page
  await page.evaluate(() =>
    localStorage.setItem('burst-photo-web-settings-v1', JSON.stringify({ inspectFirst: true })));
  await loadBurst();

  // wait for the inspector pane to become visible (the pane now paints
  // before the InspectorUI finishes constructing — wait for the object too)
  await page.waitForSelector('#inspectorPane:not([hidden])', { timeout: 60000 });
  await page.waitForFunction(() => !!window.__inspector, { timeout: 60000 });

  const insp = await page.evaluate(() => ({
    rows: document.querySelectorAll('.insp-row').length,
    refBadge: document.querySelectorAll('.insp-refbadge').length,
    activeMode: document.querySelector('#inspModes button.active')?.dataset.mode,
    mergeText: document.getElementById('inspMergeText').textContent,
    actionLabel: document.getElementById('actionBtn').textContent,
    actionDisabled: document.getElementById('actionBtn').disabled,
    stats: window.__inspector.statsText,
  }));
  check('inspector shown with one row per frame', insp.rows === 4, `${insp.rows} rows`);
  check('reference row marked', insp.refBadge === 1);
  check('default mode is Alignment', insp.activeMode === 'alignment', insp.activeMode);
  check('merge enabled for all frames', !insp.actionDisabled && insp.actionLabel === 'Merge 4 of 4 images',
    `${insp.actionLabel} — ${insp.mergeText}`);
  // the Jacobian toggle before any merge: the button must stay in its
  // "Merge X of Y images" (merge-action) state in both positions — there is
  // no last merge for it to stale
  const jacPreMerge = await page.evaluate(() => {
    const btn = document.getElementById('actionBtn');
    const el = document.getElementById('srDisableJacobian');
    const snap = () => ({ label: btn.textContent, action: btn.dataset.action });
    const before = snap();
    el.checked = true; el.dispatchEvent(new Event('change', { bubbles: true }));
    const on = snap();
    el.checked = false; el.dispatchEvent(new Event('change', { bubbles: true }));
    const off = snap();
    return { before, on, off };
  });
  check('Jacobian toggle pre-merge keeps "Merge 4 of 4 images" (merge action)',
    jacPreMerge.before.label === 'Merge 4 of 4 images' && jacPreMerge.before.action === 'merge'
      && jacPreMerge.on.label === 'Merge 4 of 4 images' && jacPreMerge.on.action === 'merge'
      && jacPreMerge.off.label === 'Merge 4 of 4 images' && jacPreMerge.off.action === 'merge',
    JSON.stringify(jacPreMerge));
  check('stats text names the selected frame (stats bar UI removed, text kept internally)', /frame 0/.test(insp.stats), insp.stats.slice(0, 60));
  // Alignment stage slider: on a comparison frame it offers global-affine /
  // pyramid-level / refinement stages; an intermediate stop renders that
  // phase's grid (info line names it), the last stop is the final display.
  await page.evaluate(() => document.querySelectorAll('.insp-row')[1].click());
  await settle();
  const stageUi = await page.evaluate(() => {
    const slider = document.getElementById('inspStage');
    const sumCanvas = () => {
      const c = document.getElementById('inspCanvas');
      const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
      let s = 0;
      for (let i = 0; i < d.length; i += 4) s += d[i] + d[i + 1] + d[i + 2];
      return s;
    };
    const before = {
      ctlHidden: document.getElementById('inspStageCtl').hidden,
      max: Number(slider.max), label: document.getElementById('inspStageLabel').textContent,
      finalSum: sumCanvas(),
    };
    slider.value = '0';
    slider.dispatchEvent(new Event('input', { bubbles: true }));
    return before;
  });
  await settle();
  const stageShown = await page.evaluate(() => {
    const c = document.getElementById('inspCanvas');
    const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
    let s = 0;
    for (let i = 0; i < d.length; i += 4) s += d[i] + d[i + 1] + d[i + 2];
    return {
      label: document.getElementById('inspStageLabel').textContent,
      info: window.__inspector.infoText, sum: s,
    };
  });
  await page.evaluate(() => {
    const slider = document.getElementById('inspStage');
    slider.value = slider.max;
    slider.dispatchEvent(new Event('input', { bubbles: true }));
  });
  await settle();
  const stageRestored = await page.evaluate(() => {
    const c = document.getElementById('inspCanvas');
    const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
    let s = 0;
    for (let i = 0; i < d.length; i += 4) s += d[i] + d[i + 1] + d[i + 2];
    return { label: document.getElementById('inspStageLabel').textContent, sum: s };
  });
  check('alignment stage slider: stages offered, stage 0 renders its phase, final stop restores display',
    stageUi.ctlHidden === false && stageUi.max === 3 && stageUi.label === 'final'
      && stageShown.label === 'pyramid level 1 · candidates'
      && stageShown.info.includes('stage: pyramid level 1')
      && stageShown.sum !== stageUi.finalSum
      // restored ≈ the original final render (not bit-exact: the late-arriving
      // subject medoid can shift the final Alignment render by a fraction)
      && stageRestored.label === 'final'
      && Math.abs(stageRestored.sum - stageUi.finalSum) < 0.02 * stageUi.finalSum,
    JSON.stringify({ stageUi, stageShown, stageRestored }));
  // Warped tab shares the setting: slider visible there too, a stage stop
  // warps by that phase's grid, and Alignment sees the restored final.
  await page.evaluate(() => document.querySelector('[data-mode="warped"]').click());
  await settle();
  const warpedUi = await page.evaluate(() => {
    const c = document.getElementById('inspCanvas');
    const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
    let s = 0;
    for (let i = 0; i < d.length; i += 4) s += d[i] + d[i + 1] + d[i + 2];
    return {
      ctlHidden: document.getElementById('inspStageCtl').hidden,
      label: document.getElementById('inspStageLabel').textContent,
      info: window.__inspector.infoText, finalSum: s,
    };
  });
  await page.evaluate(() => {
    const slider = document.getElementById('inspStage');
    slider.value = '0';
    slider.dispatchEvent(new Event('input', { bubbles: true }));
  });
  await settle();
  const warpedStage = await page.evaluate(() => {
    const c = document.getElementById('inspCanvas');
    const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
    let s = 0;
    for (let i = 0; i < d.length; i += 4) s += d[i] + d[i + 1] + d[i + 2];
    return {
      label: document.getElementById('inspStageLabel').textContent,
      info: window.__inspector.infoText, sum: s,
    };
  });
  await page.evaluate(() => {
    const slider = document.getElementById('inspStage');
    slider.value = slider.max;
    slider.dispatchEvent(new Event('input', { bubbles: true }));
  });
  await settle();
  await page.evaluate(() => document.querySelector('[data-mode="alignment"]').click());
  await settle();
  const sharedBack = await page.evaluate(() => ({
    label: document.getElementById('inspStageLabel').textContent,
    mode: window.__inspector.state.mode,
  }));
  check('stage slider in Warped tab: shares the setting, warps by the stage grid',
    warpedUi.ctlHidden === false && warpedUi.label === 'final'
      && warpedStage.label === 'pyramid level 1 · candidates'
      && warpedStage.info.includes('stage: pyramid level 1')
      && warpedStage.sum !== warpedUi.finalSum
      && sharedBack.mode === 'alignment' && sharedBack.label === 'final',
    JSON.stringify({ warpedUi, warpedStage, sharedBack }));
  await page.evaluate(() => document.querySelectorAll('.insp-row')[0].click());
  await settle();
  const uiChrome = await page.evaluate(() => ({
    statsBarGone: document.getElementById('inspStatsBar') === null,
    afIcon: document.getElementById('inspSetAfRoi')?.querySelector('svg') !== null,
    clearIcon: document.getElementById('inspClearRoi')?.querySelector('svg') !== null,
    colorPopoverHidden: document.getElementById('inspColorPopover')?.hidden,
    settingsIcon: document.getElementById('inspColorSettings')?.querySelector('svg') !== null,
    selectCollapsed: document.getElementById('inspSelectPanel')?.classList.contains('collapsed'),
    toolsInSelect: !!document.getElementById('inspSubjectTools')?.closest('#inspSelectPanel'),
    afInSelect: !!document.getElementById('inspSetAfRoi')?.closest('#inspSelectPanel'),
    gearInSelect: !!document.getElementById('inspColorSettings')?.closest('#inspSelectPanel'),
    brushInSelect: !!document.getElementById('inspBrushWrap')?.closest('#inspSelectPanel'),
  }));
  check('stats bar removed; AF/clear/settings buttons are Lucide icons in the (default-collapsed) Select panel; color popover starts hidden',
    uiChrome.statsBarGone && uiChrome.afIcon && uiChrome.clearIcon && uiChrome.settingsIcon
    && uiChrome.colorPopoverHidden === true && uiChrome.selectCollapsed === true
    && uiChrome.toolsInSelect && uiChrome.afInSelect && uiChrome.gearInSelect && uiChrome.brushInSelect,
    JSON.stringify(uiChrome));
  // per-tab display controls (alignment scale, difference gain, SR γ) live in
  // the gear popover with the transparency/overlay rows — the toolbar itself
  // (mode tabs + gear button) is identical in every tab
  const viewSettingsChrome = await page.evaluate(() => ({
    alignInPopover: !!document.getElementById('inspAlignControls')?.closest('#inspViewSettingsPopover'),
    diffInPopover: !!document.getElementById('inspDiffControls')?.closest('#inspViewSettingsPopover'),
    srInPopover: !!document.getElementById('inspSrControls')?.closest('#inspViewSettingsPopover'),
    popoverHidden: document.getElementById('inspViewSettingsPopover')?.hidden,
    toolbarChildIds: [...document.getElementById('inspToolbar').children].map((e) => e.id),
  }));
  check('per-tab display controls live in the gear popover, not the toolbar',
    viewSettingsChrome.alignInPopover && viewSettingsChrome.diffInPopover && viewSettingsChrome.srInPopover
    && viewSettingsChrome.popoverHidden === true
    && !viewSettingsChrome.toolbarChildIds.includes('inspAlignControls')
    && !viewSettingsChrome.toolbarChildIds.includes('inspDiffControls')
    && !viewSettingsChrome.toolbarChildIds.includes('inspSrControls'),
    JSON.stringify(viewSettingsChrome));
  await page.click('#inspSelectPanelHead'); // expand Select (persisted open for the rest of the run)
  await page.click('#inspColorSettings');
  const popOpen = await page.evaluate(() => ({
    hidden: document.getElementById('inspColorPopover').hidden,
    expanded: document.getElementById('inspColorSettings').getAttribute('aria-expanded'),
    hasMaskSelect: !!document.getElementById('inspMaskColor'),
  }));
  check('settings button opens the box/mask color popover',
    popOpen.hidden === false && popOpen.expanded === 'true' && popOpen.hasMaskSelect);
  await page.click('#inspModes button[data-mode="alignment"]'); // outside click closes
  const popClosed = await page.evaluate(() => document.getElementById('inspColorPopover').hidden);
  check('outside click closes the color popover', popClosed === true);

  // with all three tool panels collapsed the pointer is inert: a drag edits
  // no subject, tool shortcuts do nothing, and the cursor is the default
  await page.evaluate(() => {
    const insp = window.__inspector;
    insp.setRobustPanelOpen(false);
    insp.setRefinePanelOpen(false);
    insp.setSelectPanelOpen(false);
  });
  await page.waitForFunction(() => window.__inspector.el.overlay.style.cursor === 'default',
    { timeout: 10000 });
  const inertBefore = await page.evaluate(() => ({
    roi: { ...window.__inspector.state.roi },
    tool: window.__inspector.state.subjectTool,
  }));
  const ovBoxInert = await (await page.$('#inspOverlay')).boundingBox();
  await page.mouse.move(ovBoxInert.x + ovBoxInert.width * 0.4, ovBoxInert.y + ovBoxInert.height * 0.4);
  await page.mouse.down();
  await page.mouse.move(ovBoxInert.x + ovBoxInert.width * 0.6, ovBoxInert.y + ovBoxInert.height * 0.6, { steps: 5 });
  await page.mouse.up();
  await page.keyboard.press('l'); // subject-tool shortcut: inert while Select is collapsed
  const inertState = await page.evaluate(() => ({
    roi: window.__inspector.state.roi,
    tool: window.__inspector.state.subjectTool,
    cursor: window.__inspector.el.overlay.style.cursor,
    selectOpen: window.__inspector.state.selectPanelOpen,
    persisted: localStorage.getItem('bpw.selectPanelOpen'),
  }));
  check('all panels collapsed: drag + tool shortcut do nothing, default cursor, select collapse persisted',
    JSON.stringify(inertState.roi) === JSON.stringify(inertBefore.roi)
    && inertState.tool === inertBefore.tool
    && inertState.cursor === 'default' && inertState.selectOpen === false && inertState.persisted === '0',
    JSON.stringify({ inertBefore, inertState }));
  await page.evaluate(() => window.__inspector.setSelectPanelOpen(true)); // reopen for the drag tests below

  // AF-area detection (lazy WASM exiftool on the reference frame) must resolve and report
  // a definite outcome — the synthetic DNGs carry no AF metadata, so the fallback must be
  // logged (a fetch/path misconfiguration would show up as the failure branch instead)
  await page.waitForFunction(() => {
    const text = document.getElementById('log').textContent;
    return text.includes('No AF area metadata') || text.includes('AF area from') || text.includes('AF-area detection failed');
  }, { timeout: 120000 });
  const afLog = await page.evaluate(() => {
    const lines = document.getElementById('log').textContent.split('\n');
    return lines.find((l) => l.includes('AF area') || l.includes('AF-area'));
  });
  check('AF-area detection reports a definite outcome', /No AF area metadata/.test(afLog), afLog?.trim());

  // wait for calibration to finish: every comparison row's diff score must become a number
  // (the reference row shows "–" by design — it has no alignment field to score)
  await page.waitForFunction(() => {
    const rows = [...document.querySelectorAll('.insp-row')].filter((r) => !r.querySelector('.insp-refbadge'));
    return rows.every((r) => r.querySelector('.insp-diff').textContent !== '–');
  }, { timeout: 60000 });

  const scores = await page.evaluate(() => {
    const rows = [...document.querySelectorAll('.insp-row')];
    return rows.map((r) => ({
      name: r.querySelector('.insp-file').textContent,
      diff: parseFloat(r.querySelector('.insp-diff').textContent),
      align: parseFloat(r.querySelector('.insp-align').textContent),
      included: r.querySelector('.insp-check').classList.contains('included'),
    }));
  });
  const byName = Object.fromEntries(scores.map((s) => [s.name, s]));
  check('all rows included initially', scores.every((s) => s.included));
  // the burst center (c_identical) is the reference frame — a_ref.dng has identical content
  check('identical-content frame has the lowest diff score',
    byName['a_ref.dng'].diff <= byName['b_shifted.dng'].diff,
    JSON.stringify(byName, null, 0).slice(0, 220));
  check('subject-motion frame scores worst on alignment variation',
    byName['d_subject.dng'].align > byName['a_ref.dng'].align &&
    byName['d_subject.dng'].align > byName['b_shifted.dng'].align,
    `align a_ref=${byName['a_ref.dng'].align.toFixed(2)} shifted=${byName['b_shifted.dng'].align.toFixed(2)} subject=${byName['d_subject.dng'].align.toFixed(2)}`);
  check('subject-motion frame also scores worst on diff',
    byName['d_subject.dng'].diff > byName['a_ref.dng'].diff,
    `diff a_ref=${byName['a_ref.dng'].diff.toFixed(1)} subject=${byName['d_subject.dng'].diff.toFixed(1)}`);

  // sorting by alignment score (table header) must move the reference row to the top and the
  // subject frame last, and mark the header cell active
  await page.click('#inspColHead button[data-sort="2"]');
  const sortedNames = await page.evaluate(() =>
    [...document.querySelectorAll('.insp-row .insp-file')].map((e) => e.textContent));
  check('align-sort: reference pinned first', sortedNames[0] === 'c_identical.dng', sortedNames.join(', '));
  check('align-sort: subject-motion frame ranked last', sortedNames[sortedNames.length - 1] === 'd_subject.dng');
  const activeHeader = await page.evaluate(() =>
    document.querySelector('#inspColHead button.active')?.dataset.sort);
  check('sort header marks the active column', activeHeader === '2', `active=${activeHeader}`);

  // sharpness is its own sortable column and follows the current subject
  // selection like diff/align: the synthetic frames are textured identically
  // everywhere (their whole-frame ranking is ~1.00 / unscoreable), so blur
  // halves of the raw data in place to make sharpness region-dependent —
  // first only a_ref stays sharp on the left, then only b_shifted on the
  // right. Selecting the left ranks a_ref first (badge on it); selecting
  // the right flips the ranking to b_shifted (badge moves). Original pixels
  // are restored afterwards so the later segments see untouched frames.
  const sharpVals = () => page.evaluate(() => {
    const byFile = {}, badges = [];
    for (const r of document.querySelectorAll('.insp-row')) {
      const name = r.querySelector('.insp-file').textContent;
      byFile[name] = parseFloat(r.querySelector('.insp-sharp').textContent.replace('×', ''));
      if (r.querySelector('.insp-sharpbadge')) badges.push(name);
    }
    return { byFile, badges };
  });
  await page.evaluate(() => {
    const insp = window.__inspector;
    const frames = insp.session.framesIn;
    window.__sharpBackup = frames.map((f) => f.data.slice());
    window.__blurSharpHalf = (fr, left) => {
      const W = fr.width, H = fr.height, src = fr.data.slice(), R = 3;
      for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
        if (left ? x >= W / 2 : x < W / 2) continue;
        let s = 0, n = 0;
        for (let dy = -R; dy <= R; dy++) for (let dx = -R; dx <= R; dx++) {
          const xx = Math.min(W - 1, Math.max(0, x + dx)), yy = Math.min(H - 1, Math.max(0, y + dy));
          s += src[yy * W + xx]; n++;
        }
        fr.data[y * W + x] = Math.round(s / n);
      }
      fr.sharpSamples = null; fr.sharpRoiSamples = null; fr.sharpRoiSamplesKey = null;
    };
    // left half: only a_ref (frames[0]) stays sharp
    window.__blurSharpHalf(frames[1], true);
    window.__blurSharpHalf(frames[2], true);
    window.__blurSharpHalf(frames[3], true);
    insp.setRoi({ x0: 0.02, y0: 0.25, x1: 0.48, y1: 0.75 });
  });
  await settle();
  const leftSharp = await sharpVals();
  check('sharpness updates with the selection: left selection ranks the left-sharp frame first (badge on it)',
    leftSharp.byFile['a_ref.dng'] > leftSharp.byFile['b_shifted.dng']
    && leftSharp.byFile['a_ref.dng'] > leftSharp.byFile['d_subject.dng']
    && JSON.stringify(leftSharp.badges) === JSON.stringify(['a_ref.dng']),
    JSON.stringify(leftSharp));
  await page.click('#inspColHead button[data-sort="3"]');
  const sharpOrder = await page.evaluate(() =>
    [...document.querySelectorAll('.insp-row .insp-file')].map((e) => e.textContent));
  check('sharp-sort: reference pinned first, then sharpest-in-selection first',
    sharpOrder[0] === 'c_identical.dng' && sharpOrder[1] === 'a_ref.dng',
    sharpOrder.join(', '));
  const sharpActiveHeader = await page.evaluate(() =>
    document.querySelector('#inspColHead button.active')?.dataset.sort);
  check('sharp-sort header marks the sharp column active', sharpActiveHeader === '3', `active=${sharpActiveHeader}`);
  // right half: additionally blur the right sides of a_ref/c/d — only b_shifted stays sharp there
  await page.evaluate(() => {
    const insp = window.__inspector;
    const frames = insp.session.framesIn;
    window.__blurSharpHalf(frames[0], false);
    window.__blurSharpHalf(frames[2], false);
    window.__blurSharpHalf(frames[3], false);
    insp.setRoi({ x0: 0.52, y0: 0.25, x1: 0.98, y1: 0.75 });
  });
  await settle();
  const rightSharp = await sharpVals();
  check('sharpness flips with the selection: right selection ranks the right-sharp frame first (badge moves)',
    rightSharp.byFile['b_shifted.dng'] > rightSharp.byFile['a_ref.dng']
    && rightSharp.byFile['b_shifted.dng'] > rightSharp.byFile['d_subject.dng']
    && JSON.stringify(rightSharp.badges) === JSON.stringify(['b_shifted.dng']),
    JSON.stringify(rightSharp));
  // cleared selection: whole-frame grid (unscoreable on this 256px burst) dashes like diff/align
  await page.evaluate(() => window.__inspector.clearSubject());
  await settle();
  const clearedSharp = await page.evaluate(() => ({
    sharp: [...document.querySelectorAll('.insp-row .insp-sharp')].map((e) => e.textContent),
    diff: [...document.querySelectorAll('.insp-row .insp-diff')].map((e) => e.textContent),
  }));
  check('cleared selection: sharpness dashes with diff (whole-frame ranking unscoreable here)',
    clearedSharp.sharp.every((v) => v === '–') && clearedSharp.diff.every((v) => v === '–'),
    JSON.stringify(clearedSharp));
  // restore untouched pixels + the default centered subject + align order for the steps below
  await page.evaluate(() => {
    const insp = window.__inspector;
    insp.session.framesIn.forEach((f, i) => {
      f.data.set(window.__sharpBackup[i]);
      f.sharpSamples = null; f.sharpRoiSamples = null; f.sharpRoiSamplesKey = null;
    });
    insp.setRoi({ x0: 0.25, y0: 0.25, x1: 0.75, y1: 0.75 });
  });
  await page.click('#inspColHead button[data-sort="2"]'); // restore align order for the steps below
  await settle();

  // shift-click range selection must follow the display order, not the capture order: with
  // a_ref (display pos 1) as anchor, shift-clicking the last row selects exactly the three
  // rows seen between them — the old capture-order range (idx 0..3) would include the
  // pinned reference row too
  await page.evaluate(() => {
    [...document.querySelectorAll('.insp-row')]
      .find((r) => r.querySelector('.insp-file').textContent === 'a_ref.dng')
      .dispatchEvent(new MouseEvent('click', { bubbles: true }));
  });
  await settle();
  await page.evaluate(() => {
    const rows = [...document.querySelectorAll('.insp-row')];
    rows[rows.length - 1].dispatchEvent(new MouseEvent('click', { bubbles: true, shiftKey: true }));
  });
  await settle();
  const selNames = await page.evaluate(() =>
    [...document.querySelectorAll('.insp-row.selected .insp-file')].map((e) => e.textContent));
  check('shift-click selects the display-order range',
    JSON.stringify(selNames) === JSON.stringify(['a_ref.dng', 'b_shifted.dng', 'd_subject.dng']),
    selNames.join(','));
  // reset to a single selection so the following exclusion step is unaffected
  await page.evaluate(() => {
    [...document.querySelectorAll('.insp-row')]
      .find((r) => r.querySelector('.insp-file').textContent === 'd_subject.dng')
      .dispatchEvent(new MouseEvent('click', { bubbles: true }));
  });
  await settle();

  // exclude the subject frame via its checkbox
  await page.evaluate(() => {
    const row = [...document.querySelectorAll('.insp-row')]
      .find((r) => r.querySelector('.insp-file').textContent === 'd_subject.dng');
    row.querySelector('.insp-check').click();
  });
  const mergeAfterExclude = await page.evaluate(() => document.getElementById('actionBtn').textContent);
  check('merge counts excluded frame', /Merge 3 of 4 images/.test(mergeAfterExclude), mergeAfterExclude);

  // ---- subject mask: applying a mask switches scores to mask mode; drawing a
  // box afterwards (setRoi) overrides it again (most-recent-wins) ----
  const maskCheck = await page.evaluate(() => {
    const insp = window.__inspector;
    const MW = 256, MH = 256;
    const data = new Uint8Array(MW * MH);
    for (let y = 0; y < MH; y++) {
      for (let x = 0; x < MW; x++) {
        const dx = (x / MW - 0.5) / 0.22, dy = (y / MH - 0.5) / 0.22;
        if (dx * dx + dy * dy <= 1) data[y * MW + x] = 1;
      }
    }
    const firstRow = insp.rows.get(insp.session.comparisonFrames()[0].idx);
    const seg = { mask: data, width: MW, height: MH, bbox: { x0: 0.28, y0: 0.28, x1: 0.72, y1: 0.72 }, coverage: 0.15, score: 1 };
    insp.applySubjectMask(seg);
    const afterMask = {
      source: insp.state.subjectSource,
      roi: insp.state.roi,
      diffTitle: firstRow?.diffScore.title,
      diffScores: [...insp.diffScores.values()].length,
      alignScores: [...insp.alignScores.values()].length,
    };
    insp.setRoi({ x0: 0.25, y0: 0.25, x1: 0.75, y1: 0.75 });
    const afterBox = { source: insp.state.subjectSource, diffTitle: firstRow?.diffScore.title };
    // mask tint menu: 'hide' is a color-menu choice (scoring unaffected); a real color re-shows the tint
    const maskColorEl = document.getElementById('inspMaskColor');
    maskColorEl.value = 'hide';
    maskColorEl.dispatchEvent(new Event('change', { bubbles: true }));
    const afterHide = insp.state.maskColor;
    maskColorEl.value = 'blue';
    maskColorEl.dispatchEvent(new Event('change', { bubbles: true }));
    const afterBlue = insp.state.maskColor;
    return { afterMask, afterBox, afterHide, afterBlue };
  });
  check('subject mask: applySubjectMask switches scores to the mask',
    maskCheck.afterMask.source === 'mask' && /subject mask/.test(maskCheck.afterMask.diffTitle ?? '')
    && maskCheck.afterMask.diffScores > 0 && maskCheck.afterMask.alignScores > 0
    && Math.abs(maskCheck.afterMask.roi.x0 - 0.28) < 1e-9,
    JSON.stringify(maskCheck.afterMask));
  check('subject mask: a drawn box overrides the mask (most-recent-wins)',
    maskCheck.afterBox.source === 'box' && /subject area/.test(maskCheck.afterBox.diffTitle ?? ''),
    JSON.stringify(maskCheck.afterBox));
  check('subject mask: tint menu offers hide + colors (state follows the select)',
    maskCheck.afterHide === 'hide' && maskCheck.afterBlue === 'blue',
    JSON.stringify({ hide: maskCheck.afterHide, blue: maskCheck.afterBlue }));

  // ---- subject mask dot crawl: the 'dots' menu option draws an animated
  // dashed boundary along the mask edge (animation loop stops on switch-away)
  const crawl = await page.evaluate(async () => {
    const insp = window.__inspector;
    const MW = 256, MH = 256;
    const data = new Uint8Array(MW * MH);
    for (let y = 0; y < MH; y++) {
      for (let x = 0; x < MW; x++) if (x >= 77 && x < 179 && y >= 77 && y < 179) data[y * MW + x] = 1;
    }
    insp.applySubjectMask({ mask: data, width: MW, height: MH, bbox: { x0: 77 / 256, y0: 77 / 256, x1: 179 / 256, y1: 179 / 256 }, coverage: 0.16, score: 1 });
    const sel = document.getElementById('inspMaskColor');
    sel.value = 'dots';
    sel.dispatchEvent(new Event('change', { bubbles: true }));
    const stateDots = insp.state.maskColor;
    // sample a ±3 device-px band around the top boundary row (the dots are
    // ~3 CSS px wide; a single row can graze between disc centers)
    const topBand = () => {
      insp.drawOverlay();
      const ov = insp.el.overlay, wrap = insp.el.imageWrap;
      const rect = insp.fittedRect();
      const dpr = ov.width / Math.max(1, wrap.clientWidth);
      const y = Math.round((rect.y - wrap.scrollTop + (77.5 / 256) * rect.h) * dpr);
      const x0 = Math.round((rect.x - wrap.scrollLeft + 0.28 * rect.w) * dpr);
      const x1 = Math.round((rect.x - wrap.scrollLeft + 0.72 * rect.w) * dpr);
      const ctx = ov.getContext('2d');
      const px = [];
      for (let dy = -3; dy <= 3; dy++) {
        const d = ctx.getImageData(x0, y + dy, Math.max(1, x1 - x0), 1).data;
        for (let i = 0; i < d.length; i += 4) px.push([d[i], d[i + 1], d[i + 2], d[i + 3]]);
      }
      return px;
    };
    const dotsInBand = (px) => px.filter((p) =>
      p[3] > 150 && ((p[0] > 235 && p[1] > 235 && p[2] > 235) || (p[0] < 35 && p[1] < 35 && p[2] < 35))).length;
    const r1 = topBand();
    const on1 = dotsInBand(r1);
    await new Promise((r) => setTimeout(r, 350));
    const r2 = topBand();
    const on2 = dotsInBand(r2);
    let changed = 0;
    for (let i = 0; i < Math.min(r1.length, r2.length); i++) {
      if (r1[i][0] !== r2[i][0] || r1[i][1] !== r2[i][1] || r1[i][2] !== r2[i][2]) changed++;
    }
    const rafRunning = insp._maskCrawlRaf != null;
    // no tint fill in dot-crawl mode: the mask interior stays transparent
    const centerA = (() => {
      const ov = insp.el.overlay, wrap = insp.el.imageWrap, rect = insp.fittedRect();
      const dpr = ov.width / Math.max(1, wrap.clientWidth);
      const x = Math.round((rect.x - wrap.scrollLeft + 0.5 * rect.w) * dpr);
      const y = Math.round((rect.y - wrap.scrollTop + 0.5 * rect.h) * dpr);
      return ov.getContext('2d').getImageData(x, y, 1, 1).data[3];
    })();
    // crawl direction/speed vs zoom: image-relative geometry means the
    // screen-space shift grows with zoom and never flips/freezes (the old
    // screen-constant dash aliased into stop/reverse at deep zoom)
    const centerRow = () => {
      insp.drawOverlay();
      const ov = insp.el.overlay, wrap2 = insp.el.imageWrap;
      const rect = insp.fittedRect();
      const dpr = ov.width / Math.max(1, wrap2.clientWidth);
      const y = Math.round((rect.y - wrap2.scrollTop + (77.5 / 256) * rect.h) * dpr);
      // sample only the boundary segment inside the viewport at both zooms
      // (at 2x the visible fraction is 0.25–0.75; the mask edge spans 0.30–0.70)
      const x0 = Math.round((rect.x - wrap2.scrollLeft + 0.35 * rect.w) * dpr);
      const len = Math.max(1, Math.round(0.3 * rect.w * dpr));
      // binary black-dash pattern over a ±6 device-px band (max over rows):
      // a single row can graze the thin (1 mask unit) dashes and alias
      const ctx = ov.getContext('2d');
      const pat = new Float32Array(len);
      for (let dy = -6; dy <= 6; dy++) {
        const d = ctx.getImageData(x0, y + dy, len, 1).data;
        for (let i = 0; i < len; i++) {
          const o = i * 4;
          if (d[o + 3] > 150 && d[o] < 35 && d[o + 1] < 35 && d[o + 2] < 35) pat[i] = 1;
        }
      }
      let patOnes = 0;
      for (const v of pat) patOnes += v;
      return { row: pat, periodDev: 12 * (rect.w / 256) * dpr, patOnes };
    };
    // Circular-phase shift estimate for the periodic dash pattern:
    // correlation search alias-prone (half-period peaks win on thin dashes);
    // phase difference of the fundamental harmonic is unambiguous for
    // shifts < half a period (200 ms here = 1/6 period by design).
    const phaseShift = (a, b, periodDev) => {
      const phaseOf = (pat) => {
        let s = 0, c = 0;
        for (let i = 0; i < pat.length; i++) {
          if (!pat[i]) continue;
          const ang = (2 * Math.PI * i) / periodDev;
          s += Math.sin(ang); c += Math.cos(ang);
        }
        return Math.atan2(s, c);
      };
      let d = phaseOf(a) - phaseOf(b);
      while (d > Math.PI) d -= 2 * Math.PI;
      while (d < -Math.PI) d += 2 * Math.PI;
      return (-d * periodDev) / (2 * Math.PI);
    };
    const fit1 = centerRow();
    await new Promise((r) => setTimeout(r, 200));
    const fit2 = centerRow();
    const fitShift = phaseShift(fit1.row, fit2.row, fit1.periodDev);
    insp.setZoom(2);
    await new Promise((r) => {
      const iv = setInterval(() => { if (!insp.renderBusy) { clearInterval(iv); r(); } }, 30);
    });
    await new Promise((r) => setTimeout(r, 400)); // let the zoomed render + overlay settle
    const zoom1 = centerRow();
    await new Promise((r) => setTimeout(r, 200));
    const zoom2 = centerRow();
    const zoomShift = phaseShift(zoom1.row, zoom2.row, zoom1.periodDev);
    insp.setZoom(1);
    await new Promise((r) => {
      const iv = setInterval(() => { if (!insp.renderBusy) { clearInterval(iv); r(); } }, 30);
    });
    sel.value = 'red';
    sel.dispatchEvent(new Event('change', { bubbles: true }));
    await new Promise((r) => setTimeout(r, 250));
    return { stateDots, on1, on2, changed, rafRunning, centerA, fitShift, zoomShift, fitOnes: fit1.patOnes, zoomOnes: zoom1.patOnes, rafAfter: insp._maskCrawlRaf, stateAfter: insp.state.maskColor };
  });
  check('subject mask dot crawl: dashed boundary animates along the mask edge (no fill)',
    crawl.stateDots === 'dots' && crawl.on1 > 3 && crawl.on2 > 3 && crawl.changed > 3 && crawl.rafRunning
    && crawl.centerA === 0,
    JSON.stringify(crawl));
  check('subject mask dot crawl: switching color stops the crawl animation',
    crawl.stateAfter === 'red' && crawl.rafAfter == null, JSON.stringify(crawl));
  check('subject mask dot crawl: shift direction holds at 2x zoom (no stop/reverse aliasing, screen speed scales with zoom)',
    crawl.fitShift !== 0 && Math.sign(crawl.zoomShift) === Math.sign(crawl.fitShift)
    && Math.abs(crawl.zoomShift) > Math.abs(crawl.fitShift),
    JSON.stringify({ fitShift: crawl.fitShift, zoomShift: crawl.zoomShift, fitOnes: crawl.fitOnes, zoomOnes: crawl.zoomOnes }));

  // ---- designate a different frame as the reference ----
  // the "Make reference" button must be disabled while the reference itself is selected
  await page.evaluate(() => {
    [...document.querySelectorAll('.insp-row')]
      .find((r) => r.querySelector('.insp-file').textContent === 'c_identical.dng')
      .dispatchEvent(new MouseEvent('click', { bubbles: true }));
  });
  await settle();
  const refBtnOnRef = await page.evaluate(() => ({
    disabled: document.getElementById('inspMakeRef').disabled,
    title: document.getElementById('inspMakeRef').title,
  }));
  check('Make reference disabled while the reference is selected', refBtnOnRef.disabled,
    refBtnOnRef.title);

  // select the shifted frame and designate it (button click); the burst is re-aligned
  // against it and the view is rebuilt with the exclusion carried over
  await page.evaluate(() => {
    [...document.querySelectorAll('.insp-row')]
      .find((r) => r.querySelector('.insp-file').textContent === 'b_shifted.dng')
      .dispatchEvent(new MouseEvent('click', { bubbles: true }));
  });
  await settle();
  await page.click('#inspMakeRef');
  // re-inspection shows the progress pane, then the inspector comes back
  await page.waitForFunction(() =>
    [...document.querySelectorAll('.insp-refbadge')].length === 1
    && [...document.querySelectorAll('.insp-row')]
      .find((r) => r.querySelector('.insp-refbadge'))
      ?.querySelector('.insp-file').textContent === 'b_shifted.dng',
    { timeout: 120000 });
  const reRef = await page.evaluate(() => ({
    excludedSubject: [...document.querySelectorAll('.insp-row')]
      .find((r) => r.querySelector('.insp-file').textContent === 'd_subject.dng')
      ?.querySelector('.insp-check').classList.contains('included') === false,
    mergeText: document.getElementById('actionBtn').textContent,
    refBtnEnabled: !document.getElementById('inspMakeRef').disabled,
    refLog: document.getElementById('log').textContent.includes('as the reference…'),
  }));
  check('reference badge moved to the designated frame', true, ''); // asserted by the waitForFunction above
  check('exclusions survive the re-inspection', reRef.excludedSubject);
  check('Make reference re-enabled for another designation', reRef.refBtnEnabled);
  check('reference change logged', reRef.refLog);
  const mergeTextAfterRef = reRef.mergeText;
  check('merge bar still counts the carried exclusion', /Merge 3 of 4 images/.test(mergeTextAfterRef), mergeTextAfterRef);

  // keyboard shortcut: select the original first frame (a_ref) and press r
  await page.evaluate(() => {
    [...document.querySelectorAll('.insp-row')]
      .find((r) => r.querySelector('.insp-file').textContent === 'a_ref.dng')
      .dispatchEvent(new MouseEvent('click', { bubbles: true }));
  });
  await settle();
  await page.keyboard.press('r');
  await page.waitForFunction(() => {
    const badge = [...document.querySelectorAll('.insp-row')].find((r) => r.querySelector('.insp-refbadge'));
    return badge?.querySelector('.insp-file').textContent === 'a_ref.dng';
  }, { timeout: 120000 });
  check('r key designates the selected frame as the reference', true);

  // number keys jump to the nth visible tab (1 = Alignment, 4 = Original)
  await page.keyboard.press('4');
  await settle();
  const mode4 = await page.evaluate(() => document.querySelector('#inspModes button.active')?.dataset.mode);
  await page.keyboard.press('1');
  await settle();
  const mode1 = await page.evaluate(() => document.querySelector('#inspModes button.active')?.dataset.mode);
  await page.keyboard.press('9'); // beyond the visible tab count: no-op
  await settle();
  const mode9 = await page.evaluate(() => document.querySelector('#inspModes button.active')?.dataset.mode);
  check('number keys jump to the nth tab (4=Original, 1=Alignment, 9=no-op)',
    mode4 === 'original' && mode1 === 'alignment' && mode9 === 'alignment',
    `4→${mode4} 1→${mode1} 9→${mode9}`);

  // mode switch to Difference and back renders without errors
  await page.click('#inspModes button[data-mode="difference"]');
  await settle();
  await page.click('#inspModes button[data-mode="alignment"]');
  await settle();
  const infoAfterModes = await page.evaluate(() => window.__inspector.infoText);
  check('render info present after mode switches', infoAfterModes.length > 20, infoAfterModes.slice(0, 90));

  // Robustness (mask) tab: per-algorithm weight view driven through the real UI — the
  // session computes the selected algorithm's mask from the retained grids; the info
  // line names the algorithm, and the render is non-degenerate
  const mask = await (async () => {
    const out = {};
    await page.click('#inspModes button[data-mode="mask"]');
    await settle();
    out.fast = await page.evaluate(() => ({
      active: document.querySelector('#inspModes button[data-mode="mask"]').classList.contains('active'),
      info: window.__inspector.infoText,
      pixelated: document.getElementById('inspCanvasHolder').classList.contains('pixelated'),
    }));
    await expandPanel();
    await page.select('#mergeAlgorithm', 'hq');
    await settle();
    out.hq = await page.evaluate(() => window.__inspector.infoText);
    await page.select('#mergeAlgorithm', 'sr2');
    await settle();
    out.sr = await page.evaluate(() => window.__inspector.infoText);
    await page.select('#mergeAlgorithm', 'fast'); // restore for the rest of the run
    return out;
  })();
  check('Robustness tab renders the spatial merge weight',
    mask.fast.active && /spatial merge weight/.test(mask.fast.info) && mask.fast.pixelated,
    mask.fast.info.slice(0, 90));
  check('Robustness tab mirrors the algorithm select (frequency)', /frequency merge mismatch/.test(mask.hq),
    mask.hq.slice(0, 90));
  check('Robustness tab mirrors the algorithm select (super-res R̂)', /monochrome robustness R̂/.test(mask.sr),
    mask.sr.slice(0, 90));

  // subject box overlay: boundary stroke only (no darkened surround), color from the
  // toolbar setting
  const box = await page.evaluate(() => {
    const insp = window.__inspector;
    const ov = document.getElementById('inspOverlay');
    const sel = document.getElementById('inspRoiColor');
    const opts = [...sel.options].map((o) => o.value);
    const rect = insp.fittedRect();
    const roi = insp.state.roi;
    const x0 = Math.round(rect.x + roi.x0 * rect.w), y0 = Math.round(rect.y + roi.y0 * rect.h);
    const y1 = Math.round(rect.y + roi.y1 * rect.h);
    const ctx = ov.getContext('2d');
    const px = (x, y) => [...ctx.getImageData(x, y, 1, 1).data];
    const outside = px(2, 2); // far corner: outside the box
    sel.value = 'red';
    sel.dispatchEvent(new Event('change'));
    // the 2px stroke centers on a half-pixel coordinate; two adjacent pixels straddle it,
    // so take the more-covered one
    const mid = Math.round((y0 + y1) / 2);
    const border = [px(x0, mid), px(x0 + 1, mid)].sort((p, q) => q[3] - p[3])[0];
    const [r, g, b2, a] = border;
    // restore the default for the rest of the run
    sel.value = 'white';
    sel.dispatchEvent(new Event('change'));
    return { opts, outside, border: [r, g, b2, a] };
  });
  check('subject box color setting has the 8 colors, defaults to white',
    box.opts.length === 8 && box.opts[0] === 'white' && ['black','red','green','blue','cyan','magenta','yellow'].every((c) => box.opts.includes(c)),
    box.opts.join(','));
  check('subject box area outside the box is not darkened (transparent)',
    box.outside[3] === 0, `outside px=${box.outside}`);
  check('subject box border strokes in the chosen color (red)',
    box.border[3] === 255 && box.border[0] > 200 && box.border[1] < 60 && box.border[2] < 60,
    `border px=${box.border}`);

  // the overlay canvas overlays the viewer box exactly: an absolutely-positioned
  // sibling of the scroller in #inspMain (same size/origin as the wrap's client
  // box), so page scroll and rubber-band overscroll — which translate the wrap —
  // move it together with the image. (It used to be position:fixed, which stays
  // put while the content bounces beneath it.)
  const overlayGeom = await page.evaluate(() => {
    const ov = document.getElementById('inspOverlay');
    const clip = document.getElementById('inspOverlayClip');
    const wrap = document.getElementById('inspImageWrap');
    const r = ov.getBoundingClientRect(), w = wrap.getBoundingClientRect(), c = clip.getBoundingClientRect();
    return {
      position: getComputedStyle(ov).position,
      parentId: ov.parentElement?.id,
      clipParentId: clip.parentElement?.id,
      clipOverflow: getComputedStyle(clip).overflow,
      clipDx: c.left - w.left, clipDy: c.top - w.top,
      clipWDiff: c.width - wrap.clientWidth, clipHDiff: c.height - wrap.clientHeight,
      insideWrap: wrap.contains(ov),
      dx: r.left - w.left, dy: r.top - w.top,
      wDiff: r.width - wrap.clientWidth, hDiff: r.height - wrap.clientHeight,
    };
  });
  check('overlay canvas exactly overlays the viewer, clipped to it (absolute sibling of the scroller)',
    overlayGeom.position === 'absolute' && overlayGeom.parentId === 'inspOverlayClip'
      && overlayGeom.clipParentId === 'inspMain' && overlayGeom.clipOverflow === 'hidden' && !overlayGeom.insideWrap
      && Math.abs(overlayGeom.clipDx) <= 1 && Math.abs(overlayGeom.clipDy) <= 1
      && overlayGeom.clipWDiff === 0 && overlayGeom.clipHDiff === 0
      && Math.abs(overlayGeom.dx) <= 1 && Math.abs(overlayGeom.dy) <= 1
      && overlayGeom.wDiff === 0 && overlayGeom.hDiff === 0,
    JSON.stringify(overlayGeom));

  // the zoom badge is likewise a sibling of the scroller pinned to the viewer's
  // bottom-right corner: inner scrolling must not move it (as a scroller child
  // it anchored to the content box and drifted with the image)
  const badgeGeom = await page.evaluate(() => {
    const insp = window.__inspector;
    const badge = document.getElementById('inspZoomBadge');
    const wrap = document.getElementById('inspImageWrap');
    const meas = () => {
      const b = badge.getBoundingClientRect(), w = wrap.getBoundingClientRect();
      return {
        parentId: badge.parentElement?.id, insideWrap: wrap.contains(badge),
        rightGap: (w.left + wrap.clientWidth) - b.right,
        bottomGap: (w.top + wrap.clientHeight) - b.bottom,
      };
    };
    insp.setZoom(4, { clientX: 200, clientY: 200 });
    const before = meas();
    wrap.scrollLeft += 120;
    wrap.scrollTop += 80;
    const after = meas();
    insp.setZoom(1);
    return { before, after };
  });
  check('zoom badge pinned to viewer bottom-right, unmoved by inner scroll',
    badgeGeom.before.parentId === 'inspMain' && !badgeGeom.before.insideWrap
      && Math.abs(badgeGeom.before.rightGap - 10) <= 1.5 && Math.abs(badgeGeom.before.bottomGap - 10) <= 1.5
      && Math.abs(badgeGeom.after.rightGap - badgeGeom.before.rightGap) <= 1.5
      && Math.abs(badgeGeom.after.bottomGap - badgeGeom.before.bottomGap) <= 1.5,
    JSON.stringify(badgeGeom));

  // zoomed photo views render the visible crop at pane device resolution (1:1 detail
  // at any zoom depth), not a CSS-stretched fit-size bitmap
  await page.click('#inspModes button[data-mode="original"]');
  await settle();
  await page.evaluate(() => {
    const insp = window.__inspector;
    insp.setZoom(4, { clientX: 200, clientY: 200 });
  });
  await settle();
  const cropRender = await page.evaluate(() => {
    const c = document.getElementById('inspCanvas');
    const wrap = document.getElementById('inspImageWrap');
    return {
      pos: c.style.position, crop: !!window.__inspector._renderedCrop,
      bmp: c.width, deviceTarget: Math.round(wrap.clientWidth * Math.min(window.devicePixelRatio || 1, 2)),
      css: c.clientWidth, wrapW: wrap.clientWidth,
    };
  });
  check('zoomed photo view renders the visible crop at pane device resolution',
    cropRender.pos === 'absolute' && cropRender.crop &&
    Math.abs(cropRender.bmp - cropRender.deviceTarget) <= 8 && Math.abs(cropRender.css - cropRender.wrapW) <= 4,
    JSON.stringify(cropRender));
  await page.evaluate(() => { window.__inspector.setZoom(1); });
  await settle();

  // subject box tracking through zoom: at fit the holder is CENTERED in the wrap
  // (margin:auto → holder.offsetLeft/Top > 0), collapsing to 0 per axis as the
  // image overflows. fittedRect() used to hardcode origin (0,0), so the box was
  // shifted by the centering offset and drifted back into place while zooming
  // (stopping once both scrollbars appeared). Derive the expected border position
  // from the HOLDER geometry — not fittedRect(), which the box test above
  // (self-referentially) used — at several zooms.
  const zoomBox = await page.evaluate(() => {
    const insp = window.__inspector;
    const ov = document.getElementById('inspOverlay');
    const wrap = document.getElementById('inspImageWrap');
    const holder = document.getElementById('inspCanvasHolder');
    const sel = document.getElementById('inspRoiColor');
    if (!insp.state.roi) insp.setRoi({ x0: 0.25, y0: 0.25, x1: 0.75, y1: 0.75 });
    sel.value = 'red';
    sel.dispatchEvent(new Event('change'));
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const ctx = ov.getContext('2d');
    const samples = [];
    for (const z of [1, 1.3, 1.6, 2.5, 4]) {
      insp.setZoom(z); // synchronous: applies canvas size + redraws the overlay
      const rect = insp.fittedRect();
      const roi = insp.state.roi;
      const exCss = holder.offsetLeft - wrap.scrollLeft + roi.x0 * holder.clientWidth;
      const midCss = holder.offsetTop - wrap.scrollTop + ((roi.y0 + roi.y1) / 2) * holder.clientHeight;
      const visible = exCss >= 0 && exCss <= wrap.clientWidth && midCss >= 0 && midCss <= wrap.clientHeight;
      let border = null;
      if (visible) {
        for (let dy = -2; dy <= 2; dy++) for (let dx = -2; dx <= 2; dx++) {
          const p = [...ctx.getImageData(Math.round(exCss * dpr) + dx, Math.round(midCss * dpr) + dy, 1, 1).data];
          if (!border || p[3] > border[3]) border = p;
        }
      }
      samples.push({
        z, rectX: rect.x, holderX: holder.offsetLeft, rectY: rect.y, holderY: holder.offsetTop,
        visible, border,
      });
    }
    insp.setZoom(1);
    sel.value = 'white';
    sel.dispatchEvent(new Event('change'));
    return samples;
  });
  check('subject box tracks the image through zoom (overlay origin = holder origin)',
    zoomBox.every((s) => s.rectX === s.holderX && s.rectY === s.holderY)
      && zoomBox.filter((s) => s.visible).length >= 2
      && zoomBox.filter((s) => s.visible).every((s) => s.border?.[3] === 255 && s.border?.[0] > 200 && s.border?.[1] < 60),
    JSON.stringify(zoomBox).slice(0, 400));
  await settle(); // let the zoom-back renders land

  // zoom badge shows true photographic magnification (100% = 1 image px per
  // display px), not the internal fit-relative ×N: at internal zoom 1 ("fit")
  // the badge is the pane-fit percentage, at internal zoom 4 it quadruples.
  // Expected values derived independently from holder geometry.
  const zoomPct = await page.evaluate(() => {
    const insp = window.__inspector;
    const holder = document.getElementById('inspCanvasHolder');
    const badge = document.getElementById('inspZoomBadge');
    const dpr = window.devicePixelRatio || 1;
    const expected = () => Math.round(holder.clientWidth / insp.session.width * dpr * 100);
    insp.setZoom(1);
    const fit = { text: badge.textContent, expected: expected() };
    insp.setZoom(4, { clientX: 200, clientY: 200 });
    const zoom4 = { text: badge.textContent, expected: expected() };
    insp.setZoom(1);
    return { fit, zoom4 };
  });
  const pctOf = (t) => parseFloat(t);
  const near = (a, b) => Math.abs(a - b) <= Math.max(2, b * 0.03);
  check('zoom badge shows true magnification % (100% = 1:1 device px), visible at fit too',
    !zoomPct.fit.text.startsWith('×') && near(pctOf(zoomPct.fit.text), zoomPct.fit.expected)
      && near(pctOf(zoomPct.zoom4.text), zoomPct.zoom4.expected)
      && near(pctOf(zoomPct.zoom4.text), pctOf(zoomPct.fit.text) * 4),
    JSON.stringify(zoomPct));

  // arrow-key scrub moves the selection (in frame order)
  await page.click('#inspColHead button[data-sort="0"]');
  await page.evaluate(() => {
    const row = [...document.querySelectorAll('.insp-row')].find((r) => r.querySelector('.insp-file').textContent === 'b_shifted.dng');
    row.click();
  });
  await settle();
  await page.keyboard.press('ArrowDown');
  await settle();
  const statsAfterDown = await page.evaluate(() => window.__inspector.statsText);
  check('arrow-down selects the next frame', /frame 2/.test(statsAfterDown), statsAfterDown.slice(0, 60));

  // image-area interactions: wheel zoom, drag = subject area, esc = clear ROI
  const overlayBox = await (await page.$('#inspOverlay')).boundingBox();
  const cx = overlayBox.x + overlayBox.width / 2, cy = overlayBox.y + overlayBox.height / 2;

  await page.mouse.move(cx, cy);
  await page.mouse.wheel({ deltaY: -600 });
  // wheel zoom previews via transform and commits the real zoom ~150ms after
  // the last tick (state.zoom unchanged until then, spinner hidden during the
  // preview) — wait for the commit itself, then for the render it triggers
  await page.waitForFunction(() => window.__inspector.state.zoom > 1.3, { timeout: 10000 });
  await settle();
  const zoomed = await page.evaluate(() => ({
    badge: document.getElementById('inspZoomBadge').hidden === false,
    zoom: window.__inspector.state.zoom,
    // holder spans the whole image at the zoomed css extent
    holderW: document.getElementById('inspCanvasHolder').clientWidth,
    wrapW: document.getElementById('inspImageWrap').clientWidth,
  }));
  check('wheel zooms the image', zoomed.badge && zoomed.zoom > 1.3 && zoomed.holderW > zoomed.wrapW,
    `badge=${zoomed.badge} zoom=${zoomed.zoom.toFixed(2)} holder=${zoomed.holderW}px wrap=${zoomed.wrapW}px`);
  await page.keyboard.press('Escape'); // no ROI yet — must be a no-op
  await page.evaluate(() => { window.__inspector.state.zoom = 1; window.__inspector.applyCanvasSize(); });
  await settle();

  // "Scroll wheel zooms" option: a plain wheel over the image zooms only when the
  // option is on (off: left to the browser to scroll, event not prevented), while
  // ctrl+wheel — how Chrome/Firefox deliver trackpad pinch — always zooms.
  const wheelModes = await page.evaluate(async () => {
    const insp = window.__inspector;
    const ov = document.getElementById('inspOverlay');
    const r = ov.getBoundingClientRect();
    const dispatchWheel = (opts) => {
      const ev = new WheelEvent('wheel', {
        bubbles: true, cancelable: true,
        clientX: r.left + r.width / 2, clientY: r.top + r.height / 2, ...opts,
      });
      ov.dispatchEvent(ev);
      return { prevented: ev.defaultPrevented, zoom: insp.state.zoom };
    };
    // wheel zoom now previews via transform during the burst and commits the
    // real zoom ~150ms after the last tick — wait for the commit before reading zoom
    const dispatchZoom = async (opts) => {
      const { prevented } = dispatchWheel(opts);
      await new Promise((res) => setTimeout(res, 250));
      return { prevented, zoom: insp.state.zoom };
    };
    const scrollToZoom = document.getElementById('scrollToZoom');
    const setEnabled = (v) => {
      scrollToZoom.checked = v;
      scrollToZoom.dispatchEvent(new Event('change', { bubbles: true }));
    };
    insp.setZoom(1);
    const plainEnabled = await dispatchZoom({ deltaY: -120 });
    insp.setZoom(1);
    setEnabled(false);
    const plainDisabled = dispatchWheel({ deltaY: 240 });
    const pinchDisabled = await dispatchZoom({ deltaY: -60, ctrlKey: true });
    // zoomed in, plain wheel with the option off pans the image viewer itself
    // (the overlay sibling means a native wheel would scroll the page instead)
    const wrap = document.getElementById('inspImageWrap');
    insp.setZoom(3);
    const panBefore = { x: wrap.scrollLeft, y: wrap.scrollTop };
    const panDisabled = dispatchWheel({ deltaX: 120, deltaY: 120 });
    const panAfter = { x: wrap.scrollLeft, y: wrap.scrollTop };
    insp.setZoom(1);
    setEnabled(true);
    const pinchEnabled = await dispatchZoom({ deltaY: -60, ctrlKey: true });
    insp.setZoom(1);
    // Firefox mouse wheels report lines (deltaMode 1, ~3/notch): normalized
    // to px they must zoom like a pixel-delta notch, not by ~0.5%
    const lineMode = await dispatchZoom({ deltaY: -3, deltaMode: 1 });
    insp.setZoom(1);
    return { plainEnabled, plainDisabled, pinchDisabled, pinchEnabled, panDisabled, panBefore, panAfter, lineMode };
  });
  check('wheel option: plain wheel zooms only when enabled; ctrl-wheel (pinch) always zooms',
    wheelModes.plainEnabled.prevented && wheelModes.plainEnabled.zoom > 1
      && !wheelModes.plainDisabled.prevented && wheelModes.plainDisabled.zoom === 1
      && wheelModes.pinchDisabled.prevented && wheelModes.pinchDisabled.zoom > 1
      && wheelModes.pinchEnabled.prevented && wheelModes.pinchEnabled.zoom > 1,
    JSON.stringify(wheelModes));
  check('wheel option off: plain wheel pans the zoomed image viewer',
    wheelModes.panDisabled.prevented && wheelModes.panDisabled.zoom === 3
      && wheelModes.panAfter.y > wheelModes.panBefore.y && wheelModes.panAfter.x > wheelModes.panBefore.x,
    JSON.stringify(wheelModes));
  check('wheel: deltaMode=1 (lines) zoom is not negligible',
    wheelModes.lineMode.zoom > 1.05, JSON.stringify(wheelModes.lineMode));

  // Safari pinch drives zoom from its proprietary gesture events (cumulative
  // scale): absolute from the gesture-start zoom, and concurrent ctrl+wheel
  // events (which Safari also sends) must not fight/reset it. Chrome has no
  // GestureEvent constructor, so dispatch plain events carrying scale/coords.
  const gestureZoom = await page.evaluate(async () => {
    const insp = window.__inspector;
    const ov = document.getElementById('inspOverlay');
    const r = ov.getBoundingClientRect();
    const fire = (type, scale) => {
      const ev = new Event(type, { bubbles: true, cancelable: true });
      if (scale !== undefined) ev.scale = scale;
      Object.assign(ev, { clientX: r.left + r.width / 2, clientY: r.top + r.height / 2 });
      ov.dispatchEvent(ev);
      return ev.defaultPrevented;
    };
    insp.setZoom(1);
    const badgeEl = document.getElementById('inspZoomBadge');
    const badgeBefore = badgeEl.textContent;
    const preventedStart = fire('gesturestart');
    fire('gesturechange', 2);
    const duringGesture = insp.state.zoom; // real zoom deferred until gestureend…
    const transformDuring = document.getElementById('inspCanvasHolder').style.transform; // …but previewed live via transform
    const badgeDuring = badgeEl.textContent; // debug off: preview badge stays at the committed zoom
    ov.dispatchEvent(new WheelEvent('wheel', {
      bubbles: true, cancelable: true, ctrlKey: true, deltaY: -40,
      clientX: r.left + r.width / 2, clientY: r.top + r.height / 2,
    }));
    const afterWheelDuringGesture = insp.state.zoom;
    fire('gesturechange', 3);
    fire('gestureend');
    const afterEnd = insp.state.zoom;
    const transformAfter = document.getElementById('inspCanvasHolder').style.transform;
    const badgeAfter = badgeEl.textContent; // debug off: no timing suffix appended
    // with debug views ON, the prospective badge + timing suffix appear
    insp.setZoom(1);
    insp.setDebugViews(true);
    fire('gesturestart');
    fire('gesturechange', 2);
    const badgeDuringDebug = badgeEl.textContent;
    fire('gestureend');
    const badgeAfterDebug = badgeEl.textContent;
    insp.setDebugViews(false);
    // touchscreen pinch (Pointer Events): startZoom × current/initial distance
    const firePointer = (type, id, x, y) => ov.dispatchEvent(new PointerEvent(type, {
      bubbles: true, cancelable: true, pointerId: id, pointerType: 'touch', clientX: x, clientY: y,
    }));
    const pcx = r.left + r.width / 2, pcy = r.top + r.height / 2;
    insp.setZoom(1);
    firePointer('pointerdown', 11, pcx - 50, pcy);
    firePointer('pointerdown', 12, pcx + 50, pcy);
    firePointer('pointermove', 12, pcx + 150, pcy); // distance 100 → 200
    const touchPinchZoom = insp.state.zoom;
    firePointer('pointerup', 12, pcx + 150, pcy);
    firePointer('pointerup', 11, pcx - 50, pcy);
    insp.setZoom(1);
    // translated touch pinch: spread 100px → 300px while both fingers move
    // (+70, +40) — the content point caught at the start midpoint must end
    // under the moved midpoint (pinchTo), not stay at the frozen start point
    const tm1x = pcx + 70, tm1y = pcy + 40;
    const fracBefore = insp.contentFractionsAt(pcx, pcy);
    firePointer('pointerdown', 21, pcx - 50, pcy);
    firePointer('pointerdown', 22, pcx + 50, pcy);
    firePointer('pointermove', 21, tm1x - 150, tm1y);
    firePointer('pointermove', 22, tm1x + 150, tm1y);
    const translatedZoom = insp.state.zoom;
    const fracAfterTouch = insp.contentFractionsAt(tm1x, tm1y);
    firePointer('pointerup', 21, tm1x - 150, tm1y);
    firePointer('pointerup', 22, tm1x + 150, tm1y);
    insp.setZoom(1);
    // translated gesture pinch: same tracking through the gestureend commit
    const fracBeforeG = insp.contentFractionsAt(pcx, pcy);
    const fireAt = (type, scale, x, y) => {
      const ev = new Event(type, { bubbles: true, cancelable: true });
      if (scale !== undefined) ev.scale = scale;
      Object.assign(ev, { clientX: x, clientY: y });
      ov.dispatchEvent(ev);
    };
    fireAt('gesturestart', 1, pcx, pcy);
    fireAt('gesturechange', 3, tm1x, tm1y);
    const gesturePreviewTransform = document.getElementById('inspCanvasHolder').style.transform;
    fireAt('gestureend', undefined, tm1x, tm1y);
    const translatedGestureZoom = insp.state.zoom;
    const fracAfterGesture = insp.contentFractionsAt(tm1x, tm1y);
    insp.setZoom(1);
    // wheel burst with a moving cursor: preview translates, commit tracks
    const fracBeforeW = insp.contentFractionsAt(pcx, pcy);
    const dispatchWheelAt = (x, y) => ov.dispatchEvent(new WheelEvent('wheel', {
      bubbles: true, cancelable: true, clientX: x, clientY: y, deltaY: -600,
    }));
    dispatchWheelAt(pcx, pcy);
    dispatchWheelAt(pcx + 60, pcy + 30);
    const wheelPreviewTransform = document.getElementById('inspCanvasHolder').style.transform;
    await new Promise((res) => setTimeout(res, 300)); // settle commit
    const wheelMovedZoom = insp.state.zoom;
    const fracAfterWheel = insp.contentFractionsAt(pcx + 60, pcy + 30);
    insp.setZoom(1);
    // dual-driver (iOS fires touch-pointer AND gesture* for one pinch):
    // touch started first → touch owns; gesture must not preview/commit
    // on top of the touch-driven layout (double-zoom + snap at gestureend)
    const fracBeforeD = insp.contentFractionsAt(pcx, pcy);
    firePointer('pointerdown', 31, pcx - 50, pcy);
    firePointer('pointerdown', 32, pcx + 50, pcy);
    fireAt('gesturestart', 1, pcx, pcy);
    fireAt('gesturechange', 2, pcx + 30, pcy + 20);
    firePointer('pointermove', 31, tm1x - 150, tm1y);
    firePointer('pointermove', 32, tm1x + 150, tm1y);
    const dualTransformDuring = document.getElementById('inspCanvasHolder').style.transform;
    fireAt('gesturechange', 3, tm1x, tm1y);
    firePointer('pointermove', 31, tm1x - 125, tm1y);
    firePointer('pointermove', 32, tm1x + 125, tm1y);
    fireAt('gestureend', undefined, tm1x, tm1y);
    const dualZoom = insp.state.zoom;
    const fracAfterDual = insp.contentFractionsAt(tm1x, tm1y);
    firePointer('pointerup', 31, tm1x - 125, tm1y);
    firePointer('pointerup', 32, tm1x + 125, tm1y);
    insp.setZoom(1);
    // handover: touch driver dies mid-gesture (pointercancel) → gesture
    // takes over from the current zoom/scale with no jump, commits tracked
    const fracBeforeH = insp.contentFractionsAt(pcx, pcy);
    firePointer('pointerdown', 41, pcx - 50, pcy);
    firePointer('pointerdown', 42, pcx + 50, pcy);
    fireAt('gesturestart', 1, pcx, pcy);
    fireAt('gesturechange', 3, pcx, pcy);
    firePointer('pointermove', 41, pcx - 150, pcy);
    firePointer('pointermove', 42, pcx + 150, pcy); // touch zoom 3
    const cancelP = (id, x, y) => ov.dispatchEvent(new PointerEvent('pointercancel', {
      bubbles: true, cancelable: true, pointerId: id, pointerType: 'touch', clientX: x, clientY: y,
    }));
    cancelP(41, pcx - 150, pcy); // handover: baseZoom 3 @ gesture scale 3
    cancelP(42, pcx + 150, pcy);
    fireAt('gesturechange', 6, tm1x, tm1y);
    const handoverTransform = document.getElementById('inspCanvasHolder').style.transform;
    fireAt('gestureend', undefined, tm1x, tm1y);
    const handoverZoom = insp.state.zoom;
    const fracAfterHandover = insp.contentFractionsAt(tm1x, tm1y);
    insp.setZoom(1);
    return {
      preventedStart, duringGesture, transformDuring, afterWheelDuringGesture, afterEnd, transformAfter,
      touchPinchZoom, badgeBefore, badgeDuring, badgeAfter, badgeDuringDebug, badgeAfterDebug,
      translatedZoom, fracBefore, fracAfterTouch, translatedGestureZoom, fracBeforeG, fracAfterGesture,
      gesturePreviewTransform, wheelPreviewTransform, wheelMovedZoom, fracBeforeW, fracAfterWheel,
      dualTransformDuring, dualZoom, fracBeforeD, fracAfterDual,
      handoverTransform, handoverZoom, fracBeforeH, fracAfterHandover,
    };
  });
  check('Safari gesture pinch previews via transform, applies start × scale at gestureend, ctrl-wheel during it ignored',
    gestureZoom.preventedStart && gestureZoom.duringGesture === 1
      && gestureZoom.transformDuring === 'scale(2)'
      && gestureZoom.afterWheelDuringGesture === 1 && gestureZoom.afterEnd === 3
      && gestureZoom.transformAfter === '',
    JSON.stringify(gestureZoom));
  check('pinch/wheel preview badge + gesture timings hidden unless debug views enabled',
    gestureZoom.badgeDuring === gestureZoom.badgeBefore
      && !gestureZoom.badgeAfter.includes('first@')
      && gestureZoom.badgeDuringDebug.includes('(pinch)')
      && gestureZoom.badgeAfterDebug.includes('first@'),
    JSON.stringify(gestureZoom));
  check('touch pointer pinch zooms by finger-distance ratio',
    gestureZoom.touchPinchZoom === 2, JSON.stringify(gestureZoom));
  const fracTracks = (a, b) => Math.abs(a.x - b.x) < 0.01 && Math.abs(a.y - b.y) < 0.01;
  check('translated touch pinch: start pixel ends under the moved midpoint',
    Math.abs(gestureZoom.translatedZoom - 3) < 0.05
    && fracTracks(gestureZoom.fracAfterTouch, gestureZoom.fracBefore),
    JSON.stringify({ z: gestureZoom.translatedZoom, before: gestureZoom.fracBefore, after: gestureZoom.fracAfterTouch }));
  check('translated gesture pinch: start pixel ends under the final pinch point',
    Math.abs(gestureZoom.translatedGestureZoom - 3) < 0.05
    && fracTracks(gestureZoom.fracAfterGesture, gestureZoom.fracBeforeG),
    JSON.stringify({ z: gestureZoom.translatedGestureZoom, before: gestureZoom.fracBeforeG, after: gestureZoom.fracAfterGesture }));
  // preview translation: during the gesture the holder transform must
  // already carry the midpoint movement (no snap at gestureend/commit)
  const parsePreview = (t) => /translate\(([-\d.]+)px, ([-\d.]+)px\) scale\(([-\d.]+)\)/.exec(t || '');
  const gpT = parsePreview(gestureZoom.gesturePreviewTransform);
  check('gesture preview translates with the pinch point (no snap at gestureend)',
    !!gpT && Math.abs(parseFloat(gpT[1]) - 70) < 1.5 && Math.abs(parseFloat(gpT[2]) - 40) < 1.5
    && Math.abs(parseFloat(gpT[3]) - 3) < 0.05,
    JSON.stringify(gestureZoom.gesturePreviewTransform));
  const wpT = parsePreview(gestureZoom.wheelPreviewTransform);
  check('wheel burst with moving cursor: preview translates and commit tracks',
    !!wpT && Math.abs(parseFloat(wpT[1]) - 60) < 1.5 && Math.abs(parseFloat(wpT[2]) - 30) < 1.5
    && Math.abs(parseFloat(wpT[3]) - gestureZoom.wheelMovedZoom) < 0.1
    && fracTracks(gestureZoom.fracAfterWheel, gestureZoom.fracBeforeW),
    JSON.stringify({ t: gestureZoom.wheelPreviewTransform, z: gestureZoom.wheelMovedZoom, after: gestureZoom.fracAfterWheel, before: gestureZoom.fracBeforeW }));
  check('dual-driver (touch+gesture): touch owns, no gesture preview/commit fight',
    gestureZoom.dualTransformDuring === '' && Math.abs(gestureZoom.dualZoom - 2.5) < 0.05
    && fracTracks(gestureZoom.fracAfterDual, gestureZoom.fracBeforeD),
    JSON.stringify({ t: gestureZoom.dualTransformDuring, z: gestureZoom.dualZoom, before: gestureZoom.fracBeforeD, after: gestureZoom.fracAfterDual }));
  const hpT = parsePreview(gestureZoom.handoverTransform);
  check('handover: pointercancel mid-gesture hands over to gesture driver seamlessly',
    !!hpT && Math.abs(parseFloat(hpT[1]) - 70) < 1.5 && Math.abs(parseFloat(hpT[2]) - 40) < 1.5
    && Math.abs(parseFloat(hpT[3]) - 2) < 0.05
    && Math.abs(gestureZoom.handoverZoom - 6) < 0.05
    && fracTracks(gestureZoom.fracAfterHandover, gestureZoom.fracBeforeH),
    JSON.stringify({ t: gestureZoom.handoverTransform, z: gestureZoom.handoverZoom, before: gestureZoom.fracBeforeH, after: gestureZoom.fracAfterHandover }));

  // ---- subject tools: lasso creates a mask; paint adds, eraser removes ----
  await page.click('#inspToolLasso');
  await page.mouse.move(cx - 50, cy - 40);
  await page.mouse.down();
  await page.mouse.move(cx + 50, cy - 40);
  await page.mouse.move(cx + 50, cy + 40);
  await page.mouse.move(cx - 50, cy + 40);
  await page.mouse.up();
  await settle();
  const lassoState = await page.evaluate(() => {
    const insp = window.__inspector;
    return {
      tool: insp.state.subjectTool,
      source: insp.state.subjectSource,
      coverage: insp.session.subjectMask?.coverage ?? null,
      device: insp.session.subjectMask?.device ?? null,
    };
  });
  check('lasso tool: dragged outline becomes the subject mask',
    lassoState.tool === 'lasso' && lassoState.source === 'mask' && lassoState.coverage > 0.005
    && lassoState.device === 'lasso', JSON.stringify(lassoState));

  await page.click('#inspToolPaint');
  const brushWrapShown = await page.evaluate(() => !document.getElementById('inspBrushWrap').hidden);
  await page.evaluate(() => {
    const el = document.getElementById('inspBrushSize');
    el.value = '10';
    el.dispatchEvent(new Event('input', { bubbles: true }));
  });
  const brush10 = await page.evaluate(() => window.__inspector.state.brush.size);
  await page.mouse.move(cx - 80, cy);
  await page.mouse.down();
  await page.mouse.move(cx + 80, cy);
  await page.mouse.up();
  await settle();
  const paintState = await page.evaluate(() => ({
    wrapShown: !document.getElementById('inspBrushWrap').hidden,
    coverage: window.__inspector.session.subjectMask?.coverage ?? null,
  }));
  check('paint tool: brush wrap shows, size slider applies, stroke adds coverage',
    brushWrapShown && paintState.wrapShown && Math.abs(brush10 - 0.1) < 1e-9
    && paintState.coverage > lassoState.coverage,
    JSON.stringify({ brushWrapShown, brush10, ...paintState, lasso: lassoState.coverage }));

  await page.click('#inspToolErase');
  await page.mouse.move(cx - 80, cy);
  await page.mouse.down();
  await page.mouse.move(cx + 80, cy);
  await page.mouse.up();
  await settle();
  const eraseCov = await page.evaluate(() => window.__inspector.session.subjectMask?.coverage ?? null);
  check('eraser tool: stroke removes coverage again',
    eraseCov != null && eraseCov < paintState.coverage,
    JSON.stringify({ eraseCov, paintCov: paintState.coverage }));
  await page.click('#inspToolBox');
  const boxToolState = await page.evaluate(() => ({
    tool: window.__inspector.state.subjectTool,
    brushHidden: document.getElementById('inspBrushWrap').hidden,
    boxActive: document.getElementById('inspToolBox').classList.contains('active'),
  }));
  check('box tool: re-selecting Box hides brush controls and highlights Box',
    boxToolState.tool === 'box' && boxToolState.brushHidden && boxToolState.boxActive,
    JSON.stringify(boxToolState));

  // SlimSAM hover preview (stubbed decoder): moving the cursor previews a
  // mask at that spot; moving elsewhere updates it; clicking applies it.
  await page.evaluate(() => {
    const insp = window.__inspector;
    insp._segmentationHandle = async () => ({ stub: true });
    insp._decodePromptLocked = async (handle, prompt) => {
      const MW = 128, MH = 128;
      const data = new Uint8Array(MW * MH);
      const cxp = prompt.cx * MW, cyp = prompt.cy * MH;
      let covered = 0, minX = MW, minY = MH, maxX = -1, maxY = -1;
      for (let y = 0; y < MH; y++) {
        for (let x = 0; x < MW; x++) {
          if (Math.hypot(x - cxp, y - cyp) > 24) continue;
          data[y * MW + x] = 1;
          covered++;
          if (x < minX) minX = x;
          if (x > maxX) maxX = x;
          if (y < minY) minY = y;
          if (y > maxY) maxY = y;
        }
      }
      return {
        mask: data, width: MW, height: MH, score: 0.9, device: 'stub',
        coverage: covered / (MW * MH),
        bbox: { x0: minX / MW, y0: minY / MH, x1: (maxX + 1) / MW, y1: (maxY + 1) / MH },
        candidates: null, chosenIndex: 0,
      };
    };
    document.getElementById('inspToolSlimsam').click();
  });
  await page.mouse.move(cx - 60, cy - 30);
  await page.waitForFunction(() => window.__inspector._segPreviewSeg != null, { timeout: 30000 });
  const preview1 = await page.evaluate(() => {
    const insp = window.__inspector;
    const b = insp._segPreviewSeg.bbox;
    return {
      tool: insp.state.subjectTool,
      pos: insp._segPreviewPos,
      center: { u: (b.x0 + b.x1) / 2, v: (b.y0 + b.y1) / 2 },
    };
  });
  check('SlimSAM hover: moving the cursor previews a mask at the cursor',
    preview1.tool === 'slimsam'
    && Math.abs(preview1.center.u - preview1.pos.u) < 0.05
    && Math.abs(preview1.center.v - preview1.pos.v) < 0.05,
    JSON.stringify(preview1));
  await page.mouse.move(cx + 70, cy + 35);
  await page.waitForFunction((prev) => {
    const p = window.__inspector._segPreviewPos;
    return p != null && Math.hypot(p.u - prev.u, p.v - prev.v) > 0.05;
  }, { timeout: 30000 }, preview1.pos);
  await page.mouse.down();
  await page.mouse.up();
  await settle();
  const previewApplied = await page.evaluate(() => ({
    source: window.__inspector.state.subjectSource,
    device: window.__inspector.session.subjectMask?.device ?? null,
  }));
  check('SlimSAM hover: clicking applies the previewed mask',
    previewApplied.source === 'mask' && previewApplied.device === 'stub',
    JSON.stringify(previewApplied));

  // selection modifiers: Shift+click adds the segmented region, Alt+click subtracts it
  const covOf = () => page.evaluate(() => window.__inspector.session.subjectMask?.coverage ?? null);
  const covBeforeAdd = await covOf();
  await new Promise((r) => setTimeout(r, 500)); // clear the double-click window from the preview click
  await page.mouse.move(cx - 120, cy - 60);
  await page.keyboard.down('Shift');
  await page.mouse.down();
  await page.mouse.up();
  await page.keyboard.up('Shift');
  await page.waitForFunction((prev) => (window.__inspector.session.subjectMask?.coverage ?? 0) > prev + 0.01,
    { timeout: 30000 }, covBeforeAdd);
  check('SlimSAM modifiers: Shift+click adds the segment to the selection', true,
    `coverage ${covBeforeAdd?.toFixed(4)} -> ${(await covOf())?.toFixed(4)}`);
  const covAfterAdd = await covOf();
  await new Promise((r) => setTimeout(r, 500));
  await page.keyboard.down('Alt');
  await page.mouse.down();
  await page.mouse.up();
  await page.keyboard.up('Alt');
  await page.waitForFunction((prev) => (window.__inspector.session.subjectMask?.coverage ?? 0) < prev - 0.01,
    { timeout: 30000 }, covAfterAdd);
  check('SlimSAM modifiers: Alt+click subtracts the segment from the selection', true,
    `coverage ${covAfterAdd?.toFixed(4)} -> ${(await covOf())?.toFixed(4)}`);

  // box modifiers: Shift+drag unions the rect into the mask, Alt+drag cuts it out
  await page.click('#inspToolBox');
  const covBeforeBoxAdd = await covOf();
  await page.keyboard.down('Shift');
  await page.mouse.move(cx - 160, cy - 100);
  await page.mouse.down();
  await page.mouse.move(cx - 20, cy - 10);
  await page.mouse.up();
  await page.keyboard.up('Shift');
  await settle();
  const boxAddState = await page.evaluate(() => ({
    source: window.__inspector.state.subjectSource,
    coverage: window.__inspector.session.subjectMask?.coverage ?? null,
  }));
  check('box modifiers: Shift+drag adds the rectangle to the mask selection',
    boxAddState.source === 'mask' && boxAddState.coverage > covBeforeBoxAdd + 0.005,
    JSON.stringify({ ...boxAddState, before: covBeforeBoxAdd }));
  await page.keyboard.down('Alt');
  await page.mouse.move(cx - 160, cy - 100);
  await page.mouse.down();
  await page.mouse.move(cx - 20, cy - 10);
  await page.mouse.up();
  await page.keyboard.up('Alt');
  await settle();
  const covAfterBoxSub = await covOf();
  check('box modifiers: Alt+drag subtracts the rectangle from the mask selection',
    covAfterBoxSub < boxAddState.coverage - 0.005,
    JSON.stringify({ afterSub: covAfterBoxSub, afterAdd: boxAddState.coverage }));

  // modifier badge: holding Shift/Alt shows a +/− badge southeast of the cursor
  await page.click('#inspToolPaint');
  const badgeAt = () => page.evaluate(() => {
    const insp = window.__inspector;
    const ov = document.getElementById('inspOverlay');
    const ctx = ov.getContext('2d');
    const wrap = insp.el.imageWrap;
    const full = insp.fittedRect();
    const rect = { x: full.x - wrap.scrollLeft, y: full.y - wrap.scrollTop, w: full.w, h: full.h };
    const rCss = (insp.state.brush.size * rect.w) / 2;
    const px = rect.x + insp._cursor.u * rect.w + rCss * 0.75 + 4;
    const py = rect.y + insp._cursor.v * rect.h + rCss * 0.75 - 4;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const data = ctx.getImageData(Math.round(px * dpr), Math.round(py * dpr), 1, 1).data;
    return { mod: insp._cursorMod, r: data[0], g: data[1], a: data[3] };
  });
  await page.keyboard.down('Shift');
  await page.mouse.move(cx + 40, cy + 30);
  await settle();
  const badgeAdd = await badgeAt();
  check('cursor badge: Shift shows a green + badge southeast of the cursor',
    badgeAdd.mod === 'add' && badgeAdd.g > badgeAdd.r && badgeAdd.a > 200, JSON.stringify(badgeAdd));
  await page.keyboard.up('Shift');
  await page.keyboard.down('Alt');
  await page.mouse.move(cx + 41, cy + 31);
  await settle();
  const badgeSub = await badgeAt();
  check('cursor badge: Alt shows a red − badge southeast of the cursor',
    badgeSub.mod === 'subtract' && badgeSub.r > badgeSub.g && badgeSub.a > 200, JSON.stringify(badgeSub));
  await page.keyboard.up('Alt');

  // brush-size slider drag: a screen-space circle centered on the actual
  // mouse (over the slider) shows the current brush size while dragging
  await page.mouse.move(cx + 40, cy + 30);
  await settle();
  const sliderBox = await page.$eval('#inspBrushSize', (el) => {
    const r = el.getBoundingClientRect();
    return { x: r.x, y: r.y, w: r.width, h: r.height, value: el.value };
  });
  await page.mouse.move(sliderBox.x + sliderBox.w / 2, sliderBox.y + sliderBox.h / 2);
  await page.mouse.down();
  const mouseAt = { x: sliderBox.x + sliderBox.w * 0.75, y: sliderBox.y + sliderBox.h / 2 };
  await page.mouse.move(mouseAt.x, mouseAt.y, { steps: 5 });
  await settle();
  const sampleCircle = (expected) => page.evaluate((exp) => {
    const insp = window.__inspector;
    const el = document.getElementById('inspBrushCursor');
    const shown = !!el && el.style.display !== 'none' && el.isConnected;
    const r = el?.getBoundingClientRect();
    const center = r ? { x: r.x + r.width / 2, y: r.y + r.height / 2 } : null;
    const expectedR = (insp.state.brush.size * insp.fittedRect().w) / 2;
    const drawnR = r ? (r.width - 8) / 2 : null; // element includes 4px padding per side
    let whitePts = 0;
    if (shown && drawnR > 2) {
      const ctx = el.getContext('2d');
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const c = el.width / 2 / dpr * dpr; // canvas backing center px
      for (let i = 0; i < 24; i++) {
        const a = (i / 24) * Math.PI * 2;
        const px = Math.round(c + Math.cos(a) * drawnR * dpr);
        const py = Math.round(c + Math.sin(a) * drawnR * dpr);
        if (px < 0 || py < 0 || px >= el.width || py >= el.height) continue;
        const d = ctx.getImageData(px, py, 1, 1).data;
        if (d[3] > 150 && d[0] > 180 && d[1] > 180 && d[2] > 180) whitePts++;
      }
    }
    return {
      sliding: insp._brushSliding, cursorNull: !insp._cursor, shown, center,
      centerErr: center && exp ? Math.hypot(center.x - exp.x, center.y - exp.y) : null,
      drawnR, expectedR, whitePts, size: insp.state.brush.size,
    };
  }, expected ?? null);
  const duringSlide = await sampleCircle(mouseAt);
  check('brush circle is centered on the mouse while the size slider is dragged',
    duringSlide.sliding && duringSlide.cursorNull && duringSlide.shown
    && duringSlide.centerErr < 3 && Math.abs(duringSlide.drawnR - duringSlide.expectedR) < 2
    && duringSlide.whitePts >= 3, JSON.stringify(duringSlide));
  await page.mouse.up();
  await settle();
  const afterSlide = await sampleCircle(null);
  check('brush circle hides again when the size slider is released',
    !afterSlide.sliding && !afterSlide.shown, JSON.stringify({ duringSlide, afterSlide }));
  // restore the pre-drag brush size for the tests below
  await page.evaluate((v) => {
    const el = document.getElementById('inspBrushSize');
    el.value = v; el.dispatchEvent(new Event('input', { bubbles: true }));
  }, sliderBox.value);
  await page.click('#inspToolBox'); // restore the default tool for the drag tests below

  // gesture preview at CROPPED zoom: the crop canvas alone would reveal black
  // holder area when transform-scaled down, so a full-frame preview bitmap is
  // swapped in for the gesture (and removed again at gestureend)
  const cropPreview = await page.evaluate(async () => {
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
    if (insp.state.mode !== 'original') insp.setMode('original');
    insp.setZoom(4, { clientX: r.left + 100, clientY: r.top + 100 });
    for (let i = 0; i < 40 && !insp._renderedCrop; i++) await new Promise((res) => setTimeout(res, 50));
    const cropped = !!insp._renderedCrop;
    if (!insp.state.roi) insp.setRoi({ x0: 0.25, y0: 0.25, x1: 0.75, y1: 0.75 });
    fire('gesturestart', 1);
    // zoom OUT first: box edges outside the viewport at gesture start must
    // appear during the preview (strokes redrawn at prospective geometry),
    // not only after gestureend's real zoom
    fire('gesturechange', 0.25);
    const wrapEl = document.getElementById('inspImageWrap');
    const full0 = insp.fittedRect();
    const rect0 = { x: full0.x - wrapEl.scrollLeft, y: full0.y - wrapEl.scrollTop, w: full0.w, h: full0.h };
    const pvx = r.width / 2, pvy = r.height / 2;
    const prect = {
      x: pvx + (rect0.x - pvx) * 0.25, y: pvy + (rect0.y - pvy) * 0.25,
      w: rect0.w * 0.25, h: rect0.h * 0.25,
    };
    const roiNow = insp.state.roi;
    const ex = prect.x + roiNow.x0 * prect.w;
    const ey = prect.y + ((roiNow.y0 + roiNow.y1) / 2) * prect.h;
    const dprOv = Math.min(window.devicePixelRatio || 1, 2);
    const ovCtx = ov.getContext('2d');
    let edgeAlpha = 0;
    for (let dy = -2; dy <= 2; dy++) for (let dx = -2; dx <= 2; dx++) {
      edgeAlpha = Math.max(edgeAlpha,
        ovCtx.getImageData(Math.round(ex * dprOv) + dx, Math.round(ey * dprOv) + dy, 1, 1).data[3]);
    }
    fire('gesturechange', 2);
    // transform preview applies immediately, and the full-frame preview is
    // populated synchronously from the fit-size cache (no async copy)
    const immediate = { transform: holder.style.transform, display: preview.style.display };
    for (let i = 0; i < 40 && preview.style.display !== 'block'; i++) await new Promise((res) => setTimeout(res, 50));
    const swapped = {
      display: preview.style.display, w: preview.width, h: preview.height,
      transform: holder.style.transform,
      canvasVisibility: document.getElementById('inspCanvas').style.visibility,
      centerAlpha: preview.getContext('2d').getImageData(preview.width >> 1, preview.height >> 1, 1, 1).data[3],
    };
    fire('gestureend');
    const after = {
      zoom: insp.state.zoom, display: preview.style.display,
      transform: holder.style.transform,
      canvasVisibility: document.getElementById('inspCanvas').style.visibility,
    };
    insp.setZoom(1);
    return { cropped, immediate, swapped, after, edgeAlpha };
  });
  check('gesture at cropped zoom previews with full-frame bitmap (no black borders), clears at end',
    cropPreview.cropped && cropPreview.edgeAlpha > 0
      && cropPreview.immediate.transform === 'scale(2)' && cropPreview.immediate.display === 'block'
      && cropPreview.swapped.display === 'block' && cropPreview.swapped.w > 0
      && cropPreview.swapped.centerAlpha > 0
      && cropPreview.swapped.transform === 'scale(2)' && cropPreview.swapped.canvasVisibility === 'hidden'
      && cropPreview.after.zoom === 8 && cropPreview.after.display === 'none'
      && cropPreview.after.transform === '' && cropPreview.after.canvasVisibility === '',
    JSON.stringify(cropPreview));
  await settle();

  // drag a subject-area rectangle on the left part of the image
  await page.mouse.move(cx - overlayBox.width * 0.3, cy - overlayBox.height * 0.2);
  await page.mouse.down();
  await page.mouse.move(cx - overlayBox.width * 0.1, cy + overlayBox.height * 0.2, { steps: 8 });
  await page.mouse.up();
  await settle();
  const roiState = await page.evaluate(() => ({
    roi: window.__inspector.state.roi,
    clearBtn: document.getElementById('inspClearRoi').hidden === false,
    hasAnchorState: 'anchor' in window.__inspector.state || 'anchorManual' in window.__inspector.state,
    clearAnchorBtn: document.getElementById('inspClearAnchor') !== null,
    renderedInfo: window.__inspector.state.renderedInfo,
  }));
  check('drag sets the subject area', roiState.roi != null && roiState.clearBtn,
    `roi=${JSON.stringify(roiState.roi)}`);
  check('anchor UI/state removed; alignment view is subject-medoid-relative',
    !roiState.hasAnchorState && !roiState.clearAnchorBtn && /subject medoid/.test(roiState.renderedInfo),
    `info=${roiState.renderedInfo.slice(0, 120)}`);

  // a plain click with the Box tool does nothing (no anchor to set)
  const roiBeforeClick = await page.evaluate(() => JSON.stringify(window.__inspector.state.roi));
  await page.mouse.move(cx + overlayBox.width * 0.25, cy + overlayBox.height * 0.1);
  await page.mouse.down();
  await page.mouse.up();
  await settle();
  const afterClick = await page.evaluate(() => JSON.stringify(window.__inspector.state.roi));
  check('plain click does not change the subject (no anchor)',
    afterClick === roiBeforeClick, `roi=${afterClick}`);

  // escape clears the subject area
  await page.keyboard.press('Escape');
  await settle();
  const escState = await page.evaluate(() => window.__inspector.state.roi);
  check('escape clears the subject area', escState === null);

  // "Set subject from autofocus point": hidden until an AF area exists (the synthetic
  // DNGs have none — applyAfAreaRoi(null) has run by now), revealed when one is supplied,
  // and clicking it applies the area as a user edit (roiTouched, Clear subject appears)
  const afHidden = await page.evaluate(() => document.getElementById('inspSetAfRoi').hidden);
  check('AF-subject button hidden without AF metadata', afHidden === true);
  await page.evaluate(() => window.__inspector.applyAfAreaRoi({ x0: 0.3, y0: 0.3, x1: 0.6, y1: 0.6 }));
  const afShown = await page.evaluate(() => ({
    hidden: document.getElementById('inspSetAfRoi').hidden,
  }));
  check('AF-subject button appears once an AF area exists', afShown.hidden === false);
  await page.click('#inspSetAfRoi');
  await settle();
  const afApplied = await page.evaluate(() => {
    const s = window.__inspector.state;
    return { roi: s.roi, touched: s.roiTouched, clearBtn: !document.getElementById('inspClearRoi').hidden,
             hasAnchorState: 'anchor' in s };
  });
  check('AF-subject button applies the detected area',
    afApplied.touched && afApplied.clearBtn && !afApplied.hasAnchorState
    && Math.abs(afApplied.roi.x0 - 0.3) < 1e-9 && Math.abs(afApplied.roi.y0 - 0.3) < 1e-9
    && Math.abs(afApplied.roi.x1 - 0.6) < 1e-9 && Math.abs(afApplied.roi.y1 - 0.6) < 1e-9,
    `roi=${JSON.stringify(afApplied.roi)}`);

  // ---- edge-prior aligner toggle re-inspects immediately ----
  // The Alignment view shows the inspection grids, so switching planAlign
  // to/from 'pyramid+edgePrior' mid-session must re-run the inspection
  // (same reference) rather than silently keeping the previous alignment.
  // The edge-map provider is stubbed via the window.__edgeMapForFrame seam.
  // select a non-default frame first: the toggle re-inspections must keep it
  await page.evaluate(() => {
    const row = [...document.querySelectorAll('.insp-row')]
      .find((r) => r.querySelector('.insp-file').textContent === 'd_subject.dng');
    row.dispatchEvent(new MouseEvent('click', { bubbles: true }));
  });
  await settle();
  const selBefore = await page.evaluate(() => window.__inspector.state.selectedIdx);
  const hadEdgeBefore = await page.evaluate(() => !!window.__inspector.session.edgeMap);
  const depthVisibleBefore = await page.evaluate(() => !document.getElementById('depthEdgePriorWrap').hidden);
  await page.evaluate(() => {
    window.__edgeMapForFrame = async () => ({
      edge: new Float32Array(64).fill(0), width: 8, height: 8, sources: { sam: true, depth: false },
    });
    const ma = document.getElementById('mergeAlgorithm');
    ma.value = 'custom'; ma.dispatchEvent(new Event('change', { bubbles: true }));
    const pa = document.getElementById('planAlign');
    pa.value = 'pyramid+edgePrior'; pa.dispatchEvent(new Event('change', { bubbles: true }));
  });
  await page.waitForFunction(() => !!window.__inspector?.session?.edgeMap, { timeout: 60000 });
  const hasEdgeAfter = await page.evaluate(() => !!window.__inspector.session.edgeMap);
  const depthVisibleAfter = await page.evaluate(() => !document.getElementById('depthEdgePriorWrap').hidden);
  const selAfterToggle = await page.evaluate(() => window.__inspector.state.selectedIdx);
  check('edge-prior toggle re-inspects and the session carries the edge map',
    hadEdgeBefore === false && hasEdgeAfter === true && selAfterToggle === selBefore,
    `hadEdgeBefore=${hadEdgeBefore} hasEdgeAfter=${hasEdgeAfter} selBefore=${selBefore} selAfter=${selAfterToggle}`);
  check('Depth-edge prior checkbox is shown only for the edge-prior aligner',
    depthVisibleBefore === false && depthVisibleAfter === true,
    `before=${depthVisibleBefore} after=${depthVisibleAfter}`);
  // zoom, viewport center and tab survive the re-inspection (toggle back)
  await page.evaluate(() => {
    const insp = window.__inspector;
    insp.setZoom(2.5);
    insp.setMode('warped');
  });
  await page.waitForFunction(() =>
    window.__inspector._renderedMode === 'warped' && !window.__inspector.renderBusy, { timeout: 30000 });
  // pan off-center so the preserved center is meaningfully non-central
  await page.evaluate(() => {
    const wrap = window.__inspector.el.imageWrap;
    wrap.scrollLeft += 120; wrap.scrollTop += 80;
    wrap.dispatchEvent(new Event('scroll', { bubbles: true }));
  });
  await page.waitForFunction(() =>
    window.__inspector._renderedMode === 'warped' && !window.__inspector.renderBusy, { timeout: 30000 });
  await settle();
  const viewBefore = await page.evaluate(() => ({
    zoom: window.__inspector.state.zoom,
    center: window.__inspector.viewCenterFractions(),
    mode: window.__inspector.state.mode,
    selectedIdx: window.__inspector.state.selectedIdx,
  }));
  await page.evaluate(() => {
    window.__edgeSession1 = window.__inspector.session;
    const pa = document.getElementById('planAlign');
    pa.value = 'pyramid'; pa.dispatchEvent(new Event('change', { bubbles: true }));
  });
  await page.waitForFunction(() =>
    !!window.__inspector?.session && window.__inspector.session !== window.__edgeSession1
    && !window.__inspector.session.edgeMap, { timeout: 60000 });
  check('toggling back to the plain pyramid re-inspects without an edge map', true);
  await page.waitForFunction(() =>
    window.__inspector._renderedMode === 'warped' && !window.__inspector.renderBusy, { timeout: 30000 });
  const viewAfter = await page.evaluate(() => ({
    zoom: window.__inspector.state.zoom,
    center: window.__inspector.viewCenterFractions(),
    mode: window.__inspector.state.mode,
    selectedIdx: window.__inspector.state.selectedIdx,
  }));
  check('re-inspection keeps zoom, viewport center, tab and selected frame',
    Math.abs(viewAfter.zoom - viewBefore.zoom) < 0.01
    && Math.abs(viewAfter.center.x - viewBefore.center.x) < 0.06
    && Math.abs(viewAfter.center.y - viewBefore.center.y) < 0.06
    && viewAfter.mode === 'warped'
    && viewAfter.selectedIdx === viewBefore.selectedIdx && viewBefore.selectedIdx === selBefore,
    `before=${JSON.stringify(viewBefore)} after=${JSON.stringify(viewAfter)} selBefore=${selBefore}`);
  await page.evaluate(() => {
    delete window.__edgeMapForFrame;
    const ma = document.getElementById('mergeAlgorithm');
    ma.value = 'fast'; ma.dispatchEvent(new Event('change', { bubbles: true }));
  });
  await settle();

  // ---- Edge prior debug tab ----
  // Gated behind debug views; with no edge map on the session it renders the
  // explanatory placeholder, with one it renders the map (dark boundary).
  await page.evaluate(() => window.__inspector.setDebugViews(true));
  const edgeTabPre = await page.evaluate(() => {
    const b = document.querySelector('[data-mode="edgeprior"]');
    return { hidden: b.hidden, hasMap: !!window.__inspector.session.edgeMap };
  });
  check('Edge prior tab appears with debug views (no map on this session)',
    edgeTabPre.hidden === false && edgeTabPre.hasMap === false, JSON.stringify(edgeTabPre));
  await page.evaluate(() => window.__inspector.setMode('edgeprior'));
  await page.waitForFunction(() =>
    window.__inspector._renderedMode === 'edgeprior' && !window.__inspector.renderBusy, { timeout: 30000 });
  const edgeInfoNone = await page.evaluate(() =>
    window.__inspector.infoText);
  check('Edge prior tab without a map explains how to compute one',
    edgeInfoNone.includes('no edge map'), edgeInfoNone.slice(0, 120));
  await page.evaluate(() => {
    const w = 64, h = 64;
    const edge = new Float32Array(w * h);
    for (let y = 0; y < h; y++) for (const x of [31, 32, 33]) edge[y * w + x] = 1;
    window.__inspector.session.edgeMap = {
      edge, width: w, height: h,
      samEdge: { edge, width: w, height: h, kept: 12 },
      sources: { sam: true, depth: false },
    };
    window.__inspector.scheduleRender();
  });
  await page.waitForFunction(() =>
    window.__inspector.infoText.includes('SlimSAM'), { timeout: 30000 });
  const edgePixels = await page.evaluate(() => {
    const c = window.__inspector.el.canvas;
    const ctx = c.getContext('2d');
    const d = ctx.getImageData(0, 0, c.width, c.height).data;
    let dark = 0, light = 0;
    for (let i = 0; i < d.length; i += 4) {
      if (d[i] < 100) dark++;
      if (d[i] > 200) light++;
    }
    return { dark, light, total: d.length / 4 };
  });
  check('Edge prior tab renders the synthetic boundary dark-on-light with source info',
    edgePixels.dark > edgePixels.total * 0.02 && edgePixels.light > edgePixels.total * 0.3,
    JSON.stringify(edgePixels));
  await page.evaluate(() => {
    delete window.__inspector.session.edgeMap;
    window.__inspector.setMode('alignment');
    window.__inspector.setDebugViews(false);
  });
  await settle();

  // ---- Clear subject also clears the mask ----
  await page.evaluate(() => {
    const w = 64, h = 64;
    const mask = new Uint8Array(w * h).fill(1);
    window.__inspector.applySubjectMask({
      mask, data: mask, width: w, height: h, coverage: 1,
      bbox: { x0: 0.25, y0: 0.25, x1: 0.75, y1: 0.75 }, score: 0.9,
    });
  });
  await page.click('#inspClearRoi');
  await settle();
  const afterClear = await page.evaluate(() => ({
    mask: window.__inspector.session.subjectMask,
    source: window.__inspector.state.subjectSource,
    roi: window.__inspector.state.roi,
  }));
  check('Clear subject also clears the mask (not just the box/source)',
    afterClear.mask === null && afterClear.source === 'none' && afterClear.roi === null,
    JSON.stringify(afterClear));
  // Reference vs Original must not replay each other's cached photo. With no
  // subject the Original cache key has no shift suffix — the collision case
  // where Reference (keyed by the selected frame) replayed the Original.
  const sampleMode = async (mode) => {
    await page.evaluate((m) => window.__inspector.setMode(m), mode);
    await page.waitForFunction((m) =>
      window.__inspector._renderedMode === m && !window.__inspector.renderBusy,
      { timeout: 30000 }, mode);
    return page.evaluate(() => {
      const c = window.__inspector.el.canvas;
      const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
      let s = 0;
      for (let i = 0; i < d.length; i += 4) s += d[i] + d[i + 1] * 2 + d[i + 2] * 3;
      return s;
    });
  };
  const origSum = await sampleMode('original');
  const refSum = await sampleMode('reference');
  check('Reference tab shows the reference frame, not the Original cache',
    origSum !== refSum && refSum > 0, `orig=${origSum} ref=${refSum}`);
  // restore the default centered subject box for the refinement tests
  await page.evaluate(() => window.__inspector.setRoi({ x0: 0.25, y0: 0.25, x1: 0.75, y1: 0.75 }));
  await settle();

  // ---- manual alignment refinement (panel expanded = refinement mode) ----
  // The subject frame's moved block is misaligned after the pyramid search (its (8,6)
  // l0-px displacement exceeds the per-level search reach), which is exactly what the
  // manual refinement fixes: clicking the block's center (inside the default
  // centered-half subject box, which exactly covers the block) segment-refines
  // the subject region — the moved tiles take the true displacement while the
  // static background keeps its own (the data-cost cap protects it).
  await page.evaluate(() => {
    const row = [...document.querySelectorAll('.insp-row')]
      .find((r) => r.querySelector('.insp-file').textContent === 'd_subject.dng');
    row.dispatchEvent(new MouseEvent('click', { bubbles: true }));
  });
  await settle();
  const texelsBefore = await page.evaluate(() => {
    const insp = window.__inspector;
    const f = insp.session.frame(insp.state.selectedIdx);
    const w = insp.session.tileInfo.w;
    const t = (x, y) => [f.texels[(y * w + x) * 2], f.texels[(y * w + x) * 2 + 1]];
    return { selected: f.name, center: t(3, 3), corner: t(0, 0) };
  });
  check('subject frame selected for refinement (block misaligned by the pyramid search)',
    texelsBefore.selected === 'd_subject.dng' && texelsBefore.center[0] <= 6,
    JSON.stringify(texelsBefore));
  await page.click('#inspRefinePanelToggle'); // expand the panel = refinement mode on
  const refineToggled = await page.evaluate(() => ({
    expanded: document.getElementById('inspRefinePanelHead').getAttribute('aria-expanded') === 'true'
      && !document.getElementById('inspRefinePanel').classList.contains('collapsed'),
    hint: window.__inspector.infoText.includes('REFINE MODE'),
  }));
  check('expanding the refinement panel activates refinement mode', refineToggled.expanded && refineToggled.hint);

  // opening the panel does NOT refine by itself: draw the refine area with
  // the Refinement panel's own Box tool (subject selection untouched) —
  // finishing the drag runs refinement on it automatically (all frames
  // default; multi-hypothesis seed — the voted mode must beat the median
  // hypothesis on this locked-to-wrong block)
  const subjBeforeRefine = await page.evaluate(() => ({
    source: window.__inspector.state.subjectSource,
    roi: JSON.stringify(window.__inspector.state.roi),
    hasMask: window.__inspector.session.subjectMask !== null,
  }));
  await page.click('#inspRefineToolBox');
  const ovBoxRefineArea = await (await page.$('#inspOverlay')).boundingBox();
  await page.mouse.move(ovBoxRefineArea.x + ovBoxRefineArea.width * 0.2, ovBoxRefineArea.y + ovBoxRefineArea.height * 0.2);
  await page.mouse.down();
  await page.mouse.move(ovBoxRefineArea.x + ovBoxRefineArea.width * 0.8, ovBoxRefineArea.y + ovBoxRefineArea.height * 0.8, { steps: 6 });
  await page.mouse.up();
  await page.waitForFunction(() =>
    !window.__inspector.refining && window.__inspector.infoText.includes('refine done'),
    { timeout: 60000 });
  const centerTileOf = () => page.evaluate(() => {
    const insp = window.__inspector;
    const f = insp.session.frameList.find((fr) => fr.name === 'd_subject.dng');
    const w = insp.session.tileInfo.w;
    return [f.texels[(3 * w + 3) * 2], f.texels[(3 * w + 3) * 2 + 1]];
  });
  const autoCenter = await centerTileOf();
  const subjAfterRefine = await page.evaluate(() => ({
    source: window.__inspector.state.subjectSource,
    roi: JSON.stringify(window.__inspector.state.roi),
    hasMask: window.__inspector.session.subjectMask !== null,
    refineKind: window.__inspector.state.refineSel?.kind ?? null,
  }));
  check('finishing a refine-area box auto-refines it (voted seed wins); subject selection unmodified',
    autoCenter.join(',') === '8,6'
    && subjAfterRefine.source === subjBeforeRefine.source
    && subjAfterRefine.roi === subjBeforeRefine.roi
    && subjAfterRefine.hasMask === subjBeforeRefine.hasMask
    && subjAfterRefine.refineKind === 'box',
    JSON.stringify({ autoCenter, subjBeforeRefine, subjAfterRefine }));

  // Slider changes never re-run refinement by themselves (display-only):
  // move the prior slider, wait past the old auto-rerun debounce, and
  // confirm no run started and no history entry was checkpointed.
  const histPosBeforeSlider = await page.evaluate(() => window.__inspector._historyPos);
  await page.evaluate(() => {
    const el = document.getElementById('inspSegStrength');
    el.value = '2.5';
    el.dispatchEvent(new Event('input', { bubbles: true }));
  });
  await new Promise((resolve) => setTimeout(resolve, 900));
  const sliderNoRun = await page.evaluate(() => ({
    pos: window.__inspector._historyPos,
    refining: window.__inspector.refining,
  }));
  check('changing refinement sliders does not re-run refinement (no run, no history entry)',
    sliderNoRun.pos === histPosBeforeSlider && !sliderNoRun.refining,
    JSON.stringify({ histPosBeforeSlider, ...sliderNoRun }));
  await page.evaluate(() => {
    const el = document.getElementById('inspSegStrength');
    el.value = '1';
    el.dispatchEvent(new Event('input', { bubbles: true }));
  });

  await page.mouse.move(cx, cy); // overlay center = subject-block center = tile (3, 3)
  await page.mouse.down();
  await page.mouse.up();
  await page.waitForFunction(() =>
    window.__inspector.infoText.includes('refine done'), { timeout: 60000 });
  const refineResult = await page.evaluate(() => {
    const insp = window.__inspector;
    const f = insp.session.frame(insp.state.selectedIdx);
    const w = insp.session.tileInfo.w;
    const t = (x, y) => [f.texels[(y * w + x) * 2], f.texels[(y * w + x) * 2 + 1]];
    return {
      info: window.__inspector.infoText,
      btnBusy: document.getElementById('inspSegRun').disabled,
      interior: { center: t(3, 3), nw: t(2, 2), se: t(4, 4), sw: t(2, 4), ne: t(4, 2), n: t(3, 2), w: t(2, 3) },
      staticTiles: { corner: t(0, 0), left: t(0, 3), right: t(6, 3), top: t(3, 0), bottom: t(3, 6) },
    };
  });
  check('refinement finishes and re-enables the Run button',
    /refine done/.test(refineResult.info) && !refineResult.btnBusy, refineResult.info.slice(0, 130));
  check('refinement re-aligns the moved block\'s tiles to the true displacement (8, 6) l0-px',
    Object.values(refineResult.interior).every(([dx, dy]) => dx === 8 && dy === 6),
    JSON.stringify(refineResult.interior));
  check('segment refinement leaves the static background untouched',
    Object.values(refineResult.staticTiles).every(([dx, dy]) => dx === 0 && dy === 0)
    && refineResult.staticTiles.corner[0] === texelsBefore.corner[0],
    JSON.stringify(refineResult.staticTiles));

  // the reference frame cannot be refined (its alignment is zero by definition);
  // scope to the selected frame first (all-frames is the default now, and with
  // it a click from the reference row legitimately refines every comparison frame)
  await page.evaluate(() => { document.getElementById('inspRefineAll').checked = false; });
  await page.evaluate(() => {
    const row = [...document.querySelectorAll('.insp-row')].find((r) => r.querySelector('.insp-refbadge'));
    row.dispatchEvent(new MouseEvent('click', { bubbles: true }));
  });
  // deliberate real-time wait (not settle): the previous overlay click (the
  // single-frame refine above) must age out of the inspector's 400ms
  // double-click window (inspector.js pointerup handler), or this click is
  // swallowed as a double-click and never reaches refineAt
  await new Promise((r) => setTimeout(r, 500));
  await settle();
  await page.mouse.move(cx, cy);
  await page.mouse.down();
  await page.mouse.up();
  await settle();
  const refReject = await page.evaluate(() => ({
    info: window.__inspector.infoText,
    busy: document.getElementById('inspSegRun').disabled,
  }));
  check('refining on the reference frame is rejected with a hint',
    /is the reference/.test(refReject.info) && !refReject.busy, refReject.info.slice(0, 120));

  // ---- "all frames" refinement ----
  // (the panel is still expanded from the single-frame test) collapsing it
  // disables refinement mode; expanding re-enables it; the all-frames
  // checkbox itself just lives in the panel body
  await page.click('#inspRefinePanelToggle'); // collapse
  await settle();
  const panelOffState = await page.evaluate(() => ({
    expanded: document.getElementById('inspRefinePanelHead').getAttribute('aria-expanded'),
    collapsed: document.getElementById('inspRefinePanel').classList.contains('collapsed'),
    wrapHidden: document.getElementById('inspRefineAllWrap').hidden,
  }));
  await page.click('#inspRefinePanelTitle'); // expand by clicking the title text (whole title bar toggles)
  await settle();
  const panelOnState = await page.evaluate(() => ({
    expanded: document.getElementById('inspRefinePanelHead').getAttribute('aria-expanded'),
    collapsed: document.getElementById('inspRefinePanel').classList.contains('collapsed'),
    wrapHidden: document.getElementById('inspRefineAllWrap').hidden,
  }));
  check('collapsing the refinement panel disables refinement mode; expanding (by title-bar click) re-enables it',
    panelOffState.expanded === 'false' && panelOffState.collapsed && panelOffState.wrapHidden === false
    && panelOnState.expanded === 'true' && !panelOnState.collapsed && panelOnState.wrapHidden === false,
    JSON.stringify({ off: panelOffState, on: panelOnState }));
  await page.evaluate(() => { document.getElementById('inspRefineAll').checked = true; });

  // select the subject frame again and refine ALL frames from the same clicked tile:
  // b_shifted (globally shifted) and c_identical have nothing to change inside the
  // subject box (their seeded solve lands on their existing alignment),
  // d_subject re-solves its moved block — 32 region tiles visited per frame
  await page.evaluate(() => {
    const row = [...document.querySelectorAll('.insp-row')]
      .find((r) => r.querySelector('.insp-file').textContent === 'd_subject.dng');
    row.dispatchEvent(new MouseEvent('click', { bubbles: true }));
  });
  // 500ms spacing for the 400ms double-click window (see the refReject click
  // above): the previous plain overlay click must age out first
  await new Promise((r) => setTimeout(r, 500));
  await settle();
  await page.mouse.move(cx, cy);
  await page.mouse.down();
  await page.mouse.up();
  await page.waitForFunction(() =>
    window.__inspector.infoText.includes('refine done (all'), { timeout: 120000 });
  const allFramesInfo = await page.evaluate(() => window.__inspector.infoText);
  const visited = Number((allFramesInfo.match(/(\d+) tiles visited/) || [])[1]);
  check('all-frames refinement ran on every comparison frame',
    visited >= 90 && visited < 200, allFramesInfo.slice(allFramesInfo.indexOf('refine done')).slice(0, 170));
  const allTexels = await page.evaluate(() => {
    const insp = window.__inspector;
    const w = insp.session.tileInfo.w;
    const t = (f, x, y) => [f.texels[(y * w + x) * 2], f.texels[(y * w + x) * 2 + 1]];
    const byName = {};
    for (const f of insp.session.frameList) {
      if (f.isRef) continue;
      byName[f.name] = { center: t(f, 3, 3), corner: t(f, 0, 0) };
    }
    return byName;
  });
  check('all-frames refinement keeps every frame at its own optimum',
    allTexels['b_shifted.dng'].center.join(',') === '2,1'
    && allTexels['c_identical.dng'].center.join(',') === '0,0'
    && allTexels['d_subject.dng'].center.join(',') === '8,6'
    && allTexels['d_subject.dng'].corner.join(',') === '0,0',
    JSON.stringify(allTexels));

  // ---- Refinement lasso auto-refines its area; subject unmodified ----
  // (undo everything first so the block is misaligned again: finishing the
  // lasso must run refinement on the refine area by itself, without
  // touching the subject selection, and the committed refine mask must
  // NOT be displayed as a selection afterwards)
  await page.evaluate(async () => {
    const insp = window.__inspector;
    const center = () => {
      const f = insp.session.frameList.find((fr) => fr.name === 'd_subject.dng');
      const w = insp.session.tileInfo.w;
      return [f.texels[(3 * w + 3) * 2], f.texels[(3 * w + 3) * 2 + 1]].join(',');
    };
    let guard = 0;
    while (center() === '8,6' && guard++ < 12) { if (!await insp.undo()) break; }
  });
  const subjBeforeLasso = await page.evaluate(() => ({
    source: window.__inspector.state.subjectSource,
    roi: JSON.stringify(window.__inspector.state.roi),
    hasMask: window.__inspector.session.subjectMask !== null,
  }));
  const undoDepthBefore = await page.evaluate(() => window.__inspector._historyPos);
  await page.evaluate(() => {
    window.__inspector._finishLasso(
      [{ u: 0.3, v: 0.3 }, { u: 0.7, v: 0.3 }, { u: 0.7, v: 0.7 }, { u: 0.3, v: 0.7 }], 'replace', 'refine');
  });
  await page.waitForFunction(() =>
    !window.__inspector.refining && window.__inspector.infoText.includes('refine done (all'),
    { timeout: 120000 });
  const autoLassoState = await page.evaluate(() => {
    const insp = window.__inspector;
    const f = insp.session.frameList.find((fr) => fr.name === 'd_subject.dng');
    const w = insp.session.tileInfo.w;
    const c = insp.el.overlay;
    const ctx = c.getContext('2d');
    const dpr = c.width / c.clientWidth;
    const wrap = insp.el.imageWrap;
    const rect = insp.fittedRect();
    const cxPx = Math.round((rect.x - wrap.scrollLeft + rect.w / 2) * dpr);
    const cyPx = Math.round((rect.y - wrap.scrollTop + rect.h / 2) * dpr);
    return {
      source: insp.state.subjectSource,
      roi: JSON.stringify(insp.state.roi),
      hasMask: insp.session.subjectMask !== null,
      refineKind: insp.state.refineSel?.kind ?? null,
      undoDepth: insp._historyPos,
      runDisabled: document.getElementById('inspSegRun').disabled,
      center: [f.texels[(3 * w + 3) * 2], f.texels[(3 * w + 3) * 2 + 1]],
      overlayCenterAlpha: ctx.getImageData(cxPx, cyPx, 1, 1).data[3],
    };
  });
  check('finishing a Refinement lasso auto-refines the refine area (subject unmodified, committed area not displayed)',
    autoLassoState.refineKind === 'mask'
    && autoLassoState.source === subjBeforeLasso.source && autoLassoState.roi === subjBeforeLasso.roi
    && autoLassoState.hasMask === subjBeforeLasso.hasMask
    && autoLassoState.center.join(',') === '8,6'
    && autoLassoState.overlayCenterAlpha === 0
    && autoLassoState.undoDepth > undoDepthBefore && autoLassoState.runDisabled === false,
    JSON.stringify({ subjBeforeLasso, undoDepthBefore, ...autoLassoState }));

  // ---- comprehensive undo/redo over the refinement run (Ctrl+Z / Ctrl+Shift+Z) ----
  const centerTileStr = () => page.evaluate(() => {
    const insp = window.__inspector;
    const f = insp.session.frameList.find((fr) => fr.name === 'd_subject.dng');
    const w = insp.session.tileInfo.w;
    return [f.texels[(3 * w + 3) * 2], f.texels[(3 * w + 3) * 2 + 1]].join(',');
  });
  await page.keyboard.down('Control');
  await page.keyboard.press('z');
  await page.keyboard.up('Control');
  await page.waitForFunction(
    () => {
      const insp = window.__inspector;
      const f = insp.session.frameList.find((fr) => fr.name === 'd_subject.dng');
      const w = insp.session.tileInfo.w;
      return [f.texels[(3 * w + 3) * 2], f.texels[(3 * w + 3) * 2 + 1]].join(',') !== '8,6';
    },
    { timeout: 60000 });
  const ctrlUndoState = await page.evaluate(() => {
    const insp = window.__inspector;
    return {
      source: insp.state.subjectSource,
      roi: JSON.stringify(insp.state.roi),
      redoDisabled: document.getElementById('inspRedo').disabled,
    };
  });
  check('Ctrl+Z undoes the refinement run (grids restored, subject untouched, Redo enabled)',
    ctrlUndoState.source === subjBeforeLasso.source && ctrlUndoState.roi === subjBeforeLasso.roi
    && ctrlUndoState.redoDisabled === false,
    JSON.stringify({ ctrlUndoState, center: await centerTileStr() }));
  await page.keyboard.down('Control');
  await page.keyboard.down('Shift');
  await page.keyboard.press('z');
  await page.keyboard.up('Shift');
  await page.keyboard.up('Control');
  await page.waitForFunction(
    () => {
      const insp = window.__inspector;
      const f = insp.session.frameList.find((fr) => fr.name === 'd_subject.dng');
      const w = insp.session.tileInfo.w;
      return [f.texels[(3 * w + 3) * 2], f.texels[(3 * w + 3) * 2 + 1]].join(',') === '8,6';
    },
    { timeout: 60000 });
  check('Ctrl+Shift+Z redoes the refinement run (center tile back to 8,6)', true);

  // Saved state v2 carries the refinement as sparse tile overrides.
  const refStateV2 = await page.evaluate(() => {
    const insp = window.__inspector;
    const obj = insp.buildStateJson();
    const idx = insp.session.frameList.find((f) => f.name === 'd_subject.dng').idx;
    const w = insp.session.tileInfo.w;
    const tiles = obj.refinements?.[String(idx)]?.tiles ?? [];
    let centerOk = false;
    for (let k = 0; k + 2 < tiles.length; k += 3) {
      if (tiles[k] === 3 * w + 3 && tiles[k + 1] === 8 && tiles[k + 2] === 6) centerOk = true;
    }
    return { version: obj.version, centerOk, nTiles: (tiles.length / 3) | 0, subjectSource: obj.subject?.source };
  });
  check('saved state v2 records refinement tile overrides (center tile 8,6) + subject',
    refStateV2.version === 2 && refStateV2.centerOk && refStateV2.nTiles > 0 && !!refStateV2.subjectSource,
    JSON.stringify(refStateV2));
  await page.click('#inspSegRun');
  await page.waitForFunction(() =>
    !window.__inspector.refining && window.__inspector.infoText.includes('refine done (all'),
    { timeout: 120000 });
  const afterManualRun = await page.evaluate(() => ({
    source: window.__inspector.state.subjectSource,
    roi: JSON.stringify(window.__inspector.state.roi),
    hasMask: window.__inspector.session.subjectMask !== null,
    segUndoGone: document.getElementById('inspSegUndo') === null,
    segBeforeAfterGone: document.getElementById('inspSegBefore') === null && document.getElementById('inspSegAfter') === null,
  }));
  check('Refine selection button re-runs the whole refine area; subject selection unmodified (no refinement-specific undo controls)',
    afterManualRun.source === subjBeforeLasso.source && afterManualRun.roi === subjBeforeLasso.roi
    && afterManualRun.hasMask === subjBeforeLasso.hasMask
    && afterManualRun.segUndoGone && afterManualRun.segBeforeAfterGone,
    JSON.stringify(afterManualRun));

  // ---- grey-out follows the refine area, not the subject ----
  await page.evaluate(() => window.__inspector._setRefineBox(null));
  await settle();
  const greyed = await page.evaluate(() => ({
    runDisabled: document.getElementById('inspSegRun').disabled,
    source: window.__inspector.state.subjectSource,
    roi: JSON.stringify(window.__inspector.state.roi),
  }));
  check('Refine selection is greyed out with no refine area (subject still set)',
    greyed.runDisabled === true && greyed.roi === subjBeforeLasso.roi,
    JSON.stringify(greyed));
  await page.click('#inspRefineToolBox');
  const ovBoxRefine = await (await page.$('#inspOverlay')).boundingBox();
  const dragEndX = ovBoxRefine.x + ovBoxRefine.width * 0.65;
  const dragEndY = ovBoxRefine.y + ovBoxRefine.height * 0.65;
  await page.mouse.move(ovBoxRefine.x + ovBoxRefine.width * 0.35, ovBoxRefine.y + ovBoxRefine.height * 0.35);
  await page.mouse.down();
  await page.mouse.move(dragEndX, dragEndY, { steps: 5 });
  // while still dragging, the live temporary box IS drawn on the overlay
  const midDragAlpha = await page.evaluate(({ x, y }) => {
    const c = window.__inspector.el.overlay;
    const ctx = c.getContext('2d');
    const cr = c.getBoundingClientRect();
    const dpr = c.width / cr.width;
    const px = Math.round((x - cr.left) * dpr), py = Math.round((y - cr.top) * dpr);
    let m = 0;
    for (let dy = -3; dy <= 3; dy++) {
      for (let dx = -3; dx <= 3; dx++) {
        m = Math.max(m, ctx.getImageData(px + dx, py + dy, 1, 1).data[3]);
      }
    }
    return m;
  }, { x: dragEndX, y: dragEndY });
  check('live refine-area box is displayed while dragging', midDragAlpha > 0,
    `midDragAlpha=${midDragAlpha}`);
  await page.mouse.up();
  // finishing the drag auto-runs refinement on the drawn area
  await page.waitForFunction(() =>
    !window.__inspector.refining && window.__inspector.infoText.includes('refine done (all'),
    { timeout: 120000 });
  const drawnState = await page.evaluate(() => ({
    source: window.__inspector.state.subjectSource,
    roi: JSON.stringify(window.__inspector.state.roi),
    refineKind: window.__inspector.state.refineSel?.kind ?? null,
    runDisabled: document.getElementById('inspSegRun').disabled,
    refineBoxActive: document.getElementById('inspRefineToolBox').classList.contains('active'),
    selectBoxActive: document.getElementById('inspToolBox').classList.contains('active'),
  }));
  check('Refinement Box tool draws the refine area only (subject untouched, tool state synced) and enables Refine selection',
    drawnState.refineKind === 'box' && drawnState.source === greyed.source && drawnState.roi === greyed.roi
    && drawnState.runDisabled === false && drawnState.refineBoxActive && drawnState.selectBoxActive,
    JSON.stringify(drawnState));
  // ...but the committed refine box is NOT displayed as a selection afterwards:
  // its edge has no stroke, while the subject box edge still does
  const dispCheck = await page.evaluate(() => {
    const insp = window.__inspector;
    insp.drawOverlay();
    const c = insp.el.overlay;
    const ctx = c.getContext('2d');
    const dpr = c.width / c.clientWidth;
    const wrap = insp.el.imageWrap;
    const rect = insp.fittedRect();
    const alphaAtFrac = (fx, fy) => {
      const px = Math.round((rect.x - wrap.scrollLeft + fx * rect.w) * dpr);
      const py = Math.round((rect.y - wrap.scrollTop + fy * rect.h) * dpr);
      let m = 0;
      for (let dy = -3; dy <= 3; dy++) {
        for (let dx = -3; dx <= 3; dx++) {
          m = Math.max(m, ctx.getImageData(px + dx, py + dy, 1, 1).data[3]);
        }
      }
      return m;
    };
    const rr = insp.state.refineSel.roi;
    const sr = insp.state.roi;
    // the view may be zoomed/scrolled here: sample whichever vertical edge
    // (left or right) of each rect is actually on the overlay canvas
    const edgeAlpha = (r) => {
      for (const fx of [r.x0, r.x1]) {
        const px = (rect.x - wrap.scrollLeft + fx * rect.w) * dpr;
        if (px < 2 || px > c.width - 3) continue;
        return alphaAtFrac(fx, (r.y0 + r.y1) / 2);
      }
      return -1;
    };
    return {
      refineEdgeAlpha: edgeAlpha(rr),
      subjectEdgeAlpha: edgeAlpha(sr),
      refineRoi: rr, subjectRoi: sr,
      scrollLeft: wrap.scrollLeft, rectW: rect.w, canvasW: c.width,
    };
  });
  check('committed refine area is not displayed as a selection (subject box still shown)',
    dispCheck.refineEdgeAlpha === 0 && dispCheck.subjectEdgeAlpha > 0,
    JSON.stringify(dispCheck));
  await page.click('#inspSegRun');
  await page.waitForFunction(() =>
    !window.__inspector.refining && window.__inspector.infoText.includes('refine done (all'),
    { timeout: 120000 });
  check('Refine selection button re-runs the box drawn with Refinement tools', true);

  // ---- brush-size sliders are linked across all three panels ----
  await page.evaluate(() => {
    const el = document.getElementById('inspRefineBrushSize');
    el.value = '12';
    el.dispatchEvent(new Event('input', { bubbles: true }));
  });
  const linkedBrush = await page.evaluate(() => ({
    size: window.__inspector.state.brush.size,
    selectVal: Number(document.getElementById('inspBrushSize').value),
    refineVal: Number(document.getElementById('inspRefineBrushSize').value),
    robustVal: Number(document.getElementById('inspRobustBrushSize').value),
    label: document.getElementById('inspRobustBrushSizeLabel').textContent,
  }));
  check('brush size sliders are linked across Select/Refinement/Robustness panels',
    Math.abs(linkedBrush.size - 0.12) < 1e-9 && linkedBrush.selectVal === 12
    && linkedBrush.refineVal === 12 && linkedBrush.robustVal === 12 && linkedBrush.label === '12.0%',
    JSON.stringify(linkedBrush));
  await page.evaluate(() => {
    const el = document.getElementById('inspRefineBrushSize');
    el.value = '3';
    el.dispatchEvent(new Event('input', { bubbles: true }));
  });

  // ---- refinement Apply-to scope (inside/outside subject) ----
  // Undo (global history) until the block is misaligned again; the refine
  // box drawn above lies fully inside the subject box (.25-.75). Scope
  // switches never run refinement by themselves — only the explicit
  // Refine selection button (or a finished area edit) does.
  const dCenter = () => page.evaluate(() => {
    const insp = window.__inspector;
    const f = insp.session.frameList.find((fr) => fr.name === 'd_subject.dng');
    const w = insp.session.tileInfo.w;
    return [f.texels[(3 * w + 3) * 2], f.texels[(3 * w + 3) * 2 + 1]].join(',');
  });
  await page.evaluate(async () => {
    const insp = window.__inspector;
    const center = () => {
      const f = insp.session.frameList.find((fr) => fr.name === 'd_subject.dng');
      const w = insp.session.tileInfo.w;
      return [f.texels[(3 * w + 3) * 2], f.texels[(3 * w + 3) * 2 + 1]].join(',');
    };
    let guard = 0;
    while (center() === '8,6' && guard++ < 12) { if (!await insp.undo()) break; }
  });
  const histPosAfterUndo = await page.evaluate(() => window.__inspector._historyPos);
  await page.click('[data-fscope="outside"]');
  await new Promise((resolve) => setTimeout(resolve, 900));
  const outsideNoRun = await page.evaluate(() => ({
    refining: window.__inspector.refining,
    pos: window.__inspector._historyPos,
  }));
  check('Outside-subject scope switch alone does not refine (explicit run required)',
    !outsideNoRun.refining && outsideNoRun.pos === histPosAfterUndo
    && (await dCenter()) !== '8,6',
    JSON.stringify({ histPosAfterUndo, ...outsideNoRun }));
  await page.click('#inspSegRun');
  await page.waitForFunction(() =>
    window.__inspector.infoText.includes('does not overlap'), { timeout: 30000 });
  const outsideScopeState = await page.evaluate(() => ({
    active: document.querySelector('[data-fscope="outside"]').classList.contains('active'),
  }));
  check('Outside-subject scope: refine box fully inside subject leaves nothing to refine (hint on explicit run, grids unchanged)',
    outsideScopeState.active && (await dCenter()) !== '8,6',
    JSON.stringify(outsideScopeState));
  await page.click('[data-fscope="inside"]');
  await new Promise((resolve) => setTimeout(resolve, 900));
  const insideNoRun = await page.evaluate(() => ({
    refining: window.__inspector.refining,
    pos: window.__inspector._historyPos,
  }));
  check('Inside-subject scope switch alone does not refine',
    !insideNoRun.refining && insideNoRun.pos === histPosAfterUndo
    && (await dCenter()) !== '8,6',
    JSON.stringify({ histPosAfterUndo, ...insideNoRun }));
  await page.click('#inspSegRun');
  await page.waitForFunction(() =>
    !window.__inspector.refining && window.__inspector._historyPos > 0
    && window.__inspector.infoText.includes('refine done (all'),
    { timeout: 120000 });
  const insideScopeState = await page.evaluate(() => ({
    pos: window.__inspector._historyPos,
  }));
  check('Inside-subject scope + Refine selection refines the intersected area (block fixed again)',
    (await dCenter()) === '8,6' && insideScopeState.pos > histPosAfterUndo,
    JSON.stringify({ histPosAfterUndo, ...insideScopeState }));
  await page.click('[data-fscope="everywhere"]'); // restore default scope

  // ---- robustness editing (Robustness tab): paint include/exclude weights ----
  // The selected frame is d_subject; its spatial weights are ~1 everywhere
  // after refinement. Exclude-box over the center must blacken the mask
  // there; an include paint dab must bring it back white. (Reset zoom first:
  // earlier zoom tests leave the view at 2.5× scrolled, where overlay
  // fractions map to the visible crop rather than the full frame.)
  await page.evaluate(() => {
    window.__inspector.setZoom(1);
    window.__inspector.setSubjectTool('box');
    window.__inspector.setMode('mask');
    window.__inspector.setRobustPanelOpen(true); // panel expanded = editing active
  });
  await page.waitForFunction(() =>
    window.__inspector._renderedMode === 'mask' && !window.__inspector.renderBusy,
    { timeout: 60000 });
  const robustUi = await page.evaluate(() => ({
    subjectHidden: document.getElementById('inspSubjectTools').hidden,
    selectCollapsed: document.getElementById('inspSelectPanel').classList.contains('collapsed'),
    panelCollapsed: document.getElementById('inspRobustPanel').classList.contains('collapsed'),
    toolsHidden: document.getElementById('inspRobustTools').hidden,
    includeHidden: document.getElementById('inspRobustIncludeSeg').hidden,
    brushHidden: document.getElementById('inspRobustBrushWrap').hidden,
    selectBrushHidden: document.getElementById('inspBrushWrap').hidden,
    hardHidden: document.getElementById('inspBrushHardWrap').hidden,
  }));
  check('expanded Robustness panel shows robustness tools + include/exclude + own brush slider (Select collapsed by exclusivity; paint default: brush + hardness visible)',
    robustUi.subjectHidden === false && robustUi.selectCollapsed === true && !robustUi.panelCollapsed && !robustUi.toolsHidden && !robustUi.includeHidden
    && !robustUi.brushHidden && robustUi.selectBrushHidden === true && !robustUi.hardHidden,
    JSON.stringify(robustUi));
  // all three tool panels are mutually exclusive — opening one closes the
  // others — but the subject selection itself stays active throughout
  // (set a roi first for a deterministic selection to observe)
  await page.evaluate(() => window.__inspector.setRoi({ x0: 0.25, y0: 0.25, x1: 0.75, y1: 0.75 }));
  await settle();
  const roiBeforeExcl = await page.evaluate(() => JSON.stringify(window.__inspector.state.roi));
  const panelStates = () => page.evaluate(() => ({
    robust: window.__inspector.state.robustPanelOpen,
    refine: window.__inspector.state.refinePanelOpen,
    select: window.__inspector.state.selectPanelOpen,
    roi: JSON.stringify(window.__inspector.state.roi),
    hasSubject: window.__inspector.currentSubject() != null,
  }));
  await page.evaluate(() => window.__inspector.setSelectPanelOpen(true));
  const excl0 = await panelStates();
  await page.evaluate(() => window.__inspector.setRefinePanelOpen(true));
  const excl1 = await panelStates();
  await page.evaluate(() => window.__inspector.setRobustPanelOpen(true));
  const excl2 = await panelStates();
  check('tool panels are mutually exclusive (opening one closes the others); subject selection stays active',
    excl0.select === true && excl0.robust === false && excl0.refine === false
    && excl1.refine === true && excl1.robust === false && excl1.select === false
    && excl2.robust === true && excl2.refine === false && excl2.select === false
    && excl1.roi === roiBeforeExcl && excl2.roi === roiBeforeExcl
    && excl1.hasSubject && excl2.hasSubject,
    JSON.stringify({ excl0, excl1, excl2 }));
  // the whole title bar is the expand/collapse click target: its padding
  // strips (above the text, far-right edge) toggle too, not just the text/▸
  const refineHeadBox = await (await page.$('#inspRefinePanelHead')).boundingBox();
  await page.mouse.click(refineHeadBox.x + 3, refineHeadBox.y + 3);
  const barClick1 = await panelStates();
  // re-capture: opening Refinement collapsed Robustness above it, shifting the head up
  await settle();
  const refineHeadBox2 = await (await page.$('#inspRefinePanelHead')).boundingBox();
  await page.mouse.click(refineHeadBox2.x + refineHeadBox2.width - 3, refineHeadBox2.y + refineHeadBox2.height / 2);
  const barClick2 = await panelStates();
  await page.evaluate(() => window.__inspector.setRobustPanelOpen(true)); // restore for the painting tests below
  check('whole panel title bar is clickable (padding strips toggle; bar taller than the text)',
    refineHeadBox.height > 24 && barClick1.refine === true && barClick1.robust === false
    && barClick2.refine === false,
    JSON.stringify({ headH: refineHeadBox.height, barClick1, barClick2 }));
  const maskLum = () => page.evaluate(() => {
    const c = window.__inspector.el.canvas;
    const ctx = c.getContext('2d');
    const px = (fx, fy) => ctx.getImageData(Math.round(fx * c.width), Math.round(fy * c.height), 1, 1).data;
    const center = px(0.5, 0.5), corner = px(0.08, 0.08);
    return { center: center[0], corner: corner[0], centerA: center[3], cornerA: corner[3] };
  });
  const waitLum = async (pred) => {
    const t0 = Date.now();
    let v = await maskLum();
    while (!pred(v) && Date.now() - t0 < 30000) {
      await settle();
      v = await maskLum();
    }
    return v;
  };
  const lumBefore = await maskLum();
  await page.click('#inspRobustTools button[data-rtool="box"]');
  await page.click('#inspRobustIncludeSeg button[data-rinclude="0"]');
  const brushAfterBox = await page.evaluate(() => document.getElementById('inspRobustBrushWrap').hidden);
  check('robustness box tool hides the brush sliders', brushAfterBox === true);
  const ovBox = await (await page.$('#inspOverlay')).boundingBox();
  await page.mouse.move(ovBox.x + ovBox.width * 0.35, ovBox.y + ovBox.height * 0.35);
  await page.mouse.down();
  await page.mouse.move(ovBox.x + ovBox.width * 0.65, ovBox.y + ovBox.height * 0.65, { steps: 6 });
  await page.mouse.up();
  const lumExcluded = await waitLum((v) => v.center < 60 && v.centerA === 255 && v.cornerA === 255);
  check('robustness exclude box blacks out the painted region in the Robustness tab (brightness, opaque)',
    lumExcluded.center < 60 && lumExcluded.centerA === 255 && lumExcluded.cornerA === 255,
    `before=${JSON.stringify(lumBefore)} after=${JSON.stringify(lumExcluded)}`);
  await page.click('#inspRobustIncludeSeg button[data-rinclude="1"]');
  await page.click('#inspRobustTools button[data-rtool="paint"]');
  const ovBox2 = await (await page.$('#inspOverlay')).boundingBox(); // seg-button clicks may scroll the stage; re-measure
  await page.mouse.move(ovBox2.x + ovBox2.width * 0.44, ovBox2.y + ovBox2.height * 0.5);
  await page.mouse.down();
  await page.mouse.move(ovBox2.x + ovBox2.width * 0.56, ovBox2.y + ovBox2.height * 0.5, { steps: 4 });
  await page.mouse.up();
  const lumIncluded = await waitLum((v) => v.center > 170);
  const ovState = await page.evaluate(() => {
    const insp = window.__inspector;
    const ov = insp.session.framesIn[3].robustnessOverride;
    let bbox = null;
    if (ov) {
      let minX = 1e9, minY = 1e9, maxX = -1, maxY = -1;
      for (let y = 0; y < ov.height; y++) for (let x = 0; x < ov.width; x++) {
        if (ov.strength[y * ov.width + x] > 0) {
          minX = Math.min(minX, x); maxX = Math.max(maxX, x);
          minY = Math.min(minY, y); maxY = Math.max(maxY, y);
        }
      }
      if (maxX >= 0) bbox = { x0: minX / ov.width, y0: minY / ov.height, x1: (maxX + 1) / ov.width, y1: (maxY + 1) / ov.height };
    }
    return {
      painted: !!ov?.painted, version: ov?.version ?? 0,
      centerStrength: ov ? ov.strength[Math.floor(ov.height / 2) * ov.width + Math.floor(ov.width / 2)] : 0,
      centerValue: ov ? ov.value[Math.floor(ov.height / 2) * ov.width + Math.floor(ov.width / 2)] : null,
      bbox, selectedIdx: insp.state.selectedIdx,
    };
  });
  check('robustness include paint restores white; override stored on the frame record',
    lumIncluded.center > 170 && ovState.painted && ovState.version >= 2
    && ovState.centerStrength > 0.9 && ovState.centerValue > 0.9,
    `lum=${JSON.stringify(lumIncluded)} ov=${JSON.stringify(ovState)}`);

  // Alt inverts the robustness target; the +/- badge by the cursor shows
  // the EFFECTIVE target (+ green = include, − red = exclude)
  await page.click('#inspRobustTools button[data-rtool="box"]');
  await page.click('#inspRobustIncludeSeg button[data-rinclude="1"]');
  const badgePx = () => page.evaluate(() => {
    const insp = window.__inspector;
    const c = insp.el.overlay;
    const ctx = c.getContext('2d');
    const dpr = c.width / c.clientWidth;
    const wrap = insp.el.imageWrap;
    const rect = insp.fittedRect();
    const px = Math.round((rect.x - wrap.scrollLeft + rect.w / 2 + 10) * dpr);
    const py = Math.round((rect.y - wrap.scrollTop + rect.h / 2 + 12) * dpr);
    // scan the badge disc (the exact center is the white +/- glyph): count
    // green-dominant vs red-dominant fill pixels
    let green = 0, red = 0;
    for (let dy = -7; dy <= 7; dy++) {
      for (let dx = -7; dx <= 7; dx++) {
        if (dx * dx + dy * dy > 49) continue;
        const d = ctx.getImageData(px + dx, py + dy, 1, 1).data;
        if (d[3] < 200) continue;
        if (d[1] > d[0] + 40) green++;
        else if (d[0] > d[1] + 40) red++;
      }
    }
    return {
      green, red,
      target: insp._robustCtl()?.target ?? null,
      alt: insp._robustAlt,
      infoInverted: insp.infoText.includes('Alt-inverted'),
    };
  });
  const ovBoxAlt = await (await page.$('#inspOverlay')).boundingBox();
  await page.mouse.move(ovBoxAlt.x + ovBoxAlt.width * 0.5, ovBoxAlt.y + ovBoxAlt.height * 0.5);
  await settle();
  const badgeInclude = await badgePx();
  check('robustness badge shows + (green) for include',
    badgeInclude.target === 1 && badgeInclude.green > 20 && badgeInclude.red < 5,
    JSON.stringify(badgeInclude));
  await page.keyboard.down('Alt');
  await settle();
  const badgeInverted = await badgePx();
  check('holding Alt flips the badge to − (red), inverts the target, and updates the stats text',
    badgeInverted.alt === true && badgeInverted.target === 0
    && badgeInverted.red > 20 && badgeInverted.green < 5 && badgeInverted.infoInverted,
    JSON.stringify(badgeInverted));
  // box drag while Alt is held: base Include inverted -> paints exclude (black)
  await page.mouse.move(ovBoxAlt.x + ovBoxAlt.width * 0.35, ovBoxAlt.y + ovBoxAlt.height * 0.35);
  await page.mouse.down();
  await page.mouse.move(ovBoxAlt.x + ovBoxAlt.width * 0.65, ovBoxAlt.y + ovBoxAlt.height * 0.65, { steps: 6 });
  await page.mouse.up();
  const lumAltExcluded = await waitLum((v) => v.center < 60 && v.centerA === 255);
  check('Alt+box with Include selected paints exclude (inverted target)',
    lumAltExcluded.center < 60, JSON.stringify(lumAltExcluded));
  await page.keyboard.up('Alt');
  await page.mouse.move(ovBoxAlt.x + ovBoxAlt.width * 0.5, ovBoxAlt.y + ovBoxAlt.height * 0.5);
  await settle();
  const badgeRestored = await badgePx();
  check('badge returns to + (green) after Alt is released',
    badgeRestored.target === 1 && badgeRestored.green > 20 && badgeRestored.red < 5,
    JSON.stringify(badgeRestored));
  // restore white with a plain Include box for the segments below
  await page.mouse.move(ovBoxAlt.x + ovBoxAlt.width * 0.35, ovBoxAlt.y + ovBoxAlt.height * 0.35);
  await page.mouse.down();
  await page.mouse.move(ovBoxAlt.x + ovBoxAlt.width * 0.65, ovBoxAlt.y + ovBoxAlt.height * 0.65, { steps: 6 });
  await page.mouse.up();
  const lumAltRestored = await waitLum((v) => v.center > 170 && v.centerA === 255);
  check('plain Include box after the Alt test restores white',
    lumAltRestored.center > 170, JSON.stringify(lumAltRestored));

  // ---- robustness Apply-to scope (inside/outside subject) ----
  // subject is the centered box (.25-.75); corner drags land outside it
  await page.evaluate(() => {
    const i = window.__inspector;
    i.clearSubject();
    i.refreshToolbar();
  });
  const scopeGreyed = await page.evaluate(() => ({
    rInside: document.querySelector('[data-rscope="inside"]').disabled,
    rOutside: document.querySelector('[data-rscope="outside"]').disabled,
    rEverywhere: document.querySelector('[data-rscope="everywhere"]').disabled,
    fInside: document.querySelector('[data-fscope="inside"]').disabled,
  }));
  check('scope Inside/Outside grey out with no subject (Everywhere stays enabled)',
    scopeGreyed.rInside && scopeGreyed.rOutside && !scopeGreyed.rEverywhere && scopeGreyed.fInside,
    JSON.stringify(scopeGreyed));
  await page.evaluate(() => {
    const i = window.__inspector;
    i.setRoi({ x0: 0.25, y0: 0.25, x1: 0.75, y1: 0.75 });
    i.refreshToolbar();
  });
  await settle();
  const dragRobustBox = async (x0, y0, x1, y1) => {
    await page.mouse.move(ovBoxAlt.x + ovBoxAlt.width * x0, ovBoxAlt.y + ovBoxAlt.height * y0);
    await page.mouse.down();
    await page.mouse.move(ovBoxAlt.x + ovBoxAlt.width * x1, ovBoxAlt.y + ovBoxAlt.height * y1, { steps: 6 });
    await page.mouse.up();
  };
  // Inside scope: a corner Exclude box is gated out (corner stays white)
  await page.click('[data-rscope="inside"]');
  await page.click('#inspRobustIncludeSeg button[data-rinclude="0"]');
  const insideActive = await page.evaluate(() =>
    document.querySelector('[data-rscope="inside"]').classList.contains('active'));
  await dragRobustBox(0.05, 0.14, 0.22, 0.3);
  await settle();
  const lumInsideCorner = await maskLum();
  check('Inside-subject scope gates out a corner Exclude box (corner stays white)',
    insideActive && lumInsideCorner.corner > 170,
    JSON.stringify({ insideActive, lumInsideCorner }));
  // Outside scope: the same corner drag now applies (corner black)
  await page.click('[data-rscope="outside"]');
  await dragRobustBox(0.05, 0.14, 0.22, 0.3);
  const lumOutsideCorner = await waitLum((v) => v.corner < 60 && v.cornerA === 255);
  const scopeDbg = await page.evaluate(() => {
    const i = window.__inspector;
    const ov = i.session.framesIn?.[i.state.selectedIdx]?.robustnessOverride;
    let bbox = null;
    if (ov) {
      let minX = 1e9, minY = 1e9, maxX = -1, maxY = -1;
      for (let y = 0; y < ov.height; y++) for (let x = 0; x < ov.width; x++) {
        if (ov.strength[y * ov.width + x] > 0) {
          minX = Math.min(minX, x); maxX = Math.max(maxX, x);
          minY = Math.min(minY, y); maxY = Math.max(maxY, y);
        }
      }
      if (maxX >= 0) bbox = { x0: minX / ov.width, y0: minY / ov.height, x1: (maxX + 1) / ov.width, y1: (maxY + 1) / ov.height };
    }
    return {
      scope: i.state.robustScope, eff: i._effectiveRobustScope(),
      subj: i.currentSubject(), tool: i.state.robustTool,
      include: i.state.robustInclude, alt: i._robustAlt, bbox,
    };
  });
  check('Outside-subject scope applies the corner Exclude box (corner black)',
    lumOutsideCorner.corner < 60, JSON.stringify({ lumOutsideCorner, scopeDbg }));
  // Inside scope: a center drag applies (center black)
  await page.click('[data-rscope="inside"]');
  await dragRobustBox(0.4, 0.4, 0.6, 0.6);
  const lumInsideCenter = await waitLum((v) => v.center < 60 && v.centerA === 255);
  check('Inside-subject scope applies a center Exclude box (center black)',
    lumInsideCenter.center < 60, JSON.stringify(lumInsideCenter));
  // restore: Everywhere + Include repaints center and corner white
  await page.click('[data-rscope="everywhere"]');
  await page.click('#inspRobustIncludeSeg button[data-rinclude="1"]');
  await dragRobustBox(0.4, 0.4, 0.6, 0.6);
  await dragRobustBox(0.05, 0.14, 0.22, 0.3);
  const lumScopeRestored = await waitLum((v) => v.center > 170 && v.corner > 170 && v.centerA === 255);
  check('Everywhere scope + Include restores center and corner white',
    lumScopeRestored.center > 170 && lumScopeRestored.corner > 170,
    JSON.stringify(lumScopeRestored));

  await page.evaluate(() => {
    window.__inspector.setRobustPanelOpen(false); // collapsed: no panel owns the pointer (Select was closed by exclusivity)
    window.__inspector.setMode('alignment');
  });
  await page.waitForFunction(() =>
    window.__inspector._renderedMode === 'alignment' && !window.__inspector.renderBusy,
    { timeout: 60000 });
  const checkerState = await page.evaluate(() => {
    const insp = window.__inspector;
    const c = insp.el.canvas;
    const ctx = c.getContext('2d');
    const alpha = (fx, fy) => ctx.getImageData(Math.round(fx * c.width), Math.round(fy * c.height), 1, 1).data[3];
    const holderStyle = getComputedStyle(insp.el.holder);
    return {
      boardOn: insp.el.imageWrap.classList.contains('checkerboard'),
      centerA: alpha(0.5, 0.5), cornerA: alpha(0.08, 0.08),
      robustPanelOpen: insp.state.robustPanelOpen,
      separateLayer: document.getElementById('inspCheckerboard') !== null,
      holderBgAttachment: holderStyle.backgroundAttachment,
      holderBgSize: holderStyle.backgroundSize,
    };
  });
  // Alignment cursor-shift badge (bottom-left): visible only in Alignment
  // with the cursor over the image; fixed-width signed 0.1px numbers whose
  // box width never changes between positions.
  const shiftBadgeAt = async (fx, fy) => {
    const pt = await page.evaluate(([a, b]) => {
      const insp = window.__inspector;
      const box = insp.el.overlay.getBoundingClientRect();
      const rect = insp.fittedRect();
      return { x: box.x + rect.x + a * rect.w, y: box.y + rect.y + b * rect.h };
    }, [fx, fy]);
    await page.mouse.move(pt.x, pt.y);
    await page.waitForFunction(() => !document.getElementById('inspShiftBadge')?.hidden, { timeout: 30000 });
    return page.evaluate(() => {
      const el = document.getElementById('inspShiftBadge');
      return { text: el.textContent, w: el.offsetWidth, h: el.offsetHeight, left: el.getBoundingClientRect().left };
    });
  };
  const badge1 = await shiftBadgeAt(0.5, 0.5);
  const badge2 = await shiftBadgeAt(0.25, 0.3);
  check('alignment shift badge: fixed-width 0.1px readout, stable box width',
    /^dx [+-]\d{2,3}\.\d dy [+-]\d{2,3}\.\d$/.test(badge1.text)
    && /^dx [+-]\d{2,3}\.\d dy [+-]\d{2,3}\.\d$/.test(badge2.text)
    && badge1.w === badge2.w && badge1.h === badge2.h,
    JSON.stringify({ badge1, badge2 }));
  await page.evaluate(() => window.__inspector.setMode('warped'));
  await page.waitForFunction(() => document.getElementById('inspShiftBadge')?.hidden, { timeout: 30000 });
  check('alignment shift badge hidden outside the Alignment tab', true);
  await page.evaluate(() => window.__inspector.setMode('alignment'));
  await page.waitForFunction(() => window.__inspector._renderedMode === 'alignment' && !window.__inspector.renderBusy, { timeout: 60000 });
  check('alignment view opacity = effective robustness (include-painted center opaque, computed corner opaque); checkerboard is the holder background (fixed attachment, no separate layer)',
    checkerState.boardOn === true && checkerState.centerA === 255 && checkerState.cornerA === 255
    && checkerState.robustPanelOpen === false && checkerState.separateLayer === false
    && checkerState.holderBgAttachment === 'fixed' && checkerState.holderBgSize === '48px 48px',
    JSON.stringify(checkerState));
  // Screenshot pixel sampler (CSS viewport coords): the checkerboard is a
  // paint-time background, so only a real screenshot can observe it.
  const shotPixels = async (ptsCss) => {
    const shot = await page.screenshot({ type: 'png' });
    const b64 = Buffer.from(shot).toString('base64');
    return page.evaluate(async (b64, pts) => {
      const img = new Image();
      const ok = await new Promise((res) => {
        img.onload = () => res(true); img.onerror = () => res(false);
        img.src = 'data:image/png;base64,' + b64;
      });
      if (!ok) return null;
      const cv = document.createElement('canvas'); cv.width = img.width; cv.height = img.height;
      const ctx = cv.getContext('2d'); ctx.drawImage(img, 0, 0);
      const dpr = img.width / window.innerWidth;
      return pts.map(([x, y]) => {
        const d = ctx.getImageData(Math.round(x * dpr), Math.round(y * dpr), 1, 1).data;
        return [d[0], d[1], d[2]];
      });
    }, b64, ptsCss);
  };
  const isCheckerGrey = (px) => px && px[0] === px[1] && px[1] === px[2] && px[0] > 120 && px[0] < 220;
  await page.evaluate(() => window.__inspector.setZoom(1));
  await page.waitForFunction(() => !window.__inspector.renderBusy, { timeout: 60000 });
  // painting exclude in the Warped tab pokes a transparent hole in the photo
  await page.evaluate(() => {
    window.__inspector.setRobustPanelOpen(true);
    window.__inspector.setMode('warped');
  });
  await page.waitForFunction(() =>
    window.__inspector._renderedMode === 'warped' && !window.__inspector.renderBusy,
    { timeout: 60000 });
  await page.click('#inspRobustTools button[data-rtool="box"]');
  await page.click('#inspRobustIncludeSeg button[data-rinclude="0"]');
  const ovBox3 = await (await page.$('#inspOverlay')).boundingBox();
  await page.mouse.move(ovBox3.x + ovBox3.width * 0.4, ovBox3.y + ovBox3.height * 0.4);
  await page.mouse.down();
  await page.mouse.move(ovBox3.x + ovBox3.width * 0.6, ovBox3.y + ovBox3.height * 0.6, { steps: 5 });
  await page.mouse.up();
  const warpedHole = await waitLum((v) => v.centerA === 0 && v.cornerA === 255);
  check('exclude painted in Warped pokes a transparent hole (checkerboard shows through)',
    warpedHole.centerA === 0 && warpedHole.cornerA === 255,
    JSON.stringify(warpedHole));
  // the hole must show the browser-composited checkerboard: grey inside the
  // image bounds, wrap-black in the fit margin, sidebar colour outside the wrap
  const viewGeom = () => page.evaluate(() => {
    const insp = window.__inspector;
    const wrap = insp.el.imageWrap;
    const fitted = insp.fittedRect();
    const wr = wrap.getBoundingClientRect();
    const imgL = wr.left + fitted.x - wrap.scrollLeft;
    const imgT = wr.top + fitted.y - wrap.scrollTop;
    return {
      imgL, imgT, imgR: imgL + fitted.w, imgB: imgT + fitted.h,
      wrapL: wr.left, wrapT: wr.top,
      centerX: imgL + fitted.w / 2, centerY: imgT + fitted.h / 2,
    };
  });
  const geomFit = await viewGeom();
  const fitPixels = await shotPixels([
    [geomFit.centerX, geomFit.centerY],
    [geomFit.wrapL + Math.max(4, (geomFit.imgL - geomFit.wrapL) / 2), geomFit.centerY],
    [geomFit.wrapL - 24, geomFit.centerY],
  ]);
  check('checkerboard shows in the hole only inside the image bounds (margin black, sidebar untouched)',
    isCheckerGrey(fitPixels[0])
    && fitPixels[1][0] === 0 && fitPixels[1][1] === 0 && fitPixels[1][2] === 0
    && !isCheckerGrey(fitPixels[2]),
    `hole=${JSON.stringify(fitPixels[0])} margin=${JSON.stringify(fitPixels[1])} sidebar=${JSON.stringify(fitPixels[2])}`);
  // transparency backdrop menu (toolbar): white/black show through the hole,
  // ignore drops the opacity, reference composites over the reference frame
  const setBackdrop = async (v) => {
    await page.evaluate((val) => {
      const sel = document.getElementById('inspBackdrop');
      sel.value = val;
      sel.dispatchEvent(new Event('change', { bubbles: true }));
    }, v);
    await page.waitForFunction(() =>
      window.__inspector._renderedMode === 'warped' && !window.__inspector.renderBusy,
      { timeout: 60000 });
  };
  const backdropState = () => page.evaluate(() => {
    const insp = window.__inspector;
    const c = insp.el.canvas;
    const ctx = c.getContext('2d');
    const px = (fx, fy) => {
      const d = ctx.getImageData(Math.round(fx * c.width), Math.round(fy * c.height), 1, 1).data;
      return [d[0], d[1], d[2], d[3]];
    };
    return {
      ctlHidden: document.getElementById('inspBackdropCtl').hidden,
      value: insp.state.transparencyBackdrop,
      checker: insp.el.imageWrap.classList.contains('checkerboard'),
      white: insp.el.imageWrap.classList.contains('backdrop-white'),
      black: insp.el.imageWrap.classList.contains('backdrop-black'),
      center: px(0.5, 0.5), corner: px(0.08, 0.08),
    };
  });
  await setBackdrop('white');
  const bdWhite = await backdropState();
  const [holeWhite] = await shotPixels([[geomFit.centerX, geomFit.centerY]]);
  check('transparency backdrop white: hole shows white (menu visible in Warped)',
    !bdWhite.ctlHidden && bdWhite.value === 'white' && bdWhite.white && !bdWhite.checker
    && holeWhite[0] === 255 && holeWhite[1] === 255 && holeWhite[2] === 255,
    `hole=${JSON.stringify(holeWhite)} state=${JSON.stringify(bdWhite)}`);
  await setBackdrop('black');
  const bdBlack = await backdropState();
  const [holeBlack] = await shotPixels([[geomFit.centerX, geomFit.centerY]]);
  check('transparency backdrop black: hole shows black',
    bdBlack.black && !bdBlack.checker
    && holeBlack[0] === 0 && holeBlack[1] === 0 && holeBlack[2] === 0,
    `hole=${JSON.stringify(holeBlack)} state=${JSON.stringify(bdBlack)}`);
  await setBackdrop('ignore');
  const bdIgnore = await backdropState();
  check('transparency backdrop ignore: opacity suppressed (hole opaque again)',
    bdIgnore.center[3] === 255 && bdIgnore.corner[3] === 255 && !bdIgnore.checker,
    JSON.stringify(bdIgnore));
  await setBackdrop('reference');
  const bdRef = await backdropState();
  await page.evaluate(() => window.__inspector.setMode('reference'));
  await page.waitForFunction(() =>
    window.__inspector._renderedMode === 'reference' && !window.__inspector.renderBusy,
    { timeout: 60000 });
  const bdRefTab = await page.evaluate(() => ({
    ctlHidden: document.getElementById('inspBackdropCtl').hidden,
    checker: document.getElementById('inspImageWrap').classList.contains('checkerboard'),
  }));
  // canvas-to-canvas center comparison (same fit dims in both photo modes):
  // screenshot sampling at this point jittered by a few units between runs
  const refCanvasPx = await page.evaluate(() => {
    const c = window.__inspector.el.canvas;
    const d = c.getContext('2d').getImageData(Math.round(c.width / 2), Math.round(c.height / 2), 1, 1).data;
    return [d[0], d[1], d[2]];
  });
  const nearPx = (a, b) => a && b && Math.abs(a[0] - b[0]) <= 2 && Math.abs(a[1] - b[1]) <= 2 && Math.abs(a[2] - b[2]) <= 2;
  check('transparency backdrop reference: hole shows the reference pixels (menu hidden in Reference tab)',
    bdRef.value === 'reference' && bdRef.center[3] === 255 && nearPx(bdRef.center, refCanvasPx)
    && bdRefTab.ctlHidden === true,
    `hole=${JSON.stringify(bdRef.center)} ref=${JSON.stringify(refCanvasPx)} state=${JSON.stringify(bdRef)} refTab=${JSON.stringify(bdRefTab)}`);
  await page.evaluate(() => window.__inspector.setMode('warped'));
  await page.waitForFunction(() =>
    window.__inspector._renderedMode === 'warped' && !window.__inspector.renderBusy,
    { timeout: 60000 });
  await setBackdrop('grid');
  const bdGrid = await backdropState();
  check('transparency backdrop grid restores the checkerboard hole',
    bdGrid.checker && bdGrid.center[3] === 0, JSON.stringify(bdGrid));
  const [checkerNow] = await shotPixels([[geomFit.centerX, geomFit.centerY]]);
  // view overlay menu: reference / reference edges / semantic edges layers
  // blended over the image at the slider strength (overlay canvas)
  const setOverlay = async (kind, strengthPct = null) => {
    await page.evaluate(([k, pct]) => {
      const sel = document.getElementById('inspOverlayKind');
      sel.value = k;
      sel.dispatchEvent(new Event('change', { bubbles: true }));
      if (pct != null) {
        const rng = document.getElementById('inspOverlayStrength');
        rng.value = String(pct);
        rng.dispatchEvent(new Event('input', { bubbles: true }));
      }
    }, [kind, strengthPct]);
  };
  const overlayAlphaAt = (fx, fy) => page.evaluate(([fx2, fy2]) => {
    const insp = window.__inspector;
    const ov = insp.el.overlay, wrap = insp.el.imageWrap;
    const rect = insp.fittedRect();
    const dpr = ov.width / Math.max(1, wrap.clientWidth);
    const x = Math.round((rect.x - wrap.scrollLeft + fx2 * rect.w) * dpr);
    const y = Math.round((rect.y - wrap.scrollTop + fy2 * rect.h) * dpr);
    if (x < 0 || y < 0 || x >= ov.width || y >= ov.height) return -1;
    return ov.getContext('2d').getImageData(x, y, 1, 1).data[3];
  }, [fx, fy]);
  const overlayCenterRgba = () => page.evaluate(() => {
    const insp = window.__inspector;
    const ov = insp.el.overlay, wrap = insp.el.imageWrap;
    const rect = insp.fittedRect();
    const dpr = ov.width / Math.max(1, wrap.clientWidth);
    const x = Math.round((rect.x - wrap.scrollLeft + 0.5 * rect.w) * dpr);
    const y = Math.round((rect.y - wrap.scrollTop + 0.5 * rect.h) * dpr);
    const d = ov.getContext('2d').getImageData(x, y, 1, 1).data;
    return [d[0], d[1], d[2], d[3]];
  });
  const waitOverlayAlphaPos = (fx, fy) => page.waitForFunction(([fx2, fy2]) => {
    const insp = window.__inspector;
    const ov = insp.el.overlay, wrap = insp.el.imageWrap;
    const rect = insp.fittedRect();
    const dpr = ov.width / Math.max(1, wrap.clientWidth);
    const x = Math.round((rect.x - wrap.scrollLeft + fx2 * rect.w) * dpr);
    const y = Math.round((rect.y - wrap.scrollTop + fy2 * rect.h) * dpr);
    if (x < 0 || y < 0 || x >= ov.width || y >= ov.height) return false;
    return ov.getContext('2d').getImageData(x, y, 1, 1).data[3] > 200;
  }, { timeout: 60000 }, [fx, fy]);
  await setOverlay('reference', 100);
  await waitOverlayAlphaPos(0.5, 0.5);
  const ovRefPx = await overlayCenterRgba();
  check('view overlay reference at 100%: center shows the reference pixels',
    ovRefPx && Math.abs(ovRefPx[0] - refCanvasPx[0]) <= 3
    && Math.abs(ovRefPx[1] - refCanvasPx[1]) <= 3 && Math.abs(ovRefPx[2] - refCanvasPx[2]) <= 3,
    `ov=${JSON.stringify(ovRefPx)} ref=${JSON.stringify(refCanvasPx)}`);
  await setOverlay('reference', 50);
  const [ovHalfPx] = await shotPixels([[geomFit.centerX, geomFit.centerY]]);
  const expectHalf = refCanvasPx.map((v, i) => Math.round((v + checkerNow[i]) / 2));
  check('view overlay strength 50%: center blends reference with the checkerboard hole',
    ovHalfPx && Math.abs(ovHalfPx[0] - expectHalf[0]) <= 3
    && Math.abs(ovHalfPx[1] - expectHalf[1]) <= 3 && Math.abs(ovHalfPx[2] - expectHalf[2]) <= 3,
    `ov=${JSON.stringify(ovHalfPx)} expect=${JSON.stringify(expectHalf)}`);
  await setOverlay('refEdges', 100);
  await page.waitForFunction(() => {
    const ov = window.__inspector.el.overlay;
    const d = ov.getContext('2d').getImageData(0, 0, ov.width, ov.height).data;
    let strong = 0;
    for (let i = 3; i < d.length; i += 4 * 37) if (d[i] > 150) strong++;
    return strong > 5;
  }, { timeout: 60000 });
  const edgeStats = await page.evaluate(() => {
    const ov = window.__inspector.el.overlay;
    const d = ov.getContext('2d').getImageData(0, 0, ov.width, ov.height).data;
    let max = 0, strong = 0;
    for (let i = 3; i < d.length; i += 4 * 37) {
      if (d[i] > max) max = d[i];
      if (d[i] > 150) strong++;
    }
    return { max, strong };
  });
  check('view overlay reference edges: strong edge pixels present in the overlay canvas',
    edgeStats.max > 150 && edgeStats.strong > 5, JSON.stringify(edgeStats));
  await setOverlay('refHF', 100);
  await page.waitForFunction(() => {
    const ov = window.__inspector.el.overlay;
    const d = ov.getContext('2d').getImageData(0, 0, ov.width, ov.height).data;
    let strong = 0;
    for (let i = 3; i < d.length; i += 4 * 37) if (d[i] > 150) strong++;
    return strong > 5;
  }, { timeout: 60000 });
  const hfStats = await page.evaluate(() => {
    const ov = window.__inspector.el.overlay;
    const d = ov.getContext('2d').getImageData(0, 0, ov.width, ov.height).data;
    let max = 0, strong = 0, transparent = 0, n = 0;
    for (let i = 3; i < d.length; i += 4 * 37) {
      n++;
      if (d[i] > max) max = d[i];
      if (d[i] > 150) strong++;
      if (d[i] === 0) transparent++;
    }
    return { max, strong, transparent, n };
  });
  check('view overlay reference HF: strong residual pixels present, some areas transparent',
    hfStats.max > 150 && hfStats.strong > 5 && hfStats.transparent > 0, JSON.stringify(hfStats));
  // Zoomed: the reference overlay must render the visible crop at pane
  // resolution (crop-keyed canvas sized like the main render), not a
  // full-frame bitmap stretched over the zoomed rect.
  await setOverlay('reference', 100);
  await page.evaluate(() => window.__inspector.setZoom(4));
  await page.waitForFunction(() =>
    window.__inspector._lastRenderParams?.crop
    && [...window.__inspector._viewOverlayCache.entries()]
      .some(([k, v]) => k.startsWith('reference:c') && !!v),
    { timeout: 60000 });
  const zoomOv = await page.evaluate(() => {
    const insp = window.__inspector;
    const e = [...insp._viewOverlayCache.entries()].find(([k]) => k.startsWith('reference:c'));
    return { key: e?.[0], cw: e?.[1]?.width, ch: e?.[1]?.height, ow: insp._lastRenderParams.outWidth, oh: insp._lastRenderParams.outHeight, hasCrop: !!insp._lastRenderParams.crop };
  });
  check('view overlay reference zoomed: crop-rendered at pane resolution',
    zoomOv.hasCrop && zoomOv.cw === zoomOv.ow && zoomOv.ch === zoomOv.oh,
    JSON.stringify(zoomOv));
  await page.evaluate(() => window.__inspector.setZoom(1));
  await page.waitForFunction(() => window.__inspector.state.zoom === 1
    && window.__inspector._renderedMode === 'warped' && !window.__inspector.renderBusy,
    { timeout: 60000 });
  // semantic edges: inject a synthetic session edge map (the on-demand
  // SlimSAM/depth compute path is covered by the edge-prior unit flows)
  await page.evaluate(() => {
    const w = 64, h = 48;
    const edge = new Float32Array(w * h);
    for (let y = 0; y < h; y++) for (let x = 28; x < 36; x++) edge[y * w + x] = 1;
    window.__inspector.session.edgeMap = { edge, width: w, height: h };
  });
  await setOverlay('semanticEdges', 100);
  await waitOverlayAlphaPos(0.5, 0.5);
  const [semPx] = await shotPixels([[geomFit.centerX, geomFit.centerY]]);
  check('view overlay semantic edges: synthetic edge stripe shows white at center',
    semPx[0] === 255 && semPx[1] === 255 && semPx[2] === 255, JSON.stringify(semPx));
  await page.evaluate(() => { window.__inspector.session.edgeMap = null; });
  await setOverlay('none');
  const noneOverlayA = await overlayAlphaAt(0.5, 0.5);
  const strengthHiddenNone = await page.evaluate(() =>
    document.getElementById('inspOverlayStrengthCtl').hidden);
  check('view overlay none: overlay canvas cleared and strength slider hidden',
    noneOverlayA === 0 && strengthHiddenNone === true,
    `centerA=${noneOverlayA} strengthHidden=${strengthHiddenNone}`);
  // Warped-tab cursor line + Original-tab wireframe overlay. The synthetic
  // burst's uniform shifts medoid-subtract to ~zero residual, so patch the
  // display texels with a known gradient field (restored below) to make the
  // line/grid displacement unambiguous on any selected frame.
  await page.evaluate(() => {
    const insp = window.__inspector, sess = insp.session;
    window.__wfSaved = {
      idx: insp.state.selectedIdx, roi: insp.state.roi,
      subjectSource: insp.state.subjectSource, mask: sess.subjectMask,
      ver: insp._subjectVersion,
    };
    const idx = sess.frame(insp.state.selectedIdx)?.isRef
      ? sess.comparisonFrames()[0].idx : insp.state.selectedIdx;
    insp.state.selectedIdx = idx;
    const ti = sess.tileInfo;
    const synth = new Float32Array(ti.w * ti.h * 2);
    for (let ty = 0; ty < ti.h; ty++) for (let tx = 0; tx < ti.w; tx++) {
      const o = (ty * ti.w + tx) * 2;
      synth[o] = (tx - 2) * 3; synth[o + 1] = (ty - 2) * -2;
    }
    insp._warpCursorTexels = () => synth;
    const orig = sess.displayFloatTexelsCached.bind(sess);
    sess.displayFloatTexelsCached = (i) => (i === idx ? synth : orig(i));
  });
  const orangeCount = () => page.evaluate(() => {
    const ov = window.__inspector.el.overlay;
    const d = ov.getContext('2d').getImageData(0, 0, ov.width, ov.height).data;
    let n = 0;
    for (let i = 0; i < d.length; i += 4) {
      if (d[i] > 200 && d[i + 1] > 130 && d[i + 1] < 215 && d[i + 2] < 130 && d[i + 3] > 150) n++;
    }
    return n;
  });
  const cursorGeo = () => page.evaluate(() => {
    const insp = window.__inspector;
    insp._cursor = { u: 0.8, v: 0.5 };
    const wrap = insp.el.imageWrap, full = insp.fittedRect();
    const rect = { x: full.x - wrap.scrollLeft, y: full.y - wrap.scrollTop, w: full.w, h: full.h };
    const cv = document.createElement('canvas');
    cv.width = cv.height = 4;
    const g = insp._drawWarpCursorLine(cv.getContext('2d'), rect);
    const idx = insp.state.selectedIdx;
    const tex = insp._warpCursorTexels(idx);
    const [dx, dy] = insp.session._shiftAtTexels(tex, 0.8, 0.5);
    let mx, my;
    if (insp.currentSubject()) [mx, my] = insp._meshOriginalMedoidSensor(idx);
    else {
      const ds = insp.session.tileInfo.downscale;
      [mx, my] = insp.session.subjectMedoidShift(idx,
        { kind: 'box', roi: { x0: 0, y0: 0, x1: 1, y1: 1 } }, tex).map((v) => v * ds);
    }
    return { g, expectDx: dx - mx, expectDy: dy - my, hasSubject: !!insp.currentSubject() };
  });
  const geoSubj = await cursorGeo();
  check('warped cursor line: endpoint = cursor + shift - subject medoid',
    geoSubj.g && Math.abs(geoSubj.g.dx - geoSubj.expectDx) < 1e-6
    && Math.abs(geoSubj.g.dy - geoSubj.expectDy) < 1e-6,
    JSON.stringify(geoSubj));
  const cursorPt = await page.evaluate(() => {
    const insp = window.__inspector, ov = insp.el.overlay, wrap = insp.el.imageWrap;
    const r = ov.getBoundingClientRect(), full = insp.fittedRect();
    return {
      x: r.left + full.x - wrap.scrollLeft + 0.8 * full.w,
      y: r.top + full.y - wrap.scrollTop + 0.5 * full.h,
    };
  });
  await page.mouse.move(5, 5);
  await page.mouse.move(cursorPt.x, cursorPt.y, { steps: 3 });
  await page.waitForFunction(() => {
    const c = window.__inspector._cursor;
    return c && Math.abs(c.u - 0.8) < 0.03 && Math.abs(c.v - 0.5) < 0.03;
  }, { timeout: 10000 });
  const cursorOrange = await orangeCount();
  check('warped cursor line: hover draws the orange source line on the overlay',
    cursorOrange > 20, `orange=${cursorOrange}`);
  // No subject selected: the medoid comes from the currently displayed
  // (visible) area — at fit that's the whole frame.
  await page.evaluate(() => {
    const insp = window.__inspector;
    insp.state.roi = null;
    insp.state.subjectSource = 'none';
    insp._subjectVersion++;
    insp._warpMedoidCache = null;
    insp.drawOverlay();
  });
  const geoVis = await cursorGeo();
  check('warped cursor line (no subject): endpoint subtracts visible-area medoid',
    !geoVis.hasSubject && geoVis.g && Math.abs(geoVis.g.dx - geoVis.expectDx) < 1e-6
    && Math.abs(geoVis.g.dy - geoVis.expectDy) < 1e-6,
    JSON.stringify(geoVis));
  await page.evaluate(() => window.__inspector.setMode('original'));
  await page.waitForFunction(() =>
    window.__inspector._renderedMode === 'original' && !window.__inspector.renderBusy,
    { timeout: 60000 });
  await setOverlay('wireframe', 100);
  const wfOrange = await orangeCount();
  const wfOptOriginal = await page.evaluate(() =>
    document.querySelector('#inspOverlayKind option[value="wireframe"]').disabled);
  check('wireframe overlay (Original): warped grid drawn, option enabled',
    wfOrange > 50 && wfOptOriginal === false, `orange=${wfOrange} disabled=${wfOptOriginal}`);
  await page.evaluate(() => window.__inspector.setMode('warped'));
  await page.waitForFunction(() =>
    window.__inspector._renderedMode === 'warped' && !window.__inspector.renderBusy,
    { timeout: 60000 });
  await page.mouse.move(5, 5);
  const wfWarpedOrange = await orangeCount();
  const wfOptWarped = await page.evaluate(() =>
    document.querySelector('#inspOverlayKind option[value="wireframe"]').disabled);
  check('wireframe overlay: disabled and not drawn outside the Original tab',
    wfOptWarped === true && wfWarpedOrange < wfOrange / 4,
    `disabled=${wfOptWarped} warpedOrange=${wfWarpedOrange} originalOrange=${wfOrange}`);
  await page.evaluate(() => {
    const insp = window.__inspector, s = window.__wfSaved;
    delete insp._warpCursorTexels;
    delete insp.session.displayFloatTexelsCached;
    insp.state.selectedIdx = s.idx;
    insp.state.roi = s.roi;
    insp.state.subjectSource = s.subjectSource;
    insp.session.subjectMask = s.mask;
    insp._subjectVersion = s.ver + 1;
    insp._warpMedoidCache = null;
    insp._cursor = null;
    delete window.__wfSaved;
  });
  await setOverlay('none');
  await page.evaluate(() => window.__inspector.setMode('reference'));
  await page.waitForFunction(() =>
    window.__inspector._renderedMode === 'reference' && !window.__inspector.renderBusy,
    { timeout: 60000 });
  const ovCtlInReference = await page.evaluate(() =>
    document.getElementById('inspOverlayCtl').hidden);
  await page.evaluate(() => window.__inspector.setMode('warped'));
  await page.waitForFunction(() =>
    window.__inspector._renderedMode === 'warped' && !window.__inspector.renderBusy,
    { timeout: 60000 });
  check('view overlay menu hidden in Reference tab (shown in Warped)',
    ovCtlInReference === true, `hidden=${ovCtlInReference}`);
  // window-fixed: at deep zoom (hole covering the viewport centre), scrolling
  // the wrap must not move the pattern at fixed viewport coordinates
  await page.evaluate(() => window.__inspector.setZoom(2.5));
  await page.waitForFunction(() =>
    window.__inspector._renderedMode === 'warped' && !window.__inspector.renderBusy,
    { timeout: 60000 });
  const geomZoom = await viewGeom();
  const rowXs = [];
  for (let dx = -48; dx <= 48; dx += 4) rowXs.push([geomZoom.centerX + dx, geomZoom.centerY]);
  const rowBefore = await shotPixels(rowXs);
  await page.evaluate(async () => {
    const wrap = window.__inspector.el.imageWrap;
    wrap.scrollLeft += 29;
    wrap.scrollTop += 11;
    await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
  });
  await settle();
  const rowAfter = await shotPixels(rowXs);
  const rowSame = rowBefore && rowAfter
    && rowBefore.every((px, i) => isCheckerGrey(px) && isCheckerGrey(rowAfter[i])
      && px[0] === rowAfter[i][0] && px[1] === rowAfter[i][1] && px[2] === rowAfter[i][2]);
  check('checkerboard pattern is window-fixed under scroll (same grey at same viewport coords)',
    rowSame === true,
    `before=${JSON.stringify(rowBefore && rowBefore.slice(0, 6))} after=${JSON.stringify(rowAfter && rowAfter.slice(0, 6))}`);
  await page.evaluate(() => window.__inspector.setZoom(1));
  await page.waitForFunction(() => !window.__inspector.renderBusy, { timeout: 60000 });
  await page.evaluate(() => window.__inspector.setRobustPanelOpen(false));
  // zooming must not lose transparency: at cropped zoom a wheel burst shows
  // the low-res fit preview — its alpha must carry the robustness holes too
  await page.evaluate(() => window.__inspector.setZoom(2.5));
  await page.waitForFunction(() =>
    window.__inspector._renderedMode === 'warped' && !window.__inspector.renderBusy
    && !!window.__inspector._renderedCrop,
    { timeout: 60000 });
  const previewState = await page.evaluate(() => {
    const insp = window.__inspector;
    const ov = document.getElementById('inspOverlay');
    const r = ov.getBoundingClientRect();
    ov.dispatchEvent(new WheelEvent('wheel', {
      bubbles: true, cancelable: true, ctrlKey: true, deltaY: -200,
      clientX: r.left + r.width / 2, clientY: r.top + r.height / 2,
    }));
    const pc = document.getElementById('inspPreviewCanvas');
    const ctx = pc.getContext('2d');
    const alpha = (fx, fy) => ctx.getImageData(Math.round(fx * pc.width), Math.round(fy * pc.height), 1, 1).data[3];
    return {
      display: pc.style.display,
      canvasHidden: insp.el.canvas.style.visibility === 'hidden',
      holderTransform: document.getElementById('inspCanvasHolder').style.transform,
      centerA: alpha(0.5, 0.5), cornerA: alpha(0.08, 0.08),
      zoomDuring: insp.state.zoom,
    };
  });
  check('zoom preview carries robustness transparency (hole transparent, corner opaque)',
    previewState.display === 'block' && previewState.canvasHidden && previewState.holderTransform !== ''
    && previewState.centerA === 0 && previewState.cornerA === 255,
    JSON.stringify(previewState));
  await page.waitForFunction(() => window.__inspector.state.zoom > 2.6, { timeout: 60000 });
  await page.waitForFunction(() => !window.__inspector.renderBusy, { timeout: 60000 });
  await page.evaluate(() => window.__inspector.setZoom(1));
  await page.waitForFunction(() => !window.__inspector.renderBusy, { timeout: 60000 });
  // during a gesture preview the holder is CSS-transformed, which would
  // scale the checkerboard with it — the preview counter-scales the tile
  // so the grid revealed by the preview's transparent pixels stays
  // window-fixed (and doesn't jump at commit)
  await page.evaluate(() => window.__inspector.setZoom(2.5));
  await page.waitForFunction(() =>
    window.__inspector._renderedMode === 'warped' && !window.__inspector.renderBusy
    && !!window.__inspector._renderedCrop,
    { timeout: 60000 });
  const geomGesture = await viewGeom();
  const gestureRowXs = [];
  for (let dx = -48; dx <= 48; dx += 4) gestureRowXs.push([geomGesture.centerX + dx, geomGesture.centerY]);
  const lightDark = (px) => (px[0] >= 172 ? 1 : 0);
  const gestureRowBefore = await shotPixels(gestureRowXs);
  const gestureDuring = await page.evaluate(() => {
    const insp = window.__inspector;
    const ov = document.getElementById('inspOverlay');
    const r = ov.getBoundingClientRect();
    const fire = (type, scale) => {
      const ev = new Event(type, { bubbles: true, cancelable: true });
      if (scale !== undefined) ev.scale = scale;
      Object.assign(ev, { clientX: r.left + r.width / 2, clientY: r.top + r.height / 2 });
      ov.dispatchEvent(ev);
    };
    fire('gesturestart');
    fire('gesturechange', 1.4);
    const holder = document.getElementById('inspCanvasHolder');
    return {
      transform: holder.style.transform,
      bgSize: holder.style.backgroundSize,
      zoom: insp.state.zoom,
      previewDisplay: document.getElementById('inspPreviewCanvas').style.display,
    };
  });
  const gestureRowDuring = await shotPixels(gestureRowXs);
  let gestureMismatches = -1;
  if (gestureRowBefore && gestureRowDuring) {
    gestureMismatches = 0;
    for (let i = 0; i < gestureRowBefore.length; i++) {
      if (!isCheckerGrey(gestureRowDuring[i]) || lightDark(gestureRowDuring[i]) !== lightDark(gestureRowBefore[i])) {
        gestureMismatches++;
      }
    }
  }
  check('checkerboard stays window-fixed during the zoom gesture preview (counter-scaled tile)',
    gestureDuring.transform.startsWith('scale(1.4') && gestureDuring.zoom === 2.5
    && gestureDuring.previewDisplay === 'block'
    && gestureMismatches >= 0 && gestureMismatches <= 3,
    `during=${JSON.stringify(gestureDuring)} mismatches=${gestureMismatches}/${gestureRowXs.length}`);
  await page.evaluate(() => {
    const ov = document.getElementById('inspOverlay');
    const r = ov.getBoundingClientRect();
    const ev = new Event('gestureend', { bubbles: true, cancelable: true });
    Object.assign(ev, { clientX: r.left + r.width / 2, clientY: r.top + r.height / 2 });
    ov.dispatchEvent(ev);
  });
  await page.waitForFunction(() => window.__inspector.state.zoom > 3.4 && !window.__inspector.renderBusy,
    { timeout: 60000 });
  await page.evaluate(() => window.__inspector.setZoom(1));
  await page.waitForFunction(() => !window.__inspector.renderBusy, { timeout: 60000 });
  await page.evaluate(() => window.__inspector.setMode('reference'));
  await page.waitForFunction(() =>
    window.__inspector._renderedMode === 'reference' && !window.__inspector.renderBusy,
    { timeout: 60000 });
  const boardInReference = await page.evaluate(() =>
    document.getElementById('inspImageWrap').classList.contains('checkerboard'));
  check('checkerboard is off in the Reference tab', boardInReference === false);
  await page.evaluate(() => window.__inspector.setMode('alignment'));

  // merge the remaining 3 frames → back into the inspector with a "Merged" view
  await page.click('#actionBtn');
  // the inspection session's alignment grids must actually be reused: the per-frame
  // merge stages must report 'warp+merge' (the intent log line alone once passed an
  // e2e run while a wiring bug still re-ran the full pyramid search per frame)
  await page.waitForFunction(() => document.getElementById('log').textContent.includes('warp+merge 1/'), { timeout: 120000 });
  // the inspection view must come back with the merged result as an extra mode
  await page.waitForFunction(() => {
    const b = document.getElementById('inspMergedMode');
    return b && !b.hidden && !document.getElementById('inspectorPane').hidden;
  }, { timeout: 30000 });
  const reuseLogged = await page.evaluate(() => {
    const text = document.getElementById('log').textContent;
    return {
      intent: text.includes('reusing the inspection alignment'),
      warpStages: (text.match(/warp\+merge \d+\//g) || []).length,
      alignStages: (text.match(/align\+merge \d+\//g) || []).length,
      mergedActive: document.querySelector('#inspModes button[data-mode="merged"]')?.classList.contains('active'),
      actionLabel: document.getElementById('actionBtn').textContent,
    };
  });
  check('merge reuses the inspection alignment (warp stages, no align stages)',
    reuseLogged.intent && reuseLogged.warpStages >= 1 && reuseLogged.alignStages === 0,
    JSON.stringify(reuseLogged));
  check('after the merge, the inspector shows the Merged view + Download DNG button',
    reuseLogged.mergedActive && reuseLogged.actionLabel === 'Download DNG', JSON.stringify(reuseLogged));

  // the merged render must be a developed RGB image (the fixture's as-shot WB is strongly
  // warm, so channel spread is a real signal that flashraw developed it — not a gray tonemap)
  await settle(); // let the render pump finish
  const mergedView = await page.evaluate(() => {
    const c = document.getElementById('inspCanvas');
    const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
    let lit = 0, colored = 0;
    for (let i = 0; i < d.length; i += 4) {
      if (d[i] + d[i + 1] + d[i + 2] > 24) lit++;
      const mx = Math.max(d[i], d[i + 1], d[i + 2]), mn = Math.min(d[i], d[i + 1], d[i + 2]);
      if (mx - mn > 10) colored++;
    }
    return {
      lit: lit / (d.length / 4),
      colored: colored / (d.length / 4),
      canvasW: c.width,
      canvasH: c.height,
      cssW: c.clientWidth,
      info: window.__inspector.infoText,
    };
  });
  check('Merged view renders non-black output', mergedView.lit > 0.1,
    `lit=${(mergedView.lit * 100).toFixed(0)}% — ${mergedView.info.slice(0, 80)}`);
  check('Merged view shows developed color (not a gray tonemap)', mergedView.colored > 0.02,
    `colored=${(mergedView.colored * 100).toFixed(0)}%`);
  // the first Merged render must target the real pane size: measuring the canvas area
  // while the pane is still hidden used to clamp the render to the 64px minimum,
  // producing a thumbnail-scaled-up image until the user switched modes
  check('Merged view renders at (near) display resolution', mergedView.canvasW >= mergedView.cssW * 0.5,
    `backing ${mergedView.canvasW}x${mergedView.canvasH} vs css ${mergedView.cssW}px`);

  // the bottom-right button offers the download (settings/selection match the merge)
  const merged = await page.evaluate(() => ({
    label: document.getElementById('actionBtn').textContent,
    action: document.getElementById('actionBtn').dataset.action,
    name: window.__inspector.mergedResult?.downloadName,
  }));
  check('action button offers Download DNG with the merged file ready',
    merged.label === 'Download DNG' && merged.action === 'download' && merged.name === 'a_ref_merged_nr13.dng',
    JSON.stringify(merged));
  // click it and wait for Chrome to finish writing the file
  // (a pending download at browser-quit pops the "quit anyway?" dialog)
  const dlPromise = waitForDownload();
  await page.click('#actionBtn');
  const downloaded = await dlPromise;
  const size = statSync(join(downloadDir, downloaded[0])).size;
  // the merge ran after "Make reference" designated a_ref (frame 0), so the output name
  // must follow the designated reference, not the burst center — a stale pre-fix merge
  // listener once fired with the old session and named the file c_identical*.dng
  check('Download DNG lands the merged file on disk, named for the designated reference',
    downloaded.length === 1 && downloaded[0] === 'a_ref_merged_nr13.dng' && size > 100000,
    `${downloaded.join(', ')} — ${(size / 1000).toFixed(0)} kB`);

  // unchecking a frame that was merged flips Download DNG → Merge; rechecking
  // it (back to the merged selection, settings untouched) restores Download DNG
  const toggleShifted = () => page.evaluate(() => {
    const row = [...document.querySelectorAll('.insp-row')]
      .find((r) => r.querySelector('.insp-file').textContent === 'b_shifted.dng');
    row.dispatchEvent(new MouseEvent('click', { bubbles: true })); // single-select it first
    row.querySelector('.insp-check').click();
  });
  await toggleShifted();
  const selMismatch = await page.evaluate(() => {
    const b = document.getElementById('actionBtn');
    return { label: b.textContent, action: b.dataset.action };
  });
  check('unchecking a merged frame flips the button to Merge 2 of 4 images',
    selMismatch.label === 'Merge 2 of 4 images' && selMismatch.action === 'merge', JSON.stringify(selMismatch));
  await toggleShifted();
  const selRestored = await page.evaluate(() => {
    const b = document.getElementById('actionBtn');
    return { label: b.textContent, action: b.dataset.action };
  });
  check('rechecking it restores Download DNG',
    selRestored.label === 'Download DNG' && selRestored.action === 'download', JSON.stringify(selRestored));

  // ---- re-merge with the frequency-domain ("Higher quality") algorithm through the UI ----
  await expandPanel();
  await page.select('#mergeAlgorithm', 'hq');
  await page.click('#actionBtn');
  await page.waitForFunction(() =>
    document.getElementById('log').textContent.includes('frequency domain (higher quality)'),
    { timeout: 180000 });
  await page.waitForFunction(() => {
    const b = document.getElementById('inspMergedMode');
    return b && !b.hidden && b.classList.contains('active') && !document.getElementById('inspectorPane').hidden;
  }, { timeout: 60000 });
  const hqLog = await page.evaluate(() => {
    const text = document.getElementById('log').textContent;
    const summary = text.split('\n').find((l) => l.includes('robustness_norm='));
    return {
      reuse: text.includes('reusing the inspection alignment'),
      warpStages: (text.match(/warp\+merge \d+\//g) || []).length,
      summary,
    };
  });
  check('frequency merge runs through the UI with reused alignment',
    hqLog.reuse && hqLog.warpStages >= 1, JSON.stringify(hqLog).slice(0, 120));
  check('frequency merge logs its robustness parameters and canvas size',
    /robustness_norm=[\d.]+, read_noise=\d+, max_motion_norm=[\d.]+, merge canvas \d+×\d+/.test(hqLog.summary || ''),
    hqLog.summary || '(missing)');

  // Fingerprint of the Merged view's rendered pixels (direct session render at a fixed
  // size): a re-merge must change the PIXELS, not just the info line / download name.
  // Regression: setMerged invalidated the display-size overview cache but not the
  // full-res developed-RGB cache ('merged'), so every re-merge re-rendered the FIRST
  // merge's develop — changed settings / frame selection looked like a no-op on the tab.
  const mergedFingerprint = () => page.evaluate(async () => {
    const session = window.__inspector.session;
    const { bitmap } = await session.renderFrame(window.__inspector.state.selectedIdx, {
      mode: 'merged', outWidth: 320, outHeight: 240, alignmentScale: session.alignmentScale,
    });
    let sum = 0;
    for (let i = 0; i < bitmap.rgba.length; i += 4) sum += bitmap.rgba[i] * 3 + bitmap.rgba[i + 1] * 5 + bitmap.rgba[i + 2] * 7;
    return { sum, mergedWidth: window.__inspector.mergedResult.width };
  });
  const fpHq = await mergedFingerprint();

  // ---- re-merge with the super-resolution algorithm (2× zoom) through the UI ----
  // produces a linear RGB DNG at double resolution; the inspection alignment seeds
  // the Lucas-Kanade subpixel refinement
  await expandPanel();
  await page.select('#mergeAlgorithm', 'sr2');
  await page.click('#actionBtn');
  await page.waitForFunction(() =>
    document.getElementById('log').textContent.includes('SNR ≈'),
  { timeout: 300000 });
  await page.waitForFunction(() => {
    const b = document.getElementById('inspMergedMode');
    return b && !b.hidden && b.classList.contains('active') && !document.getElementById('inspectorPane').hidden;
  }, { timeout: 60000 });
  const srLog = await page.evaluate(() => {
    const text = document.getElementById('log').textContent;
    const summary = text.split('\n').find((l) => l.includes('SNR ≈'));
    const dims = text.split('\n').find((l) => l.includes('zoom 2×'));
    return {
      reuse: text.includes('reusing the inspection alignment'),
      lkMedians: (text.match(/LK flow median \(([-\d.]+), ([-\d.]+)\)/g) || []).length,
      dims,
      summary,
      downloadName: window.__inspector.mergedResult?.downloadName,
    };
  });
  check('super-res merge runs through the UI with reused alignment and LK refinement',
    srLog.reuse && srLog.lkMedians >= 1, JSON.stringify({ reuse: srLog.reuse, lk: srLog.lkMedians }));
  check('super-res merge logs zoom output dims + SNR-selected kernel tuning',
    /zoom 2× → \d+×\d+ RGB, SNR ≈ [\d.]+ dB/.test(srLog.summary || '') && srLog.dims,
    srLog.summary || '(missing)');
  check('super-res download is a linear-DNG file named for the zoom',
    srLog.downloadName.endsWith('_sr2x_nr13.dng'), srLog.downloadName);
  // the inspector's merged view must develop the linear DNG through flashraw
  // (wait for the SR render to land — the previous merge's info stays up
  // while the async develop is in flight)
  await page.waitForFunction(() =>
    (window.__inspector?.infoText ?? '').includes('linear RGB — no demosaic needed'),
  { timeout: 60000 });
  const srView = await page.evaluate(() => window.__inspector.infoText);
  check('super-res merged view renders developed linear RGB',
    srView.includes('linear RGB — no demosaic needed'), srView.slice(0, 110));
  const fpSr = await mergedFingerprint();
  check('re-merge updates the Merged view pixels (super-res vs frequency)',
    fpSr.mergedWidth !== fpHq.mergedWidth && fpSr.sum !== fpHq.sum,
    `width ${fpHq.mergedWidth}->${fpSr.mergedWidth}, fingerprint ${fpHq.sum}->${fpSr.sum}`);

  // SR alignment-affecting settings stale the merge: each toggle (and the
  // slope pair) flips Download DNG -> Re-process burst, and restoring it
  // flips back. Regression: the toggles called updateActionButton but the
  // mismatch check never stored/compared the SR options, so Download stuck.
  const srDirty = await page.evaluate(() => {
    const btn = () => document.getElementById('actionBtn').textContent;
    const setToggle = (id, checked) => {
      const el = document.getElementById(id);
      el.checked = checked;
      el.dispatchEvent(new Event('change', { bubbles: true }));
    };
    const out = { before: btn() };
    for (const id of ['srDisableJacobian', 'srHfMerge', 'pyramidNcc', 'srSlopeRobustness']) {
      setToggle(id, true);
      out[id] = btn();
      setToggle(id, false);
      out[`${id}Restored`] = btn();
    }
    // slope k is inert while slope robustness is off; with it on, k is part
    // of the snapshotted settings — restoring both returns to Download
    const k = document.getElementById('srSlopeK');
    setToggle('srSlopeRobustness', true);
    k.value = '0.25';
    k.dispatchEvent(new Event('change', { bubbles: true }));
    out.slopePair = btn();
    k.value = '0.1';
    k.dispatchEvent(new Event('change', { bubbles: true }));
    setToggle('srSlopeRobustness', false);
    out.slopePairRestored = btn();
    // HF blur kernel/timing are inert while HF merge is off (like slope k):
    // changing them alone must NOT stale the merge; with HF on they are part
    // of the snapshotted settings — restoring all three returns to Download
    const hb = document.getElementById('srHfBlur'), hw = document.getElementById('srHfWhen');
    hb.value = '8'; hb.dispatchEvent(new Event('change', { bubbles: true }));
    out.hfBlurInert = btn();
    hb.value = '4'; hb.dispatchEvent(new Event('change', { bubbles: true }));
    setToggle('srHfMerge', true);
    out.hfOn = btn();
    hb.value = '8'; hb.dispatchEvent(new Event('change', { bubbles: true }));
    out.hfBlurChanged = btn();
    hb.value = '4'; hb.dispatchEvent(new Event('change', { bubbles: true }));
    hw.value = 'after'; hw.dispatchEvent(new Event('change', { bubbles: true }));
    out.hfWhenChanged = btn();
    hw.value = 'before'; hw.dispatchEvent(new Event('change', { bubbles: true }));
    setToggle('srHfMerge', false);
    out.hfRestored = btn();
    // recombine toggle: inert while HF is off (even though the merge ran
    // with it checked), part of the settings while HF is on
    setToggle('srHfRecombine', false);
    out.recInert = btn();
    setToggle('srHfMerge', true);
    out.recHfOn = btn();
    setToggle('srHfRecombine', true);
    out.recToggled = btn();
    setToggle('srHfMerge', false);
    setToggle('srHfRecombine', true);
    out.recRestored = btn();
    // kernel select: likewise inert while HF is off, part of the settings
    // while HF is on
    const hk = document.getElementById('srHfKernel');
    hk.value = 'box'; hk.dispatchEvent(new Event('change', { bubbles: true }));
    out.kInert = btn();
    setToggle('srHfMerge', true);
    out.kHfOn = btn();
    hk.value = 'gaussian'; hk.dispatchEvent(new Event('change', { bubbles: true }));
    out.kToggled = btn();
    setToggle('srHfMerge', false);
    out.kRestored = btn();
    return out;
  });
  check('SR alignment settings flip Download DNG <-> Re-process burst',
    srDirty.before === 'Download DNG'
    && ['srDisableJacobian', 'srHfMerge', 'pyramidNcc', 'srSlopeRobustness']
      .every((id) => srDirty[id] === 'Re-process burst' && srDirty[`${id}Restored`] === 'Download DNG')
    && srDirty.slopePair === 'Re-process burst' && srDirty.slopePairRestored === 'Download DNG'
    && srDirty.hfBlurInert === 'Download DNG'
    && srDirty.hfOn === 'Re-process burst' && srDirty.hfBlurChanged === 'Re-process burst'
    && srDirty.hfWhenChanged === 'Re-process burst' && srDirty.hfRestored === 'Download DNG'
    && srDirty.recInert === 'Download DNG' && srDirty.recHfOn === 'Re-process burst'
    && srDirty.recToggled === 'Re-process burst' && srDirty.recRestored === 'Download DNG'
    && srDirty.kInert === 'Download DNG' && srDirty.kHfOn === 'Re-process burst'
    && srDirty.kToggled === 'Re-process burst' && srDirty.kRestored === 'Download DNG',
    JSON.stringify(srDirty));
  // dedicated Jacobian check incl. the button's action: checking it after an
  // SR merge must flip Download (download action) -> Re-process burst
  // (merge action), and unchecking must restore Download
  const jacPostMerge = await page.evaluate(() => {
    const btn = document.getElementById('actionBtn');
    const el = document.getElementById('srDisableJacobian');
    const snap = () => ({ label: btn.textContent, action: btn.dataset.action });
    const before = snap();
    el.checked = true; el.dispatchEvent(new Event('change', { bubbles: true }));
    const on = snap();
    el.checked = false; el.dispatchEvent(new Event('change', { bubbles: true }));
    const off = snap();
    return { before, on, off };
  });
  check('Jacobian toggle post-merge flips Download DNG <-> Re-process burst (action follows)',
    jacPostMerge.before.label === 'Download DNG' && jacPostMerge.before.action === 'download'
      && jacPostMerge.on.label === 'Re-process burst' && jacPostMerge.on.action === 'merge'
      && jacPostMerge.off.label === 'Download DNG' && jacPostMerge.off.action === 'download',
    JSON.stringify(jacPostMerge));

  // HF display menu (gear popover): visible in Warped + Reference only while
  // the SR HF merge setting is on, and ONE shared setting across both tabs
  const hfDisplayMenu = await page.evaluate(() => {
    const $ = (id) => document.getElementById(id);
    const setHf = (on) => {
      const el = $('srHfMerge');
      el.checked = on;
      el.dispatchEvent(new Event('change', { bubbles: true }));
    };
    const clickMode = (m) => document.querySelector(`#inspModes button[data-mode="${m}"]`)?.click();
    const wrapIds = ['srHfBlurWrap', 'srHfKernelWrap', 'srHfWhenWrap', 'srHfRecombineWrap'];
    const wrapsVisible = () => wrapIds.every((id) => !$(id).hidden);
    const wrapsHidden = () => wrapIds.every((id) => $(id).hidden);
    setHf(true);
    const wrapsOn = wrapsVisible();
    clickMode('warped');
    const warpedVisible = !$('inspHfDisplayCtl').hidden;
    const sel = $('inspHfDisplay');
    sel.value = 'lf';
    sel.dispatchEvent(new Event('change', { bubbles: true }));
    clickMode('reference');
    const refVisible = !$('inspHfDisplayCtl').hidden;
    const refValue = sel.value; // shared setting: still 'lf' in the Reference tab
    sel.value = 'normal';
    sel.dispatchEvent(new Event('change', { bubbles: true }));
    setHf(false);
    clickMode('warped');
    const hiddenWhenOff = $('inspHfDisplayCtl').hidden;
    clickMode('reference');
    const hiddenWhenOffRef = $('inspHfDisplayCtl').hidden;
    const wrapsOff = wrapsHidden();
    return { warpedVisible, refVisible, refValue, hiddenWhenOff, hiddenWhenOffRef, wrapsOn, wrapsOff };
  });
  check('HF display menu: visible in Warped+Reference with HF merge on, shared value, hidden when off',
    hfDisplayMenu.warpedVisible && hfDisplayMenu.refVisible && hfDisplayMenu.refValue === 'lf'
      && hfDisplayMenu.hiddenWhenOff && hfDisplayMenu.hiddenWhenOffRef
      && hfDisplayMenu.wrapsOn && hfDisplayMenu.wrapsOff,
    JSON.stringify(hfDisplayMenu));

  // the super-res merge's per-frame diagnostics: Contribution / Weights / Σ Weights
  // are DEBUG views — gated behind the "Enable debug views" settings checkbox
  // (Flow is not gated). They also only exist for a super-res algorithm.
  const srTabsGated = await page.evaluate(() => ({
    debugHidden: ['contribution', 'weights', 'sumweights'].map((m) => document.querySelector(`#inspModes button[data-mode="${m}"]`).hidden),
    flowHidden: document.querySelector('#inspModes button[data-mode="srflow"]').hidden,
  }));
  check('Contribution/Weights/Σ Weights tabs are gated off by default (Flow is not)',
    srTabsGated.debugHidden.every(Boolean) && !srTabsGated.flowHidden, JSON.stringify(srTabsGated));
  await expandPanel();
  await page.evaluate(() => {
    const el = document.getElementById('debugViews');
    el.checked = true;
    el.dispatchEvent(new Event('change', { bubbles: true }));
  });
  const srTabsVisible = await page.evaluate(() =>
    ['contribution', 'weights', 'sumweights', 'srflow'].every((m) => !document.querySelector(`#inspModes button[data-mode="${m}"]`).hidden));
  check('enabling debug views reveals the Contribution / Weights / Σ Weights tabs', srTabsVisible);
  // the per-frame views need a frame that participated in the merge (slot 0 = the
  // reference renders its own accumulators too) — mirror the LKR view block below
  await page.evaluate(() => {
    const insp = window.__inspector;
    const idxs = insp.mergedResult.mergeContext.frameIndices;
    const target = insp.session.frameList.find((f) => idxs.includes(f.idx) && !f.isRef);
    insp.state.selectedIdx = target.idx;
    insp.state.selection = new Set([target.idx]);
    insp.refreshIncluded();
  });
  for (const [mode, label] of [['contribution', 'per-frame numerator'], ['weights', 'per-frame denominator'], ['sumweights', 'total denominator'], ['srflow', 'refined LK flow']]) {
    await page.click(`#inspModes button[data-mode="${mode}"]`);
    await page.waitForFunction(() => !document.getElementById('inspSpinner').hidden === false
      && window.__inspector.infoText.length > 40, { timeout: 30000 });
    const view = await page.evaluate(async () => {
      const session = window.__inspector.session;
      const rendered = await session.renderFrame(window.__inspector.state.selectedIdx, {
        mode: window.__inspector.state.mode, outWidth: 320, outHeight: 240,
        alignmentScale: session.alignmentScale,
      });
      let nonBlack = 0;
      for (let i = 0; i < rendered.bitmap.rgba.length; i += 4) {
        if (rendered.bitmap.rgba[i] + rendered.bitmap.rgba[i + 1] + rendered.bitmap.rgba[i + 2] > 24) nonBlack++;
      }
      return { ratio: nonBlack / (rendered.bitmap.rgba.length / 4), info: rendered.info };
    });
    check(`super-res diagnostics view renders (${label})`, view.ratio > 0.01,
      `${(view.ratio * 100).toFixed(0)}% non-black — ${view.info.slice(0, 90)}`);
  }
  // zoomed diagnostics views recompute the visible region at OUTPUT resolution from
  // the retained merge state (the ÷D overview planes only cover the fit-zoom case).
  // Covers a comparison frame AND the reference (slot 0's zero-grid binding) AND
  // Σ Weights (accumulates every frame): slot 0 once threw a createBindGroup error
  // and fell back to the overview plane because only a comparison frame was tested.
  const hiResCases = await page.evaluate(async () => {
    const session = window.__inspector.session;
    const idxs = window.__inspector.mergedResult.mergeContext.frameIndices;
    const compIdx = idxs.length > 1 ? idxs[1] : idxs[0];
    const cases = [
      ['comparison weights', compIdx, 'weights'],
      ['reference weights', idxs[0], 'weights'],
      ['reference contribution', idxs[0], 'contribution'],
      ['Σ weights', compIdx, 'sumweights'],
    ];
    const out = [];
    for (const [label, idx, mode] of cases) {
      const rendered = await session.renderFrame(idx, {
        mode, outWidth: 320, outHeight: 240, alignmentScale: session.alignmentScale,
        crop: { x: 0.3, y: 0.3, w: 0.03, h: 0.03 },
      });
      let nonBlack = 0;
      for (let i = 0; i < rendered.bitmap.rgba.length; i += 4) {
        if (rendered.bitmap.rgba[i] + rendered.bitmap.rgba[i + 1] + rendered.bitmap.rgba[i + 2] > 24) nonBlack++;
      }
      out.push({ label, ratio: nonBlack / (rendered.bitmap.rgba.length / 4), info: rendered.info });
    }
    return out;
  });
  for (const hiResView of hiResCases) {
    check(`super-res diagnostics zoomed view recomputes at full resolution (${hiResView.label})`,
      hiResView.ratio > 0.01 && hiResView.info.includes('full-resolution recompute'),
      `${(hiResView.ratio * 100).toFixed(0)}% non-black — ${hiResView.info.slice(0, 100)}`);
  }
  // the Flow view: crop-aware at native grid resolution (no recompute), reference
  // placeholder, and a unit check of the renderer against a known flow — the
  // (8, 6) l0-px shifted test frame's flow must render as one constant hue, and
  // tile arrows must appear once the node spacing is large enough on canvas
  const flowChecks = await page.evaluate(async () => {
    const session = window.__inspector.session;
    const idxs = window.__inspector.mergedResult.mergeContext.frameIndices;
    const compIdx = idxs.length > 1 ? idxs[1] : idxs[0];
    const out = {};
    // crop render positions itself and draws tile arrows (0.03·512 output px window
    // on a 16-sensor-px node grid ⇒ spacing far above the 12-canvas-px floor)
    const cropped = await session.renderFrame(compIdx, { mode: 'srflow', outWidth: 320, outHeight: 240,
      alignmentScale: session.alignmentScale, crop: { x: 0.3, y: 0.3, w: 0.03, h: 0.03 } });
    out.crop = { positioned: cropped.crop != null, info: cropped.info,
      nonBlack: [...cropped.bitmap.rgba.filter((_, i) => i % 4 !== 3)].some((v) => v > 0) };
    const ref = await session.renderFrame(idxs[0], { mode: 'srflow', outWidth: 64, outHeight: 64 });
    out.reference = { neverWarped: ref.info.includes('never warped') };
    // unit: a uniform (8, 6) l0-px grid must render one constant hue — atan2(6,8)
    // sits in the k=3 sector (r = 0, g = 1, b = f), saturated against white = |flow|
    const { srFlowBitmap } = await import('/src/viz.js');
    const fl = { texels: new Float32Array(2 * 2 * 2 * 8), w: 2, h: 2 };
    for (let i = 0; i < fl.texels.length; i += 2) { fl.texels[i] = 8; fl.texels[i + 1] = 6; }
    const bmp = srFlowBitmap(fl, { frameW: 32, frameH: 32, zoom: 1, tileSensor: 16, downscale: 2, outFullW: 32, outFullH: 32 },
      32, 32, { white: 10 });
    const px = (x, y) => { const o = (y * 32 + x) * 4; return [bmp.rgba[o], bmp.rgba[o + 1], bmp.rgba[o + 2]]; };
    out.unit = { arrowsDrawn: bmp.arrowsDrawn, c: px(8, 16), c2: px(24, 16) };
    return out;
  });
  check('super-res Flow view renders the visible crop with tile arrows',
    flowChecks.crop.positioned && flowChecks.crop.nonBlack && /arrows = tile nodes/.test(flowChecks.crop.info),
    `positioned=${flowChecks.crop.positioned} non-black=${flowChecks.crop.nonBlack} — ${flowChecks.crop.info.slice(0, 90)}`);
  check('super-res Flow view: the reference frame is never warped (placeholder)',
    flowChecks.reference.neverWarped, JSON.stringify(flowChecks.reference));
  check('super-res Flow view renders a known (8, 6) flow as one constant saturated hue + tile arrows',
    flowChecks.unit.arrowsDrawn === 4
    && flowChecks.unit.c[0] < 8 && flowChecks.unit.c[1] > 90 && flowChecks.unit.c[1] < 107 && flowChecks.unit.c[2] > 247
    && JSON.stringify(flowChecks.unit.c) === JSON.stringify(flowChecks.unit.c2),
    `arrows=${flowChecks.unit.arrowsDrawn} rgb=${JSON.stringify(flowChecks.unit.c)} @ (8,16), rgb=${JSON.stringify(flowChecks.unit.c2)} @ (24,16)`);
  // region-update diagnostics adoption: a FULL re-merge patch (super-resolution has no
  // block-windowed support) must carry the fresh SR diagnostics into the displayed
  // result — otherwise Contribution/Weights/Flow keep describing the pre-refinement
  // merge; a block-windowed patch (no adoption) must leave them untouched.
  const diagAdopt = await page.evaluate(() => {
    const insp = window.__inspector;
    const m = insp.mergedResult;
    const freshDiag = { ...m.srDiagnostics, adoptedMarker: 'full' };
    const fresh = { ...m, srDiagnostics: freshDiag };
    insp.session._srBandCache = { for: m, key: 'stale-band', band: null };
    insp.session._srDiagState = { for: m, st: { stale: true } };
    insp.lastThumbKey = 'stale-thumb-key';
    const patchedFull = insp.applyMergedPatch({ x0: 0, y0: 0, x1: 64, y1: 64 }, fresh, true);
    const afterFull = {
      patchedFull,
      adopted: m.srDiagnostics.adoptedMarker === 'full',
      bandCache: insp.session._srBandCache,
      diagState: insp.session._srDiagState,
      thumbKeyStale: insp.lastThumbKey === 'stale-thumb-key',
    };
    const fresh2 = { ...m, srDiagnostics: { ...freshDiag, adoptedMarker: 'block' } };
    const patchedBlock = insp.applyMergedPatch({ x0: 0, y0: 0, x1: 64, y1: 64 }, fresh2, false);
    return { ...afterFull, patchedBlock, stillFull: m.srDiagnostics.adoptedMarker === 'full' };
  });
  check('region update: full re-merge patch adopts fresh SR diagnostics + drops stale SR caches',
    diagAdopt.patchedFull && diagAdopt.adopted && diagAdopt.bandCache === null
    && diagAdopt.diagState === null && !diagAdopt.thumbKeyStale,
    JSON.stringify(diagAdopt));
  check('region update: block-windowed patch leaves SR diagnostics untouched',
    diagAdopt.patchedBlock && diagAdopt.stillFull, JSON.stringify(diagAdopt));
  // disabling debug views while on a gated tab moves off it (to Merged) and hides it
  await page.click('#inspModes button[data-mode="contribution"]');
  await settle();
  await expandPanel();
  await page.evaluate(() => {
    const el = document.getElementById('debugViews');
    el.checked = false;
    el.dispatchEvent(new Event('change', { bubbles: true }));
  });
  const debugOff = await page.evaluate(() => ({
    mode: window.__inspector.state.mode,
    contributionHidden: document.querySelector('#inspModes button[data-mode="contribution"]').hidden,
    flowHidden: document.querySelector('#inspModes button[data-mode="srflow"]').hidden,
  }));
  check('disabling debug views leaves gated tabs (mode falls back to Merged, Flow stays)',
    debugOff.mode === 'merged' && debugOff.contributionHidden && !debugOff.flowHidden,
    JSON.stringify(debugOff));
  await page.click('#inspModes button[data-mode="merged"]');

  // ---- re-merge with LK-Reloaded (2×) through the UI ----
  // There is no LK-Reloaded preset in the main menu anymore; the Custom
  // combination below is exactly the former lk2 preset (affine/local aligner
  // seed + iterative trust + HQS merge at 2×).
  // The approach computes its own affine alignment + robust weights inside the
  // solver, so the grid-dependent inspector views (Alignment, Robustness) are
  // removed and the refinement panel is collapsed while it is selected.
  await expandPanel();
  await page.evaluate(() => { window.__inspector.setRefinePanelOpen(true); window.__inspector.setRobustPanelOpen(true); }); // open first: LKR must force both closed
  await page.select('#mergeAlgorithm', 'custom');
  await page.select('#planAlign', 'pyramid+affineLocal');
  await page.select('#planTrust', 'lkrIterative');
  await page.select('#planMerge', 'lkr-hqs');
  await page.select('#planZoom', '2');
  const lkrUi = await page.evaluate(() => {
    const btn = (m) => document.querySelector(`#inspModes button[data-mode="${m}"]`);
    return {
      alignmentHidden: btn('alignment').hidden,
      maskHidden: btn('mask').hidden,
      refinePanelCollapsed: document.getElementById('inspRefinePanel').classList.contains('collapsed'),
      robustPanelCollapsed: document.getElementById('inspRobustPanel').classList.contains('collapsed'),
      dctPriorHidden: document.getElementById('lkrPriorWrap').hidden,
      activeMode: window.__inspector.state.mode,
    };
  });
  check('LK-Reloaded removes the grid-dependent inspector views (Alignment, Robustness), collapses both tool panels, shows DCT prior',
    lkrUi.alignmentHidden && lkrUi.maskHidden && lkrUi.refinePanelCollapsed && lkrUi.robustPanelCollapsed && !lkrUi.dctPriorHidden
    && !['alignment', 'mask'].includes(lkrUi.activeMode), JSON.stringify(lkrUi));
  await page.click('#actionBtn');
  await page.waitForFunction(() =>
    document.getElementById('log').textContent.includes('operator bound L='),
  { timeout: 300000 });
  await page.waitForFunction(() => {
    const b = document.getElementById('inspMergedMode');
    return b && !b.hidden && b.classList.contains('active') && !document.getElementById('inspectorPane').hidden;
  }, { timeout: 60000 });
  const lkrLog = await page.evaluate(() => {
    const text = document.getElementById('log').textContent;
    const summary = text.split('\n').find((l) => l.includes('HQS iterations'));
    const noise = text.split('\n').find((l) => l.includes('operator bound'));
    return {
      reuse: text.includes('reusing the inspection alignment'),
      summary,
      noise,
      downloadName: window.__inspector.mergedResult?.downloadName,
    };
  });
  check('LK-Reloaded merge runs through the UI with reused alignment (solver refines it)',
    lkrLog.reuse && /\d+ HQS iterations × \d+ image steps/.test(lkrLog.summary || ''), lkrLog.summary || '(missing)');
  check('LK-Reloaded logs its noise fit and operator bound',
    /σ=[\d.]+, a=[\d.e+-]+, b=[\d.e+-]+/.test(lkrLog.noise || ''), lkrLog.noise || '(missing)');
  check('LK-Reloaded download is a linear-DNG file named for the scale',
    lkrLog.downloadName.endsWith('_lkr2x_nr13.dng'), lkrLog.downloadName);
  await page.waitForFunction(() =>
    (window.__inspector?.infoText ?? '').includes('linear RGB — no demosaic needed'),
  { timeout: 60000 });
  const lkrView = await page.evaluate(() => window.__inspector.infoText);
  check('LK-Reloaded merged view renders developed linear RGB',
    lkrView.includes('linear RGB — no demosaic needed'), lkrView.slice(0, 110));
  const fpLkr = await mergedFingerprint();
  check('re-merge updates the Merged view pixels (LK-Reloaded vs super-res)',
    fpLkr.sum !== fpSr.sum,
    `fingerprint ${fpSr.sum}->${fpLkr.sum}`);

  // the solver's own views: motion field + robustness weights from the merge result
  await page.evaluate(() => {
    const insp = window.__inspector;
    const idxs = insp.mergedResult.mergeContext.frameIndices;
    const target = insp.session.frameList.find((f) => idxs.includes(f.idx) && !f.isRef);
    insp.state.selectedIdx = target.idx;
    insp.state.selection = new Set([target.idx]);
    insp.refreshIncluded();
  });
  for (const [mode, label] of [['lkr-alignment', 'solver motion field'], ['lkr-weights', 'solver robustness weights']]) {
    await page.click(`#inspModes button[data-mode="${mode}"]`);
    await page.waitForFunction(() => !document.getElementById('inspSpinner').hidden === false
      && window.__inspector.infoText.includes('LK-Reloaded'), { timeout: 30000 });
    const view = await page.evaluate(async () => {
      const session = window.__inspector.session;
      const rendered = await session.renderFrame(window.__inspector.state.selectedIdx, {
        mode: window.__inspector.state.mode, outWidth: 320, outHeight: 240,
        alignmentScale: session.alignmentScale,
      });
      let nonBlack = 0;
      for (let i = 0; i < rendered.bitmap.rgba.length; i += 4) {
        if (rendered.bitmap.rgba[i] + rendered.bitmap.rgba[i + 1] + rendered.bitmap.rgba[i + 2] > 24) nonBlack++;
      }
      return { ratio: nonBlack / (rendered.bitmap.rgba.length / 4), info: window.__inspector.infoText };
    });
    check(`LK-Reloaded inspector view renders (${label})`, view.ratio > 0.01, `${(view.ratio * 100).toFixed(0)}% non-black — ${view.info.slice(0, 90)}`);
  }
  // ←/→ cycling in LKR mode follows the visual tab order:
  // Alignment (solver) -> Difference -> Robustness (solver)
  await page.click('#inspModes button[data-mode="lkr-alignment"]');
  await settle();
  await page.keyboard.press('ArrowRight');
  await settle();
  const afterRight1 = await page.evaluate(() => document.querySelector('#inspModes button.active')?.dataset.mode);
  await page.keyboard.press('ArrowRight');
  await settle();
  const afterRight2 = await page.evaluate(() => document.querySelector('#inspModes button.active')?.dataset.mode);
  check('LKR arrow-key cycling follows visual tab order (Alignment -> Difference -> Robustness)',
    afterRight1 === 'difference' && afterRight2 === 'lkr-weights',
    `right1=${afterRight1} right2=${afterRight2}`);
  // switching back to the merged tab keeps everything consistent
  await page.click('#inspModes button[data-mode="merged"]');
  // switching back to a grid-based algorithm brings the removed tabs back
  await expandPanel();
  await page.select('#mergeAlgorithm', 'fast');
  const restored = await page.evaluate(() => ({
    alignmentHidden: document.querySelector('#inspModes button[data-mode="alignment"]').hidden,
    maskHidden: document.querySelector('#inspModes button[data-mode="mask"]').hidden,
    refinePanelCollapsed: document.getElementById('inspRefinePanel').classList.contains('collapsed'),
    robustPanelCollapsed: document.getElementById('inspRobustPanel').classList.contains('collapsed'),
    dctPriorHidden: document.getElementById('lkrPriorWrap').hidden,
  }));
  check('restoring a grid-based merge algorithm brings the removed tabs back (panels stay collapsed, DCT prior hidden)',
    !restored.alignmentHidden && !restored.maskHidden && restored.refinePanelCollapsed && restored.robustPanelCollapsed && restored.dctPriorHidden,
    JSON.stringify(restored));

  // ---- custom plan (advanced selects): SR-LK float alignment + frequency
  // mismatch trust + weighted-average merge, through the real UI ----
  await page.select('#mergeAlgorithm', 'custom');
  await page.select('#planAlign', 'pyramid+srLK');
  await page.select('#planTrust', 'freqMismatch');
  await page.select('#planMerge', 'weighted-average');
  await page.select('#planZoom', '1');
  const customVis = await page.evaluate(() => ({
    // the custom-plan selects live in per-section .planControl wrappers
    controlsHidden: [...document.querySelectorAll('.planControl')].every((el) => el.hidden),
    dctPriorHidden: document.getElementById('lkrPriorWrap').hidden,
  }));
  check('custom plan controls appear for Custom (advanced) and DCT prior stays hidden',
    !customVis.controlsHidden && customVis.dctPriorHidden, JSON.stringify(customVis));
  // the plan menus must fit the 320px left panel (no horizontal overflow,
  // and the selected option text is not clipped in the closed select)
  const planFit = await page.evaluate(() => {
    const panel = document.getElementById('panel');
    const controlsRect = panel.querySelector('.controls').getBoundingClientRect();
    const selects = [...document.querySelectorAll('.planControl select')].map((s) => {
      const r = s.getBoundingClientRect();
      return { id: s.id, right: r.right, scrollWidth: s.scrollWidth, clientWidth: s.clientWidth };
    });
    return {
      controlsRight: controlsRect.right,
      panelScrollWidth: panel.scrollWidth, panelClientWidth: panel.clientWidth,
      selects,
    };
  });
  check('custom plan menus fit the left panel without clipping',
    planFit.panelScrollWidth <= planFit.panelClientWidth + 1
    && planFit.selects.every((s) => s.right <= planFit.controlsRight + 1 && s.scrollWidth <= s.clientWidth + 1),
    JSON.stringify(planFit));
  await page.click('#actionBtn');
  try {
    await page.waitForFunction(() =>
      window.__inspector?.mergedResult?.mergeContext?.plan?.merge === 'weighted-average',
      { timeout: 120000 });
  } catch (err) {
    const dbg = await page.evaluate(() => ({
      btn: document.getElementById('actionBtn')?.textContent,
      btnDisabled: document.getElementById('actionBtn')?.disabled,
      planMerge: window.__inspector?.mergedResult?.mergeContext?.plan?.merge,
      logTail: document.getElementById('log')?.textContent?.slice(-400),
    })).catch(() => null);
    throw new Error(`custom merge timeout; debug=${JSON.stringify(dbg)}`);
  }
  const customInfo = await page.evaluate(() => {
    const m = window.__inspector.mergedResult;
    let bad = 0;
    for (let i = 0; i < m.pixels.length; i++) if (!Number.isFinite(m.pixels[i])) bad++;
    return { plan: m.mergeContext.plan, bad, w: m.width, h: m.height, linear: m.linear };
  });
  check('custom weighted-average plan merges (float alignment + freq trust) to a finite mosaic',
    customInfo.plan.align === 'pyramid+srLK' && customInfo.plan.trust === 'freqMismatch'
    && customInfo.bad === 0 && !customInfo.linear && customInfo.w === 256 && customInfo.h === 256,
    JSON.stringify(customInfo));
  // an invalid trust change (spatial + freq-wiener) must not reset the
  // display alignment to the seed grids: the last valid plan stays in effect
  await page.select('#planMerge', 'freq-wiener');
  await page.click('#inspModes button[data-mode="alignment"]');
  await settle();
  const dispBefore = await page.evaluate(async () => {
    const s = window.__inspector.session;
    const f = s.frameList.find((fr) => !fr.isRef);
    const t = await s.displayTexels(f.idx);
    let sum = 0;
    for (const v of t) sum += v;
    return { align: s.displayPlan?.align, sum };
  });
  await page.select('#planTrust', 'spatial'); // invalid with freq-wiener
  await settle();
  const dispAfter = await page.evaluate(async () => {
    const s = window.__inspector.session;
    const f = s.frameList.find((fr) => !fr.isRef);
    const t = await s.displayTexels(f.idx);
    let sum = 0;
    for (const v of t) sum += v;
    return { align: s.displayPlan?.align, sum };
  });
  check('invalid trust selection keeps the last valid display alignment',
    dispBefore.align === 'pyramid+srLK' && dispAfter.align === 'pyramid+srLK' && dispAfter.sum === dispBefore.sum,
    `before=${JSON.stringify(dispBefore)} after=${JSON.stringify(dispAfter)}`);
  await page.select('#mergeAlgorithm', 'fast');

  // ---- DNG compression dropdown: lossless (default) → uncompressed → lossy →
  // lossless JPEG XL. Switching compression marks the last merge stale
  // (Download -> Re-process) instead of silently serving the old blob, and
  // each compressed run must log itself and shrink the DNG accordingly. ----
  await expandPanel();
  await page.select('#mergeAlgorithm', 'sr2');
  const mergedCount = () => page.evaluate(() =>
    (document.getElementById('log').textContent.match(/Merged result added/g) || []).length);
  const mergedBeforeSr = await mergedCount();
  await page.click('#actionBtn');
  await page.waitForFunction((prev) =>
    (document.getElementById('log').textContent.match(/Merged result added/g) || []).length > prev,
    { timeout: 300000 }, mergedBeforeSr);
  const compressedLen = await page.evaluate(() => window.__inspector.mergedResult?.dngBytes?.length ?? 0);
  check('baseline super-res merge writes a compressed linear DNG', compressedLen > 0, `${compressedLen} B`);
  await page.select('#dngCompression', 'none'); // uncompressed linear output
  const afterToggle = await page.evaluate(() => ({
    value: document.getElementById('dngCompression').value,
    action: document.getElementById('actionBtn').textContent,
  }));
  check('switching compression to uncompressed marks the last (lossless) merge stale',
    afterToggle.value === 'none' && afterToggle.action === 'Re-process burst', JSON.stringify(afterToggle));
  const mergedBeforeRaw = await mergedCount();
  await page.click('#actionBtn'); // re-process with the current (uncompressed) setting
  await page.waitForFunction((prev) =>
    (document.getElementById('log').textContent.match(/Merged result added/g) || []).length > prev,
    { timeout: 300000 }, mergedBeforeRaw);
  const rawInfo = await page.evaluate(() => ({
    len: window.__inspector.mergedResult?.dngBytes?.length ?? 0,
    linear: window.__inspector.mergedResult?.linear ?? null,
    dngLines: document.getElementById('log').textContent.split('\n').filter((l) => l.includes('DNG written')),
  }));
  const lastDngLine = rawInfo.dngLines[rawInfo.dngLines.length - 1] || '';
  check('uncompressed super-res DNG is full-size and logged as uncompressed',
    rawInfo.linear && rawInfo.len > compressedLen * 1.25
      && lastDngLine.includes('uncompressed raw') && !lastDngLine.includes('LJPEG-compressed'),
    `len=${rawInfo.len} vs compressed=${compressedLen} — ${lastDngLine.slice(0, 120)}`);

  // lossy JPEG XL: same merge, smallest output, logged as JPEG XL-compressed.
  // Exercises the in-browser worker pool + the vendored encoder WASM.
  await page.select('#dngCompression', 'jxl');
  const mergedBeforeJxl = await mergedCount();
  await page.click('#actionBtn');
  await page.waitForFunction((prev) =>
    (document.getElementById('log').textContent.match(/Merged result added/g) || []).length > prev,
    { timeout: 300000 }, mergedBeforeJxl);
  const jxlInfo = await page.evaluate(() => ({
    len: window.__inspector.mergedResult?.dngBytes?.length ?? 0,
    dngLines: document.getElementById('log').textContent.split('\n').filter((l) => l.includes('DNG written')),
  }));
  const jxlLine = jxlInfo.dngLines[jxlInfo.dngLines.length - 1] || '';
  check('lossy super-res DNG is the smallest and logged as JPEG XL-compressed',
    jxlInfo.len > 0 && jxlInfo.len < compressedLen && jxlLine.includes('JPEG XL-compressed'),
    `len=${jxlInfo.len} vs lossless=${compressedLen} — ${jxlLine.slice(0, 120)}`);

  // lossy JPEG XL quality presets: the select appears only for Lossy, changing
  // it stale-marks the lossy merge, and the log names the preset. Size/error
  // differentiation between presets is covered headlessly (test/jxl.mjs) —
  // this burst's white=4000 sits near the encoder's noise floor.
  const qualityRow = () => page.evaluate(() => ({
    hidden: document.getElementById('jxlQualityRow').hidden,
    value: document.getElementById('jxlQuality').value,
    action: document.getElementById('actionBtn').textContent,
  }));
  check('JPEG XL quality select is visible (and High, the default) while Lossy is selected',
    (await qualityRow()).hidden === false && (await qualityRow()).value === '0.25', JSON.stringify(await qualityRow()));
  await page.select('#jxlQuality', '0.125');
  const afterQuality = await qualityRow();
  check('changing JPEG XL quality marks the lossy merge stale',
    afterQuality.action === 'Re-process burst' && !afterQuality.hidden && afterQuality.value === '0.125',
    JSON.stringify(afterQuality));
  const mergedBeforeQ = await mergedCount();
  await page.click('#actionBtn');
  await page.waitForFunction((prev) =>
    (document.getElementById('log').textContent.match(/Merged result added/g) || []).length > prev,
    { timeout: 300000 }, mergedBeforeQ);
  const qInfo = await page.evaluate(() => ({
    len: window.__inspector.mergedResult?.dngBytes?.length ?? 0,
    dngLines: document.getElementById('log').textContent.split('\n').filter((l) => l.includes('DNG written')),
  }));
  const qLine = qInfo.dngLines[qInfo.dngLines.length - 1] || '';
  check('maximum-quality lossy DNG is logged with the preset name',
    qInfo.len > 0 && qLine.includes('maximum quality') && qLine.includes('JPEG XL-compressed'),
    `len=${qInfo.len} — ${qLine.slice(0, 130)}`);
  await page.select('#jxlQuality', '0.25'); // restore the default quality

  // lossless JPEG XL: bit-exact like LJPEG but smaller (libjxl lossless in the
  // browser worker pool; the container→bare-codestream strip runs there too).
  await page.select('#dngCompression', 'jxl-lossless');
  const mergedBeforeJxlL = await mergedCount();
  await page.click('#actionBtn');
  await page.waitForFunction((prev) =>
    (document.getElementById('log').textContent.match(/Merged result added/g) || []).length > prev,
    { timeout: 300000 }, mergedBeforeJxlL);
  const jxlLosslessInfo = await page.evaluate(() => ({
    len: window.__inspector.mergedResult?.dngBytes?.length ?? 0,
    dngLines: document.getElementById('log').textContent.split('\n').filter((l) => l.includes('DNG written')),
  }));
  const jxlLosslessLine = jxlLosslessInfo.dngLines[jxlLosslessInfo.dngLines.length - 1] || '';
  check('lossless-JXL super-res DNG beats lossless JPEG in size and logs itself as lossless JPEG XL',
    jxlLosslessInfo.len > 0 && jxlLosslessInfo.len < compressedLen
      && jxlLosslessLine.includes('JPEG XL-compressed (lossless)') && jxlLosslessLine.includes('lossless JPEG XL'),
    `len=${jxlLosslessInfo.len} vs lossless-JPEG=${compressedLen} — ${jxlLosslessLine.slice(0, 120)}`);
  await expandPanel();
  await page.select('#dngCompression', 'ljpeg'); // restore the default for the sections below
  await page.select('#mergeAlgorithm', 'fast');
  check('JPEG XL quality select hides when Lossy is deselected',
    (await qualityRow()).hidden === true, JSON.stringify(await qualityRow()));

  // ---- pass 2: refinement + deferred Merged-view region update ----
  // A fresh burst with "Inspect alignment first" on: merge all 4 frames with the
  // ORIGINAL (misaligned) grids, then refine the subject frame from another tab. The
  // Merged view must stay untouched (deferred) until its tab is opened, then update in
  // the background — block region changes, everything outside stays identical, and the
  // old image remains up until the new one is rendered (no blanking).
  await loadBurst(true);
  await page.waitForFunction(() =>
    !document.getElementById('inspectorPane').hidden
    && document.querySelectorAll('.insp-row').length === 4, { timeout: 120000 });
  // wait for the calibration pass so the refinement doesn't queue behind it
  await page.waitForFunction(() => {
    const rows = [...document.querySelectorAll('.insp-row')].filter((r) => !r.querySelector('.insp-refbadge'));
    return rows.every((r) => r.querySelector('.insp-diff').textContent !== '–');
  }, { timeout: 60000 });

  await page.click('#actionBtn'); // all 4 frames, subject block still misaligned
  await page.waitForFunction(() => {
    const b = document.getElementById('inspMergedMode');
    return b && !b.hidden && !document.getElementById('inspectorPane').hidden;
  }, { timeout: 120000 });
  await settle(); // let the Merged render land

  const mergedRegionSum = () => page.evaluate(() => {
    const m = window.__inspector.mergedResult;
    if (!m) return null;
    const ch = m.linear ? 3 : 1;
    let center = 0, corner = 0;
    for (let y = Math.round(m.height * 0.4); y < Math.round(m.height * 0.6); y++) {
      for (let x = Math.round(m.width * 0.4); x < Math.round(m.width * 0.6); x++) {
        center += m.pixels[(y * m.width + x) * ch];
      }
    }
    for (let y = 0; y < 16; y++) {
      for (let x = 0; x < 16; x++) corner += m.pixels[(y * m.width + x) * ch];
    }
    return { center, corner };
  });
  const mergedBefore = await mergedRegionSum();
  check('pass 2: merged result exists (4 frames, pre-refinement)', mergedBefore && mergedBefore.center > 0);

  // refine the subject frame from the Original tab: draw the refine area with
  // the Refinement panel's Box tool (finishing the drag auto-runs) → the update must defer
  await page.click('#inspModes button[data-mode="original"]');
  await settle();
  await page.evaluate(() => {
    const row = [...document.querySelectorAll('.insp-row')]
      .find((r) => r.querySelector('.insp-file').textContent === 'd_subject.dng');
    row.dispatchEvent(new MouseEvent('click', { bubbles: true }));
  });
  await settle();
  await page.click('#inspRefinePanelToggle'); // expand = refinement mode (panel was collapsed)
  await page.click('#inspRefineToolBox');
  const ovBoxRegion = await (await page.$('#inspOverlay')).boundingBox();
  await page.mouse.move(ovBoxRegion.x + ovBoxRegion.width * 0.2, ovBoxRegion.y + ovBoxRegion.height * 0.2);
  await page.mouse.down();
  await page.mouse.move(ovBoxRegion.x + ovBoxRegion.width * 0.8, ovBoxRegion.y + ovBoxRegion.height * 0.8, { steps: 6 });
  await page.mouse.up();
  // finishing the drag auto-runs refinement on the drawn area; that run
  // fixes the block and queues the deferred Merged-view update (mode here is
  // Original, so the info line carries the deferred-update note)
  await page.waitForFunction(() =>
    window.__inspector.infoText.includes('the Merged view will update when you open it'),
    { timeout: 120000 });
  const mergedMid = await mergedRegionSum();
  check('pass 2: Merged view untouched while the update is deferred',
    mergedMid.center === mergedBefore.center && mergedMid.corner === mergedBefore.corner,
    `center=${mergedMid.center} corner=${mergedMid.corner}`);

  // opening the Merged tab triggers the background region update: the block region
  // changes (the refined frame now contributes correctly), the corner is untouched
  await page.click('#inspMergedMode');
  await page.waitForFunction(() =>
    window.__inspector.infoText.includes('Merged view updated'), { timeout: 120000 });
  await settle(); // let the follow-up render land
  const mergedAfter = await mergedRegionSum();
  check('pass 2: Merged view updated in the refined region (block changed, corner untouched)',
    mergedAfter.center !== mergedBefore.center && mergedAfter.corner === mergedBefore.corner,
    `center ${mergedBefore.center} → ${mergedAfter.center}, corner ${mergedBefore.corner} → ${mergedAfter.corner}`);
  const updateLogged = await page.evaluate(() =>
    document.getElementById('log').textContent.includes('Merged view updated in the refined region'));
  check('pass 2: region update logged with timing', updateLogged);
  // the canvas still shows a fully rendered (non-blank) merged image after the update
  const mergedCanvas = await page.evaluate(() => {
    const c = document.getElementById('inspCanvas');
    const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
    let lit = 0;
    for (let i = 0; i < d.length; i += 4) if (d[i] + d[i + 1] + d[i + 2] > 24) lit++;
    return lit / (d.length / 4);
  });
  check('pass 2: Merged view re-rendered without blanking', mergedCanvas > 0.9,
    `lit=${(mergedCanvas * 100).toFixed(0)}%`);

  // ---- robustness edits queue a deferred Merged-view region update ----
  // Undo the refinement first: with refined alignment every frame contributes
  // the same texture (excluding one is pixel-identical), but with the
  // misaligned block back, forcing INCLUDE on d_subject measurably pulls its
  // shifted block into the merged center.
  const mergedBeforeRobust = await mergedRegionSum();
  await page.evaluate(async () => {
    const insp = window.__inspector;
    const center = () => {
      const f = insp.session.frameList.find((fr) => fr.name === 'd_subject.dng');
      const w = insp.session.tileInfo.w;
      return [f.texels[(3 * w + 3) * 2], f.texels[(3 * w + 3) * 2 + 1]].join(',');
    };
    let guard = 0;
    while (center() === '8,6' && guard++ < 12) { if (!await insp.undo()) break; }
  });
  await page.evaluate(() => {
    window.__inspector.setRobustPanelOpen(true);
    window.__inspector.setMode('original');
  });
  await page.waitForFunction(() =>
    window.__inspector._renderedMode === 'original' && !window.__inspector.renderBusy,
    { timeout: 60000 });
  await page.click('#inspRobustTools button[data-rtool="box"]');
  await page.click('#inspRobustIncludeSeg button[data-rinclude="1"]');
  const ovBoxR = await (await page.$('#inspOverlay')).boundingBox();
  await page.mouse.move(ovBoxR.x + ovBoxR.width * 0.4, ovBoxR.y + ovBoxR.height * 0.4);
  await page.mouse.down();
  await page.mouse.move(ovBoxR.x + ovBoxR.width * 0.6, ovBoxR.y + ovBoxR.height * 0.6, { steps: 5 });
  await page.mouse.up();
  await page.waitForFunction(() =>
    window.__inspector.infoText.includes('the Merged view will update when you open it'),
    { timeout: 60000 });
  const dirtyBtn = await page.evaluate(() => document.getElementById('actionBtn').textContent);
  check('robustness edit queues deferred Merged update and marks the merge dirty',
    dirtyBtn.includes('Re-process'), dirtyBtn);
  await page.click('#inspMergedMode');
  await page.waitForFunction(() =>
    window.__inspector.infoText.includes('Merged view updated'), { timeout: 120000 });
  await settle(); // let the follow-up render land
  const mergedAfterRobust = await mergedRegionSum();
  check('pass 2: Merged view updated in the robustness-painted region (center changed, corner untouched)',
    mergedAfterRobust.center !== mergedBeforeRobust.center && mergedAfterRobust.corner === mergedBeforeRobust.corner,
    `center ${mergedBeforeRobust.center} → ${mergedAfterRobust.center}, corner ${mergedBeforeRobust.corner} → ${mergedAfterRobust.corner}`);
  await page.evaluate(() => {
    window.__inspector.setRobustPanelOpen(false);
    // opening the Robustness panel collapsed the Refinement panel (exclusivity)
    // and persisted that; restore the persisted refine-open state the
    // portrait persistence check below expects after reload
    localStorage.setItem('bpw.refinePanelOpen', '1');
  });

  // ---- crop-to-subject merge (the pass-2 burst is still loaded) ----
  // The subject area is still the default centered half → sensor rect 64..192
  // on the 256px frames. The action menu's "Download cropped DNG" runs a
  // one-shot merge of just that region: the crop geometry must propagate to
  // the merged payload, the DNG log line + filename, and the Merged view's
  // info label (and the DNG downloads on completion).
  await page.click('#actionMenuBtn');
  await page.click('#actionDownloadCropped');
  await page.waitForFunction(() =>
    document.getElementById('log').textContent.includes('Crop: merging'), { timeout: 180000 });
  await page.waitForFunction(() => {
    const b = document.getElementById('inspMergedMode');
    return b && !b.hidden && b.classList.contains('active') && !document.getElementById('inspectorPane').hidden
      && window.__inspector.infoText.includes('CROP');
  }, { timeout: 60000 });
  const cropMerge = await page.evaluate(() => {
    const m = window.__inspector.mergedResult;
    const line = document.getElementById('log').textContent.split('\n').findLast((l) => l.includes('DNG written'));
    return {
      crop: m.crop, width: m.width, height: m.height,
      downloadName: window.__inspector.mergedResult?.downloadName,
      dngLog: line,
      info: window.__inspector.infoText,
    };
  });
  check('crop merge: payload carries the sensor-px crop rect',
    cropMerge.crop?.x0 === 64 && cropMerge.crop?.y0 === 64
      && cropMerge.crop?.x1 === 192 && cropMerge.crop?.y1 === 192
      && cropMerge.crop?.fullWidth === 256 && cropMerge.crop?.fullHeight === 256
      && cropMerge.width === 128 && cropMerge.height === 128,
    JSON.stringify(cropMerge.crop));
  check('crop merge: DNG filename + log record crop size/origin',
    /_crop128x128_64-64\.dng$/.test(cropMerge.downloadName)
      && cropMerge.dngLog?.includes('— crop 128×128 of 256×256 at (x 64, y 64)'),
    `${cropMerge.downloadName} — ${cropMerge.dngLog?.trim()}`);
  check('crop merge: Merged view labels the crop',
    cropMerge.info.includes('· CROP 128×128 of 256×256 at (x 64, y 64)'),
    cropMerge.info.slice(0, 110));

  // ---- stale Custom aligner must not leak into preset inspections ----
  // planAlign persists while hidden under presets; with Super-res 2x selected
  // the inspection must run plain (no edge map resolved) even if the hidden
  // Custom Alignment select still says pyramid+edgePrior.
  await page.evaluate(() => {
    const ma = document.getElementById('mergeAlgorithm');
    ma.value = 'sr2'; ma.dispatchEvent(new Event('change', { bubbles: true }));
    const pa = document.getElementById('planAlign');
    pa.value = 'pyramid+edgePrior'; pa.dispatchEvent(new Event('change', { bubbles: true }));
  });
  await loadBurst(true);
  await page.waitForSelector('#inspectorPane:not([hidden])', { timeout: 60000 });
  await page.waitForFunction(() => window.__inspector?.session?.frameList?.length === 4, { timeout: 120000 });
  const staleEdge = await page.evaluate(() => ({
    hasEdgeMap: !!window.__inspector.session.edgeMap,
    planAlign: document.getElementById('planAlign').value,
    algorithm: window.__inspector.state.algorithm,
  }));
  check('preset Super-res inspection ignores the stale hidden edge-prior aligner setting',
    staleEdge.hasEdgeMap === false && staleEdge.planAlign === 'pyramid+edgePrior' && staleEdge.algorithm === 'sr',
    JSON.stringify(staleEdge));

  // ---- load-time SlimSAM segmentation runs even with "Center frame" reference mode ----
  // Synthetic DNGs carry no AF maker notes, so stub AF detection via the
  // window seam; SlimSAM itself is real (already exercised by the
  // click-to-segment tests above, model cached).
  await page.goto(`http://localhost:${port}/`, { waitUntil: 'load' });
  await page.evaluate((files) => {
    document.getElementById('autoDownload').checked = false;
    document.getElementById('inspectFirst').checked = true;
    document.getElementById('refMode').value = 'center'; // Center frame mode
    document.getElementById('refMode').dispatchEvent(new Event('change', { bubbles: true }));
    window.__detectAfAreaRoi = async () => ({ x0: 0.4, y0: 0.4, x1: 0.6, y1: 0.6 });
    const toBytes = (b64) => Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
    const dt = new DataTransfer();
    for (const [name, b64] of Object.entries(files)) {
      dt.items.add(new File([toBytes(b64)], name, { type: 'image/x-adobe-dng' }));
    }
    const input = document.getElementById('fileInput');
    input.files = dt.files;
    input.dispatchEvent(new Event('change', { bubbles: true }));
  }, dngBase64);
  // generous budget: this load runs the real SlimSAM encode for the
  // load-time segmentation (cold session creation + CPU inference headless
  // can take minutes; measured ~2 min cold, >5 min under sustained load)
  await page.waitForSelector('#inspectorPane:not([hidden])', { timeout: 600000 });
  await page.waitForFunction(() =>
    window.__inspector?.state?.subjectSource === 'mask' && !!window.__inspector.session.subjectMask,
    { timeout: 180000 });
  const segAutoSharpOff = await page.evaluate(() => ({
    source: window.__inspector.state.subjectSource,
    hasMask: !!window.__inspector.session.subjectMask,
    refModeValue: document.getElementById('refMode').value,
    logHasMask: document.getElementById('log').textContent.includes('Subject mask (SlimSAM'),
    clearVisible: !document.getElementById('inspClearRoi').hidden,
  }));
  check('load-time segmentation runs with Center frame mode and becomes the subject (clear button visible)',
    segAutoSharpOff.source === 'mask' && segAutoSharpOff.hasMask
    && segAutoSharpOff.refModeValue === 'center' && segAutoSharpOff.logHasMask
    && segAutoSharpOff.clearVisible,
    JSON.stringify(segAutoSharpOff));

  // ---- pass 3: portrait burst (EXIF orientation 8 on landscape sensor frames) ----
  // Stored 256x128 with Orientation 8 (raw IFD + IFD0, as camera DNGs carry it;
  // flashraw resolves a DNG's orientation from IFD0). decodeRaw must rotate the
  // mosaic: session geometry portrait, Original view portrait and upright.
  {
    const PW = 256, PH = 128;
    const mkPortraitPixels = (dx = 0, dy = 0) => {
      const pixels = new Uint16Array(PW * PH);
      for (let y = 0; y < PH; y++) {
        for (let x = 0; x < PW; x++) {
          const cell = (y % 2) * 2 + (x % 2);
          const xs = Math.min(Math.max(x - dx, 0), PW - 1), ys = Math.min(Math.max(y - dy, 0), PH - 1);
          pixels[y * PW + x] = BLACK[cell] + texture(xs, ys);
        }
      }
      return pixels;
    };
    const patchIfd0Orientation = (bytes, code) => {
      const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
      const ifdOff = dv.getUint32(4, true);
      const n = dv.getUint16(ifdOff, true);
      for (let i = 0; i < n; i++) {
        const e = ifdOff + 2 + i * 12;
        if (dv.getUint16(e, true) === 274) { dv.setUint16(e + 8, code, true); return; }
      }
      throw new Error('IFD0 Orientation tag not found');
    };
    const portraitFiles = {};
    for (const [name, px] of [['p_ref.dng', mkPortraitPixels()], ['q_shifted.dng', mkPortraitPixels(4, 2)], ['r_identical.dng', mkPortraitPixels()]]) {
      const bytes = await writeDNG(px, { ...dngOptions, width: PW, height: PH, orientation: 8 }, { thumbnail: null });
      patchIfd0Orientation(bytes, 8);
      portraitFiles[name] = Buffer.from(bytes).toString('base64');
    }
    await loadBurst(true, portraitFiles);
    await page.waitForSelector('#inspectorPane:not([hidden])', { timeout: 60000 });
    await page.waitForFunction(() => window.__inspector?.session?.width === 128, { timeout: 60000 });
    // the panel was left expanded in pass 2: that state persists across the reload
    const panelPersisted = await page.evaluate(() =>
      document.getElementById('inspRefinePanelHead').getAttribute('aria-expanded') === 'true'
      && !document.getElementById('inspRefinePanel').classList.contains('collapsed'));
    check('refinement panel expanded state persists across reload', panelPersisted);
    const portraitGeom = await page.evaluate(() => ({
      w: window.__inspector.session.width,
      h: window.__inspector.session.height,
      orientation: window.__inspector.session.framesIn[0].orientation,
      sensorOrientation: window.__inspector.session.framesIn[0].sensorOrientation,
    }));
    check('portrait burst: decode rotates the mosaic to display orientation (128x256, orientation 1 / sensor 8)',
      portraitGeom.w === 128 && portraitGeom.h === 256
      && portraitGeom.orientation === 1 && portraitGeom.sensorOrientation === 8,
      JSON.stringify(portraitGeom));
    await page.evaluate(() => window.__inspector.setMode('original'));
    await page.waitForFunction(() =>
      window.__inspector._renderedMode === 'original' && !window.__inspector.renderBusy,
      { timeout: 60000 });
    const portraitCanvas = await page.evaluate(() => {
      const c = window.__inspector.el.canvas;
      const ctx = c.getContext('2d');
      const bw = Math.max(2, Math.round(c.width * 0.08)), bh = Math.max(2, Math.round(c.height * 0.08));
      const mean = (x0, y0) => {
        const d = ctx.getImageData(x0, y0, bw, bh).data;
        let s = 0;
        for (let i = 0; i < d.length; i += 4) s += d[i] + d[i + 1] + d[i + 2];
        return s / (bw * bh);
      };
      const ix = Math.round(c.width * 0.04), iy = Math.round(c.height * 0.04);
      return {
        w: c.width, h: c.height,
        TL: mean(ix, iy), TR: mean(c.width - ix - bw, iy),
        BL: mean(ix, c.height - iy - bh), BR: mean(c.width - ix - bw, c.height - iy - bh),
      };
    });
    // sensor gradient (bright toward +x/+y) rotated 270 CW: TR brightest, BL darkest
    check('portrait burst: Original view is a portrait, upright bitmap',
      portraitCanvas.h > portraitCanvas.w
      && portraitCanvas.TR > portraitCanvas.TL
      && portraitCanvas.TL > portraitCanvas.BR
      && portraitCanvas.BR > portraitCanvas.BL,
      JSON.stringify(portraitCanvas));
  }

  // ---- pass 4: folder input -> automatic burst detection ----
  // A folder holding one burst with an unrelated frame in the middle (must be
  // bridged and loaded excluded) plus a second burst 30 s later (split by the
  // 1 s Burst gap limit, so the runs pane lists two candidates).
  {
    const unrelatedPixels = (() => {
      let seed = 123456789;
      const rnd = () => { seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0; return seed / 4294967296; };
      const px = new Uint16Array(W * H);
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) {
          const cell = (y % 2) * 2 + (x % 2);
          px[y * W + x] = BLACK[cell] + Math.round(100 + 3600 * rnd());
        }
      }
      return px;
    })();
    const laterOptions = { ...dngOptions, exif: { ...dngOptions.exif, captureTime: '2024-06-01T12:00:30Z' } };
    const latestOptions = { ...dngOptions, exif: { ...dngOptions.exif, captureTime: '2024-06-01T12:01:00Z' } };
    const enc = async (px, opts = dngOptions) => Buffer.from(await writeDNG(px, opts, { thumbnail: null })).toString('base64');
    const folderFiles = {
      ...dngBase64, // a_ref, b_shifted, c_identical, d_subject
      'bb_unrelated.dng': await enc(unrelatedPixels),
      'z_ref.dng': await enc(mkPixels(), laterOptions),
      'z_shifted.dng': await enc(mkPixels(4, 2), laterOptions),
      // a perfectly aligned pair 30 s later: worst by time, best by alignment
      'zz_clean1.dng': await enc(mkPixels(), latestOptions),
      'zz_clean2.dng': await enc(mkPixels(), latestOptions),
    };
    await page.goto(`http://localhost:${port}/`, { waitUntil: 'load' });
    // Progressive-display landmarks: when the runs pane first shows, when
    // its first card appears, and when the completion log line lands.
    await page.evaluate(() => {
      window.__progMarks = {};
      const mark = (name) => { if (window.__progMarks[name] == null) window.__progMarks[name] = performance.now(); };
      const pane = document.getElementById('runsPane');
      new MutationObserver(() => { if (!pane.hidden) mark('pane'); }).observe(pane, { attributes: true, attributeFilter: ['hidden'] });
      const list = document.getElementById('runsList');
      new MutationObserver(() => { if (list.children.length) mark('firstCard'); }).observe(list, { childList: true });
      const logEl = document.getElementById('log');
      new MutationObserver(() => { if (logEl.textContent.includes('Burst detection:')) mark('done'); }).observe(logEl, { childList: true, characterData: true, subtree: true });
    });
    await page.evaluate((files) => {
      document.getElementById('autoDownload').checked = false;
      const toBytes = (b64) => Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
      const dt = new DataTransfer();
      for (const [name, b64] of Object.entries(files)) {
        const f = new File([toBytes(b64)], name, { type: 'image/x-adobe-dng' });
        Object.defineProperty(f, 'webkitRelativePath', { value: `test-folder/${name}` });
        dt.items.add(f);
      }
      const input = document.getElementById('folderInput');
      input.files = dt.files;
      input.dispatchEvent(new Event('change', { bubbles: true }));
    }, folderFiles);
    await page.waitForSelector('#runsPane:not([hidden])', { timeout: 120000 });
    // the pane shows at scan start now; wait for the streamed cards + done log
    await page.waitForFunction(() => document.querySelectorAll('.run-row').length === 3, { timeout: 120000 });
    await page.waitForFunction(() => window.__progMarks?.done != null, { timeout: 120000 });
    const progMarks = await page.evaluate(() => window.__progMarks);
    check('folder: runs pane and first burst show before the scan completes (progressive)',
      progMarks.pane != null && progMarks.firstCard != null
      && progMarks.pane < progMarks.firstCard && progMarks.firstCard < progMarks.done,
      JSON.stringify(progMarks));
    const runsInfo = await page.evaluate(() => ({
      cards: [...document.querySelectorAll('.run-row')].map((c) => c.textContent),
      frames: [...document.querySelectorAll('.run-row [data-col="frames"]')].map((c) => c.textContent),
      summary: document.getElementById('runsSummary').textContent,
    }));
    check('folder: detection lists three candidate bursts', runsInfo.cards.length === 3,
      JSON.stringify(runsInfo.cards));
    check('folder: time sort is the default (first burst is the earliest)',
      /a_ref\.dng/.test(runsInfo.cards[0] ?? '') && /zz_clean1\.dng/.test(runsInfo.cards[2] ?? ''),
      JSON.stringify(runsInfo.cards));
    check('folder: the first burst spans 5 frames with the unrelated frame bridged',
      runsInfo.frames?.[0] === '5' && /1 bridged/.test(runsInfo.cards[0] ?? '')
      && /bb_unrelated\.dng/.test(runsInfo.cards[0] ?? ''), runsInfo.cards[0]);
    await page.waitForFunction(() => {
      const imgs = [...document.querySelectorAll('.run-row img.run-thumb.loaded')];
      return imgs.length === 3 && imgs.every((im) => im.complete && im.naturalWidth > 0);
    }, { timeout: 60000 });
    check('folder: burst cards show a loaded thumbnail each', true);
    // header-click sorting: avg align ascending puts the clean burst first
    await page.click('[data-runs-sort="avgAlign"]');
    await page.waitForFunction(() =>
      document.querySelector('.run-row')?.textContent.includes('zz_clean1.dng'),
      { timeout: 10000 });
    const alignOrder = await page.evaluate(() =>
      [...document.querySelectorAll('.run-row')].map((c) => ({
        title: c.querySelector('.run-title')?.textContent ?? '',
        avg: c.querySelector('[data-col="avgAlign"]')?.textContent ?? '',
      })));
    check('folder: sort by avg align puts the clean burst first (titles stay chronological)',
      /Burst 3/.test(alignOrder[0]?.title ?? '') && alignOrder[0]?.avg === '0.00',
      JSON.stringify(alignOrder));
    // frames header: first click is most-frames-first; re-click reverses
    await page.click('[data-runs-sort="frames"]');
    await page.waitForFunction(() =>
      document.querySelector('.run-row')?.textContent.includes('a_ref.dng'),
      { timeout: 10000 });
    const framesOrder = await page.evaluate(() =>
      [...document.querySelectorAll('.run-row')].map((c) => ({
        title: c.querySelector('.run-title')?.textContent ?? '',
        frames: c.querySelector('[data-col="frames"]')?.textContent ?? '',
      })));
    check('folder: sort by frames puts the longest burst first',
      /Burst 1/.test(framesOrder[0]?.title ?? '') && framesOrder[0]?.frames === '5'
      && /Burst 2/.test(framesOrder[1]?.title ?? '') && /Burst 3/.test(framesOrder[2]?.title ?? ''),
      JSON.stringify(framesOrder));
    await page.click('[data-runs-sort="frames"]'); // reverse: fewest first
    await page.waitForFunction(() =>
      document.querySelector('.run-row [data-col="frames"]')?.textContent === '2',
      { timeout: 10000 });
    check('folder: clicking the active column reverses the sort', true);
    await page.click('[data-runs-sort="time"]');
    await page.waitForFunction(() =>
      document.querySelector('.run-row')?.textContent.includes('a_ref.dng'),
      { timeout: 10000 });
    check('folder: sort by time restores chronological order', true);
    // minimum-frames number input: 3 hides both 2-frame bursts, 6 hides everything,
    // back to 2 restores all three (no rescan)
    const setMinFrames = async (v) => page.evaluate((val) => {
      const el = document.getElementById('burstMinFrames');
      el.value = String(val);
      el.dispatchEvent(new Event('input', { bubbles: true }));
      el.dispatchEvent(new Event('change', { bubbles: true }));
    }, v);
    await setMinFrames(3);
    await page.waitForFunction(() => document.querySelectorAll('.run-row').length === 1, { timeout: 10000 });
    const minInfo = await page.evaluate(() => ({
      summary: document.getElementById('runsSummary').textContent,
      label: document.getElementById('burstMinFrames').value,
      first: document.querySelector('.run-row')?.textContent ?? '',
    }));
    check('folder: minimum-frames input filters shorter bursts live',
      /1 of 3 candidate bursts with at least 3 frames/.test(minInfo.summary)
      && minInfo.label === '3' && /Burst 1/.test(minInfo.first),
      JSON.stringify(minInfo));
    await setMinFrames(6);
    await page.waitForFunction(() => document.querySelectorAll('.run-row').length === 0, { timeout: 10000 });
    const noneInfo = await page.evaluate(() => document.getElementById('runsSummary').textContent);
    check('folder: minimum above every burst shows the empty-filter message',
      /No candidate bursts with at least 6 frames/.test(noneInfo), noneInfo);
    await setMinFrames(2);
    await page.waitForFunction(() => document.querySelectorAll('.run-row').length === 3, { timeout: 10000 });
    check('folder: lowering the minimum restores all bursts without rescanning', true);
    // hover preview: popup shows a larger image and cycles the burst's frames
    await page.hover('.run-row img.run-thumb');
    await page.waitForSelector('#runPreviewPop:not([hidden])', { timeout: 10000 });
    await page.waitForFunction(() => {
      const im = document.getElementById('runPreviewImg');
      return im?.classList.contains('loaded') && im.complete && im.naturalWidth > 0;
    }, { timeout: 60000 });
    const popInfo = await page.evaluate(() => ({
      popW: document.getElementById('runPreviewPop').getBoundingClientRect().width,
      thumbW: document.querySelector('.run-row img.run-thumb').getBoundingClientRect().width,
      caption: document.getElementById('runPreviewCaption').textContent,
    }));
    check('folder: hover popup shows a larger image than the card thumbnail',
      popInfo.popW > popInfo.thumbW * 2 && /c_identical\.dng/.test(popInfo.caption),
      JSON.stringify(popInfo));
    const seenCaptions = await page.evaluate(async () => {
      const seen = [];
      const t0 = Date.now();
      while (Date.now() - t0 < 15000) {
        const t = document.getElementById('runPreviewCaption')?.textContent;
        if (t && !seen.includes(t)) seen.push(t);
        if (seen.length >= 5) break;
        await new Promise((r) => setTimeout(r, 90)); // off-phase with the 200 ms cycle
      }
      return seen;
    });
    check('folder: hover preview loops through all photos in the burst (bridged included)',
      seenCaptions.length >= 4 && seenCaptions.some((c) => c.includes('bb_unrelated.dng')),
      JSON.stringify(seenCaptions));
    const beforeNext = await page.evaluate(() => document.getElementById('runPreviewCaption').textContent);
    await page.click('#runPreviewNext');
    await page.waitForFunction((before) =>
      document.getElementById('runPreviewCaption')?.textContent !== before,
      { timeout: 10000 }, beforeNext);
    check('folder: hover preview next button advances the frame', true);
    // pointer is now over the popup: the animation must be frozen there
    await page.hover('#runPreviewPop');
    const frozenCaption = await page.evaluate(() => document.getElementById('runPreviewCaption').textContent);
    await new Promise((r) => setTimeout(r, 900)); // >4 cycles at 5 fps
    const stillCaption = await page.evaluate(() => document.getElementById('runPreviewCaption').textContent);
    check('folder: hover preview pauses while the pointer is over the larger preview',
      frozenCaption.length > 0 && frozenCaption === stillCaption,
      JSON.stringify({ frozenCaption, stillCaption }));
    // back over the small thumbnail: cycling resumes
    await page.hover('.run-row img.run-thumb');
    const resumedCaptions = await page.evaluate(async () => {
      const seen = [];
      const t0 = Date.now();
      while (Date.now() - t0 < 5000 && seen.length < 3) {
        const t = document.getElementById('runPreviewCaption')?.textContent;
        if (t && !seen.includes(t)) seen.push(t);
        await new Promise((r) => setTimeout(r, 60));
      }
      return seen;
    });
    check('folder: hover preview resumes cycling over the thumbnail',
      resumedCaptions.length >= 2, JSON.stringify(resumedCaptions));
    await page.hover('#runsSummary');
    await page.waitForFunction(() => document.getElementById('runPreviewPop').hidden, { timeout: 10000 });
    check('folder: hover preview closes when the pointer leaves', true);
    // load the first run
    await page.click('.run-row button');
    await page.waitForSelector('#inspectorPane:not([hidden])', { timeout: 120000 });
    await settle();
    const folderInsp = await page.evaluate(() => ({
      rows: document.querySelectorAll('.insp-row').length,
      actionLabel: document.getElementById('actionBtn').textContent,
      backVisible: !document.getElementById('backToRuns').hidden,
    }));
    check('folder: the run loads into the inspector with the bridged frame excluded',
      folderInsp.rows === 5 && /Merge 4 of 5 images/.test(folderInsp.actionLabel)
      && folderInsp.backVisible, JSON.stringify(folderInsp));
    await page.click('#backToRuns');
    await page.waitForSelector('#runsPane:not([hidden])', { timeout: 10000 });
    check('folder: the inspector toolbar returns to the burst list', true);
    // Folder picking via showDirectoryPicker (stubbed handle): the runs
    // pane's Choose-another-folder button walks the picked directory,
    // detects the single burst in it, and auto-loads it.
    const pickedSubset = {
      'a_ref.dng': folderFiles['a_ref.dng'],
      'b_shifted.dng': folderFiles['b_shifted.dng'],
      'bb_unrelated.dng': folderFiles['bb_unrelated.dng'],
      'c_identical.dng': folderFiles['c_identical.dng'],
      'd_subject.dng': folderFiles['d_subject.dng'],
    };
    await page.evaluate((files) => {
      const toBytes = (b64) => Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
      const entries = Object.entries(files).map(([name, b64]) => {
        const f = new File([toBytes(b64)], name, { type: 'image/x-adobe-dng' });
        return { kind: 'file', getFile: async () => f };
      });
      window.showDirectoryPicker = async () => ({
        name: 'picked-folder',
        kind: 'directory',
        values: async function* () { yield* entries; },
      });
      // the inspector load clears the log, so observe the folder line live
      window.__pickedFolderSeen = false;
      const logEl = document.getElementById('log');
      new MutationObserver(() => {
        if (logEl.textContent.includes('from picked-folder')) window.__pickedFolderSeen = true;
      }).observe(logEl, { childList: true, characterData: true, subtree: true });
    }, pickedSubset);
    await page.click('#runsChooseFolder');
    await page.waitForSelector('#inspectorPane:not([hidden])', { timeout: 120000 });
    const pickedInfo = await page.evaluate(() => ({
      seen: window.__pickedFolderSeen,
      rows: document.querySelectorAll('.insp-row').length,
    }));
    check('folder: showDirectoryPicker pick walks the directory and auto-loads its one burst',
      pickedInfo.seen && pickedInfo.rows === 5, JSON.stringify(pickedInfo));
    // Same auto-loaded single burst with "Inspect alignment first" unchecked:
    // detection loads it and the merge runs automatically after alignment
    // (previously activateRun forced the manual inspector stop for folder
    // bursts regardless of the checkbox).
    await page.click('#backToRuns');
    await page.waitForSelector('#runsPane:not([hidden])', { timeout: 10000 });
    await page.evaluate(() => {
      document.getElementById('inspectFirst').checked = false;
      window.__pickedFolderSeen = false;
    });
    await page.click('#runsChooseFolder');
    await page.waitForFunction(() => {
      const logText = document.getElementById('log').textContent;
      return document.getElementById('actionBtn')?.dataset.action === 'download'
        && logText.includes('Auto-merge: running')
        && logText.includes('Merged result added to the inspector');
    }, { timeout: 120000 });
    const autoFolderInfo = await page.evaluate(() => ({
      seen: window.__pickedFolderSeen,
      rows: document.querySelectorAll('.insp-row').length,
      actionLabel: document.getElementById('actionBtn').textContent,
      mergedActive: document.querySelector('#inspModes button[data-mode="merged"]')?.classList.contains('active'),
    }));
    check('folder: auto-loaded single burst honors unchecked Inspect alignment first (auto-merges)',
      autoFolderInfo.seen && autoFolderInfo.rows === 5
      && autoFolderInfo.actionLabel === 'Download DNG' && autoFolderInfo.mergedActive,
      JSON.stringify(autoFolderInfo));
    // A merge allocation failure must land on the visible "failed" progress
    // state (the ERROR pair alone in the log is not enough). Arm a one-shot
    // allocation failure on the session device (any label — the selected
    // algorithm by now is LK-Reloaded, whose buffers carry no common label),
    // after toggling a setting so the action button offers Re-process.
    await page.evaluate(() => {
      const sel = document.getElementById('noiseReduction');
      sel.value = sel.value === '8' ? '4' : '8';
      sel.dispatchEvent(new Event('input', { bubbles: true }));
      sel.dispatchEvent(new Event('change', { bubbles: true }));
    });
    await settle();
    await page.evaluate(async () => {
      await window.__inspector?.session?.whenCalibrationIdle?.();
      const dev = window.__inspector.session.gpu.device;
      const orig = dev.createBuffer.bind(dev);
      let armed = true;
      dev.createBuffer = (...args) => {
        if (armed) {
          armed = false;
          const e = new Error('Array buffer allocation failed');
          e.name = 'InternalError';
          throw e;
        }
        return orig(...args);
      };
    });
    await page.click('#actionBtn'); // Re-process into the armed allocation failure
    await page.waitForFunction(() => !document.getElementById('progressPane').hidden
      && document.getElementById('progressText').textContent === 'failed'
      && document.getElementById('log').textContent.includes('ERROR: Array buffer allocation failed')
      && document.getElementById('log').textContent.includes('[console.error] InternalError: Array buffer allocation failed'),
    { timeout: 120000 });
    const allocFailInfo = await page.evaluate(() => ({
      progressVisible: !document.getElementById('progressPane').hidden,
      progressText: document.getElementById('progressText').textContent,
    }));
    check('merge allocation failure goes to the failed progress state',
      allocFailInfo.progressVisible && allocFailInfo.progressText === 'failed',
      JSON.stringify(allocFailInfo));
    // The inspector (and its action button) is hidden behind the failed
    // progress pane: a Re-merge button there must offer the retry — with
    // settings tweaked while failed — instead of soft-locking the page
    // until a reload. The armed failure was one-shot, so the retry succeeds.
    const retryInfo = await page.evaluate(() => {
      const b = document.getElementById('progressRemerge');
      const r = b.getBoundingClientRect();
      return {
        text: b.textContent, hidden: b.hidden, disabled: b.disabled,
        visible: r.width > 0 && r.height > 0,
      };
    });
    check('failed merge shows a visible enabled Re-merge button on the progress pane',
      retryInfo.text === 'Re-merge' && !retryInfo.hidden && !retryInfo.disabled && retryInfo.visible,
      JSON.stringify(retryInfo));
    await page.evaluate(() => {
      const sel = document.getElementById('noiseReduction');
      sel.value = sel.value === '8' ? '4' : '8';
      sel.dispatchEvent(new Event('input', { bubbles: true }));
      sel.dispatchEvent(new Event('change', { bubbles: true }));
    });
    await page.click('#progressRemerge');
    await page.waitForFunction(() => !document.getElementById('inspectorPane').hidden
      && document.getElementById('actionBtn')?.dataset.action === 'download'
      && document.getElementById('progressRemerge').hidden,
    { timeout: 120000 });
    const remergedInfo = await page.evaluate(() => ({
      inspectorVisible: !document.getElementById('inspectorPane').hidden,
      action: document.getElementById('actionBtn')?.dataset.action,
      remergeHidden: document.getElementById('progressRemerge').hidden,
      logged: document.getElementById('log').textContent.includes('Re-merging'),
    }));
    check('Re-merge from the failed progress pane re-merges with the current settings',
      remergedInfo.inspectorVisible && remergedInfo.action === 'download'
      && remergedInfo.remergeHidden && remergedInfo.logged,
      JSON.stringify(remergedInfo));
  }

  check('no page errors during e2e run', pageErrors.length === 0,
    pageErrors.slice(0, 3).join(' | '));
} catch (err) {
  console.log('FAIL  e2e test crashed —', String(err?.stack || err).slice(0, 1200));
  if (pageErrors.length) console.log('page errors:', pageErrors.slice(0, 6).join('\n  '));
  try {
    const state = await page.evaluate(() => ({
      stats: window.__inspector?.statsText,
      info: window.__inspector?.infoText,
      diffCells: [...document.querySelectorAll('.insp-row')].map((r) => r.querySelector('.insp-diff')?.textContent),
    }));
    console.log('page state:', JSON.stringify(state, null, 1).slice(0, 800));
  } catch {}
  failures++;
} finally {
  await browser.close();
  server.close();
}
console.log(failures === 0 ? '\nE2E TEST PASSED' : `\n${failures} CHECK(S) FAILED`);
process.exit(failures === 0 ? 0 : 1);
