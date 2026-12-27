// Verification for this fixture: drives the real
// Load State flow (intro button -> JSON picker -> RAW picker, shuffled),
// checks the restored artificial field + settings, merges SR 2x, checks the
// Weights diagnostic stripe, then disables the Jacobian and re-merges.
import { createServer } from 'node:http';
import { readFile } from 'node:fs/promises';
import { extname, join, normalize } from 'node:path';
import { fileURLToPath } from 'node:url';
import { launchTestBrowser } from '../../../test/browser.mjs';

const root = fileURLToPath(new URL('../../..', import.meta.url));
const fixtureDir = join(root, 'test/fixtures/jacobian-stretch');
const port = 8137;
const MIME = { '.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8', '.mjs': 'text/javascript; charset=utf-8', '.wasm': 'application/wasm', '.json': 'application/json; charset=utf-8' };
const server = createServer(async (req, res) => {
  try {
    let p = decodeURIComponent(new URL(req.url, 'http://x').pathname);
    if (p === '/') p = '/index.html';
    const file = normalize(join(root, p));
    if (!file.startsWith(root)) throw new Error('traversal');
    const data = await readFile(file);
    res.writeHead(200, { 'Content-Type': MIME[extname(file)] || 'application/octet-stream' });
    res.end(data);
  } catch { res.writeHead(404); res.end(); }
}).listen(port);
await new Promise((r) => server.on('listening', r));

let failures = 0;
const check = (label, ok, detail = '') => { console.log(`${ok ? 'PASS' : 'FAIL'}  ${label}${detail ? ` — ${detail}` : ''}`); if (!ok) failures++; };

const browser = await launchTestBrowser({ windowSize: [1280, 900] });
try {
  const page = await browser.newPage();
  page.on('pageerror', (e) => console.log('  [pageerror]', String(e).slice(0, 300)));
  await page.goto(`http://localhost:${port}/`, { waitUntil: 'load' });
  await page.evaluate(() => { delete window.showOpenFilePicker; delete window.showDirectoryPicker; });
  const jsonChooserP = page.waitForFileChooser({ timeout: 30000 }).catch(() => null);
  await page.click('#statePick');
  const jsonChooser = await jsonChooserP;
  const framesChooserP = page.waitForFileChooser({ timeout: 30000 }).catch(() => null);
  if (jsonChooser) await jsonChooser.accept([join(fixtureDir, 'jacobian-stretch-state.json')]);
  else { const el = await page.$('#stateFileInput'); await el.uploadFile(join(fixtureDir, 'jacobian-stretch-state.json')); }
  const jsonOk = await page.waitForFunction(
    () => (document.getElementById('log')?.textContent ?? '').includes('State file loaded'),
    { timeout: 15000 }).then(() => true).catch(() => false);
  const chooser = await framesChooserP;
  const shuffled = [join(fixtureDir, 'jacobian_comp.dng'), join(fixtureDir, 'jacobian_ref.dng')];
  if (chooser) await chooser.accept(shuffled);
  else { const el = await page.$('#stateFramesInput'); await el.uploadFile(...shuffled); }
  await page.waitForSelector('#inspectorPane:not([hidden])', { timeout: 120000 });
  await page.waitForFunction(() => window.__inspector?.session?.calibrated === true, { timeout: 120000 });
  await page.waitForFunction(() =>
    (document.getElementById('log')?.textContent ?? '').includes('Load state: restored'),
    { timeout: 30000 }).catch(() => null);
  // settle renders
  await page.evaluate(() => new Promise((resolve) => {
    let sawBusy = false; const t0 = performance.now();
    const iv = setInterval(() => {
      const i = window.__inspector; const s = document.getElementById('inspSpinner');
      const busy = !!(i?.renderBusy || i?.renderQueue?.length || (s && !s.hidden));
      if (busy) sawBusy = true;
      if (!busy && (sawBusy || performance.now() - t0 > 100)) { clearInterval(iv); resolve(); }
    }, 10);
    setTimeout(() => { clearInterval(iv); resolve(); }, 30000);
  }));

  const insp = await page.evaluate(() => {
    const s = window.__inspector.session;
    const comp = s.frameList.find((f) => !f.isRef);
    const dx = [], dy = [];
    for (let t = 0; t < comp.texels.length / 2; t++) { dx.push(comp.texels[2 * t]); dy.push(comp.texels[2 * t + 1]); }
    return {
      tileW: s.tileInfo.w, tileH: s.tileInfo.h,
      algo: document.getElementById('mergeAlgorithm').value,
      tileSize: document.getElementById('tileSize').value,
      search: document.getElementById('searchDistance').value,
      jacChecked: document.getElementById('srDisableJacobian').checked,
      dxByRow: [0, 1, 2, 3, 4].map((r) => dx.slice(r * s.tileInfo.w, (r + 1) * s.tileInfo.w)),
      dyByCol: [0, 1, 2, 3, 4].map((c) => [0, 1, 2, 3, 4].map((r) => dy[r * s.tileInfo.w + c])),
      actionLabel: document.getElementById('actionBtn').textContent,
    };
  });
  console.log('inspector:', JSON.stringify(insp));
  check('load state: settings restored (sr2, tile32, search128, jacobian on)',
    jsonOk && insp.algo === 'sr2' && insp.tileSize === '32' && insp.search === '128' && insp.jacChecked === false);
  check('load state: 5x5 grid with diagonal field dx=[0,0,-15,-15,-15] by column, dy=[0,0,-15,-15,-15] by row',
    insp.tileW === 5 && insp.tileH === 5
      && insp.dxByRow.every((row) => row.join(',') === '0,0,-15,-15,-15')
      && insp.dyByCol.every((col) => col.join(',') === '0,0,-15,-15,-15'), JSON.stringify({ dxByRow: insp.dxByRow, dyByCol: insp.dyByCol }));
  check('pre-merge button reads "Merge 2 of 2 images"', insp.actionLabel === 'Merge 2 of 2 images', insp.actionLabel);

  // developed photo views must be neutral middle grey (not magenta: the
  // fixture's WB is neutral [1,1,1,1]): ref 625 raw -> ~128, comp 600 -> ~123
  const displayGrey = await page.evaluate(async () => {
    const chanMeans = (bmp) => {
      const m = [0, 0, 0]; let n = 0;
      for (let i = 0; i < bmp.rgba.length; i += 4) { m[0] += bmp.rgba[i]; m[1] += bmp.rgba[i + 1]; m[2] += bmp.rgba[i + 2]; n++; }
      return m.map((v) => +(v / n).toFixed(1));
    };
    const out = {};
    for (const mode of ['original', 'warped', 'reference']) {
      const r = await window.__inspector.session.renderFrame(1, { mode, outWidth: 64, outHeight: 64 });
      out[mode] = chanMeans(r.bitmap);
    }
    return out;
  });
  console.log('display grey:', JSON.stringify(displayGrey));
  check('Original/Warped/Reference tabs are neutral middle grey (~128, channels within 5)',
    ['original', 'warped', 'reference'].every((mode) => {
      const c = displayGrey[mode];
      return c.every((v) => v >= 110 && v <= 145) && Math.max(...c) - Math.min(...c) <= 5;
    }),
    JSON.stringify(displayGrey));

  const mergeAndWeights = async (label) => {
    await page.click('#actionBtn');
    await page.waitForFunction(() => document.getElementById('actionBtn')?.textContent === 'Download DNG', { timeout: 120000 });
    return page.evaluate(() => {
      const m = window.__inspector.mergedResult;
      let mn = Infinity, mx = -Infinity, zeros = 0, firstZero = null, zerosInterior = 0;
      for (let i = 0; i < m.pixels.length; i++) {
        const v = m.pixels[i];
        if (v < mn) mn = v; if (v > mx) mx = v;
        if (v === 0) {
          zeros++;
          const px = Math.floor((i / 3) % m.width), py = Math.floor(i / 3 / m.width);
          if (!firstZero) firstZero = [px, py, i % 3];
          if (px >= 4 && px < m.width - 4 && py >= 4 && py < m.height - 4) zerosInterior++;
        }
      }
      const W = m.width;
      const den = m.srDiagnostics.frames[1].den; // comparison frame weights (vec4, D=1 at this size)
      // box means over output-pixel regions (2x zoom: the stretched column
      // interval is x≈95..159, stretched row interval y≈95..159)
      const boxMean = (x0, x1, y0, y1) => {
        let s = 0, n = 0;
        for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) { s += den[(y * W + x) * 4]; n++; }
        return s / n;
      };
      // interior range: ref=625, comp=600, so merged values lie between them
      // (closer to 625 where the stretched comp tile is downweighted)
      let iMn = Infinity, iMx = -Infinity;
      for (let y = 8; y < m.height - 8; y++) for (let x = 8; x < m.width - 8; x++) {
        for (let c = 0; c < 3; c++) {
          const v = m.pixels[(y * m.width + x) * 3 + c];
          if (v < iMn) iMn = v; if (v > iMx) iMx = v;
        }
      }
      return {
        w: m.width, h: m.height, mn, mx, zeros, firstZero, zerosInterior, iMn, iMx,
        denNormal: boxMean(20, 80, 20, 80),
        denStretchX: boxMean(105, 150, 20, 80),
        denStretchY: boxMean(20, 80, 105, 150),
        denDiagonal: boxMean(105, 150, 105, 150),
        denRight: boxMean(240, 300, 240, 300),
        areaMin: m.srDiagnostics.areaMin, areaMax: m.srDiagnostics.areaMax,
      };
    });
  };
  const on = await mergeAndWeights('on');
  console.log('merge (jacobian ON):', JSON.stringify(on));
  check('SR2x merge output in [600,625] in interior (320x320; zeros only in border)',
    on.w === 320 && on.h === 320 && on.iMn >= 600 && on.iMx <= 625 && on.zerosInterior === 0, JSON.stringify(on));
  check('weights cross: x/y arms ~0.0625x normal, diagonal corner lower (clamped 0.05)',
    on.denStretchX < on.denNormal * 0.15 && on.denStretchX > on.denNormal * 0.03
      && on.denStretchY < on.denNormal * 0.15 && on.denStretchY > on.denNormal * 0.03
      && on.denDiagonal < on.denStretchX * 0.92 && on.denDiagonal > on.denNormal * 0.03
      && on.denRight > on.denNormal * 0.8,
    `normal=${on.denNormal.toFixed(4)} xArm=${on.denStretchX.toFixed(4)} yArm=${on.denStretchY.toFixed(4)} diag=${on.denDiagonal.toFixed(4)} right=${on.denRight.toFixed(4)}`);
  check('diag bounds recorded (0.05, 1)', on.areaMin === 0.05 && on.areaMax === 1);

  // toggle Jacobian off -> button must flip, re-merge, stripe gone
  const flip = await page.evaluate(() => {
    const el = document.getElementById('srDisableJacobian');
    const btn = document.getElementById('actionBtn');
    const before = btn.textContent;
    el.checked = true; el.dispatchEvent(new Event('change', { bubbles: true }));
    return { before, after: btn.textContent };
  });
  check('toggle flips button to Re-process burst', flip.before === 'Download DNG' && flip.after === 'Re-process burst', JSON.stringify(flip));
  const off = await mergeAndWeights('off');
  console.log('merge (jacobian OFF):', JSON.stringify(off));
  check('weights flat with correction disabled (all ratios ~1)',
    [off.denStretchX, off.denStretchY, off.denDiagonal, off.denRight].every((v) => v > off.denNormal * 0.8 && v < off.denNormal * 1.25),
    `normal=${off.denNormal.toFixed(4)} xArm=${off.denStretchX.toFixed(4)} yArm=${off.denStretchY.toFixed(4)} diag=${off.denDiagonal.toFixed(4)}`);
  check('diag bounds pinned (1, 1)', off.areaMin === 1 && off.areaMax === 1);
} finally {
  await browser.close();
  server.close();
}
console.log(failures ? `${failures} CHECK(S) FAILED` : 'FIXTURE VERIFICATION PASSED');
process.exit(failures ? 1 : 0);
