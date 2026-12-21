// Shared Puppeteer launch for the browser tests and tools.
//
// Default is headless: no window, so headed Chrome never steals macOS focus.
// Current Chrome's new headless mode exposes WebGPU on a real GPU adapter
// (verified on macOS Chrome 158: navigator.gpu + Apple Metal-3 adapter).
// Set CHROME_HEADFUL=1 to run headed/foreground instead, e.g. to eyeball
// the UI while debugging:
//   CHROME_HEADFUL=1 node test/smoke.browser.mjs
// CHROME_BIN overrides the Chrome executable (default: system Chrome on macOS).

import puppeteer from 'puppeteer-core';
import { mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

const chromePath = process.env.CHROME_BIN ||
  '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';

export const headful = /^(1|true|yes)$/i.test(process.env.CHROME_HEADFUL || '');

// windowSize is [width, height] for --window-size (the headed window size;
// headless ignores it for layout, Puppeteer's default viewport applies in
// both modes, matching the previous headed behaviour).
export async function launchTestBrowser({ windowSize = [900, 700], protocolTimeout, args = [] } = {}) {
  const [width, height] = windowSize;
  const browser = await puppeteer.launch({
    executablePath: chromePath,
    headless: !headful,
    ...(protocolTimeout ? { protocolTimeout } : {}),
    args: [`--window-size=${width},${height}`, '--enable-unsafe-webgpu', ...args],
  });
  // Route downloads (state JSON, DNGs) into a throwaway temp dir instead of
  // the user's ~/Downloads. Tests that wait on download completion set
  // their own behavior/dir afterwards (that overrides this).
  try {
    const downloadDir = mkdtempSync(join(tmpdir(), 'bpw-test-download-'));
    const cdp = await browser.target().createCDPSession();
    await cdp.send('Browser.setDownloadBehavior', { behavior: 'allow', downloadPath: downloadDir, eventsEnabled: true });
  } catch { /* older Chrome: downloads fall back to the default directory */ }
  return browser;
}
