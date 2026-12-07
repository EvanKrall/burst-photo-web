// Interactive Safari pinch-event recorder (grouped with the Safari tests —
// see run.mjs). A WebDriver-driven Safari window refuses manual interaction,
// so a real trackpad pinch can only be captured in a NORMAL Safari window:
//
//   npm run safari:pinch-capture
//   → open http://127.0.0.1:8126/ in Safari, pinch over the target area,
//     then tell the agent you're done (Ctrl-C stops the server).
//
// The page records wheel/gesture/touch events as Safari delivers them and
// POSTs the log here; each save overwrites test/safari/pinch-log.json.
// No automation session is involved at any point.

import { createServer } from 'node:http';
import { readFile, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';

const here = fileURLToPath(new URL('.', import.meta.url));
const port = Number(process.env.RECORDER_PORT || 8126);
const logPath = join(here, 'pinch-log.json');
let saved = 0;

const server = createServer(async (req, res) => {
  try {
    const { pathname } = new URL(req.url, 'http://x');
    if (req.method === 'GET' && pathname === '/') {
      const html = await readFile(join(here, 'recorder.html'));
      res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' });
      res.end(html);
    } else if (req.method === 'POST' && pathname === '/log') {
      let body = '';
      for await (const chunk of req) body += chunk;
      await writeFile(logPath, body);
      try {
        const parsed = JSON.parse(body);
        saved = parsed.events?.length ?? 0;
      } catch { /* keep the raw body */ }
      console.log(`saved ${saved} event(s) -> test/safari/pinch-log.json`);
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end('{"ok":true}');
    } else if (req.method === 'GET' && pathname === '/health') {
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify({ ok: true, saved }));
    } else {
      res.writeHead(404);
      res.end();
    }
  } catch (err) {
    res.writeHead(500, { 'Content-Type': 'text/plain' });
    res.end(String(err));
  }
});

server.listen(port, '127.0.0.1', () => {
  console.log(`pinch recorder ready: open http://127.0.0.1:${port}/ in Safari and pinch over the target area`);
  console.log('Ctrl-C to stop (the log is saved on every event batch).');
});
