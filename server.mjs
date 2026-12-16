// Minimal zero-dependency static file server for the PoC.
// Usage: node server.mjs [port]          (default 8080, serves repo root)
//        ROOT=dist node server.mjs 8080  (serve the built dist/ output)
// WebGPU only runs in secure contexts: localhost over HTTP is exempt, but a
// LAN address is not. If .tls/key.pem + .tls/cert.pem exist next to this
// file, the same content is ALSO served over HTTPS (default port 8443,
// TLS_PORT overrides) — generate a self-signed cert for your LAN IP with:
//   mkdir .tls && openssl req -x509 -newkey rsa:2048 -nodes \
//     -keyout .tls/key.pem -out .tls/cert.pem -days 3650 -subj /CN=localhost \
//     -addext subjectAltName=IP:<LAN-IP>,DNS:localhost,IP:127.0.0.1
// (browsers warn about the self-signed cert; proceed past the warning and
// the page counts as a secure context, so WebGPU works.)
import { createServer } from 'node:http';
import { createServer as createHttpsServer } from 'node:https';
import { networkInterfaces } from 'node:os';
import { existsSync, readFileSync } from 'node:fs';
import { readFile } from 'node:fs/promises';
import { extname, join, normalize, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = process.env.ROOT
  ? resolve(process.env.ROOT)
  : fileURLToPath(new URL('.', import.meta.url));
const port = Number(process.argv[2]) || 8080;

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.md': 'text/markdown; charset=utf-8',
  '.txt': 'text/plain; charset=utf-8',
  '.wasm': 'application/wasm',
  '.png': 'image/png',
  '.avif': 'image/avif',
  '.webp': 'image/webp',
  '.jpg': 'image/jpeg',
  '.json': 'application/json',
  '.tif': 'image/tiff',
  '.tiff': 'image/tiff',
  '.dng': 'image/x-adobe-dng',
};

const handler = async (req, res) => {
  try {
    let urlPath = decodeURIComponent(new URL(req.url, 'http://x').pathname);
    if (urlPath.endsWith('/')) urlPath += 'index.html';
    const filePath = normalize(join(root, urlPath));
    if (!filePath.startsWith(root)) throw new Error('path traversal');
    const data = await readFile(filePath);
    res.writeHead(200, { 'Content-Type': MIME[extname(filePath)] || 'application/octet-stream' });
    res.end(data);
  } catch {
    res.writeHead(404);
    res.end('not found');
  }
};

const lanIps = () => Object.values(networkInterfaces()).flat()
  .filter((n) => n && !n.internal && n.family === 'IPv4')
  .map((n) => n.address);

createServer(handler).listen(port, '0.0.0.0', () => {
  console.log(`burst-photo-web running at http://localhost:${port}`);
  for (const ip of lanIps()) console.log(`  on your local network: http://${ip}:${port}`);
});

// HTTPS twin (same content) when a local cert pair is present — required for
// WebGPU on LAN addresses, which are not secure contexts over HTTP.
const tlsDir = join(root, '.tls');
const tlsKey = join(tlsDir, 'key.pem');
const tlsCert = join(tlsDir, 'cert.pem');
if (existsSync(tlsKey) && existsSync(tlsCert)) {
  const tlsPort = Number(process.env.TLS_PORT) || 8443;
  const httpsServer = createHttpsServer({ key: readFileSync(tlsKey), cert: readFileSync(tlsCert) }, handler);
  httpsServer.on('error', (err) => {
    console.log(`  HTTPS on ${tlsPort} disabled (${err.code ?? err.message}) — HTTP keeps serving`);
  });
  httpsServer.listen(tlsPort, '0.0.0.0', () => {
      console.log(`  HTTPS (WebGPU on LAN devices): https://localhost:${tlsPort}`);
      for (const ip of lanIps()) console.log(`    https://${ip}:${tlsPort}`);
    });
} else {
  console.log('  (no .tls/key.pem — HTTPS/WebGPU-on-LAN disabled; see the header comment in server.mjs)');
}
