// Encode one band of tiles for encodeJxlTilesParallel (src/jxl.js). Loaded
// either as a browser module worker or as a Node worker_threads worker — the
// orchestration in jxl.js picks whichever is available, so the same file runs
// under `npm test`.
//
// Input:  { tiles: [{ pixels (interleaved u16 samples), width, height }, …],
//           components, lossless, distance, effort }
// Output: { tiles: [bytes, …] } — one bare JXL codestream per input tile, in
//         the same order, transferred back to the main thread. Errors are
//         left uncaught so the orchestration's worker-'error' fallback kicks
//         in (sequential in-thread encoding).

import { encodeJxlTile } from './jxl.js';

async function encode(msg) {
  const tiles = [];
  for (const tile of msg.tiles) {
    tiles.push(await encodeJxlTile(tile.pixels, {
      width: tile.width,
      height: tile.height,
      components: msg.components,
      lossless: msg.lossless,
      distance: msg.distance,
      effort: msg.effort,
    }));
  }
  return tiles;
}

if (typeof self !== 'undefined' && typeof self.postMessage === 'function') {
  self.onmessage = async (e) => {
    try {
      const tiles = await encode(e.data);
      self.postMessage({ tiles }, tiles.map((b) => b.buffer));
    } catch (err) {
      // runtime failures (encoder module/wasm unavailable) must reach the
      // orchestrator as a reply, or Promise.all would hang instead of
      // falling back to in-thread encoding
      self.postMessage({ error: err?.message ?? String(err) });
    }
  };
} else {
  const { parentPort } = await import('node:worker_threads');
  parentPort.on('message', async (msg) => {
    try {
      const tiles = await encode(msg);
      parentPort.postMessage({ tiles }, tiles.map((b) => b.buffer));
    } catch (err) {
      parentPort.postMessage({ error: err?.message ?? String(err) });
    }
  });
}
