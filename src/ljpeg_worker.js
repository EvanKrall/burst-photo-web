// Entropy-encode one band of restart intervals for encodeLosslessJPEGParallel
// (src/ljpeg.js). Loaded either as a browser module worker or as a Node
// worker_threads worker — the orchestration in ljpeg.js picks whichever is
// available, so the same file runs under `npm test`.
//
// Input:  { pixels (band rows), width, components, precision, predictor,
//           restartRows, startInterval, endInterval, totalIntervals,
//           codes, lengths, sizeHint }
// Output: { bytes } — the band's entropy-coded bytes, including the RST
//         markers between its intervals (but not after the image's last one),
//         so the main thread can concatenate bands directly.

import { encodeEntropyBand } from './ljpeg.js';

function encode(msg) {
  const bw = encodeEntropyBand(msg.pixels, {
    width: msg.width,
    components: msg.components,
    precision: msg.precision,
    predictor: msg.predictor,
    restartRows: msg.restartRows,
    startInterval: msg.startInterval,
    endInterval: msg.endInterval,
    totalIntervals: msg.totalIntervals,
    codes: msg.codes,
    lengths: msg.lengths,
    sizeHint: msg.sizeHint,
  });
  // hand back an exact-size buffer (the writer over-allocates its hint)
  return bw.buf.slice(0, bw.len);
}

if (typeof self !== 'undefined' && typeof self.postMessage === 'function') {
  self.onmessage = (e) => {
    const bytes = encode(e.data);
    self.postMessage({ bytes }, [bytes.buffer]);
  };
} else {
  const { parentPort } = await import('node:worker_threads');
  parentPort.on('message', (msg) => {
    const bytes = encode(msg);
    parentPort.postMessage({ bytes }, [bytes.buffer]);
  });
}
