// Lossless JPEG (ISO/IEC 14495-1 / ITU-T T.87, SOF3) encoder for DNG raw data.
//
// DNG supports exactly this flavor of JPEG as raw compression (Compression tag
// 259 = 7): an interleaved stream with a lossless frame header (SOF3),
// Huffman-coded prediction residuals (predictors 1..7 per T.87) and point
// transform 0. Adobe DNG Converter, phone DNGs (Google HDR+ linear raw) and
// the Burst Photo desktop app all ship raw data this way, and the flashraw
// decoder this app uses for previews supports it — so compressed linear DNGs
// round-trip through the same develop chain as uncompressed ones.
//
// Stream layout produced here: SOI, SOF3 (P ≤ 16, HiVi = 1×1, one component
// per sample plane of the interleaved input), one optimized DHT (class 0)
// per component, DRI + SOS (interleaved, one pixel per MCU, restart intervals
// every few rows), entropy data with FF → FF 00 byte stuffing and RSTn
// markers between intervals, EOI. Huffman tables are rebuilt per image from
// measured residual histograms (Annex K.2 optimal codes, 16-bit length
// limit); the predictor is chosen per image by cost-estimating all seven
// predictors on a sampled band of rows ('auto').
//
// Encoding is synchronous on a plain Uint16Array of interleaved samples
// (`components` per pixel) and returns the complete JPEG byte stream.
//
// Restart intervals are always emitted (the option only tunes their size):
// flashraw's restart-free parallel decoder stalls on large streams, and both
// Adobe DNG Converter and Canon CR2 raw always use restart markers too.
//
// References: ITU-T T.81 §H.1.2.1/H.1.2.2 (predictors, first-line rules and
// restart-interval reset), §B.2.4 (DRI/RST); JPEG Annex K.2 (optimal Huffman
// procedure); the Adobe DNG SDK dng_lossless_decoder (the de-facto DNG
// reference decoder, which this stream layout is verified against — see
// test/ljpeg.mjs).

// T.81 Table H.1 / §H.1.2.1 prediction functions. Ra = left neighbor, Rb =
// above, Rc = upper-left. The cascade implements the availability rules
// (§H.1.2.1): the very first sample of a scan or restart interval predicts
// with 2^(P−1); the first line of the scan and of each restart interval uses
// Ra for the remaining samples; every other line starts with Rb at x = 0.
// Predictions are computed at full integer precision WITHOUT masking — §H.1.2.2
// codes the difference modulo 2^P instead (see scanPass) — and the /2s are
// arithmetic shifts per the Table H.1 footnote. Encoder/decoder only have to
// agree on this table (verified per predictor by test/ljpeg.mjs).
function predict(predictor, hasLeft, hasUp, Ra, Rb, Rc, base) {
  if (hasLeft) {
    if (hasUp) {
      switch (predictor) {
        case 1: return Ra;
        case 2: return Rb;
        case 3: return Rc;
        case 4: return Ra + Rb - Rc;
        case 5: return Ra + ((Rb - Rc) >> 1);
        case 6: return Rb + ((Ra - Rc) >> 1);
        default: return (Ra + Rb) >> 1; // 7
      }
    }
    return Ra; // first line of the scan / restart interval: only Ra exists
  }
  if (hasUp) return Rb; // first column: only Rb exists
  return base;          // first sample of the scan / restart interval
}

// Walks the interleaved samples in scan order (per pixel: component 0, 1, 2)
// over the row range [y0, y1), computing the prediction residual per sample
// and handing it to sink.diff(). The histogram pass and the encode pass both
// call this once per restart interval, so each call starts with a fresh
// history (up rows zeroed, no left context) — exactly the T.81 §H.1.2.1
// restart rule: the first line of each restart interval is coded
// like the first line of the scan (this is also how the Adobe DNG SDK's
// dng_lossless_decoder decodes). `up` doubles as the current-row history
// (each sample overwrites its slot), so it is exactly the previous row when
// the next row starts. Residuals are reduced modulo 2^P into signed range
// (§H.1.2.2 "modulo difference"), which keeps them in [−2^(P−1), 2^(P−1)−1].
// Reusable per-scan row history. It never needs clearing between restart
// intervals or between passes: the first row of an interval only ever reads
// `left` (written in the same row), and every later row reads slots that the
// previous row has already overwritten. Sharing one instance across the
// histogram and encode passes removes ~width×components×4 bytes of allocation
// per restart interval (~250 MB of churn for a 104 Mpx linear DNG).
function makeScanHistory(width, components) {
  const up = [];
  for (let c = 0; c < components; c++) up.push(new Int32Array(width));
  return { up, left: new Int32Array(components) };
}

// Predictor 1 (Ra, i.e. left) fast path. This is the predictor DNG raw always
// uses, so the generic 7-way predictor dispatch can be specialized: within a
// restart interval every sample but the first column predicts from `left`,
// and the first column predicts from `base` on the first row / `up[0]` after.
// Predictor 1 never reads the row above beyond the first column, so the
// steady-state loop skips the per-sample `up[x]` stores entirely (the generic
// path still fills the full history row it needs).
function scanPass1(pixels, width, components, precision, y0, y1, sink, hist) {
  const base = 1 << (precision - 1);
  const mask = (1 << precision) - 1;
  const up = hist.up;
  const left = hist.left;
  if (y0 >= y1) return;

  // first row of the interval: no row above
  let row = y0 * width * components;
  for (let c = 0; c < components; c++) {
    const s = pixels[row + c];
    const md = (s - base) & mask;
    sink.diff(c, md >= base ? md - mask - 1 : md);
    left[c] = s;
    up[c][0] = s;
  }
  for (let x = 1; x < width; x++) {
    const px = row + x * components;
    for (let c = 0; c < components; c++) {
      const s = pixels[px + c];
      const md = (s - left[c]) & mask;
      sink.diff(c, md >= base ? md - mask - 1 : md);
      left[c] = s;
    }
  }

  for (let y = y0 + 1; y < y1; y++) {
    row = y * width * components;
    // first column predicts from the row above
    for (let c = 0; c < components; c++) {
      const s = pixels[row + c];
      const u = up[c];
      const md = (s - u[0]) & mask;
      sink.diff(c, md >= base ? md - mask - 1 : md);
      left[c] = s;
      u[0] = s;
    }
    for (let x = 1; x < width; x++) {
      const px = row + x * components;
      for (let c = 0; c < components; c++) {
        const s = pixels[px + c];
        const md = (s - left[c]) & mask;
        sink.diff(c, md >= base ? md - mask - 1 : md);
        left[c] = s;
      }
    }
  }
}

// Generic path for predictors 2..7.
function scanPass(pixels, width, components, predictor, precision, y0, y1, sink, hist) {
  if (predictor === 1) return scanPass1(pixels, width, components, precision, y0, y1, sink, hist);
  const base = 1 << (precision - 1);
  const mask = (1 << precision) - 1;
  const half = base;
  const up = hist.up;
  const left = hist.left;
  for (let y = y0; y < y1; y++) {
    const row = y * width * components;
    for (let x = 0; x < width; x++) {
      const px = row + x * components;
      const hasLeft = x > 0;
      const hasUp = y > y0;
      for (let c = 0; c < components; c++) {
        const s = pixels[px + c];
        const u = up[c];
        const modDiff = (s - predict(predictor, hasLeft, hasUp, left[c], u[x], u[x - 1], base)) & mask;
        sink.diff(c, modDiff >= half ? modDiff - mask - 1 : modDiff);
        left[c] = s;
        u[x] = s;
      }
    }
  }
}

// Residual histograms, one 17-category counter set per component (magnitude
// categories 0..16 cover the full ±(2^16 − 1) residual range of 16-bit data).
class HistSink {
  constructor(components) {
    this.freqs = [];
    for (let c = 0; c < components; c++) this.freqs.push(new Uint32Array(17));
  }
  diff(c, d) {
    if (d === 0) { this.freqs[c][0]++; return; }
    const sss = 32 - Math.clz32(d < 0 ? -d : d);
    this.freqs[c][sss]++;
  }
}

// Entropy encoder: maps residuals to Huffman codes + modifier bits (T.81
// Table H.2 mapping: positive residual d emits d's low sss bits, negative
// emits (~d) low sss bits, sss = bit length of |d|). Residuals arrive in
// signed mod-2^P range, so the only sss == 16 case is d = −2^15, which every
// 16-bit lossless decoder decodes from the symbol alone — no modifier bits.
// Tables are flattened to per-component typed arrays (c*17 + sss) so the hot
// path has no object/array-of-arrays indirection, and the symbol code and its
// modifier bits go out in a single put2().
class EncodeSink {
  constructor(codes, lengths, bw) {
    this.codes = codes;
    this.lengths = lengths;
    this.bw = bw;
  }
  diff(c, d) {
    const base = c * 17;
    const codes = this.codes;
    const lengths = this.lengths;
    const bw = this.bw;
    if (d === 0) {
      bw.put(codes[base], lengths[base]);
      return;
    }
    const a = d < 0 ? -d : d;
    const sss = 32 - Math.clz32(a);
    if (d > 0 || sss < 16) {
      const mask = (1 << sss) - 1;
      bw.put2(codes[base + sss], lengths[base + sss], d > 0 ? (a & mask) : (~a & mask), sss);
    } else {
      bw.put(codes[base + sss], lengths[base + sss]);
    }
  }
}

// Bit writer with FF → FF 00 stuffing. put() takes at most 16 bits; pending
// bits are drained below 8 after every call, so the accumulator never holds
// more than 23 bits and fits a 32-bit int.
class BitWriter {
  constructor(sizeHint) {
    this.buf = new Uint8Array(sizeHint);
    this.len = 0;
    this.acc = 0;
    this.n = 0;
  }
  _ensure(extra) {
    if (this.len + extra <= this.buf.length) return;
    let cap = this.buf.length * 2;
    while (cap < this.len + extra) cap *= 2;
    const bigger = new Uint8Array(cap);
    bigger.set(this.buf.subarray(0, this.len));
    this.buf = bigger;
  }
  put(code, nBits) {
    this.acc = ((this.acc << nBits) | code) >>> 0;
    this.n += nBits;
    if (this.n >= 8) this._drain();
  }
  // Two consecutive code fragments (a Huffman symbol followed by its modifier
  // bits) without an intermediate capacity check. Fragments are merged into a
  // single accumulator update whenever the pending bits plus both fragments
  // fit in 31 bits — always true here, since _drain leaves < 8 pending and
  // Huffman + modifier lengths top out at 16 + 15. The general fallback keeps
  // this correct for any caller.
  put2(c1, n1, c2, n2) {
    const total = n1 + n2;
    if (this.n + total <= 31) {
      this.acc = ((this.acc << total) | (c1 << n2) | c2) >>> 0;
      this.n += total;
      if (this.n >= 8) this._drain();
    } else {
      this.put(c1, n1);
      this.put(c2, n2);
    }
  }
  _drain() {
    this._ensure(8);
    const buf = this.buf;
    let p = this.len;
    while (this.n >= 8) {
      this.n -= 8;
      const b = (this.acc >>> this.n) & 0xff;
      buf[p++] = b;
      if (b === 0xff) buf[p++] = 0; // entropy-segment byte stuffing
    }
    this.len = p;
  }
  flush() { // pad the final partial byte with 1-bits (T.81 B.1.1.5)
    if (this.n > 0) this.put((1 << (8 - this.n)) - 1, 8 - this.n);
  }
  marker(b1, b2) { // byte-aligned marker (call flush() first; 0xFF is NOT stuffed here)
    this._ensure(2);
    this.buf[this.len++] = b1;
    this.buf[this.len++] = b2;
  }
}

// Annex K.2-style optimal Huffman code generation for symbols 0..16 (the
// magnitude categories). Builds an explicit merge tree over the residual
// frequencies (plus a reserved pseudo-symbol so a single-category histogram
// still yields a well-formed two-leaf tree — mirroring libjpeg's freq[256] = 1
// trick), reads off the leaf depths, applies the standard code-length
// limiting adjustment (Annex K.3 — provably preserves the Kraft sum) when the
// tree is deeper than the 16-level DHT limit, then assigns canonical codes
// ordered by (length, symbol value). Verified against an independent decoder
// including a Kraft-sum check by test/ljpeg.mjs.
function buildHuffmanTable(freqs) {
  const NSYM = 17; // real symbols 0..16
  const maxNodes = 2 * NSYM; // leaves + internal nodes, plus the pseudo leaf
  const weight = new Float64Array(maxNodes);
  const parent = new Int32Array(maxNodes).fill(-1);

  const leaves = [];
  for (let s = 0; s < NSYM; s++) {
    weight[s] = freqs[s];
    if (freqs[s] > 0) leaves.push(s);
  }
  weight[NSYM] = 1; // reserved pseudo-symbol, always a leaf
  leaves.push(NSYM);

  let nodeCount = NSYM + 1;
  const active = [...leaves];
  while (active.length > 1) {
    let ai = 0;
    for (let k = 1; k < active.length; k++) if (weight[active[k]] < weight[active[ai]]) ai = k;
    const a = active[ai];
    active.splice(ai, 1);
    let bi = 0;
    for (let k = 1; k < active.length; k++) if (weight[active[k]] < weight[active[bi]]) bi = k;
    const b = active[bi];
    active.splice(bi, 1);
    const n = nodeCount++;
    weight[n] = weight[a] + weight[b];
    parent[a] = n;
    parent[b] = n;
    active.push(n);
  }

  // leaf depths from the tree
  const depth = new Int32Array(maxNodes);
  const counts = new Uint32Array(18); // leaves per depth, 1..17
  for (const s of leaves) {
    let d = 0;
    for (let n = s; parent[n] >= 0; n = parent[n]) d++;
    depth[s] = d;
    counts[d]++;
  }

  // limit code lengths to 16 (DHT counts are per-length bytes): pull the two
  // deepest leaves up under the nearest shallower leaf, preserving Kraft = 1
  for (let l = 17; l > 16; l--) {
    while (counts[l] > 0) {
      let j = l - 2;
      while (j > 0 && counts[j] === 0) j--;
      if (j === 0 && counts[j] === 0) throw new Error('ljpeg: Huffman limiting failed (Kraft invariant broken)');
      counts[l] -= 2;
      counts[l - 1] += 1;
      counts[j + 1] += 2;
      counts[j] -= 1;
    }
  }

  // reassign lengths: least frequent symbols take the longest codes
  const lengthsList = [];
  for (let l = 16; l >= 1; l--) for (let k = 0; k < counts[l]; k++) lengthsList.push(l);
  const byWeight = [...leaves].sort((x, y) => weight[x] - weight[y] || x - y);
  const lengths = new Map();
  byWeight.forEach((s, i) => lengths.set(s, lengthsList[i]));

  // collect real symbols per length (ascending), canonical codes
  const countsOut = new Uint8Array(16);
  const symbols = [];
  for (let l = 1; l <= 16; l++) {
    for (let s = 0; s < NSYM; s++) {
      if (lengths.get(s) === l) { countsOut[l - 1]++; symbols.push(s); }
    }
  }
  const codes = new Uint16Array(NSYM);
  const lengthsOut = new Uint8Array(NSYM);
  let code = 0, si = 0;
  for (let l = 1; l <= 16; l++) {
    for (let k = 0; k < countsOut[l - 1]; k++) {
      const s = symbols[si++];
      codes[s] = code++;
      lengthsOut[s] = l;
    }
    code <<= 1;
  }
  return { counts: countsOut, symbols, codes, lengths: lengthsOut };
}

// Estimate the entropy-coded size of each predictor on a contiguous band of
// rows and return the cheapest one. Cost = Σ freq[s] · (codeLen[s] + s) with
// the optimal table for the band's histogram — a good proxy for the full
// image, since prediction statistics vary slowly with the row index.
function pickPredictor(pixels, width, height, components, precision) {
  if (height < 2 || width < 2) return 1;
  const band = Math.min(64, height - 1);
  const y0 = Math.max(1, Math.min(height - band, height >> 2));
  const y1 = Math.min(height, y0 + band);
  const costs = [];
  const hist = makeScanHistory(width, components);
  for (let p = 1; p <= 7; p++) {
    const sink = new HistSink(components);
    scanPass(pixels, width, components, p, precision, y0, y1, sink, hist);
    let cost = 0;
    for (let c = 0; c < components; c++) {
      const { lengths } = buildHuffmanTable(sink.freqs[c]);
      const freq = sink.freqs[c];
      for (let s = 0; s < 17; s++) cost += freq[s] * (lengths[s] + s);
    }
    costs.push(cost);
  }
  let best = 1;
  for (let p = 1; p <= 7; p++) if (costs[p - 1] < costs[best - 1]) best = p;
  return best;
}

function u16be(head, v) {
  head.push((v >> 8) & 0xff, v & 0xff);
}

// Target number of restart intervals sampled for the Huffman histograms. The
// sample is stretched evenly over the image; small images (fewer intervals)
// are measured in full, so tests/small DNGs keep exact tables.
const HISTOGRAM_INTERVALS = 64;

// Opt-in phase timing (same convention as src/dng_writer.js): guarded calls
// keep the normal encode path free of timer overhead.
function timed(profile, name, fn) {
  if (!profile) return fn();
  const t = performance.now();
  const r = fn();
  profile[name] = (profile[name] || 0) + (performance.now() - t);
  return r;
}

function emitDht(head, table, id) {
  const segLen = 2 + 1 + 16 + table.symbols.length;
  head.push(0xff, 0xc4, (segLen >> 8) & 0xff, segLen & 0xff, id); // Tc = 0 (DC), Th = id
  for (let i = 0; i < 16; i++) head.push(table.counts[i]);
  for (const s of table.symbols) head.push(s);
}

/**
 * Encode interleaved samples as a lossless JPEG (SOF3) stream.
 *
 * @param {Uint16Array} pixels interleaved samples, width*height*components
 * @param {object} opts {
 *   width, height,
 *   components: samples per pixel (1 = single-channel raw, 3 = linear RGB),
 *   precision: bits per sample (≤ 16, DNG raw is 16),
 *   predictor: 1..7 per T.87, or 'auto' (default: cost-estimates all seven;
 *     DNG raw should use 1 — see src/dng_writer.js),
 *   restartRows: rows per restart interval (default: min(8, height); restart
 *     intervals are always emitted — flashraw's restart-free parallel decoder
 *     stalls on large streams, and interval boundaries are what make its
 *     multi-threaded path and error recovery possible at all)
 *   profile: optional object; filled with per-phase milliseconds (used by
 *     test/tools/dng_bench.mjs). No effect when omitted.
 * }
 * @returns {Uint8Array} complete JPEG stream (SOI … EOI)
 */
export function encodeLosslessJPEG(pixels, opts = {}) {
  const { width, height, components = 1, precision = 16, predictor = 'auto', restartRows: restartRowsOpt, profile = null } = opts;
  validateEncoding(pixels, width, height, components, precision, predictor);
  const pred = resolvePredictor(pixels, width, height, components, precision, predictor, profile);
  const restartRows = restartRowsFor(width, height, restartRowsOpt);
  const totalIntervals = Math.ceil(height / restartRows);
  checkPrecisionRange(pixels, precision);
  const hist = measureHistogram(pixels, width, height, components, pred, precision, restartRows, profile);
  const { tables, codes, lengths } = buildTables(hist, components);
  const head = makeHeader(width, height, components, precision, pred, restartRows, tables);
  const bw = encodeEntropyBand(pixels, {
    width, components, precision, predictor: pred, restartRows,
    startInterval: 0, endInterval: totalIntervals, totalIntervals,
    codes, lengths, sizeHint: pixels.length + 4096, profile,
  });
  return timed(profile, 'ljpeg.finalCopy', () => {
    const out = new Uint8Array(head.length + bw.len + 2);
    out.set(head, 0);
    out.set(bw.buf.subarray(0, bw.len), head.length);
    out[out.length - 2] = 0xff; // EOI
    out[out.length - 1] = 0xd9;
    return out;
  });
}

/**
 * Worker-parallel variant of encodeLosslessJPEG. Restart intervals are
 * independently decodable, so the entropy-coded data can be produced as one
 * fragment per row band and concatenated between RST markers. Huffman tables
 * come from the same sampled histogram as the sync path, so the stream is
 * byte-identical to encodeLosslessJPEG. Falls back to the sync encoder for
 * small images, a single available core, or if workers cannot start.
 *
 * opts.workers forces a worker count (tests use it to exercise the path on
 * small images); otherwise it is hardwareConcurrency - 1, capped at 8.
 *
 * @returns {Promise<Uint8Array>} complete JPEG stream (SOI … EOI)
 */
export async function encodeLosslessJPEGParallel(pixels, opts = {}) {
  const { width, height, components = 1, precision = 16, predictor = 'auto', restartRows: restartRowsOpt, profile = null, workers = 0 } = opts;
  validateEncoding(pixels, width, height, components, precision, predictor);
  const pred = resolvePredictor(pixels, width, height, components, precision, predictor, profile);
  const restartRows = restartRowsFor(width, height, restartRowsOpt);
  const totalIntervals = Math.ceil(height / restartRows);
  const cores = (typeof navigator !== 'undefined' && navigator.hardwareConcurrency) || 4;
  const requested = workers > 0 ? workers : Math.min(8, Math.max(1, cores - 1));
  const workerCount = Math.min(requested, totalIntervals);
  const worthIt = workers > 0 || (pixels.length >= 8_000_000 && totalIntervals >= workerCount * 2);
  if (workerCount < 2 || !worthIt) {
    return encodeLosslessJPEG(pixels, { ...opts, predictor: pred });
  }

  checkPrecisionRange(pixels, precision);
  const hist = measureHistogram(pixels, width, height, components, pred, precision, restartRows, profile);
  const { tables, codes, lengths } = buildTables(hist, components);
  const head = makeHeader(width, height, components, precision, pred, restartRows, tables);

  const per = Math.ceil(totalIntervals / workerCount);
  const bands = [];
  for (let start = 0; start < totalIntervals; start += per) {
    bands.push({ start, end: Math.min(totalIntervals, start + per) });
  }

  const spawn = async () => {
    const url = new URL('./ljpeg_worker.js', import.meta.url);
    if (typeof Worker !== 'undefined') return new Worker(url, { type: 'module' });
    const { Worker: NodeWorker } = await import('node:worker_threads');
    return new NodeWorker(url);
  };

  const live = [];
  try {
    for (const band of bands) live.push(await spawn());
  } catch {
    for (const w of live) w.terminate();
    return encodeLosslessJPEG(pixels, { ...opts, predictor: pred });
  }

  const tCopy = profile ? performance.now() : 0;
  const replies = bands.map((band, i) => {
    const row0 = band.start * restartRows;
    const row1 = Math.min(height, band.end * restartRows);
    const bandPixels = pixels.slice(row0 * width * components, row1 * width * components);
    const reply = workerReply(live[i]);
    live[i].postMessage({
      pixels: bandPixels, width, components, precision, predictor: pred, restartRows,
      startInterval: band.start, endInterval: band.end, totalIntervals, codes, lengths,
      // keep the workers' bit buffers small; the writer doubles if needed
      sizeHint: Math.max(1 << 16, Math.ceil(bandPixels.length * 0.5) + 4096),
    }, [bandPixels.buffer]);
    return reply.then((msg) => {
      live[i].terminate();
      return msg.bytes;
    });
  });
  if (profile) profile['ljpeg.bandCopy'] = (profile['ljpeg.bandCopy'] || 0) + (performance.now() - tCopy);

  const tEncode = profile ? performance.now() : 0;
  let parts;
  try {
    parts = await Promise.all(replies);
  } catch {
    for (const w of live) w.terminate();
    return encodeLosslessJPEG(pixels, { ...opts, predictor: pred });
  }
  if (profile) profile['ljpeg.encode'] = (profile['ljpeg.encode'] || 0) + (performance.now() - tEncode);

  return timed(profile, 'ljpeg.finalCopy', () => {
    let entropyLen = 0;
    for (const p of parts) entropyLen += p.length;
    const out = new Uint8Array(head.length + entropyLen + 2);
    out.set(head, 0);
    let off = head.length;
    for (const p of parts) { out.set(p, off); off += p.length; }
    out[out.length - 2] = 0xff; // EOI
    out[out.length - 1] = 0xd9;
    return out;
  });
}

function validateEncoding(pixels, width, height, components, precision, predictor) {
  if (!(Number.isInteger(width) && width >= 1) || !(Number.isInteger(height) && height >= 1)) {
    throw new Error(`ljpeg: bad dimensions ${width}×${height}`);
  }
  if (!(Number.isInteger(components) && components >= 1 && components <= 4)) {
    throw new Error(`ljpeg: unsupported component count ${components}`);
  }
  if (!(Number.isInteger(precision) && precision >= 1 && precision <= 16)) {
    throw new Error(`ljpeg: unsupported precision ${precision}`);
  }
  if (predictor !== 'auto' && !(Number.isInteger(predictor) && predictor >= 1 && predictor <= 7)) {
    throw new Error(`ljpeg: predictor must be 1..7 or 'auto', got ${predictor}`);
  }
  if (pixels.length !== width * height * components) {
    throw new Error(`ljpeg: expected ${width * height * components} samples, got ${pixels.length}`);
  }
}

function resolvePredictor(pixels, width, height, components, precision, predictor, profile) {
  return predictor === 'auto'
    ? timed(profile, 'ljpeg.pickPredictor', () => pickPredictor(pixels, width, height, components, precision))
    : predictor;
}

function restartRowsFor(width, height, restartRowsOpt) {
  // small enough that rows × width (the MCU count between RST markers) fits
  // the DRI segment's 16-bit Ri field
  return restartRowsOpt > 0
    ? Math.min(restartRowsOpt, Math.max(1, Math.floor(65535 / width)))
    : Math.max(1, Math.min(8, Math.floor(65535 / width), height));
}

function checkPrecisionRange(pixels, precision) {
  if (precision >= 16) return;
  const maxVal = (1 << precision) - 1;
  // with full-precision predictions the modulo residual can land in any
  // category up to P regardless of the samples' range, so histogram categories
  // alone cannot catch out-of-range samples — check directly
  for (let i = 0; i < pixels.length; i++) {
    if (pixels[i] > maxVal) {
      throw new Error(`ljpeg: samples exceed the ${precision}-bit range (max ${maxVal})`);
    }
  }
}

// Fill a per-component residual histogram. MUST apply the same restart-interval
// resets as the encode pass: residuals that only occur at interval boundaries
// (the base-predicted first sample of each interval) would otherwise be missing,
// their category would get no Huffman code, and the encoder would emit an
// undecodable stream (modifier bits without a code).
//
// The table only needs the residual *distribution*, so large images measure a
// spread of whole restart intervals instead of all of them. Every category is
// then forced into the table, so a residual the sample missed still has a code:
// sampling can cost a few bits of optimality but never decodability.
function measureHistogram(pixels, width, height, components, pred, precision, restartRows, profile) {
  const hist = new HistSink(components);
  const scanHist = makeScanHistory(width, components);
  const intervalCount = Math.ceil(height / restartRows);
  const intervalStride = Math.max(1, Math.floor(intervalCount / HISTOGRAM_INTERVALS));
  timed(profile, 'ljpeg.histogram', () => {
    if (intervalStride > 1) {
      const last = intervalCount - 1;
      for (let iv = 0; iv < intervalCount; iv += intervalStride) {
        const y = iv * restartRows;
        scanPass(pixels, width, components, pred, precision, y, Math.min(height, y + restartRows), hist, scanHist);
      }
      // include the final interval too, so the bottom edge is represented
      if (last % intervalStride !== 0) {
        const y = last * restartRows;
        scanPass(pixels, width, components, pred, precision, y, Math.min(height, y + restartRows), hist, scanHist);
      }
      for (let c = 0; c < components; c++) {
        const freq = hist.freqs[c];
        for (let s = 0; s <= 16; s++) if (freq[s] === 0) freq[s] = 1;
      }
    } else {
      for (let y = 0; y < height; y += restartRows) {
        scanPass(pixels, width, components, pred, precision, y, Math.min(height, y + restartRows), hist, scanHist);
      }
    }
  });
  return hist;
}

function buildTables(hist, components) {
  const tables = [];
  for (let c = 0; c < components; c++) tables.push(buildHuffmanTable(hist.freqs[c]));
  // flattened copies for the entropy pass (see EncodeSink)
  const codes = new Uint16Array(components * 17);
  const lengths = new Uint8Array(components * 17);
  for (let c = 0; c < components; c++) {
    codes.set(tables[c].codes, c * 17);
    lengths.set(tables[c].lengths, c * 17);
  }
  return { tables, codes, lengths };
}

function makeHeader(width, height, components, precision, pred, restartRows, tables) {
  // ---- markers: SOI | SOF3 | DHT×Nf | SOS ----
  const head = [];
  head.push(0xff, 0xd8); // SOI
  head.push(0xff, 0xc3); // SOF3: lossless, Huffman
  u16be(head, 8 + 3 * components);
  head.push(precision);
  u16be(head, height);
  u16be(head, width);
  head.push(components);
  for (let i = 0; i < components; i++) head.push(i + 1, 0x11, 0); // C, H₁V₁ (no subsampling), Tq=0 (lossless: no quantization table)
  for (let i = 0; i < components; i++) emitDht(head, tables[i], i);
  // DRI: restart every few MCU rows (see restartRowsFor). The interval (in
  // MCUs = pixels for a 1×1 interleaved stream) lets decoders — flashraw's
  // parallel lossless JPEG decoder in particular — split the image into
  // independently decodable row bands; without restart markers its band
  // workers have no synchronisation point and the decode comes back corrupt.
  // Between intervals the predictor history resets (first-line rules per
  // T.81 §H.1.2.1), so each interval starts like a fresh image: negligible
  // size cost, and what Adobe DNG Converter emits too.
  const restartInterval = restartRows * width;
  head.push(0xff, 0xdd); // DRI
  u16be(head, 4);
  u16be(head, restartInterval);
  head.push(0xff, 0xda); // SOS (interleaved: one pixel per MCU)
  u16be(head, 6 + 2 * components);
  head.push(components);
  for (let i = 0; i < components; i++) head.push(i + 1, i << 4); // Cs, Td = i, Ta = 0
  head.push(pred, 0, 0); // Ss = predictor, Se = 0, AhAl = 0
  return head;
}

// Entropy-encode the restart intervals [startInterval, endInterval) of a pixel
// buffer that starts at the band's first row. Emits an RST marker after every
// interval except the image's final one, so bands concatenate directly. This is
// the unit the workers run; the sync encoder calls it once for the whole image.
/**
 * Streaming variant of encodeLosslessJPEG: rows are pulled on demand via
 * `readRows(y0, y1)` (restart-interval-aligned chunks, returned as
 * Uint16Array of (y1-y0)*width*components samples) and entropy bands are
 * handed to `onBand(uint8Chunk)` as they are produced — the full pixel
 * array and the full encoded stream are never resident at once. Restart
 * intervals are independently decodable, so the output is byte-identical
 * to encodeLosslessJPEG given the same resolved predictor/tables (the
 * predictor auto-pick and histogram sampling replicate the sync path on
 * streamed chunks). `opts.onHead(headBytes)` fires before the first band.
 * Returns { head, encodedLength } (head + bands + EOI).
 */
export async function encodeLosslessJPEGStreamed(readRows, opts = {}, onBand) {
  const { width, height, components = 1, precision = 16, predictor = 1, restartRows: restartRowsOpt, profile = null } = opts;
  if (!(width > 0) || !(height > 0) || !(components >= 1)) {
    throw new Error(`ljpeg streamed: bad geometry ${width}x${height}x${components}`);
  }
  const restartRows = restartRowsFor(width, height, restartRowsOpt);
  const totalIntervals = Math.ceil(height / restartRows);
  const chunkPixels = async (y0, y1) => {
    const px = await readRows(y0, y1);
    if (px.length !== (y1 - y0) * width * components) {
      throw new Error(`ljpeg streamed: readRows(${y0}, ${y1}) returned ${px.length} samples, expected ${(y1 - y0) * width * components}`);
    }
    return px;
  };

  // predictor (auto replicates pickPredictor's band cost scan)
  let pred = predictor;
  if (pred === 'auto') {
    if (height < 2 || width < 2) {
      pred = 1;
    } else {
      const band = Math.min(64, height - 1);
      const y0 = Math.max(1, Math.min(height - band, height >> 2));
      const y1 = Math.min(height, y0 + band);
      const chunk = await chunkPixels(y0, y1);
      const hist = makeScanHistory(width, components);
      let best = 1, bestCost = Infinity;
      for (let p = 1; p <= 7; p++) {
        const sink = new HistSink(components);
        scanPass(chunk, width, components, p, precision, 0, y1 - y0, sink, hist);
        const { lengths } = (() => { const t = []; for (let c = 0; c < components; c++) t.push(buildHuffmanTable(sink.freqs[c])); return { lengths: t.map((x) => x.lengths) }; })();
        let cost = 0;
        for (let c = 0; c < components; c++) {
          const freq = sink.freqs[c];
          const len = lengths[c];
          for (let s = 0; s < 17; s++) cost += freq[s] * (len[s] + s);
        }
        if (cost < bestCost) { bestCost = cost; best = p; }
      }
      pred = best;
    }
  }

  // histogram (same interval sampling as measureHistogram, streamed)
  const hist = new HistSink(components);
  const scanHist = makeScanHistory(width, components);
  const intervalStride = Math.max(1, Math.floor(totalIntervals / HISTOGRAM_INTERVALS));
  const measureInterval = async (iv) => {
    const y = iv * restartRows;
    const y1 = Math.min(height, y + restartRows);
    const chunk = await chunkPixels(y, y1);
    if (precision < 16) checkPrecisionRange(chunk, precision);
    scanPass(chunk, width, components, pred, precision, 0, y1 - y, hist, scanHist);
  };
  if (intervalStride > 1) {
    const last = totalIntervals - 1;
    for (let iv = 0; iv < totalIntervals; iv += intervalStride) await measureInterval(iv);
    if (last % intervalStride !== 0) await measureInterval(last);
    for (let c = 0; c < components; c++) {
      const freq = hist.freqs[c];
      for (let s = 0; s <= 16; s++) if (freq[s] === 0) freq[s] = 1;
    }
  } else {
    for (let iv = 0; iv < totalIntervals; iv++) await measureInterval(iv);
  }

  const { tables, codes, lengths } = buildTables(hist, components);
  const head = Uint8Array.from(makeHeader(width, height, components, precision, pred, restartRows, tables));
  await opts.onHead?.(head);

  let bodyLen = 0;
  const intervalsPerChunk = Math.max(1, Math.floor(4_000_000 / (width * components * restartRows)));
  for (let iv0 = 0; iv0 < totalIntervals; iv0 += intervalsPerChunk) {
    const iv1 = Math.min(totalIntervals, iv0 + intervalsPerChunk);
    const y0 = iv0 * restartRows;
    const y1 = Math.min(height, iv1 * restartRows);
    const chunk = await chunkPixels(y0, y1);
    if (precision < 16) checkPrecisionRange(chunk, precision);
    const bw = encodeEntropyBand(chunk, {
      width, components, precision, predictor: pred, restartRows,
      startInterval: iv0, endInterval: iv1, totalIntervals,
      codes, lengths, sizeHint: chunk.length + 4096, profile,
    });
    const bytes = bw.buf.slice(0, bw.len); // exact copy: some OPFS writers ignore TypedArray view bounds
    bodyLen += bytes.byteLength;
    await onBand(bytes);
  }
  return { head, encodedLength: head.length + bodyLen + 2 };
}

export function encodeEntropyBand(pixels, {
  width, components, precision, predictor, restartRows,
  startInterval, endInterval, totalIntervals, codes, lengths, sizeHint, profile = null,
}) {
  const rows = Math.ceil(pixels.length / (width * components));
  const bw = timed(profile, 'ljpeg.bwAlloc', () => new BitWriter(Math.max(1 << 16, sizeHint ?? pixels.length + 4096)));
  const scanHist = makeScanHistory(width, components);
  timed(profile, 'ljpeg.encode', () => {
    for (let iv = startInterval; iv < endInterval; iv++) {
      const y = (iv - startInterval) * restartRows;
      const y1 = Math.min(rows, y + restartRows);
      scanPass(pixels, width, components, predictor, precision, y, y1,
        new EncodeSink(codes, lengths, bw), scanHist);
      bw.flush();
      if (iv < totalIntervals - 1) bw.marker(0xff, 0xd0 + (iv & 7)); // RSTn
    }
  });
  return bw;
}

function workerReply(worker) {
  return new Promise((resolve, reject) => {
    if (typeof worker.addEventListener === 'function') {
      worker.addEventListener('message', (e) => resolve(e.data), { once: true });
      worker.addEventListener('error', (e) => reject(e.error ?? new Error(e.message ?? 'ljpeg worker error')), { once: true });
    } else {
      worker.once('message', resolve);
      worker.once('error', reject);
    }
  });
}
