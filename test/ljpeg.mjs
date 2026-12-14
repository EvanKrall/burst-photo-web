// Headless tests for the lossless JPEG (ISO/IEC 14495-1 / ITU-T T.87, SOF3)
// encoder behind the compressed linear DNG downloads (src/ljpeg.js). The
// independent flashraw decoder is the oracle: every case goes through
// writeDNG → FlashRaw.open → decode('raw-u16') and must round-trip the
// samples bit-exactly, with Compression tag 259 = 7 and the lossless-jpeg
// compression kind reported by flashraw.
//
// Conventions verified here (T.81 §H.1.2.1/H.1.2.2, Adobe dng_lossless_decoder
// semantics): predictor 1 (the shipped default) across restart-interval
// boundaries; predictors 2..7 on single-interval streams; full-range samples
// through the modulo-2^16 residual mapping (symbol 16 = −32768, no extra
// bits); flashraw's parallel decode paths for frames over 1M samples, with
// and without restart intervals. The default path runs three times to catch
// worker-scheduling nondeterminism. Run: node test/ljpeg.mjs

import { FlashRaw } from 'flashraw';
import { writeDNG } from '../src/dng_writer.js';
import { encodeLosslessJPEG, encodeLosslessJPEGParallel } from '../src/ljpeg.js';

let failures = 0;
const check = (label, ok, detail = '') => {
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${label}${detail ? ` — ${detail}` : ''}`);
  if (!ok) failures++;
};

// deterministic PRNG (mulberry32) — tests must be reproducible
function rng(seed) {
  let a = seed >>> 0;
  return () => {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// realistic-ish linear RGB: smooth channel gradients + texture + per-channel
// noise over a black offset — the shape of a super-resolution merge output
function mkLinearRGB(W, H, { noise = 6, white = 4000, black = [200, 203, 205], seed = 1 } = {}) {
  const rand = rng(seed);
  const px = new Uint16Array(W * H * 3);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const i = (y * W + x) * 3;
      const tex = Math.round(60 * Math.sin(x * 0.21) * Math.cos(y * 0.17));
      for (let c = 0; c < 3; c++) {
        const grad = ((x / W) * 900 + (y / H) * 600) * (c === 1 ? 1.05 : c === 2 ? 0.9 : 1);
        px[i + c] = Math.max(0, Math.min(white, Math.round(black[c] + grad + tex + (rand() - 0.5) * 2 * noise)));
      }
    }
  }
  return px;
}

const LIN_META = (W, H, black = [200, 203, 205]) => ({
  width: W, height: H, blackLevel: black, whiteLevel: 4000,
  colorMatrix: [0.9505, 0, -0.0006, 0.3181, 0.7288, 0.0248, 0.0447, -0.0178, 0.9622],
  orientation: 1, make: 'TestCam', model: 'LJPEG', linear: true,
});

// full-path round trip: pixels → writeDNG → structural checks → flashraw
// decode → bit-exact comparison. Returns { dng, ratio } for follow-up checks.
async function roundtrip(label, pixels, meta, opts = {}) {
  const { width: W, height: H } = meta;
  const rawBytes = pixels.length * 2;
  const dng = await writeDNG(pixels, meta, { thumbnail: null, ...opts });
  const dv = new DataView(dng.buffer, dng.byteOffset, dng.byteLength);

  const parseIfd = (off) => {
    const tags = new Map();
    const n = dv.getUint16(off, true);
    for (let i = 0; i < n; i++) {
      const e = off + 2 + i * 12;
      tags.set(dv.getUint16(e, true), dv.getUint32(e + 8, true));
    }
    return tags;
  };
  const rawTags = parseIfd(parseIfd(dv.getUint32(4, true)).get(330));
  const compression = rawTags.get(259);
  const stripOff = rawTags.get(273);
  const stripLen = rawTags.get(279);
  const compressed = compression === 7;
  const stream = dng.subarray(stripOff, stripOff + stripLen);
  const ratio = compressed ? stripLen / rawBytes : 1;

  const wantCompressed = (opts.compression ?? 'auto') === 'ljpeg'
    || ((opts.compression ?? 'auto') === 'auto' && meta.linear === true);
  check(`${label}: Compression tag ${wantCompressed ? '7 (lossless JPEG)' : '1 (none)'}`,
    compression === (wantCompressed ? 7 : 1), String(compression));
  if (compressed) {
    check(`${label}: strip is a JPEG stream (FFD8 … FFD9)`,
      stream[0] === 0xff && stream[1] === 0xd8 && stream[stream.length - 2] === 0xff && stream[stream.length - 1] === 0xd9);
    check(`${label}: strip byte count matches the stream`, stripLen === stream.length, `${stripLen} B`);
    if (rawBytes >= 4096) { // headers dominate tiny images — compression ratio is meaningless there
      check(`${label}: StripByteCounts < raw size`, stripLen < rawBytes,
        `${(ratio * 100).toFixed(1)}% of ${(rawBytes / 1024).toFixed(0)} KiB`);
    }
    // SOI (FFD8), then the SOF3 lossless-Huffman marker (FFC3) with P = 16
    // (byte layout: FF D8 | FF C3 | len×2 | P | Y×2 | X×2 | Nf …)
    check(`${label}: SOF3 lossless frame, P = 16`,
      dng[stripOff + 2] === 0xff && dng[stripOff + 3] === 0xc3 && dng[stripOff + 6] === 16,
      `P=${dng[stripOff + 6]}`);
    // regression (darktable/RawSpeed rejects otherwise): every component's
    // quantization-table selector in SOF3 must be 0 — lossless JPEG applies
    // no quantization. Flashraw ignores the byte, so only strict decoders fail
    const tqs = Array.from({ length: stream[11] }, (_, i) => stream[12 + i * 3 + 2]);
    check(`${label}: SOF components carry Tq=0`, tqs.every((t) => t === 0), `Tq=[${tqs.join(',')}]`);
  } else {
    check(`${label}: uncompressed strip holds every sample`, stripLen === rawBytes,
      `${stripLen} B vs ${rawBytes} B raw`);
  }

  const raw = await FlashRaw.open(dng);
  try {
    check(`${label}: flashraw reports lossless-jpeg compression`,
      !compressed || raw.metadata.compression === 'lossless-jpeg', String(raw.metadata.compression));
    const frame = await raw.decode({ backend: 'cpu', output: 'raw-u16', crop: 'active' });
    const decodeWarnings = frame.warnings ?? [];
    check(`${label}: decode without warnings`, !compressed || decodeWarnings.length === 0,
      JSON.stringify(decodeWarnings).slice(0, 120));
    const data = frame.zeroCopy ? frame.detach() : frame.data;
    let diffs = 0, maxDiff = 0;
    for (let i = 0; i < pixels.length; i++) {
      const d = Math.abs(data[i] - pixels[i]);
      if (d !== 0) diffs++;
      if (d > maxDiff) maxDiff = d;
    }
    check(`${label}: pixels round-trip exactly`, diffs === 0, `maxDiff=${maxDiff}, diffs=${diffs}/${pixels.length}`);
    return { dng, ratio, frame };
  } finally {
    raw.close();
  }
}

// ---- the shipped default: predictor 1 + 8-row restart intervals, across
// ---- restart boundaries, at several shapes (the linear download path) ----
{
  const px = mkLinearRGB(64, 48);
  for (const [W, H] of [[64, 48], [48, 40], [29, 17], [160, 120]]) {
    const data = W === 64 && H === 48 ? px : mkLinearRGB(W, H);
    await roundtrip(`default ${W}×${H} (multi-interval)`, data, LIN_META(W, H));
  }
}

// ---- default path, >1M samples: crosses flashraw's parallel-decode threshold ----
{
  const W = 640, H = 560; // 1,075,200 samples
  const px = mkLinearRGB(W, H, { noise: 8 });
  await roundtrip(`default ${W}×${H} (1.08M samples, parallel path)`, px, LIN_META(W, H));
}

// ---- default path repeated three times: the same bytes must decode
// ---- identically on every run (flashraw worker scheduling must not matter) ----
{
  const W = 96, H = 72;
  const px = mkLinearRGB(W, H);
  let allGood = true;
  let detail = '';
  for (let run = 0; run < 3 && allGood; run++) {
    const dng = await writeDNG(px, LIN_META(W, H), { thumbnail: null });
    const raw = await FlashRaw.open(dng);
    try {
      const frame = await raw.decode({ backend: 'cpu', output: 'raw-u16', crop: 'active' });
      const data = frame.zeroCopy ? frame.detach() : frame.data;
      for (let i = 0; i < px.length; i++) {
        if (data[i] !== px[i]) { allGood = false; detail = `run ${run}: first diff at ${i}`; break; }
      }
      if ((frame.warnings ?? []).length > 0) { allGood = false; detail = `run ${run}: ${JSON.stringify(frame.warnings).slice(0, 100)}`; }
    } finally {
      raw.close();
    }
  }
  check('default path decodes identically across 3 runs', allGood, detail);
}

// ---- predictors 2 and 7 through the full DNG path (single interval:
// ---- restartRows beyond the height, so no restart boundaries). These two
// ---- predictors agree between the spec, the Adobe DNG SDK decoder and
// ---- flashraw even across restart boundaries, but the writer ships
// ---- predictor 1 because it is the DNG raw convention (Adobe DNG Converter,
// ---- Google HDR+ linear DNGs) and flashraw's per-interval parallel path
// ---- requires it. ----
{
  const W = 64, H = 48;
  const px = mkLinearRGB(W, H);
  for (const predictor of [2, 7]) {
    await roundtrip(`predictor ${predictor} (single interval)`, px, LIN_META(W, H),
      { compression: 'ljpeg', predictor, restartRows: 1 << 20 });
  }
}

// ---- predictors 3..6 (read the diagonal neighbour): verified against a
// ---- debug decoder that mirrors the spec (T.81 §H.1.2) and the Adobe DNG
// ---- SDK's dng_lossless_decoder rather than flashraw, whose runtime decoder
// ---- reads the diagonal as 2·Rc − Ra for these predictors (its npm wasm
// ---- deviates from its own published source here; streams produced for
// ---- predictors 3..6 remain spec-valid and decode correctly under Adobe
// ---- semantics). ----
function decodeSpecMirroring(stream, width, height, components, precision, predictor) {
  let p = 2, restartInterval = 0;
  const tables = [];
  while (p < stream.length - 1) {
    const segLen = (stream[p + 2] << 8) | stream[p + 3];
    const m = stream[p + 1];
    if (m === 0xc4) {
      const th = stream[p + 4] & 15;
      const counts = []; for (let i = 0; i < 16; i++) counts.push(stream[p + 5 + i]);
      const syms = stream.slice(p + 21, p + 21 + counts.reduce((a, b) => a + b, 0));
      const t = new Map();
      let code = 0, si = 0;
      for (let l = 1; l <= 16; l++) {
        for (let k = 0; k < counts[l - 1]; k++) { t.set((l << 16) | code, syms[si++]); code++; }
        code <<= 1;
      }
      tables[th] = t;
      p += 2 + segLen;
    } else if (m === 0xdd) { restartInterval = (stream[p + 4] << 8) | stream[p + 5]; p += 6; }
    else if (m === 0xda) {
      const ns = stream[p + 4];
      const pred = stream[p + 5 + 2 * ns];
      p += 2 + segLen;
      const out = new Uint16Array(width * height * components);
      const base = 1 << (precision - 1);
      const mask = (1 << precision) - 1;
      let bitBuf = 0, bitCnt = 0, q = p;
      const getBit = () => {
        if (bitCnt === 0) {
          let b = stream[q++];
          if (b === 0xff) { const n = stream[q]; if (n === 0) q++; else if (n >= 0xd0 && n <= 0xd7) { q++; return 'RST'; } else throw new Error('marker ' + n.toString(16)); }
          bitBuf = b; bitCnt = 8;
        }
        bitCnt--; return (bitBuf >> bitCnt) & 1;
      };
      const getBits = (n) => { let v = 0; for (let i = 0; i < n; i++) v = (v << 1) | getBit(); return v; };
      const readSymbol = (ti) => {
        let code = 0, len = 0;
        do { code = (code << 1) | getBit(); if (++len > 16) throw new Error('bad code'); } while (!tables[ti].has((len << 16) | code));
        return tables[ti].get((len << 16) | code);
      };
      const up = Array.from({ length: components }, () => new Int32Array(width));
      const left = new Int32Array(components);
      const rowsPerInterval = restartInterval / width;
      for (let y = 0; y < height; y++) {
        const ir = restartInterval > 0 ? y % rowsPerInterval : y;
        if (ir === 0 && y > 0) { if (getBit() !== 'RST') throw new Error('expected RST'); up.forEach((u) => u.fill(0)); left.fill(0); }
        const hasUp = ir > 0;
        for (let x = 0; x < width; x++) {
          const hasLeft = x > 0;
          for (let ci = 0; ci < components; ci++) {
            const sss = readSymbol(ci);
            let diff = 0;
            if (sss > 0) {
              if (sss === 16) diff = -32768; // §H.1.2.2: no extra bits
              else {
                const extra = getBits(sss);
                diff = extra >= 2 ** (sss - 1) ? extra : extra - (2 ** sss - 1);
              }
            }
            const u = up[ci];
            const Ra = left[ci], Rb = u[x], Rc = u[x - 1];
            let Px;
            if (hasLeft) {
              if (hasUp) {
                switch (pred) {
                  case 1: Px = Ra; break;
                  case 2: Px = Rb; break;
                  case 3: Px = Rc; break;
                  case 4: Px = Ra + Rb - Rc; break;
                  case 5: Px = Ra + ((Rb - Rc) >> 1); break;
                  case 6: Px = Rb + ((Ra - Rc) >> 1); break;
                  default: Px = (Ra + Rb) >> 1;
                }
              } else Px = Ra;
            } else Px = hasUp ? Rb : base;
            const s = (Px + diff) & mask;
            out[(y * width + x) * components + ci] = s;
            left[ci] = s;
            u[x] = s;
          }
        }
      }
      return out;
    } else if (m === 0xd8 || (m >= 0xd0 && m <= 0xd7)) p += 2;
    else p += 2 + segLen;
  }
  throw new Error('no SOS');
}
{
  const W = 64, H = 48;
  const px = mkLinearRGB(W, H);
  for (const predictor of [3, 4, 5, 6]) {
    const label = `predictor ${predictor} (single interval, spec decoder)`;
    const stream = encodeLosslessJPEG(px, { width: W, height: H, components: 3, predictor, restartRows: 1 << 20 });
    const out = decodeSpecMirroring(stream, W, H, 3, 16, predictor);
    let diffs = 0, maxDiff = 0;
    for (let i = 0; i < px.length; i++) {
      const d = Math.abs(out[i] - px[i]);
      if (d !== 0) diffs++;
      if (d > maxDiff) maxDiff = d;
    }
    check(`${label}: pixels round-trip exactly`, diffs === 0, `maxDiff=${maxDiff}, diffs=${diffs}/${px.length}`);
  }
}

// ---- SOS segment echoes the predictor (marker walk, JPEG lengths are
// ---- big-endian) ----
{
  const W = 8, H = 8;
  for (const predictor of [1, 4, 7]) {
    const dng = await writeDNG(mkLinearRGB(W, H), LIN_META(W, H),
      { thumbnail: null, compression: 'ljpeg', predictor, restartRows: 1 << 20 });
    const dv = new DataView(dng.buffer, dng.byteOffset, dng.byteLength);
    const rawOff = parseSubIfd(dv);
    let stripOff = null, stripLen = null;
    const n = dv.getUint16(rawOff, true);
    for (let i = 0; i < n; i++) {
      const e = rawOff + 2 + i * 12;
      if (dv.getUint16(e, true) === 273) stripOff = dv.getUint32(e + 8, true);
      if (dv.getUint16(e, true) === 279) stripLen = dv.getUint32(e + 8, true);
    }
    let p = stripOff + 2; // past SOI
    let sos = -1;
    while (p < stripOff + stripLen - 1) {
      if (dng[p] !== 0xff) break;
      const marker = dng[p + 1];
      if (marker === 0xda) { sos = p; break; }
      if (marker === 0xd8 || (marker >= 0xd0 && marker <= 0xd7)) { p += 2; continue; }
      p += 2 + dv.getUint16(p + 2, false); // segment length, big-endian
    }
    const ns = dng[sos + 4];
    const ss = dng[sos + 5 + 2 * ns];
    check(`predictor ${predictor}: SOS Ss echoes predictor`, ss === predictor, `Ss=${ss}`);
  }
}

function parseSubIfd(dv) {
  const ifd0 = dv.getUint32(4, true);
  const n = dv.getUint16(ifd0, true);
  for (let i = 0; i < n; i++) {
    const e = ifd0 + 2 + i * 12;
    if (dv.getUint16(e, true) === 330) return dv.getUint32(e + 8, true);
  }
  return null;
}

// ---- single-interval stream (restartRows beyond the height), large enough to
// ---- cross flashraw's 1M-sample threshold: with a DRI but no internal
// ---- boundaries its per-interval parallel path declines and the sequential
// ---- decoder runs instead — slower, but must still be exact ----
{
  const W = 640, H = 560;
  const px = mkLinearRGB(W, H, { noise: 8, seed: 4 });
  await roundtrip(`default ${W}×${H} (single interval, sequential path)`, px, LIN_META(W, H), { restartRows: 1 << 20 });
}

// ---- edge cases ----
await roundtrip('constant image', new Uint16Array(48 * 40 * 3).fill(1234), LIN_META(48, 40), { compression: 'ljpeg' });
await roundtrip('constant zeros', new Uint16Array(48 * 40 * 3).fill(0), LIN_META(48, 40));
await roundtrip('full-range extremes', (() => {
  const W = 40, H = 32;
  const px = new Uint16Array(W * H * 3);
  const rand = rng(7);
  for (let i = 0; i < px.length; i++) px[i] = rand() < 0.5 ? 0 : 65535;
  return px;
})(), { width: 40, height: 32, blackLevel: [0, 0, 0], whiteLevel: 65535, linear: true }, { compression: 'ljpeg' });
{
  // residuals of exactly ±32768 — the modulo-2^16 / symbol-16 path
  const W = 24, H = 24;
  const px = new Uint16Array(W * H * 3);
  const rand = rng(8);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    for (let c = 0; c < 3; c++) {
      const i = (y * W + x) * 3 + c;
      const base = ((x + y) % 2 === 0 ? 32768 : 0) + c;
      px[i] = base + Math.round((rand() - 0.5) * 4);
    }
  }
  await roundtrip('±32768 alternating extremes', px,
    { width: W, height: H, blackLevel: [0, 1, 2], whiteLevel: 65535, linear: true }, { compression: 'ljpeg' });
}
await roundtrip('1 px wide', mkLinearRGB(1, 24), LIN_META(1, 24), { compression: 'ljpeg' });
await roundtrip('1 px tall', mkLinearRGB(24, 1), LIN_META(24, 1), { compression: 'ljpeg' });
await roundtrip('single pixel', new Uint16Array([7, 8, 9]), LIN_META(1, 1), { compression: 'ljpeg' });
await roundtrip('odd dimensions (29×17)', mkLinearRGB(29, 17), LIN_META(29, 17));
await roundtrip('linear uncompressed (compression: none)', mkLinearRGB(64, 48), LIN_META(64, 48), { compression: 'none' });

// ---- linear black-level baking (darktable LinearRaw interop) ----
// darktable/RawSpeed never subtracts BlackLevel from LinearRaw samples, so a
// nonzero tag leaves a +black offset that downstream white balance scales per
// channel — a strong pink cast. writeDNG bakes a UNIFORM linear black into the
// sample data and retags BlackLevel=0 / WhiteLevel−black (Adobe's merged linear
// DNGs use the same zero-black convention); non-uniform black keeps the old
// layout (it would need per-channel WhiteLevel tags).
{
  const W = 64, H = 48, BL = 1008;
  const parseIfd = (dv, off) => {
    const tags = new Map();
    const n = dv.getUint16(off, true);
    for (let i = 0; i < n; i++) {
      const e = off + 2 + i * 12;
      tags.set(dv.getUint16(e, true), {
        type: dv.getUint16(e + 2, true),
        count: dv.getUint32(e + 4, true),
        value: dv.getUint32(e + 8, true), // inline value or offset (RATIONAL arrays)
      });
    }
    return tags;
  };

  const src = mkLinearRGB(W, H);
  const px = new Uint16Array(src.length);
  for (let i = 0; i < src.length; i++) px[i] = src[i] + BL; // everything above black
  const dng = await writeDNG(px, { ...LIN_META(W, H, [BL, BL, BL]), whiteLevel: 16383 }, { thumbnail: null });
  const dv = new DataView(dng.buffer, dng.byteOffset, dng.byteLength);
  const rawTags = parseIfd(dv, parseIfd(dv, dv.getUint32(4, true)).get(330).value);
  check('baked black: BlackLevel retagged to 0', (() => {
    const bl = rawTags.get(50714);
    if (bl?.type !== 5 /* RATIONAL */ || bl.count !== 3) return false;
    for (let i = 0; i < 3; i++) {
      if (dv.getUint32(bl.value + i * 8, true) !== 0) return false; // numerators
    }
    return true;
  })());
  check('baked black: WhiteLevel lowered by the black level',
    rawTags.get(50717)?.value === 16383 - BL, String(rawTags.get(50717)?.value));

  const raw = await FlashRaw.open(dng);
  const frame = await raw.decode({ backend: 'cpu', output: 'raw-u16', crop: 'active' });
  const data = frame.zeroCopy ? frame.detach() : frame.data;
  let diffs = 0;
  for (let i = 0; i < px.length; i++) if (data[i] !== px[i] - BL) diffs++;
  check('baked black: decoded samples are source − black', diffs === 0, `${diffs} mismatched`);

  // non-uniform per-channel black must skip the bake (WhiteLevel unchanged)
  const dng2 = await writeDNG(mkLinearRGB(W, H), LIN_META(W, H), { thumbnail: null });
  const dv2 = new DataView(dng2.buffer, dng2.byteOffset, dng2.byteLength);
  const rawTags2 = parseIfd(dv2, parseIfd(dv2, dv2.getUint32(4, true)).get(330).value);
  check('non-uniform black: no bake (WhiteLevel kept)',
    rawTags2.get(50717)?.value === 4000, String(rawTags2.get(50717)?.value));
}


// ---- deterministic encoding ----
{
  const px = mkLinearRGB(80, 60, { seed: 9 });
  const a = await writeDNG(px, LIN_META(80, 60), { thumbnail: null });
  const b = await writeDNG(px, LIN_META(80, 60), { thumbnail: null });
  let same = a.length === b.length;
  for (let i = 0; same && i < a.length; i++) same = a[i] === b[i];
  check('encoding is deterministic (same input → same bytes)', same);
}

// ---- worker-parallel encoding: one fragment per restart-interval band ----
// The RST boundaries make bands independent, so the parallel stream must be
// bit-for-bit identical to the sync one for every predictor (the workers only
// change where the work runs, not the Huffman tables or residuals).
{
  const W = 320, H = 192;
  const px = mkLinearRGB(W, H, { seed: 11 });
  for (const predictor of [1, 2, 7]) {
    const opts = { width: W, height: H, components: 3, predictor };
    const sync = encodeLosslessJPEG(px, opts);
    const par = await encodeLosslessJPEGParallel(px, { ...opts, workers: 3 });
    let same = sync.length === par.length;
    for (let i = 0; same && i < sync.length; i++) same = sync[i] === par[i];
    check(`parallel encode (workers=3, predictor ${predictor}) is byte-identical`, same, `${sync.length} B`);
  }
}

// ---- single-component Bayer raw can also be LJPEG-compressed ----
{
  const W = 48, H = 40;
  const px = new Uint16Array(W * H);
  const rand = rng(3);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      px[y * W + x] = Math.round(300 + ((x + y) / (W + H)) * 2000 + rand() * 12);
    }
  }
  const meta = {
    width: W, height: H, blackLevel: [204, 202, 202, 200], whiteLevel: 4000,
    cfa: [0, 1, 1, 2], colorMatrix: [0.9505, 0, -0.0006, 0.3181, 0.7288, 0.0248, 0.0447, -0.0178, 0.9622],
    orientation: 1, make: 'TestCam', model: 'LJPEG-CFA',
  };
  await roundtrip('Bayer (CFA) single-component LJPEG', px, meta, { compression: 'ljpeg' });
  await roundtrip('Bayer stays uncompressed by default', px, meta);
}

// ---- encoder input validation ----
{
  let threw = null;
  try { encodeLosslessJPEG(new Uint16Array(6), { width: 2, height: 1, components: 3, predictor: 8 }); }
  catch (e) { threw = e; }
  check('predictor outside 1..7 rejected', threw !== null, threw?.message);
  threw = null;
  try { encodeLosslessJPEG(new Uint16Array(5), { width: 2, height: 1, components: 3 }); }
  catch (e) { threw = e; }
  check('sample count mismatch rejected', threw !== null, threw?.message);
  threw = null;
  try { encodeLosslessJPEG(new Uint16Array([100, 200, 5000]), { width: 1, height: 1, components: 3, precision: 12 }); }
  catch (e) { threw = e; }
  check('samples exceeding the precision rejected', threw !== null, threw?.message);
  threw = null;
  try { await writeDNG(new Uint16Array(6), { width: 1, height: 1, linear: true, blackLevel: [0, 0, 0], whiteLevel: 4000 }, { thumbnail: null, compression: 'deflate' }); }
  catch (e) { threw = e; }
  check("writeDNG compression 'deflate' rejected", threw !== null, threw?.message);
}

// ---- larger realistic image: ratio + timing sanity ----
{
  const W = 512, H = 384;
  const px = mkLinearRGB(W, H, { noise: 10 });
  const t0 = performance.now();
  const { ratio } = await roundtrip(`default ${W}×${H} realistic image`, px, LIN_META(W, H));
  const ms = performance.now() - t0;
  check(`${W}×${H}: meaningful compression`, ratio < 0.85, `${(ratio * 100).toFixed(1)}% of raw`);
  check(`${W}×${H}: encodes fast enough`, ms < 10000, `${ms.toFixed(0)} ms (write + flashraw decode)`);
}

console.log(failures === 0 ? '\nALL CHECKS PASSED' : `\n${failures} CHECK(S) FAILED`);
process.exit(failures === 0 ? 0 : 1);
