// Headless tests for the JPEG XL linear-DNG options (DNG 1.7, Compression
// tag 259 = 52546, src/jxl.js). The independent flashraw decoder is the
// oracle: every case goes through writeDNG → FlashRaw.open →
// decode('raw-u16'). Lossy tiles must come back within the calibrated error
// bounds (unlike the lossless paths, lossy decodes are compared against the
// source with a tolerance, not bit-exactly); lossless JXL tiles must come
// back bit-exact. Structure checks: TIFF tiling tags
// (TileWidth/TileLength/TileOffsets/TileByteCounts, strip tags absent), one
// bare JXL codestream (FF 0A) per tile, DNGVersion/DNGBackwardVersion 1.7.0.0.
// The streamed OPFS path (writeDNGFromOpfs) must assemble byte-identical DNGs
// to the resident path. Run: node test/jxl.mjs

import { FlashRaw } from 'flashraw';
import { writeDNG, writeDNGFromOpfs } from '../src/dng_writer.js';
import { encodeLosslessJPEG } from '../src/ljpeg.js';
import { encodeJxlTile, encodeJxlTilesParallel, jxlDistanceForWhite, jxlTileGrid, JXL_TILE } from '../src/jxl.js';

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
    return ((t ^ t >>> 14) >>> 0) / 4294967296;
  };
}

// realistic-ish linear RGB: smooth channel gradients + texture + per-channel
// noise over a black offset — the shape of a super-resolution merge output.
// Gradients/texture scale with the white level the way real sensor data does
// (a 10-bit camera has the same scene recorded in fewer counts, not the same
// counts clipped), which keeps the error-budget sweep meaningful.
function mkLinearRGB(W, H, { noise = 6, white = 4000, black = 0, seed = 1 } = {}) {
  const rand = rng(seed);
  const scale = white / 4000;
  const px = new Uint16Array(W * H * 3);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const i = (y * W + x) * 3;
      const tex = Math.round(60 * scale * Math.sin(x * 0.21) * Math.cos(y * 0.17));
      for (let c = 0; c < 3; c++) {
        const grad = ((x / W) * 900 + (y / H) * 600) * (c === 1 ? 1.05 : c === 2 ? 0.9 : 1) * scale;
        px[i + c] = Math.max(0, Math.min(white, Math.round(black + grad + tex + (rand() - 0.5) * 2 * noise)));
      }
    }
  }
  return px;
}

const LIN_META = (W, H) => ({
  width: W, height: H, blackLevel: [0, 0, 0], whiteLevel: 4000,
  colorMatrix: [0.9505, 0, -0.0006, 0.3181, 0.7288, 0.0248, 0.0447, -0.0178, 0.9622],
  orientation: 1, make: 'TestCam', model: 'JXL', linear: true,
});

// IFD parsing for structure checks
function parseIfd(dv, off) {
  const tags = new Map();
  const n = dv.getUint16(off, true);
  for (let i = 0; i < n; i++) {
    const e = off + 2 + i * 12;
    tags.set(dv.getUint16(e, true), {
      type: dv.getUint16(e + 2, true),
      count: dv.getUint32(e + 4, true),
      value: dv.getUint32(e + 8, true), // inline value or offset
      entry: e, // IFD entry offset (inline BYTE[4] values live at entry+8)
    });
  }
  return tags;
}
const inlineBytes4 = (dng, dv, tag) => Array.from(new Uint8Array(dng.buffer, dng.byteOffset + tag.entry + 8, 4));
function parseSubIfd(dv) {
  const ifd0 = parseIfd(dv, dv.getUint32(4, true));
  return { ifd0, raw: parseIfd(dv, ifd0.get(330).value) };
}
function longArray(dv, tag) {
  const { type, count, value } = tag;
  if (type !== 4 /* LONG */) return null;
  const out = [];
  for (let i = 0; i < count; i++) {
    if (count === 1) { out.push(value); break; }
    out.push(dv.getUint32(value + i * 4, true));
  }
  return out;
}

// ---- full-path round trip: pixels → writeDNG(jxl | jxl-lossless) →
// structure → flashraw decode → error bounds / exactness. Returns
// { dng, ratio, maxDiff, rmsDiff, ljpegRatio }. ----
async function roundtrip(label, pixels, meta, opts = {}) {
  const { width: W, height: H } = meta;
  const white = meta.whiteLevel;
  const rawBytes = pixels.length * 2;
  const mode = opts.compression === 'jxl-lossless' ? 'jxl-lossless' : 'jxl';
  const lossless = mode === 'jxl-lossless';
  const dng = await writeDNG(pixels, meta, { thumbnail: null, compression: mode, ...opts });
  const dv = new DataView(dng.buffer, dng.byteOffset, dng.byteLength);
  const { ifd0, raw: rawTags } = parseSubIfd(dv);

  const grid = jxlTileGrid(W, H);
  const compression = rawTags.get(259)?.value;
  check(`${label}: Compression tag 52546 (JPEG XL)`, compression === 52546, String(compression));
  const ver = inlineBytes4(dng, dv, ifd0.get(50706));
  const bver = inlineBytes4(dng, dv, ifd0.get(50707));
  check(`${label}: DNGVersion/DNGBackwardVersion 1.7.0.0`,
    ver.join('.') === '1.7.0.0' && bver.join('.') === '1.7.0.0', `${ver.join('.')} / ${bver.join('.')}`);
  check(`${label}: tiled (strip tags absent, tile tags present)`,
    !rawTags.has(273) && !rawTags.has(278) && !rawTags.has(279)
      && !!rawTags.get(322) && !!rawTags.get(323) && !!rawTags.get(324) && !!rawTags.get(325));
  check(`${label}: TileWidth/TileLength match the grid`,
    rawTags.get(322).value === Math.min(JXL_TILE, W) && rawTags.get(323).value === Math.min(JXL_TILE, H),
    `${rawTags.get(322).value}×${rawTags.get(323).value}, grid ${grid.length} tile(s)`);
  const offsets = longArray(dv, rawTags.get(324));
  const counts = longArray(dv, rawTags.get(325));
  check(`${label}: TileOffsets/TileByteCounts cover every tile`,
    offsets?.length === grid.length && counts?.length === grid.length,
    `${offsets?.length}/${counts?.length} of ${grid.length}`);
  // tiles are contiguous bare codestreams in row-major order starting at the
  // raw data offset (the thumbnail ends before the first tile)
  let off = offsets[0];
  let contiguous = true;
  let signatures = true;
  for (let i = 0; i < grid.length; i++) {
    if (offsets[i] !== off) contiguous = false;
    if (dng[offsets[i]] !== 0xff || dng[offsets[i] + 1] !== 0x0a) signatures = false;
    off += counts[i];
  }
  check(`${label}: tiles are contiguous FF 0A codestreams`, contiguous && signatures,
    `start=${offsets[0]} end=${off} dng.length=${dng.length}`);
  check(`${label}: file ends after the last tile`, off === dng.length, `${off} vs ${dng.length}`);

  const ratio = dng.length / rawBytes;
  // the lossless JPEG reference on the same content: lossy must beat it on
  // real-shaped content, lossless JXL is scored against it by the caller
  // (tiny images are header-dominated)
  let ljpegRatio = null;
  if (rawBytes >= 1 << 16) {
    ljpegRatio = encodeLosslessJPEG(pixels, { width: W, height: H, components: 3, predictor: 1 }).length / rawBytes;
    if (!lossless) {
      check(`${label}: smaller than the lossless-JPEG reference`, ratio < ljpegRatio,
        `${(ratio * 100).toFixed(1)}% vs LJPEG ${(ljpegRatio * 100).toFixed(1)}% of raw`);
    }
  }

  const raw = await FlashRaw.open(dng);
  try {
    check(`${label}: flashraw reports jpeg-xl compression`,
      raw.metadata.compression === 'jpeg-xl', String(raw.metadata.compression));
    const frame = await raw.decode({ backend: 'cpu', output: 'raw-u16', crop: 'active' });
    const decodeWarnings = frame.warnings ?? [];
    check(`${label}: decode without warnings`, decodeWarnings.length === 0,
      JSON.stringify(decodeWarnings).slice(0, 120));
    const data = frame.zeroCopy ? frame.detach() : frame.data;
    check(`${label}: decoded frame is full-size`, frame.width === W && frame.height === H,
      `${frame.width}×${frame.height}`);
    let maxDiff = 0, rmsDiff = 0;
    if (lossless) {
      // lossless JXL: bit-exact — the whole point of the mode
      let bad = 0;
      for (let i = 0; i < pixels.length; i++) if (data[i] !== pixels[i]) bad++;
      check(`${label}: lossless decode is bit-exact`, bad === 0,
        `diffs=${bad}, ${(ratio * 100).toFixed(1)}% of raw${ljpegRatio !== null ? ` (LJPEG ${(ljpegRatio * 100).toFixed(1)}%)` : ''}`);
    } else {
      // lossy: bounded error, not exactness. Calibrated max ≈0.5–0.9%W and rms
      // ≈0.15%W at the shipped distance; generous bounds leave room for decoder
      // (flashraw vs libjxl) rounding differences while still catching an
      // encoder-regression-level breakage.
      let sum2 = 0, overTol = 0;
      const tol = white * 0.01;
      for (let i = 0; i < pixels.length; i++) {
        const d = Math.abs(data[i] - pixels[i]);
        if (d > maxDiff) maxDiff = d;
        if (d > tol) overTol++;
        sum2 += d * d;
      }
      rmsDiff = Math.sqrt(sum2 / pixels.length);
      check(`${label}: max error ≤ 2% of white`, maxDiff <= white * 0.02,
        `maxDiff=${maxDiff} (${(maxDiff / white * 100).toFixed(2)}%W of ${white})`);
      check(`${label}: rms error ≤ 0.5% of white`, rmsDiff <= white * 0.005,
        `rms=${rmsDiff.toFixed(1)} (${(rmsDiff / white * 100).toFixed(3)}%W)`);
      check(`${label}: ≥99.9% of samples within 1% of white`, overTol / pixels.length < 0.001,
        `${overTol}/${pixels.length} over ${(tol).toFixed(0)}`);
    }
    return { dng, ratio, maxDiff, rmsDiff, ljpegRatio };
  } finally {
    raw.close();
  }
}

// ---- the shipped default: 1024 tiles with partial edges, multi-tile ----
{
  const W = 1300, H = 900; // 2 tiles: 1024×900 + 276×900 (partial edge column)
  const px = mkLinearRGB(W, H, { noise: 8, seed: 2 });
  await roundtrip(`default ${W}×${H} (2 tiles, partial edge column)`, px, LIN_META(W, H));
}
{
  const W = 2200, H = 1100; // 2 across × 2 down = 4 tiles, partial row+column
  const px = mkLinearRGB(W, H, { noise: 8, seed: 3 });
  await roundtrip(`default ${W}×${H} (4 tiles, partial edges)`, px, LIN_META(W, H));
}

// ---- single tile: TileOffsets is an inline LONG ----
{
  const W = 500, H = 400;
  const px = mkLinearRGB(W, H, { seed: 4 });
  await roundtrip(`single tile ${W}×${H}`, px, LIN_META(W, H));
}

// ---- degenerate shapes: 1 px wide / tall, single pixel ----
await roundtrip('1 px wide', mkLinearRGB(1, 40, { seed: 5 }), LIN_META(1, 40));
await roundtrip('1 px tall', mkLinearRGB(40, 1, { seed: 6 }), LIN_META(40, 1));
await roundtrip('single pixel', new Uint16Array([7, 8, 9]), LIN_META(1, 1));
await roundtrip('full-range image (white 65535)', (() => {
  const W = 300, H = 200;
  const px = new Uint16Array(W * H * 3);
  const rand = rng(7);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const i = (y * W + x) * 3;
    const tex = Math.round(500 * Math.sin(x * 0.21) * Math.cos(y * 0.17));
    for (let c = 0; c < 3; c++) {
      const grad = ((x / W) * 14000 + (y / H) * 9000) * (c === 1 ? 1.05 : c === 2 ? 0.9 : 1);
      px[i + c] = Math.max(0, Math.min(65535, Math.round(grad + tex + (rand() - 0.5) * 2 * 40)));
    }
  }
  return px;
})(), { ...LIN_META(300, 200), whiteLevel: 65535 });

// ---- distance scaling: same relative error budget at any white level ----
{
  const W = 300, H = 200;
  check('distance scales with the white level',
    jxlDistanceForWhite(16383) > jxlDistanceForWhite(4095)
      && jxlDistanceForWhite(4095) > jxlDistanceForWhite(1023)
      && jxlDistanceForWhite(65535) === 0.12,
    `4095→${jxlDistanceForWhite(4095).toFixed(4)}, 16383→${jxlDistanceForWhite(16383).toFixed(4)}, 65535→${jxlDistanceForWhite(65535)}`);
  for (const white of [1023, 4095, 16383, 65535]) {
    const px = mkLinearRGB(W, H, { white, noise: Math.max(2, Math.round(white * 0.002)), seed: white });
    const { maxDiff, rmsDiff } = await roundtrip(`white=${white} error budget`, px, { ...LIN_META(W, H), whiteLevel: white });
    check(`white=${white}: max error ≤ 1.5% of white`, maxDiff <= white * 0.015,
      `maxDiff=${maxDiff} (${(maxDiff / white * 100).toFixed(2)}%W)`);
  }
}

// ---- lossy quality presets: multipliers on the white-level-scaled distance.
// Differentiation is measured at white=16383, where the absolute distance is
// large enough for the encoder to respond; at 10–12-bit white levels all
// presets sit near the noise floor (measured: size/error move ≤10%). At
// 14-bit the encoder saturates on this smooth synthetic content below ×0.25
// (×0.125 and ×0.0625 come out byte-identical), so the two new presets are
// verified on the 16-bit ladder, where the base distance is clamped to 0.12
// and the full range still differentiates (real photographic content keeps
// differentiating at 14-bit too: an owl region measured 195 → 252 kB for
// ×0.125 → ×0.0625). ----
{
  check('quality multiplies the calibrated distance',
    jxlDistanceForWhite(4095, 0.5) === jxlDistanceForWhite(4095) / 2
      && jxlDistanceForWhite(4095, 0.25) === jxlDistanceForWhite(4095) / 4
      && jxlDistanceForWhite(4095, 0.125) === jxlDistanceForWhite(4095) / 8
      && jxlDistanceForWhite(65535, 0.5) === 0.06,
    `4095: ${jxlDistanceForWhite(4095).toFixed(4)} → ${[0.5, 0.25, 0.125].map((q) => jxlDistanceForWhite(4095, q).toFixed(4)).join(' / ')}`);
  const W = 800, H = 600, white = 16383;
  const px = mkLinearRGB(W, H, { noise: 6, white, seed: 15 });
  const runs = [];
  for (const q of [1, 0.5, 0.25]) {
    const { dng, maxDiff } = await roundtrip(`lossy quality ${q} (white=${white})`, px,
      { ...LIN_META(W, H), whiteLevel: white }, { compression: 'jxl', jxlQuality: q });
    runs.push({ q, len: dng.length, maxDiff });
  }
  const pct = (v) => (v / white * 100).toFixed(2);
  check('quality ladder tightens the error', runs[0].maxDiff > runs[1].maxDiff && runs[1].maxDiff >= runs[2].maxDiff,
    runs.map((r) => `q=${r.q}: max=${r.maxDiff} (${pct(r.maxDiff)}%W)`).join(', '));
  check('quality ladder grows the file', runs[0].len < runs[1].len && runs[1].len < runs[2].len,
    runs.map((r) => `q=${r.q}: ${(r.len / 1e3).toFixed(0)} kB`).join(', '));
  for (const [q, bound] of [[1, 0.007], [0.5, 0.005], [0.25, 0.004]]) {
    const r = runs.find((x) => x.q === q);
    check(`quality ${q}: max error ≤ ${(bound * 100).toFixed(1)}% of white`, r.maxDiff <= white * bound,
      `max=${r.maxDiff} (${pct(r.maxDiff)}%W)`);
  }
  // 16-bit white: the full ladder still differentiates (maxDiff is a
  // single-pixel statistic and noisy at the bottom, so rms is the criterion).
  const white16 = 65535;
  const px16 = mkLinearRGB(W, H, { noise: 6, white: white16 });
  const runs16 = [];
  for (const q of [0.25, 0.125]) {
    const { dng, rmsDiff } = await roundtrip(`lossy quality ${q} (white=${white16})`, px16,
      { ...LIN_META(W, H), whiteLevel: white16 }, { compression: 'jxl', jxlQuality: q });
    runs16.push({ q, len: dng.length, rmsDiff });
  }
  check('16-bit quality ladder keeps improving below High (the Maximum preset)',
    runs16.every((r, i) => i === 0 || (r.len > runs16[i - 1].len && r.rmsDiff < runs16[i - 1].rmsDiff)),
    runs16.map((r) => `q=${r.q}: ${(r.len / 1e3).toFixed(0)} kB rms=${r.rmsDiff.toFixed(2)}`).join(', '));
  let threw = null;
  try { await writeDNG(new Uint16Array(24), { ...LIN_META(2, 4) }, { thumbnail: null, compression: 'jxl', jxlQuality: 0 }); }
  catch (e) { threw = e; }
  check('jxlQuality 0 rejected', threw !== null, threw?.message);
  // quality is a lossy-only option: jxl-lossless must accept the null main.js sends
  const dngNullQ = await writeDNG(mkLinearRGB(64, 48, { seed: 30 }), LIN_META(64, 48), { thumbnail: null, compression: 'jxl-lossless', jxlQuality: null });
  check('jxl-lossless tolerates jxlQuality null (lossy-only option)', dngNullQ.length > 0, `${dngNullQ.length} B`);
}

// ---- lossless JXL: same tiled 52546 layout, bit-exact round trips ----
{
  const W = 1300, H = 900; // 2 tiles: 1024×900 + 276×900 (partial edge column)
  const px = mkLinearRGB(W, H, { noise: 8, seed: 2 });
  await roundtrip(`lossless ${W}×${H} (2 tiles, partial edge column)`, px, LIN_META(W, H), { compression: 'jxl-lossless' });
}
await roundtrip('lossless single tile', mkLinearRGB(500, 400, { seed: 4 }), LIN_META(500, 400), { compression: 'jxl-lossless' });
await roundtrip('lossless 1 px wide', mkLinearRGB(1, 40, { seed: 5 }), LIN_META(1, 40), { compression: 'jxl-lossless' });
await roundtrip('lossless single pixel', new Uint16Array([7, 8, 9]), LIN_META(1, 1), { compression: 'jxl-lossless' });
await roundtrip('lossless full-range image (white 65535)',
  mkLinearRGB(300, 200, { white: 65535, noise: 40, seed: 7 }), { ...LIN_META(300, 200), whiteLevel: 65535 },
  { compression: 'jxl-lossless' });

// ---- linear black-level baking (same convention as the LJPEG path) ----
{
  const W = 200, H = 150, BL = 1008;
  const src = mkLinearRGB(W, H, { seed: 11 });
  const px = new Uint16Array(src.length);
  for (let i = 0; i < src.length; i++) px[i] = src[i] + BL; // everything above black
  const dng = await writeDNG(px, { ...LIN_META(W, H), blackLevel: [BL, BL, BL], whiteLevel: 16383 }, { thumbnail: null, compression: 'jxl' });
  const dv = new DataView(dng.buffer, dng.byteOffset, dng.byteLength);
  const { raw: rawTags } = parseSubIfd(dv);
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
  try {
    const frame = await raw.decode({ backend: 'cpu', output: 'raw-u16', crop: 'active' });
    const data = frame.zeroCopy ? frame.detach() : frame.data;
    let max = 0;
    for (let i = 0; i < px.length; i++) {
      const d = Math.abs(data[i] - (px[i] - BL));
      if (d > max) max = d;
    }
    check('baked black: decoded samples ≈ source − black', max <= 16383 * 0.01, `maxDiff=${max}`);
  } finally {
    raw.close();
  }

  // and the lossless variant decodes EXACTLY to source − black (the bake is
  // byte-level: JXL lossless must round-trip the baked samples untouched)
  const dngLL = await writeDNG(px, { ...LIN_META(W, H), blackLevel: [BL, BL, BL], whiteLevel: 16383 }, { thumbnail: null, compression: 'jxl-lossless' });
  const rawLL = await FlashRaw.open(dngLL);
  try {
    const frame = await rawLL.decode({ backend: 'cpu', output: 'raw-u16', crop: 'active' });
    const data = frame.zeroCopy ? frame.detach() : frame.data;
    let bad = 0;
    for (let i = 0; i < px.length; i++) if (data[i] !== px[i] - BL) bad++;
    check('baked black (lossless): decoded samples are exactly source − black', bad === 0, `diffs=${bad}, ${dngLL.length} B`);
  } finally {
    rawLL.close();
  }
}

// ---- worker-parallel encoding is byte-identical to the sync path ----
{
  const W = 1300, H = 900;
  const px = mkLinearRGB(W, H, { seed: 12 });
  const d = jxlDistanceForWhite(4000);
  for (const [suffix, settings] of [['', { distance: d }], [' (lossless)', { lossless: true }]]) {
    const sync = await encodeJxlTilesParallel(px, { width: W, height: H, ...settings, workers: 0 });
    const par = await encodeJxlTilesParallel(px, { width: W, height: H, ...settings, workers: 3 });
    let same = sync.tiles.length === par.tiles.length;
    for (let i = 0; same && i < sync.tiles.length; i++) {
      const a = sync.tiles[i].bytes, b = par.tiles[i].bytes;
      if (a.length !== b.length) { same = false; break; }
      for (let j = 0; j < a.length; j++) if (a[j] !== b[j]) { same = false; break; }
    }
    check(`parallel tile encode (workers=3) is byte-identical${suffix}`, same, `${sync.tiles.length} tiles`);
  }
  // determinism: encoding the same tile twice produces the same bytes
  const tileBuf = px.subarray(0, 800 * 512 * 3);
  const again1 = await encodeJxlTile(tileBuf, { width: 800, height: 512, distance: d });
  const again2 = await encodeJxlTile(tileBuf, { width: 800, height: 512, distance: d });
  let det = again1.length === again2.length;
  for (let i = 0; det && i < again1.length; i++) if (again1[i] !== again2[i]) { det = false; break; }
  check('tile encode is deterministic (same input → same bytes)', det, `${again1.length} B`);
}

// ---- streamed OPFS path: byte-identical DNG to the resident path ----
{
  const W = 1300, H = 900;
  const px = mkLinearRGB(W, H, { noise: 8, seed: 13 });
  const meta = LIN_META(W, H);

  // in-memory OPFS-handle stand-in (createWritable / getFile contract)
  const makeHandle = () => {
    let chunks = [];
    return {
      async createWritable() {
        chunks = [];
        return {
          async write(c) { chunks.push(new Uint8Array(c)); }, // exact copy: view bounds must not matter
          async close() {},
        };
      },
      async getFile() { return new Blob(chunks); },
    };
  };
  const file = new Blob([px.buffer]);
  for (const mode of ['jxl', 'jxl-lossless']) {
    const resident = await writeDNG(px, meta, { thumbnail: null, compression: mode });
    const blob = await writeDNGFromOpfs(file, meta, { compression: mode, rawTempHandle: makeHandle(), thumbnail: false });
    const streamed = new Uint8Array(await blob.arrayBuffer());
    let same = streamed.length === resident.length;
    for (let i = 0; same && i < streamed.length; i++) {
      if (streamed[i] !== resident[i]) { same = false; break; }
    }
    check(`streamed (OPFS) DNG is byte-identical to the resident DNG (${mode})`, same,
      `${streamed.length} B vs ${resident.length} B`);

    // and the streamed file decodes within bounds too (decode the streamed one)
    const raw = await FlashRaw.open(streamed);
    try {
      const frame = await raw.decode({ backend: 'cpu', output: 'raw-u16', crop: 'active' });
      const data = frame.zeroCopy ? frame.detach() : frame.data;
      let max = 0;
      for (let i = 0; i < px.length; i++) { const d = Math.abs(data[i] - px[i]); if (d > max) max = d; }
      check(`streamed DNG decodes within the error budget (${mode})`,
        mode === 'jxl-lossless' ? max === 0 : max <= 4000 * 0.02, `maxDiff=${max}`);
    } finally {
      raw.close();
    }
  }
}

// ---- uncompressed / lossless modes are untouched by the jxl path ----
{
  const W = 200, H = 150;
  const px = mkLinearRGB(W, H, { seed: 14 });
  for (const [mode, wantTag, wantExact] of [['none', 1, true], ['ljpeg', 7, true]]) {
    const dng = await writeDNG(px, LIN_META(W, H), { thumbnail: null, compression: mode });
    const dv = new DataView(dng.buffer, dng.byteOffset, dng.byteLength);
    const { ifd0, raw: rawTags } = parseSubIfd(dv);
    const ver = inlineBytes4(dng, dv, ifd0.get(50706)).join('.');
    const raw = await FlashRaw.open(dng);
    try {
      const frame = await raw.decode({ backend: 'cpu', output: 'raw-u16', crop: 'active' });
      const data = frame.zeroCopy ? frame.detach() : frame.data;
      let bad = 0;
      for (let i = 0; i < px.length; i++) if (data[i] !== px[i]) bad++;
      check(`${mode} mode: Compression ${wantTag}, DNGVersion ${ver}, exact decode`,
        rawTags.get(259).value === wantTag && (mode === 'none' || ver === '1.4.0.0') && bad === 0,
        `${rawTags.get(259).value}, ${ver}, diffs=${bad}`);
    } finally {
      raw.close();
    }
  }
}

// ---- input validation ----
{
  let threw = null;
  try { await writeDNG(new Uint16Array(64), { width: 8, height: 8, blackLevel: 200, whiteLevel: 4000, cfa: [0, 1, 1, 2] }, { thumbnail: null, compression: 'jxl' }); }
  catch (e) { threw = e; }
  check('Bayer (non-linear) + jxl rejected', threw !== null, threw?.message);
  threw = null;
  try { await writeDNG(new Uint16Array(64), { width: 8, height: 8, blackLevel: 200, whiteLevel: 4000, cfa: [0, 1, 1, 2] }, { thumbnail: null, compression: 'jxl-lossless' }); }
  catch (e) { threw = e; }
  check('Bayer (non-linear) + jxl-lossless rejected', threw !== null, threw?.message);
  threw = null;
  try { await encodeJxlTile(new Uint16Array(6), { width: 2, height: 2, components: 3, distance: 0.05 }); }
  catch (e) { threw = e; }
  check('sample count mismatch rejected', threw !== null, threw?.message);
  threw = null;
  try { await encodeJxlTile(new Uint16Array(6), { width: 2, height: 1, components: 4, distance: 0.05 }); }
  catch (e) { threw = e; }
  check('component count outside 1/3 rejected', threw !== null, threw?.message);
  threw = null;
  try { await encodeJxlTile(new Uint16Array(6), { width: 2, height: 1, components: 3, distance: 0 }); }
  catch (e) { threw = e; }
  check('distance 0 without lossless rejected', threw !== null, threw?.message);
  threw = null;
  try { await writeDNG(new Uint16Array(6 * 3), { ...LIN_META(2, 3), linear: true }, { thumbnail: null, compression: 'deflate' }); }
  catch (e) { threw = e; }
  check("writeDNG compression 'deflate' rejected", threw !== null, threw?.message);
}

// ---- realistic image: ratio + timing sanity ----
{
  const W = 1300, H = 900;
  const px = mkLinearRGB(W, H, { noise: 10, seed: 15 });
  const t0 = performance.now();
  const { ratio, ljpegRatio } = await roundtrip(`${W}×${H} realistic image`, px, LIN_META(W, H));
  const ms = performance.now() - t0;
  check(`${W}×${H}: meaningful compression`, ratio < 0.5 && ratio < ljpegRatio,
    `${(ratio * 100).toFixed(1)}% of raw (LJPEG ${(ljpegRatio * 100).toFixed(1)}%)`);
  check(`${W}×${H}: encodes fast enough`, ms < 30000, `${ms.toFixed(0)} ms (write + flashraw decode)`);

  // lossless JXL: bit-exact AND smaller than the LJPEG encoding of the same
  // content (measured ~10–15% relative on merged-like content)
  const ll = await roundtrip(`${W}×${H} realistic image (lossless)`, px, LIN_META(W, H), { compression: 'jxl-lossless' });
  check(`${W}×${H}: lossless JXL beats lossless JPEG`, ll.ratio < ljpegRatio,
    `${(ll.ratio * 100).toFixed(1)}% of raw vs LJPEG ${(ljpegRatio * 100).toFixed(1)}%`);
}

console.log(failures === 0 ? '\nALL CHECKS PASSED' : `\n${failures} CHECK(S) FAILED`);
process.exit(failures === 0 ? 0 : 1);
