// Headless round-trip test: synthetic Bayer frame → writeDNG → flashraw (Node) → verify.
// Validates the minimal DNG writer and the flashraw integration without a browser.
// Run: node test/roundtrip.mjs

import { FlashRaw } from 'flashraw';
import { writeDNG } from '../src/dng_writer.js';
import { extractBlack4, extractBlackLevels, cfaToNumbers, pickColorMatrix } from '../src/raw.js';

const W = 64;
const H = 48;
const BLACK = [200, 204, 200, 206]; // R, G, G, B
const WHITE = 4000;

// synthetic Bayer gradient: value depends on channel and position, + black offset
const pixels = new Uint16Array(W * H);
const cfa = [0, 1, 1, 2]; // RGGB row-major
for (let y = 0; y < H; y++) {
  for (let x = 0; x < W; x++) {
    const cell = (y % 2) * 2 + (x % 2);
    const base = BLACK[cell];
    const signal = Math.min(WHITE - 1 - base, Math.round((x / W) * 1500 + (y / H) * 800));
    pixels[y * W + x] = base + signal;
  }
}

const dng = await writeDNG(pixels, {
  width: W,
  height: H,
  blackLevel: BLACK,
  whiteLevel: WHITE,
  cfa,
  colorMatrix: [0.9505, 0, -0.0006, 0.3181, 0.7288, 0.0248, 0.0447, -0.0178, 0.9622],
  orientation: 1,
  make: 'TestCam',
  model: 'PoC-1',
  whiteBalance: [2.1, 1, 1.9, 1],
  // burst-adjusted capture parameters (what main.js computes: Σ exposure, ISO/n)
  exif: {
    exposureTime: 0.032, // e.g. 8 × 1/250 s
    iso: 25,             // e.g. 200 / 8
    fNumber: 4,
    focalLength: 50,
    captureTime: '2024-06-01T12:00:00Z',
  },
});

let failures = 0;
const check = (label, ok, detail = '') => {
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${label}${detail ? ` — ${detail}` : ''}`);
  if (!ok) failures++;
};

// ---- structure sanity: parse the TIFF IFDs back ----
const dv = new DataView(dng.buffer, dng.byteOffset, dng.byteLength);
const parseIfd = (view, off) => {
  const tags = new Map();
  const n = view.getUint16(off, true);
  for (let i = 0; i < n; i++) {
    const e = off + 2 + i * 12;
    tags.set(view.getUint16(e, true), { type: view.getUint16(e + 2, true), count: view.getUint32(e + 4, true), value: view.getUint32(e + 8, true) });
  }
  return tags;
};
check('TIFF magic II*', dv.getUint16(0, true) === 0x4949 && dv.getUint16(2, true) === 42);
const ifdOff = dv.getUint32(4, true);
const tags = parseIfd(dv, ifdOff);
check('IFD0 entry count', tags.size >= 15, `${tags.size} entries`);

// IFD0 is the thumbnail (DNG spec): reduced-resolution uncompressed RGB
check('thumbnail NewSubfileType (254=1)', tags.get(254)?.value === 1);
check('thumbnail photometric RGB (262=2)', tags.get(262)?.value === 2);
check('thumbnail samples (277=3)', tags.get(277)?.value === 3);
const thumbW = tags.get(256).value, thumbH = tags.get(257).value;
check('thumbnail ≤ 256 px', thumbW <= 256 && thumbH <= 256, `${thumbW}x${thumbH}`);
check('thumbnail byte count = W*H*3', tags.get(279)?.value === thumbW * thumbH * 3,
  `${tags.get(279)?.value} vs ${thumbW * thumbH * 3}`);
const thumbOff = tags.get(273).value;
let thumbNonBlack = 0;
for (let i = 0; i < thumbW * thumbH; i++) {
  if (dng[thumbOff + i * 3] > 8 || dng[thumbOff + i * 3 + 1] > 8 || dng[thumbOff + i * 3 + 2] > 8) thumbNonBlack++;
}
check('thumbnail shows the gradient (non-black pixels)', thumbNonBlack > thumbW * thumbH * 0.3,
  `${thumbNonBlack}/${thumbW * thumbH} non-black`);

check('SubIFDs pointer present (330)', tags.has(330));
const rawOff = tags.get(330).value;
const rawTags = parseIfd(dv, rawOff);
check('raw SubIFD: CFA photometric (262=32803)', rawTags.get(262)?.value === 32803);
check('raw SubIFD: bits per sample (258=16)', rawTags.get(258)?.value === 16);
check('raw SubIFD: full resolution (254=0)', rawTags.get(254)?.value === 0);
check('raw SubIFD: Compression = 1 (uncompressed Bayer)', rawTags.get(259)?.value === 1, String(rawTags.get(259)?.value));
check('raw SubIFD: CFAPattern (33422)', rawTags.get(33422)?.count === 4);
check('raw dimensions match', rawTags.get(256)?.value === W && rawTags.get(257)?.value === H,
  `${rawTags.get(256)?.value}x${rawTags.get(257)?.value}`);
check('orientation (274=1) in both IFDs', tags.get(274)?.value === 1 && rawTags.get(274)?.value === 1);
check('DNGVersion (50706)', tags.get(50706)?.count === 4);
check('Make/Model tags present', tags.has(271) && tags.has(272));
check('Software tag (305)', tags.has(305));
check('DateTime tag (306)', tags.has(306));

// ---- EXIF sub-IFD: parse it back and verify burst-adjusted values ----
check('ExifIFDPointer present (34665)', tags.has(34665));
const exifOff = tags.get(34665).value;
const exifTags = parseIfd(dv, exifOff);
check('EXIF IFD entry count', exifTags.size >= 5, `${exifTags.size} entries`);
const readRational = (tag) => {
  const t = exifTags.get(tag);
  if (!t || t.type !== 5) return null;
  return dv.getUint32(t.value, true) / dv.getUint32(t.value + 4, true);
};
const exp = readRational(33434);
check('ExposureTime = total integration (0.032 s)', exp !== null && Math.abs(exp - 0.032) < 1e-9, `${exp} s`);
const fn = readRational(33437);
check('FNumber = 4.0', fn !== null && Math.abs(fn - 4) < 1e-9, `f/${fn}`);
const iso = exifTags.get(34855);
const isoVal = iso ? iso.value & 0xffff : null; // inline SHORT lives in the low half of the value field
check('ISOSpeedRatings = 25 (200/8)', isoVal === 25, String(isoVal));
const focal = readRational(37386);
check('FocalLength = 50 mm', focal !== null && Math.abs(focal - 50) < 1e-9, `${focal} mm`);
const dto = exifTags.get(36867);
const dtoStr = dto ? String.fromCharCode(...dng.subarray(dto.value, dto.value + dto.count)).replace(/\0$/, '') : null;
check('DateTimeOriginal = 2024:06:01 12:00:00', dtoStr === '2024:06:01 12:00:00', dtoStr);

// ---- flashraw round trip ----
const raw = await FlashRaw.open(dng);
const meta = raw.metadata;
check('layout is bayer', meta.layout === 'bayer', meta.layout);
check('dimensions', meta.width === W && meta.height === H, `${meta.width}x${meta.height} (raw ${meta.rawWidth}x${meta.rawHeight})`);
check('camera model', meta.camera?.make === 'TestCam' && meta.camera?.model === 'PoC-1');

// flashraw should surface the burst-adjusted exposure metadata it reads from our EXIF IFD
const ex = meta.exposure;
check('flashraw reads ExposureTime (total)', ex && Math.abs(ex.exposureTime - 0.032) < 1e-6,
  ex ? `${ex.exposureTime} s` : 'missing');
check('flashraw reads ISO (effective)', ex && ex.iso === 25, ex ? String(ex.iso) : 'missing');
check('flashraw reads FNumber', ex && Math.abs(ex.fNumber - 4) < 1e-6, ex ? `f/${ex.fNumber}` : 'missing');

const frame = await raw.decode({ backend: 'cpu', output: 'raw-u16', crop: 'active' });
check('frame dimensions', frame.width === W && frame.height === H, `${frame.width}x${frame.height}`);
check('frame channels', frame.channels === 1, `${frame.channels}`);
check('cfa pattern RGGB', frame.cfa?.pattern === 'RGGB', frame.cfa?.pattern);
check('black level values', JSON.stringify(frame.blackLevel?.values) === JSON.stringify(BLACK),
  JSON.stringify(frame.blackLevel?.values));
check('white level', JSON.stringify(frame.whiteLevel) === JSON.stringify([WHITE]), JSON.stringify(frame.whiteLevel));

const data = frame.zeroCopy ? frame.detach() : frame.data;
let maxDiff = 0;
let diffCount = 0;
for (let i = 0; i < W * H; i++) {
  const d = Math.abs(data[i] - pixels[i]);
  if (d > maxDiff) maxDiff = d;
  if (d !== 0) diffCount++;
}
check('pixels round-trip exactly', diffCount === 0, `maxDiff=${maxDiff}, diffs=${diffCount}/${W * H}`);

// ---- helper functions used by raw.js ----
const black4 = extractBlack4(frame.blackLevel, frame.origin, 'test');
check('extractBlack4 (origin 0,0)', JSON.stringify(black4) === JSON.stringify(BLACK), JSON.stringify(black4));
const black4Rot = extractBlack4(frame.blackLevel, { x: 1, y: 1 }, 'test');
check('extractBlack4 rotation (origin 1,1)', JSON.stringify(black4Rot) === JSON.stringify([206, 200, 204, 200]),
  JSON.stringify(black4Rot));
check('cfaToNumbers', JSON.stringify(cfaToNumbers(frame.cfa, 'test')) === JSON.stringify(cfa),
  JSON.stringify(cfaToNumbers(frame.cfa, 'test')));
const cm = pickColorMatrix(frame.colorMatrices, 'test');
check('colorMatrix extracted (9 values)', Array.isArray(cm) && cm.length === 9, cm ? `illuminant-based, [${cm.slice(0, 3).map((v) => v.toFixed(2))}…]` : 'null');

raw.close();

// ============================================================ X-Trans DNG
// The Fuji 6x6 CFA path: mosaic-pattern DNG (CFARepeatPatternDim [6,6], 36-entry
// CFAPattern, 36 per-position black levels) — same round-trip as the Bayer case.

// canonical X-Trans pattern (R=0 G=1 B=2), matching Burst Photo's prepare_texture_xtrans
const XT = [1,1,2,1,1,0, 2,0,1,0,2,1, 1,1,2,1,1,0, 1,1,0,1,1,2, 0,2,1,2,0,1, 1,1,0,1,1,2];
const XT_W = 96, XT_H = 72; // multiples of 12 (CFA cell + even pyramid level)
const XT_BLACK = new Array(36).fill(0).map((_, i) => 180 + 3 * i); // distinct per position
const XT_WHITE = 4000;

const xtPixels = new Uint16Array(XT_W * XT_H);
for (let y = 0; y < XT_H; y++) {
  for (let x = 0; x < XT_W; x++) {
    const cell = (y % 6) * 6 + (x % 6);
    const black = XT_BLACK[cell];
    const signal = Math.min(XT_WHITE - 1 - black, Math.round((x / XT_W) * 1300 + (y / XT_H) * 700));
    xtPixels[y * XT_W + x] = black + signal;
  }
}

const xtDng = await writeDNG(xtPixels, {
  width: XT_W,
  height: XT_H,
  blackLevel: XT_BLACK,
  whiteLevel: XT_WHITE,
  cfa: XT,
  colorMatrix: [0.9505, 0, -0.0006, 0.3181, 0.7288, 0.0248, 0.0447, -0.0178, 0.9622],
  orientation: 1,
  make: 'Fujifilm',
  model: 'X-T Probe',
  whiteBalance: [2.1, 1, 1.9, 1],
  exif: { exposureTime: 0.032, iso: 25, fNumber: 4, focalLength: 50, captureTime: '2024-06-01T12:00:00Z' },
});

const xdv = new DataView(xtDng.buffer, xtDng.byteOffset, xtDng.byteLength);
const xtIfdOff = xdv.getUint32(4, true);
const xtTags = parseIfd(xdv, xtIfdOff);
const xtRawTags = parseIfd(xdv, xtTags.get(330).value);
const readShorts = (view, tags, tag) => {
  const t = tags.get(tag);
  // SHORT values ≤ 2 entries live inline in the value field (little-endian u32/u16)
  if (t.count * 2 <= 4) {
    const v = t.count * 2 === 4 ? t.value : (t.value & 0xffff);
    return Array.from({ length: t.count }, (_, i) => (v >>> (i * 16)) & 0xffff);
  }
  return Array.from({ length: t.count }, (_, i) => view.getUint16(t.value + i * 2, true));
};
const readBytes = (view, tags, tag) => {
  const t = tags.get(tag);
  if (t.count <= 4) {
    return Array.from({ length: t.count }, (_, i) => (t.value >>> (i * 8)) & 0xff);
  }
  return Array.from({ length: t.count }, (_, i) => view.getUint8(t.value + i));
};
const readRationals = (view, tags, tag) => {
  const t = tags.get(tag);
  return Array.from({ length: t.count }, (_, i) =>
    view.getUint32(t.value + i * 8, true) / view.getUint32(t.value + i * 8 + 4, true));
};
check('X-Trans DNG: CFA photometric (262=32803)', xtRawTags.get(262)?.value === 32803);
check('X-Trans DNG: CFARepeatPatternDim [6,6]',
  JSON.stringify(readShorts(xdv, xtRawTags, 33421)) === JSON.stringify([6, 6]),
  JSON.stringify(readShorts(xdv, xtRawTags, 33421)));
check('X-Trans DNG: CFAPattern = the 36 canonical entries',
  JSON.stringify(readBytes(xdv, xtRawTags, 33422)) === JSON.stringify(XT));
check('X-Trans DNG: BlackLevelRepeatDim [6,6]',
  JSON.stringify(readShorts(xdv, xtRawTags, 50713)) === JSON.stringify([6, 6]));
const xtBl = readRationals(xdv, xtRawTags, 50714);
check('X-Trans DNG: 36 per-position black levels',
  xtBl.length === 36 && xtBl.every((v, i) => Math.abs(v - XT_BLACK[i]) < 1e-9),
  `${xtBl.length} entries`);
check('X-Trans DNG: WhiteLevel', xtRawTags.get(50717)?.value === XT_WHITE);
check('X-Trans DNG: thumbnail present', xtTags.get(262)?.value === 2);

const xtRaw = await FlashRaw.open(xtDng);
const xtMeta = xtRaw.metadata;
check('X-Trans DNG: flashraw sees layout x-trans', xtMeta.layout === 'x-trans', xtMeta.layout);
check('X-Trans DNG: 36-letter CFA pattern',
  xtMeta.cfa?.width === 6 && xtMeta.cfa?.height === 6 && xtMeta.cfa?.pattern?.length === 36,
  xtMeta.cfa?.pattern);
const xtFrame = await xtRaw.decode({ backend: 'cpu', output: 'raw-u16', crop: 'active' });
check('X-Trans DNG: frame dimensions', xtFrame.width === XT_W && xtFrame.height === XT_H,
  `${xtFrame.width}x${xtFrame.height}`);
check('X-Trans DNG: 6x6 black level values',
  JSON.stringify(xtFrame.blackLevel?.values) === JSON.stringify(XT_BLACK),
  JSON.stringify(xtFrame.blackLevel?.values).slice(0, 60) + '…');
const xtData = xtFrame.zeroCopy ? xtFrame.detach() : xtFrame.data;
let xtMaxDiff = 0, xtDiffs = 0;
for (let i = 0; i < XT_W * XT_H; i++) {
  const d = Math.abs(xtData[i] - xtPixels[i]);
  if (d > xtMaxDiff) xtMaxDiff = d;
  if (d !== 0) xtDiffs++;
}
check('X-Trans DNG: pixels round-trip exactly', xtDiffs === 0, `maxDiff=${xtMaxDiff}, diffs=${xtDiffs}/${XT_W * XT_H}`);

// raw.js helpers on the decoded X-Trans frame: cfaToNumbers + black-level extraction
const xtCfa = cfaToNumbers(xtMeta.cfa ?? xtFrame.cfa, 'test', 6);
check('X-Trans cfaToNumbers (mosaic 6)', JSON.stringify(xtCfa) === JSON.stringify(XT),
  JSON.stringify(xtCfa));
const xtBlack = extractBlackLevels(xtFrame.blackLevel, xtFrame.origin, 'test', 6);
check('X-Trans extractBlackLevels (origin 0,0)', JSON.stringify(xtBlack) === JSON.stringify(XT_BLACK));
const xtBlackRot = extractBlackLevels(xtFrame.blackLevel, { x: 2, y: 4 }, 'test', 6);
check('X-Trans extractBlackLevels rotation (origin 2,4)',
  xtBlackRot.every((v, i) => v === XT_BLACK[((4 + Math.floor(i / 6)) % 6) * 6 + ((2 + (i % 6)) % 6)]),
  JSON.stringify(xtBlackRot.slice(0, 8)));

// 1×1 black pattern (Nikon NEF): one level broadcast to every mosaic position,
// no warning — a burst must not emit one line per frame. Also: a 2×2 pattern
// tiles a 6×6 mosaic; genuinely unsupported shapes fall back to the mean and
// warn once per pattern shape, however many frames share it.
const bl1 = extractBlackLevels({ rows: 1, cols: 1, samples: 1, values: [1008], mean: 1008 }, { x: 3, y: 5 }, 'test');
check('1x1 black level broadcasts to mosaic²', JSON.stringify(bl1) === '[1008,1008,1008,1008]', JSON.stringify(bl1));
const blTiled = extractBlackLevels({ rows: 2, cols: 2, samples: 1, values: [10, 20, 30, 40], mean: 25 }, { x: 1, y: 1 }, 'test', 6);
check('2x2 black pattern tiles a 6x6 mosaic',
  blTiled[0] === 40 && blTiled[1] === 30 && blTiled[6] === 20 && blTiled[7] === 10 && blTiled[35] === 10,
  JSON.stringify(blTiled.slice(0, 8)));
{
  const origWarn = console.warn;
  let warns = 0;
  console.warn = () => { warns++; };
  const bad = { rows: 2, cols: 2, samples: 7, values: [], mean: 5 };
  const a = extractBlackLevels(bad, { x: 0, y: 0 }, 'frame-a');
  const b = extractBlackLevels(bad, { x: 0, y: 0 }, 'frame-b');
  console.warn = origWarn;
  check('unsupported black pattern warns once per shape',
    warns === 1 && a.every((v) => v === 5) && b.every((v) => v === 5),
    `warns=${warns} a=${JSON.stringify(a)}`);
}

// the in-app views develop the merged X-Trans DNG through flashraw — check the demosaic
// modes the app uses are accepted for X-Trans ('auto' thumbnails / 'bilinear' views)
for (const demosaic of ['half-size', 'bilinear', 'auto']) {
  const dev = await xtRaw.decode({ backend: 'cpu', output: 'rgba8', demosaic, whiteBalance: 'as-shot' });
  let lit = 0;
  for (let i = 0; i < dev.data.length; i += 4) if (dev.data[i] + dev.data[i + 1] + dev.data[i + 2] > 12) lit++;
  check(`X-Trans DNG: develops with demosaic ${demosaic}`, dev.width > 0 && lit > (dev.width * dev.height) / 2,
    `${dev.width}x${dev.height}, ${lit}/${dev.width * dev.height} lit`);
}
xtRaw.close();

// ============================================================ X-Trans thumbnail
// Regression for the embedded-thumbnail develop (writeDNG thumbnail:'auto'): it pools
// the mosaic down, writes a temp DNG and develops it. Two real-file bugs surfaced on
// Fuji RAFs (6246x4170):
//  1. the pool factor must round UP to a multiple of the mosaic cell — a non-multiple
//     (25 → 26) shifts the CFA phase every block and scrambles the pooled colors
//     (green crushed to ~13/255, purple mush);
//  2. flashraw's 'half-size' demosaic is Bayer-specific — on X-Trans it leaves the
//     CFA visible as a period-3 dot lattice (G−R swings >100 levels across (x%3,y%3)
//     phases) even though the channel MEANS look sane, so X-Trans develops with 'auto'.
// The frame below is wide enough that the raw pool factor f = ceil(W/256) = 7 is NOT a
// multiple of 6 — exactly the input that broke.
const XT2_W = 1548, XT2_H = 1032; // multiples of 12, W/256 ≈ 6.05
const xt2Pixels = new Uint16Array(XT2_W * XT2_H);
for (let y = 0; y < XT2_H; y++) {
  for (let x = 0; x < XT2_W; x++) {
    const cell = (y % 6) * 6 + (x % 6);
    const signal = Math.min(XT_WHITE - 1 - XT_BLACK[cell], Math.round((x / XT2_W) * 1300 + (y / XT2_H) * 700));
    xt2Pixels[y * XT2_W + x] = XT_BLACK[cell] + signal;
  }
}
const xt2Dng = await writeDNG(xt2Pixels, {
  width: XT2_W, height: XT2_H, blackLevel: XT_BLACK, whiteLevel: XT_WHITE, cfa: XT,
  colorMatrix: [0.9505, 0, -0.0006, 0.3181, 0.7288, 0.0248, 0.0447, -0.0178, 0.9622],
  // no whiteBalance here: an invented WB + an invented camera matrix trips a flashraw
  // bug in its generic (unknown-camera) develop path (green channel clamps to 0) that
  // real files — real matrix, real make/model — don't hit, and channel balance is what
  // this section asserts
  orientation: 1, make: 'Fujifilm', model: 'X-T Probe',
  exif: { exposureTime: 0.032, iso: 25, captureTime: '2024-06-01T12:00:00Z' },
});
{
  const dv2 = new DataView(xt2Dng.buffer, xt2Dng.byteOffset, xt2Dng.byteLength);
  const ifd0 = parseIfd(dv2, dv2.getUint32(4, true));
  const tw = ifd0.get(256).value, th = ifd0.get(257).value;
  const strip = ifd0.get(273).value, len = ifd0.get(279).value;
  const rgb = xt2Dng.subarray(strip, strip + len);
  check('X-Trans thumbnail: dims within the DNG-spec 256-px IFD0 limit',
    tw <= 256 && th <= 256, `${tw}x${th}`);
  const means = [0, 0, 0];
  for (let i = 0; i < rgb.length; i += 3) { means[0] += rgb[i]; means[1] += rgb[i + 1]; means[2] += rgb[i + 2]; }
  const nPx = tw * th;
  for (let c = 0; c < 3; c++) means[c] /= nPx;
  const mn = Math.min(...means), mx = Math.max(...means);
  // the scene is a colorless diagonal ramp: a correct develop gives near-equal channels
  // (the broken pool factor produced G≈13 vs B≈163 — ratio ~12)
  check('X-Trans thumbnail: channel means balanced, none crushed',
    mn > 15 && mx / mn < 2.5, `R=${means[0].toFixed(1)} G=${means[1].toFixed(1)} B=${means[2].toFixed(1)}`);
  // the half-size lattice has sane MEANS but wrong per-phase colors — needs a spatial check
  const gr = Array.from({ length: 9 }, () => 0), gb = Array.from({ length: 9 }, () => 0), nPh = Array.from({ length: 9 }, () => 0);
  for (let y = 0; y < th; y++) for (let x = 0; x < tw; x++) {
    const i = (y * tw + x) * 3, ph = (y % 3) * 3 + (x % 3);
    gr[ph] += rgb[i + 1] - rgb[i]; gb[ph] += rgb[i + 1] - rgb[i + 2]; nPh[ph]++;
  }
  const spread = (a) => Math.max(...a.map((v, i) => v / nPh[i])) - Math.min(...a.map((v, i) => v / nPh[i]));
  check('X-Trans thumbnail: no residual CFA dot lattice',
    spread(gr) < 25 && spread(gb) < 25,
    `G-R phase spread ${spread(gr).toFixed(1)}, G-B ${spread(gb).toFixed(1)} (broken half-size: >100)`);
}

// ============================================================ linear DNG
// The super-resolution merge outputs full RGB — written as a linear DNG
// (PhotometricInterpretation 34892 LinearRaw, interleaved 16-bit RGB). Same
// round-trip as above: our writer → flashraw decode → exact pixels + metadata.

const rgbPixels = new Uint16Array(W * H * 3);
for (let y = 0; y < H; y++) {
  for (let x = 0; x < W; x++) {
    const i = (y * W + x) * 3;
    rgbPixels[i] = BLACK[0] + Math.round((x / W) * 1500);
    rgbPixels[i + 1] = BLACK[1] + Math.round(((x + y) / (W + H)) * 1500);
    rgbPixels[i + 2] = BLACK[3] + Math.round((y / H) * 1200);
  }
}
const SR_BLACK = [200, 203, 205]; // R, G (avg of the two greens), B
const linDng = await writeDNG(rgbPixels, {
  width: W,
  height: H,
  blackLevel: SR_BLACK,
  linear: true,
  whiteLevel: WHITE,
  colorMatrix: [0.9505, 0, -0.0006, 0.3181, 0.7288, 0.0248, 0.0447, -0.0178, 0.9622],
  orientation: 1,
  make: 'TestCam',
  model: 'PoC-SR',
  whiteBalance: [2.1, 1, 1.9, 1],
  exif: { exposureTime: 0.032, iso: 25, fNumber: 4, focalLength: 50, captureTime: '2024-06-01T12:00:00Z' },
});

const ldv = new DataView(linDng.buffer, linDng.byteOffset, linDng.byteLength);
const linIfdOff = ldv.getUint32(4, true);
const linTags = parseIfd(ldv, linIfdOff);
const linRawTags = parseIfd(ldv, linTags.get(330).value);
check('linear DNG: raw photometric LinearRaw (262=34892)', linRawTags.get(262)?.value === 34892, String(linRawTags.get(262)?.value));
check('linear DNG: samples per pixel 3', linRawTags.get(277)?.value === 3);
check('linear DNG: BitsPerSample [16,16,16]', linRawTags.get(258)?.count === 3, `count ${linRawTags.get(258)?.count}`);
check('linear DNG: no CFAPattern tag', !linRawTags.has(33422));
check('linear DNG: compression 7 (lossless JPEG)', linRawTags.get(259)?.value === 7, String(linRawTags.get(259)?.value));
const linStripOff = linRawTags.get(273)?.value, linStripLen = linRawTags.get(279)?.value;
check('linear DNG: strip is a lossless JPEG stream, smaller than raw',
  linDng[linStripOff] === 0xff && linDng[linStripOff + 1] === 0xd8
  && linDng[linStripOff + linStripLen - 2] === 0xff && linDng[linStripOff + linStripLen - 1] === 0xd9
  && linStripLen < W * H * 6,
  `${linStripLen} B vs ${(W * H * 6)} raw`);
check('linear DNG: thumbnail still present', linTags.get(262)?.value === 2);

const linRaw = await FlashRaw.open(linDng);
const linMeta = linRaw.metadata;
check('linear DNG: flashraw sees a non-Bayer layout', linMeta.layout !== 'bayer', linMeta.layout);
check('linear DNG: camera model', linMeta.camera?.model === 'PoC-SR');
const linFrame = await linRaw.decode({ backend: 'cpu', output: 'raw-u16', crop: 'active' });
check('linear DNG: frame dimensions', linFrame.width === W && linFrame.height === H, `${linFrame.width}x${linFrame.height}`);
check('linear DNG: 3 channels', linFrame.channels === 3, String(linFrame.channels));
check('linear DNG: white level', JSON.stringify(linFrame.whiteLevel) === JSON.stringify([WHITE]), JSON.stringify(linFrame.whiteLevel));
const linData = linFrame.zeroCopy ? linFrame.detach() : linFrame.data;
let linMaxDiff = 0;
let linDiffCount = 0;
for (let i = 0; i < W * H * 3; i++) {
  const d = Math.abs(linData[i] - rgbPixels[i]);
  if (d > linMaxDiff) linMaxDiff = d;
  if (d !== 0) linDiffCount++;
}
check('linear DNG: pixels round-trip exactly', linDiffCount === 0, `maxDiff=${linMaxDiff}, diffs=${linDiffCount}/${W * H * 3}`);

// the in-app merged view develops the same bytes with white balance + sRGB
// (developBayer passes demosaic 'auto' for linear payloads — verify it is accepted)
const linDev = await linRaw.decode({ backend: 'cpu', output: 'rgba8', whiteBalance: 'as-shot', demosaic: 'auto' });
check('linear DNG: develops to display RGB', linDev.width === W && linDev.height === H && linDev.data.length === W * H * 4,
  `${linDev.width}x${linDev.height}, ${linDev.data?.length} samples`);
let linDevLit = 0;
for (let i = 0; i < linDev.data.length; i += 4) if (linDev.data[i] + linDev.data[i + 1] + linDev.data[i + 2] > 12) linDevLit++;
check('linear DNG: developed thumbnail is non-black', linDevLit > (W * H) / 2, `${linDevLit}/${W * H} lit`);
linRaw.close();

console.log(failures === 0 ? '\nALL CHECKS PASSED' : `\n${failures} CHECK(S) FAILED`);
process.exit(failures === 0 ? 0 : 1);
