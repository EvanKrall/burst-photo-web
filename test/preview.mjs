// Thumbnail + flashraw develop checks: our merged DNG's embedded thumbnail (what
// macOS Finder uses for file icons) is developed through the same flashraw chain
// as the in-app views, and the DNG itself develops to a correct image.
// Run: node test/preview.mjs

import { writeDNG } from '../src/dng_writer.js';
import { FlashRaw } from 'flashraw';
import { decodeRaw, developBayer, rotateMosaicData, transformMosaicPattern, transformOrientationBox } from '../src/raw.js';

let failures = 0;
const check = (label, ok, detail = '') => {
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${label}${detail ? ` — ${detail}` : ''}`);
  if (!ok) failures++;
};

const W = 64, H = 64, BLACK = [64, 64, 64, 64], WHITE = 1023;

// Build a CFA frame from scene signals in *scene RGB* (rSig/gSig/bSig), simulating
// a camera whose color channels have the given sensitivity ratios (sig per channel).
const mkScene = (cfa, rSig, gSig, bSig) => {
  const data = new Uint16Array(W * H);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const cell = (y % 2) * 2 + (x % 2);
      const color = cfa[cell]; // 0=R, 1=G, 2=B
      const sig = color === 0 ? rSig : color === 2 ? bSig : gSig;
      data[y * W + x] = BLACK[cell] + sig;
    }
  }
  return data;
};

const meta = {
  width: W, height: H, blackLevel: BLACK, whiteLevel: WHITE,
  cfa: [0, 1, 1, 2], whiteBalance: [2.1, 1, 1.9, 1],
};

// ---- end-to-end: red scene merged Bayer → DNG (with embedded thumbnail) ----
const dngBytes = await writeDNG(mkScene(meta.cfa, 400, 100, 60), meta);

// ---- embedded thumbnail: IFD0 is a reduced-resolution RGB image (DNG spec),
// developed through the flashraw chain — this is what macOS Finder shows ----
const dv = new DataView(dngBytes.buffer, dngBytes.byteOffset, dngBytes.byteLength);
const ifdOff = dv.getUint32(4, true);
const tags = new Map();
const nEntries = dv.getUint16(ifdOff, true);
for (let i = 0; i < nEntries; i++) {
  const e = ifdOff + 2 + i * 12;
  tags.set(dv.getUint16(e, true), { type: dv.getUint16(e + 2, true), count: dv.getUint32(e + 4, true), value: dv.getUint32(e + 8, true) });
}
const tw = tags.get(256).value, th = tags.get(257).value;
check('thumbnail NewSubfileType (254=1)', tags.get(254)?.value === 1);
check('thumbnail photometric RGB (262=2)', tags.get(262)?.value === 2);
check('thumbnail dims ≤ 256 px', tw <= 256 && th <= 256, `${tw}x${th}`);
check('thumbnail byte count = W*H*3', tags.get(279)?.value === tw * th * 3,
  `${tags.get(279)?.value} vs ${tw * th * 3}`);
const thumbOff = tags.get(273).value;
const tm = [0, 0, 0];
for (let i = 0; i < tw * th; i++) {
  tm[0] += dngBytes[thumbOff + i * 3];
  tm[1] += dngBytes[thumbOff + i * 3 + 1];
  tm[2] += dngBytes[thumbOff + i * 3 + 2];
}
const tn = tw * th;
const [tr, tg, tb] = [tm[0] / tn, tm[1] / tn, tm[2] / tn];
check('embedded thumbnail red-dominant (flashraw develop: WB+matrix)', tr > tg * 1.5 && tr > tb * 1.5,
  `mean rgb(${tr.toFixed(0)},${tg.toFixed(0)},${tb.toFixed(0)})`);
check('embedded thumbnail bright (sRGB-encoded)', tr > 170, `R=${tr.toFixed(0)}`);

// ---- end-to-end: flashraw develops OUR merged DNG (the browser preview path) ----
const rawDev = await FlashRaw.open(dngBytes);
try {
  const asShot = rawDev.metadata.dng?.asShotNeutral;
  check('AsShotNeutral tag present in written DNG',
    Array.isArray(asShot) && asShot.length === 3,
    asShot ? JSON.stringify(asShot.map((v) => +v.toFixed(3))) : String(asShot));
  check('AsShotNeutral ≈ [0.48, 1, 0.53]',
    asShot && Math.abs(asShot[0] - 1 / 2.1) < 1e-3 && Math.abs(asShot[1] - 1) < 1e-3 && Math.abs(asShot[2] - 1 / 1.9) < 1e-3,
    asShot ? JSON.stringify(asShot.map((v) => +v.toFixed(3))) : String(asShot));

  const dev = await rawDev.decode({ backend: 'cpu', output: 'rgba8', demosaic: 'half-size', whiteBalance: 'as-shot' });
  check('developed dimensions (half-size)', dev.width === W / 2 && dev.height === H / 2, `${dev.width}x${dev.height}`);
  const [dr, dg, db] = [dev.data[0], dev.data[1], dev.data[2]];
  check('developed red scene is red-dominant (demosaic+WB+matrix)', dr > dg * 1.5 && dr > db * 1.5,
    `rgb(${dr},${dg},${db})`);
  check('developed red scene is bright (sRGB-encoded)', dr > 170, `R=${dr}`);
} finally {
  rawDev.close();
}

// ---- EXIF orientation: pure pixel/pattern/box transforms (all 8 codes) ----
// Asymmetric 5x3 buffer, value = y*10+x, so every destination pixel identifies
// its source pixel. Expected layouts follow the EXIF definitions directly
// (6 = rotate 90 CW, 8 = rotate 270 CW, 5 = transpose, 7 = anti-transpose).
{
  const SW = 5, SH = 3;
  const src = new Uint16Array(SW * SH);
  for (let y = 0; y < SH; y++) for (let x = 0; x < SW; x++) src[y * SW + x] = y * 10 + x;
  const expected = {
    1: [0, 1, 2, 3, 4, 10, 11, 12, 13, 14, 20, 21, 22, 23, 24],
    2: [4, 3, 2, 1, 0, 14, 13, 12, 11, 10, 24, 23, 22, 21, 20],
    3: [24, 23, 22, 21, 20, 14, 13, 12, 11, 10, 4, 3, 2, 1, 0],
    4: [20, 21, 22, 23, 24, 10, 11, 12, 13, 14, 0, 1, 2, 3, 4],
    5: [0, 10, 20, 1, 11, 21, 2, 12, 22, 3, 13, 23, 4, 14, 24],
    6: [20, 10, 0, 21, 11, 1, 22, 12, 2, 23, 13, 3, 24, 14, 4],
    7: [24, 14, 4, 23, 13, 3, 22, 12, 2, 21, 11, 1, 20, 10, 0],
    8: [4, 14, 24, 3, 13, 23, 2, 12, 22, 1, 11, 21, 0, 10, 20],
  };
  for (const [code, want] of Object.entries(expected)) {
    const r = rotateMosaicData(src, SW, SH, Number(code));
    const swap = Number(code) >= 5;
    check(`orientation ${code}: pixels`, JSON.stringify([...r.data]) === JSON.stringify(want),
      `${r.width}x${r.height} [${[...r.data].join(',')}]`);
    check(`orientation ${code}: dims`, r.width === (swap ? SH : SW) && r.height === (swap ? SW : SH),
      `${r.width}x${r.height}`);
  }
  // Pattern permutation: distinct cell values [10,20,30,40] at cells
  // (0,0),(1,0),(0,1),(1,1) of a 64x32 (even x even) source.
  check('orientation 8 pattern permutation',
    JSON.stringify(transformMosaicPattern([10, 20, 30, 40], 64, 32, 2, 8)) === '[20,40,10,30]');
  check('orientation 6 pattern permutation',
    transformMosaicPattern([10, 20, 30, 40], 64, 32, 2, 6).join(',') === '30,10,40,20',
    transformMosaicPattern([10, 20, 30, 40], 64, 32, 2, 6).join(','));
  // Normalized box transforms (sensor -> display): (u,v) per code, corners min/max
  const roi = { x0: 0.1, y0: 0.2, x1: 0.3, y1: 0.4 };
  const approxBox = (b, want) => ['x0', 'y0', 'x1', 'y1'].every((k) => Math.abs(b[k] - want[k]) < 1e-9);
  check('orientation 8 box -> display', approxBox(transformOrientationBox(roi, 8), { x0: 0.2, y0: 0.7, x1: 0.4, y1: 0.9 }),
    JSON.stringify(transformOrientationBox(roi, 8)));
  check('orientation 6 box -> display', approxBox(transformOrientationBox(roi, 6), { x0: 0.6, y0: 0.1, x1: 0.8, y1: 0.3 }),
    JSON.stringify(transformOrientationBox(roi, 6)));
  check('orientation 3 box -> display', approxBox(transformOrientationBox(roi, 3), { x0: 0.7, y0: 0.6, x1: 0.9, y1: 0.8 }),
    JSON.stringify(transformOrientationBox(roi, 3)));
}

// ---- EXIF orientation: decodeRaw rotates the mosaic (Fuji-style portrait) ----
// flashraw resolves a DNG's orientation from IFD0, so patch the written DNG's
// IFD0 Orientation tag to 6 / 8 (what a camera DNG carries) and decode through
// the app path: the frame must come back display-oriented (dims swapped,
// orientation 1) with CFA/black patterns permuted to match, and develop
// upright (quadrant brightness ordering follows the rotation).
{
  const OW = 64, OH = 32;
  const quadrantValue = (x, y) => (y < OH / 2 ? (x < OW / 2 ? 8000 : 24000) : (x < OW / 2 ? 40000 : 56000));
  const odata = new Uint16Array(OW * OH);
  for (let y = 0; y < OH; y++) for (let x = 0; x < OW; x++) odata[y * OW + x] = quadrantValue(x, y);
  const ometa = {
    width: OW, height: OH, blackLevel: [100, 200, 300, 400], whiteLevel: 65535,
    cfa: [0, 1, 1, 2], whiteBalance: [1, 1, 1, 1],
    colorMatrix: [1, 0, 0, 0, 1, 0, 0, 0, 1],
  };
  const patchIfd0Orientation = (bytes, code) => {
    const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const ifdOff = dv.getUint32(4, true);
    const n = dv.getUint16(ifdOff, true);
    for (let i = 0; i < n; i++) {
      const e = ifdOff + 2 + i * 12;
      if (dv.getUint16(e, true) === 274) { dv.setUint16(e + 8, code, true); return; }
    }
    throw new Error('IFD0 Orientation tag not found');
  };
  const cornerMeans = (rgba, w, h) => {
    const mean = (xa, ya) => {
      let s = 0;
      for (let y = ya; y < ya + 3; y++) for (let x = xa; x < xa + 3; x++) s += rgba[(y * w + x) * 4];
      return s / 9;
    };
    return { TL: mean(1, 1), TR: mean(w - 4, 1), BL: mean(1, h - 4), BR: mean(w - 4, h - 4) };
  };
  // Expected display-quadrant brightness order, from the src quadrants
  // TL=8000 TR=24000 BL=40000 BR=56000 under each rotation.
  const cases = [
    { code: 6, cfa: '1,0,2,1', black: '300,100,400,200', order: ['BL', 'TL', 'BR', 'TR'] },
    { code: 8, cfa: '1,2,0,1', black: '200,400,100,300', order: ['TR', 'BR', 'TL', 'BL'] },
  ];
  for (const { code, cfa, black, order } of cases) {
    const bytes = await writeDNG(odata, { ...ometa, orientation: code }, { thumbnail: null });
    patchIfd0Orientation(bytes, code);
    const frame = await decodeRaw(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength), `orient${code}.dng`);
    check(`orientation ${code}: decodeRaw dims swapped (portrait)`,
      frame.width === OH && frame.height === OW, `${frame.width}x${frame.height}`);
    check(`orientation ${code}: frame is display-oriented (orientation 1, sensorOrientation ${code})`,
      frame.orientation === 1 && frame.sensorOrientation === code,
      `orientation=${frame.orientation} sensorOrientation=${frame.sensorOrientation}`);
    check(`orientation ${code}: CFA pattern permuted`, frame.cfa.join(',') === cfa, frame.cfa.join(','));
    check(`orientation ${code}: black levels permuted`, frame.blackLevel.join(',') === black, frame.blackLevel.join(','));
    const dev = await developBayer(frame, { demosaic: 'half-size' });
    const means = cornerMeans(dev.rgba, dev.width, dev.height);
    const sorted = Object.entries(means).sort((a, b) => b[1] - a[1]).map(([k]) => k).join('>');
    check(`orientation ${code}: developed view upright (quadrants ${order.join('>')})`,
      dev.width === OH / 2 && dev.height === OW / 2 && sorted === order.join('>'),
      `${dev.width}x${dev.height} ${JSON.stringify(means)}`);
  }
}

// ---- portrait frame thumbnail: pooling follows the long side ----
// A display-oriented portrait frame (32x2048) must embed a thumbnail within
// the 256px IFD0 limit on BOTH dims (factor from height, not width).
{
  const TW = 32, TH = 2048;
  const tdata = new Uint16Array(TW * TH);
  for (let y = 0; y < TH; y++) for (let x = 0; x < TW; x++) tdata[y * TW + x] = 8000 + (y % 97) * 100;
  const dng = await writeDNG(tdata, {
    width: TW, height: TH, blackLevel: [0, 0, 0, 0], whiteLevel: 65535,
    cfa: [0, 1, 1, 2], whiteBalance: [1, 1, 1, 1],
    colorMatrix: [1, 0, 0, 0, 1, 0, 0, 0, 1], orientation: 1,
  });
  const dv = new DataView(dng.buffer, dng.byteOffset, dng.byteLength);
  const ifdOff = dv.getUint32(4, true);
  const tags = new Map();
  const nEntries = dv.getUint16(ifdOff, true);
  for (let i = 0; i < nEntries; i++) {
    const e = ifdOff + 2 + i * 12;
    tags.set(dv.getUint16(e, true), dv.getUint32(e + 8, true));
  }
  const tw = tags.get(256), th = tags.get(257);
  check('portrait thumbnail within 256px on both dims', tw <= 256 && th <= 256 && th > tw, `${tw}x${th}`);
}

console.log(failures === 0 ? '\nALL CHECKS PASSED' : `\n${failures} CHECK(S) FAILED`);
process.exit(failures === 0 ? 0 : 1);
