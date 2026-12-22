// downsampleRGBA/downsampleU16 partition checks: the cells must cover the WHOLE
// source. Integer cell sizes once dropped the right/bottom remainder (a 6064-wide
// develop pooled to a 1552-wide target covered only 77% — the photo views showed
// the top-left ~2/3 of the image, scaled up).
import { downsampleRGBA, downsampleU16, lumaEdgeBitmap, referenceHfBitmap, warpRgbaWindow, medoidShift } from '../src/viz.js';

let failures = 0;
const check = (label, ok, detail = '') => {
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${label}${detail ? ` — ${detail}` : ''}`);
  if (!ok) failures++;
};

// wide source, fractional ratio (like a full-res develop → pane-sized target)
const W = 155, H = 103; // ratio 155/59 ≈ 2.63 — floor() would cover 82%
const rgba = new Uint8ClampedArray(W * H * 4);
for (let i = 0; i < W * H; i++) {
  rgba[i * 4] = 255; // all pixels lit in red
}

// one-hot at the very last pixel (bottom-right) — must land in the last output cell
const last = new Uint8ClampedArray(W * H * 4);
last[(W * H - 1) * 4] = 255;
const outLast = downsampleRGBA(last, W, H, 59, 41);
check('downsampleRGBA: last source pixel reaches the last output cell',
  outLast.rgba[(outLast.rgba.length - 4)] > 0,
  `last-cell red=${outLast.rgba[outLast.rgba.length - 4]}`);

// one-hot at the very first pixel — must land in the first output cell
const first = new Uint8ClampedArray(W * H * 4);
first[0] = 255; // pixel (0,0), red channel
const outFirst = downsampleRGBA(first, W, H, 59, 41);
check('downsampleRGBA: first source pixel reaches the first output cell',
  outFirst.rgba[0] > 0, `first-cell red=${outFirst.rgba[0]}`);

// mean is exact: every-lit source pools to fully-lit output (each cell's mean of 255s)
const outAll = downsampleRGBA(rgba, W, H, 59, 41);
let allLit = true;
for (let i = 0; i < outAll.rgba.length; i += 4) {
  if (outAll.rgba[i] !== 255) { allLit = false; break; }
}
check('downsampleRGBA: constant source pools to the same constant', allLit);

// alpha stays opaque, dims echo the request
check('downsampleRGBA: output dims + opaque alpha',
  outAll.width === 59 && outAll.height === 41 && outAll.rgba[3] === 255);

// u16 twin: same one-hot checks on the merged-view gray path
const u16Last = new Uint16Array(W * H);
u16Last[W * H - 1] = 1000;
const outU16 = downsampleU16(u16Last, W, H, 59, 41);
check('downsampleU16: last source pixel reaches the last output cell',
  outU16[outU16.length - 1] > 0, `last-cell=${outU16[outU16.length - 1].toFixed(1)}`);

// upsampling degenerates to nearest (out > in: 4x4 → 8x8 keeps pixel corners)
const small = new Uint8ClampedArray(4 * 4 * 4);
small[0] = 10; small[1] = 20; small[2] = 30; // pixel (0,0) teal-ish
const up = downsampleRGBA(small, 4, 4, 8, 8);
check('downsampleRGBA: upsampling is nearest-neighbor',
  up.rgba[0] === 10 && up.rgba[1] === 20 && up.rgba[2] === 30,
  `corner=[${up.rgba[0]},${up.rgba[1]},${up.rgba[2]}]`);

// lumaEdgeBitmap (inspector reference-edges overlay): a hard vertical step
// edge lights up exactly at the boundary, flat areas stay transparent
{
  const EW = 16, EH = 8;
  const step = new Uint8ClampedArray(EW * EH * 4);
  for (let y = 0; y < EH; y++) {
    for (let x = 0; x < EW; x++) {
      const o = 4 * (y * EW + x);
      const v = x < EW / 2 ? 0 : 255;
      step[o] = step[o + 1] = step[o + 2] = v; step[o + 3] = 255;
    }
  }
  const eb = lumaEdgeBitmap(step, EW, EH);
  const alphaAt = (x, y) => eb.rgba[4 * (y * EW + x) + 3];
  check('lumaEdgeBitmap: step boundary masks the source image (RGB preserved, flat areas transparent)',
    eb.width === EW && eb.height === EH
    && alphaAt(EW / 2 - 1, 3) > 200 && alphaAt(EW / 2, 3) > 200
    && eb.rgba[4 * (3 * EW + EW / 2 - 1)] === 0 && eb.rgba[4 * (3 * EW + EW / 2)] === 255
    && alphaAt(1, 3) === 0 && alphaAt(EW - 2, 3) === 0,
    `left=${alphaAt(EW / 2 - 1, 3)} right=${alphaAt(EW / 2, 3)} flat=${alphaAt(1, 3)}/${alphaAt(EW - 2, 3)}`);
  const flat = lumaEdgeBitmap(new Uint8ClampedArray(EW * EH * 4).fill(128), EW, EH);
  let anyAlpha = false;
  for (let i = 3; i < flat.rgba.length; i += 4) if (flat.rgba[i] !== 0) { anyAlpha = true; break; }
  check('lumaEdgeBitmap: a constant image has no edges', !anyAlpha);
}

// referenceHfBitmap (inspector "reference HF" overlay): alpha = magnitude of
// (image − 2px Gaussian blur). Flat and smoothly-linear areas are transparent,
// a hard step / 1px checkerboard is opaque.
{
  const EW = 32, EH = 16;
  const mk = (fn) => {
    const img = new Uint8ClampedArray(EW * EH * 4);
    for (let y = 0; y < EH; y++) {
      for (let x = 0; x < EW; x++) {
        const o = 4 * (y * EW + x);
        const v = fn(x, y);
        img[o] = img[o + 1] = img[o + 2] = v; img[o + 3] = 255;
      }
    }
    return img;
  };
  const hfAt = (bmp, x, y) => bmp.rgba[4 * (y * EW + x) + 3];
  const flat = referenceHfBitmap(mk(() => 128), EW, EH);
  let anyAlpha = false;
  for (let i = 3; i < flat.rgba.length; i += 4) if (flat.rgba[i] !== 0) { anyAlpha = true; break; }
  check('referenceHfBitmap: a constant image is fully transparent', !anyAlpha);
  const step = referenceHfBitmap(mk((x) => (x < EW / 2 ? 0 : 255)), EW, EH);
  check('referenceHfBitmap: step boundary opaque, far flat areas transparent',
    hfAt(step, EW / 2 - 1, 8) > 100 && hfAt(step, EW / 2, 8) > 100
    && hfAt(step, 0, 8) === 0 && hfAt(step, EW - 1, 8) === 0
    && step.rgba[4 * (8 * EW + EW / 2)] === 255,
    `left=${hfAt(step, EW / 2 - 1, 8)} right=${hfAt(step, EW / 2, 8)} far=${hfAt(step, 0, 8)}/${hfAt(step, EW - 1, 8)}`);
  const ramp = referenceHfBitmap(mk((x) => x * 4), EW, EH);
  check('referenceHfBitmap: a smooth linear ramp has no HF in the interior',
    hfAt(ramp, EW / 2, 8) === 0, `center=${hfAt(ramp, EW / 2, 8)}`);
  const checker = referenceHfBitmap(mk((x, y) => (((x + y) % 2) ? 255 : 0)), EW, EH);
  check('referenceHfBitmap: 1px checkerboard is strong HF everywhere',
    hfAt(checker, EW / 2, 8) > 150 && hfAt(checker, 3, 3) > 150,
    `center=${hfAt(checker, EW / 2, 8)} corner=${hfAt(checker, 3, 3)}`);
}

// warpRgbaWindow (subpixel Warped view): float grid warped at output
// resolution — identity at 1:1, fractional shifts interpolate when
// minifying and displace blocks by whole output px when magnified.
{
  const W = 16, H = 16;
  const src = new Uint8ClampedArray(W * H * 4);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const o = 4 * (y * W + x);
      const v = x < 8 ? 0 : 255;
      src[o] = src[o + 1] = src[o + 2] = v; src[o + 3] = 255;
    }
  }
  const geom = { gridW: 4, gridH: 4, tileSize: 16, downscale: 2, padX: 0, padY: 0 };
  const constGrid = (dx, dy) => {
    const g = new Float32Array(4 * 4 * 2);
    for (let i = 0; i < 16; i++) { g[2 * i] = dx; g[2 * i + 1] = dy; }
    return g;
  };
  const at = (bmp, ow, x, y) => bmp.rgba[4 * (y * ow + x)];
  const id = warpRgbaWindow(src, W, H, constGrid(0, 0), geom, W, H);
  check('warpRgbaWindow: zero shift at 1:1 is the identity',
    id.rgba.every((v, i) => v === src[i]));
  // 8x magnification: step boundary at out x=64 unshifted; a −0.25 sensor px
  // shift (texel −0.125 l0 × downscale 2) moves content +2 output px → 66.
  const mag0 = warpRgbaWindow(src, W, H, constGrid(0, 0), geom, 128, 128);
  const magS = warpRgbaWindow(src, W, H, constGrid(-0.125, 0), geom, 128, 128);
  const firstBright = (bmp, ow, y) => { for (let x = 0; x < ow; x++) if (at(bmp, ow, x, y) === 255) return x; return -1; };
  check('warpRgbaWindow: at 8x a 0.25px shift displaces blocks by exactly 2 output px',
    firstBright(mag0, 128, 64) === 64 && firstBright(magS, 128, 64) === 66
    && at(magS, 128, 65, 64) === 0 && at(magS, 128, 66, 64) === 255,
    `still=${firstBright(mag0, 128, 64)} shifted=${firstBright(magS, 128, 64)}`);
  // 2x minification (fw=2): a +0.5 sensor px shift lands half the boundary
  // output pixel's area on each side → an intermediate value there only.
  const min0 = warpRgbaWindow(src, W, H, constGrid(0, 0), geom, 8, 16);
  const minS = warpRgbaWindow(src, W, H, constGrid(0.25, 0), geom, 8, 16);
  const row0 = [...Array(8)].map((_, x) => at(min0, 8, x, 8));
  const rowS = [...Array(8)].map((_, x) => at(minS, 8, x, 8));
  check('warpRgbaWindow: minified fractional shift interpolates only at the boundary pixel',
    row0[3] === 0 && row0[4] === 255
    && rowS[2] === 0 && rowS[3] > 0 && rowS[3] < 255 && rowS[4] === 255,
    `still=[${row0}] shifted=[${rowS}]`);

  // Discontinuous grid (motion tear): left nodes shift 0, right nodes
  // −12 sensor px, so the interpolated mapping folds inside the transition
  // strip. High-gradient output pixels supersample sub-positions at their
  // own shifts and average — both sides of the source step contribute
  // (intermediate values in the fold strip) instead of a center sample
  // flipping/duplicating the edge into a hard bright/dark seam. A smooth
  // grid keeps the single-sample path (no intermediates).
  {
    const DW = 48, DH = 16;
    const dsrc = new Uint8ClampedArray(DW * DH * 4);
    for (let y = 0; y < DH; y++) {
      for (let x = 0; x < DW; x++) {
        const o = 4 * (y * DW + x);
        const v = x < 14 ? 0 : 255;
        dsrc[o] = dsrc[o + 1] = dsrc[o + 2] = v; dsrc[o + 3] = 255;
      }
    }
    const dgeom = { gridW: 6, gridH: 3, tileSize: 8, downscale: 2, padX: 0, padY: 0 };
    const tearGrid = (right) => {
      const g = new Float32Array(6 * 3 * 2);
      for (let ty = 0; ty < 3; ty++) for (let tx = 0; tx < 6; tx++) {
        const i = (ty * 6 + tx) * 2;
        g[i] = tx < 2 ? 0 : right; g[i + 1] = 0;
      }
      return g;
    };
    const drow = (g) => {
      const bmp = warpRgbaWindow(dsrc, DW, DH, g, dgeom, 24, 8);
      return [...Array(24)].map((_, x) => bmp.rgba[4 * (4 * 24 + x)]);
    };
    const fold = drow(tearGrid(-6)); // −12 sensor px step: mapping folds
    const smooth = drow(tearGrid(0.5)); // +1 sensor px step: gentle gradient
    const intermediates = (row) => row.filter((v) => v > 0 && v < 255).length;
    check('warpRgbaWindow: fold strip supersamples and blends both sides (no hard seam)',
      intermediates(fold) >= 2 && fold[10] > 0 && fold[10] < 255 && fold[11] > 0 && fold[11] < 255
      && intermediates(smooth) === 0,
      `fold=[${fold}] smoothIntermediates=${intermediates(smooth)}`);
  }
}

// medoidShift: exact on small sets (aggregation + first-wins ties), sampled
// medoid on large float grids (must return an actual sample, full count)
{
  const m1 = medoidShift([[0, 0], [0, 0], [2, 0], [10, 10]]);
  check('medoidShift: duplicate-weighted exact medoid', m1?.dx === 0 && m1?.dy === 0 && m1?.count === 4, JSON.stringify(m1));
  const mObj = medoidShift([{ dx: 1, dy: 2 }, { dx: 1, dy: 2 }, { dx: 5, dy: 5 }]);
  check('medoidShift: {dx,dy} object samples', mObj?.dx === 1 && mObj?.dy === 2 && mObj?.count === 3, JSON.stringify(mObj));
  const mTie = medoidShift([[0, 0], [2, 0]]);
  check('medoidShift: exact tie keeps the first sample', mTie?.dx === 0 && mTie?.dy === 0, JSON.stringify(mTie));
  const bimodal = [...Array.from({ length: 600 }, () => [0, 0]), ...Array.from({ length: 400 }, () => [10, 0])];
  const mBim = medoidShift(bimodal);
  check('medoidShift: majority cluster wins the bimodal case', mBim?.dx === 0 && mBim?.dy === 0 && mBim?.count === 1000, JSON.stringify(mBim));
  check('medoidShift: empty input is null', medoidShift([]) === null && medoidShift(null) === null);
  const big = [];
  for (let i = 0; i < 5000; i++) big.push([(i % 50) * 0.37, (i % 37) * 0.11]);
  const mBig = medoidShift(big);
  const keys = new Set(big.map(([x, y]) => `${x},${y}`));
  check('medoidShift: large float grid returns an actual sample with full count',
    mBig != null && mBig.count === 5000 && keys.has(`${mBig.dx},${mBig.dy}`), JSON.stringify(mBig));
}

console.log(failures === 0 ? '\nALL CHECKS PASSED' : `\n${failures} CHECK(S) FAILED`);
process.exit(failures === 0 ? 0 : 1);
