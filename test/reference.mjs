// Reference-frame selection checks (src/reference_frame.js) + the alignment
// roughness signal the trial ranks by (src/viz.js) + probe choice
// (src/inspect.js). Synthetic level-0 textures expanded to mosaic cells:
// a sharp texture, box-blurred variants (motion blur), and a brightness-
// scaled twin. No GPU needed.
import { sampleFrameSharpness, sampleFrameSharpnessRoi, analyzeReferenceSharpness, sharpestIdx } from '../src/reference_frame.js';
import { afRoiFromTags, fixedAfBox, FUJI_AF_BOX_FRACTION } from '../src/af_area.js';
import { alignmentRoughness, alignmentVariationInMask, diffScoreInMask, medoidShift, subjectMedoidShiftInRoi, subjectMedoidShiftInMask, subjectSampleFractions } from '../src/viz.js';
import { pickMaskIndex, maskSizePenalty, accumulateMaskBoundaries } from '../src/segment.js';
import { pickTrialProbes, bboxAlignTrialRect, bboxTrialPairScore } from '../src/inspect.js';
import {
  SEG_PRIOR_CAP_FRAC, subjectCoverageGrid, priorAlphaGrid,
  fitMotionModel, evalMotionModel, priorFactor, relaxRegion,
  tileEdgeWeights, combineEdgeMaps, tileCenterFractions, gridGeomFrom,
} from '../src/segment_prior.js';
import { depthToEdgeMap } from '../src/depth.js';
import { createRobustnessOverride, robustnessPlaneDims, stampRobustnessDab, applyRobustnessCoverage, sampleRobustness, blendRobustnessWeight, applyRobustnessToWeights } from '../src/robustness.js';

let failures = 0;
const check = (label, ok, detail = '') => {
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${label}${detail ? ` — ${detail}` : ''}`);
  if (!ok) failures++;
};

function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function boxBlur(tex, w, h, { horizontal = false, vertical = false } = {}) {
  const out = new Float32Array(tex.length);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let s = 0, n = 0;
      for (let dy = -1; dy <= 1; dy++) {
        if (horizontal && dy !== 0) continue;
        for (let dx = -1; dx <= 1; dx++) {
          if (vertical && dx !== 0) continue;
          const xx = Math.min(w - 1, Math.max(0, x + dx));
          const yy = Math.min(h - 1, Math.max(0, y + dy));
          s += tex[yy * w + xx]; n++;
        }
      }
      out[y * w + x] = s / n;
    }
  }
  return out;
}

// Frame record with a constant-per-mosaic-cell texture (so the level-0 plane
// the metric reads is exactly `tex`), black pedestal 100.
function makeFrame(tex, lw, lh, mosaic = 2, gain = 1, name = 'f') {
  const W = lw * mosaic, H = lh * mosaic;
  const data = new Uint16Array(W * H);
  for (let y = 0; y < H; y++) {
    const ty = Math.floor(y / mosaic);
    for (let x = 0; x < W; x++) {
      const tx = Math.floor(x / mosaic);
      const v = 2000 + (tex[ty * lw + tx] - 2000) * gain;
      data[y * W + x] = Math.round(Math.min(19000, Math.max(150, 100 + v)));
    }
  }
  return {
    name, width: W, height: H, mosaic, data,
    blackLevel: new Array(mosaic * mosaic).fill(100), whiteLevel: 20000,
  };
}

const LW = 512, LH = 512;
const rnd = mulberry32(12345);
const sharpTex = new Float32Array(LW * LH);
for (let i = 0; i < sharpTex.length; i++) sharpTex[i] = 2000 + (rnd() - 0.5) * 2400;
const blurTex = boxBlur(sharpTex, LW, LH);
const blurTex2 = boxBlur(blurTex, LW, LH);
const hBlurTex = boxBlur(sharpTex, LW, LH, { horizontal: true });

// --- raw sampling: sharp > blurred λmin
{
  const sSharp = sampleFrameSharpness(makeFrame(sharpTex, LW, LH));
  const sBlur = sampleFrameSharpness(makeFrame(blurTex2, LW, LH));
  const med = (a) => [...a].sort((x, y) => x - y)[a.length >> 1];
  check('sampling: sharp patch λmin exceeds twice-blurred',
    med(sSharp.lam) > med(sBlur.lam) * 2, `sharp=${med(sSharp.lam).toFixed(0)} blur=${med(sBlur.lam).toFixed(0)} patches=${sSharp.count}`);
  check('sampling: patch grid covers the frame', sSharp.count >= 25, `count=${sSharp.count}`);
}

// --- ranking: a sharp neighbor beats a blurred center
{
  const frames = [0, 1, 2, 3, 4].map((i) => makeFrame(i === 1 ? sharpTex : blurTex2, LW, LH, 2, 1, `f${i}`));
  const a = analyzeReferenceSharpness(frames);
  check('ranking: sharp frame wins over blurred center',
    a.bestIdx === 1 && a.centerIdx === 2, `best=${a.bestIdx} center=${a.centerIdx}`);
  // scores are vs. the burst-median patch: with 4 of 5 frames blurred the
  // median frame scores 0 by construction and the sharp one stands out alone
  check('ranking: sharp logScore strongly positive, median (blurred) ≈ 0',
    a.scores[1].logScore > 0.3 && Math.abs(a.scores[2].logScore) < 0.05 &&
    a.scores[1].logScore - a.scores[2].logScore > 0.3,
    `sharp=${a.scores[1].logScore.toFixed(2)} center=${a.scores[2].logScore.toFixed(2)}`);
  check('ranking: ratio is the gradient-amplitude (√λ) ratio',
    Math.abs(a.scores[1].ratio - Math.exp(a.scores[1].logScore / 2)) < 1e-9);
}

// --- identical frames: scores vanish and the center wins (centrality prior)
{
  const frames = [0, 1, 2, 3, 4].map((i) => makeFrame(sharpTex, LW, LH, 2, 1, `f${i}`));
  const a = analyzeReferenceSharpness(frames);
  check('identical frames: center kept, all ratios ≈ 1.00',
    a.bestIdx === a.centerIdx && a.scores.every((s) => Math.abs(s.logScore) < 1e-9),
    `best=${a.bestIdx} center=${a.centerIdx}`);
}

// --- sharpestIdx: the outright pick (no centrality prior, ties to center)
{
  const scores = [0, 1, 2, 3, 4].map((idx) => ({ idx, logScore: [0.1, 0.05, 0.08, 0.05, 0.12][idx] }));
  check('sharpestIdx: argmax logScore wins outright (edge frame beats near-center)',
    sharpestIdx(scores, 2) === 4, `pick=${sharpestIdx(scores, 2)}`);
  const tied = [0, 1, 2, 3, 4].map((idx) => ({ idx, logScore: 0 }));
  check('sharpestIdx: all-zero scores fall back to the center',
    sharpestIdx(tied, 2) === 2);
  const tieMax = [0, 1, 2, 3, 4].map((idx) => ({ idx, logScore: idx === 1 || idx === 3 ? 0.2 : 0 }));
  check('sharpestIdx: equal maxima resolve to the lower index',
    sharpestIdx(tieMax, 2) === 1, `pick=${sharpestIdx(tieMax, 2)}`);
  check('sharpestIdx: empty scores fall back to the center',
    sharpestIdx([], 3) === 3 && sharpestIdx(null, 3) === 3);
}

// --- directional (horizontal) motion blur on the center only: λmin drops
{
  const frames = [0, 1, 2, 3, 4].map((i) => makeFrame(i === 2 ? hBlurTex : sharpTex, LW, LH, 2, 1, `f${i}`));
  const a = analyzeReferenceSharpness(frames);
  check('directional blur: blurred center ranks last-ish and is displaced',
    a.scores[2].logScore < -0.15 && a.bestIdx !== 2,
    `center=${a.scores[2].logScore.toFixed(2)} best=${a.bestIdx}`);
}

// --- exposure flicker is not sharpness (brightness-normalized λ)
{
  const plain = makeFrame(sharpTex, LW, LH, 2, 1, 'plain');
  // flicker model: the whole signal above black scales (mean AND deviations),
  // unlike a contrast change — λ grows ×1.6² but so does level², cancelling
  const bright = { ...plain, name: 'bright', data: Uint16Array.from(plain.data, (v) => Math.round(100 + (v - 100) * 1.6)) };
  const blur = makeFrame(blurTex2, LW, LH, 2, 1, 'blur');
  const a = analyzeReferenceSharpness([plain, bright, blur, plain, blur]);
  const d = Math.abs(a.scores[0].logScore - a.scores[1].logScore);
  check('flicker twin scores like its unscaled twin (normalization)',
    d < 0.08, `plain=${a.scores[0].logScore.toFixed(3)} bright=${a.scores[1].logScore.toFixed(3)}`);
}

// --- subject ROI: focus is depth-dependent — global ranking can tie while
// the ROI ranking (right half here) clearly favors the other frame
{
  const comp = (leftTex, rightTex) => {
    const out = new Float32Array(LW * LH);
    for (let y = 0; y < LH; y++) for (let x = 0; x < LW; x++) {
      out[y * LW + x] = x < LW / 2 ? leftTex[y * LW + x] : rightTex[y * LW + x];
    }
    return out;
  };
  const texA = comp(sharpTex, blurTex2); // sharp left, blurred right
  const texB = comp(blurTex2, sharpTex); // blurred left, sharp right
  const frames = [texA, texB, texA, texB, texA].map((t, i) => makeFrame(t, LW, LH, 2, 1, `f${i}`));
  const g = analyzeReferenceSharpness(frames);
  check('focus split: global ranking keeps the center (halves tie)',
    g.bestIdx === g.centerIdx && !g.roiUsed, `best=${g.bestIdx} center=${g.centerIdx}`);
  const roi = { x0: 0.5, y0: 0, x1: 1, y1: 1 };
  const r = analyzeReferenceSharpness(frames, { roi });
  check('focus split: ROI ranking picks a right-sharp frame',
    r.roiUsed && (r.bestIdx === 1 || r.bestIdx === 3),
    `best=${r.bestIdx} f1=${r.scores[1].logScore.toFixed(2)} f0=${r.scores[0].logScore.toFixed(2)}`);
  // scores are vs the burst-median patch: the 3 majority frames score ≈0 in
  // the ROI and the sharp-right frames stand out alone
  check('focus split: ROI scores separate the halves',
    r.scores[1].logScore > 0.2 && Math.abs(r.scores[0].logScore) < 0.05 &&
    r.scores[1].logScore - r.scores[0].logScore > 0.3,
    `f1=${r.scores[1].logScore.toFixed(2)} f0=${r.scores[0].logScore.toFixed(2)}`);
  const roiSamples = sampleFrameSharpnessRoi(frames[0], roi);
  check('ROI sampling tiles the rect densely', roiSamples.count >= 100, `count=${roiSamples.count}`);
  const tiny = analyzeReferenceSharpness(frames.slice(0, 2), { roi: { x0: 0.49, y0: 0.49, x1: 0.51, y1: 0.51 } });
  check('ROI ranking with too few patches reports roiUsed=false',
    tiny.roiUsed === false, `patches=${tiny.patchCount} informative=${tiny.informativePatchCount}`);
}

// --- subject mask: ranking restricted to patches inside the mask (left ellipse
// over the sharp half) beats the rect/global rankings that average it away
{
  const comp = (leftTex, rightTex) => {
    const out = new Float32Array(LW * LH);
    for (let y = 0; y < LH; y++) for (let x = 0; x < LW; x++) {
      out[y * LW + x] = x < LW / 2 ? leftTex[y * LW + x] : rightTex[y * LW + x];
    }
    return out;
  };
  const texA = comp(sharpTex, blurTex2); // sharp left (inside mask), blurred right
  const texB = comp(blurTex2, sharpTex);
  const frames = [texA, texB, texA, texB, texA].map((t, i) => makeFrame(t, LW, LH, 2, 1, `f${i}`));
  const MW = 512, MH = 512;
  const mask = new Uint8Array(MW * MH);
  for (let y = 0; y < MH; y++) {
    for (let x = 0; x < MW; x++) {
      const dx = (x / MW - 0.25) / 0.20, dy = (y / MH - 0.5) / 0.30;
      if (dx * dx + dy * dy <= 1) mask[y * MW + x] = 1;
    }
  }
  const r = analyzeReferenceSharpness(frames, { mask: { data: mask, width: MW, height: MH } });
  check('mask ranking: maskUsed and sharp-inside frames win',
    r.maskUsed && r.roiUsed && r.bestIdx === 2 && r.scores[0].logScore > r.scores[1].logScore + 0.3,
    `best=${r.bestIdx} f0=${r.scores[0].logScore.toFixed(2)} f1=${r.scores[1].logScore.toFixed(2)} patches=${r.patchCount} informative=${r.informativePatchCount}`);
  check('mask ranking: bbox hugs the ellipse',
    r.maskBbox && Math.abs(r.maskBbox.x0 - 0.05) < 0.01 && Math.abs(r.maskBbox.x1 - 0.45) < 0.01
    && Math.abs(r.maskBbox.y0 - 0.20) < 0.01 && Math.abs(r.maskBbox.y1 - 0.80) < 0.01,
    JSON.stringify(r.maskBbox));
  const empty = analyzeReferenceSharpness(frames, { mask: { data: new Uint8Array(MW * MH), width: MW, height: MH } });
  check('mask ranking: empty mask falls back (maskUsed=false)', empty.maskUsed === false);
  const full = analyzeReferenceSharpness(frames, { mask: { data: new Uint8Array(MW * MH).fill(1), width: MW, height: MH } });
  check('mask ranking: full-frame mask is degenerate → fallback', full.maskUsed === false);
}

// --- tiny frames: too few patches to rank — center fallback, unit scores
{
  const small = (tex) => makeFrame(tex.slice(0, 32 * 32), 32, 32, 2, 1, 's');
  const a = analyzeReferenceSharpness([small(sharpTex), small(blurTex2), small(sharpTex)]);
  check('tiny burst: falls back to center with neutral scores',
    a.bestIdx === 1 && a.scores.every((s) => s.ratio === 1),
    `best=${a.bestIdx} patches=${a.patchCount} informative=${a.informativePatchCount}`);
}

// --- alignment roughness: smooth field ≈ 0, ±1 tile flips stand out
{
  const w = 9, h = 9;
  const smooth = new Int32Array(w * h * 2);
  const flipped = new Int32Array(w * h * 2);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = (y * w + x) * 2;
      smooth[i] = 2; smooth[i + 1] = -1;
      const s = ((x + y) % 2 === 0) ? 1 : -1;
      flipped[i] = 2 + s; flipped[i + 1] = -1;
    }
  }
  const rSmooth = alignmentRoughness(smooth, w, h);
  const rFlipped = alignmentRoughness(flipped, w, h);
  check('roughness: constant field is perfectly smooth', rSmooth.median === 0 && rSmooth.p90 === 0);
  check('roughness: checkerboard ±1 flips raise the median',
    rFlipped.median > 1.5 && rFlipped.p90 >= rFlipped.median && rFlipped.count === 49,
    `median=${rFlipped.median.toFixed(2)} p90=${rFlipped.p90.toFixed(2)}`);
  const rSmall = alignmentRoughness(new Int32Array(4), 2, 2);
  check('roughness: degenerate grids report zeros', rSmall.median === 0 && rSmall.count === 0);
  // rect restriction: flips confined to the right strip read in the rect
  // statistic while the global median stays clean
  const partial = new Int32Array(smooth);
  for (let y = 0; y < h; y++) {
    for (let x = 5; x < w; x++) {
      const i = (y * w + x) * 2;
      partial[i] = 2 + ((x + y) % 2 === 0 ? 1 : -1);
    }
  }
  const rGlobal = alignmentRoughness(partial, w, h);
  const rRect = alignmentRoughness(partial, w, h, { rect: { tx0: 5, ty0: 1, tx1: 8, ty1: 8 } });
  check('roughness rect: localized flips visible in rect, hidden globally',
    rRect.median > 1.5 && rGlobal.median < rRect.median,
    `rect=${rRect.median.toFixed(2)} global=${rGlobal.median.toFixed(2)} count=${rRect.count}`);
}

// --- AF roi parsing: Nikon box passthrough, Fuji point → 12% box
{
  const close = (a, b) => Math.abs(a - b) < 1e-9;
  const nikon = afRoiFromTags({
    'Nikon:AFImageWidth': 6000, 'Nikon:AFImageHeight': 4000,
    'Nikon:AFAreaXPosition': 3000, 'Nikon:AFAreaYPosition': 2000,
    'Nikon:AFAreaWidth': 600, 'Nikon:AFAreaHeight': 400,
  });
  check('AF tags: Nikon box verbatim',
    nikon && close(nikon.x0, 0.5) && close(nikon.y0, 0.5) && close(nikon.x1, 0.6) && close(nikon.y1, 0.6),
    JSON.stringify(nikon));

  const fujiStr = afRoiFromTags({
    'FujiFilm:FocusPixel': '2262 1495',
    'EXIF:ExifImageWidth': 4416, 'EXIF:ExifImageHeight': 2944,
  });
  const cx = 2262 / 4416, cy = 1495 / 2944, s = FUJI_AF_BOX_FRACTION;
  check('AF tags: Fuji point (string form) → 12% box in EXIF-image fractions',
    fujiStr && close((fujiStr.x0 + fujiStr.x1) / 2, cx) && close((fujiStr.y0 + fujiStr.y1) / 2, cy)
    && close(fujiStr.x1 - fujiStr.x0, s) && close(fujiStr.y1 - fujiStr.y0, s),
    JSON.stringify(fujiStr));

  const fujiArr = afRoiFromTags({
    'FujiFilm:FocusPixel': [2262, 1495],
    'EXIF:ExifImageWidth': 4416, 'EXIF:ExifImageHeight': 2944,
  });
  check('AF tags: Fuji point (array form) parses identically',
    fujiArr && JSON.stringify(fujiArr) === JSON.stringify(fujiStr));

  const edge = afRoiFromTags({
    'FujiFilm:FocusPixel': '100 2900',
    'EXIF:ExifImageWidth': 4416, 'EXIF:ExifImageHeight': 2944,
  });
  check('AF tags: Fuji box shifts inward at the frame edge (size preserved)',
    edge && edge.x0 === 0 && close(edge.y1, 1) && close(edge.x1 - edge.x0, s),
    JSON.stringify(edge));

  check('AF tags: Fuji point without image dims → null',
    afRoiFromTags({ 'FujiFilm:FocusPixel': '2262 1495' }) === null);
  check('AF tags: out-of-frame Fuji point → null',
    afRoiFromTags({ 'FujiFilm:FocusPixel': '9999 1495', 'EXIF:ExifImageWidth': 4416, 'EXIF:ExifImageHeight': 2944 }) === null);
  check('AF tags: no AF tags → null',
    afRoiFromTags({ 'EXIF:ExifImageWidth': 4416 }) === null && afRoiFromTags({}) === null && afRoiFromTags(null) === null);

  // Sony FocusLocation [W H x y] → synthesized point box (sample: 6000x4000 center)
  const sony = afRoiFromTags({ 'Sony:FocusLocation': '6000 4000 3000 2000' });
  check('AF tags: Sony FocusLocation [W H x y] → centered 12% box',
    sony && close(sony.x0, 0.44) && close(sony.y0, 0.44) && close(sony.x1, 0.56) && close(sony.y1, 0.56),
    JSON.stringify(sony));
  const sonyArr = afRoiFromTags({ 'Sony:FocusLocation': [6000, 4000, 600, 800] });
  check('AF tags: Sony FocusLocation array form',
    sonyArr && close(sonyArr.x0, 0.04) && close(sonyArr.y0, 0.14), JSON.stringify(sonyArr));

  // Panasonic AFPointPosition fractions (+ AFAreaSize when recorded)
  const pana = afRoiFromTags({ 'Panasonic:AFPointPosition': '0.45 0.67' });
  check('AF tags: Panasonic AFPointPosition fractions → point box',
    pana && close((pana.x0 + pana.x1) / 2, 0.45) && close((pana.y0 + pana.y1) / 2, 0.67) && close(pana.x1 - pana.x0, s),
    JSON.stringify(pana));
  const panaSized = afRoiFromTags({ 'Panasonic:AFPointPosition': '0.45 0.67', 'Panasonic:AFAreaSize': '0.1 0.2' });
  check('AF tags: Panasonic AFAreaSize gives the real box size',
    panaSized && close(panaSized.x0, 0.40) && close(panaSized.x1, 0.50) && close(panaSized.y0, 0.57) && close(panaSized.y1, 0.77),
    JSON.stringify(panaSized));

  // Olympus AFSelectedArea [x y w h] in AFFrameSize coordinates (OM-1 sample values)
  const oly = afRoiFromTags({
    'Olympus:AFFrameSize': '640 480', 'Olympus:AFSelectedArea': '312 231 16 18', 'Olympus:AFFocusArea': '0 0 0 0',
  });
  check('AF tags: Olympus AFSelectedArea box in AFFrameSize fractions',
    oly && close(oly.x0, 312 / 640) && close(oly.y0, 231 / 480) && close(oly.x1, 328 / 640) && close(oly.y1, 249 / 480),
    JSON.stringify(oly));
  const olyFocus = afRoiFromTags({
    'Olympus:AFFrameSize': '640 480', 'Olympus:AFSelectedArea': '0 0 0 0', 'Olympus:AFFocusArea': '100 100 80 60',
  });
  check('AF tags: Olympus falls back to AFFocusArea when selected area is empty',
    olyFocus && close(olyFocus.x0, 100 / 640) && close(olyFocus.y1, 160 / 480), JSON.stringify(olyFocus));

  // Canon AFInfo3 (real EOS R5 sample values): center-origin, Y up on EOS;
  // AFPointsSelected word0 bit0 = point 0
  const canonR5 = afRoiFromTags({
    'EXIF:Model': 'Canon EOS R5',
    'Canon:AFImageWidth': 8192, 'Canon:AFImageHeight': 5464,
    'Canon:AFAreaXPositions': '466 0 0', 'Canon:AFAreaYPositions': '500 0 0',
    'Canon:AFAreaWidths': '288 0 0', 'Canon:AFAreaHeights': '288 0 0',
    'Canon:AFPointsSelected': '1 0 0', 'Canon:AFPointsInFocus': '1 0 0',
    'Canon:ValidAFPoints': 1, 'Canon:NumAFPoints': 1053,
  });
  const r5cx = 0.5 + 466 / 8192, r5cy = 0.5 - 500 / 5464;
  check('AF tags: Canon EOS R5 spot box (Y-up, selected bitmask)',
    canonR5 && close(canonR5.x0, r5cx - 288 / 8192 / 2) && close(canonR5.y0, r5cy - 288 / 5464 / 2)
    && close(canonR5.x1, r5cx + 288 / 8192 / 2) && close(canonR5.y1, r5cy + 288 / 5464 / 2),
    JSON.stringify(canonR5));

  // Canon EOS RP sample: Selected=point0, InFocus empty (falls to Selected)
  const canonRP = afRoiFromTags({
    'EXIF:Model': 'Canon EOS RP',
    'Canon:AFImageWidth': 3888, 'Canon:AFImageHeight': 2592,
    'Canon:AFAreaXPositions': '1302 0', 'Canon:AFAreaYPositions': '-174 0',
    'Canon:AFAreaWidths': '480 0', 'Canon:AFAreaHeights': '480 0',
    'Canon:AFPointsSelected': '1 0', 'Canon:AFPointsInFocus': '0 0',
    'Canon:ValidAFPoints': 1, 'Canon:NumAFPoints': 143,
  });
  check('AF tags: Canon EOS RP box (negative Y → below center under Y-up)',
    canonRP && close((canonRP.x0 + canonRP.x1) / 2, 0.5 + 1302 / 3888)
    && close((canonRP.y0 + canonRP.y1) / 2, 0.5 + 174 / 2592)
    && close(canonRP.x1 - canonRP.x0, 480 / 3888),
    JSON.stringify(canonRP));

  // PowerShot flips Y (exiftool convention)
  const shot = afRoiFromTags({
    'EXIF:Model': 'Canon PowerShot G7 X',
    'Canon:AFImageWidth': 8192, 'Canon:AFImageHeight': 5464,
    'Canon:AFAreaXPositions': '466', 'Canon:AFAreaYPositions': '500',
    'Canon:AFAreaWidth': 288, 'Canon:AFAreaHeight': 288,
    'Canon:AFPointsSelected': '1', 'Canon:ValidAFPoints': 1,
  });
  check('AF tags: Canon PowerShot Y is down (scalar AFInfo2 size)',
    shot && close((shot.y0 + shot.y1) / 2, 0.5 + 500 / 5464), JSON.stringify(shot));

  // Multi-point union + InFocus fallback + ValidAFPoints=1 fallback + MF null
  const multi = afRoiFromTags({
    'EXIF:Model': 'Canon EOS R5',
    'Canon:AFImageWidth': 1000, 'Canon:AFImageHeight': 1000,
    'Canon:AFAreaXPositions': '0 0 400', 'Canon:AFAreaYPositions': '0 0 0',
    'Canon:AFAreaWidths': '100 100 100', 'Canon:AFAreaHeights': '100 100 100',
    'Canon:AFPointsSelected': '5', // bits 0 and 2
  });
  check('AF tags: Canon selected bitmask unions points 0+2',
    multi && close(multi.x0, 0.45) && close(multi.x1, 0.95) && close(multi.y0, 0.45) && close(multi.y1, 0.55),
    JSON.stringify(multi));
  const inFocusOnly = afRoiFromTags({
    'EXIF:Model': 'Canon EOS R5',
    'Canon:AFImageWidth': 1000, 'Canon:AFImageHeight': 1000,
    'Canon:AFAreaXPositions': '0 400', 'Canon:AFAreaYPositions': '0 0',
    'Canon:AFAreaWidths': '100 100', 'Canon:AFAreaHeights': '100 100',
    'Canon:AFPointsSelected': '0', 'Canon:AFPointsInFocus': '2', // bit1 = point 1
  });
  check('AF tags: Canon falls back to InFocus bitmask',
    inFocusOnly && close((inFocusOnly.x0 + inFocusOnly.x1) / 2, 0.9), JSON.stringify(inFocusOnly));
  const singleValid = afRoiFromTags({
    'EXIF:Model': 'Canon EOS R5',
    'Canon:AFImageWidth': 1000, 'Canon:AFImageHeight': 1000,
    'Canon:AFAreaXPositions': '200 0', 'Canon:AFAreaYPositions': '100 0',
    'Canon:AFAreaWidths': '100 0', 'Canon:AFAreaHeights': '100 0',
    'Canon:AFPointsSelected': '0 0', 'Canon:AFPointsInFocus': '0 0',
    'Canon:ValidAFPoints': 1,
  });
  check('AF tags: Canon ValidAFPoints=1 fallback uses point 0',
    singleValid && close((singleValid.x0 + singleValid.x1) / 2, 0.7) && close((singleValid.y0 + singleValid.y1) / 2, 0.4),
    JSON.stringify(singleValid));
  const manual = afRoiFromTags({
    'EXIF:Model': 'Canon EOS R6',
    'Canon:AFImageWidth': 1000, 'Canon:AFImageHeight': 1000,
    'Canon:AFAreaXPositions': '0 0', 'Canon:AFAreaYPositions': '0 0',
    'Canon:AFPointsSelected': '0 0', 'Canon:AFPointsInFocus': '0 0',
    'Canon:ValidAFPoints': 0,
  });
  check('AF tags: Canon manual focus (no valid point) → null', manual === null);

  // fixedAfBox: recorded AF box size is a camera setting, not subject info —
  // scoring always uses a fixed 12% box centered on the AF center
  const tiny = fixedAfBox({ x0: 0.543, y0: 0.400, x1: 0.566, y1: 0.435 }); // Nikon owl AF box
  check('fixedAfBox: tiny AF box → 12% box at its center',
    tiny && close((tiny.x0 + tiny.x1) / 2, (0.543 + 0.566) / 2) && close(tiny.x1 - tiny.x0, 0.12)
    && close(tiny.y1 - tiny.y0, 0.12), JSON.stringify(tiny));
  const large = fixedAfBox({ x0: 0.2, y0: 0.2, x1: 0.8, y1: 0.9 });
  check('fixedAfBox: oversized recorded box shrinks to 12% at its center',
    large && close((large.x0 + large.x1) / 2, 0.5) && close((large.y0 + large.y1) / 2, 0.55)
    && close(large.x1 - large.x0, 0.12), JSON.stringify(large));
  const edgeBox = fixedAfBox({ x0: 0.97, y0: 0.01, x1: 0.99, y1: 0.03 });
  check('fixedAfBox: shifts inward at edges, size preserved',
    edgeBox && close(edgeBox.x1, 1) && close(edgeBox.y0, 0) && close(edgeBox.x1 - edgeBox.x0, 0.12),
    JSON.stringify(edgeBox));
  check('fixedAfBox: null roi → null', fixedAfBox(null) === null && fixedAfBox(undefined) === null);
}

// --- mask choice: IoU argmax with a subject-size preference on near-ties
{
  check('mask choice: clear IoU winner stands even if oversized',
    pickMaskIndex([0.90, 0.80], [0.85, 0.04]) === 0);
  check('mask choice: near-tie prefers subject-sized over eye-only',
    pickMaskIndex([0.90, 0.88], [0.0005, 0.04]) === 1);
  check('mask choice: near-tie prefers subject-sized over whole-frame',
    pickMaskIndex([0.90, 0.87], [0.85, 0.05]) === 1);
  check('mask choice: both in band → higher IoU wins',
    pickMaskIndex([0.88, 0.90], [0.02, 0.10]) === 1);
  check('mask choice: both oversized → smaller penalty wins',
    pickMaskIndex([0.90, 0.89], [0.90, 0.50]) === 1);
  check('mask choice: empty candidate loses a near-tie',
    pickMaskIndex([0.90, 0.90], [0.0, 0.04]) === 1);
  check('mask size penalty: zero inside the band',
    maskSizePenalty(0.005) === 0 && maskSizePenalty(0.04) === 0 && maskSizePenalty(0.30) === 0);
  check('mask size penalty: grows logarithmically outside',
    Math.abs(maskSizePenalty(0.00125) - 2) < 1e-9 && Math.abs(maskSizePenalty(0.60) - 1) < 1e-9
    && maskSizePenalty(0) >= 4);
}

// --- mask scoring helpers (viz): variation/diff inside a subject mask
{
  // 8x8 tile grid: left half constant shift (1,0), right half alternating —
  // variation inside the left-half mask is 0, in the right half is large.
  const gw = 8, gh = 8;
  const tex = new Int32Array(gw * gh * 2);
  for (let y = 0; y < gh; y++) for (let x = 0; x < gw; x++) {
    const i = (y * gw + x) * 2;
    if (x < 4) { tex[i] = 1; tex[i + 1] = 0; }
    else { tex[i] = (x + y) % 2 ? 3 : -1; tex[i + 1] = (x * y) % 3; }
  }
  const MW = 200, MH = 200;
  const leftMask = { width: MW, height: MH, data: new Uint8Array(MW * MH) };
  for (let y = 0; y < MH; y++) for (let x = 0; x < MW / 2; x++) leftMask.data[y * MW + x] = 1;
  const rightMask = { width: MW, height: MH, data: new Uint8Array(MW * MH) };
  for (let y = 0; y < MH; y++) for (let x = MW / 2; x < MW; x++) rightMask.data[y * MW + x] = 1;
  // tileSize 16 l0-px, downscale 2, frame 128x128, no padding: tile centers
  // at fractions (tx+1)/8 — left mask (x<0.5) holds tx 0..2 (constant region)
  const vLeft = alignmentVariationInMask(tex, gw, gh, 16, 2, leftMask, 128, 128, 0, 0);
  const vRight = alignmentVariationInMask(tex, gw, gh, 16, 2, rightMask, 128, 128, 0, 0);
  check('mask variation: constant-shift mask region scores 0',
    vLeft === 0, `left=${vLeft} right=${vRight}`);
  check('mask variation: alternating region scores high',
    vRight != null && vRight > 0.5, `right=${vRight}`);
  const tinyMask = { width: 16, height: 16, data: new Uint8Array(16 * 16) };
  tinyMask.data[0] = 1;
  check('mask variation: <4 tiles in mask → null',
    alignmentVariationInMask(tex, gw, gh, 16, 2, tinyMask, 128, 128, 0, 0) === null);

  const vals = new Float32Array(100);
  for (let i = 0; i < 100; i++) vals[i] = i; // 10x10 ramp: left-half mean 47, right-half 52
  const dLeft = diffScoreInMask(vals, 10, 10, leftMask);
  const dRight = diffScoreInMask(vals, 10, 10, rightMask);
  check('mask diff: left-half mean of ramp',
    dLeft != null && Math.abs(dLeft - 47) < 1e-9, `left=${dLeft}`);
  check('mask diff: right-half mean of ramp',
    dRight != null && Math.abs(dRight - 52) < 1e-9, `right=${dRight}`);
  check('mask diff: empty mask → null',
    diffScoreInMask(vals, 10, 10, { width: 4, height: 4, data: new Uint8Array(16) }) === null);

  // subject medoid: the robust representative shift the alignment views subtract.
  // Left mask = constant (1,0) → medoid (1,0). Right mask alternates (-1,0)/(3,y) —
  // the medoid is an actual tile shift, not their average.
  const mLeft = subjectMedoidShiftInMask(tex, gw, gh, 16, 2, leftMask, 128, 128, 0, 0);
  check('subject medoid (mask): constant region medoid is its shift',
    mLeft && mLeft.dx === 1 && mLeft.dy === 0, JSON.stringify(mLeft));
  const roiLeft = { x0: 0, y0: 0, x1: 0.5, y1: 1 };
  const mRoi = subjectMedoidShiftInRoi(tex, gw, gh, 16, 2, roiLeft, 128, 128, 0, 0);
  check('subject medoid (box): constant region medoid is its shift',
    mRoi && mRoi.dx === 1 && mRoi.dy === 0, JSON.stringify(mRoi));
  check('medoid: empty set → null', medoidShift([]) === null && medoidShift(null) === null);
  const mOut = medoidShift([[0, 0], [0, 0], [0, 0], [9, 9], [-9, -3]]);
  check('medoid: majority cluster beats outliers',
    mOut && mOut.dx === 0 && mOut.dy === 0 && mOut.count === 5, JSON.stringify(mOut));
  const samples = subjectSampleFractions({ kind: 'mask', mask: leftMask }, gw, gh, 16, 2, 128, 128, 0, 0);
  check('subject samples (mask): centers inside the mask only',
    samples.length > 0 && samples.every((p) => p.fx < 0.5), `n=${samples.length}`);
  const samplesNone = subjectSampleFractions(null, gw, gh, 16, 2, 128, 128, 0, 0);
  check('subject samples: no subject → none', samplesNone.length === 0);
}

// --- trial probes: spread, candidate-free, deterministic
{
  const p = pickTrialProbes(12, [6, 4]);
  check('probes: first/center/last spread skipping candidates',
    JSON.stringify(p) === JSON.stringify([0, 11, 3]), JSON.stringify(p));
  const p3 = pickTrialProbes(3, [0, 1]);
  check('probes: only non-candidates remain in a tiny burst',
    JSON.stringify(p3) === JSON.stringify([2]), JSON.stringify(p3));
  const p2 = pickTrialProbes(2, [0, 1]);
  check('probes: empty when candidates cover the burst', p2.length === 0);
}

// --- bbox-align trial rect: subject fractions expanded OUTWARD to level-0
// tile boundaries, one sensor-px rect for every frame's crop
{
  // 4800×3200 Bayer (mosaic 2), tile 32 → half = 16 level-0 px, level-0 dims
  // 2400×1600, tile count 150×100. Dyadic fractions only (exact in float64):
  // x 0.5→1200 (tile 75, on the boundary), 0.75→1800 (ceil to tile 113);
  // y 0.4375→700 (floor to tile 43), 0.5625→900 (ceil to tile 57).
  const r = bboxAlignTrialRect({ x0: 0.5, y0: 0.4375, x1: 0.75, y1: 0.5625 }, 4800, 3200, 2, 32);
  check('bbox rect: boundary fractions stay put, inner edges round out to tiles',
    r.x0 === 75 * 16 * 2 && r.x1 === 113 * 16 * 2 && r.y0 === 43 * 16 * 2 && r.y1 === 57 * 16 * 2,
    JSON.stringify(r));
  check('bbox rect: sensor rect is mosaic-phase-aligned',
    r.x0 % 2 === 0 && r.y0 % 2 === 0 && (r.x1 - r.x0) % 4 === 0 && (r.y1 - r.y0) % 4 === 0,
    JSON.stringify(r));
  // sub-tile sliver: expands outward to at least a half-pitch cell
  const s = bboxAlignTrialRect({ x0: 0.5, y0: 0.5, x1: 0.501, y1: 0.501 }, 4800, 3200, 2, 32);
  check('bbox rect: sliver expands to a whole half-pitch cell',
    s.x1 - s.x0 >= 32 && s.y1 - s.y0 >= 32, JSON.stringify(s));
  // whole-frame fractions cover every tile of the frame
  const w = bboxAlignTrialRect({ x0: 0, y0: 0, x1: 1, y1: 1 }, 4800, 3200, 2, 32);
  check('bbox rect: whole-frame fractions cover the frame',
    w.x0 === 0 && w.y0 === 0 && w.x1 === 4800 && w.y1 === 3200,
    JSON.stringify(w));
  // X-Trans (mosaic 6) keeps phase multiples of 6
  const xt = bboxAlignTrialRect({ x0: 0.25, y0: 0.25, x1: 0.75, y1: 0.75 }, 6000, 4000, 6, 16);
  check('bbox rect: X-Trans rect is mosaic-phase-aligned',
    xt.x0 % 6 === 0 && xt.y0 % 6 === 0 && (xt.x1 - xt.x0) % 12 === 0 && (xt.y1 - xt.y0) % 12 === 0,
    JSON.stringify(xt));
  // degenerate: fractions outside the frame cover no tile
  check('bbox rect: out-of-frame fractions → null',
    bboxAlignTrialRect({ x0: 1.5, y0: 0, x1: 2, y1: 1 }, 4800, 3200, 2, 32) === null);
  // clamped at the frame edge: fractions running past the edge (and their
  // float overshoot) still snap inside the level-0 tile count
  const edge = bboxAlignTrialRect({ x0: 0.9, y0: 0.9, x1: 1.2, y1: 1.2 }, 4800, 3200, 2, 32);
  check('bbox rect: edge-clamped fractions stay inside the level-0 grid',
    edge.x1 <= 4800 && edge.y1 <= 3200 && edge.x1 > edge.x0 && edge.y1 > edge.y0,
    JSON.stringify(edge));
}

// --- bbox trial pair score: per-tile L1 on level-0 planes, trimmed mean
{
  // 24×24 level-0 ramp; tile 8, grid pitch 4 → tiles at 0,4,8,12,16,20 on each
  // axis (grid 5×5); the guarded window [4,20)² admits the nine tiles with
  // origins at (4|8|12, 4|8|12).
  const LW = 24;
  const ramp = new Float32Array(LW * LW);
  for (let y = 0; y < LW; y++) for (let x = 0; x < LW; x++) ramp[y * LW + x] = 100 + x + y;
  const shiftOf = (dx, dy) => {
    const t = new Int32Array(5 * 5 * 2);
    for (let ty = 0; ty < 5; ty++) for (let tx = 0; tx < 5; tx++) {
      t[(ty * 5 + tx) * 2] = dx;
      t[(ty * 5 + tx) * 2 + 1] = dy;
    }
    return t;
  };
  const win = { x0: 4, y0: 4, x1: 20, y1: 20 };
  const shifted = new Float32Array(LW * LW);
  for (let y = 0; y < LW; y++) for (let x = 0; x < LW; x++) {
    const xs = Math.min(LW - 1, Math.max(0, x - 2));
    const ys = Math.min(LW - 1, Math.max(0, y - 1));
    shifted[y * LW + x] = 100 + xs + ys; // ramp content displaced by (+2,+1)
  }
  const exact = bboxTrialPairScore(ramp, shifted, LW, LW, shiftOf(2, 1), 5, 5, 8, win);
  check('pair score: exact shift → zero trimmed mean (comp = ref content shifted by −d)',
    exact !== null && exact.score < 1e-9 && exact.tiles === 9, JSON.stringify(exact));
  const wrong = bboxTrialPairScore(ramp, shifted, LW, LW, shiftOf(0, 0), 5, 5, 8, win);
  check('pair score: wrong shift → nonzero (per-tile residual = |shift error| × ramp slope)',
    wrong !== null && wrong.score > 1 && wrong.tiles === 9, JSON.stringify(wrong));
  // trim: poison one tile's window with a huge cost (simulating a missed
  // search). Overlapping tile windows share the poison, but the trimmed mean
  // (lowest 75%) must keep the score far below the poison magnitude — a plain
  // mean would scale with it.
  const poisoned = shifted.slice();
  for (let y = 4; y < 12; y++) for (let x = 4; x < 12; x++) poisoned[y * LW + x] = 5000;
  const trimmed = bboxTrialPairScore(ramp, poisoned, LW, LW, shiftOf(2, 1), 5, 5, 8, win);
  check('pair score: poison tile trimmed — score stays under 10% of the poison magnitude',
    trimmed !== null && trimmed.score < 488 && trimmed.median < 1, JSON.stringify(trimmed));
  // window admits nothing → null
  check('pair score: window smaller than a tile → null',
    bboxTrialPairScore(ramp, shifted, LW, LW, shiftOf(-2, -1), 5, 5, 8, { x0: 5, y0: 5, x1: 7, y1: 7 }) === null);
}

// --- segment prior: coverage/alpha grids, motion fits, bimodal penalty, ICM
{
  const geom = { gridW: 6, gridH: 2, tileSize: 16, downscale: 2, frameW: 200, frameH: 200, padX: 0, padY: 0 };
  const mask = { width: 20, height: 20, data: new Uint8Array(400) };
  for (let y = 0; y < 20; y++) for (let x = 0; x < 10; x++) mask.data[y * 20 + x] = 1; // left half
  const covMask = subjectCoverageGrid({ kind: 'mask', mask }, geom);
  check('seg coverage: mask tile fully inside', covMask[0] === 1, `cov=${covMask[0]}`);
  check('seg coverage: tile straddling the mask edge', Math.abs(covMask[5] - 0.5) < 0.01, `cov=${covMask[5]}`);
  const covBox = subjectCoverageGrid({ kind: 'box', roi: { x0: 0.25, y0: 0, x1: 0.75, y1: 1 } }, geom);
  check('seg coverage: box overlap fraction',
    Math.abs(covBox[2] - 0.4375) < 1e-6 && covBox[4] === 1, `cov2=${covBox[2]} cov4=${covBox[4]}`);

  const { alpha } = priorAlphaGrid(Float32Array.from([1, 1, 0.5, 0, 0]), 5, 1, 0);
  check('seg alpha: saturated ends + 0.5 at the boundary',
    Math.abs(alpha[0] - 0.95) < 1e-6 && alpha[2] === 0.5 && Math.abs(alpha[4] - 0.05) < 1e-6, JSON.stringify([...alpha]));
  const { alpha: alphaB } = priorAlphaGrid(Float32Array.from([1, 1, 0.5, 0, 0]), 5, 1, 1);
  check('seg alpha: band blur softens the transition', Math.abs(alphaB[2] - 0.5) < 1e-9 && alphaB[1] > 0.8, JSON.stringify([...alphaB]));

  // robust affine recovery with 30% flipped tiles (the ±1px noise being removed)
  const GW = 12, GH = 12;
  const trueModel = { kind: 'affine', cx: 6, cy: 6, m: [0.02, -0.01, 3, 0.015, 0.03, -2] };
  const flows = new Float32Array(GW * GH * 2);
  const core = new Uint8Array(GW * GH).fill(1);
  for (let ty = 0; ty < GH; ty++) {
    for (let tx = 0; tx < GW; tx++) {
      const [px, py] = evalMotionModel(trueModel, tx, ty);
      const flip = (tx * 7 + ty * 13) % 10 < 3 ? [2, -2] : [0, 0];
      const i = (ty * GW + tx) * 2;
      flows[i] = px + flip[0]; flows[i + 1] = py + flip[1];
    }
  }
  const fit = fitMotionModel(flows, GW, GH, core);
  const predErr = (tx, ty) => {
    const [ax, ay] = evalMotionModel(fit, tx, ty);
    const [bx, by] = evalMotionModel(trueModel, tx, ty);
    return Math.hypot(ax - bx, ay - by);
  };
  check('seg fit: IRLS affine recovers subject motion despite flips',
    fit?.kind === 'affine' && predErr(0, 0) < 0.35 && predErr(11, 11) < 0.35 && predErr(6, 0) < 0.35,
    JSON.stringify(fit));
  const small = fitMotionModel(Float32Array.from([1, 2, 1, 2, 5, 5, 1, 2]), 2, 2, new Uint8Array(4).fill(1));
  check('seg fit: small core falls back to translation median',
    small?.kind === 'translation' && small.dx === 1 && small.dy === 2, JSON.stringify(small));

  const pin = [3, 0], pout = [0, 0];
  const fIn = priorFactor(pin[0], pin[1], pin, pout, 0.95, 1);
  const fOut = priorFactor(pout[0], pout[1], pin, pout, 0.95, 1);
  check('seg prior: interior strongly prefers the subject well', fIn < 0.08 && fOut > 0.9, `${fIn}/${fOut}`);
  const fHalfIn = priorFactor(pin[0], pin[1], pin, pout, 0.5, 1);
  const fHalfOut = priorFactor(pout[0], pout[1], pin, pout, 0.5, 1);
  check('seg prior: boundary has two equal wells',
    Math.abs(fHalfIn - fHalfOut) < 1e-9 && fHalfIn > 0.4 && fHalfIn < 0.55, `${fHalfIn}/${fHalfOut}`);
  check('seg prior: bounded saturation', priorFactor(10, 0, pin, pout, 0.95, 1) <= 1);

  // ICM relaxation over explicit candidate sets
  const relaxCase = async ({ w, h, alphaV, pinV, poutV, costs, init, scale }) => {
    const n = w * h;
    const candDx = new Int16Array(n * 2), candDy = new Int16Array(n * 2), candCost = new Float32Array(n * 2);
    const candIndex = new Int32Array(n);
    for (let t = 0; t < n; t++) {
      candIndex[t] = t;
      candDx[2 * t] = 0; candDy[2 * t] = 0; candCost[2 * t] = costs[t][0];
      candDx[2 * t + 1] = 2; candDy[2 * t + 1] = 1; candCost[2 * t + 1] = costs[t][1];
    }
    return await relaxRegion({
      w, h, regionList: [...Array(n).keys()], candIndex, candDx, candDy, candCost, candStride: 2,
      initFlows: Float32Array.from(init),
      alpha: new Float32Array(n).fill(alphaV),
      predIn: (() => { const a = new Float32Array(n * 2); for (let t = 0; t < n; t++) { a[2 * t] = pinV[0]; a[2 * t + 1] = pinV[1]; } return a; })(),
      predOut: (() => { const a = new Float32Array(n * 2); for (let t = 0; t < n; t++) { a[2 * t] = poutV[0]; a[2 * t + 1] = poutV[1]; } return a; })(),
      priorScale: new Float32Array(n).fill(scale), sigma: 1, pairStrength: 0.5, sweeps: 3,
    });
  };
  // 3x3: data firmly prefers the subject mode everywhere except the ambiguous
  // center (slightly prefers the wrong mode) — the prior must flip the center
  {
    const costs = Array.from({ length: 9 }, () => [10, 8]);
    costs[4] = [10, 10.4];
    const init = new Float32Array(18);
    const r = await relaxCase({ w: 3, h: 3, alphaV: 0.95, pinV: [2, 1], poutV: [0, 0], costs, init, scale: SEG_PRIOR_CAP_FRAC * 10 });
    check('seg relax: prior flips the ambiguous center tile to the segment mode',
      r.flows[8] === 2 && r.flows[9] === 1, `center=(${r.flows[8]},${r.flows[9]}) changed=${r.changedTiles}`);
  }
  // strong data beats the capped prior: a bumpy-but-true flow survives
  {
    const r = await relaxCase({ w: 1, h: 1, alphaV: 0.95, pinV: [2, 1], poutV: [0, 0], costs: [[10, 13]], init: Float32Array.from([0, 0]), scale: SEG_PRIOR_CAP_FRAC * 10 });
    check('seg relax: data margin beyond the cap keeps the discontinuous flow',
      r.flows[0] === 0 && r.flows[1] === 0, `flow=(${r.flows[0]},${r.flows[1]})`);
  }
  // tie at the boundary (equal wells, equal data) keeps the current flow
  {
    const r = await relaxCase({ w: 1, h: 1, alphaV: 0.5, pinV: [2, 1], poutV: [0, 0], costs: [[10, 10]], init: Float32Array.from([0, 0]), scale: SEG_PRIOR_CAP_FRAC * 10 });
    check('seg relax: exact tie keeps the current flow', r.flows[0] === 0 && r.changedTiles === 0);
  }
}

// ---- dense edge maps (segment_prior tileEdgeWeights/combine, segment accumulation) ----
{
  // vertical edge line at x=0.5 in a 100x100 map
  const ew = 100, eh = 100;
  const emap = new Float32Array(ew * eh);
  for (let y = 0; y < eh; y++) for (let x = 49; x <= 51; x++) emap[y * ew + x] = 1;
  const fx = Float32Array.from([0.125, 0.375, 0.625, 0.875]);
  const fy = Float32Array.from([0.25, 0.75]);
  const { hW, vW } = tileEdgeWeights({ edge: emap, width: ew, height: eh }, 4, 2, fx, fy);
  check('edge weights: segment crossing the boundary is cut', hW[1] < 0.05 && hW[4] < 0.05, `hW=${hW[1]}`);
  check('edge weights: segments inside one object keep weight 1', hW[0] > 0.99 && hW[2] > 0.99, `hW=${hW[0]},${hW[2]}`);
  check('edge weights: no horizontal edge -> vertical weights intact', vW.every((v) => v > 0.99), `vW=${vW[1]}`);
  const none = tileEdgeWeights(null, 4, 2, fx, fy);
  check('edge weights: null map passes all-ones', none.hW.every((v) => v === 1) && none.vW.every((v) => v === 1));

  const zeros = { edge: new Float32Array(4), width: 2, height: 2 };
  const ones = { edge: new Float32Array([1, 1, 1, 1]), width: 2, height: 2 };
  const union = combineEdgeMaps(zeros, ones);
  check('edge combine: union of zero and one maps is one', union.edge.every((v) => v === 1));
  const half = combineEdgeMaps(zeros, ones, { gainB: 0.5 });
  check('edge combine: gainB scales the second source', half.edge.every((v) => Math.abs(v - 0.5) < 1e-9), `v=${half.edge[0]}`);
  const passA = combineEdgeMaps(ones, null);
  const passB = combineEdgeMaps(null, ones);
  check('edge combine: null side passes the other through', passA.edge[0] === 1 && passB.edge[0] === 1 && passB.width === 2);

  // tile centers from a level-0 geom (window centers in frame fractions)
  const g = gridGeomFrom({ gridW: 2, gridH: 1, tileSize: 32, downscale: 2, frameW: 640, frameH: 480, padX: 0, padY: 0 });
  const { fx: cfx } = tileCenterFractions(g);
  check('edge weights: tile centers are window centers', Math.abs(cfx[0] - 0.05) < 1e-6 && Math.abs(cfx[1] - 0.1) < 1e-6, `fx=${cfx[0]},${cfx[1]}`);

  // boundary accumulation over synthetic candidates (score floor applies)
  const m = (fn) => { const a = new Uint8Array(8); for (let i = 0; i < 8; i++) a[i] = fn(i % 4, (i / 4) | 0); return a; };
  const acc = accumulateMaskBoundaries([
    { mask: m((x) => (x < 2 ? 1 : 0)), score: 0.9 },
    { mask: m(() => 0), score: 0.5 },
    { mask: m(() => 1), score: 0.85 },
  ], 4, 2, 0.8);
  check('boundary accumulation: low-score mask skipped, split counted once',
    acc.kept === 2 && acc.hSplit[1] === 1 && acc.hSplit[0] === 0 && acc.vSplit[1] === 0,
    `kept=${acc.kept} h=${acc.hSplit[1]} v=${acc.vSplit[1]}`);
}

// relaxRegion pairwise term respects measured same-side weights: with α=0.5
// the unary wells are exactly neutral, so only the pairwise term can flip
// the ambiguous tile — and a zero edge weight between the tiles blocks it.
{
  const mkCase = async (pairWeights) => {
    const n = 2;
    const candDx = new Int16Array([0, 2, 0, 2]), candDy = new Int16Array([0, 1, 0, 1]);
    const candCost = new Float32Array([10, 7, 10, 10.4]); // tile0 firm for (2,1); tile1 data slightly prefers the wrong (0,0)
    const pin = new Float32Array([2, 1, 2, 1]), pout = new Float32Array(4);
    return await relaxRegion({
      w: 2, h: 1, regionList: [0, 1], candIndex: new Int32Array([0, 1]),
      candDx, candDy, candCost, candStride: 2,
      initFlows: Float32Array.from([2, 1, 0, 0]),
      alpha: new Float32Array([0.5, 0.5]), predIn: pin, predOut: pout,
      priorScale: new Float32Array(n).fill(SEG_PRIOR_CAP_FRAC * 20),
      sigma: 1, pairStrength: 0.5, sweeps: 2,
      ...(pairWeights ? { pairWeights } : {}),
    });
  };
  const coupled = await mkCase({ hW: Float32Array.from([1]), vW: new Float32Array(0) });
  check('edge relax: same-side weight lets the pairwise term flip the ambiguous tile',
    coupled.flows[2] === 2 && coupled.flows[3] === 1, `tile1=(${coupled.flows[2]},${coupled.flows[3]})`);
  const cut = await mkCase({ hW: Float32Array.from([0]), vW: new Float32Array(0) });
  check('edge relax: zero same-side weight (boundary) blocks the flip',
    cut.flows[2] === 0 && cut.flows[3] === 0, `tile1=(${cut.flows[2]},${cut.flows[3]})`);
}

// ---- depth-gradient edges (src/depth.js depthToEdgeMap) ----
{
  const w = 16, h = 4;
  const step = new Float32Array(w * h);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) step[y * w + x] = x < 8 ? 1 : 2;
  const em = depthToEdgeMap(step, w, h);
  let argmaxX = -1, best = -1;
  for (let x = 0; x < w; x++) { const v = em.edge[w + x]; if (v > best) { best = v; argmaxX = x; } }
  check('depth edge: strongest response sits on the depth step', argmaxX >= 6 && argmaxX <= 9 && best > 0.5,
    `argmaxX=${argmaxX} v=${best.toFixed(2)}`);
  check('depth edge: flat interiors stay near zero', em.edge[w] < 0.05 && em.edge[w + 15] < 0.05,
    `left=${em.edge[w].toFixed(3)} right=${em.edge[w + 15].toFixed(3)}`);
  const inv = Float32Array.from(step, (v) => 1 / v);
  const emInv = depthToEdgeMap(inv, w, h);
  let argmaxInv = -1, bestInv = -1;
  for (let x = 0; x < w; x++) { const v = emInv.edge[w + x]; if (v > bestInv) { bestInv = v; argmaxInv = x; } }
  check('depth edge: inverted-depth convention localizes the same step (log-gradient)',
    argmaxInv >= 6 && argmaxInv <= 9 && bestInv > 0.5, `argmaxX=${argmaxInv} v=${bestInv.toFixed(2)}`);
  const flat = depthToEdgeMap(new Float32Array(w * h).fill(1.5), w, h);
  check('depth edge: constant depth yields a zero map', flat.edge.every((v) => v === 0));
  // speckle suppression: ±2% deterministic noise on both plateaus — the
  // blurred log-gradient at the step must dominate interior noise response
  const noisy = Float32Array.from(step, (v, i) => v * (1 + 0.02 * (((i * 2654435761) >>> 8) % 200 - 100) / 100));
  const emN = depthToEdgeMap(noisy, w, h);
  let bestN = -1;
  for (let x = 0; x < w; x++) bestN = Math.max(bestN, emN.edge[w + x]);
  check('depth edge: blur suppresses plateau speckle vs the step', emN.edge[w + 1] < bestN * 0.5,
    `interior=${emN.edge[w + 1].toFixed(3)} step=${bestN.toFixed(2)}`);
}

// ---- robustness overrides (src/robustness.js): dab falloff, paint-over
// compositing, coverage application, resampling, weight blending ----
{
  const dims = robustnessPlaneDims(2000, 1000);
  check('robustness plane dims: long side 1024', dims.width === 1024 && dims.height === 512, JSON.stringify(dims));
  check('robustness plane dims: portrait', (() => { const d = robustnessPlaneDims(1000, 2000); return d.width === 512 && d.height === 1024; })());

  // hard dab (hardness 1): center area full strength/value, outside untouched
  const ov = createRobustnessOverride(64, 64);
  stampRobustnessDab(ov, 0.5, 0.5, 0.25, 1, 1); // diameter 16 plane px
  const at = (x, y) => ov.strength[y * 64 + x];
  check('robustness dab (hard): center full include', at(32, 32) === 1 && ov.value[32 * 64 + 32] === 1);
  check('robustness dab (hard): kills outside radius', at(32, 23) === 0 && at(10, 10) === 0);
  check('robustness dab marks painted', ov.painted === true);

  // soft dab (hardness 0): center still 1, edge near rOut ~0
  const ov2 = createRobustnessOverride(64, 64);
  stampRobustnessDab(ov2, 0.5, 0.5, 0.25, 0, 0);
  const s2 = (x, y) => ov2.strength[y * 64 + x];
  check('robustness dab (soft): center full exclude', s2(32, 32) > 0.95 && ov2.value[32 * 64 + 32] === 0,
    `s=${s2(32, 32).toFixed(3)}`);
  check('robustness dab (soft): falloff between center and rim', s2(32, 28) > 0.3 && s2(32, 28) < 0.95 && s2(32, 24) < 0.05,
    `s(32,28)=${s2(32, 28).toFixed(2)} s(32,24)=${s2(32, 24).toFixed(2)}`);

  // paint-over: exclude soft edge over an include center blends (no hard cut)
  stampRobustnessDab(ov, 0.5, 0.5, 0.25, 0, 0);
  check('robustness paint-over: soft exclude over include blends value',
    ov.value[32 * 64 + 32] < 0.05 && ov.value[32 * 64 + 27] > 0.3 && ov.value[32 * 64 + 27] < 0.95,
    `center=${ov.value[32 * 64 + 32].toFixed(2)} edge=${ov.value[32 * 64 + 27].toFixed(2)}`);

  // coverage: binary rect applies full target/strength inside, nothing outside
  const ov3 = createRobustnessOverride(16, 16);
  const cov = new Uint8Array(16 * 16);
  for (let y = 4; y < 8; y++) for (let x = 4; x < 8; x++) cov[y * 16 + x] = 1;
  applyRobustnessCoverage(ov3, cov, 16, 16, 0);
  check('robustness coverage: rect fully excluded, outside untouched',
    ov3.strength[5 * 16 + 5] === 1 && ov3.value[5 * 16 + 5] === 0 && ov3.strength[0] === 0);

  // resampling: 2x downscale of a half-painted plane keeps the boundary
  const half = createRobustnessOverride(8, 8);
  for (let y = 0; y < 8; y++) for (let x = 0; x < 8; x++) { half.strength[y * 8 + x] = 1; half.value[y * 8 + x] = x < 4 ? 1 : 0; }
  half.painted = true;
  const small = sampleRobustness(half, 4, 4);
  check('robustness resample: left include, right exclude preserved',
    small.value[0] === 1 && small.value[3] === 0 && small.strength[0] === 1 && small.strength[3] === 1,
    `v=${[...small.value.slice(0, 4)]}`);
  // rect sub-region sampling (crop merges): left half only -> all include
  const cropped = sampleRobustness({ ...half, rect: { x0: 0, y0: 0, x1: 0.5, y1: 1 } }, 4, 4);
  check('robustness resample with crop rect samples the sub-region',
    cropped.value.every((v) => v === 1));

  // premultiplied resampling: unpainted texels (value 0) must not drag the
  // sampled value down at a painted region's edge (dark-halo bug): upscale a
  // plane whose left half is fully include-painted, right half unpainted.
  const edge = createRobustnessOverride(8, 8);
  for (let y = 0; y < 8; y++) for (let x = 0; x < 4; x++) { edge.strength[y * 8 + x] = 1; edge.value[y * 8 + x] = 1; }
  edge.painted = true;
  const up = sampleRobustness(edge, 16, 16);
  const upAt = (x, y) => up.value[y * 16 + x];
  check('robustness resample is premultiplied (no dark halo at include edge)',
    Math.abs(upAt(7, 8) - 1) < 1e-6 && up.strength[8 * 16 + 7] > 0.7 && up.strength[8 * 16 + 7] < 0.8
    && blendRobustnessWeight(1, up.strength[8 * 16 + 7], upAt(7, 8)) === 1,
    `v=${upAt(7, 8).toFixed(3)} s=${up.strength[8 * 16 + 7].toFixed(3)}`);

  // weight blending math
  check('robustness blend: unpainted is identity', blendRobustnessWeight(0.7, 0, 0) === 0.7);
  check('robustness blend: full include/exclude', blendRobustnessWeight(0.2, 1, 1) === 1 && blendRobustnessWeight(0.8, 1, 0) === 0);
  check('robustness blend: half strength', Math.abs(blendRobustnessWeight(0.2, 0.5, 1) - 0.6) < 1e-9);
  const ws = new Float32Array([0.2, 0.8]);
  applyRobustnessToWeights(ws, half, 2, 1);
  check('robustness apply to weights array', ws[0] === 1 && ws[1] === 0, `${ws[0]},${ws[1]}`);
}

console.log(failures === 0 ? '\nALL CHECKS PASSED' : `\n${failures} CHECK(S) FAILED`);
process.exit(failures === 0 ? 0 : 1);
