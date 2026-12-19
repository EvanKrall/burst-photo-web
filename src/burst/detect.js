// Automatic burst detection over a folder of RAW files.
//
// A folder is not a burst: it may hold several bursts, unrelated photos and
// repeats. Detection walks the photos in order and scores each nearby pair
// with the same coarse-to-fine pyramid alignment the merges use, but only on
// the COARSE levels (the pyramid base is the half-size debayer pooling, and at
// most `levels` levels are aligned). The pair's alignment quality is the
// inspector's "align" score adapted to detection: variation within the
// rigid motion populations of the centered-half subject region (the
// mask-equivalent — see populationAlignVariation; a subject+background
// pair of rigid populations covers a tracking shot where neither alone is
// a majority). A rigidly translating subject or background scores ~0
// whatever the overall shift; unrelated content scatters the matcher so
// two populations cover only a minority.
//
// Detection frames are small luma images, not full RAWs: each file's embedded
// preview is decoded (rotated to display orientation) and reduced to luma at
// ≤ previewMaxDim px when a usable preview exists — no sensor decode, no
// demosaic. Files without one fall back to a full decode reduced to CFA-cell
// means (detectionFrameFromRgba / detectionFrameFromRaw).
//
// Extra signals:
//  * capture time (EXIF): a pair spanning more than `maxGapSeconds` of wall
//    time is split. Bridged pairs use the LARGEST adjacent delta in the span,
//    so a continuous burst is never split just because a blurry frame was
//    skipped.
//  * a coarse luma histogram: cheap content check that also lets clearly
//    different photos skip the GPU alignment entirely.
//
// Runs are built greedily: from the current anchor, the nearest frame that
// links within `maxBridge` positions continues the run, and everything in
// between is carried along but marked excluded. That is the blurry-frame
// case: N cannot align to N+1, but N aligns to N+2, so the run continues and
// N+1 is loaded into the inspector unchecked instead of ending the burst.
// Pair scoring is lazy: nextPairToScore replays that grouping against the
// links decided so far and names the one pair it needs next, so a healthy
// burst costs one alignment per frame rather than every pair within
// maxBridge.
//
// GPU work lives in scoreFramePair/detectBurstRuns; the grouping logic is
// pure and unit-tested in test/burst_detect.mjs (no GPU needed).

import { prepareFrame } from './planes.js';
import { buildPyramid, alignTextureEx } from './align.js';
import { deriveAlignmentSetup, blackMean, frameMosaic } from './setup.js';
import { subjectShiftsInRoi, medoidShift } from '../viz.js';

// The inspector's default subject area (centered half of the frame): the
// region whose alignment variation the inspector's "align" score measures.
// Detection has no user subject, so the coarse pair score uses this same
// region on the coarse grid.
export const DETECT_SUBJECT_ROI = { x0: 0.25, y0: 0.25, x1: 0.75, y1: 0.75 };

// Defaults for detectBurstRuns. Levels is the number of coarse pyramid levels
// aligned per pair (level 0 = half-size debayer base; for a 24 MP Bayer frame
// 3 levels reach ~±28 sensor px of motion, enough for consecutive burst shots
// and one-bridged pairs). Raise it for bursts with more drift.
export const DETECT_DEFAULTS = {
  maxBridge: 3,        // max index gap a single link may span (bridged frames)
  maxGapSeconds: 1,    // max adjacent capture-time delta inside a pair's span
  alignThreshold: 2.0, // align variation (detection level-0 px) at/below links;
                      // calibrated in smoke T24: rigid pairs ≤1.65 (half-texel
                      // phase flips at small scales), unrelated ≈4.8
  alignGate: 1.5,      // texels from a population medoid that count as covered
                      // by that rigid motion (subject or background)
  minCoverage: 0.7,    // the top two rigid populations must cover this much
                      // of the subject region (tracking shots split the frame
                      // ~45/40 between subject and background motions, so a
                      // majority rule is too fragile; unrelated scatter
                      // reaches only ~0.25-0.45 with two populations)
  histMaxDistance: 0.85, // histogram distance above this rejects a pair
  histSkipDistance: 0.97, // ... and above this the GPU alignment is skipped
  minFrames: 2,        // shortest run (span length, bridged frames included)
  levels: 3,           // coarse pyramid levels per pair
  tileSize: 32,
  searchDistance: 64,
  prefetch: 4,         // decodes kept in flight while pairs are scored
  previewMaxDim: 1280, // long-edge cap for detection frames (preview or RAW fallback)
};

// ---- pure helpers ----------------------------------------------------------

/** EXIF capture time -> epoch ms (null when unknown). Accepts the ISO-ish
 *  string flashraw exposes and the classic EXIF "YYYY:MM:DD HH:MM:SS"
 *  spelling; EXIF local times are pinned to UTC because only DELTAS between
 *  frames are used, and a constant zone offset cancels. */
export function parseCaptureTime(value) {
  if (value == null) return null;
  if (typeof value === 'number') return Number.isFinite(value) ? value : null;
  const s = String(value).trim();
  if (!s) return null;
  const m = /^(\d{4}):(\d{2}):(\d{2})[ T](\d{2}):(\d{2}):(\d{2})(?:\.(\d+))?/.exec(s);
  if (m) {
    const ms = m[7] ? Math.round(Number(`0.${m[7]}`) * 1000) : 0;
    return Date.UTC(+m[1], +m[2] - 1, +m[3], +m[4], +m[5], +m[6], ms);
  }
  const t = Date.parse(s);
  return Number.isFinite(t) ? t : null;
}

/** Capture time of a decoded frame (EXIF, or an explicit captureTimeMs). */
export function frameTimeMs(frame) {
  if (Number.isFinite(frame?.captureTimeMs)) return frame.captureTimeMs;
  return parseCaptureTime(frame?.exif?.captureTime);
}

/**
 * Largest adjacent capture-time delta (seconds) between frames i..j, ignoring
 * pairs with an unknown timestamp. Null when the span has no known pair.
 * Bridging a frame uses this, not |t_j − t_i|: two 0.5 s steps across a skipped
 * frame are still one continuous burst for a 1 s limit.
 */
export function maxAdjacentGapSeconds(times, i, j) {
  let worst = null;
  for (let k = i; k < j; k++) {
    const a = times[k], b = times[k + 1];
    if (a == null || b == null) continue;
    const d = Math.abs(b - a) / 1000;
    if (worst == null || d > worst) worst = d;
  }
  return worst;
}

/**
 * Coarse luma histogram of a mosaic frame: one value per CFA cell (the cell's
 * mean sample), stretched to that frame's own min..max and binned. The stretch
 * makes it exposure invariant; it is a content check, not a photometric one.
 * Sampled to at most ~maxCells cells so a 24 MP frame costs the same as a
 * small one. Returns a normalized Float32Array, or null for a flat frame.
 */
export function lumaHistogram(frame, bins = 32, maxCells = 200_000) {
  if (!frame?.data) return null;
  const mosaic = frameMosaic(frame);
  const cw = Math.floor(frame.width / mosaic);
  const ch = Math.floor(frame.height / mosaic);
  if (cw < 2 || ch < 2) return null;
  const step = Math.max(1, Math.round(Math.sqrt((cw * ch) / maxCells)));
  const area = mosaic * mosaic;
  const data = frame.data;
  const values = [];
  for (let cy = 0; cy < ch; cy += step) {
    for (let cx = 0; cx < cw; cx += step) {
      let s = 0;
      for (let dy = 0; dy < mosaic; dy++) {
        const row = (cy * mosaic + dy) * frame.width + cx * mosaic;
        for (let dx = 0; dx < mosaic; dx++) s += data[row + dx];
      }
      values.push(s / area);
    }
  }
  let lo = Infinity, hi = -Infinity;
  for (const v of values) { if (v < lo) lo = v; if (v > hi) hi = v; }
  if (!(hi > lo)) return null;
  const hist = new Float32Array(bins);
  for (const v of values) {
    const b = Math.min(bins - 1, Math.max(0, Math.floor(((v - lo) / (hi - lo)) * bins)));
    hist[b] += 1;
  }
  for (let b = 0; b < bins; b++) hist[b] /= values.length;
  return hist;
}

/** Total-variation distance of two normalized histograms, in [0, 1]
 *  (0 = identical shape, 1 = disjoint supports). Null when unavailable. */
export function histogramDistance(a, b) {
  if (!a || !b || a.length !== b.length) return null;
  let inter = 0;
  for (let i = 0; i < a.length; i++) inter += Math.min(a[i], b[i]);
  return Math.max(0, Math.min(1, 1 - inter));
}

// ---- detection-frame synthesis ---------------------------------------------
// Detection never needs full-resolution pixels: pairs are aligned on the
// half-size base, so a ≤previewMaxDim luma image (from the embedded preview,
// or CFA-cell means of a full decode) carries everything the scorer uses.
// The synthesized records pose as mosaic-2 frames (one luma sample per
// "sensor" pixel, black 0 / white 65535) so scoreFramePair and
// lumaHistogram consume them unchanged; their half-size pooling is then one
// further 2× reduction of an already small image. Same-camera files land on
// identical even dims (aspect preserved, long edge capped), which the pair
// scorer's exact-dims compatibility check relies on.

// Box-average a 0..1 luma plane down to even dims with long edge ≤ maxDim
// (exact-partition pooling per output pixel). Returns a detection frame record.
function pseudoFrameFromLuma01(src, sw, sh, { name, captureTimeMs, maxDim }) {
  const scale = Math.min(1, maxDim / Math.max(sw, sh));
  const tw = Math.max(2, 2 * Math.floor((sw * scale) / 2));
  const th = Math.max(2, 2 * Math.floor((sh * scale) / 2));
  const data = new Uint16Array(tw * th);
  for (let oy = 0; oy < th; oy++) {
    const y0 = Math.floor((oy * sh) / th), y1 = Math.max(y0 + 1, Math.floor(((oy + 1) * sh) / th));
    for (let ox = 0; ox < tw; ox++) {
      const x0 = Math.floor((ox * sw) / tw), x1 = Math.max(x0 + 1, Math.floor(((ox + 1) * sw) / tw));
      let s = 0, n = 0;
      for (let y = y0; y < y1; y++) {
        const row = y * sw;
        for (let x = x0; x < x1; x++) { s += src[row + x]; n++; }
      }
      data[oy * tw + ox] = Math.round(Math.min(1, Math.max(0, s / n)) * 65535);
    }
  }
  return {
    name, width: tw, height: th, mosaic: 2, data,
    blackLevel: [0, 0, 0, 0], whiteLevel: 65535, cfa: [0, 1, 1, 2],
    captureTimeMs,
  };
}

/**
 * Detection frame from a preview's RGBA8 pixels (any size): Rec.709 luma,
 * box-averaged to even dims with long edge ≤ maxDim. `captureTimeMs` is the
 * file's metadata capture time (epoch ms or null).
 */
export function detectionFrameFromRgba(rgba, width, height,
  { name = 'frame', captureTimeMs = null, maxDim = DETECT_DEFAULTS.previewMaxDim } = {}) {
  const luma = new Float32Array(width * height);
  for (let i = 0, p = 0; i < width * height; i++, p += 4) {
    luma[i] = (0.2126 * rgba[p] + 0.7152 * rgba[p + 1] + 0.0722 * rgba[p + 2]) / 255;
  }
  return pseudoFrameFromLuma01(luma, width, height, { name, captureTimeMs, maxDim });
}

/**
 * Detection frame from a full RAW decode (the no-usable-preview fallback):
 * per-CFA-cell means, black-subtracted and normalized by the frame's white
 * level, box-averaged like the preview path. No demosaic is involved.
 */
export function detectionFrameFromRaw(frame, { maxDim = DETECT_DEFAULTS.previewMaxDim } = {}) {
  const mosaic = frameMosaic(frame);
  const cw = Math.floor(frame.width / mosaic), ch = Math.floor(frame.height / mosaic);
  const white = frame.whiteLevel > 0 ? frame.whiteLevel : 65535;
  const denom = Math.max(1, white - blackMean(frame));
  const area = mosaic * mosaic;
  const cells = new Float32Array(cw * ch);
  const data = frame.data, bl = frame.blackLevel;
  for (let cy = 0; cy < ch; cy++) {
    for (let cx = 0; cx < cw; cx++) {
      let s = 0;
      for (let dy = 0; dy < mosaic; dy++) {
        const row = (cy * mosaic + dy) * frame.width + cx * mosaic;
        const brow = dy * mosaic;
        for (let dx = 0; dx < mosaic; dx++) s += data[row + dx] - bl[brow + dx];
      }
      cells[cy * cw + cx] = s / (area * denom);
    }
  }
  return pseudoFrameFromLuma01(cells, cw, ch, {
    name: frame.name ?? 'frame', captureTimeMs: frameTimeMs(frame), maxDim,
  });
}

/**
 * Pure run grouping. `isLinked(i, j)` says whether frames i and j (j > i,
 * j − i ≤ maxBridge) belong to the same burst. From each anchor the nearest
 * linked frame continues the run; skipped frames in between are kept in the
 * span but listed in `excluded`. Runs never overlap, and a run must span at
 * least `minFrames` frames.
 * Returns [{start, end, indices, excluded, links: [{from, to}]}].
 */
export function buildBurstRuns({ n, isLinked, maxBridge = 3, minFrames = 2 }) {
  const runs = [];
  let i = 0;
  while (i < n) {
    const indices = [i];
    const excluded = [];
    const links = [];
    let cur = i;
    for (;;) {
      let next = -1;
      for (let g = 1; g <= maxBridge && cur + g < n; g++) {
        if (isLinked(cur, cur + g)) { next = cur + g; break; }
      }
      if (next < 0) break;
      for (let k = cur + 1; k < next; k++) { excluded.push(k); indices.push(k); }
      indices.push(next);
      links.push({ from: cur, to: next });
      cur = next;
    }
    if (links.length && indices.length >= minFrames) {
      runs.push({ start: i, end: cur, indices, excluded, links });
      i = cur + 1;
    } else {
      i += 1;
    }
  }
  return runs;
}

/**
 * Replay the greedy grouping over the links decided so far and return the
 * first pair whose link is still unknown, or null when the grouper is waiting
 * for a future frame. `known(i, j)` returns true/false for a decided link and
 * undefined while unknown; `currentJ` is the newest decoded frame index, and
 * pairs beyond it are not decidable yet (the replay stops rather than closing
 * a run that might still continue).
 *
 * This is what makes burst detection lazy: scoring exactly the pairs this
 * returns (and asking again after each) scores exactly the pairs
 * buildBurstRuns will consume — one per frame on a healthy burst, instead of
 * every pair within maxBridge. Pure; unit-tested against buildBurstRuns on
 * random link matrices in test/burst_detect.mjs.
 */
export function nextPairToScore({ n, maxBridge = 3, known, currentJ = n - 1 }) {
  let i = 0;
  while (i < n) {
    let cur = i;
    for (;;) {
      let next = -1;
      for (let g = 1; g <= maxBridge && cur + g < n; g++) {
        const j = cur + g;
        if (j > currentJ) return null; // wait for more frames
        const v = known(cur, j);
        if (v === undefined) return { i: cur, j };
        if (v) { next = j; break; }
      }
      if (next < 0) break;
      cur = next;
    }
    i = cur + 1;
  }
  return null;
}

/**
 * Replay the greedy grouping from anchor `from` over the links decided so
 * far, emitting only the runs that are SEALED: every pair that could still
 * extend them (up to maxBridge ahead of their last frame) has been decided
 * within `currentJ`, so no future frame or pair can change them. Returns
 * the newly sealed runs plus `next`, the first anchor not yet sealed past
 * (pass it back as `from` on the next call). Sealed runs are always a
 * prefix of what buildBurstRuns returns over the final link matrix — this
 * is what lets the UI show bursts as the scan reaches them instead of
 * waiting for the last frame. Pure; unit-tested in test/burst_detect.mjs.
 */
export function sealedBurstRuns({ n, maxBridge = 3, minFrames = 2, known, currentJ = n - 1, from = 0 }) {
  const runs = [];
  let i = from;
  while (i < n) {
    const indices = [i];
    const excluded = [];
    const links = [];
    let cur = i;
    let decided = true;
    for (;;) {
      let next = -1;
      for (let g = 1; g <= maxBridge && cur + g < n; g++) {
        const j = cur + g;
        if (j > currentJ) { decided = false; break; }
        const v = known(cur, j);
        if (v === undefined) { decided = false; break; }
        if (v) { next = j; break; }
      }
      if (!decided || next < 0) break;
      for (let k = cur + 1; k < next; k++) { excluded.push(k); indices.push(k); }
      indices.push(next);
      links.push({ from: cur, to: next });
      cur = next;
    }
    if (!decided) break; // a future frame/pair could still extend this run
    if (links.length && indices.length >= minFrames) {
      runs.push({ start: i, end: cur, indices, excluded, links });
      i = cur + 1;
    } else {
      i += 1;
    }
  }
  return { runs, next: i };
}

/** Mean/max align variation of a run's accepted links (null when it has none). */
export function runAlignmentStats(run) {
  const scores = (run?.pairs ?? []).map((p) => p?.align).filter((v) => Number.isFinite(v));
  if (!scores.length) return null;
  const mean = scores.reduce((a, b) => a + b, 0) / scores.length;
  return { mean, max: Math.max(...scores), count: scores.length };
}

/**
 * Mask-equivalent adaptation of the inspector's align score for detection.
 * The inspector measures variation within a subject mask, where a rigidly
 * translating subject scores ~0 (its tiles share one shift). Detection has
 * no mask, so instead we ask whether the centered-half tile shifts are
 * explained by rigid motions: take the medoid population (tiles within
 * `gate` level-0 px of the medoid shift — an actual tile shift, per
 * subjectMedoidShiftInRoi), then a second medoid population from the
 * remainder. A burst pair is one rigid motion (one population covers
 * ~everything) or two (subject + background, e.g. a pan-follow tracking
 * shot where neither reaches a majority); unrelated content scatters and
 * two populations cover only a minority. Returns {align (first population's
 * mean deviation), inlierFraction (first population share), coverage
 * (both populations' share), tiles}, or null when the region has <4 tiles.
 * Tile selection matches alignmentVariationInRoi exactly. Pure.
 */
export function populationAlignVariation(texels, gw, gh, tileSize, downscaleFactor, roi, frameW, frameH, padX, padY, gate = DETECT_DEFAULTS.alignGate) {
  const tiles = subjectShiftsInRoi(texels, gw, gh, tileSize, downscaleFactor, roi, frameW, frameH, padX, padY);
  if (tiles.length < 4) return null;
  const population = (pool) => {
    const center = medoidShift(pool);
    if (!center) return null;
    const members = [];
    const rest = [];
    let sum = 0;
    for (const t of pool) {
      const d = Math.hypot(t[0] - center.dx, t[1] - center.dy);
      if (d <= gate) { members.push(t); sum += d; } else rest.push(t);
    }
    return { members, rest, align: members.length ? sum / members.length : null };
  };
  const pop1 = population(tiles);
  if (!pop1?.members.length) return null;
  let covered = pop1.members.length;
  if (pop1.rest.length >= 4) {
    const pop2 = population(pop1.rest);
    if (pop2) covered += pop2.members.length;
  }
  return {
    align: pop1.align,
    inlierFraction: pop1.members.length / tiles.length,
    coverage: covered / tiles.length,
    tiles: tiles.length,
  };
}

// ---- GPU pair scoring ------------------------------------------------------

/**
 * Alignment-quality score of one frame pair: the mask-equivalent align
 * score (populationAlignVariation — the inspector's alignmentVariationInRoi
 * restricted to the rigid motion populations of the centered-half subject
 * region: tiles within the gate of the medoid shift, then of a second
 * medoid over the remainder) computed on the COARSE pyramid alignment
 * (≤ `levels` levels on the half-size debayer base). Within a rigidly
 * translating subject or background the variation is ~0 whatever the
 * overall shift; unrelated content scatters the tile matcher so two
 * populations cover only a minority. Returns {compatible, align,
 * inlierFraction, coverage, ms}; `align` is null when the grid is too
 * small to score. Frames with different geometry score compatible:false
 * without any GPU work.
 *
 * All buffers are created and destroyed here; nothing is retained.
 */
export async function scoreFramePair(gpu, refFrame, compFrame, {
  tileSize = DETECT_DEFAULTS.tileSize,
  searchDistance = DETECT_DEFAULTS.searchDistance,
  levels = DETECT_DEFAULTS.levels,
} = {}) {
  const t0 = performance.now();
  const mosaic = frameMosaic(refFrame);
  if (refFrame.width !== compFrame.width || refFrame.height !== compFrame.height
    || frameMosaic(compFrame) !== mosaic) {
    return { compatible: false, align: null, inlierFraction: null, coverage: null, ms: 0 };
  }
  const setup = deriveAlignmentSetup(refFrame.width, refFrame.height, tileSize, searchDistance, mosaic);
  const nLevels = Math.max(1, Math.min(levels, setup.nLevels));
  const downscaleFactorArray = setup.downscaleFactorArray.slice(0, nLevels);
  const tileSizeArray = setup.tileSizeArray.slice(0, nLevels);
  const { padX, padY } = setup;

  const planes = [];
  let alignmentBuf = null;
  try {
    const refPadded = await prepareFrame(gpu, refFrame, padX, padY);
    planes.push(refPadded);
    const compPadded = await prepareFrame(gpu, compFrame, padX, padY);
    planes.push(compPadded);
    const refPyramid = buildPyramid(gpu, refPadded, downscaleFactorArray, blackMean(refFrame));
    planes.push(...refPyramid);
    refPadded.buf.destroy(); // the pyramid owns everything the search reads
    const compPyramid = buildPyramid(gpu, compPadded, downscaleFactorArray, blackMean(compFrame));
    planes.push(...compPyramid);

    const { alignment } = alignTextureEx(gpu, refPyramid, compPadded, {
      nLevels, downscaleFactorArray, tileSizeArray,
      compBlackMean: blackMean(compFrame), skipWarp: true, compPyramid,
    });
    alignmentBuf = alignment.buf;

    const texels = new Int32Array(await gpu.readBack(alignmentBuf, alignment.w * alignment.h * 8));
    // Rigid-population align variation on the coarse grid (see the doc
    // comment): first population's mean deviation plus the two-population
    // coverage of the centered-half subject region, in detection level-0 px.
    const dom = populationAlignVariation(texels, alignment.w, alignment.h,
      tileSizeArray[0], downscaleFactorArray[0], DETECT_SUBJECT_ROI,
      refFrame.width, refFrame.height, padX, padY);
    return { compatible: true, align: dom?.align ?? null, inlierFraction: dom?.inlierFraction ?? null, coverage: dom?.coverage ?? null, ms: performance.now() - t0 };
  } finally {
    alignmentBuf?.destroy();
    for (const p of planes) p.destroy();
  }
}

/**
 * Detect bursts over `count` frames. `decode(i)` returns a decoded frame
 * record (the same shape decodeRaw produces); frames are kept only while some
 * pair within maxBridge still needs them, so memory stays bounded by the
 * window plus the decode prefetch. Frames that fail to decode are skipped
 * (they can still be bridged over: the window is indexed, not compacted).
 *
 * onProgress({phase: 'decode'|'align'|'error'|'run', ...}) reports per-frame
 * work; a 'run' event fires the moment a run is sealed (see
 * sealedBurstRuns), so callers can display bursts progressively while the
 * scan is still running. Returns {runs, times, histograms, errors}, where
 * each run carries its pair records (`pairs`), the time span and the
 * bridged/excluded frame indices.
 */
export async function detectBurstRuns(gpu, count, {
  decode,
  maxBridge = DETECT_DEFAULTS.maxBridge,
  maxGapSeconds = DETECT_DEFAULTS.maxGapSeconds,
  alignThreshold = DETECT_DEFAULTS.alignThreshold,
  minCoverage = DETECT_DEFAULTS.minCoverage,
  histMaxDistance = DETECT_DEFAULTS.histMaxDistance,
  histSkipDistance = DETECT_DEFAULTS.histSkipDistance,
  minFrames = DETECT_DEFAULTS.minFrames,
  levels = DETECT_DEFAULTS.levels,
  tileSize = DETECT_DEFAULTS.tileSize,
  searchDistance = DETECT_DEFAULTS.searchDistance,
  prefetch = DETECT_DEFAULTS.prefetch,
  onProgress = null,
} = {}) {
  const times = new Array(count).fill(null);
  const histograms = new Array(count).fill(null);
  const errors = new Array(count).fill(null);
  const window = new Map();   // index -> decoded frame (bounded sliding window)
  const pending = new Map();  // index -> in-flight decode promise
  const pairByKey = new Map();

  const prefetchOne = (i) => {
    if (i >= count || window.has(i) || pending.has(i) || errors[i]) return;
    pending.set(i, Promise.resolve().then(() => decode(i)));
  };

  const knownLink = (i, k) => {
    const rec = pairByKey.get(i * count + k);
    return rec ? rec.reasons.length === 0 : undefined;
  };
  const decorateRun = (run) => {
    run.pairs = run.links.map(({ from, to }) => pairByKey.get(from * count + to));
    const t0 = times[run.start], t1 = times[run.end];
    run.timeSpanS = t0 != null && t1 != null ? Math.abs(t1 - t0) / 1000 : null;
    run.startTimeMs = t0 ?? null;
    return run;
  };
  // Progressive display: emit each run as soon as the lazy pairing loop has
  // decided everything that could extend it (see sealedBurstRuns), so the
  // caller can show bursts while later frames are still being scanned. The
  // emitted runs are a prefix of the final buildBurstRuns result below.
  let sealFrom = 0;
  const emitSealedRuns = (currentJ) => {
    const { runs: newly, next } = sealedBurstRuns({
      n: count, maxBridge, minFrames, known: knownLink, currentJ, from: sealFrom,
    });
    sealFrom = next;
    for (const run of newly) onProgress?.({ phase: 'run', run: decorateRun(run) });
  };

  for (let j = 0; j < count; j++) {
    for (let k = j; k < Math.min(count, j + prefetch); k++) prefetchOne(k);
    if (!window.has(j) && pending.has(j)) {
      try {
        const frame = await pending.get(j);
        if (frame) {
          window.set(j, frame);
          times[j] = frameTimeMs(frame);
          histograms[j] = lumaHistogram(frame);
        }
      } catch (err) {
        errors[j] = err?.message || String(err);
        onProgress?.({ phase: 'error', index: j, error: errors[j] });
      }
      pending.delete(j);
    }
    onProgress?.({ phase: 'decode', done: j + 1, total: count });

    // Lazy pairing: ask the grouper which link it needs next and score only
    // that one. A healthy burst scores (anchor, anchor+1) per frame; the
    // wider gaps are aligned only when the nearest one failed. Retroactive
    // queries (a run closed, so a new one starts behind the scan) are still
    // inside the window and are scored the same way.
    for (;;) {
      const q = nextPairToScore({ n: count, maxBridge, known: knownLink, currentJ: j });
      if (!q) break;
      const { i, j: k } = q;
      const a = window.get(i), b = window.get(k);
      const timeGapS = maxAdjacentGapSeconds(times, i, k);
      const histDistance = histogramDistance(histograms[i], histograms[k]);
      const rec = {
        i, j: k, timeGapS, histDistance,
        align: null, inlierFraction: null, coverage: null, reasons: [], ms: 0,
      };
      pairByKey.set(i * count + k, rec);
      if (!a || !b) {
        rec.reasons.push('decode');
      } else if (timeGapS != null && timeGapS > maxGapSeconds) {
        rec.reasons.push('time');
      } else if (histDistance != null && histDistance > histSkipDistance) {
        rec.reasons.push('histogram');
      } else {
        try {
          const score = await scoreFramePair(gpu, a, b, { tileSize, searchDistance, levels });
          rec.align = score.align;
          rec.inlierFraction = score.inlierFraction;
          rec.coverage = score.coverage;
          rec.ms = score.ms;
          if (!score.compatible) rec.reasons.push('geometry');
          else if (!(score.align != null && score.align <= alignThreshold
            && score.coverage >= minCoverage)) rec.reasons.push('alignment');
          if (histDistance != null && histDistance > histMaxDistance) rec.reasons.push('histogram');
        } catch (err) {
          rec.reasons.push('error');
          rec.error = err?.message || String(err);
        }
      }
      onProgress?.({ phase: 'align', frame: j + 1, total: count, pair: [i, k], ms: rec.ms });
    }
    emitSealedRuns(j);

    // release frames no later pair can reach
    const oldest = j - maxBridge;
    for (const k of [...window.keys()]) if (k < oldest) window.delete(k);
  }

  const runs = buildBurstRuns({
    n: count, maxBridge, minFrames,
    isLinked: (i, j) => {
      const rec = pairByKey.get(i * count + j);
      return !!rec && rec.reasons.length === 0;
    },
  });
  for (const run of runs) decorateRun(run);
  return { runs, times, histograms, errors, pairCount: pairByKey.size };
}
