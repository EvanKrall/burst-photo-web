// CPU checks for automatic burst detection (src/burst/detect.js): the pure
// helpers — capture-time parsing and bridging gaps, the luma histogram
// distance, the greedy run grouping (bridged frames, max bridge, minimum
// length, nearest-link preference), lazy pairing, preview-frame synthesis,
// and a real preview decode of the fixture files. The GPU pair scoring runs
// in test/smoke.browser.mjs (T24).

import { readFile } from 'node:fs/promises';
import {
  parseCaptureTime, maxAdjacentGapSeconds, lumaHistogram, histogramDistance,
  buildBurstRuns, nextPairToScore, sealedBurstRuns, runAlignmentStats, DETECT_DEFAULTS,
  detectionFrameFromRgba, detectionFrameFromRaw, populationAlignVariation, DETECT_SUBJECT_ROI,
} from '../src/burst/detect.js';
import { rotateRgbaData, pickPreviewIndex, decodePreviewRgba } from '../src/raw.js';

let failures = 0;
function check(label, ok, detail = '') {
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${label}${detail ? ` — ${detail}` : ''}`);
  if (!ok) failures++;
}

// ---- capture time ----
const t0 = parseCaptureTime('2024:05:01 12:00:00');
const t1 = parseCaptureTime('2024:05:01 12:00:02');
check('EXIF colon timestamps parse and differ by 2 s', t0 != null && t1 - t0 === 2000);
check('ISO timestamps parse', parseCaptureTime('2024-05-01T12:00:00Z') != null);
check('subseconds are honoured', parseCaptureTime('2024:05:01 12:00:00.5') - t0 === 500);
check('missing / garbage times are null',
  parseCaptureTime(null) === null && parseCaptureTime('') === null && parseCaptureTime('not a date') === null);
const times = [1000, 2500, 5000, null, 8000];
check('bridged span uses the largest ADJACENT gap',
  maxAdjacentGapSeconds(times, 0, 2) === 2.5, String(maxAdjacentGapSeconds(times, 0, 2)));
check('unknown timestamps are skipped, not fatal',
  maxAdjacentGapSeconds(times, 2, 4) === null
  && maxAdjacentGapSeconds([0, 1000, null], 0, 2) === 1
  && maxAdjacentGapSeconds([0, null, 4000], 0, 2) === null);
check('default burst gap is 1 s', DETECT_DEFAULTS.maxGapSeconds === 1);

// ---- luma histogram ----
function makeFrame(cellValues, cw, ch, mosaic = 2) {
  const W = cw * mosaic, H = ch * mosaic;
  const data = new Uint16Array(W * H);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) data[y * W + x] = cellValues[((y / mosaic) | 0) * cw + ((x / mosaic) | 0)];
  }
  return { width: W, height: H, mosaic, data, blackLevel: new Array(mosaic * mosaic).fill(0), whiteLevel: 65535, exif: {} };
}
const rampCells = new Float32Array(64 * 64);
for (let i = 0; i < rampCells.length; i++) rampCells[i] = i % 100;
const ramp = makeFrame(rampCells, 64, 64);
const flat = makeFrame(new Float32Array(64 * 64).fill(50), 64, 64);
const bimodalCells = new Float32Array(64 * 64);
for (let i = 0; i < bimodalCells.length; i++) bimodalCells[i] = i % 2 ? 100 : 0;
const bimodal = makeFrame(bimodalCells, 64, 64);
const hRamp = lumaHistogram(ramp), hFlat = lumaHistogram(flat), hBimodal = lumaHistogram(bimodal);
check('histogram of a flat frame is null (no shape)', hFlat === null);
check('identical content has distance 0', histogramDistance(hRamp, lumaHistogram(ramp)) === 0);
check('bimodal content differs from a mid ramp', histogramDistance(hBimodal, hRamp) > 0.4,
  String(histogramDistance(hBimodal, hRamp)));
check('exposure scaling is normalized away',
  histogramDistance(hRamp, lumaHistogram(makeFrame(Float32Array.from(rampCells, (v) => v * 3), 64, 64))) === 0);
check('missing histograms give null distance', histogramDistance(null, hRamp) === null);

// ---- run grouping ----
const chain = (n, broken = new Set()) => (i, j) => j === i + 1 && !broken.has(i);
let runs = buildBurstRuns({ n: 5, isLinked: chain(5) });
check('a fully linked sequence is one run',
  runs.length === 1 && runs[0].start === 0 && runs[0].end === 4 && runs[0].excluded.length === 0,
  JSON.stringify(runs.map((r) => r.indices)));
runs = buildBurstRuns({ n: 5, isLinked: chain(5, new Set([2])) });
check('a broken link splits the folder',
  runs.length === 2 && runs[0].end === 2 && runs[1].start === 3,
  JSON.stringify(runs.map((r) => r.indices)));
// frames 1 and 2 don't link, but 1 links to 3 (a blurry frame 2 in between)
const bridge = (i, j) => (j - i === 1 && !(i === 1 && j === 2)) || (i === 1 && j === 3);
runs = buildBurstRuns({ n: 5, isLinked: (i, j) => bridge(i, j) || (j - i === 1 && i >= 3) });
check('a bridged frame keeps the run together and is excluded',
  runs.length === 1 && runs[0].indices.join(',') === '0,1,2,3,4' && runs[0].excluded.join(',') === '2',
  JSON.stringify(runs.map((r) => ({ indices: r.indices, excluded: r.excluded }))));
runs = buildBurstRuns({ n: 4, isLinked: (i, j) => i === 0 && j === 3, maxBridge: 2 });
check('the bridge limit is enforced', runs.length === 0);
runs = buildBurstRuns({ n: 4, isLinked: (i, j) => i === 0 && j === 3, maxBridge: 3 });
check('a long bridge within the limit keeps both ends',
  runs.length === 1 && runs[0].excluded.join(',') === '1,2');
runs = buildBurstRuns({ n: 2, isLinked: chain(2), minFrames: 3 });
check('runs shorter than minFrames are dropped', runs.length === 0);
runs = buildBurstRuns({ n: 4, isLinked: () => false });
check('no links means no runs', runs.length === 0);
runs = buildBurstRuns({ n: 4, isLinked: (i, j) => i === 0 && (j === 1 || j === 2) });
check('the nearest linked frame wins (no needless bridging)',
  runs.length === 1 && runs[0].excluded.length === 0 && runs[0].end === 1,
  JSON.stringify(runs[0]?.indices));

// ---- lazy pairing (nextPairToScore) ----
{
  const unknown = () => undefined;
  check('lazy: the first pair is the adjacent one',
    JSON.stringify(nextPairToScore({ n: 5, maxBridge: 3, known: unknown, currentJ: 1 })) === '{"i":0,"j":1}');
  check('lazy: waits until the adjacent frame is decoded',
    nextPairToScore({ n: 5, maxBridge: 3, known: unknown, currentJ: 0 }) === null);
  check('lazy: widens only after the adjacent pair failed',
    JSON.stringify(nextPairToScore({ n: 5, maxBridge: 3, currentJ: 2, known: (i, j) => (i === 0 && j === 1 ? false : undefined) })) === '{"i":0,"j":2}');
  check('lazy: moves to the next anchor after a link',
    JSON.stringify(nextPairToScore({ n: 5, maxBridge: 3, currentJ: 2, known: (i, j) => (i === 0 && j === 1 ? true : undefined) })) === '{"i":1,"j":2}');

  // Stream a full random link matrix through the lazy query loop and check it
  // never asks for a released frame, never repeats, and has decided every pair
  // the final grouping consults.
  const simulateLazy = (n, maxBridge, minFrames, linkAt) => {
    const known = new Map();
    const key = (i, j) => i * n + j;
    let queries = 0;
    for (let currentJ = 0; currentJ < n; currentJ++) {
      for (;;) {
        const q = nextPairToScore({
          n, maxBridge, currentJ,
          known: (i, j) => (known.has(key(i, j)) ? known.get(key(i, j)) : undefined),
        });
        if (!q) break;
        if (q.i < currentJ - maxBridge) return { expired: q };
        if (known.has(key(q.i, q.j))) return { repeated: q };
        known.set(key(q.i, q.j), !!linkAt(q.i, q.j));
        queries++;
      }
    }
    return { known, queries, key };
  };
  let st = 12345;
  const rnd = () => { st = (Math.imul(st, 1664525) + 1013904223) >>> 0; return st / 4294967296; };
  let lazyMatches = true, queryReduction = true, detail = '';
  for (let trial = 0; trial < 25 && lazyMatches; trial++) {
    const n = 48, maxBridge = 3, minFrames = 2;
    const matrix = new Map();
    for (let i = 0; i < n; i++) {
      for (let g = 1; g <= maxBridge && i + g < n; g++) matrix.set(i * n + (i + g), rnd() < 0.4);
    }
    const linkAt = (i, j) => !!matrix.get(i * n + j);
    const sim = simulateLazy(n, maxBridge, minFrames, linkAt);
    if (!sim.known || sim.expired || sim.repeated) { lazyMatches = false; detail = JSON.stringify(sim); break; }
    const needed = [];
    const runs = buildBurstRuns({ n, maxBridge, minFrames, isLinked: (i, j) => { needed.push(i * n + j); return linkAt(i, j); } });
    if (!needed.every((k) => sim.known.has(k))) { lazyMatches = false; detail = `missing ${needed.find((k) => !sim.known.has(k))}`; break; }
    const lazyRuns = buildBurstRuns({ n, maxBridge, minFrames, isLinked: (i, j) => sim.known.get(i * n + j) === true });
    if (JSON.stringify(lazyRuns) !== JSON.stringify(runs)) { lazyMatches = false; detail = 'run mismatch'; }
    const allPairs = matrix.size;
    if (sim.queries > allPairs) queryReduction = false;
  }
  check('lazy: random matrices decide exactly the pairs the grouping consults', lazyMatches, detail);
  check('lazy: never scores more pairs than the eager matrix', queryReduction);
  const chainSim = simulateLazy(50, 3, 2, (i, j) => j === i + 1);
  check('lazy: a healthy chain costs one pair per frame (49, not all 147)',
    chainSim.queries === 49, String(chainSim.queries));
  const bridgeSim = simulateLazy(5, 3, 2, (i, j) => (j - i === 1 && i !== 1) || (i === 1 && j === 3));
  check('lazy: bridging pairs are scored when the adjacent one fails',
    bridgeSim.known && bridgeSim.known.get(1 * 5 + 3) === true);
}

// ---- sealed runs (progressive detection) ----
{
  check('sealed: nothing seals before any pair is decided',
    JSON.stringify(sealedBurstRuns({ n: 5, known: () => undefined, currentJ: 0 })) === '{"runs":[],"next":0}');
  check('sealed: an all-unlinked scan seals past every anchor with no runs',
    JSON.stringify(sealedBurstRuns({ n: 5, known: () => false, currentJ: 4 })) === '{"runs":[],"next":5}');

  // Simulate the detectBurstRuns scan shape: advance currentJ frame by
  // frame, score whatever nextPairToScore asks for, then seal. The sealed
  // list must be a growing prefix of the final grouping at every frontier,
  // and the last seal must reproduce buildBurstRuns exactly.
  const simulateSealed = (n, maxBridge, minFrames, linkAt) => {
    const known = new Map();
    const key = (i, j) => i * n + j;
    const knownFn = (i, j) => (known.has(key(i, j)) ? known.get(key(i, j)) : undefined);
    const finalRuns = buildBurstRuns({ n, maxBridge, minFrames, isLinked: linkAt });
    const sealed = [];
    let from = 0;
    let firstSealedAt = -1;
    let prefixOk = true;
    for (let currentJ = 0; currentJ < n; currentJ++) {
      for (;;) {
        const q = nextPairToScore({ n, maxBridge, currentJ, known: knownFn });
        if (!q) break;
        known.set(key(q.i, q.j), !!linkAt(q.i, q.j));
      }
      const out = sealedBurstRuns({ n, maxBridge, minFrames, known: knownFn, currentJ, from });
      from = out.next;
      sealed.push(...out.runs);
      if (sealed.length && firstSealedAt < 0) firstSealedAt = currentJ;
      if (JSON.stringify(sealed) !== JSON.stringify(finalRuns.slice(0, sealed.length))) prefixOk = false;
    }
    return { sealed, finalRuns, from, firstSealedAt, prefixOk };
  };
  let st = 987654321;
  const rnd = () => { st = (Math.imul(st, 1664525) + 1013904223) >>> 0; return st / 4294967296; };
  let sealedOk = true, sealedDetail = '';
  for (let trial = 0; trial < 25 && sealedOk; trial++) {
    const n = 48, maxBridge = 3, minFrames = trial % 3 === 0 ? 3 : 2;
    const matrix = new Map();
    for (let i = 0; i < n; i++) {
      for (let g = 1; g <= maxBridge && i + g < n; g++) matrix.set(i * n + (i + g), rnd() < 0.4);
    }
    const sim = simulateSealed(n, maxBridge, minFrames, (i, j) => !!matrix.get(i * n + j));
    if (!sim.prefixOk) { sealedOk = false; sealedDetail = `trial ${trial}: not a prefix`; }
    else if (JSON.stringify(sim.sealed) !== JSON.stringify(sim.finalRuns)) { sealedOk = false; sealedDetail = `trial ${trial}: final seal mismatch`; }
    else if (sim.from !== n) { sealedOk = false; sealedDetail = `trial ${trial}: seal pointer ${sim.from}`; }
  }
  check('sealed: random scans emit a growing prefix of the final grouping', sealedOk, sealedDetail);
  // Two clusters with a dead zone between: the first burst must seal as
  // soon as the pairs past its end are decided, long before the scan ends.
  const twoClusters = simulateSealed(50, 3, 2, (i, j) => j === i + 1 && i !== 24 && !(i === 24 && j > 25));
  check('sealed: a finished burst-exposing gap seals early (before the last frame)',
    twoClusters.firstSealedAt > 0 && twoClusters.firstSealedAt < 49
    && twoClusters.sealed.length === 2 && twoClusters.prefixOk,
    `firstSealedAt=${twoClusters.firstSealedAt} runs=${twoClusters.sealed.length}`);
  const chainSeal = simulateSealed(50, 3, 2, (i, j) => j === i + 1);
  check('sealed: one unbroken chain seals only at the last frame, as one run',
    chainSeal.firstSealedAt === 49 && chainSeal.sealed.length === 1 && chainSeal.prefixOk,
    `firstSealedAt=${chainSeal.firstSealedAt}`);
}

// ---- preview picking + rotation + detection-frame synthesis ----
{
  const cr3Like = [
    { index: 0, width: 160, height: 120 },
    { index: 1, width: 1620, height: 1080 },
    { index: 2, width: 5088, height: 3392 },
  ];
  check('pickPreviewIndex chooses the ~1.6 MP preview, not the full-size one',
    pickPreviewIndex(cr3Like) === 1);
  check('pickPreviewIndex rejects sub-floor previews (placeholder thumbs)',
    pickPreviewIndex([{ index: 0, width: 64, height: 48 }]) === null
    && pickPreviewIndex([]) === null && pickPreviewIndex(null) === null);
  check('pickPreviewIndex falls back to the largest below target',
    pickPreviewIndex([{ index: 0, width: 800, height: 600 }, { index: 1, width: 400, height: 300 }]) === 0);

  // 3x2 RGBA labeled by index in R (alpha 255): [0,1,2 / 3,4,5]
  const mkRgbaLabels = (w, h) => {
    const d = new Uint8ClampedArray(w * h * 4);
    for (let i = 0; i < w * h; i++) { d[i * 4] = i * 40; d[i * 4 + 3] = 255; }
    return d;
  };
  const rot6 = rotateRgbaData(mkRgbaLabels(3, 2), 3, 2, 6); // 90 CW -> 2x3: dest(0,0)=src(0,1)=3, dest(1,0)=src(0,0)=0
  check('rotateRgbaData 90 CW swaps dims and maps corners',
    rot6.width === 2 && rot6.height === 3 && rot6.data[0] === 120 && rot6.data[4] === 0,
    `${rot6.width}x${rot6.height} first=${rot6.data[0]}`);
  const rot3 = rotateRgbaData(mkRgbaLabels(3, 2), 3, 2, 3); // 180: dest(0,0)=src(2,1)=5
  check('rotateRgbaData 180 reverses', rot3.width === 3 && rot3.data[0] === 200);
  const src1 = mkRgbaLabels(2, 2);
  check('rotateRgbaData orientation 1 passes through', rotateRgbaData(src1, 2, 2, 1).data === src1);

  // detection frame from RGBA: constant color -> constant luma, even dims
  const solid = new Uint8ClampedArray(4 * 4 * 4);
  for (let i = 0; i < 16; i++) { solid[i * 4] = 200; solid[i * 4 + 1] = 100; solid[i * 4 + 2] = 50; solid[i * 4 + 3] = 255; }
  const dfSolid = detectionFrameFromRgba(solid, 4, 4, { name: 'solid' });
  const expectLuma = Math.round(((0.2126 * 200 + 0.7152 * 100 + 0.0722 * 50) / 255) * 65535);
  check('detectionFrameFromRgba: constant color -> constant normalized luma',
    dfSolid.width === 4 && dfSolid.mosaic === 2 && dfSolid.data.every((v) => Math.abs(v - expectLuma) <= 1),
    `v=${dfSolid.data[0]} expect=${expectLuma}`);
  // downscale cap + even dims
  const grad = new Uint8ClampedArray(8 * 4 * 4);
  for (let y = 0; y < 4; y++) for (let x = 0; x < 8; x++) {
    const o = (y * 8 + x) * 4, v = x * 30;
    grad[o] = v; grad[o + 1] = v; grad[o + 2] = v; grad[o + 3] = 255;
  }
  const dfGrad = detectionFrameFromRgba(grad, 8, 4, { maxDim: 4 });
  check('detectionFrameFromRgba: long edge capped, dims even',
    dfGrad.width === 4 && dfGrad.height === 2 && dfGrad.width % 2 === 0 && dfGrad.height % 2 === 0,
    `${dfGrad.width}x${dfGrad.height}`);
  check('detectionFrameFromRgba: gradient survives the box average',
    dfGrad.data[0] < dfGrad.data[3] && dfGrad.data[0] < dfGrad.data[1]);
  const dfOdd = detectionFrameFromRgba(new Uint8ClampedArray(5 * 5 * 4).fill(128), 5, 5);
  check('detectionFrameFromRgba: odd dims become even', dfOdd.width === 4 && dfOdd.height === 4);

  // detection frame from a RAW mosaic frame: cell means, black-subtracted,
  // white-normalized (2x2 cells: signals 0 / 2500 / 5000 / 7500 over denom 10000)
  const rawData = new Uint16Array(4 * 4);
  const cellSignal = [[0, 2500], [5000, 7500]];
  for (let y = 0; y < 4; y++) for (let x = 0; x < 4; x++) {
    rawData[y * 4 + x] = 100 + cellSignal[(y / 2) | 0][(x / 2) | 0];
  }
  const dfRaw = detectionFrameFromRaw({
    name: 'raw', width: 4, height: 4, mosaic: 2, data: rawData,
    blackLevel: [100, 100, 100, 100], whiteLevel: 10100, exif: { captureTime: '2024:05:01 12:00:00' },
  });
  const expectRaw = [0, Math.round(0.25 * 65535), Math.round(0.5 * 65535), Math.round(0.75 * 65535)];
  check('detectionFrameFromRaw: cell means normalized 0/¼/½/¾',
    dfRaw.width === 2 && dfRaw.height === 2
    && expectRaw.every((v, i) => Math.abs(dfRaw.data[i] - v) <= 1),
    `got ${[...dfRaw.data]} expect ${expectRaw}`);
  check('detectionFrameFromRaw: capture time carried over',
    Date.parse('2024-05-01T12:00:00Z') - dfRaw.captureTimeMs < 16 * 60 * 60 * 1000
    && dfRaw.captureTimeMs != null);
}

// ---- real preview decode (flashraw, no GPU) ----
{
  const cr3 = new Uint8Array(await readFile(new URL('./fixtures/canon-eos-r5-mark-ii.cr3', import.meta.url)));
  const pv = await decodePreviewRgba(cr3);
  check('decodePreviewRgba picks the 1620x1080 CR3 preview (not full-size)',
    pv?.width === 1620 && pv?.height === 1080 && pv.rgba.length === 1620 * 1080 * 4,
    pv ? `${pv.width}x${pv.height}` : 'null');
  check('decodePreviewRgba returns the capture time',
    typeof pv?.captureTime === 'string' && pv.captureTime.startsWith('2024-08-20'));
  const nef = new Uint8Array(await readFile(new URL('./fixtures/nikon-he-synthetic.nef', import.meta.url)));
  check('decodePreviewRgba rejects the 64px synthetic preview (fallback decode)',
    (await decodePreviewRgba(nef)) === null);
}

// ---- rigid-population align variation (mask-equivalent) ----
// 17x17 grid, tileSize 32 (half-tile 16 l0 px), downscale 2, no padding, frame
// 544x544: the centered-half inner tiles are tx,ty in 5..10 (36 tiles).
{
  const GW = 17, GH = 17, FW = 544;
  const mkTexels = (fill) => {
    const t = new Int32Array(GW * GH * 2);
    for (let ty = 0; ty < GH; ty++) for (let tx = 0; tx < GW; tx++) {
      const [dx, dy] = fill(tx, ty);
      t[(ty * GW + tx) * 2] = dx; t[(ty * GW + tx) * 2 + 1] = dy;
    }
    return t;
  };
  const pop = (texels) => populationAlignVariation(texels, GW, GH, 32, 2, DETECT_SUBJECT_ROI, FW, FW, 0, 0);
  const rigid = pop(mkTexels(() => [3, -2]));
  check('populations align: rigid field scores 0, coverage 1',
    rigid.align === 0 && rigid.coverage === 1, JSON.stringify(rigid));
  // two rigid populations (subject/background): columns 5..8 at (2,1),
  // columns 9..10 at (9,7) -> neither is penalized, coverage 1
  const twoPop = pop(mkTexels((tx) => (tx <= 8 ? [2, 1] : [9, 7])));
  check('populations align: two rigid populations fully cover the region',
    twoPop.align < 0.01 && twoPop.coverage === 1 && twoPop.inlierFraction >= 0.6, JSON.stringify(twoPop));
  // tracking-shot split ~45/40: columns 5..7 + 11..12 background-ish counts
  // approximated by a 20/16 tile split via row bands -> coverage still 1
  const split = pop(mkTexels((tx, ty) => (ty <= 8 ? [0, 0] : [6, -3])));
  check('populations align: near-even subject/background split still covers',
    split.coverage === 1, JSON.stringify(split));
  // deterministic scatter over [-6,6]^2: two populations cover a minority
  const scatter = pop(mkTexels((tx, ty) => [
    ((tx * 73 + ty * 149) % 13) - 6,
    ((tx * 31 + ty * 57) % 13) - 6,
  ]));
  check('populations align: scattered field is not covered by two populations',
    scatter.coverage < 0.7, JSON.stringify(scatter));
  check('populations align: degenerate 1x1 grid is unscoreable (null)',
    populationAlignVariation(new Int32Array([1, 2]), 1, 1, 32, 2, DETECT_SUBJECT_ROI, FW, FW, 0, 0) === null);
  check('link defaults: align gate 1.5 texels, two-population coverage 0.7',
    DETECT_DEFAULTS.alignGate === 1.5 && DETECT_DEFAULTS.minCoverage === 0.7);
}

// ---- run stats ----
const st = runAlignmentStats({ pairs: [{ align: 0.2 }, { align: 0.9 }, { align: null }] });
check('run alignment stats: mean/max over valid align variations',
  st.count === 2 && Math.abs(st.mean - 0.55) < 1e-9 && Math.abs(st.max - 0.9) < 1e-9);
check('no valid align values -> null stats', runAlignmentStats({ pairs: [{ align: null }] }) === null);
check('align link threshold is 2.0 detection level-0 px', DETECT_DEFAULTS.alignThreshold === 2.0);

console.log(failures === 0 ? '\nAll burst-detection checks passed.' : `\n${failures} burst-detection check(s) FAILED`);
process.exit(failures ? 1 : 0);
