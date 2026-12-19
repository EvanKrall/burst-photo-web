// CPU checks for automatic burst detection (src/burst/detect.js): the pure
// helpers only — capture-time parsing and bridging gaps, the luma histogram
// distance, and the greedy run grouping (bridged frames, max bridge, minimum
// length, nearest-link preference). The GPU pair scoring runs in
// test/smoke.browser.mjs (T20).

import {
  parseCaptureTime, maxAdjacentGapSeconds, lumaHistogram, histogramDistance,
  buildBurstRuns, nextPairToScore, runAlignmentStats, DETECT_DEFAULTS,
} from '../src/burst/detect.js';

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

// ---- run stats ----
const st = runAlignmentStats({ pairs: [{ ncc: 0.9 }, { ncc: 0.6 }, { ncc: null }] });
check('run alignment stats: mean/min over valid NCCs',
  st.count === 2 && Math.abs(st.mean - 0.75) < 1e-9 && Math.abs(st.min - 0.6) < 1e-9);
check('no valid NCCs -> null stats', runAlignmentStats({ pairs: [{ ncc: null }] }) === null);

console.log(failures === 0 ? '\nAll burst-detection checks passed.' : `\n${failures} burst-detection check(s) FAILED`);
process.exit(failures ? 1 : 0);
