// Pure progress-bar planning for the whole burst process (decode →
// inspection prep/alignment → merge → DNG → preview) on ONE monotonic bar.
//
// The stages are contiguous slices of [0, 1] weighted by expected duration
// (main.js supplies EWMA duration estimates; this module is DOM-free so the
// mapping math is unit-testable in test/progress.mjs). Callers map each
// substage's inner 0..1 progress through stageFraction(); main.js's
// setProgress additionally clamps to a high-water mark so the bar never
// runs backwards when a later operation restarts an earlier slice
// (re-inspection, re-merge from the inspector).

export function clamp01(x) {
  return Number.isFinite(x) ? Math.min(1, Math.max(0, x)) : 0;
}

/** Merge work scales with output pixels (zoom²) plus a fixed alignment
 *  cost: normalized so zoom 1 (and flatter pipelines) cost exactly 1. */
export function zoomWorkFactor(zoom) {
  const z = Number.isFinite(zoom) ? Math.min(3, Math.max(1, zoom)) : 1;
  return 0.35 + 0.65 * z * z;
}

/** DNG-write / preview work scales with output megapixels; estimates are
 *  stored normalized per 24 MP (see recordTiming call sites in main.js). */
export function mpScaleOf(outMP) {
  if (!Number.isFinite(outMP) || outMP <= 0) return 1;
  return Math.min(3, Math.max(0.2, outMP / 24));
}

const PER_SHOT_KEY = {
  hq: 'alignMergePerShotHQ',
  sr: 'alignMergePerShotSR',
  lkr: 'alignMergePerShotLKR',
};

/**
 * Plan contiguous [start, end] slices for the whole process.
 * estimates: EWMA ms values (see DEFAULT_TIMINGS in main.js; missing keys
 * fall back to the defaults below). inspect/inspectPrep zero-weight their
 * stages when the flow won't run them (constrained streaming merges), so
 * stageFraction stays defined for every stage name.
 */
export function planProgressStages({
  nShots = 1,
  algorithm = 'fast',
  zoom = 1,
  outMP = null,
  inspect = false,
  inspectPrep = false,
  estimates = {},
} = {}) {
  const est = (key, dflt) => (Number.isFinite(estimates?.[key]) && estimates[key] > 0 ? estimates[key] : dflt);
  const perShotKey = PER_SHOT_KEY[algorithm] ?? 'alignMergePerShot';
  const zoomF = (algorithm === 'sr' || algorithm === 'lkr') ? zoomWorkFactor(zoom) : 1;
  const mpS = mpScaleOf(outMP);
  const weights = [
    ['decode', est('decodePerShot', 120) * nShots],
    ['inspectPrep', inspect && inspectPrep ? est('inspectPrep', 4000) : 0],
    ['inspect', inspect ? est('inspectPerShot', 700) * nShots : 0],
    ['alignMerge', est(perShotKey, 900) * nShots * zoomF],
    ['dng', est('dng', 500) * mpS],
    ['preview', est('preview', 500) * mpS],
  ];
  const total = weights.reduce((a, [, w]) => a + w, 0) || 1;
  const stages = {};
  let acc = 0;
  for (const [name, w] of weights) {
    const end = acc + w / total;
    stages[name] = [acc, end];
    acc = end;
  }
  stages.preview[1] = 1; // exact endpoint despite float summation
  return stages;
}

/** Map a substage's inner 0..1 progress onto the overall bar. */
export function stageFraction(stages, stage, inner) {
  const range = stages?.[stage];
  if (!range) return 0;
  const [start, end] = range;
  return start + (end - start) * clamp01(inner);
}

/**
 * Map an inspection (performInspection) progress event to the inspect
 * stage's inner 0..1: the optional reference trial runs first (~35% of
 * inspection work when it runs; the main alignment then takes the rest),
 * edge-prior alignment rides along with the main alignment's frames.
 */
export function inspectStageInner(p) {
  const total = p?.total > 1 ? p.total : 1;
  const frac = clamp01((p?.frame ?? 0) / total);
  switch (p?.stage) {
    case 'ref-trial': return 0.35 * frac;
    case 'ref-trial-done': return 0.35;
    default: return 0.35 + 0.65 * frac; // 'align' / 'edge-prior-align' / unknown
  }
}

/**
 * Map a merge pipeline's onProgress event ({stage, frame, total}) to the
 * inner 0..1 fraction of the alignMerge stage. Pipelines report per-frame
 * or per-iteration counters that restart (frequency: align pass, then
 * merge iterations 1..4 each counting frames again); this folds those
 * sequences into one monotonic pass weighted by where the work is:
 * frequency alignment ≈20% (one pyramid search per comp frame vs four
 * FFT merge iterations), SR reference prelude ≈5%, LKR noise/coarse
 * prelude ≈12%, everything else is per-frame work.
 */
export function mergeStageInner(p) {
  const total = p?.total > 1 ? p.total : 1;
  const frac = clamp01((p?.frame ?? 0) / total);
  const stage = p?.stage ?? '';
  if (stage === 'align') return 0.2 * frac;
  if (stage === 'edge-prior-align') return 0.2 * frac;
  const m = /^merge (\d+)\/(\d+)$/.exec(stage);
  if (m) {
    const iter = Math.max(1, Number(m[1]));
    const of = Math.max(1, Number(m[2]));
    return Math.min(1, 0.2 + (0.8 * (iter - 1 + frac)) / of);
  }
  switch (stage) {
    case 'prepare': return 0;
    case 'merge-ref': return 0.05;
    case 'superres': return 0.05 + 0.95 * frac;
    case 'noise': return 0.02;
    case 'coarse-align': return 0.08;
    case 'lkr': return 0.12 + 0.88 * frac;
    case 'accumulate-ref': return 1;
    default:
      // 'align+merge' / 'warp+merge' / 'weighted-average' (per-frame pipelines
      // and the striped wrappers' per-band reports): frame fraction as-is.
      return frac;
  }
}
