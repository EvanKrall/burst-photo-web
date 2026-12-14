// Automatic reference-frame selection: rank the burst's frames by how well
// they can serve as the alignment target, and pick the default reference.
//
// Why the reference's sharpness matters so much: every aligner in this app
// measures comparison tiles against the reference — the pyramid search's
// level-0 L1 argmin, the SR Lucas-Kanade refinement (whose per-tile Hessian
// IS the reference's structure tensor), the LK-Reloaded grid refinement and
// the spatial/frequency robustness weights. A motion-blurred reference has
// weak, shallow cost minima: the argmin flips ±1 level-0 texel tile-to-tile
// 1-2 sensor px alignment errors over small areas — exactly the artifacts a
// sharp reference avoids. The center frame (Burst Photo's default) is not
// necessarily the sharp one.
//
// Metric (computed on the pyramid level-0 plane — mosaic-cell means minus
// the black mean, the same plane the finest alignment level searches):
// per sampled patch, the smaller eigenvalue λmin of the structure tensor
// Σ∇∇ᵀ. λmin is the Fisher information for translation in the WORST
// direction (the tile Hessian's conditioning), so it drops under directional
// motion blur even when the along-blur gradient survives, unlike a plain
// Tenengrad/trace sum. Patches are sampled at the SAME positions in every
// frame and each frame's λmin is scored as a log-ratio against the
// burst-median λmin of that patch, medianed over the textured half of the
// patches. The pairing cancels scene content (sky vs. detail patches rank
// frames identically), the median resists patches with moving subjects, and
// a per-frame brightness normalization (λ ∝ intensity²) keeps exposure
// flicker from masquerading as sharpness. Within one burst the exposure is
// uniform, so the noise contribution to λmin is a near-common offset: it
// can shrink log-ratios toward zero but cannot invert the ranking.
//
// The app's "Sharpest frame" reference mode picks the outright sharpest frame
// (sharpestIdx below: argmax logScore, ties to the center) — no centrality
// prior, no trial-confirmation gate: simple to predict, and the user can
// always override with "Make reference". The analyzer also reports a
// centrality-adjusted `combined`/`bestIdx` (the center frame minimizes the
// pose drift to the farthest comparison frame, so a frame k steps from
// center must beat it by ≳exp(0.03·k) in λmin ≈ +1.5% gradient amplitude
// per step to win that adjusted ranking) — retained for diagnostics/tests,
// no longer used for the pick.
//
// Focus is depth-dependent: with a shallow depth of field the frame that is
// sharpest on the SUBJECT may not be sharpest on the large textured
// background (foreground trunk, foliage) that dominates a global patch
// median — measured on a real owl burst, the globally-worst frame was the
// subject-sharpest of the pair the user compared. So when a subject rect is
// known (the AF area from maker notes, read before alignment), the ranking
// can be restricted to dense patches inside that rect
// (analyzeReferenceSharpness(frames, { roi })) — callers fall back to the
// global ranking when the rect has too few textured patches.

export const SHARPNESS_PATCH_L0 = 32;   // sampled patch size, level-0 px
export const SHARPNESS_STEP_L0 = 128;   // patch grid pitch, level-0 px
export const CENTRALITY_PENALTY = 0.03; // log-λmin per frame step from center
export const MIN_INFORMATIVE_PATCHES = 8; // below this the ranking is noise — keep center

function medianOf(values) {
  const sorted = [...values].filter((v) => Number.isFinite(v)).sort((a, b) => a - b);
  if (!sorted.length) return 0;
  const mid = sorted.length >> 1;
  return sorted.length % 2 === 1 ? sorted[mid] : 0.5 * (sorted[mid - 1] + sorted[mid]);
}

// Patch origins (level-0 px) along one axis of length `len` level-0 px:
// every STEP from 0, plus the last full patch flush with the far edge.
function patchOrigins(len) {
  if (len <= 0) return [];
  if (len <= SHARPNESS_PATCH_L0) return [0];
  const origins = [];
  for (let x = 0; x + SHARPNESS_PATCH_L0 <= len; x += SHARPNESS_STEP_L0) origins.push(x);
  const last = len - SHARPNESS_PATCH_L0;
  if (origins[origins.length - 1] !== last) origins.push(last);
  return origins;
}

// Core patch sampler shared by the global grid and the ROI grid: for each
// (originX, originY) in the SAME grid for every frame of the burst, the
// structure tensor's smaller eigenvalue λmin of the level-0
// (mosaic-cell-mean, black-subtracted) plane over a patchW×patchH patch,
// plus the patch mean. Returns { lam, mean, count, level } where `level`
// is the median patch mean (the frame's brightness scalar for flicker
// normalization).
function samplePatchGrid(frame, xs, ys, patchW, patchH) {
  const mosaic = frame.mosaic ?? 2;
  const W = frame.width;
  const data = frame.data;
  const blackLevel = frame.blackLevel?.length
    ? frame.blackLevel.reduce((a, b) => a + b, 0) / frame.blackLevel.length
    : 0;
  const black = Math.max(0, blackLevel);
  const count = xs.length * ys.length;
  const lam = new Float32Array(count);
  const mean = new Float32Array(count);
  const cellArea = mosaic * mosaic;
  const vals = new Float32Array(Math.max(1, patchW * patchH));

  let p = 0;
  for (const oyL0 of ys) {
    for (const oxL0 of xs) {
      const x0 = oxL0 * mosaic, y0 = oyL0 * mosaic;
      let sum = 0;
      for (let cy = 0; cy < patchH; cy++) {
        const row = (y0 + cy * mosaic) * W + x0;
        for (let cx = 0; cx < patchW; cx++) {
          const base = row + cx * mosaic;
          let cell = 0;
          for (let dy = 0; dy < mosaic; dy++) {
            const r = base + dy * W;
            for (let dx = 0; dx < mosaic; dx++) cell += data[r + dx];
          }
          const v = cell / cellArea - black;
          vals[cy * patchW + cx] = v;
          sum += v;
        }
      }
      mean[p] = patchW * patchH > 0 ? sum / (patchW * patchH) : 0;
      if (patchW >= 3 && patchH >= 3) {
        let sxx = 0, syy = 0, sxy = 0, n = 0;
        for (let cy = 1; cy < patchH - 1; cy++) {
          const row = cy * patchW;
          for (let cx = 1; cx < patchW - 1; cx++) {
            const i = row + cx;
            const gx = (vals[i + 1] - vals[i - 1]) / 2;
            const gy = (vals[i + patchW] - vals[i - patchW]) / 2;
            sxx += gx * gx; syy += gy * gy; sxy += gx * gy; n++;
          }
        }
        if (n > 0) {
          sxx /= n; syy /= n; sxy /= n;
          const halfDiff = (sxx - syy) / 2;
          lam[p] = Math.max(0, (sxx + syy) / 2 - Math.sqrt(halfDiff * halfDiff + sxy * sxy));
        }
      }
      p++;
    }
  }
  return { lam, mean, count, level: medianOf(mean) };
}

/**
 * Global-grid sampling: ~400 patches × 32×32 level-0 px per frame
 * regardless of sensor size (origins every STEP_L0 px, last patch flush
 * with the far edge).
 */
export function sampleFrameSharpness(frame) {
  const mosaic = frame.mosaic ?? 2;
  const lw = Math.floor(frame.width / mosaic), lh = Math.floor(frame.height / mosaic);
  return samplePatchGrid(frame, patchOrigins(lw), patchOrigins(lh),
    Math.min(SHARPNESS_PATCH_L0, lw), Math.min(SHARPNESS_PATCH_L0, lh));
}

// Patch origins along one level-0 axis tiling [start, end): patches of
// PATCH_L0 px from `start`, plus the last patch flush with `end`. Small
// rects (a camera AF box can be ~2% of the frame — a handful of 32px
// patches, too few to rank) shrink the patch toward span/4 (floor 8px) so
// the rect still yields a few dozen paired patches. Very large rects thin
// the step so an axis yields at most ~40 origins (≤1600 patches): dense
// tiling visits every pixel of the rect, and past a few hundred paired
// patches the median log-ratio stops gaining precision — the cap bounds
// the sampling cost of whole-frame-ish selections (inspector subject
// boxes/masks can be re-analyzed on every selection change). The grid
// depends only on (len, start, end), so it stays identical across frames.
function roiPatchOrigins(len, start, end) {
  const lo = Math.min(Math.max(0, start), len);
  const hi = Math.min(Math.max(lo, end), len);
  const span = hi - lo;
  if (span < 8) return { origins: [], size: 0 };
  const size = Math.min(SHARPNESS_PATCH_L0, Math.max(8, Math.floor(span / 4)), span);
  const approx = Math.ceil(span / size);
  const step = approx > 40 ? size * Math.ceil(approx / 40) : size;
  const origins = [];
  for (let x = lo; x + size <= hi; x += step) origins.push(x);
  const last = hi - size;
  if (origins[origins.length - 1] !== last) origins.push(last);
  return { origins, size };
}

/**
 * Dense sampling inside a rect (fractions of the frame, e.g. the AF area):
 * 32×32 level-0 patches tiling the rect. The patch grid depends only on
 * (frame size, rect), so it is identical across the burst's frames.
 */
export function sampleFrameSharpnessRoi(frame, roi) {
  const mosaic = frame.mosaic ?? 2;
  const lw = Math.floor(frame.width / mosaic), lh = Math.floor(frame.height / mosaic);
  const ax = roiPatchOrigins(lw, Math.floor(roi.x0 * lw), Math.ceil(roi.x1 * lw));
  const ay = roiPatchOrigins(lh, Math.floor(roi.y0 * lh), Math.ceil(roi.y1 * lh));
  if (!ax.origins.length || !ay.origins.length) {
    return { lam: new Float32Array(0), mean: new Float32Array(0), count: 0, level: 0 };
  }
  return samplePatchGrid(frame, ax.origins, ay.origins, ax.size, ay.size);
}

/**
 * Rank a burst's frames (capture order) by alignment-target quality.
 * `frames` are decode records ({width, height, data, blackLevel, mosaic});
 * each frame's samples are computed once and cached on the record
 * (`sharpSamples`) so repeated calls (load → merge fallback) are free —
 * callers may also pre-sample during decode via sampleFrameSharpness to
 * hide the cost under the parallel RAW decode.
 *
 * Returns { centerIdx, bestIdx, patchCount, informativePatchCount,
 *           scores: [{ idx, logScore, combined, ratio, medianLambda }] }
 * where logScore is the median log λmin ratio vs. the burst median patch
 * (0 = median frame), ratio = exp(logScore/2) is the corresponding
 * gradient-amplitude ratio (the user-facing "×1.08 sharpness"), and
 * combined = logScore − CENTRALITY_PENALTY·|idx − centerIdx| is what
 * bestIdx maximizes. With too few textured patches (tiny/flat bursts) all
 * scores stay 0 and bestIdx is the center frame.
 *
 * options.roi ({x0,y0,x1,y1} fractions, e.g. the AF area): rank by patches
 * inside the rect instead of the global grid (dense tiling, cached per rect
 * on `sharpRoiSamples`). The result carries roiUsed — false when the rect
 * has too few informative patches, in which case scores are all 0 and the
 * caller should fall back to a global analysis.
 *
 * options.mask ({data|mask: Uint8Array, width, height} in frame fractions,
 * from src/segment.js): rank by patches INSIDE the subject mask instead of a
 * rect — dense patches over the mask bbox, restricted to patches whose
 * mask coverage is ≥50% (integral-image coverage per patch). Takes
 * precedence over roi; maskUsed is false (scores 0, caller falls back) for
 * empty/degenerate masks (coverage >90% of frame, tiny bbox, <8 informative
 * patches). maskBbox (fractions) rides along for the trial rect.
 */
export function analyzeReferenceSharpness(frames, { roi = null, mask = null } = {}) {
  const n = frames.length;
  const centerIdx = Math.floor(n / 2);
  const scores = frames.map((_, idx) => ({
    idx, logScore: 0, combined: 0, ratio: 1, medianLambda: 0,
  }));
  const done = (patchCount, informativePatchCount, extra = {}) => ({
    centerIdx, bestIdx: centerIdx, patchCount, informativePatchCount, scores,
    roiUsed: false, roi: null, maskUsed: false, maskBbox: null, ...extra,
  });
  if (n < 2) return done(0, 0);

  // Optional mask path: dense patches over the mask bbox, coverage-filtered.
  let maskBbox = null;
  let patchOk = null; // Uint8Array per patch index when the mask path is active
  const maskData = mask ? (mask.data ?? mask.mask) : null;
  if (maskData && mask.width > 0 && mask.height > 0 && !roi) {
    const mw = mask.width, mh = mask.height, data = maskData;
    let minX = mw, minY = mh, maxX = -1, maxY = -1, covered = 0;
    for (let i = 0; i < data.length; i++) {
      if (data[i]) {
        covered++;
        const x = i % mw, y = (i / mw) | 0;
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
    const coverage = covered / (mw * mh);
    if (covered > 0 && coverage <= 0.9) {
      maskBbox = { x0: minX / mw, y0: minY / mh, x1: (maxX + 1) / mw, y1: (maxY + 1) / mh };
    }
  }

  const roiKey = roi ? [roi.x0, roi.y0, roi.x1, roi.y1].map((v) => v.toFixed(3)).join(',') : null;
  const samples = frames.map((f) => {
    if (maskBbox) {
      // Same bbox-grid samples as the rect path (cached per bbox rect): only
      // the ≥50%-coverage patch filter below depends on the mask pixels, so
      // mask edits inside an unchanged bbox (paint strokes) reuse them.
      const maskKey = [maskBbox.x0, maskBbox.y0, maskBbox.x1, maskBbox.y1].map((v) => v.toFixed(3)).join(',');
      if (!f.sharpRoiSamples || f.sharpRoiSamplesKey !== maskKey) {
        f.sharpRoiSamples = sampleFrameSharpnessRoi(f, maskBbox);
        f.sharpRoiSamplesKey = maskKey;
      }
      return f.sharpRoiSamples;
    }
    if (roi) {
      if (!f.sharpRoiSamples || f.sharpRoiSamplesKey !== roiKey) {
        f.sharpRoiSamples = sampleFrameSharpnessRoi(f, roi);
        f.sharpRoiSamplesKey = roiKey;
      }
      return f.sharpRoiSamples;
    }
    if (!f.sharpSamples) f.sharpSamples = sampleFrameSharpness(f);
    return f.sharpSamples;
  });
  if (maskBbox) {
    // Per-patch mask coverage via an integral image over the mask.
    const mw = mask.width, mh = mask.height, data = maskData;
    const integral = new Float64Array((mw + 1) * (mh + 1));
    for (let y = 0; y < mh; y++) {
      let rowSum = 0;
      for (let x = 0; x < mw; x++) {
        rowSum += data[y * mw + x] ? 1 : 0;
        integral[(y + 1) * (mw + 1) + x + 1] = integral[y * (mw + 1) + x + 1] + rowSum;
      }
    }
    const rectSum = (x0, y0, x1, y1) => {
      const xa = Math.max(0, Math.min(mw, Math.round(x0))), xb = Math.max(xa, Math.min(mw, Math.round(x1)));
      const ya = Math.max(0, Math.min(mh, Math.round(y0))), yb = Math.max(ya, Math.min(mh, Math.round(y1)));
      const W = mw + 1;
      return integral[yb * W + xb] - integral[ya * W + xb] - integral[yb * W + xa] + integral[ya * W + xa];
    };
    const mosaic0 = frames[0].mosaic ?? 2;
    const lw = Math.floor(frames[0].width / mosaic0), lh = Math.floor(frames[0].height / mosaic0);
    const ax = roiPatchOrigins(lw, Math.floor(maskBbox.x0 * lw), Math.ceil(maskBbox.x1 * lw));
    const ay = roiPatchOrigins(lh, Math.floor(maskBbox.y0 * lh), Math.ceil(maskBbox.y1 * lh));
    patchOk = new Uint8Array(samples[0].count);
    let p = 0;
    for (const oy of ay.origins) {
      for (const ox of ax.origins) {
        const mx0 = (ox / lw) * mw, mx1 = ((ox + ax.size) / lw) * mw;
        const my0 = (oy / lh) * mh, my1 = ((oy + ay.size) / lh) * mh;
        const area = Math.max(1, (mx1 - mx0) * (my1 - my0));
        if (p < patchOk.length && rectSum(mx0, my0, mx1, my1) / area >= 0.5) patchOk[p] = 1;
        p++;
      }
    }
  }
  const count = samples[0].count;
  if (!count || samples.some((s) => s.count !== count)) return done(0, 0);

  // Per-frame brightness normalization: λ scales with intensity², so rescale
  // every frame's λ by (burstLevel/frameLevel)² (levels are median patch
  // means). Keeps flicker from ranking as sharpness.
  const burstLevel = medianOf(samples.map((s) => s.level));
  const normLam = samples.map((s) => {
    const f = s.level > 0 && burstLevel > 0 ? (burstLevel / s.level) ** 2 : 1;
    return f === 1 ? s.lam : Float32Array.from(s.lam, (v) => v * f);
  });

  // Per-patch burst median and the informative (textured) patch subset:
  // the top half by median λmin — flat patches carry no alignment signal
  // and would only dilute the ranking toward zero. On the mask path the
  // candidate pool is first restricted to ≥50%-coverage patches and the
  // threshold is taken within that pool.
  const medLam = new Float32Array(count);
  for (let t = 0; t < count; t++) {
    medLam[t] = medianOf(normLam.map((l) => l[t]));
  }
  const pool = patchOk ? Array.from({ length: count }, (_, t) => t).filter((t) => patchOk[t]) : null;
  const threshold = medianOf(pool ? pool.map((t) => medLam[t]) : medLam);
  const informative = [];
  for (let t = 0; t < count; t++) {
    if (patchOk && !patchOk[t]) continue;
    if (medLam[t] > 0 && medLam[t] >= threshold) informative.push(t);
  }
  if (threshold <= 0 || informative.length < MIN_INFORMATIVE_PATCHES) {
    return done(count, informative.length);
  }

  const eps = threshold * 1e-3;
  for (let f = 0; f < n; f++) {
    const ratios = informative.map((t) => Math.log((normLam[f][t] + eps) / (medLam[t] + eps)));
    scores[f].logScore = medianOf(ratios);
    scores[f].medianLambda = medianOf(informative.map((t) => normLam[f][t]));
    scores[f].ratio = Math.exp(scores[f].logScore / 2);
  }

  let bestIdx = centerIdx, bestCombined = -Infinity;
  for (const s of scores) {
    s.combined = s.logScore - CENTRALITY_PENALTY * Math.abs(s.idx - centerIdx);
    if (s.combined > bestCombined + 1e-12) {
      bestCombined = s.combined;
      bestIdx = s.idx;
    }
  }
  return {
    centerIdx, bestIdx, patchCount: count, informativePatchCount: informative.length, scores,
    roiUsed: !!roi || !!maskBbox, roi: maskBbox ?? roi ?? null,
    maskUsed: !!maskBbox, maskBbox,
  };
}

/**
 * The sharpest frame: argmax logScore (highest √λmin ratio), outright —
 * no centrality penalty, no trial confirmation. Exact ties (identical
 * frames score exactly 0) go to the frame nearest `centerIdx`, then the
 * lowest index, so an unscoreable burst (all-zero scores) falls back to
 * the center. This is the app's "Sharpest frame" mode's pick (global scores
 * when no subject is known, subject-area scores when one is).
 */
export function sharpestIdx(scores, centerIdx) {
  let best = null;
  for (const s of scores ?? []) {
    if (!s || !Number.isFinite(s.logScore) || !Number.isInteger(s.idx)) continue;
    if (!best || s.logScore > best.logScore + 1e-12
      || (Math.abs(s.logScore - best.logScore) <= 1e-12
        && Math.abs(s.idx - centerIdx) < Math.abs(best.idx - centerIdx))) {
      best = s;
    }
  }
  return best ? best.idx : centerIdx;
}
