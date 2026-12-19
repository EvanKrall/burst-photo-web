// Segmentation-aware alignment prior (pure JS, DOM/GPU-free, unit-testable).
//
// The pyramid matcher picks each tile's flow independently, so on ambiguous
// tiles (blur, noise, repetitive texture) its argmin flips ±1–2 level-0 px
// between neighbors — the "bumpy" fields the inspector shows on real bursts.
// This module supplies the missing coherence term: tiles inside one segment
// (the SlimSAM subject mask, or a user-drawn box — segmentation and refinement
// are separate steps; this consumes whatever subject selection is current)
// should move together, following a per-segment affine motion (rotation /
// scale / pose gradients across the object are free), while tiles near the
// segment boundary get a *bimodal* prior with one well per side, since SAM's
// edges are conservative (feathers, feet) and a boundary tile's window may
// genuinely contain either motion.
//
// The prior is a tie-break, not a straitjacket: its maximum cost is capped at
// SEG_PRIOR_CAP_FRAC of the tile's best data cost (times the user's strength),
// so a tile whose data clearly demands a discontinuous flow keeps it.
//
// Geometry matches the rest of the app (see viz.alignmentVariationInMask /
// inspect.js): tile (tx,ty) has its window at padded level-0 origin
// (tx·tileSize/2, ty·tileSize/2) of size tileSize, i.e. sensor-px origin
// (tx·tileSize/2·downscale − padX, ...) with extent tileSize·downscale.
// geom: {gridW, gridH, tileSize, downscale, frameW, frameH, padX, padY}.

const clamp = (v, lo, hi) => Math.min(Math.max(v, lo), hi);

/** Max prior penalty as a fraction of a tile's best data cost (× strength). */
export const SEG_PRIOR_CAP_FRAC = 0.15;

export function gridGeomFrom({ gridW, gridH, tileSize, downscale, frameW, frameH, padX = 0, padY = 0 }) {
  return { gridW, gridH, tileSize, downscale, frameW, frameH, padX, padY };
}

/** Frame-fraction rect of tile (tx,ty)'s window (unclamped — may exceed [0,1] at the padded edges). */
export function tileWindowFractions(tx, ty, g) {
  const half = g.tileSize / 2;
  return {
    x0: (tx * half * g.downscale - g.padX) / g.frameW,
    x1: ((tx * half + g.tileSize) * g.downscale - g.padX) / g.frameW,
    y0: (ty * half * g.downscale - g.padY) / g.frameH,
    y1: ((ty * half + g.tileSize) * g.downscale - g.padY) / g.frameH,
  };
}

function resolveSubject(subject) {
  // {kind:'mask', mask:{mask|data,width,height}} | {kind:'box', roi} | raw mask | raw roi
  const inner = subject?.mask ?? subject;
  const data = inner?.mask ?? inner?.data;
  if (data && inner.width && inner.height) return { mask: { data, width: inner.width, height: inner.height } };
  const roi = subject?.roi ?? (subject && subject.x0 !== undefined ? subject : null);
  if (roi) return { roi };
  return {};
}

/**
 * Per-tile subject coverage in [0,1]: for a mask subject, the fraction of the
 * tile window's in-frame pixels inside the mask (integral image); for a box
 * subject, the window/box overlap fraction.
 */
export function subjectCoverageGrid(subject, g) {
  const n = g.gridW * g.gridH;
  const out = new Float32Array(n);
  const { mask, roi } = resolveSubject(subject);

  if (mask) {
    const mw = mask.width, mh = mask.height;
    const integral = new Float64Array((mw + 1) * (mh + 1));
    for (let y = 0; y < mh; y++) {
      let rowSum = 0;
      const srcRow = y * mw, dstRow = (y + 1) * (mw + 1), upRow = y * (mw + 1);
      for (let x = 0; x < mw; x++) {
        rowSum += mask.data[srcRow + x] > 0 ? 1 : 0;
        integral[dstRow + x + 1] = integral[upRow + x + 1] + rowSum;
      }
    }
    const at = (x, y) => integral[y * (mw + 1) + x];
    for (let ty = 0; ty < g.gridH; ty++) {
      for (let tx = 0; tx < g.gridW; tx++) {
        const r = tileWindowFractions(tx, ty, g);
        const px0 = clamp(Math.floor(r.x0 * mw), 0, mw), px1 = clamp(Math.ceil(r.x1 * mw), 0, mw);
        const py0 = clamp(Math.floor(r.y0 * mh), 0, mh), py1 = clamp(Math.ceil(r.y1 * mh), 0, mh);
        const denom = (px1 - px0) * (py1 - py0);
        if (!denom) continue;
        const covered = at(px1, py1) - at(px0, py1) - at(px1, py0) + at(px0, py0);
        out[ty * g.gridW + tx] = covered / denom;
      }
    }
    return out;
  }

  if (roi) {
    const bx0 = Math.min(roi.x0, roi.x1), bx1 = Math.max(roi.x0, roi.x1);
    const by0 = Math.min(roi.y0, roi.y1), by1 = Math.max(roi.y0, roi.y1);
    for (let ty = 0; ty < g.gridH; ty++) {
      for (let tx = 0; tx < g.gridW; tx++) {
        const r = tileWindowFractions(tx, ty, g);
        const wx0 = clamp(r.x0, 0, 1), wx1 = clamp(r.x1, 0, 1);
        const wy0 = clamp(r.y0, 0, 1), wy1 = clamp(r.y1, 0, 1);
        const winArea = (wx1 - wx0) * (wy1 - wy0);
        if (!winArea) continue;
        const iw = Math.min(wx1, bx1) - Math.max(wx0, bx0);
        const ih = Math.min(wy1, by1) - Math.max(wy0, by0);
        if (iw > 0 && ih > 0) out[ty * g.gridW + tx] = (iw * ih) / winArea;
      }
    }
  }
  return out;
}

/** Separable box blur (edge-replicated) of a grid; radius 0 returns a copy. */
export function blurGrid(values, w, h, radius) {
  const r = Math.round(radius);
  if (!(r > 0)) return Float32Array.from(values);
  const tmp = new Float32Array(w * h), out = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      let s = 0;
      for (let k = -r; k <= r; k++) s += values[row + clamp(x + k, 0, w - 1)];
      tmp[row + x] = s / (2 * r + 1);
    }
  }
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let s = 0;
      for (let k = -r; k <= r; k++) s += tmp[clamp(y + k, 0, h - 1) * w + x];
      out[y * w + x] = s / (2 * r + 1);
    }
  }
  return out;
}

/**
 * Prior side-weight α per tile in [0.05, 0.95]: 0.95 deep inside the subject,
 * 0.05 deep outside, ~0.5 at the boundary. α_blurred is the coverage blurred
 * by `bandTiles` (the uncertain edge band's half-width, in tiles); α maps it
 * away from the extremes so neither mode's well is ever infinitely deep.
 */
export function priorAlphaGrid(coverage, w, h, bandTiles) {
  const blurred = blurGrid(coverage, w, h, bandTiles);
  const alpha = new Float32Array(w * h);
  for (let i = 0; i < alpha.length; i++) alpha[i] = 0.05 + 0.9 * blurred[i];
  return { alpha, blurred };
}

// ------------------------------------------------------- dense edge maps
//
// A dense semantic edge map (edge probability per pixel in [0,1]: high along
// boundaries that separate different objects, ~0 inside one object) gives a
// MEASURED same-side probability between adjacent tiles, independent of any
// subject selection: pairwise motion penalties are scaled by
// `1 - edgeProb(segment between the tile centers)` instead of the subject
// α-based factor. Sources are exclusive (chosen in src/edge_prior.js):
// SlimSAM boundary accumulation (src/segment.js semanticEdgeMap) by
// default, or depth-gradient edges (src/depth.js) when the depth-edge
// prior is checked. combineEdgeMaps (probabilistic union) is retained as
// a utility but no longer used by the provider.

/** Resolve an edge-map-like object ({edge|data, width, height}) to {data,width,height}, or null. */
export function edgeMapData(edgeMap) {
  const d = edgeMap?.edge ?? edgeMap?.data;
  if (d && edgeMap.width && edgeMap.height) return { data: d, width: edgeMap.width, height: edgeMap.height };
  return null;
}

/** Bilinear sample of a grid at frame fractions (fx, fy); fractions clamp to the border. */
export function sampleGridBilinear(data, w, h, fx, fy) {
  const gx = clamp(fx, 0, 1) * (w - 1), gy = clamp(fy, 0, 1) * (h - 1);
  const x0 = Math.floor(gx), y0 = Math.floor(gy);
  const x1 = Math.min(w - 1, x0 + 1), y1 = Math.min(h - 1, y0 + 1);
  const tx = gx - x0, ty = gy - y0;
  const v00 = data[y0 * w + x0], v10 = data[y0 * w + x1];
  const v01 = data[y1 * w + x0], v11 = data[y1 * w + x1];
  return (v00 * (1 - tx) + v10 * tx) * (1 - ty) + (v01 * (1 - tx) + v11 * tx) * ty;
}

/**
 * Per-tile-pair same-side weights from a dense edge map: for the segment
 * between two horizontally/vertically adjacent tile CENTERS (frame-fraction
 * centers fx[tx], fy[ty]), weight = 1 - max edge probability sampled along
 * the segment. Returns {hW: Float32Array((w-1)*h), vW: Float32Array(w*(h-1))}
 * indexed [ty*(w-1)+tx] / [ty*w+tx]. A null/empty edge map yields all-ones
 * (no modulation) — callers can pass the result unconditionally.
 */
export function tileEdgeWeights(edgeMap, w, h, fx, fy) {
  const em = edgeMapData(edgeMap);
  const hW = new Float32Array(Math.max(0, w - 1) * h).fill(1);
  const vW = new Float32Array(Math.max(0, h - 1) * w).fill(1);
  if (!em || w < 1 || h < 1) return { hW, vW };
  const { data, width: ew, height: eh } = em;
  const segMax = (x0f, y0f, x1f, y1f) => {
    const distPx = Math.hypot((x1f - x0f) * ew, (y1f - y0f) * eh);
    const n = Math.max(2, Math.min(16, Math.ceil(distPx / 2)));
    let m = 0;
    for (let k = 0; k < n; k++) {
      const t = (k + 0.5) / n;
      const v = sampleGridBilinear(data, ew, eh, x0f + (x1f - x0f) * t, y0f + (y1f - y0f) * t);
      if (v > m) m = v;
    }
    return Math.min(1, m);
  };
  for (let ty = 0; ty < h; ty++) {
    for (let tx = 0; tx < w - 1; tx++) {
      hW[ty * (w - 1) + tx] = 1 - segMax(fx[tx], fy[ty], fx[tx + 1], fy[ty]);
    }
    if (ty < h - 1) {
      for (let tx = 0; tx < w; tx++) {
        vW[ty * w + tx] = 1 - segMax(fx[tx], fy[ty], fx[tx], fy[ty + 1]);
      }
    }
  }
  return { hW, vW };
}

/** Frame-fraction centers of each tile column/row for a level-0 grid geom (tileWindowFractions' centers, clamped). */
export function tileCenterFractions(g) {
  const fx = new Float32Array(g.gridW), fy = new Float32Array(g.gridH);
  for (let tx = 0; tx < g.gridW; tx++) {
    const r = tileWindowFractions(tx, 0, g);
    fx[tx] = clamp((r.x0 + r.x1) / 2, 0, 1);
  }
  for (let ty = 0; ty < g.gridH; ty++) {
    const r = tileWindowFractions(0, ty, g);
    fy[ty] = clamp((r.y0 + r.y1) / 2, 0, 1);
  }
  return { fx, fy };
}

/**
 * Probabilistic-union combination of two edge maps (either source seeing a
 * boundary counts): out = 1 - (1-a)(1-gainB*b). The result takes a's
 * resolution (b is resampled bilinearly); a null side passes the other
 * through. gainB lets a noisier source (depth) contribute at partial weight.
 */
export function combineEdgeMaps(a, b, { gainB = 1 } = {}) {
  const ma = edgeMapData(a), mb = edgeMapData(b);
  if (!ma && !mb) return null;
  if (!ma) return { edge: Float32Array.from(mb.data), width: mb.width, height: mb.height };
  if (!mb) return { edge: Float32Array.from(ma.data), width: ma.width, height: ma.height };
  const { width: w, height: h } = ma;
  const out = new Float32Array(w * h);
  const sameRes = mb.width === w && mb.height === h;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      const av = clamp(ma.data[i], 0, 1);
      const bv = sameRes
        ? clamp(mb.data[i], 0, 1)
        : clamp(sampleGridBilinear(mb.data, mb.width, mb.height, (x + 0.5) / w, (y + 0.5) / h), 0, 1);
      out[i] = 1 - (1 - av) * (1 - clamp(gainB, 0, 1) * bv);
    }
  }
  return { edge: out, width: w, height: h };
}

// ------------------------------------------------------------------ motion fits

function medianOf(arr) {
  if (!arr.length) return 0;
  const s = Float32Array.from(arr).sort();
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : 0.5 * (s[m - 1] + s[m]);
}

/** Weighted least-squares affine (shared design for dx/dy); null when singular. */
function fitAffineWeighted(xs, ys, dxs, dys, ws, cx, cy) {
  let s00 = 0, s01 = 0, s11 = 0, sw = 0;
  let bx0 = 0, bx1 = 0, bx2 = 0, by0 = 0, by1 = 0, by2 = 0;
  for (let i = 0; i < xs.length; i++) {
    const x = xs[i] - cx, y = ys[i] - cy, wgt = ws[i];
    s00 += wgt * x * x; s01 += wgt * x * y; s11 += wgt * y * y; sw += wgt;
    bx0 += wgt * x * dxs[i]; bx1 += wgt * y * dxs[i]; bx2 += wgt * dxs[i];
    by0 += wgt * x * dys[i]; by1 += wgt * y * dys[i]; by2 += wgt * dys[i];
  }
  // solve the 3x3 normal equations by Cramer's rule on the shared XtWX;
  // design columns are (x, y, 1): XtWX = [[s00,s01,sx],[s01,s11,sy],[sx,sy,sw]]
  let sx = 0, sy = 0;
  for (let i = 0; i < xs.length; i++) { sx += ws[i] * (xs[i] - cx); sy += ws[i] * (ys[i] - cy); }
  const N = [[s00, s01, sx], [s01, s11, sy], [sx, sy, sw]];
  const det = (m) => m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
    - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
    + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
  const D = det(N);
  if (!Number.isFinite(D) || Math.abs(D) < 1e-9) return null;
  const solve3 = (v) => {
    const col = (j) => { const m = N.map((row, i) => row.map((val, k) => (k === j ? v[i] : val))); return det(m) / D; };
    return [col(0), col(1), col(2)];
  };
  const mx = solve3([bx0, bx1, bx2]);
  const my = solve3([by0, by1, by2]);
  return [mx[0], mx[1], mx[2], my[0], my[1], my[2]];
}

/** Evaluate a motion model {kind:'affine',cx,cy,m:[a,b,tx,c,d,ty]} | {kind:'translation',dx,dy} at tile (tx,ty). */
export function evalMotionModel(model, tx, ty) {
  if (!model) return [0, 0];
  if (model.kind === 'translation') return [model.dx, model.dy];
  const x = tx - model.cx, y = ty - model.cy, m = model.m;
  return [m[0] * x + m[1] * y + m[2], m[3] * x + m[4] * y + m[5]];
}

/**
 * Robust per-segment motion model over the tiles where coreMask > 0, fit to
 * `flows` (per-tile [dx,dy] pairs, any array-like). IRLS with Huber weights:
 * a minority of flipped tiles (the very noise this prior exists to remove)
 * gets downweighted rather than dragging the fit. Optional seedModel (an
 * affine/translation model, e.g. a data-driven seed flow + background
 * gradient) initializes the weights so a majority-wrong initial grid can
 * still converge onto the seed's mode. Falls back to a translation (median)
 * model for small/degenerate cores. Returns null when the core is empty.
 */
export function fitMotionModel(flows, w, h, coreMask, { seedModel = null } = {}) {
  const xs = [], ys = [], dxs = [], dys = [];
  for (let ty = 0; ty < h; ty++) {
    for (let tx = 0; tx < w; tx++) {
      const i = ty * w + tx;
      if (!coreMask[i]) continue;
      xs.push(tx); ys.push(ty); dxs.push(flows[2 * i]); dys.push(flows[2 * i + 1]);
    }
  }
  const n = xs.length;
  if (!n) return null;
  const translationModel = () => {
    const model = { kind: 'translation', dx: medianOf(dxs), dy: medianOf(dys), coreCount: n };
    return model;
  };
  if (n < 8) return withResidual(translationModel());

  // centroid for conditioning; IRLS refits around it
  let cx = 0, cy = 0;
  for (let i = 0; i < n; i++) { cx += xs[i]; cy += ys[i]; }
  cx /= n; cy /= n;
  const spread = () => {
    let sx = 0, sy = 0;
    for (let i = 0; i < n; i++) { sx += (xs[i] - cx) ** 2; sy += (ys[i] - cy) ** 2; }
    return sx > 0 && sy > 0;
  };
  if (!spread()) return withResidual(translationModel());

  let model = null;
  if (seedModel?.kind === 'affine') model = seedModel;
  else if (seedModel?.kind === 'translation') {
    model = { kind: 'affine', cx, cy, m: [0, 0, seedModel.dx, 0, 0, seedModel.dy] };
  } else {
    // robust start: component-median translation (flips are a minority, so
    // the median sits on the true mode and the first Huber round already
    // downweights them before the first affine fit)
    model = { kind: 'translation', dx: medianOf(dxs), dy: medianOf(dys) };
  }
  let weights = new Float64Array(n).fill(1);
  for (let iter = 0; iter < 6; iter++) {
    if (!model) {
      const m = fitAffineWeighted(xs, ys, dxs, dys, weights, cx, cy);
      if (!m) return withResidual(translationModel());
      model = { kind: 'affine', cx, cy, m };
    }
    // Huber weights from residuals to the current model
    const res = new Float64Array(n);
    const resList = new Array(n);
    for (let i = 0; i < n; i++) {
      const [px, py] = evalMotionModel(model, xs[i], ys[i]);
      const r = Math.hypot(dxs[i] - px, dys[i] - py);
      res[i] = r; resList[i] = r;
    }
    const sigma = Math.max(0.6, 1.4826 * medianOf(resList));
    if (iter < 2) {
      // Huber first (forgiving while the model is still settling)
      const k = 1.345 * sigma;
      for (let i = 0; i < n; i++) weights[i] = Math.min(1, k / Math.max(res[i], 1e-9));
    } else {
      // then Tukey biweight: hard-reject residuals beyond 3σ so a flipped
      // minority stops pulling the fit at all
      const c = 3 * sigma;
      for (let i = 0; i < n; i++) {
        const u = res[i] / c;
        weights[i] = u >= 1 ? 0 : (1 - u * u) * (1 - u * u);
      }
    }
    const m = fitAffineWeighted(xs, ys, dxs, dys, weights, cx, cy);
    if (!m) break;
    model = { kind: 'affine', cx, cy, m };
  }
  return withResidual(model);

  function withResidual(mdl) {
    if (!mdl) return null;
    const res = new Array(n);
    for (let i = 0; i < n; i++) {
      const [px, py] = evalMotionModel(mdl, xs[i], ys[i]);
      res[i] = Math.hypot(dxs[i] - px, dys[i] - py);
    }
    mdl.residualMedian = medianOf(res);
    mdl.coreCount = n;
    return mdl;
  }
}

/**
 * Per-tile background-mode prediction: component-wise median flow of nearby
 * valid (core-background) tiles, window radius 2 then 4, falling back to
 * `fallbackModel` (a global affine) or zero. Local, because the background
 * is parallax — several depths — not one rigid body.
 */
export function localMedianPrediction(flows, w, h, validMask, fallbackModel = null) {
  const out = new Float32Array(w * h * 2);
  const medInWindow = (tx, ty, r) => {
    const xs = [], ys = [];
    for (let y = Math.max(0, ty - r); y <= Math.min(h - 1, ty + r); y++) {
      for (let x = Math.max(0, tx - r); x <= Math.min(w - 1, tx + r); x++) {
        const i = y * w + x;
        if (!validMask[i]) continue;
        xs.push(flows[2 * i]); ys.push(flows[2 * i + 1]);
      }
    }
    if (xs.length < 3) return null;
    return [medianOf(xs), medianOf(ys)];
  };
  for (let ty = 0; ty < h; ty++) {
    for (let tx = 0; tx < w; tx++) {
      const pred = medInWindow(tx, ty, 2) ?? medInWindow(tx, ty, 4) ?? evalMotionModel(fallbackModel, tx, ty);
      const i = (ty * w + tx) * 2;
      out[i] = pred[0]; out[i + 1] = pred[1];
    }
  }
  return out;
}

/**
 * Bimodal prior factor in [0,1): a soft-minimum (log-sum-exp) of the squared
 * distances to the two mode predictions (subject / background), weights α and
 * 1−α, through a saturating exponential. At α=0.95 the subject well costs
 * ~0.05 and the background well ~0.95; at α=0.5 both wells cost ~0.29 — two
 * equal peaks. Multiply by the tile's prior scale (cap × strength × best
 * data cost) to get an energy in data units; the saturation bounds the
 * penalty so a strongly-supported discontinuous flow always wins.
 */
export function priorFactor(fx, fy, pin, pout, alpha, sigma) {
  const a = clamp(alpha, 0.001, 0.999);
  const s2 = 2 * sigma * sigma;
  const din = (fx - pin[0]) ** 2 + (fy - pin[1]) ** 2;
  const dout = (fx - pout[0]) ** 2 + (fy - pout[1]) ** 2;
  const m = Math.min(din, dout);
  const e = a * Math.exp(-(din - m) / s2) + (1 - a) * Math.exp(-(dout - m) / s2);
  const deff2 = m - s2 * Math.log(Math.max(e, 1e-300));
  return 1 - Math.exp(-deff2 / s2);
}

// ------------------------------------------------------------------ ICM relaxation

/**
 * Iterated Conditional Modes relaxation of a flow field over a region:
 * sweep the region tiles (raster order); each tile adopts the candidate
 * minimizing data cost + bimodal prior + pairwise terms against its 4
 * neighbors' current flows (neighbors outside the region stay fixed).
 * Ties keep the tile's current flow. Stops early on a changeless sweep.
 *
 * Candidates are stored compactly per region tile: candIndex[tile] is the
 * tile's candidate-row ordinal (or −1 when the tile has none), with
 * candDx/candDy/candCost laid out stride-wide per row. initFlows/alpha/
 * predIn/predOut/priorScale are full-grid arrays.
 *
 * opts: {w,h, regionList, candIndex, candDx, candDy, candCost, candStride,
 *        initFlows, alpha, predIn, predOut, priorScale,
 *        sigma=1, pairStrength=0.5, sweeps=3, onSweep(sweep, changed),
 *        pairWeights?: {hW, vW} same-side weights from tileEdgeWeights —
 *        the subject-α same-side factor is multiplied by the measured edge
 *        weight, so smoothing stops at semantic/depth boundaries even inside
 *        one subject side}

 * ASYNC: yields to the event loop between sweeps and whenever a sweep runs
 * past ~12 ms (rAF in browsers, setTimeout elsewhere), so long relaxations
 * never block input/painting for seconds at a time. Results are identical
 * to the synchronous loop (same energies, same order) — only the pauses
 * are new. The static per-candidate prior energies and per-tile neighbor
 * weights (both sweep-invariant) are precomputed once up front.
 *
 * resolves to {flows: Float32Array(2n, updated copy), changedTiles, sweepsRun}
 */
export async function relaxRegion(opts) {
  const {
    w, h, regionList, candIndex, candDx, candDy, candCost, candStride,
    initFlows, alpha, predIn, predOut, priorScale,
    sigma = 1, pairStrength = 0.5, sweeps = 3, onSweep = null, pairWeights = null,
  } = opts;
  const flows = Float32Array.from(initFlows);
  // per-tile chosen-mode prediction (subject side when α ≥ 0.5, else background)
  const predChosen = new Float32Array(w * h * 2);
  for (let i = 0; i < w * h; i++) {
    const src = alpha[i] >= 0.5 ? predIn : predOut;
    predChosen[2 * i] = src[2 * i]; predChosen[2 * i + 1] = src[2 * i + 1];
  }
  const s2 = 2 * sigma * sigma;
  const R = regionList.length;

  // --- precompute sweep-invariant terms -----------------------------------
  // candPrior[ord*stride+c]: priorScale[t] * priorFactor(candidate) — the
  // prior depends only on the (static) candidate flow, not on the evolving
  // field, so it is computed once instead of per sweep. Float64 storage
  // keeps values bitwise identical to recomputing them each sweep.
  const candPrior = new Float64Array(R * candStride);
  // neighbor terms per region ordinal: flat (ni, weight, dpx, dpy) tuples
  // via start offsets; weight = pairStrength * priorScale[t] * sameSide,
  // dpx/dpy = predChosen[t] - predChosen[ni] (all static during relaxation).
  const neighNi = [];
  const neighW = [];
  const neighDpx = [];
  const neighDpy = [];
  const neighStart = new Int32Array(R + 1);
  for (let ord = 0; ord < R; ord++) {
    const t = regionList[ord];
    const ps = priorScale[t];
    const row = candIndex[t];
    if (row >= 0 && ps > 0) {
      const a = Math.min(0.999, Math.max(0.001, alpha[t]));
      const pinx = predIn[2 * t], piny = predIn[2 * t + 1];
      const poutx = predOut[2 * t], pouty = predOut[2 * t + 1];
      const base = row * candStride;
      for (let c = 0; c < candStride; c++) {
        const fx = candDx[base + c], fy = candDy[base + c];
        // priorFactor() inlined (identical operations)
        const din = (fx - pinx) ** 2 + (fy - piny) ** 2;
        const dout = (fx - poutx) ** 2 + (fy - pouty) ** 2;
        const m = Math.min(din, dout);
        const e = a * Math.exp(-(din - m) / s2) + (1 - a) * Math.exp(-(dout - m) / s2);
        const deff2 = m - s2 * Math.log(Math.max(e, 1e-300));
        candPrior[ord * candStride + c] = ps * (1 - Math.exp(-deff2 / s2));
      }
    }
    if (pairStrength > 0 && ps > 0) {
      const tx = t % w, ty = (t / w) | 0;
      const at = alpha[t];
      for (const [nx, ny] of [[tx - 1, ty], [tx + 1, ty], [tx, ty - 1], [tx, ty + 1]]) {
        if (nx < 0 || ny < 0 || nx >= w || ny >= h) continue;
        const ni = ny * w + nx;
        let ew = 1;
        if (pairWeights) {
          if (nx > tx) ew = pairWeights.hW[ty * (w - 1) + tx];
          else if (nx < tx) ew = pairWeights.hW[ty * (w - 1) + tx - 1];
          else if (ny > ty) ew = pairWeights.vW[ty * w + tx];
          else ew = pairWeights.vW[(ty - 1) * w + tx];
        }
        const same = (at * alpha[ni] + (1 - at) * (1 - alpha[ni])) * ew;
        if (same < 0.01) continue;
        neighNi.push(ni);
        neighW.push(pairStrength * ps * same);
        neighDpx.push(predChosen[2 * t] - predChosen[2 * ni]);
        neighDpy.push(predChosen[2 * t + 1] - predChosen[2 * ni + 1]);
      }
    }
    neighStart[ord + 1] = neighNi.length;
  }

  const yieldNow = () => new Promise((res) => {
    if (typeof requestAnimationFrame === 'function') requestAnimationFrame(() => res());
    else setTimeout(res, 0);
  });
  let sweepsRun = 0;

  for (let sweep = 0; sweep < sweeps; sweep++) {
    sweepsRun++;
    let changed = 0;
    let chunkStart = performance.now();
    for (let ord = 0; ord < R; ord++) {
      const t = regionList[ord];
      const row = candIndex[t];
      if (row < 0) continue;
      if ((ord & 127) === 0 && performance.now() - chunkStart > 12) {
        await yieldNow();
        chunkStart = performance.now();
      }
      const curx = Math.round(flows[2 * t]), cury = Math.round(flows[2 * t + 1]);
      let bestE = Infinity, bestFx = null, bestFy = null;
      let curE = Infinity;
      const base = row * candStride;
      const n0 = neighStart[ord], n1 = neighStart[ord + 1];
      for (let c = 0; c < candStride; c++) {
        const data = candCost[base + c];
        if (!Number.isFinite(data)) continue;
        const fx = candDx[base + c], fy = candDy[base + c];
        let e = data + candPrior[ord * candStride + c];
        for (let k = n0; k < n1; k++) {
          const ni = neighNi[k];
          const ddx = (fx - flows[2 * ni]) - neighDpx[k];
          const ddy = (fy - flows[2 * ni + 1]) - neighDpy[k];
          const d2 = ddx * ddx + ddy * ddy;
          // exact shortcuts: d2==0 → term 0; d2/s2 ≥ 40 → exp underflows
          // below float64 resolution at 1.0, so (1 - exp) is exactly 1
          if (d2 > 40 * s2) e += neighW[k];
          else if (d2 !== 0) e += neighW[k] * (1 - Math.exp(-d2 / s2));
        }
        if (fx === curx && fy === cury) curE = e;
        if (e < bestE - 1e-12) { bestE = e; bestFx = fx; bestFy = fy; }
      }
      // ties keep the current flow exactly
      if (bestFx !== null && bestFx === curx && bestFy === cury) continue;
      if (bestFx !== null && curE < bestE + 1e-12) continue;
      if (bestFx !== null && (bestFx !== curx || bestFy !== cury)) {
        flows[2 * t] = bestFx; flows[2 * t + 1] = bestFy;
        changed++;
      }
    }
    onSweep?.(sweep, changed);
    if (!changed) break;
    if (sweep + 1 < sweeps) await yieldNow();
  }
  let changedTiles = 0;
  for (const t of regionList) {
    if (flows[2 * t] !== initFlows[2 * t] || flows[2 * t + 1] !== initFlows[2 * t + 1]) changedTiles++;
  }
  return { flows, changedTiles, sweepsRun };
}
