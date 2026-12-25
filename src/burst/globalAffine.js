// Global affine alignment: one 6-parameter affine transform per frame.
//
// Convention: an affine A = [a, b, tx, c, d, ty] maps a point x in the
// REFERENCE frame to the corresponding point in the COMPARISON frame,
//   q = [a*x + b*y + tx, c*x + d*y + ty],
// so the alignment-grid displacement at x is d(x) = q - x (the grid
// convention warped(x) = comp(x + d)). This is the inverse of the
// comp->ref affine gridAffineSeed returns for the LK-Reloaded solver.
//
// estimateGlobalAffine refines A directly against image intensities with a
// coarse-to-fine, robust (Huber IRLS) Gauss-Newton / Lucas-Kanade solve on
// guide planes, seeded by the caller (the pyramid grid's robust affine fit
// in the burst pipeline, which carries the large motion; identity works
// for small motion). A constant photometric bias term absorbs black-level
// / exposure offsets between the guides. Moving subjects and other
// non-affine content are down-weighted by the robust loss rather than
// followed, which is the point of a global model: the whole frame gets
// exactly one transform.
//
// Pure CPU, no GPU: the caller supplies guide planes ({data, width,
// height}, any float range) and reads back the transform. Unit-tested in
// test/global_affine.mjs.

export const IDENTITY_AFFINE = [1, 0, 0, 0, 1, 0];

export function applyAffine(A, x, y) {
  return [A[0] * x + A[1] * y + A[2], A[3] * x + A[4] * y + A[5]];
}

/** Inverse affine, or null when A is (near-)singular. */
export function invertAffine(A) {
  const det = A[0] * A[4] - A[1] * A[3];
  if (!Number.isFinite(det) || Math.abs(det) < 1e-12) return null;
  const a = A[4] / det, b = -A[1] / det, c = -A[3] / det, d = A[0] / det;
  return [a, b, -(a * A[2] + b * A[5]), c, d, -(c * A[2] + d * A[5])];
}

/**
 * Sample the displacement field of a ref->comp sensor-px affine onto
 * alignment-grid nodes: Float32Array of [dx, dy, ...] in level-0 texels
 * (sensor displacement / downscale), node (nx, ny) at unpadded sensor
 * (centersX[nx], centersY[ny]). Every node lies exactly on the one
 * affine — no local residual term.
 */
export function sampleAffineFlow(A, centersX, centersY, downscale) {
  const out = new Float32Array(centersX.length * centersY.length * 2);
  let o = 0;
  for (let ny = 0; ny < centersY.length; ny++) {
    for (let nx = 0; nx < centersX.length; nx++) {
      const x = centersX[nx], y = centersY[ny];
      const [qx, qy] = applyAffine(A, x, y);
      out[o++] = (qx - x) / downscale;
      out[o++] = (qy - y) / downscale;
    }
  }
  return out;
}

function downsample2(plane) {
  const w = Math.floor(plane.width / 2), h = Math.floor(plane.height / 2);
  const data = new Float32Array(w * h);
  const src = plane.data, sw = plane.width;
  for (let y = 0; y < h; y++) {
    const r0 = (2 * y) * sw, r1 = (2 * y + 1) * sw;
    for (let x = 0; x < w; x++) {
      const i = 2 * x;
      data[y * w + x] = 0.25 * (src[r0 + i] + src[r0 + i + 1] + src[r1 + i] + src[r1 + i + 1]);
    }
  }
  return { data, width: w, height: h };
}

function gradients(plane) {
  const { data, width: w, height: h } = plane;
  const gx = new Float32Array(w * h), gy = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    const row = y * w;
    const up = Math.max(0, y - 1) * w, dn = Math.min(h - 1, y + 1) * w;
    for (let x = 0; x < w; x++) {
      const l = Math.max(0, x - 1), r = Math.min(w - 1, x + 1);
      gx[row + x] = (data[row + r] - data[row + l]) / (r - l);
      gy[row + x] = (data[dn + x] - data[up + x]) / ((dn - up) / w);
    }
  }
  return { gx, gy };
}

// Bilinear sample of value + gradient at (x, y); caller bounds-checks.
function sample3(data, gx, gy, w, x, y) {
  const x0 = Math.floor(x), y0 = Math.floor(y);
  const fx = x - x0, fy = y - y0;
  const i00 = y0 * w + x0, i10 = i00 + 1, i01 = i00 + w, i11 = i01 + 1;
  const w00 = (1 - fx) * (1 - fy), w10 = fx * (1 - fy), w01 = (1 - fx) * fy, w11 = fx * fy;
  return [
    data[i00] * w00 + data[i10] * w10 + data[i01] * w01 + data[i11] * w11,
    gx[i00] * w00 + gx[i10] * w10 + gx[i01] * w01 + gx[i11] * w11,
    gy[i00] * w00 + gy[i10] * w10 + gy[i01] * w01 + gy[i11] * w11,
  ];
}

// Solve M z = rhs (small dense system) by Gaussian elimination with
// partial pivoting. Returns null when singular. Exported for the GPU
// estimator's host-side LM loop (align.js), which solves the same 7x7
// damped system per frame between batched kernel rounds.
export function solveLinear(M, rhs) {
  const n = rhs.length;
  const a = M.map((row, i) => [...row, rhs[i]]);
  for (let col = 0; col < n; col++) {
    let piv = col;
    for (let r = col + 1; r < n; r++) if (Math.abs(a[r][col]) > Math.abs(a[piv][col])) piv = r;
    if (Math.abs(a[piv][col]) < 1e-18) return null;
    [a[col], a[piv]] = [a[piv], a[col]];
    for (let r = col + 1; r < n; r++) {
      const f = a[r][col] / a[col][col];
      for (let c = col; c <= n; c++) a[r][c] -= f * a[col][c];
    }
  }
  const z = new Array(n).fill(0);
  for (let r = n - 1; r >= 0; r--) {
    let s = a[r][n];
    for (let c = r + 1; c < n; c++) s -= a[r][c] * z[c];
    z[r] = s / a[r][r];
  }
  return z;
}

// Upper median of |residuals| via quickselect (O(n)) instead of a full sort
// (O(n log n) on up to maxSamples values, per cost evaluation — that sort was
// the single largest self-time in the estimator's profile). The result is the
// same element the old `sort()[n >> 1]` returned.
function medianAbsResidual(residuals) {
  const n = residuals.length;
  if (!n) return 0;
  const v = new Float64Array(n);
  for (let i = 0; i < n; i++) v[i] = Math.abs(residuals[i]);
  const k = n >> 1;
  let lo = 0, hi = n - 1;
  while (lo < hi) {
    // Median-of-three pivot (value-based) to avoid quadratic behaviour on
    // sorted/patterned residual distributions.
    const mid = (lo + hi) >> 1;
    let pivot;
    if (v[lo] < v[mid]) {
      pivot = v[mid] < v[hi] ? v[mid] : (v[lo] < v[hi] ? v[hi] : v[lo]);
    } else {
      pivot = v[lo] < v[hi] ? v[lo] : (v[mid] < v[hi] ? v[hi] : v[mid]);
    }
    // 3-way (Dutch flag) partition around the pivot value: [lo,lt) < pivot,
    // [lt,gt] == pivot, (gt,hi] > pivot — the equal block stays contiguous,
    // which the index-range narrowing below relies on.
    let lt = lo, i = lo, gt = hi;
    while (i <= gt) {
      if (v[i] < pivot) {
        const t = v[lt]; v[lt] = v[i]; v[i] = t;
        lt++; i++;
      } else if (v[i] > pivot) {
        const t = v[gt]; v[gt] = v[i]; v[i] = t;
        gt--;
      } else {
        i++;
      }
    }
    if (k < lt) {
      hi = lt - 1;
    } else if (k > gt) {
      lo = gt + 1;
    } else {
      return pivot;
    }
  }
  return v[k];
}

/**
 * Estimate the single ref->comp affine aligning `comp` onto `ref`.
 *
 * ref/comp: {data, width, height} guide planes of equal size.
 * options:
 *   initial     ref->comp affine seed in guide px (default identity)
 *   validRect   {x0, y0, x1, y1} reference region to sample (guide px);
 *               use it to exclude padding borders. Default: whole frame.
 *   saturation  samples with ref or comp value >= this are excluded
 *               (clipped highlights carry no alignment signal).
 *   maxSamples  per-iteration sample cap (stride-subsampled).
 *   iterations  Gauss-Newton iterations per pyramid level.
 * Returns {affine, bias, converged, iterations, rms,
 *          medianAbsResidual, inlierFraction, samples} with the affine in
 * guide px and residual stats at the finest level.
 */
export function estimateGlobalAffine(ref, comp, {
  initial = IDENTITY_AFFINE,
  validRect = null,
  saturation = Infinity,
  // 12000 (was 50000): for a 7-parameter robust fit the extra samples bought
  // no measurable accuracy (synthetic known-affine error unchanged at
  // guide sizes up to 1600px) but cost ~2x per evaluation.
  maxSamples = 12000,
  iterations = 40,
} = {}) {
  if (!ref?.data || !comp?.data || ref.width !== comp.width || ref.height !== comp.height) {
    throw new Error('estimateGlobalAffine: ref and comp must be same-size guide planes');
  }
  if (!initial || initial.length !== 6 || !initial.every(Number.isFinite)) {
    throw new Error('estimateGlobalAffine: initial must be a finite 6-parameter affine');
  }
  // Pyramid, finest first; stop when the smaller side would drop below
  // ~64 px (too little structure left to constrain 6 parameters).
  const refLevels = [ref], compLevels = [comp];
  while (Math.min(refLevels.at(-1).width, refLevels.at(-1).height) > 128
    && refLevels.length < 7) {
    refLevels.push(downsample2(refLevels.at(-1)));
    compLevels.push(downsample2(compLevels.at(-1)));
  }

  let A = [...initial];
  let bias = 0;
  let totalIterations = 0;
  let stats = null;

  for (let level = refLevels.length - 1; level >= 0; level--) {
    const scale = 2 ** level; // input px per level px
    const rp = refLevels[level], cp = compLevels[level];
    const { width: w, height: h } = rp;
    const grad = gradients(cp);
    const cx = (w - 1) / 2, cy = (h - 1) / 2;
    const s = Math.max(w, h) / 2;
    // Centered/scaled parameterization for conditioning:
    //   q = [p0*u + p1*v + p2, p3*u + p4*v + p5], u = (x-cx)/s, v = (y-cy)/s
    // plus p6 = photometric bias. A_level has A's linear part and
    // translation / scale.
    let p = [
      s * A[0], s * A[1], A[0] * cx + A[1] * cy + A[2] / scale,
      s * A[3], s * A[4], A[3] * cx + A[4] * cy + A[5] / scale,
      bias,
    ];
    const rect = validRect
      ? {
        x0: Math.max(1, Math.ceil(validRect.x0 / scale)),
        y0: Math.max(1, Math.ceil(validRect.y0 / scale)),
        x1: Math.min(w - 1, Math.floor(validRect.x1 / scale)),
        y1: Math.min(h - 1, Math.floor(validRect.y1 / scale)),
      }
      : { x0: 1, y0: 1, x1: w - 1, y1: h - 1 };
    const step = Math.max(1, Math.ceil(Math.sqrt(
      ((rect.x1 - rect.x0) * (rect.y1 - rect.y0)) / maxSamples)));

    // Residuals + robust cost at parameters p. Also returns the sample
    // rows when `collect` is set (for building the normal equations).
    const evaluate = (params, collect = false) => {
      const rows = collect ? [] : null;
      const residuals = [];
      for (let y = rect.y0; y < rect.y1; y += step) {
        const v = (y - cy) / s;
        for (let x = rect.x0; x < rect.x1; x += step) {
          const refVal = rp.data[y * w + x];
          if (refVal >= saturation) continue;
          const u = (x - cx) / s;
          const qx = params[0] * u + params[1] * v + params[2];
          const qy = params[3] * u + params[4] * v + params[5];
          if (qx < 1 || qy < 1 || qx > w - 2 || qy > h - 2) continue;
          const [compVal, gx, gy] = sample3(cp.data, grad.gx, grad.gy, w, qx, qy);
          if (compVal >= saturation) continue;
          const r = compVal + params[6] - refVal;
          residuals.push(r);
          if (collect) rows.push([u, v, gx, gy, r]);
        }
      }
      const med = medianAbsResidual(residuals);
      const sigma = Math.max(1.4826 * med, 1e-6);
      const k = 2.5 * sigma;
      let cost = 0, inliers = 0, sumSq = 0;
      for (const r of residuals) {
        const ar = Math.abs(r);
        cost += ar <= k ? 0.5 * r * r : k * (ar - 0.5 * k);
        if (ar <= k) inliers++;
        sumSq += r * r;
      }
      return {
        rows, residuals, sigma, k,
        cost: residuals.length ? cost / residuals.length : Infinity,
        rms: residuals.length ? Math.sqrt(sumSq / residuals.length) : Infinity,
        medianAbsResidual: med,
        inlierFraction: residuals.length ? inliers / residuals.length : 0,
        samples: residuals.length,
      };
    };

    let cur = evaluate(p);
    if (cur.samples < 32) {
      throw new Error(`estimateGlobalAffine: only ${cur.samples} usable samples at level ${level}`);
    }
    let lambda = 1e-3;
    for (let iter = 0; iter < iterations; iter++) {
      totalIterations++;
      const { rows, sigma, k } = evaluate(p, true);
      // Normal equations (J^T W J + lambda*diag) delta = -J^T W r.
      const H = Array.from({ length: 7 }, () => new Array(7).fill(0));
      const g = new Array(7).fill(0);
      for (const [u, v, gx, gy, r] of rows) {
        const ar = Math.abs(r);
        const weight = ar <= k ? 1 : k / ar;
        const J = [gx * u, gx * v, gx, gy * u, gy * v, gy, 1];
        for (let i = 0; i < 7; i++) {
          g[i] += weight * J[i] * r;
          for (let j = i; j < 7; j++) H[i][j] += weight * J[i] * J[j];
        }
      }
      for (let i = 0; i < 7; i++) for (let j = 0; j < i; j++) H[i][j] = H[j][i];

      let accepted = false;
      for (let attempt = 0; attempt < 12; attempt++) {
        const damped = H.map((row, i) => row.map((val, j) =>
          val + (i === j ? lambda * (H[i][i] || 1) : 0)));
        const delta = solveLinear(damped, g.map((val) => -val));
        if (!delta || !delta.every(Number.isFinite)) { lambda *= 10; continue; }
        const next = p.map((val, i) => val + delta[i]);
        // Reject degenerate geometry (collapse / extreme anisotropy):
        // det of the linear part relative to identity, and singular-value
        // ratio via the Frobenius norm.
        const det = (next[0] * next[4] - next[1] * next[3]) / (s * s);
        const frob2 = (next[0] ** 2 + next[1] ** 2 + next[3] ** 2 + next[4] ** 2) / (s * s);
        if (!(det > 0.2 && det < 5) || frob2 > 10 * Math.max(det, 1e-9)) {
          lambda *= 10; continue;
        }
        const nextEval = evaluate(next);
        if (nextEval.samples >= 32 && nextEval.cost < cur.cost) {
          const stepPx = Math.hypot(delta[2], delta[5]);
          p = next; cur = nextEval;
          lambda = Math.max(lambda / 5, 1e-9);
          accepted = true;
          if (stepPx < 1e-4 && Math.abs(delta[0]) / s < 1e-7 && Math.abs(delta[4]) / s < 1e-7) {
            iter = iterations; // converged at this level
          }
          break;
        }
        lambda *= 10;
        if (lambda > 1e9) break;
      }
      if (!accepted) break;
      void sigma;
    }

    // Back to an input-px affine for the next finer level / the result.
    const a = p[0] / s, b = p[1] / s, c = p[3] / s, d = p[4] / s;
    A = [a, b, scale * (p[2] - a * cx - b * cy), c, d, scale * (p[5] - c * cx - d * cy)];
    bias = p[6];
    stats = cur;
  }

  return {
    affine: A,
    bias,
    converged: Number.isFinite(stats?.cost),
    iterations: totalIterations,
    rms: stats?.rms ?? Infinity,
    medianAbsResidual: stats?.medianAbsResidual ?? Infinity,
    inlierFraction: stats?.inlierFraction ?? 0,
    samples: stats?.samples ?? 0,
  };
}

/**
 * Coarse translation seed by exhaustive search on a heavily downsampled
 * guide: the shift (dx, dy) in INPUT px minimizing mean squared difference
 * over the overlap, searching +-maxShiftFrac of the frame per axis. This
 * is the large-motion seed estimateGlobalAffine needs when no pyramid
 * grid is available (its Gauss-Newton basin from identity is only ~tens
 * of guide px): at a ~96px-wide guide the search covers +-40% of the
 * frame at a few million operations. Rotation/scale are ignored here —
 * the affine refinement that follows absorbs them, and at guide scale a
 * degree or two of rotation is a subpixel-to-few-px effect. Returns
 * {dx, dy, score, overlapFrac} or null when no shift has enough overlap.
 */
// Downsampled-reference cache (WeakMap<refPlane, Map<targetWidth, {r, scale}>>):
// the affine seeding loops call estimateCoarseTranslation once per burst
// frame against the SAME reference guide object, so its downsample chain is
// computed once instead of per frame.
const refDownCache = new WeakMap();

export function estimateCoarseTranslation(ref, comp, {
  targetWidth = 96, maxShiftFrac = 0.4, minOverlapFrac = 0.35,
} = {}) {
  if (!ref?.data || !comp?.data || ref.width !== comp.width || ref.height !== comp.height) {
    throw new Error('estimateCoarseTranslation: ref and comp must be same-size guide planes');
  }
  let r, c = comp, scale = 1;
  const cachedDown = refDownCache.get(ref)?.get(targetWidth);
  if (cachedDown) {
    r = cachedDown.r; scale = cachedDown.scale;
    while (c.width > r.width) c = downsample2(c);
  } else {
    r = ref;
    while (r.width > targetWidth && Math.min(r.width, r.height) > 16) {
      r = downsample2(r); c = downsample2(c); scale *= 2;
    }
    let perRef = refDownCache.get(ref);
    if (!perRef) { perRef = new Map(); refDownCache.set(ref, perRef); }
    perRef.set(targetWidth, { r, scale });
  }
  const { width: w, height: h } = r;
  const maxDx = Math.floor(w * maxShiftFrac), maxDy = Math.floor(h * maxShiftFrac);
  let best = null;
  let bestScore = Infinity;
  for (let dy = -maxDy; dy <= maxDy; dy++) {
    const y0 = Math.max(0, -dy), y1 = Math.min(h, h - dy);
    if (y1 - y0 < 8) continue;
    for (let dx = -maxDx; dx <= maxDx; dx++) {
      const x0 = Math.max(0, -dx), x1 = Math.min(w, w - dx);
      if (x1 - x0 < 8) continue;
      const overlapFrac = ((x1 - x0) * (y1 - y0)) / (w * h);
      if (overlapFrac < minOverlapFrac) continue;
      const n = (x1 - x0) * (y1 - y0);
      // Exact-preserving pruning: this shift can only win with
      // (sum/n)/sqrt(overlapFrac) < bestScore, i.e. sum < bestScore*n*sqrt(of);
      // once the partial sum reaches that bound the shift is abandoned. The
      // winning shift's accumulation order (hence score) is unchanged.
      const limit = bestScore * n * Math.sqrt(overlapFrac);
      let sum = 0;
      let exceeded = false;
      for (let y = y0; y < y1 && !exceeded; y++) {
        const rRow = y * w, cRow = (y + dy) * w + dx;
        for (let x = x0; x < x1; x++) {
          const d = c.data[cRow + x] - r.data[rRow + x];
          sum += d * d;
        }
        if (sum >= limit) exceeded = true;
      }
      if (exceeded) continue;
      // Mean over the overlap, with a mild penalty for shrinking overlap
      // so a tiny well-matching corner cannot beat the true shift.
      const score = (sum / n) / Math.sqrt(overlapFrac);
      if (score < bestScore) {
        bestScore = score;
        best = { dx: dx * scale, dy: dy * scale, score, overlapFrac };
      }
    }
  }
  return best;
}
