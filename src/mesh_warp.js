// Control-point mesh warp (pure JS, DOM/GPU-free, unit-testable).
//
// Manual/semi-manual fine-tuning of the tile alignment grid on a critical
// area (the subject): the user drops control points inside a mask and drags
// them; a smooth field through the points' ABSOLUTE target shifts OVERRIDES
// the pyramid alignment inside the mask, feathered by the mask so that
// outside the mask the grid is EXACTLY the original alignment. (Pins define
// their targets outright — the pyramid field contributes nothing inside the
// mask; it only seeds a pin's initial target when the pin is dropped.)
//
// Conventions (shared with src/segment_prior.js / src/inspect.js):
//  - Grids are level-0 px (multiply by `downscale` for sensor px), one
//    (dx, dy) shift per tile node. geom = {gridW, gridH, tileSize, downscale,
//    frameW, frameH, padX, padY} from gridGeomFrom().
//  - Tile node (tx, ty)'s center sits at PADDED level-0
//    ((tx+1)·half, (ty+1)·half), half = tileSize/2 — the warp kernel's node
//    placement (exact for Bayer; the same approximation the segment prior
//    uses for X-Trans).
//  - Control points carry an ABSOLUTE target shift: {x, y, dx, dy} in padded
//    level-0 px, where (x, y) is the reference-frame position and (dx, dy)
//    is the full desired grid shift there (comp = ref + shift). The same
//    targets applied to another frame override that frame's grid inside the
//    mask by the same amounts.
//  - The field between points is a thin-plate spline (TPS) with a small
//    ridge (`lambdaRel`) for smoothing; with 1-2 points it degenerates to a
//    constant / affine field, and a singular TPS system (e.g. collinear
//    points) falls back to a Gaussian-RBF interpolation.
//  - Mask falloff: alpha per tile node in [0,1] (1 deep inside the mask, 0
//    far outside, feathered across the boundary). The corrected shift is
//    current + alpha · (F(node) − current); alpha = 0 reproduces the
//    incoming (original) grid exactly, which is the "fall back to the
//    original mesh outside the mask" requirement. Multiple warps compose by
//    applying this blend sequentially over the original grid.
//  - Results stay FLOAT (level-0 px) — float-aware consumers (SR /
//    weighted-average LK seeds, the LKR seed paths) keep the sub-texel
//    precision; integer-warp consumers (warp_bayer / warp_xtrans) round at
//    upload time via roundTexels(), keeping every shift a mosaic multiple
//    there (CFA phase preserved exactly as with the pyramid grids).
const clamp = (v, lo, hi) => Math.min(Math.max(v, lo), hi);

/** Padded level-0 position of tile node (tx, ty)'s center. */
export function nodeCenterL0(tx, ty, geom) {
  const half = geom.tileSize / 2;
  return { x: (tx + 1) * half, y: (ty + 1) * half };
}

/** Frame fractions (u, v in [0,1] over the unpadded frame) -> padded level-0 px. */
export function fractionToL0(u, v, geom) {
  return {
    x: (u * geom.frameW + geom.padX) / geom.downscale,
    y: (v * geom.frameH + geom.padY) / geom.downscale,
  };
}

/** Padded level-0 px -> frame fractions. */
export function l0ToFraction(x, y, geom) {
  return {
    u: (x * geom.downscale - geom.padX) / geom.frameW,
    v: (y * geom.downscale - geom.padY) / geom.frameH,
  };
}

/**
 * Bilinear sample of a grid's shift (level-0 px) at padded level-0 (x, y),
 * over the node centers (clamped at the borders) — the same interpolation
 * the warp applies between nodes. texels: any array-like of
 * [dx0, dy0, dx1, dy1, ...] (int or float).
 */
export function sampleGridShift(texels, geom, x, y) {
  const { gridW: gw, gridH: gh, tileSize } = geom;
  if (!texels || !gw || !gh) return [0, 0];
  const half = tileSize / 2;
  const gx = clamp(x / half - 1, 0, gw - 1);
  const gy = clamp(y / half - 1, 0, gh - 1);
  const x0 = Math.floor(gx), y0 = Math.floor(gy);
  const x1 = Math.min(gw - 1, x0 + 1), y1 = Math.min(gh - 1, y0 + 1);
  const fx = gx - x0, fy = gy - y0;
  const at = (tx, ty) => {
    const i = (ty * gw + tx) * 2;
    return [texels[i] || 0, texels[i + 1] || 0];
  };
  const [ax, ay] = at(x0, y0), [bx, by] = at(x1, y0);
  const [cx, cy] = at(x0, y1), [dx, dy] = at(x1, y1);
  return [
    (ax * (1 - fx) + bx * fx) * (1 - fy) + (cx * (1 - fx) + dx * fx) * fy,
    (ay * (1 - fx) + by * fx) * (1 - fy) + (cy * (1 - fx) + dy * fx) * fy,
  ];
}

/**
 * Where tile node (tx, ty)'s warped-space location comes from in the
 * comparison (original) frame: its node center plus the node's own shift,
 * in frame fractions (unclamped — a large shift may land outside [0,1]).
 * This is the exact per-node inverse of the warp: warped(x) =
 * comp(x + shift), sampled at the node center. Registration offsets a
 * particular view applies (e.g. the Original tab's subject-medoid shift)
 * are the caller's to subtract.
 */
export function tileNodeSourceFractions(texels, geom, tx, ty) {
  const c = nodeCenterL0(tx, ty, geom);
  const i = (ty * geom.gridW + tx) * 2;
  const dx = texels?.[i] || 0, dy = texels?.[i + 1] || 0;
  return l0ToFraction(c.x + dx, c.y + dy, geom);
}

/** Solve A·X = B (A: n×n flat row-major, B: n×m flat row-major) by Gaussian
 *  elimination with partial pivoting. Returns X flat (n×m) or null when the
 *  system is (numerically) singular. Inputs are not mutated. */
function solveLinear(Ain, Bin, n, m) {
  const A = Float64Array.from(Ain);
  const B = Float64Array.from(Bin);
  let scale = 0;
  for (const v of A) scale = Math.max(scale, Math.abs(v));
  if (!(scale > 0)) return null;
  const tol = scale * 1e-12;
  for (let col = 0; col < n; col++) {
    let piv = col, best = Math.abs(A[col * n + col]);
    for (let r = col + 1; r < n; r++) {
      const v = Math.abs(A[r * n + col]);
      if (v > best) { best = v; piv = r; }
    }
    if (best <= tol) return null;
    if (piv !== col) {
      for (let c = col; c < n; c++) [A[col * n + c], A[piv * n + c]] = [A[piv * n + c], A[col * n + c]];
      for (let c = 0; c < m; c++) [B[col * m + c], B[piv * m + c]] = [B[piv * m + c], B[col * m + c]];
    }
    const inv = 1 / A[col * n + col];
    for (let r = col + 1; r < n; r++) {
      const f = A[r * n + col] * inv;
      if (!f) continue;
      for (let c = col; c < n; c++) A[r * n + c] -= f * A[col * n + c];
      for (let c = 0; c < m; c++) B[r * m + c] -= f * B[col * m + c];
    }
  }
  const X = new Float64Array(n * m);
  for (let col = n - 1; col >= 0; col--) {
    for (let c = 0; c < m; c++) {
      let s = B[col * m + c];
      for (let r = col + 1; r < n; r++) s -= A[col * n + r] * X[r * m + c];
      X[col * m + c] = s / A[col * n + col];
    }
  }
  for (const v of X) if (!Number.isFinite(v)) return null;
  return X;
}

const tpsU = (r) => (r > 0 ? r * r * Math.log(r) : 0);

/** Merge control points at (nearly) the same position by averaging their
 *  residuals — coincident points would make the TPS system singular. */
function dedupePoints(points) {
  const out = [];
  for (const p of points) {
    if (!p || !Number.isFinite(p.x) || !Number.isFinite(p.y) || !Number.isFinite(p.dx) || !Number.isFinite(p.dy)) continue;
    const hit = out.find((q) => Math.abs(q.x - p.x) < 1e-6 && Math.abs(q.y - p.y) < 1e-6);
    if (hit) {
      hit.dx = (hit.dx * hit.n + p.dx) / (hit.n + 1);
      hit.dy = (hit.dy * hit.n + p.dy) / (hit.n + 1);
      hit.n += 1;
    } else {
      out.push({ x: p.x, y: p.y, dx: p.dx, dy: p.dy, n: 1 });
    }
  }
  return out;
}

/**
 * Fit the smooth shift field through control points
 * [{x, y, dx, dy}] (padded level-0 px; dx/dy are absolute target shifts).
 * Returns a model for evalResidual(). opts.lambdaRel: ridge smoothing
 * relative to the kernel scale (0 = interpolating TPS). Degenerate cases:
 * 0 points -> zero field, 1 -> its constant shift, 2 -> the affine field
 * through both.
 */
export function solveResidualField(points, { lambdaRel = 0.002 } = {}) {
  const pts = dedupePoints(points ?? []);
  const n = pts.length;
  if (!n) return { kind: 'zero' };
  if (n === 1) return { kind: 'const', dx: pts[0].dx, dy: pts[0].dy };
  if (n === 2) return { kind: 'affine2', pts };

  // Normalize coordinates (centroid + RMS scale) for conditioning; the TPS
  // is solved/evaluated entirely in normalized space.
  let cx = 0, cy = 0;
  for (const p of pts) { cx += p.x; cy += p.y; }
  cx /= n; cy /= n;
  let s2 = 0;
  for (const p of pts) s2 += (p.x - cx) ** 2 + (p.y - cy) ** 2;
  let scale = Math.sqrt(s2 / n);
  if (!(scale > 1e-9)) return { kind: 'const', dx: pts[0].dx, dy: pts[0].dy };
  const q = pts.map((p) => ({ x: (p.x - cx) / scale, y: (p.y - cy) / scale, dx: p.dx, dy: p.dy }));

  // Kernel scale for the ridge: mean |Kij| off the diagonal.
  let kScale = 0, kCount = 0;
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      if (i === j) continue;
      kScale += Math.abs(tpsU(Math.hypot(q[i].x - q[j].x, q[i].y - q[j].y)));
      kCount++;
    }
  }
  kScale = kCount ? kScale / kCount : 1;
  if (!(kScale > 0)) kScale = 1;
  const lambda = Math.max(0, lambdaRel) * kScale;

  // Augmented TPS system [[K + λI, P], [Pᵀ, 0]] · [w; a] = [r; 0].
  const N = n + 3;
  const A = new Float64Array(N * N);
  const B = new Float64Array(N * 2);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      A[i * N + j] = tpsU(Math.hypot(q[i].x - q[j].x, q[i].y - q[j].y)) + (i === j ? lambda : 0);
    }
    A[i * N + n] = 1; A[i * N + n + 1] = q[i].x; A[i * N + n + 2] = q[i].y;
    A[(n + 0) * N + i] = 1; A[(n + 1) * N + i] = q[i].x; A[(n + 2) * N + i] = q[i].y;
    B[i * 2] = q[i].dx; B[i * 2 + 1] = q[i].dy;
  }
  const X = solveLinear(A, B, N, 2);
  if (X) {
    return {
      kind: 'tps', cx, cy, scale, q,
      w: Array.from({ length: n }, (_, i) => [X[i * 2], X[i * 2 + 1]]),
      a: [[X[n * 2], X[n * 2 + 1]], [X[(n + 1) * 2], X[(n + 1) * 2 + 1]], [X[(n + 2) * 2], X[(n + 2) * 2 + 1]]],
    };
  }

  // Fallback (singular TPS, e.g. collinear points): Gaussian-RBF weights,
  // (Φ + ρI) w = r with ρ = max(λrel, 1e-4) — always solvable for distinct
  // points, near-interpolating for small ρ.
  let len = 0;
  for (const p of q) {
    let best = Infinity;
    for (const o of q) {
      if (o === p) continue;
      best = Math.min(best, Math.hypot(p.x - o.x, p.y - o.y));
    }
    if (Number.isFinite(best)) len += best;
  }
  len = n > 1 ? len / n : 1;
  if (!(len > 1e-9)) len = 1;
  const phi = (r) => Math.exp(-(r * r) / (2 * len * len));
  const M = new Float64Array(n * n);
  const R = new Float64Array(n * 2);
  const ridge = Math.max(Math.max(0, lambdaRel), 1e-4);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      M[i * n + j] = phi(Math.hypot(q[i].x - q[j].x, q[i].y - q[j].y)) + (i === j ? ridge : 0);
    }
    R[i * 2] = q[i].dx; R[i * 2 + 1] = q[i].dy;
  }
  const W = solveLinear(M, R, n, 2);
  if (!W) return { kind: 'const', dx: pts[0].dx, dy: pts[0].dy };
  return {
    kind: 'rbf', cx, cy, scale, q, len,
    w: Array.from({ length: n }, (_, i) => [W[i * 2], W[i * 2 + 1]]),
  };
}

/** Evaluate a residual-field model at padded level-0 (x, y) -> [dx, dy]. */
export function evalResidual(model, x, y) {
  if (!model || model.kind === 'zero') return [0, 0];
  if (model.kind === 'const') return [model.dx, model.dy];
  if (model.kind === 'affine2') {
    const [p1, p2] = model.pts;
    const ex = p2.x - p1.x, ey = p2.y - p1.y;
    const dd = ex * ex + ey * ey;
    if (!(dd > 0)) return [p1.dx, p1.dy];
    const t = ((x - p1.x) * ex + (y - p1.y) * ey) / dd;
    return [p1.dx + t * (p2.dx - p1.dx), p1.dy + t * (p2.dy - p1.dy)];
  }
  const qx = (x - model.cx) / model.scale;
  const qy = (y - model.cy) / model.scale;
  if (model.kind === 'tps') {
    let dx = model.a[0][0] + model.a[1][0] * qx + model.a[2][0] * qy;
    let dy = model.a[0][1] + model.a[1][1] * qx + model.a[2][1] * qy;
    for (let i = 0; i < model.q.length; i++) {
      const u = tpsU(Math.hypot(qx - model.q[i].x, qy - model.q[i].y));
      dx += model.w[i][0] * u;
      dy += model.w[i][1] * u;
    }
    return [dx, dy];
  }
  // rbf
  let dx = 0, dy = 0;
  for (let i = 0; i < model.q.length; i++) {
    const r = Math.hypot(qx - model.q[i].x, qy - model.q[i].y);
    const phi = Math.exp(-(r * r) / (2 * model.len * model.len));
    dx += model.w[i][0] * phi;
    dy += model.w[i][1] * phi;
  }
  return [dx, dy];
}

/** Aliases under the absolute-target naming (the solver is value-agnostic). */
export const solveShiftField = solveResidualField;
export const evalShiftField = evalResidual;

/**
 * Per-node mask alpha in [0,1] from per-tile subject coverage. The mesh
 * warp OVERRIDES the incoming grid inside the mask, so the feather falls
 * off only OUTSIDE it: majority-covered tiles (coverage > 0.5) are fully
 * overridden (α=1) right up to the boundary, and α then decays linearly
 * over `featherTiles` tiles beyond the mask (chamfer distance), reaching
 * 0 at `featherTiles` outside. (A symmetric blur instead dilutes the
 * override across a band *inside* the mask as well, leaving a blend of
 * the original bumpy field throughout narrow or boundary-hugging parts
 * of the mask.) featherTiles <= 0 keeps the hard coverage itself as α.
 */
export function meshAlphaGrid(coverage, w, h, featherTiles = 2) {
  const F = Math.max(0, Math.round(featherTiles));
  const n = w * h;
  const out = new Float32Array(n);
  if (!(F > 0)) {
    for (let i = 0; i < n; i++) out[i] = clamp(coverage?.[i] || 0, 0, 1);
    return out;
  }
  // Two-pass chamfer distance (tiles) to the nearest majority-covered tile.
  const SQ2 = Math.SQRT2;
  const dist = new Float32Array(n).fill(Infinity);
  for (let i = 0; i < n; i++) if ((coverage?.[i] || 0) > 0.5) dist[i] = 0;
  for (let ty = 0; ty < h; ty++) {
    for (let tx = 0; tx < w; tx++) {
      const i = ty * w + tx;
      let d = dist[i];
      if (tx > 0) d = Math.min(d, dist[i - 1] + 1);
      if (ty > 0) {
        d = Math.min(d, dist[i - w] + 1);
        if (tx > 0) d = Math.min(d, dist[i - w - 1] + SQ2);
        if (tx + 1 < w) d = Math.min(d, dist[i - w + 1] + SQ2);
      }
      dist[i] = d;
    }
  }
  for (let ty = h - 1; ty >= 0; ty--) {
    for (let tx = w - 1; tx >= 0; tx--) {
      const i = ty * w + tx;
      let d = dist[i];
      if (tx + 1 < w) d = Math.min(d, dist[i + 1] + 1);
      if (ty + 1 < h) {
        d = Math.min(d, dist[i + w] + 1);
        if (tx + 1 < w) d = Math.min(d, dist[i + w + 1] + SQ2);
        if (tx > 0) d = Math.min(d, dist[i + w - 1] + SQ2);
      }
      dist[i] = d;
    }
  }
  for (let i = 0; i < n; i++) {
    const d = dist[i];
    out[i] = d === 0 ? 1 : Number.isFinite(d) ? clamp(1 - d / F, 0, 1) : 0;
  }
  return out;
}

/**
 * Integer texels for an integer-warp consumer: identity for Int32Array,
 * rounded copy for float grids (mesh-warp results). Float-aware consumers
 * take the float texels as-is.
 */
export function roundTexels(texels) {
  if (!texels) return texels;
  return texels instanceof Int32Array ? texels : Int32Array.from(texels, (v) => Math.round(v));
}

/**
 * Override-apply one mesh warp to a grid. currentTexels: any array-like of
 * level-0 shifts ([dx0, dy0, ...]); points: [{x, y, dx, dy}] ABSOLUTE target
 * shifts in padded level-0 px; alphaGrid: Float32Array(gridW·gridH) in
 * [0,1] or null (=1 everywhere — the warp applies over the whole frame).
 * Returns a Float32Array: current + α·(F(node) − current) per node, where F
 * is the TPS field through the targets — inside the mask (α=1) the pyramid
 * shift is fully replaced by F; at α=0 the node is untouched. F is clamped
 * per-component to the pins' range expanded by half that range (+8 l0 px)
 * so TPS/RBF extrapolation between far-apart pins stays sane.
 * Multiple warps compose by chaining calls over the previous result.
 */
export function applyMeshWarpTexels(currentTexels, geom, points, alphaGrid = null, { lambdaRel = 0.002 } = {}) {
  const { gridW: gw, gridH: gh } = geom;
  const n = gw * gh;
  const out = new Float32Array(n * 2);
  for (let i = 0; i < n * 2; i++) out[i] = currentTexels?.[i] || 0;
  const pts = dedupePoints(points ?? []);
  if (!pts.length || !n) return out;
  const model = solveResidualField(pts, { lambdaRel });
  let mnX = Infinity, mxX = -Infinity, mnY = Infinity, mxY = -Infinity;
  for (const p of pts) {
    mnX = Math.min(mnX, p.dx); mxX = Math.max(mxX, p.dx);
    mnY = Math.min(mnY, p.dy); mxY = Math.max(mxY, p.dy);
  }
  const padX = Math.max(8, 0.5 * (mxX - mnX)), padY = Math.max(8, 0.5 * (mxY - mnY));
  const loX = mnX - padX, hiX = mxX + padX, loY = mnY - padY, hiY = mxY + padY;
  for (let ty = 0; ty < gh; ty++) {
    for (let tx = 0; tx < gw; tx++) {
      const i = ty * gw + tx;
      const alpha = alphaGrid ? clamp(alphaGrid[i] || 0, 0, 1) : 1;
      if (!(alpha > 0)) continue;
      const c = nodeCenterL0(tx, ty, geom);
      const [fx, fy] = evalResidual(model, c.x, c.y);
      const txv = clamp(fx, loX, hiX), tyv = clamp(fy, loY, hiY);
      out[2 * i] += alpha * (txv - out[2 * i]);
      out[2 * i + 1] += alpha * (tyv - out[2 * i + 1]);
    }
  }
  return out;
}

/**
 * Optimize pin TARGET SHIFTS by Lucas–Kanade over the WHOLE warp mask:
 * Gauss–Newton on the photometric residual ref(x) vs comp(x + F(x)), where
 * F is the TPS field through the pins (anchors fixed — only the per-frame
 * shifts move, which moves each pin's material point). Because the field
 * is linear in the pin values for fixed anchors, the Jacobian is exact
 * from per-parameter basis fields (F(e_k) − F(0) through the same solver,
 * degenerates included), so every pin is updated from the residual over
 * the entire mask, not a local window around it. The applied field shape
 * is honored: samples use base + α·(F − base) when baseTexels is given.
 * A per-iteration gain+offset fit absorbs exposure differences between
 * frames; Huber weights (MAD scale) reject occlusions/outliers.
 *
 * Inputs: refLuma/compLuma Float32Array(width·height) in sensor px;
 * geom as elsewhere; points [{x,y,dx,dy}] padded level-0 px (only dx/dy
 * are optimized; x/y returned unchanged); alphaGrid per node or null
 * (whole frame). Returns {points (aligned with the input array),
 * rmsBefore, rmsAfter, samples} with RMS in luma units (gain-adjusted,
 * α-weighted). Invalid points pass through untouched.
 */
export function optimizePinShifts({
  refLuma, compLuma, width, height, geom, points,
  alphaGrid = null, baseTexels = null, lambdaRel = 0.002, iterations = 6,
}) {
  const input = points ?? [];
  const validIdx = [];
  input.forEach((p, i) => {
    if (p && Number.isFinite(p.x) && Number.isFinite(p.y) && Number.isFinite(p.dx) && Number.isFinite(p.dy)) validIdx.push(i);
  });
  const P = validIdx.length;
  const unchanged = () => ({ points: input.map((p) => ({ ...p })), rmsBefore: Infinity, rmsAfter: Infinity, samples: 0 });
  if (!P || !refLuma || !compLuma || !(width > 0) || !(height > 0)) return unchanged();
  const { gridW: gw, gridH: gh, tileSize, downscale: ds, frameW, frameH, padX = 0, padY = 0 } = geom;
  const anchors = validIdx.map((i) => ({ x: input[i].x, y: input[i].y }));
  let theta = new Float64Array(2 * P);
  validIdx.forEach((src, k) => { theta[2 * k] = input[src].dx; theta[2 * k + 1] = input[src].dy; });

  const sampleImg = (img, x, y) => {
    const cx = clamp(x, 0, width - 1), cy = clamp(y, 0, height - 1);
    const x0 = Math.floor(cx), y0 = Math.floor(cy);
    const x1 = Math.min(width - 1, x0 + 1), y1 = Math.min(height - 1, y0 + 1);
    const fx = cx - x0, fy = cy - y0;
    const a = img[y0 * width + x0], b = img[y0 * width + x1];
    const c = img[y1 * width + x0], d = img[y1 * width + x1];
    return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy;
  };
  // Bilinear over node values (alpha grid / base texels) at padded l0 (x, y),
  // node-center geometry like sampleGridShift.
  const half = tileSize / 2;
  const nodeField = (get, x, y) => {
    if (!gw || !gh) return get(0, 0);
    const gx = clamp(x / half - 1, 0, gw - 1), gy = clamp(y / half - 1, 0, gh - 1);
    const ix = Math.floor(gx), iy = Math.floor(gy);
    const jx = Math.min(gw - 1, ix + 1), jy = Math.min(gh - 1, iy + 1);
    const fx = gx - ix, fy = gy - iy;
    const a = get(ix, iy), b = get(jx, iy), c = get(ix, jy), d = get(jx, jy);
    if (Array.isArray(a)) {
      return [
        (a[0] * (1 - fx) + b[0] * fx) * (1 - fy) + (c[0] * (1 - fx) + d[0] * fx) * fy,
        (a[1] * (1 - fx) + b[1] * fx) * (1 - fy) + (c[1] * (1 - fx) + d[1] * fx) * fy,
      ];
    }
    return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy;
  };

  // Sample set: sensor-space grid at ~half node pitch, alpha-gated, capped.
  const buildSamples = (stepSensor) => {
    const stepL0 = stepSensor / ds;
    const list = [];
    for (let ly = stepL0 / 2; ly < (frameH + padY * 2) / ds; ly += stepL0) {
      for (let lx = stepL0 / 2; lx < (frameW + padX * 2) / ds; lx += stepL0) {
        const sx = lx * ds - padX, sy = ly * ds - padY;
        if (sx < 0 || sy < 0 || sx >= width || sy >= height) continue;
        const a = alphaGrid ? clamp(nodeField((tx, ty) => alphaGrid[ty * gw + tx] || 0, lx, ly), 0, 1) : 1;
        if (!(a > 0.02)) continue;
        const [bx, by] = baseTexels ? nodeField((tx, ty) => {
          const i = (ty * gw + tx) * 2; return [baseTexels[i] || 0, baseTexels[i + 1] || 0];
        }, lx, ly) : [0, 0];
        list.push({ lx, ly, sx, sy, a, bx, by, ref: sampleImg(refLuma, sx, sy) });
      }
    }
    return list;
  };
  let stepSensor = Math.max(2, Math.floor((half * ds) / 2));
  let samples = buildSamples(stepSensor);
  const MAXS = 24000;
  if (samples.length > MAXS) {
    stepSensor *= Math.sqrt(samples.length / MAXS);
    samples = buildSamples(stepSensor);
  }
  const S = samples.length;
  if (!S) return unchanged();

  // Basis fields: B[k] = F(e_k) − F(0) at the samples (level-0 px).
  const ptsWith = (vals) => anchors.map((a, k) => ({ x: a.x, y: a.y, dx: vals[2 * k] || 0, dy: vals[2 * k + 1] || 0 }));
  const evalAt = (model) => {
    const out = new Float64Array(2 * S);
    for (let i = 0; i < S; i++) {
      const [fx, fy] = evalResidual(model, samples[i].lx, samples[i].ly);
      out[2 * i] = fx; out[2 * i + 1] = fy;
    }
    return out;
  };
  const F0 = evalAt(solveResidualField(ptsWith(new Float64Array(2 * P)), { lambdaRel }));
  const basis = [];
  for (let k = 0; k < 2 * P; k++) {
    const e = new Float64Array(2 * P); e[k] = 1;
    const fk = evalAt(solveResidualField(ptsWith(e), { lambdaRel }));
    for (let i = 0; i < 2 * S; i++) fk[i] -= F0[i];
    basis.push(fk);
  }

  // Warped comp values + gain/offset fit + residual/RMS for a theta.
  const cwArr = new Float64Array(S);
  const evalResiduals = (th) => {
    const model = solveResidualField(ptsWith(th), { lambdaRel });
    let sw = 0, sr = 0, sc = 0, srr = 0, src = 0, scc = 0;
    for (let i = 0; i < S; i++) {
      const s = samples[i];
      const [fx, fy] = evalResidual(model, s.lx, s.ly);
      const shx = (s.bx + s.a * (fx - s.bx)) * ds, shy = (s.by + s.a * (fy - s.by)) * ds;
      const cw = sampleImg(compLuma, s.sx + shx, s.sy + shy);
      cwArr[i] = cw;
      const w = s.a;
      sw += w; sr += w * s.ref; sc += w * cw; srr += w * s.ref * s.ref; src += w * s.ref * cw; scc += w * cw * cw;
    }
    let g = 1, o = 0;
    const mc = sc / sw, mr = sr / sw;
    const varC = scc / sw - mc * mc, cov = src / sw - mc * mr;
    if (varC > 1e-9 && sw > 0) { g = cov / varC; o = mr - g * mc; }
    if (!Number.isFinite(g) || !Number.isFinite(o)) { g = 1; o = 0; }
    let num = 0;
    const eArr = new Float64Array(S);
    for (let i = 0; i < S; i++) {
      const e = g * cwArr[i] + o - samples[i].ref;
      eArr[i] = e;
      num += samples[i].a * e * e;
    }
    return { e: eArr, g, rms: sw > 0 ? Math.sqrt(num / sw) : Infinity, model };
  };

  let cur = evalResiduals(theta);
  const rmsBefore = cur.rms;
  const N = 2 * P;
  for (let it = 0; it < iterations; it++) {
    // Huber weights from the MAD of the current residuals.
    const absE = [];
    for (let i = 0; i < S; i++) if (samples[i].a > 0.02) absE.push(Math.abs(cur.e[i]));
    absE.sort((a, b) => a - b);
    const med = absE.length ? absE[Math.floor(absE.length / 2)] : 0;
    const huberT = Math.max(2 * 1.4826 * med, 1e-6);
    // Comp image gradients at the current warped positions.
    const model = cur.model;
    const H = new Float64Array(N * N);
    const rhs = new Float64Array(N);
    for (let i = 0; i < S; i++) {
      const s = samples[i];
      const e = cur.e[i];
      const ae = Math.abs(e);
      const wgt = s.a * (ae <= huberT ? 1 : huberT / ae);
      if (!(wgt > 0)) continue;
      const [fx, fy] = evalResidual(model, s.lx, s.ly);
      const shx = (s.bx + s.a * (fx - s.bx)) * ds, shy = (s.by + s.a * (fy - s.by)) * ds;
      const qx = s.sx + shx, qy = s.sy + shy;
      const gx = (sampleImg(compLuma, qx + 1, qy) - sampleImg(compLuma, qx - 1, qy)) / 2;
      const gy = (sampleImg(compLuma, qx, qy + 1) - sampleImg(compLuma, qx, qy - 1)) / 2;
      const J = new Float64Array(N);
      const gs = cur.g * ds * s.a;
      for (let k = 0; k < N; k++) J[k] = gs * (gx * basis[k][2 * i] + gy * basis[k][2 * i + 1]);
      for (let p = 0; p < N; p++) {
        if (!J[p]) continue;
        rhs[p] -= wgt * J[p] * e;
        const Hp = p * N;
        for (let q = p; q < N; q++) H[Hp + q] += wgt * J[p] * J[q];
      }
    }
    for (let p = 0; p < N; p++) for (let q = p + 1; q < N; q++) H[q * N + p] = H[p * N + q];
    let trace = 0;
    for (let p = 0; p < N; p++) trace += H[p * N + p];
    const damp = (N ? trace / N : 0) * 1e-3 + 1e-12;
    for (let p = 0; p < N; p++) H[p * N + p] += damp;
    const delta = solveLinear(H, rhs, N, 1);
    if (!delta) break;
    for (let k = 0; k < N; k++) delta[k] = clamp(delta[k], -8, 8);
    // Backtracking: accept only RMS-improving steps.
    let accepted = false;
    let scale = 1;
    for (let bt = 0; bt < 4; bt++) {
      const trial = Float64Array.from(theta, (v, i) => v + delta[i] * scale);
      const res = evalResiduals(trial);
      if (res.rms < cur.rms) {
        theta = trial; cur = res; accepted = true; break;
      }
      scale /= 2;
    }
    if (!accepted) break;
    if (rmsBefore - cur.rms < 1e-9) break;
  }

  const out = input.map((p) => ({ ...p }));
  validIdx.forEach((src, k) => { out[src].dx = theta[2 * k]; out[src].dy = theta[2 * k + 1]; });
  return { points: out, rmsBefore, rmsAfter: cur.rms, samples: S };
}
