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
