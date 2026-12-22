// CPU-side visualization + scoring math for the alignment inspector.
//
// Ports of Burst Photo's visualize branch:
//  - viz/visualize.swift: alignment stats, CPU alignment-field rendering
//    (render_alignment_color kernel logic), brightness matching (least-squares
//    + robust inlier-maximizing), gray tonemapping, box downsampling.
//  - inspect/inspect.swift: alignment_variation_in_roi (the score used both by
//    the inspector's ROI column and for automatic frame rejection).
//
// All functions are DOM-free and run in Node too (unit-testable).
//
// The solver-motion queries (lkrFindTile/lkrMotionAt) live in merge_lkreloaded.js
// — that module owns the diagnostics shape — and are re-exported here for the
// inspector's LK-Reloaded views.
import { lkrFindTile, lkrMotionAt } from './merge_lkreloaded.js';
export { lkrFindTile, lkrMotionAt };

// ---------------------------------------------------------------- alignment field

/**
 * Summary of the per-tile shifts of one alignment grid (all values in pyramid
 * level-0 pixels; multiply by the grid's downscale factor for sensor pixels).
 * texels: Int32Array [dx0, dy0, dx1, dy1, ...], one pair per tile (row-major).
 */
export function alignmentStats(texels) {
  const nTiles = texels.length / 2;
  let minDx = Infinity, maxDx = -Infinity, minDy = Infinity, maxDy = -Infinity;
  let magnitudeSum = 0;
  for (let i = 0; i < nTiles; i++) {
    const dx = texels[2 * i], dy = texels[2 * i + 1];
    if (dx < minDx) minDx = dx;
    if (dx > maxDx) maxDx = dx;
    if (dy < minDy) minDy = dy;
    if (dy > maxDy) maxDy = dy;
    magnitudeSum += Math.sqrt(dx * dx + dy * dy);
  }
  return {
    minDx, maxDx, minDy, maxDy,
    meanMagnitude: magnitudeSum / nTiles,
    // largest absolute shift component in the field
    maxAbsShift: Math.max(Math.abs(minDx), Math.abs(maxDx), Math.abs(minDy), Math.abs(maxDy)),
  };
}

/**
 * Roughness of an alignment grid: per interior tile, the magnitude of its
 * shift's deviation from the component-wise median of its 4-neighbors
 * (level-0 px). A clean mapping of a rigid/parallax scene is locally
 * smooth, so this stays near 0; a weak (e.g. blurry) alignment target makes
 * the per-tile argmin flip ±1 texel on textured tiles and the median
 * deviation rises measurably — the signal the reference trial in
 * src/inspect.js ranks candidates by. (4-neighbor, not 8: an 8-neighbor
 * median is blind to checkerboard flip patterns, where diagonal neighbors
 * always agree with the center.) Returns {median, p90, mean, count};
 * small grids (< 3x3) report zeros.
 *
 * opts.rect ({tx0, ty0, tx1, ty1} tile indices, end-exclusive) restricts the
 * statistic to tiles inside that window (neighbors may sit outside it) —
 * the reference trial's subject-area mode, where focus/motion is local.
 */
export function alignmentRoughness(texels, width, height, opts = {}) {
  const zero = { median: 0, p90: 0, mean: 0, count: 0 };
  if (!texels || width < 3 || height < 3 || texels.length < width * height * 2) return zero;
  const txLo = Math.max(1, opts.rect?.tx0 ?? 1), txHi = Math.min(width - 1, opts.rect?.tx1 ?? width - 1);
  const tyLo = Math.max(1, opts.rect?.ty0 ?? 1), tyHi = Math.min(height - 1, opts.rect?.ty1 ?? height - 1);
  if (txHi <= txLo || tyHi <= tyLo) return zero;
  const devs = [];
  // component-wise median of the 4 orthogonal neighbors (mean of the middle two)
  const med4 = (a, b, c, d) => {
    const s = [a, b, c, d].sort((x, y) => x - y);
    return (s[1] + s[2]) / 2;
  };
  for (let ty = tyLo; ty < tyHi; ty++) {
    for (let tx = txLo; tx < txHi; tx++) {
      const ci = (ty * width + tx) * 2;
      const up = ((ty - 1) * width + tx) * 2, down = ((ty + 1) * width + tx) * 2;
      const left = (ty * width + tx - 1) * 2, right = (ty * width + tx + 1) * 2;
      const mx = med4(texels[left], texels[right], texels[up], texels[down]);
      const my = med4(texels[left + 1], texels[right + 1], texels[up + 1], texels[down + 1]);
      devs.push(Math.hypot(texels[ci] - mx, texels[ci + 1] - my));
    }
  }
  if (!devs.length) return zero;
  devs.sort((a, b) => a - b);
  let sum = 0;
  for (const d of devs) sum += d;
  return {
    median: medianOfSorted(devs),
    p90: devs[Math.min(devs.length - 1, Math.ceil(devs.length * 0.9) - 1)],
    mean: sum / devs.length,
    count: devs.length,
  };
}

/**
 * Render an alignment grid to RGBA (one pixel per tile — the blocky per-tile look),
 * used for the inspector's frame-list thumbnails (the main alignment view renders the
 * warp's bilinear field on the GPU instead — kernels.js align_field_rgba8).
 * `offset` (level-0 px) is subtracted from every tile shift BEFORE the color mapping,
 * so the reference offset (the subject medoid) reads zero (port of the kernel's offset).
 *
 * Color mapping is the optical-flow wheel: hue = shift direction, brightness = shift
 * magnitude. A zero field (the reference frame) renders uniform black.
 *
 * scale: level-0 px shift mapped to full saturation. Returns {rgba: Uint8ClampedArray, width, height}.
 */
export function renderAlignmentField(texels, width, height, { scale = 8, offsetX = 0, offsetY = 0 }) {
  const rgba = new Uint8ClampedArray(width * height * 4);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const i = (y * width + x) * 2;
      flowColor(rgba, (y * width + x) * 4, texels[i] - offsetX, texels[i + 1] - offsetY, scale);
    }
  }
  return { rgba, width, height };
}

// HSV flow wheel shared by the alignment renderers: hue = shift direction,
// brightness = shift magnitude (scale = px at full saturation).
function flowColor(rgba, o, dx, dy, scale) {
  const hue = (Math.atan2(dy, dx) + Math.PI) / (2 * Math.PI);
  const mag = clamp01(Math.hypot(dx, dy) / Math.max(scale, 1e-6));
  const k = Math.floor(hue * 6);
  const f = hue * 6 - k;
  let r, g, b;
  if (k < 0.5) { r = 1; g = f; b = 0; }
  else if (k < 1.5) { r = 1 - f; g = 1; b = 0; }
  else if (k < 2.5) { r = 0; g = 1; b = f; }
  else if (k < 3.5) { r = 0; g = 1 - f; b = 1; }
  else if (k < 4.5) { r = f; g = 0; b = 1; }
  else { r = 1; g = 0; b = 1 - f; }
  rgba[o] = 255 * r * mag;
  rgba[o + 1] = 255 * g * mag;
  rgba[o + 2] = 255 * b * mag;
  rgba[o + 3] = 255;
}

/**
 * Geometric medoid of a set of 2-D shifts: the actual sample minimizing the sum
 * of Euclidean distances to all samples (duplicate samples weight the sum).
 * Shifts may be [dx, dy] pairs or {dx, dy} objects. Returns {dx, dy, count}
 * (count = sample count) or null for no samples. Exact-duplicate aggregation
 * keeps integer alignment grids (few distinct shifts) fast; the early exit
 * prunes candidates that cannot win. Large inputs (float display texels,
 * where nearly every tile is distinct and exact aggregation is O(n²) —
 * seconds at full-frame grids) are first stride-sampled to ≤1024 samples:
 * the medoid only needs to be a representative actual shift, and on smooth
 * fields the sampled medoid coincides with the full one. Scoring grids
 * (detection populations, inspector stats on coarse texels) stay far below
 * the cap and remain exact.
 */
export function medoidShift(shifts) {
  if (!shifts || !shifts.length) return null;
  let pool = shifts;
  const MAX_EXACT = 1024;
  if (shifts.length > MAX_EXACT) {
    const stride = Math.ceil(shifts.length / MAX_EXACT);
    pool = [];
    for (let i = 0; i < shifts.length; i += stride) pool.push(shifts[i]);
  }
  const byKey = new Map();
  for (const s of pool) {
    const dx = s[0] ?? s.dx, dy = s[1] ?? s.dy;
    if (!Number.isFinite(dx) || !Number.isFinite(dy)) continue;
    const key = `${dx},${dy}`;
    const e = byKey.get(key);
    if (e) e.count++;
    else byKey.set(key, { dx, dy, count: 1 });
  }
  const pts = [...byKey.values()];
  if (!pts.length) return null;
  let best = pts[0], bestSum = Infinity;
  for (const cand of pts) {
    let sum = 0;
    for (const other of pts) {
      sum += other.count * Math.hypot(cand.dx - other.dx, cand.dy - other.dy);
      if (sum >= bestSum) break; // cannot win — prune the rest
    }
    if (sum < bestSum) { bestSum = sum; best = cand; }
  }
  return { dx: best.dx, dy: best.dy, count: shifts.length };
}

// ------------------------------------------------- LK-Reloaded solver field
//
// The LK-Reloaded merge refines, per 512-px solve tile, a 6-parameter affine
// plus a per-16-px-block translation field during the reconstruction — its
// actual motion model (the block-matching grids only seed it). These helpers
// evaluate and render that field from the merge's retained diagnostics
// (payload.lkrDiagnostics), so the inspector can show the solver's own motion
// the same way the grid-based views show block-matching shifts.

/**
 * Index of the tile whose center is nearest to sensor position (x, y) — the
 * field is piecewise-affine per tile; overlapping tiles are assigned Voronoi-style.
 */
export function lkrFieldScale(diag) {
  const nbx = Math.ceil(diag.tileEdge / diag.block);
  const nb = nbx * nbx;
  const K = diag.affine.length / (diag.tiles.length * 6);
  const means = [];
  for (let k = 1; k < K; k++) {
    let s = 0, n = 0;
    for (let t = 0; t < diag.tiles.length; t += 2) {
      const cx = diag.tiles[t].gx + diag.tileEdge / 2, cy = diag.tiles[t].gy + diag.tileEdge / 2;
      const v = lkrMotionAt(diag, k, cx, cy);
      s += Math.hypot(v.dx, v.dy) / 2;   // sensor → level-0 px
      n++;
    }
    if (n) means.push(s / n);
  }
  if (!means.length) return 8;
  means.sort((a, b) => a - b);
  return Math.max(4, Math.min(252, Math.round(2 * means[means.length >> 1])));
}

/**
 * Render the solver-refined motion field of one frame at render resolution
 * (each pixel samples the field at its frame position and maps it through the
 * same optical-flow wheel as the grid views). offsetX/offsetY (level-0 px, the
 * subject medoid motion) are subtracted before the color mapping, so the
 * subject's representative motion reads zero.
 */
export function renderLkrMotionField(diag, frameIdx, outW, outH, { scale = 8, offsetX = 0, offsetY = 0 } = {}) {
  const rgba = new Uint8ClampedArray(outW * outH * 4);
  for (let y = 0; y < outH; y++) {
    const sy = Math.min(diag.H - 1, Math.round((y + 0.5) * diag.H / outH - 0.5));
    for (let x = 0; x < outW; x++) {
      const sx = Math.min(diag.W - 1, Math.round((x + 0.5) * diag.W / outW - 0.5));
      const v = lkrMotionAt(diag, frameIdx, sx, sy);
      flowColor(rgba, (y * outW + x) * 4, v.dx / 2 - offsetX, v.dy / 2 - offsetY, scale);
    }
  }
  return { rgba, width: outW, height: outH };
}

/**
 * Render the solver's robust data-term weights (last HQS iteration, pooled per
 * 16-px block) as a gray keep/discard mask: white = fully trusted.
 */
export function renderLkrWeights(diag, frameIdx, outW, outH) {
  const rgba = new Uint8ClampedArray(outW * outH * 4);
  const nbx = Math.ceil(diag.tileEdge / diag.block);
  const nb = nbx * nbx;
  const K = diag.wt.length / (diag.tiles.length * nb);
  for (let y = 0; y < outH; y++) {
    const sy = Math.min(diag.H - 1, Math.round((y + 0.5) * diag.H / outH - 0.5));
    for (let x = 0; x < outW; x++) {
      const sx = Math.min(diag.W - 1, Math.round((x + 0.5) * diag.W / outW - 0.5));
      const t = lkrFindTile(diag, sx, sy);
      const ux = sx - diag.tiles[t].gx, uy = sy - diag.tiles[t].gy;
      const bx = Math.min(nbx - 1, Math.max(0, Math.floor(ux / diag.block)));
      const by = Math.min(nbx - 1, Math.max(0, Math.floor(uy / diag.block)));
      const w = diag.wt[(t * K + frameIdx) * nb + by * nbx + bx];
      const g = Math.round(255 * Math.min(Math.max(w, 0), 1));
      const o = (y * outW + x) * 4;
      rgba[o] = g; rgba[o + 1] = g; rgba[o + 2] = g; rgba[o + 3] = 255;
    }
  }
  return { rgba, width: outW, height: outH };
}

/**
 * Block-average a single-channel Uint16Array image into a Float32Array of outW×outH
 * cell means. Each cell covers a floor(width/outW) × floor(height/outH) sample box
 * (edge cells clamp); used for the tonemapped overview of the merged result, the CPU
 * counterpart of the GPU pooled reads behind the other photo views.
 */
export function downsampleU16(pixels, width, height, outW, outH) {
  return downsampleU16Window(pixels, width, height, 0, 0, width, height, outW, outH);
}

/** Box-average the sub-window [x0,y0,x1,y1) — see downsampleRGBAWindow. */
export function downsampleU16Window(pixels, width, height, x0, y0, x1, y1, outW, outH) {
  const out = new Float32Array(outW * outH);
  const ww = Math.max(1, x1 - x0), wh = Math.max(1, y1 - y0);
  for (let oy = 0; oy < outH; oy++) {
    const ly0 = Math.floor((oy * wh) / outH);
    const ly1 = Math.max(ly0 + 1, Math.floor(((oy + 1) * wh) / outH));
    for (let ox = 0; ox < outW; ox++) {
      const lx0 = Math.floor((ox * ww) / outW);
      const lx1 = Math.max(lx0 + 1, Math.floor(((ox + 1) * ww) / outW));
      let sum = 0, n = 0;
      for (let y = y0 + ly0; y < y0 + ly1; y++) {
        let i = y * width + x0 + lx0;
        for (let x = lx0; x < lx1; x++, i++) sum += pixels[i];
        n += lx1 - lx0;
      }
      out[oy * outW + ox] = n ? sum / n : 0;
    }
  }
  return out;
}

/**
 * Box-average an RGBA image into an outW×outH RGBA bitmap (alpha forced opaque) — the
 * CPU counterpart of the GPU pooled reads; used to fit flashraw-developed full-res
 * frames (src/raw.js developBayer) into the inspector's display-size views.
 */
export function downsampleRGBA(rgba, width, height, outW, outH) {
  return downsampleRGBAWindow(rgba, width, height, 0, 0, width, height, outW, outH);
}

/**
 * Box-average the sub-window [x0,y0,x1,y1) of the source into an outW×outH bitmap.
 * Used for zoomed photo views: only the visible crop is rendered, at pane resolution,
 * so zoomed-in detail stays at 1:1 device pixels without caching pane-sized bitmaps
 * for every frame. Same exact-partition pooling as downsampleRGBA, applied to the
 * window; upsampling degenerates to nearest-neighbor.
 */
export function downsampleRGBAWindow(rgba, width, height, x0, y0, x1, y1, outW, outH) {
  const out = new Uint8ClampedArray(outW * outH * 4);
  const ww = Math.max(1, x1 - x0), wh = Math.max(1, y1 - y0);
  for (let oy = 0; oy < outH; oy++) {
    const ly0 = Math.floor((oy * wh) / outH);
    const ly1 = Math.max(ly0 + 1, Math.floor(((oy + 1) * wh) / outH));
    for (let ox = 0; ox < outW; ox++) {
      const lx0 = Math.floor((ox * ww) / outW);
      const lx1 = Math.max(lx0 + 1, Math.floor(((ox + 1) * ww) / outW));
      let r = 0, g = 0, b = 0, n = 0;
      for (let y = y0 + ly0; y < y0 + ly1; y++) {
        let i = (y * width + x0 + lx0) * 4;
        for (let x = lx0; x < lx1; x++, i += 4) {
          r += rgba[i]; g += rgba[i + 1]; b += rgba[i + 2]; n++;
        }
      }
      const o = (oy * outW + ox) * 4;
      out[o] = r / n; out[o + 1] = g / n; out[o + 2] = b / n; out[o + 3] = 255;
    }
  }
  return { rgba: out, width: outW, height: outH };
}

/**
 * Warp a developed RGBA image by a FLOAT alignment grid, rendering directly
 * at output resolution — the inspector's subpixel Warped view. For each
 * output pixel: map its center into the source window [x0,x1)×[y0,y1)
 * (index coords, pixel i covers [i, i+1)), sample the grid shift there
 * (bilinear over node centers, warp_bayer geometry, l0 px), convert to
 * sensor px, and sample the source at center + shift:
 *  - minifying (output footprint ≥ 1 source px): area-box sampling over the
 *    shifted footprint, so fractional shifts interpolate smoothly (the
 *    low-zoom behavior — no stairsteps from quantized shifts);
 *  - magnifying (footprint < 1 source px): nearest sampling, so source
 *    pixel blocks stay sharp but land at their true fractional position
 *    (quantized only to output px — e.g. at 8× zoom a 0.25px shift moves
 *    blocks by exactly 2 output px).
 * Where the shift gradient is large (a motion discontinuity: the mapping
 * folds or tears inside the output pixel), the pixel is supersampled —
 * sub-positions each sample at their own shift and average, so multiple
 * contributing input regions blend (as in the SR gather) instead of the
 * center sample duplicating/skipping source edge pixels into bright/dark
 * seams. Smooth areas (incl. mesh-warp gradients) keep the single-sample
 * path bit-identical.
 * At integer shifts this reproduces downsampleRGBAWindow's exact cell
 * partition. `grid` is float (or int) l0 texels [dx,dy,...]; `geom` is
 * {gridW, gridH, tileSize, downscale, padX, padY}. Alpha is forced opaque.
 */
export function warpRgbaWindow(rgba, width, height, grid, geom, outW, outH, x0 = 0, y0 = 0, x1 = width, y1 = height) {
  const out = new Uint8ClampedArray(outW * outH * 4);
  const { gridW: gw, gridH: gh, tileSize, downscale, padX = 0, padY = 0 } = geom;
  const ww = Math.max(1, x1 - x0), wh = Math.max(1, y1 - y0);
  const fw = ww / outW, fh = wh / outH;
  const half = tileSize / 2;
  const shiftAt = (cx, cy) => { // cx, cy: source pixel-center coords
    if (!grid || !gw || !gh) return [0, 0, 0];
    const gx = Math.min(Math.max(((cx + padX) / downscale) / half - 1, 0), gw - 1);
    const gy = Math.min(Math.max(((cy + padY) / downscale) / half - 1, 0), gh - 1);
    const ix = Math.floor(gx), iy = Math.floor(gy);
    const jx = Math.min(gw - 1, ix + 1), jy = Math.min(gh - 1, iy + 1);
    const fx = gx - ix, fy = gy - iy;
    const at = (tx, ty) => { const i = (ty * gw + tx) * 2; return [grid[i] || 0, grid[i + 1] || 0]; };
    const [ax, ay] = at(ix, iy), [bx, by] = at(jx, iy);
    const [cx2, cy2] = at(ix, jy), [dx2, dy2] = at(jx, jy);
    // Shift gradient (sensor px per sensor px): node pitch is `half` l0 px
    // per node and the returned shift is l0 × downscale, so dShift/dc
    // = (l0 derivative per node) / half. Folds/tears live where this
    // approaches/exceeds 1 in magnitude.
    const dGx = (bx - ax) * (1 - fy) + (dx2 - cx2) * fy;
    const dGy = (cx2 - ax) * (1 - fx) + (dx2 - bx) * fx;
    const grad = Math.max(Math.abs(dGx.x), Math.abs(dGx.y), Math.abs(dGy.x), Math.abs(dGy.y)) / half;
    return [
      ((ax * (1 - fx) + bx * fx) * (1 - fy) + (cx2 * (1 - fx) + dx2 * fx) * fy) * downscale,
      ((ay * (1 - fx) + by * fx) * (1 - fy) + (cy2 * (1 - fx) + dy2 * fx) * fy) * downscale,
      grad,
    ];
  };
  // Separable sample weights along one axis: footprint [c−f/2, c+f/2] in
  // index coords (area) or the single nearest pixel (magnified). Returns
  // [startIndex, weights[]] over clamped source indices.
  const axisWeights = (c, f, len) => {
    if (f < 1) {
      const i = Math.min(len - 1, Math.max(0, Math.floor(c)));
      return [i, [1]];
    }
    const lo = Math.max(0, c - f / 2), hi = Math.min(len, c + f / 2);
    const start = Math.max(0, Math.floor(lo)), end = Math.min(len - 1, Math.ceil(hi) - 1);
    const ws = [];
    for (let i = start; i <= end; i++) {
      ws.push(Math.max(0, Math.min(hi, i + 1) - Math.max(lo, i)));
    }
    return [start, ws];
  };
  // One area/nearest sample of the source at index-coord center (qx, qy)
  // with the given footprint (source px). Returns [r, g, b] or null when
  // the footprint falls entirely outside the frame.
  const sampleAt = (qx, qy, sfx, sfy) => {
    const [xStart, xw] = axisWeights(qx, sfx, width);
    const [yStart, yw] = axisWeights(qy, sfy, height);
    let r = 0, g = 0, b = 0, tot = 0;
    for (let j = 0; j < yw.length; j++) {
      const wy = yw[j];
      if (!wy) continue;
      let i = 4 * ((yStart + j) * width + xStart);
      for (let k = 0; k < xw.length; k++, i += 4) {
        const w = wy * xw[k];
        if (!w) continue;
        r += w * rgba[i]; g += w * rgba[i + 1]; b += w * rgba[i + 2]; tot += w;
      }
    }
    return tot > 0 ? [r / tot, g / tot, b / tot] : null;
  };
  for (let oy = 0; oy < outH; oy++) {
    const cyIdx = y0 + (oy + 0.5) * fh; // window-relative index coord; +y0 below via center
    for (let ox = 0; ox < outW; ox++) {
      const cxIdx = x0 + (ox + 0.5) * fw;
      const [sdx, sdy, grad] = shiftAt(cxIdx - 0.5, cyIdx - 0.5);
      let rgb = sampleAt(cxIdx + sdx, cyIdx + sdy, fw, fh);
      if (grad > 0.35) {
        // High-gradient pixel: supersample sub-positions across the output
        // footprint, each at its own shift (3×3, or 5×5 near folds), and
        // average — the warped footprint's true contributors, blended.
        const ns = grad > 1.25 ? 5 : 3;
        let r = 0, g = 0, b = 0, n = 0;
        for (let sy = 0; sy < ns; sy++) {
          const subCy = cyIdx + ((sy + 0.5) / ns - 0.5) * fh;
          for (let sx = 0; sx < ns; sx++) {
            const subCx = cxIdx + ((sx + 0.5) / ns - 0.5) * fw;
            const [ssdx, ssdy] = shiftAt(subCx - 0.5, subCy - 0.5);
            const c = sampleAt(subCx + ssdx, subCy + ssdy, fw / ns, fh / ns);
            if (c) { r += c[0]; g += c[1]; b += c[2]; n++; }
          }
        }
        if (n > 0) rgb = [r / n, g / n, b / n];
      }
      const o = 4 * (oy * outW + ox);
      if (rgb) { out[o] = rgb[0]; out[o + 1] = rgb[1]; out[o + 2] = rgb[2]; }
      out[o + 3] = 255;
    }
  }
  return { rgba: out, width: outW, height: outH };
}

// ------------------------------------------------------------------ ROI scoring

/**
 * Tiles of an alignment grid selected by a subject rect (fractions), each as
 * {shift:[dx,dy], fx, fy} with the tile-center frame fraction. Fully-inside
 * tiles (center at least half a tile inside the rect) and overlapping tiles
 * (center within half a tile of the rect) are collected separately — the
 * same split alignmentVariationInRoi uses.
 */
function roiTileData(texels, alignmentWidth, alignmentHeight, tileSize, downscaleFactor,
                     roi, frameWidth, frameHeight, padX, padY) {
  const inner = [], overlap = [];
  if (!texels || texels.length < alignmentWidth * alignmentHeight * 2 || !roi) return { inner, overlap };
  const halfTile = tileSize / 2;
  const n = normalizeRoi(roi);
  const x0 = (n.x0 * frameWidth + padX) / downscaleFactor;
  const x1 = (n.x1 * frameWidth + padX) / downscaleFactor;
  const y0 = (n.y0 * frameHeight + padY) / downscaleFactor;
  const y1 = (n.y1 * frameHeight + padY) / downscaleFactor;
  for (let ty = 0; ty < alignmentHeight; ty++) {
    const cy = (ty + 1) * halfTile;
    for (let tx = 0; tx < alignmentWidth; tx++) {
      const cx = (tx + 1) * halfTile;
      const entry = {
        shift: [texels[(ty * alignmentWidth + tx) * 2], texels[(ty * alignmentWidth + tx) * 2 + 1]],
        fx: (cx * downscaleFactor - padX) / frameWidth,
        fy: (cy * downscaleFactor - padY) / frameHeight,
      };
      if (cx >= x0 + halfTile && cx <= x1 - halfTile && cy >= y0 + halfTile && cy <= y1 - halfTile) {
        inner.push(entry);
      } else if (cx >= x0 - halfTile && cx <= x1 + halfTile && cy >= y0 - halfTile && cy <= y1 + halfTile) {
        overlap.push(entry);
      }
    }
  }
  return { inner, overlap };
}

/** The subject-rect tile selection used for scoring: inner tiles when there are at least four, else overlapping tiles. */
function roiSelectedTiles(texels, alignmentWidth, alignmentHeight, tileSize, downscaleFactor,
                          roi, frameWidth, frameHeight, padX, padY) {
  const { inner, overlap } = roiTileData(texels, alignmentWidth, alignmentHeight, tileSize, downscaleFactor,
                                         roi, frameWidth, frameHeight, padX, padY);
  return inner.length >= 4 ? inner : overlap;
}

/** Shifts of the subject-rect tiles (see roiSelectedTiles). */
export function subjectShiftsInRoi(texels, alignmentWidth, alignmentHeight, tileSize, downscaleFactor,
                                   roi, frameWidth, frameHeight, padX, padY) {
  return roiSelectedTiles(texels, alignmentWidth, alignmentHeight, tileSize, downscaleFactor,
                          roi, frameWidth, frameHeight, padX, padY).map((t) => t.shift);
}

/**
 * Geometric medoid shift of the subject-rect tiles (level-0 px): the actual
 * tile shift minimizing total deviation from the subject's other tile shifts
 * — the robust representative alignment of the subject, used as the zero
 * reference of the alignment views / Original-view registration. Null when
 * the rect selects no tiles.
 */
export function subjectMedoidShiftInRoi(texels, alignmentWidth, alignmentHeight, tileSize, downscaleFactor,
                                        roi, frameWidth, frameHeight, padX, padY) {
  return medoidShift(subjectShiftsInRoi(texels, alignmentWidth, alignmentHeight, tileSize, downscaleFactor,
                                        roi, frameWidth, frameHeight, padX, padY));
}

/**
 * Variation of the tile alignment field inside a rectangle (fractions of the frame,
 * origin top-left): each tile's shift is compared to the per-axis median shift of the
 * region, combined to a magnitude, and averaged over all tiles in the region (no
 * outlier exclusion — the worst-matching tiles are the signal). Only tiles fully
 * inside the rectangle are used when there are at least four of them (boundary tiles
 * mix subject and background motion); otherwise overlapping tiles are used. Returns
 * the score in level-0 pixels (lower = more rigid mapping to the reference), or null
 * if the rectangle is smaller than a few tiles.
 *
 * Port of alignment_variation_in_roi() in inspect/inspect.swift.
 */
export function alignmentVariationInRoi(texels, alignmentWidth, alignmentHeight, tileSize, downscaleFactor,
                                        roi, frameWidth, frameHeight, padX, padY) {
  if (!texels || texels.length < alignmentWidth * alignmentHeight * 2) return null;
  const tiles = subjectShiftsInRoi(texels, alignmentWidth, alignmentHeight, tileSize, downscaleFactor,
                                   roi, frameWidth, frameHeight, padX, padY);
  if (tiles.length < 4) return null;

  // robust center: per-axis median shift, then mean per-tile deviation magnitude (the
  // median only makes the measure translation-invariant — no tiles are excluded)
  const medX = medianOfSorted(tiles.map((t) => t[0]).sort((a, b) => a - b));
  const medY = medianOfSorted(tiles.map((t) => t[1]).sort((a, b) => a - b));
  let sum = 0;
  for (const [dx, dy] of tiles) sum += Math.hypot(dx - medX, dy - medY);
  return sum / tiles.length;
}

/**
 * Mask membership at frame fraction (fx, fy): nearest mask pixel > 0.
 * mask: {data|mask: Uint8Array-like, width, height} in frame fractions.
 */
export function maskAt(mask, fx, fy) {
  if (!mask || !(fx >= 0 && fx < 1) || !(fy >= 0 && fy < 1)) return false;
  const data = mask.data ?? mask.mask;
  if (!data || !mask.width || !mask.height) return false;
  const x = Math.min(mask.width - 1, Math.floor(fx * mask.width));
  const y = Math.min(mask.height - 1, Math.floor(fy * mask.height));
  return data[y * mask.width + x] > 0;
}

/**
 * Tiles whose centers fall inside a subject mask, each as {shift, fx, fy}.
 * When no tile center falls inside (a mask smaller than the tile spacing),
 * the single tile nearest the mask bbox center stands in, so a medoid/sample
 * always exists; the variation score still requires ≥4 real tiles.
 */
function maskTileData(texels, alignmentWidth, alignmentHeight, tileSize, downscaleFactor,
                      mask, frameWidth, frameHeight, padX, padY) {
  const tiles = [];
  if (!texels || texels.length < alignmentWidth * alignmentHeight * 2 || !mask) return tiles;
  const halfTile = tileSize / 2;
  const bcx = mask.bbox ? (mask.bbox.x0 + mask.bbox.x1) / 2 : 0.5;
  const bcy = mask.bbox ? (mask.bbox.y0 + mask.bbox.y1) / 2 : 0.5;
  let nearest = null, nearestD = Infinity;
  for (let ty = 0; ty < alignmentHeight; ty++) {
    for (let tx = 0; tx < alignmentWidth; tx++) {
      // tile center in unpadded level-0 px → frame fraction (same geometry as the ROI helper)
      const cxL0 = (tx + 1) * halfTile - padX / downscaleFactor;
      const cyL0 = (ty + 1) * halfTile - padY / downscaleFactor;
      const fx = (cxL0 * downscaleFactor) / frameWidth;
      const fy = (cyL0 * downscaleFactor) / frameHeight;
      const i = (ty * alignmentWidth + tx) * 2;
      const entry = { shift: [texels[i], texels[i + 1]], fx, fy };
      const d = (fx - bcx) ** 2 + (fy - bcy) ** 2;
      if (d < nearestD) { nearestD = d; nearest = entry; }
      if (maskAt(mask, fx, fy)) tiles.push(entry);
    }
  }
  return tiles.length ? tiles : (nearest ? [nearest] : tiles);
}

/** Shifts of the tiles whose centers fall inside the mask (nearest-tile fallback, see maskTileData). */
export function subjectShiftsInMask(texels, alignmentWidth, alignmentHeight, tileSize, downscaleFactor,
                                    mask, frameWidth, frameHeight, padX, padY) {
  return maskTileData(texels, alignmentWidth, alignmentHeight, tileSize, downscaleFactor,
                      mask, frameWidth, frameHeight, padX, padY).map((t) => t.shift);
}

/**
 * Geometric medoid shift of the mask tiles (level-0 px) — the mask analogue
 * of subjectMedoidShiftInRoi. Null only when the grid/mask is unusable.
 */
export function subjectMedoidShiftInMask(texels, alignmentWidth, alignmentHeight, tileSize, downscaleFactor,
                                         mask, frameWidth, frameHeight, padX, padY) {
  return medoidShift(subjectShiftsInMask(texels, alignmentWidth, alignmentHeight, tileSize, downscaleFactor,
                                         mask, frameWidth, frameHeight, padX, padY));
}

/** Resolve a subject ({kind:'mask',mask} | {kind:'box',roi} | raw mask | raw roi) to {mask}|{roi}|{}. */
function resolveSubjectForSamples(subject) {
  if (!subject) return {};
  if (subject.kind === 'mask' && subject.mask) return { mask: subject.mask };
  if (subject.kind === 'box' && subject.roi) return { roi: subject.roi };
  if (subject.mask?.width && (subject.mask.data || subject.mask.mask)) return { mask: subject.mask };
  if (subject.width && (subject.data || subject.mask)) return { mask: subject };
  if (subject.roi) return { roi: subject.roi };
  if (subject.x0 !== undefined) return { roi: subject };
  return {};
}

/**
 * Frame-fraction sample points inside a subject — the tile centers the
 * subject selection uses (roiSelectedTiles for a box, centers inside the
 * mask, nearest-tile/bbox-center fallback). Used to sample continuous
 * alignment fields (LK-Reloaded solver motion) at the subject for a medoid.
 */
export function subjectSampleFractions(subject, alignmentWidth, alignmentHeight, tileSize, downscaleFactor,
                                       frameWidth, frameHeight, padX, padY) {
  const { mask, roi } = resolveSubjectForSamples(subject);
  if (mask) {
    // centers only — texels unused; pass a correctly-sized dummy grid
    return maskTileData(new Int32Array(alignmentWidth * alignmentHeight * 2), alignmentWidth, alignmentHeight,
                        tileSize, downscaleFactor, mask, frameWidth, frameHeight, padX, padY)
      .map((t) => ({ fx: t.fx, fy: t.fy }));
  }
  if (roi) {
    return roiSelectedTiles(new Int32Array(alignmentWidth * alignmentHeight * 2), alignmentWidth, alignmentHeight,
                            tileSize, downscaleFactor, roi, frameWidth, frameHeight, padX, padY)
      .map((t) => ({ fx: t.fx, fy: t.fy }));
  }
  return [];
}

/**
 * Alignment-field variation inside a subject MASK (the mask analogue of
 * alignmentVariationInRoi): tiles whose centers fall inside the mask,
 * per-axis median shift, mean per-tile deviation magnitude (level-0 px).
 * Returns null when fewer than 4 tiles fall inside the mask.
 */
export function alignmentVariationInMask(texels, alignmentWidth, alignmentHeight, tileSize, downscaleFactor,
                                          mask, frameWidth, frameHeight, padX, padY) {
  if (!texels || texels.length < alignmentWidth * alignmentHeight * 2) return null;
  // real inside-mask tiles only (no nearest-tile fallback): count from the raw getter by
  // checking centers again would duplicate the loop — maskTileData's fallback yields one
  // tile, which the <4 check below rejects exactly as before.
  const tiles = subjectShiftsInMask(texels, alignmentWidth, alignmentHeight, tileSize, downscaleFactor,
                                    mask, frameWidth, frameHeight, padX, padY);
  if (tiles.length < 4) return null;
  const medX = medianOfSorted(tiles.map((t) => t[0]).sort((a, b) => a - b));
  const medY = medianOfSorted(tiles.map((t) => t[1]).sort((a, b) => a - b));
  let sum = 0;
  for (const [dx, dy] of tiles) sum += Math.hypot(dx - medX, dy - medY);
  return sum / tiles.length;
}

/**
 * Mean of a flat values grid (e.g. the inspector's diff192 downsample) over
 * cells whose centers fall inside the mask; null when no cell qualifies.
 */
export function diffScoreInMask(values, width, height, mask) {
  if (!values || !width || !height) return null;
  let sum = 0, count = 0;
  for (let y = 0; y < height; y++) {
    const fy = (y + 0.5) / height;
    for (let x = 0; x < width; x++) {
      if (!maskAt(mask, (x + 0.5) / width, fy)) continue;
      sum += values[y * width + x];
      count++;
    }
  }
  return count ? sum / count : null;
}

/** Normalize + validate a ROI rect given as fractions; null when too small to score. */
export function normalizeRoi(roi) {
  const x0 = Math.min(roi.x0, roi.x1), x1 = Math.max(roi.x0, roi.x1);
  const y0 = Math.min(roi.y0, roi.y1), y1 = Math.max(roi.y0, roi.y1);
  return { x0, y0, x1, y1 };
}

export function roiIsDegenerate(roi) {
  const n = normalizeRoi(roi);
  return Math.abs(n.x1 - n.x0) * Math.abs(n.y1 - n.y0) < 0.0005;
}

// ----------------------------------------------------------- brightness matching

/**
 * Least-squares brightness match (comp_matched = gain * comp + offset ≈ ref) between two
 * equally sized arrays by linear regression. Returns (1, 0) for degenerate inputs.
 * Port of brightness_match_values() in viz/visualize.swift.
 */
export function brightnessMatchValues(refValues, compValues) {
  let n = 0, sumX = 0, sumY = 0, sumXX = 0, sumXY = 0;
  for (let i = 0; i < refValues.length; i++) {
    const x = compValues[i], y = refValues[i];
    n += 1;
    sumX += x; sumY += y;
    sumXX += x * x; sumXY += x * y;
  }
  const denominator = n * sumXX - sumX * sumX;
  if (!(denominator > 1e-9)) return { gain: 1, offset: 0 };
  const gain = (n * sumXY - sumX * sumY) / denominator;
  const offset = (sumY - gain * sumX) / n;
  // guard against pathological fits (e.g. mostly-flat frames)
  if (!Number.isFinite(gain) || !Number.isFinite(offset) || gain <= 0.2 || gain >= 5.0) {
    return { gain: 1, offset: 0 };
  }
  return { gain, offset };
}

/**
 * Robust brightness match that maximizes the number of pixels with approximately zero
 * difference (inliers, within `tolerance`) instead of minimizing least squares, so that
 * moving content and occlusions do not bias the fit. For every candidate gain, the
 * optimal offset is found exactly with an interval-covering sweep; the gain with the
 * most inliers wins and is then refined. Returns {gain, offset, inlierFraction}. Falls
 * back to a least-squares fit if fewer than 25% of the values can be described by a
 * single (gain, offset) pair.
 * Port of robust_brightness_match_values() in viz/visualize.swift.
 */
export function robustBrightnessMatchValues(refValues, compValues, tolerance) {
  const n = refValues.length;
  if (n < 16) return { gain: 1, offset: 0, inlierFraction: 0 };
  const tol = Math.max(tolerance, 1e-4);

  // For a fixed gain g, inliers are the residuals r_i = y_i - g*x_i with |r_i - o| <= tol,
  // i.e. the offset o must lie in [r_i - tol, r_i + tol]. The region covered by the most
  // intervals is found exactly by a sweep over the 2n interval endpoints; the midpoint of
  // that region is used as the offset.
  const bestOffsetForGain = (gain) => {
    const events = new Float64Array(2 * n);
    for (let i = 0; i < n; i++) {
      const residual = refValues[i] - gain * compValues[i];
      events[2 * i] = residual - tol;
      events[2 * i + 1] = residual + tol + 1e-6;
    }
    const order = Array.from({ length: 2 * n }, (_, i) => i).sort((a, b) => events[a] - events[b]);
    let count = 0, bestInliers = 0, bestLeft = 0, bestRight = 0;
    for (const idx of order) {
      const delta = (idx & 1) === 0 ? 1 : -1; // even index = interval start
      if (count === bestInliers && bestInliers > 0) bestRight = events[idx];
      count += delta;
      if (count > bestInliers) {
        bestInliers = count;
        bestLeft = events[idx];
      }
    }
    return { offset: 0.5 * (bestLeft + bestRight), inliers: bestInliers };
  };

  let best = { inliers: -1, gain: 1, offset: 0 };
  for (let gain = 0.6; gain <= 1.7; gain += 0.01) {
    const { offset, inliers } = bestOffsetForGain(gain);
    if (inliers > best.inliers) best = { inliers, gain, offset };
  }
  for (let fine = best.gain - 0.01; fine <= best.gain + 0.01; fine += 0.002) {
    const { offset, inliers } = bestOffsetForGain(fine);
    if (inliers > best.inliers) best = { inliers, gain: fine, offset };
  }

  if (best.inliers * 4 < n) {
    const leastSquares = brightnessMatchValues(refValues, compValues);
    return { gain: leastSquares.gain, offset: leastSquares.offset, inlierFraction: best.inliers / n };
  }
  return { gain: best.gain, offset: best.offset, inlierFraction: best.inliers / n };
}

// --------------------------------------------------------------- small utilities

export function medianOfSorted(values) {
  if (!values.length) return 1.0;
  const mid = values.length >> 1;
  return values.length % 2 === 1 ? values[mid] : 0.5 * (values[mid - 1] + values[mid]);
}

/**
 * Box-average a flat float array (row-major) to roughly `targetLongSide` samples on the
 * long side, keeping the aspect ratio. CPU counterpart of the area_pool_f32 kernel.
 */
export function downsampleValues(values, width, height, targetLongSide = 48) {
  let targetWidth = targetLongSide, targetHeight = targetLongSide;
  if (width >= height) {
    targetHeight = Math.max((height * targetLongSide / width) | 0, 1);
  } else {
    targetWidth = Math.max((width * targetLongSide / height) | 0, 1);
  }
  const output = new Float32Array(targetWidth * targetHeight);
  for (let y = 0; y < targetHeight; y++) {
    const y0 = (y * height / targetHeight) | 0;
    const y1 = Math.max(((y + 1) * height / targetHeight) | 0, y0 + 1);
    for (let x = 0; x < targetWidth; x++) {
      const x0 = (x * width / targetWidth) | 0;
      const x1 = Math.max(((x + 1) * width / targetWidth) | 0, x0 + 1);
      let sum = 0;
      for (let yy = y0; yy < y1; yy++) {
        const row = yy * width;
        for (let xx = x0; xx < x1; xx++) sum += values[row + xx];
      }
      output[y * targetWidth + x] = sum / ((y1 - y0) * (x1 - x0));
    }
  }
  return { values: output, width: targetWidth, height: targetHeight };
}

/**
 * Tonemap flat float values to grayscale RGBA (CPU counterpart of the gray_rgba8
 * kernel; used for frame-list thumbnails built from downsampled values).
 */
export function grayBitmapFromValues(values, width, height, whitePoint) {
  const rgba = new Uint8ClampedArray(width * height * 4);
  for (let i = 0; i < values.length; i++) {
    const u = clamp01(values[i] / Math.max(whitePoint, 1e-9)) * 255;
    const o = 4 * i;
    rgba[o] = u;
    rgba[o + 1] = u;
    rgba[o + 2] = u;
    rgba[o + 3] = 255;
  }
  return { rgba, width, height };
}

/**
 * Sobel edge bitmap of an RGBA image's luma (Rec.709), for the inspector's
 * "reference edges" overlay: the edge detection is used as an OPACITY MASK
 * for the image itself — RGB is preserved from the source and alpha carries
 * the edge magnitude normalized by a sampled 99th percentile of the nonzero
 * magnitudes, so a few hot pixels (speculars, clipped highlights) don't
 * wash the rest out. Composited over a view, the reference image shows only
 * along its edges, strongest where the edge is strongest; flat areas are
 * fully transparent. Border pixels replicate-clamp their neighborhood.
 * Returns {rgba, width, height}.
 */
/** Stable storage key for a burst's autosaved state, from its ordered
 *  input filenames (inspector autosave ↔ main.js recent-burst restore).
 *  '-' separators (not ':') so the key stays readable when it appears in
 *  the URL fragment (#burst=burstState-…); main.js normalizes the old
 *  colon format when comparing keys from stored URLs/recents entries. */
export function burstStateKey(names) {
  const s = (names ?? []).join('\n');
  let h = 5381;
  for (let i = 0; i < s.length; i++) h = ((h * 33) ^ s.charCodeAt(i)) >>> 0;
  return `burstState-${h.toString(36)}-${names?.length ?? 0}`;
}

export function lumaEdgeBitmap(rgba, width, height) {
  const out = new Uint8ClampedArray(width * height * 4);
  if (width < 3 || height < 3) return { rgba: out, width, height };
  const lum = new Float32Array(width * height);
  for (let i = 0; i < width * height; i++) {
    const o = i * 4;
    lum[i] = 0.2126 * rgba[o] + 0.7152 * rgba[o + 1] + 0.0722 * rgba[o + 2];
  }
  const mag = new Float32Array(width * height);
  for (let y = 0; y < height; y++) {
    const ym = Math.max(0, y - 1) * width, y0 = y * width, yp = Math.min(height - 1, y + 1) * width;
    for (let x = 0; x < width; x++) {
      const xm = Math.max(0, x - 1), xp = Math.min(width - 1, x + 1);
      const gx = -lum[ym + xm] - 2 * lum[y0 + xm] - lum[yp + xm]
        + lum[ym + xp] + 2 * lum[y0 + xp] + lum[yp + xp];
      const gy = -lum[ym + xm] - 2 * lum[ym + x] - lum[ym + xp]
        + lum[yp + xm] + 2 * lum[yp + x] + lum[yp + xp];
      mag[y0 + x] = Math.hypot(gx, gy);
    }
  }
  const stride = Math.max(1, Math.floor((width * height) / 200000));
  const samples = [];
  for (let i = 0; i < mag.length; i += stride) if (mag[i] > 0) samples.push(mag[i]);
  samples.sort((a, b) => a - b);
  const p99 = samples.length ? samples[Math.min(samples.length - 1, Math.floor(samples.length * 0.99))] : 0;
  const scale = Math.max(p99 * 1.25, 1e-6);
  for (let i = 0; i < mag.length; i++) {
    const o = i * 4;
    out[o] = rgba[o]; out[o + 1] = rgba[o + 1]; out[o + 2] = rgba[o + 2];
    out[o + 3] = Math.round(clamp01(mag[i] / scale) * 255);
  }
  return { rgba: out, width, height };
}

/**
 * White-on-transparent high-frequency bitmap of an RGBA image, for the
 * inspector's "reference HF" overlay: the per-channel residual against a
 * Gaussian-blurred copy (σ = 2px, separable, border replicate-clamp),
 * magnitude = max channel |orig − blurred|. Alpha carries the magnitude
 * normalized by a sampled 99th percentile of the nonzero magnitudes (the
 * same mapping as lumaEdgeBitmap), so identical/flat areas are fully
 * transparent (sub-LSB residuals count as zero) and larger differences
 * turn increasingly opaque. Returns {rgba, width, height}.
 */
export function referenceHfBitmap(rgba, width, height, sigma = 2) {
  const out = new Uint8ClampedArray(width * height * 4);
  if (width < 3 || height < 3) return { rgba: out, width, height };
  const radius = Math.max(1, Math.ceil(sigma * 3));
  const kernel = new Float32Array(2 * radius + 1);
  let kSum = 0;
  for (let k = -radius; k <= radius; k++) {
    const w = Math.exp(-(k * k) / (2 * sigma * sigma));
    kernel[k + radius] = w; kSum += w;
  }
  for (let k = 0; k < kernel.length; k++) kernel[k] /= kSum;
  const np = width * height;
  const tmp = new Float32Array(np * 3);
  const blur = new Float32Array(np * 3);
  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      let r = 0, g = 0, b = 0;
      for (let k = -radius; k <= radius; k++) {
        const xx = Math.min(width - 1, Math.max(0, x + k));
        const o = 4 * (row + xx), w = kernel[k + radius];
        r += w * rgba[o]; g += w * rgba[o + 1]; b += w * rgba[o + 2];
      }
      const d = 3 * (row + x);
      tmp[d] = r; tmp[d + 1] = g; tmp[d + 2] = b;
    }
  }
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      let r = 0, g = 0, b = 0;
      for (let k = -radius; k <= radius; k++) {
        const yy = Math.min(height - 1, Math.max(0, y + k));
        const o = 3 * (yy * width + x), w = kernel[k + radius];
        r += w * tmp[o]; g += w * tmp[o + 1]; b += w * tmp[o + 2];
      }
      const d = 3 * (y * width + x);
      blur[d] = r; blur[d + 1] = g; blur[d + 2] = b;
    }
  }
  const mag = new Float32Array(np);
  for (let i = 0; i < np; i++) {
    const o = 4 * i, d = 3 * i;
    mag[i] = Math.max(
      Math.abs(rgba[o] - blur[d]),
      Math.abs(rgba[o + 1] - blur[d + 1]),
      Math.abs(rgba[o + 2] - blur[d + 2]));
  }
  const stride = Math.max(1, Math.floor(np / 200000));
  const samples = [];
  for (let i = 0; i < mag.length; i += stride) if (mag[i] >= 0.5) samples.push(mag[i]);
  samples.sort((a, b) => a - b);
  const p99 = samples.length ? samples[Math.min(samples.length - 1, Math.floor(samples.length * 0.99))] : 0;
  const scale = Math.max(p99 * 1.25, 1e-6);
  for (let i = 0; i < np; i++) {
    const o = 4 * i;
    out[o] = 255; out[o + 1] = 255; out[o + 2] = 255;
    out[o + 3] = mag[i] < 0.5 ? 0 : Math.round(clamp01(mag[i] / scale) * 255);
  }
  return { rgba: out, width, height };
}

/**
 * Interpret a GPU readback of packed RGBA8 u32s (r | g<<8 | b<<16 | a<<24, as written by
 * the diff_rgba8/gray_rgba8 kernels) as an ImageData-ready Uint8ClampedArray. Relies on
 * little-endian u32 layout in GPU/CPU memory, like the existing convert_to_u16 readback.
 */
export function rgbaFromPackedU32(arrayBuffer) {
  return new Uint8ClampedArray(arrayBuffer);
}

// ---------------------------------------------- super-resolution merge diagnostics
//
// The Wronski merge (merge_superres.js) accumulates per output pixel and channel a
// weighted sum of gathered sample values (numerator) and weights (denominator), for
// every frame separately. The merge retains those accumulators box-downsampled to a
// diagnostic resolution (payload.srDiagnostics) so the inspector can show which frame
// contributed what where — the signal behind RGB-stripe/dot merge artifacts. Rendered
// here (CPU, DOM-free like the rest of this module): per-channel linear scale by a
// shared white point, then — unless `linear` is set — γ 1/2.2 so near-zero weight
// holes stay visible (default is linear: the planes' brightness is meaningful
// magnitudes, and the gamma flattened exactly the dimming one wants to read).

const SR_DIAG_GAMMA_LUT = (() => {
  const lut = new Uint8ClampedArray(256);
  for (let i = 0; i < 256; i++) lut[i] = Math.round(255 * Math.pow(i / 255, 1 / 2.2));
  return lut;
})();

/**
 * Tone-map a super-res diagnostic plane (vec4-interleaved f32: xyz = per-channel sums
 * in raw units, w unused) to an RGBA bitmap at the plane's own resolution. `white` is
 * the shared scale in raw units (→ 1.0); planes rendered with the same white are
 * brightness-comparable between frames. `opts.linear` (default true) skips the γ 1/2.2
 * LUT — gamma lifts near-zero weights so holes stay visible, but distorts magnitude.
 */
export function srDiagRGBBitmap(plane, width, height, white, opts = {}) {
  const linear = opts.linear ?? true;
  const rgba = new Uint8ClampedArray(width * height * 4);
  const w = Math.max(white, 1e-9);
  for (let i = 0; i < width * height; i++) {
    const s = i * 4;
    const o = i * 4;
    for (let c = 0; c < 3; c++) {
      const v = plane[s + c] / w;
      if (linear) rgba[o + c] = v <= 0 ? 0 : v >= 1 ? 255 : (v * 255) | 0;
      else rgba[o + c] = SR_DIAG_GAMMA_LUT[v <= 0 ? 0 : v >= 1 ? 255 : (v * 255) | 0];
    }
    rgba[o + 3] = 255;
  }
  return { rgba, width, height };
}

function clamp01(v) {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

// ------------------------------------------------------------------ sr flow view
//
// The SR merge retains, per comparison frame, the tile-resolution LK flow its
// sr_merge stage warps by (payload.srDiagnostics.flows: { texels: f32 x,y pairs
// in level-0 px, w, h }). The inspector's Alignment tab renders the coarser
// block-matching grid BEFORE that refinement, which can look harmless while the
// refined flow scatters by whole texture periods on self-similar content — the
// signal behind the rainbow-band weight patterns. These renderers expose the
// flow the merge actually used.

/**
 * Saturation scale for the SR flow views: the 99.5th percentile of |flow| over
 * EVERY comparison frame's retained grid — one scale per merge, like the
 * accumulators' shared whites, so frames are direction/magnitude comparable.
 */
export function srFlowWhite(flows) {
  const mags = [];
  for (const fl of flows) {
    for (let i = 0; i < fl.texels.length; i += 2) mags.push(Math.hypot(fl.texels[i], fl.texels[i + 1]));
  }
  if (!mags.length) return 1;
  mags.sort((a, b) => a - b);
  return Math.max(mags[Math.min(mags.length - 1, Math.floor(mags.length * 0.995))], 1e-6);
}

// White tile-node arrow for srFlowBitmap (a zero flow draws a single dot).
function srFlowArrow(rgba, W, H, x, y, dx, dy) {
  const steps = Math.max(1, Math.ceil(Math.hypot(dx, dy)));
  for (let s = 0; s <= steps; s++) {
    const px = Math.round(x + dx * s / steps), py = Math.round(y + dy * s / steps);
    if (px < 0 || py < 0 || px >= W || py >= H) continue;
    const o = (py * W + px) * 4;
    rgba[o] = 255; rgba[o + 1] = 255; rgba[o + 2] = 255;
  }
}

/**
 * Render one frame's retained SR flow grid as an HSV field with the shared
 * alignment wheel (hue = direction, brightness = magnitude / white), sampled
 * EXACTLY like the merge's sr_grid_lookup (node u = (sx+padX+0.5)/ts − 1,
 * bilinear, clamped) over the merge's scene-point mapping (sensor sx =
 * (ox+0.5)/zoom − 0.5) — so the field IS the flow sr_merge warps by, not a
 * re-derivation. White arrows mark the tile nodes when they are ≥ 12 canvas px
 * apart (zoomed views), their length saturating at half the node spacing (same
 * scale as the color).
 * geo: { frameW, frameH, padX?, padY?, zoom, tileSensor, downscale, outFullW, outFullH };
 * crop: normalized window of the OUTPUT frame, or null for all of it.
 */
export function srFlowBitmap(fl, geo, outW, outH, { crop = null, white = 1, arrows = true } = {}) {
  const rgba = new Uint8ClampedArray(outW * outH * 4);
  const cw = crop ? crop.w : 1, ch = crop ? crop.h : 1;
  const cx0 = crop ? crop.x : 0, cy0 = crop ? crop.y : 0;
  const padX = geo.padX ?? 0, padY = geo.padY ?? 0;
  const tex = fl.texels;
  const f = [0, 0];
  const sample = (sx, sy) => {
    const u = (sx + padX + 0.5) / geo.tileSensor - 1, v = (sy + padY + 0.5) / geo.tileSensor - 1;
    const x0 = Math.min(Math.max(Math.floor(u), 0), fl.w - 1);
    const y0 = Math.min(Math.max(Math.floor(v), 0), fl.h - 1);
    const x1 = Math.min(x0 + 1, fl.w - 1), y1 = Math.min(y0 + 1, fl.h - 1);
    const fx = Math.min(Math.max(u - x0, 0), 1), fy = Math.min(Math.max(v - y0, 0), 1);
    const i00 = (y0 * fl.w + x0) * 2, i01 = (y0 * fl.w + x1) * 2;
    const i10 = (y1 * fl.w + x0) * 2, i11 = (y1 * fl.w + x1) * 2;
    for (let k = 0; k < 2; k++) {
      const top = tex[i00 + k] + (tex[i01 + k] - tex[i00 + k]) * fx;
      const bot = tex[i10 + k] + (tex[i11 + k] - tex[i10 + k]) * fx;
      f[k] = top + (bot - top) * fy;
    }
  };
  for (let py = 0; py < outH; py++) {
    const sy = ((cy0 + (py + 0.5) * ch / outH) * geo.outFullH + 0.5) / geo.zoom - 0.5;
    for (let px = 0; px < outW; px++) {
      const sx = ((cx0 + (px + 0.5) * cw / outW) * geo.outFullW + 0.5) / geo.zoom - 0.5;
      sample(sx, sy);
      flowColor(rgba, (py * outW + px) * 4, f[0], f[1], white);
    }
  }
  let arrowsDrawn = 0;
  const spacing = geo.tileSensor * geo.zoom * outW / (cw * geo.outFullW);   // canvas px per node gap
  if (arrows && spacing >= 12) {
    const len = 0.45 * spacing;
    for (let j = 0; j < fl.h; j++) {
      for (let i = 0; i < fl.w; i++) {
        // node i's center sits at unpadded sensor ts·(i+1) − padX − 0.5 (inverts the lookup's u)
        const sx = geo.tileSensor * (i + 1) - padX - 0.5, sy = geo.tileSensor * (j + 1) - padY - 0.5;
        const cxp = (((sx + 0.5) * geo.zoom - 0.5) / geo.outFullW - cx0) / cw * outW;
        const cyp = (((sy + 0.5) * geo.zoom - 0.5) / geo.outFullH - cy0) / ch * outH;
        if (cxp < -spacing || cyp < -spacing || cxp > outW + spacing || cyp > outH + spacing) continue;
        const k = (j * fl.w + i) * 2;
        srFlowArrow(rgba, outW, outH, cxp, cyp, tex[k] / white * len, tex[k + 1] / white * len);
        arrowsDrawn++;
      }
    }
  }
  return { rgba, width: outW, height: outH, arrowsDrawn };
}
