// Per-frame robustness overrides: user-painted corrections to a merge
// algorithm's computed keep/discard weights, stored on the frame record
// (loadedFrames[i].robustnessOverride) so they survive re-inspection within
// the loaded burst and are picked up by every merge of that frame.
//
// Representation: two float32 planes at segmentation resolution (long side
// <=1024, like the subject masks):
//   strength s in [0,1] — how strongly the override applies at a pixel
//   value    v in [0,1] — the weight to blend toward (1 = include, 0 = exclude)
// Effective weight: w' = (1-s)·w + s·v. Unpainted pixels have s=0 (no-op).
// Painting uses alpha compositing ("over"): a dab/coverage of alpha a and
// target t updates s' = a + s(1-a), v' = (a·t + s(1-a)·v)/s' — so a soft
// brush edge over a previously painted area blends instead of hard-cutting,
// and a full-alpha dab always lands exactly on the target.

/** Plane dims for a frame (same long-side-1024 rule as the subject masks). */
export function robustnessPlaneDims(frameW, frameH) {
  const wide = frameW >= frameH;
  return {
    width: wide ? 1024 : Math.max(1, Math.round(1024 * frameW / frameH)),
    height: wide ? Math.max(1, Math.round(1024 * frameH / frameW)) : 1024,
  };
}

export function createRobustnessOverride(width, height) {
  return {
    strength: new Float32Array(width * height),
    value: new Float32Array(width * height),
    width, height,
    version: 0,      // bumped on every committed edit (cache keys)
    painted: false,  // any dab/coverage ever applied
    rect: null,      // optional normalized sub-rect of the planes (crop merges)
  };
}

const clamp01 = (v) => (v <= 0 ? 0 : v >= 1 ? 1 : v);

/** Effective weight after override (CPU mirror of the GPU blend kernels). */
export function blendRobustnessWeight(w, s, v) {
  return clamp01((1 - s) * w + s * v);
}

/** Alpha-composite one paint sample (alpha a, target t) into plane pixel i. */
function paintPixel(ov, i, a, t) {
  if (!(a > 0)) return;
  const s0 = ov.strength[i];
  const s1 = a + s0 * (1 - a);
  ov.value[i] = (a * t + s0 * (1 - a) * ov.value[i]) / s1;
  ov.strength[i] = s1;
  ov.painted = true;
}

/**
 * One soft brush dab (hardness falloff as the pre-2026-12 subject brush:
 * full alpha inside rIn = hardness·rOut, cosine falloff to 0 at rOut).
 * sizeFrac is the brush diameter as a fraction of the FRAME width.
 */
export function stampRobustnessDab(ov, u, v, sizeFrac, hardness, target) {
  const mw = ov.width, mh = ov.height;
  const rOut = Math.max(0.5, (sizeFrac * mw) / 2);
  const rIn = rOut * Math.min(1, Math.max(0, hardness));
  const cx = u * mw, cy = v * mh;
  const x0 = Math.max(0, Math.floor(cx - rOut)), x1 = Math.min(mw - 1, Math.ceil(cx + rOut));
  const y0 = Math.max(0, Math.floor(cy - rOut)), y1 = Math.min(mh - 1, Math.ceil(cy + rOut));
  for (let y = y0; y <= y1; y++) {
    for (let x = x0; x <= x1; x++) {
      const d = Math.hypot(x + 0.5 - cx, y + 0.5 - cy);
      if (d >= rOut) continue;
      const a = d <= rIn ? 1 : 0.5 + 0.5 * Math.cos(Math.PI * (d - rIn) / Math.max(1e-9, rOut - rIn));
      paintPixel(ov, y * mw + x, a, target);
    }
  }
}

/**
 * Bilinear-sample a float plane into outW×outH. rect (normalized fractions
 * of the SOURCE plane) selects the sub-region sampled (crop merges); the
 * output covers rect exactly. Pixel centers map center-to-center.
 */
export function sampleFloatPlane(data, w, h, outW, outH, rect = null) {
  const rx0 = rect ? rect.x0 * w : 0, ry0 = rect ? rect.y0 * h : 0;
  const rw = rect ? (rect.x1 - rect.x0) * w : w, rh = rect ? (rect.y1 - rect.y0) * h : h;
  const out = new Float32Array(outW * outH);
  for (let y = 0; y < outH; y++) {
    const sy = Math.min(h - 1, Math.max(0, ry0 + ((y + 0.5) / outH) * rh - 0.5));
    const y0 = Math.floor(sy), y1 = Math.min(h - 1, y0 + 1), fy = sy - y0;
    for (let x = 0; x < outW; x++) {
      const sx = Math.min(w - 1, Math.max(0, rx0 + ((x + 0.5) / outW) * rw - 0.5));
      const x0 = Math.floor(sx), x1 = Math.min(w - 1, x0 + 1), fx = sx - x0;
      const i00 = y0 * w + x0, i10 = y0 * w + x1, i01 = y1 * w + x0, i11 = y1 * w + x1;
      out[y * outW + x] = (1 - fy) * ((1 - fx) * data[i00] + fx * data[i10])
        + fy * ((1 - fx) * data[i01] + fx * data[i11]);
    }
  }
  return out;
}

/**
 * Resample an override's strength/value planes to outW×outH (honoring
 * ov.rect). Sampling is premultiplied: the (strength·value) plane is sampled
 * and divided back by the sampled strength, so unpainted texels (value 0)
 * contribute nothing — a naive value-only bilinear would drag painted
 * values toward 0 at region edges and leave a dark halo inside include
 * strokes on white areas.
 */
export function sampleRobustness(ov, outW, outH) {
  const strength = sampleFloatPlane(ov.strength, ov.width, ov.height, outW, outH, ov.rect);
  const product = new Float32Array(ov.width * ov.height);
  for (let i = 0; i < product.length; i++) product[i] = ov.strength[i] * ov.value[i];
  const p = sampleFloatPlane(product, ov.width, ov.height, outW, outH, ov.rect);
  const value = new Float32Array(outW * outH);
  for (let i = 0; i < value.length; i++) {
    value[i] = strength[i] > 1e-9 ? clamp01(p[i] / strength[i]) : 0;
  }
  return { strength, value, width: outW, height: outH };
}

/**
 * Apply a coverage plane (alpha meaning: 0 = untouched, 1 = full paint at
 * target) to the override. coverage may be at any resolution (resampled
 * bilinearly to the override plane); binary masks work unchanged.
 */
export function applyRobustnessCoverage(ov, coverage, covW, covH, target) {
  const cov = (covW === ov.width && covH === ov.height)
    ? coverage
    : sampleFloatPlane(coverage, covW, covH, ov.width, ov.height);
  for (let i = 0; i < cov.length; i++) paintPixel(ov, i, clamp01(cov[i]), target);
}

/** Blend computed weights (Float32Array, plane dims) with an override in place. */
export function applyRobustnessToWeights(weights, ov, width, height) {
  if (!ov || !ov.painted) return weights;
  const { strength: s, value: v } = sampleRobustness(ov, width, height);
  for (let i = 0; i < weights.length; i++) {
    if (s[i] > 0) weights[i] = blendRobustnessWeight(weights[i], s[i], v[i]);
  }
  return weights;
}
