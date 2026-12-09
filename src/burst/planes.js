// GPU plane representation and the elementary plane-to-plane stages
// (prepare / blur / pool / crop / reductions) shared by every merge and the
// inspector. Extracted verbatim from pipeline.js (phase 1 of
// REFACTOR-COMPOSABLE-MERGE.md); pipeline.js re-exports these names.

import { packUniforms } from '../gpu.js';

export const WORKGROUP = 8;

export function groups(d1, d2, d3) {
  return [Math.ceil(d1 / WORKGROUP), Math.max(1, Math.ceil(d2 / WORKGROUP)), d3 || 1];
}

/**
 * Normalize a block-window rect ({x0,y0,x1,y1} in the caller's texel coords)
 * to the W×H plane: clamped to the plane and snapped OUTWARD to a multiple
 * of `align` (CFA-cell parity for kernels that read texel phase). Returns
 * null for missing/degenerate/full-frame rects (callers treat null as the
 * full frame, i.e. today's dispatch exactly).
 */
export function clampBlockRect(win, W, H, align = 1) {
  if (!win) return null;
  const a = Math.max(1, Math.round(align));
  const x0 = Math.max(0, Math.floor(win.x0 / a) * a);
  const y0 = Math.max(0, Math.floor(win.y0 / a) * a);
  const x1 = Math.min(W, Math.ceil(win.x1 / a) * a);
  const y1 = Math.min(H, Math.ceil(win.y1 / a) * a);
  if (!(x1 > x0 && y1 > y0)) return null;
  if (x0 <= 0 && y0 <= 0 && x1 >= W && y1 >= H) return null; // full frame
  return { x0, y0, x1, y1 };
}

/** [blk_x0, blk_y0, blk_x1, blk_y1] pack values for a window (or the full plane). */
export function blkParams(win, W, H) {
  return win ? [win.x0, win.y0, win.x1, win.y1] : [0, 0, W, H];
}

// Bytes per texel for the buffer formats the pipelines use. `size` below
// keeps its historical meaning (f32 plane bytes) for compatibility with the
// many call sites that read `plane.size`; new code should prefer `bytes`.
const FORMAT_BYTES = {
  f32: 4, vec2f: 8, vec2i: 8, vec4f: 16, u16x2: 4, u32x3: 12,
};

// Layer of the pyramid / intermediate plane: {buf, w, h, format}
export class Plane {
  constructor(buf, w, h, format = 'f32') {
    this.buf = buf;
    this.w = w;
    this.h = h;
    this.format = format;
  }
  // Historical f32 byte size (w·h·4) — most planes are f32.
  get size() {
    return this.w * this.h * 4;
  }
  // True byte count implied by the declared format.
  get bytes() {
    return this.w * this.h * (FORMAT_BYTES[this.format] ?? 4);
  }
  destroy() {
    this.buf.destroy();
  }
}

export async function prepareFrame(gpu, frame, padX, padY) {
  // prepare_bayer is a plain black-level-neutral copy + zero-pad — identical to Swift's
  // prepare_texture_bayer/_xtrans for uniform exposure without hot-pixel suppression,
  // so it is CFA-agnostic (the kernel name is historical)
  const { width: W, height: H } = frame;
  // pack two 16-bit samples per u32 (zero-copy view over the Uint16Array)
  const packed = new Uint32Array(frame.data.buffer, frame.data.byteOffset, Math.floor((W * H) / 2));
  const rawBuf = gpu.storageFromData('raw-in', packed);
  const out = new Plane(gpu.zeros(`prepared-${frame.name ?? ''}`, (W + 2 * padX) * (H + 2 * padY) * 4), W + 2 * padX, H + 2 * padY);
  gpu.dispatch('prepare_bayer',
    [{ buffer: rawBuf }, { buffer: out.buf },
     { buffer: packUniforms(['i32', 'i32', 'i32', 'i32'], [W, H, padX, padY]) }], groups(W, H));
  // rawBuf: queue.writeBuffer already ran; destroy after the work is enqueued is fine,
  // but keep it alive until submit — dispatch submits synchronously, so destroy now.
  rawBuf.destroy();
  return out;
}

// Truncated binomial radius per kernel size (mirrors the kernel's table):
// taps beyond ±radius contribute <0.25% and are skipped by the kernel itself.
const BLUR_TRUNC = { 1: 1, 2: 1, 3: 1, 4: 1, 5: 4, 6: 5, 7: 5, 8: 6, 16: 8 };

export function blurPlane(gpu, plane, kernelSize, mosaicPatternWidth, win = null) {
  const tmp = new Plane(gpu.zeros('blur-tmp', plane.size), plane.w, plane.h);
  const out = new Plane(gpu.zeros('blur-out', plane.size), plane.w, plane.h);
  const mkParams = (size, dir, w) =>
    packUniforms(['i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'i32'],
      [plane.w, plane.h, size, kernelSize, mosaicPatternWidth, dir, ...blkParams(w, plane.w, plane.h)]);
  if (!win) {
    gpu.dispatch('blur', [{ buffer: plane.buf }, { buffer: tmp.buf }, { buffer: mkParams(plane.w, 0, null) }], groups(plane.w, plane.h));
    gpu.dispatch('blur', [{ buffer: tmp.buf }, { buffer: out.buf }, { buffer: mkParams(plane.h, 1, null) }], groups(plane.w, plane.h));
  } else {
    // Pass 1 (horizontal) must write the window expanded by the tap halo in
    // both axes (pass 2 reads tmp rows above/below the window); pass 2
    // writes exactly the window, reading the full tmp buffer.
    const halo = (BLUR_TRUNC[kernelSize] ?? kernelSize) * mosaicPatternWidth;
    const wide = {
      x0: Math.max(0, win.x0 - halo), y0: Math.max(0, win.y0 - halo),
      x1: Math.min(plane.w, win.x1 + halo), y1: Math.min(plane.h, win.y1 + halo),
    };
    gpu.dispatch('blur', [{ buffer: plane.buf }, { buffer: tmp.buf }, { buffer: mkParams(plane.w, 0, wide) }],
      groups(wide.x1 - wide.x0, wide.y1 - wide.y0));
    gpu.dispatch('blur', [{ buffer: tmp.buf }, { buffer: out.buf }, { buffer: mkParams(plane.h, 1, win) }],
      groups(win.x1 - win.x0, win.y1 - win.y0));
  }
  tmp.buf.destroy();
  return out;
}

export function avgPool(gpu, plane, scale, blackLevel) {
  const outW = Math.floor(plane.w / scale);
  const outH = Math.floor(plane.h / scale);
  const out = new Plane(gpu.zeros('pool-out', outW * outH * 4), outW, outH);
  gpu.dispatch('avg_pool',
    [{ buffer: plane.buf }, { buffer: out.buf },
     { buffer: packUniforms(['i32', 'i32', 'i32', 'i32', 'f32'], [plane.w, outW, outH, scale, blackLevel]) }], groups(outW, outH));
  return out;
}

export function crop(gpu, plane, padX, padY, win = null) {
  const outW = plane.w - 2 * padX;
  const outH = plane.h - 2 * padY;
  const out = new Plane(gpu.zeros('crop-out', outW * outH * 4), outW, outH);
  const w = win ?? { x0: 0, y0: 0, x1: outW, y1: outH };
  gpu.dispatch('crop',
    [{ buffer: plane.buf }, { buffer: out.buf },
     { buffer: packUniforms(['i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'i32'],
       [plane.w, outW, outH, padX, padY, ...blkParams(w, outW, outH)]) }], groups(w.x1 - w.x0, w.y1 - w.y0));
  return out;
}

// Asymmetric crop (out_w × out_h at offset (x0, y0)) — used by the frequency-domain
// merge for the per-iteration canvas crop and the mismatch-mean tile rectangle.
export function cropRectFn(gpu, plane, outW, outH, x0, y0) {
  const out = new Plane(gpu.zeros('crop-rect', outW * outH * 4), outW, outH);
  gpu.dispatch('crop_rect',
    [{ buffer: plane.buf }, { buffer: out.buf },
     { buffer: packUniforms(['i32', 'i32', 'i32', 'i32', 'i32'], [plane.w, outW, outH, x0, y0]) }], groups(outW, outH));
  return out;
}

export function upsampleBilinear(gpu, plane, outW, outH, win = null) {
  const out = new Plane(gpu.zeros('ups-bl', outW * outH * 4), outW, outH);
  const w = win ?? { x0: 0, y0: 0, x1: outW, y1: outH };
  gpu.dispatch('upsample_bilinear',
    [{ buffer: plane.buf }, { buffer: out.buf },
     { buffer: packUniforms(['i32', 'i32', 'i32', 'i32', 'f32', 'f32', 'i32', 'i32', 'i32', 'i32'],
       [plane.w, plane.h, outW, outH, outW / plane.w, outH / plane.h, ...blkParams(w, outW, outH)]) }],
    groups(w.x1 - w.x0, w.y1 - w.y0));
  return out;
}

export async function sumToScalar(gpu, plane) {
  const n = plane.w * plane.h;
  const nPartials = Math.max(1, Math.ceil(n / 8192));
  const partials = new Plane(gpu.zeros('sum-partials', nPartials * 4), nPartials, 1);
  gpu.dispatch('sum_partials',
    [{ buffer: plane.buf }, { buffer: partials.buf }, { buffer: packUniforms(['u32'], [n]) }], [nPartials, 1, 1]);
  const scalar = new Plane(gpu.zeros('sum-final', 16), 1, 1);
  gpu.dispatch('sum_final',
    [{ buffer: partials.buf }, { buffer: scalar.buf }, { buffer: packUniforms(['u32'], [nPartials]) }], [1, 1, 1]);
  partials.buf.destroy();
  const data = await gpu.readBack(scalar.buf, 4);
  scalar.buf.destroy();
  return new Float32Array(data)[0];
}
