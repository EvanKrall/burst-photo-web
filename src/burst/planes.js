// GPU plane representation and the elementary plane-to-plane stages
// (prepare / blur / pool / crop / reductions) shared by every merge and the
// inspector. Extracted verbatim from pipeline.js (phase 1 of
// REFACTOR-COMPOSABLE-MERGE.md); pipeline.js re-exports these names.

import { packUniforms } from '../gpu.js';

export const WORKGROUP = 8;

export function groups(d1, d2, d3) {
  return [Math.ceil(d1 / WORKGROUP), Math.max(1, Math.ceil(d2 / WORKGROUP)), d3 || 1];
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

export function blurPlane(gpu, plane, kernelSize, mosaicPatternWidth) {
  const tmp = new Plane(gpu.zeros('blur-tmp', plane.size), plane.w, plane.h);
  const out = new Plane(gpu.zeros('blur-out', plane.size), plane.w, plane.h);
  const mkParams = (size, dir) =>
    packUniforms(['i32', 'i32', 'i32', 'i32', 'i32', 'i32'], [plane.w, plane.h, size, kernelSize, mosaicPatternWidth, dir]);
  gpu.dispatch('blur', [{ buffer: plane.buf }, { buffer: tmp.buf }, { buffer: mkParams(plane.w, 0) }], groups(plane.w, plane.h));
  gpu.dispatch('blur', [{ buffer: tmp.buf }, { buffer: out.buf }, { buffer: mkParams(plane.h, 1) }], groups(plane.w, plane.h));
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

export function crop(gpu, plane, padX, padY) {
  const outW = plane.w - 2 * padX;
  const outH = plane.h - 2 * padY;
  const out = new Plane(gpu.zeros('crop-out', outW * outH * 4), outW, outH);
  gpu.dispatch('crop',
    [{ buffer: plane.buf }, { buffer: out.buf },
     { buffer: packUniforms(['i32', 'i32', 'i32', 'i32', 'i32'], [plane.w, outW, outH, padX, padY]) }], groups(outW, outH));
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

export function upsampleBilinear(gpu, plane, outW, outH) {
  const out = new Plane(gpu.zeros('ups-bl', outW * outH * 4), outW, outH);
  gpu.dispatch('upsample_bilinear',
    [{ buffer: plane.buf }, { buffer: out.buf },
     { buffer: packUniforms(['i32', 'i32', 'i32', 'i32', 'f32', 'f32'],
       [plane.w, plane.h, outW, outH, outW / plane.w, outH / plane.h]) }], groups(outW, outH));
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
