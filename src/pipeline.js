// WebGPU port of Burst Photo's spatial-domain align+merge pipeline
// (burstphoto/merge/spatial.swift + burstphoto/align/align.swift).
//
// Scope (proof of concept, uniform-exposure bursts):
//  - Bayer (2x2) and Fujifilm X-Trans (6x6) CFA mosaics — the CFA repeat-cell width
//    (frames[0].mosaic, Swift's mosaic_pattern_width) scales the pyramid base, the
//    same-color blur stride, the robustness cells and the per-position black levels;
//    X-Trans warps go through warp_texture_xtrans's kernel (warp_xtrans)
//  - pyramid tile alignment (generic tile-difference kernel, no N=25 fast path,
//    includes the correct_upsampling_error boundary fix)
//  - no hot-pixel suppression
//  - robust merge in the spatial domain (color_difference + compute_merge_weight)
//  - no bracketed-exposure handling, no frequency-domain merge (see merge_frequency.js)
//
// frames: [{ width, height, mosaic, data: Uint16Array (CFA mosaic),
//            blackLevel: number[mosaic²], whiteLevel: number }] — all frames must share
//          dimensions. options: { tileSize: 8|16|32|64, searchDistance: 32|64|128,
//          noiseReduction: 0..23 }
//
// returns { width, height, pixels: Uint16Array, timings: {...} }

import { packUniforms } from './gpu.js';
import {
  Plane, groups, prepareFrame, blurPlane, avgPool, crop, cropRectFn, sumToScalar,
} from './burst/planes.js';
import { deriveAlignmentSetup, alignmentGridGeometry } from './burst/setup.js';
import { buildPyramid, alignTextureEx, alignTexture, warpWithGrid, warpPlane } from './burst/align.js';

// Plane/stage helpers and the alignment-setup derivation now live in
// src/burst/{planes,setup}.js (REFACTOR-COMPOSABLE-MERGE.md phase 1) and are
// re-exported here so existing imports (inspect.js, tests, tools) keep working.
export { Plane, groups, WORKGROUP, prepareFrame, blurPlane, avgPool, crop, cropRectFn, sumToScalar } from './burst/planes.js';
export { deriveAlignmentSetup, alignmentGridGeometry } from './burst/setup.js';
// The pyramid search + materialized warps live in src/burst/align.js
// (phase 2), likewise re-exported for existing importers.
export { buildPyramid, alignTextureEx, warpWithGrid, warpPlane } from './burst/align.js';

export async function alignMergeSpatial(gpu, frames, options, onProgress) {
  const t0 = performance.now();
  const { device } = gpu;
  const nImages = frames.length;
  // CFA repeat-cell width: 2 (Bayer) or 6 (X-Trans). It is the pyramid base downscale
  // (Swift's mosaic_pattern_width), the same-color blur stride and the robustness-cell
  // size. Frames are accepted from decodeRaw (which sets `mosaic`) or synthesized by
  // tests (default 2).
  const mosaic = frames[0].mosaic ?? 2;

  const { width: W, height: H } = frames[0];
  const { tileSize, searchDistance, noiseReduction } = options;

  // ---- port of align_merge_spatial_domain parameter derivation -------------
  // robustness: 4 steps in noise_reduction => factor 2 in the robustness norm
  const robustnessRev = 0.5 * (36.0 - Math.round(noiseReduction));
  const robustness = 0.12 * Math.pow(1.3, robustnessRev) - 0.4529822;
  const blurKernelSize = 16; // binomial filter kernel for the merge stage

  const { downscaleFactorArray, searchDistArray, tileSizeArray, nLevels, padX, padY } =
    deriveAlignmentSetup(W, H, tileSize, searchDistance, mosaic);

  // ---- output accumulator ---------------------------------------------------
  const outPlane = new Plane(gpu.zeros('out-accumulator', W * H * 4), W, H);

  // ---- reference frame ------------------------------------------------------
  onProgress?.({ stage: 'prepare', frame: 0, total: nImages });
  const ref = frames[0]; // caller passes frames already ordered with ref first
  const refBlack4 = gpu.storageFromData('ref-black4', new Float32Array(ref.blackLevel)); // mosaic² per-position levels
  const refBlackMean = Math.max(0, ref.blackLevel.reduce((a, b) => a + b, 0) / ref.blackLevel.length);
  const refPadded = await prepareFrame(gpu, ref, padX, padY);
  const refCropped = crop(gpu, refPadded, padX, padY);

  // reference pyramid (port of build_pyramid; see note on buildPyramid below)
  const refPyramid = buildPyramid(gpu, refPadded, downscaleFactorArray, refBlackMean);

  // noise estimate: mean color difference between ref and ref_blurred
  const refBlurred = blurPlane(gpu, refCropped, blurKernelSize, mosaic);
  const noiseDiff = colorDifference(gpu, refCropped, refBlurred, mosaic);
  const noiseSd = await sumToScalar(gpu, noiseDiff) / (noiseDiff.w * noiseDiff.h);

  // ---- comparison frames ----------------------------------------------------
  // optional precomputed alignment grids (e.g. from an inspection session): entries
  // parallel to frames, {texels, w, h} or null; entry 0 (the reference) is null. The
  // texels are exactly what alignTextureEx produces, so the warp below yields
  // bit-identical results — only the pyramid search is skipped.
  const prealigned = options.prealigned ?? null;
  const tAlign = performance.now();
  const frameTimings = []; // per-frame wall-clock of the three sub-stages (GPU-drained)
  for (let f = 1; f < nImages; f++) {
    const tf0 = performance.now();
    const comp = frames[f];
    const compPadded = await prepareFrame(gpu, comp, padX, padY);
    await device.queue.onSubmittedWorkDone();
    const tPrepared = performance.now();

    let alignedPadded, preBuf = null;
    const pre = prealigned ? prealigned[f] : null;
    if (pre) {
      preBuf = gpu.storageFromData(`align-reuse-${f}`, pre.texels);
      alignedPadded = warpWithGrid(gpu, refPyramid, compPadded, new Plane(preBuf, pre.w, pre.h),
        { downscaleFactorArray, tileSizeArray });
    } else {
      alignedPadded = alignTexture(gpu, refPyramid, compPadded, {
        nLevels, downscaleFactorArray, tileSizeArray,
        compBlackMean: Math.max(0, comp.blackLevel.reduce((a, b) => a + b, 0) / comp.blackLevel.length),
      });
    }
    const aligned = crop(gpu, alignedPadded, padX, padY);
    await device.queue.onSubmittedWorkDone();
    const tAligned = performance.now();

    // robust spatial merge (port of robust_merge)
    const compBlurred = blurPlane(gpu, aligned, blurKernelSize, mosaic);
    const texDiff = colorDifference(gpu, refBlurred, compBlurred, mosaic);
    const weight = new Plane(gpu.zeros('merge-weight', texDiff.size), texDiff.w, texDiff.h);
    gpu.dispatch('compute_merge_weight',
      [{ buffer: texDiff.buf }, { buffer: weight.buf }, { buffer: packUniforms(['i32', 'i32', 'f32', 'f32'], [texDiff.w, texDiff.h, noiseSd, robustness]) }], groups(texDiff.w, texDiff.h));

    const weightUp = upsampleBilinear(gpu, weight, W, H);
    const merged = addWeighted(gpu, refCropped, aligned, weightUp);
    accumulate(gpu, outPlane, merged, nImages);

    // free per-frame intermediates
    for (const b of [compPadded.buf, alignedPadded.buf, aligned.buf,
                     compBlurred.buf, texDiff.buf, weight.buf, weightUp.buf, merged.buf]) {
      b.destroy();
    }
    if (preBuf) preBuf.destroy();

    // Wait for the GPU to actually finish frame f before starting frame f+1.
    // dispatch() only enqueues work, and a setTimeout(0) yield (~1-4 ms) is far
    // shorter than a vsync — so without this await the loop outruns both the
    // GPU and the compositor: all onProgress messages fire within a few tens
    // of ms, most updates coalesce away unpainted, and the bar freezes at an
    // early value for the entire multi-second GPU drain. Awaiting
    // onSubmittedWorkDone makes each message mean "frame f is done" and gives
    // the browser hundreds of ms of idle main thread to paint between updates.
    // Cost: the GPU idles a few ms per frame boundary — negligible here.
    await device.queue.onSubmittedWorkDone();
    const timings = {
      frame: f,
      reused: !!pre,
      prepareMs: tPrepared - tf0,       // upload + raw→linear-plane kernels, incl. GPU drain
      alignMs: tAligned - tPrepared,    // pyramid search (or grid warp on reuse) + crop
      mergeMs: performance.now() - tAligned, // blur, robust weights, accumulate
      totalMs: performance.now() - tf0,
    };
    frameTimings.push(timings);
    onProgress?.({ stage: pre ? 'warp+merge' : 'align+merge', frame: f, total: nImages, timings });
  }

  // add reference frame contribution — the last work unit, so report the
  // frame counter at its end value: caller-side frame/total progress then
  // lands on 1 instead of jumping back to the start of the stage
  onProgress?.({ stage: 'accumulate-ref', frame: nImages, total: nImages });
  accumulate(gpu, outPlane, refCropped, nImages);

  const tMerge = performance.now();

  // ---- finalize: float -> uint16 --------------------------------------------
  const whiteLevel = ref.whiteLevel > 0 ? ref.whiteLevel : 65535;
  const u16Plane = new Plane(gpu.zeros('out-u16', W * H * 4), W, H);
  gpu.dispatch('convert_to_u16',
    [{ buffer: outPlane.buf }, { buffer: refBlack4 }, { buffer: u16Plane.buf },
     { buffer: packUniforms(['i32', 'i32', 'i32', 'i32', 'i32'], [W, H, whiteLevel, 1, mosaic]) }], groups(W, H));

  const raw = await gpu.readBack(u16Plane.buf, W * H * 4);
  const u32 = new Uint32Array(raw);
  const pixels = new Uint16Array(W * H);
  for (let i = 0; i < pixels.length; i++) pixels[i] = u32[i];
  u16Plane.buf.destroy();
  outPlane.buf.destroy();

  const timings = {
    prepareMs: tAlign - t0,
    alignMergeMs: tMerge - tAlign,
    finalizeMs: performance.now() - tMerge,
    totalMs: performance.now() - t0,
    frames: frameTimings,
  };
  return { width: W, height: H, pixels, timings, noiseSd, robustness };
}

// ---------------------------------------------------------------------------
// stage helpers (plane stages live in src/burst/planes.js; buildPyramid below
// is the pyramid builder used by the alignment search in src/burst/align.js)

export function colorDifference(gpu, plane1, plane2, mosaic) {
  const outW = Math.floor(plane1.w / mosaic);
  const outH = Math.floor(plane1.h / mosaic);
  const out = new Plane(gpu.zeros('color-diff', outW * outH * 4), outW, outH);
  gpu.dispatch('color_difference',
    [{ buffer: plane1.buf }, { buffer: plane2.buf }, { buffer: out.buf },
     { buffer: packUniforms(['i32', 'i32', 'i32'], [plane1.w, outH, mosaic]) }], groups(outW, outH));
  return out;
}

function upsampleBilinear(gpu, plane, outW, outH) {
  const out = new Plane(gpu.zeros('ups-bl', outW * outH * 4), outW, outH);
  gpu.dispatch('upsample_bilinear',
    [{ buffer: plane.buf }, { buffer: out.buf },
     { buffer: packUniforms(['i32', 'i32', 'i32', 'i32', 'f32', 'f32'],
       [plane.w, plane.h, outW, outH, outW / plane.w, outH / plane.h]) }], groups(outW, outH));
  return out;
}

function addWeighted(gpu, plane1, plane2, weight) {
  const out = new Plane(gpu.zeros('add-weighted', plane1.size), plane1.w, plane1.h);
  gpu.dispatch('add_texture_weighted',
    [{ buffer: plane1.buf }, { buffer: plane2.buf }, { buffer: weight.buf }, { buffer: out.buf },
     { buffer: packUniforms(['i32', 'i32'], [plane1.w, plane1.h]) }], groups(plane1.w, plane1.h));
  return out;
}

function accumulate(gpu, outPlane, plane, nImages) {
  gpu.dispatch('accumulate',
    [{ buffer: plane.buf }, { buffer: outPlane.buf },
     { buffer: packUniforms(['i32', 'i32', 'f32'], [plane.w, plane.h, nImages]) }], groups(plane.w, plane.h));
}
