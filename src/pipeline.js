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
  clampBlockRect, blkParams,
} from './burst/planes.js';
import { deriveAlignmentSetup, alignmentGridGeometry } from './burst/setup.js';
import { buildPyramid, alignTextureEx, alignTexture, warpWithGrid, warpPlane } from './burst/align.js';
import { colorDifference, buildSpatialRefState, computeSpatialWeight, spatialRobustnessFromNR, uploadRobustnessPlanes, applyRobustnessBlend } from './burst/trust.js';
import { roundTexels } from './mesh_warp.js';

// Plane/stage helpers and the alignment-setup derivation now live in
// src/burst/{planes,setup}.js (REFACTOR-COMPOSABLE-MERGE.md phase 1) and are
// re-exported here so existing imports (inspect.js, tests, tools) keep working.
export { Plane, groups, WORKGROUP, prepareFrame, blurPlane, avgPool, crop, cropRectFn, sumToScalar } from './burst/planes.js';
export { deriveAlignmentSetup, alignmentGridGeometry } from './burst/setup.js';
// The pyramid search + materialized warps live in src/burst/align.js
// (phase 2), likewise re-exported for existing importers.
export { buildPyramid, alignTextureEx, warpWithGrid, warpPlane } from './burst/align.js';
// colorDifference lives in src/burst/trust.js (phase 3), re-exported here.
export { colorDifference };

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

  // Memory-constrained devices (iOS Safari kills the tab when the GPU
  // process OOMs at ~600 MB of live full-frame planes): run the merge in
  // horizontal strips instead (see alignMergeSpatialStriped below).
  if (!options._stripInner && !options.blockRect && spatialStripWorthwhile(gpu, W, H, options)) {
    return alignMergeSpatialStriped(gpu, frames, options, onProgress);
  }

  // ---- port of align_merge_spatial_domain parameter derivation -------------
  const robustness = spatialRobustnessFromNR(noiseReduction);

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
  refPadded.buf.destroy(); // the pyramid holds its own pooled copies (as in the frequency/super-res pipelines) — freeing ~1 full-res plane matters on memory-tight devices
  if (options._stripInner) console.warn('[spatial] strip: reference pyramid ready');

  // noise estimate + blurred reference (spatial trust reference state)
  const spatialRef = await buildSpatialRefState(gpu, refCropped, mosaic);
  if (options._stripInner) console.warn('[spatial] strip: reference state ready');
  const { refBlurred, noiseSd } = spatialRef;

  // ---- comparison frames ----------------------------------------------------
  // optional precomputed alignment grids (e.g. from an inspection session): entries
  // parallel to frames, {texels, w, h} or null; entry 0 (the reference) is null. The
  // texels are exactly what alignTextureEx produces, so the warp below yields
  // bit-identical results — only the pyramid search is skipped.
  const prealigned = options.prealigned ?? null;
  // Optional block window (sensor px, unpadded): buffers stay full-size but
  // every compute dispatch is restricted to the rect — pixels inside are
  // bit-identical to the full merge. Used by the inspector's region update.
  const blk = clampBlockRect(options.blockRect ?? null, W, H, mosaic);
  // Warp/crop must cover a WIDER rect than the patch block: downstream blur
  // passes read aligned pixels up to 2× the blur halo outside the block
  // (pass-1 writes blk±halo reading input at blk±2·halo), and those reads
  // must find real warped values, not the zeros outside a blk-only warp.
  const blkWide = blk
    ? clampBlockRect({ x0: blk.x0 - 128, y0: blk.y0 - 128, x1: blk.x1 + 128, y1: blk.y1 + 128 }, W, H, mosaic)
    : null;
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
      preBuf = gpu.storageFromData(`align-reuse-${f}`, roundTexels(pre.texels)); // float (mesh-warped) grids round for the integer warp
      alignedPadded = warpWithGrid(gpu, refPyramid, compPadded, new Plane(preBuf, pre.w, pre.h),
        {
          downscaleFactorArray, tileSizeArray,
          block: blkWide ? { x0: blkWide.x0 + padX, y0: blkWide.y0 + padY, x1: blkWide.x1 + padX, y1: blkWide.y1 + padY } : null,
        });
    } else {
      alignedPadded = alignTexture(gpu, refPyramid, compPadded, {
        nLevels, downscaleFactorArray, tileSizeArray,
        compBlackMean: Math.max(0, comp.blackLevel.reduce((a, b) => a + b, 0) / comp.blackLevel.length),
        ncc: !!options.pyramidNcc,
      });
    }
    const aligned = crop(gpu, alignedPadded, padX, padY, blkWide);
    // compPadded/alignedPadded are dead once the warp/crop above produced the
    // cropped aligned plane — free both now instead of carrying ~2 full-res
    // planes through the weight computation (peak-memory matters on iOS,
    // where Safari kills the tab when the GPU process OOMs).
    compPadded.buf.destroy();
    alignedPadded.buf.destroy();
    if (options._stripInner) console.warn(`[spatial] strip: frame ${f} warped`);
    await device.queue.onSubmittedWorkDone();
    const tAligned = performance.now();

    // robust spatial merge (port of robust_merge): per-cell trust weight
    if (options._stripInner) console.warn(`[spatial] strip: frame ${f} computing weights`);
    const { weight } = computeSpatialWeight(gpu, spatialRef, aligned, noiseReduction, blk);
    if (options._stripInner) console.warn(`[spatial] strip: frame ${f} weights ready`);

    // user-painted robustness override: blend the computed weights toward
    // the painted values over the same cell window the weight was computed
    // in (incl. the +1-cell halo, mirroring computeSpatialWeight's winB)
    const robustUp = uploadRobustnessPlanes(gpu, options.robustnessOverrides?.[f] ?? null, weight.w, weight.h, `robust-${f}`);
    if (robustUp) {
      let cellWin = null;
      if (blk) {
        const winB = { x0: blk.x0, y0: blk.y0, x1: Math.min(W, blk.x1 + mosaic), y1: Math.min(H, blk.y1 + mosaic) };
        cellWin = {
          x0: Math.floor(winB.x0 / mosaic), y0: Math.floor(winB.y0 / mosaic),
          x1: Math.ceil(winB.x1 / mosaic), y1: Math.ceil(winB.y1 / mosaic),
        };
      }
      applyRobustnessBlend(gpu, weight, robustUp, cellWin);
      robustUp.destroy();
    }

    const weightUp = upsampleBilinear(gpu, weight, W, H, blk);
    const merged = addWeighted(gpu, refCropped, aligned, weightUp, blk);
    accumulate(gpu, outPlane, merged, nImages, blk);

    // free per-frame intermediates (compPadded/alignedPadded already freed above)
    for (const b of [aligned.buf,
                     weight.buf, weightUp.buf, merged.buf]) {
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
  accumulate(gpu, outPlane, refCropped, nImages, blk);

  const tMerge = performance.now();

  // ---- finalize: float -> uint16 --------------------------------------------
  const whiteLevel = ref.whiteLevel > 0 ? ref.whiteLevel : 65535;
  const u16Plane = new Plane(gpu.zeros('out-u16', W * H * 4), W, H);
  const convBlk = blk ?? { x0: 0, y0: 0, x1: W, y1: H };
  gpu.dispatch('convert_to_u16',
    [{ buffer: outPlane.buf }, { buffer: refBlack4 }, { buffer: u16Plane.buf },
     { buffer: packUniforms(['i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'i32'],
       [W, H, whiteLevel, 1, mosaic, ...blkParams(convBlk, W, H)]) }],
    groups(convBlk.x1 - convBlk.x0, convBlk.y1 - convBlk.y0));

  const pixels = new Uint16Array(W * H);
  if (blk) {
    const rect = await gpu.readBackRect(u16Plane.buf, {
      srcW: W, srcX: blk.x0, srcY: blk.y0, w: blk.x1 - blk.x0, h: blk.y1 - blk.y0, elemBytes: 4,
    });
    const u32 = new Uint32Array(rect);
    const bw = blk.x1 - blk.x0;
    for (let y = 0; y < blk.y1 - blk.y0; y++) {
      pixels.set(u32.subarray(y * bw, (y + 1) * bw), (blk.y0 + y) * W + blk.x0);
    }
  } else {
    const raw = await gpu.readBack(u16Plane.buf, W * H * 4);
    const u32 = new Uint32Array(raw);
    for (let i = 0; i < pixels.length; i++) pixels[i] = u32[i];
  }
  u16Plane.buf.destroy();
  outPlane.buf.destroy();
  // free the retained reference state (previously leaked until GC — matters
  // when strips run back-to-back on memory-tight devices)
  refBlack4.destroy();
  refCropped.buf.destroy();
  refBlurred.buf.destroy();
  for (const level of refPyramid) level.buf.destroy();

  const timings = {
    prepareMs: tAlign - t0,
    alignMergeMs: tMerge - tAlign,
    finalizeMs: performance.now() - tMerge,
    totalMs: performance.now() - t0,
    frames: frameTimings,
  };
  return { width: W, height: H, pixels, timings, noiseSd, robustness };
}

/** Whether this device/frame should use strip processing: iOS-class
 *  devices (small adapter buffers / touch Macs) with large frames, where
 *  the full-frame live set (~8 planes) exceeds the tab's GPU budget.
 *  `options.stripMode` forces on/off (tests). */
function spatialStripWorthwhile(gpu, W, H, options) {
  if (options.stripMode === false) return false;
  const core = options._stripCore ?? 512;
  if (options.stripMode !== true) {
    if (W * H < 4_000_000 || H <= core) return false;
    const ua = typeof navigator !== 'undefined' ? navigator.userAgent : '';
    const iosLike = /iPhone|iPad|iPod/.test(ua)
      || (ua.includes('Macintosh') && (navigator.maxTouchPoints ?? 0) > 1);
    const maxBuf = gpu?.device?.limits?.maxBufferSize ?? Infinity;
    if (!iosLike && maxBuf > 1100 * 1024 * 1024) return false;
  }
  return true;
}

/** Strip-wise spatial merge: slice each frame into horizontal bands with
 *  a halo, run the ordinary pipeline per band (alignment recomputed on
 *  the band — interior tiles see identical context within the halo), and
 *  composite the core rows. Peak GPU memory scales with band height
 *  instead of frame height. Prealigned inspector grids and painted
 *  robustness overrides are dropped on this path (they are full-frame
 *  indexed); the scalar noise estimate is the core-row-weighted mean of
 *  the per-strip estimates. */
async function alignMergeSpatialStriped(gpu, frames, options, onProgress) {
  const mosaic = frames[0].mosaic ?? 2;
  const { width: W, height: H } = frames[0];
  const roundTo = (v, m) => Math.max(m, Math.round(v / m) * m);
  const CORE = roundTo(options._stripCore ?? 512, mosaic);
  const HALO = roundTo(options._stripHalo ?? 256, mosaic);
  if (options.prealigned || options.robustnessOverrides?.some(Boolean)) {
    console.warn('[spatial] strip mode (memory-constrained device): alignment recomputed per strip; inspector grids and painted robustness overrides are not reused');
  }
  const pixels = new Uint16Array(W * H);
  const timings = { prepareMs: 0, alignMergeMs: 0, finalizeMs: 0, totalMs: 0, frames: [] };
  let noiseSdWeighted = 0;
  let robustness = null;
  const t0 = performance.now();
  for (let y0 = 0; y0 < H; y0 += CORE) {
    const coreH = Math.min(CORE, H - y0);
    const srcY0 = Math.max(0, y0 - HALO);
    const srcY1 = Math.min(H, y0 + coreH + HALO);
    const stripFrames = frames.map((f) => ({
      ...f,
      height: srcY1 - srcY0,
      data: f.data.slice(srcY0 * W, srcY1 * W),
    }));
    // breadcrumb (mirrored into the persisted log by main.js): if the tab
    // dies mid-strip, the last line names the strip that was running
    console.warn(`[spatial] strip rows ${srcY0}..${srcY1} (core ${y0}..${y0 + coreH} of ${H})`);
    const res = await alignMergeSpatial(gpu, stripFrames, {
      ...options,
      _stripInner: true,
      prealigned: null,
      blockRect: null,
      robustnessOverrides: null,
    }, undefined);
    const row0 = y0 - srcY0;
    for (let y = 0; y < coreH; y++) {
      pixels.set(res.pixels.subarray((row0 + y) * W, (row0 + y + 1) * W), (y0 + y) * W);
    }
    noiseSdWeighted += (res.noiseSd ?? 0) * coreH;
    robustness ??= res.robustness;
    timings.prepareMs += res.timings.prepareMs;
    timings.alignMergeMs += res.timings.alignMergeMs;
    timings.finalizeMs += res.timings.finalizeMs;
    timings.frames.push(...res.timings.frames);
    onProgress?.({ stage: 'align+merge', frame: Math.floor(y0 / CORE) + 1, total: Math.ceil(H / CORE) });
    // let the GPU drain so destroyed strip buffers are reclaimed before the
    // next strip allocates
    await gpu.device.queue.onSubmittedWorkDone();
  }
  timings.totalMs = performance.now() - t0;
  return { width: W, height: H, pixels, timings, noiseSd: noiseSdWeighted / H, robustness };
}

/** Streaming spatial merge for memory-constrained devices: frames are
 *  decoded one at a time via `loadFrame(slot)` (slot 0 = reference,
 *  retained by the caller of this function only for the reference),
 *  processed strip-by-strip, and dropped. JS heap stays O(1 frame)
 *  instead of O(burst); GPU peak stays strip-bounded. Per-strip
 *  accumulators (totaling one full-frame plane) are retained across
 *  frames; the reference pyramid/blurred state is rebuilt per strip
 *  from the retained reference frame and freed immediately — cheaper
 *  than retaining it. `metas` are the ordered frame records (slot 0 =
 *  reference) and need only dims/black/white/mosaic, not pixel data. */
export async function alignMergeSpatialStreaming(gpu, metas, loadFrame, options, onProgress) {
  const mosaic = metas[0].mosaic ?? 2;
  const W = metas[0].width, H = metas[0].height;
  const nImages = metas.length;
  const { tileSize, searchDistance, noiseReduction } = options;
  const robustness = spatialRobustnessFromNR(noiseReduction);
  const roundTo = (v, m) => Math.max(m, Math.round(v / m) * m);
  const CORE = roundTo(options._stripCore ?? 512, mosaic);
  const HALO = roundTo(options._stripHalo ?? 256, mosaic);
  const refBlack = metas[0].blackLevel;
  const refBlackMean = Math.max(0, refBlack.reduce((a, b) => a + b, 0) / refBlack.length);
  const refBlack4 = gpu.storageFromData('stream-ref-black4', new Float32Array(refBlack));
  const whiteLevel = metas[0].whiteLevel > 0 ? metas[0].whiteLevel : 65535;

  const strips = [];
  for (let y0 = 0; y0 < H; y0 += CORE) {
    const coreH = Math.min(CORE, H - y0);
    const srcY0 = Math.max(0, y0 - HALO);
    const srcY1 = Math.min(H, y0 + coreH + HALO);
    const stripH = srcY1 - srcY0;
    strips.push({
      y0, coreH, srcY0, srcY1, stripH,
      setup: deriveAlignmentSetup(W, stripH, tileSize, searchDistance, mosaic),
      out: new Plane(gpu.zeros('stream-out', W * stripH * 4), W, stripH),
    });
  }
  const sliceFrame = (f, s) => ({
    ...f, height: s.stripH, data: f.data.slice(s.srcY0 * W, s.srcY1 * W),
  });
  const pixels = new Uint16Array(W * H);
  const timings = { prepareMs: 0, alignMergeMs: 0, alignMs: 0, finalizeMs: 0, totalMs: 0, frames: [] };
  let noiseSdWeighted = 0;
  const t0 = performance.now();
  let refFrame = null;

  for (let slot = 0; slot < nImages; slot++) {
    const tf0 = performance.now();
    const frame = await loadFrame(slot);
    if (slot === 0) refFrame = frame;
    const compBlackMean = Math.max(0, frame.blackLevel.reduce((a, b) => a + b, 0) / frame.blackLevel.length);
    for (const strip of strips) {
      const { setup, out } = strip;
      const { downscaleFactorArray, searchDistArray, tileSizeArray, nLevels, padX, padY } = setup;
      if (slot === 0) {
        console.warn(`[spatial-stream] strip rows ${strip.srcY0}..${strip.srcY1} (core ${strip.y0}..${strip.y0 + strip.coreH} of ${H})`);
      }
      // reference state for this strip (rebuilt per frame, freed after)
      const refPadded = await prepareFrame(gpu, sliceFrame(refFrame, strip), padX, padY);
      const refCropped = crop(gpu, refPadded, padX, padY);
      const spatialRef = await buildSpatialRefState(gpu, refCropped, mosaic);
      if (slot === 0) {
        noiseSdWeighted += (spatialRef.noiseSd ?? 0) * strip.coreH;
        accumulate(gpu, out, refCropped, nImages);
      } else {
        const refPyramid = buildPyramid(gpu, refPadded, downscaleFactorArray, refBlackMean);
        refPadded.buf.destroy();
        let band = sliceFrame(frame, strip);
        const compPadded = await prepareFrame(gpu, band, padX, padY);
        band = null;
        const alignedPadded = alignTexture(gpu, refPyramid, compPadded, {
          nLevels, downscaleFactorArray, tileSizeArray, compBlackMean,
        });
        compPadded.buf.destroy();
        const aligned = crop(gpu, alignedPadded, padX, padY);
        alignedPadded.buf.destroy();
        const { weight } = computeSpatialWeight(gpu, spatialRef, aligned, noiseReduction, null);
        const weightUp = upsampleBilinear(gpu, weight, W, strip.stripH, null);
        const merged = addWeighted(gpu, refCropped, aligned, weightUp, null);
        accumulate(gpu, out, merged, nImages, null);
        for (const b of [aligned.buf, weight.buf, weightUp.buf, merged.buf]) b.destroy();
        for (const level of refPyramid) level.buf.destroy();
      }
      if (slot === 0) refPadded.buf.destroy();
      refCropped.buf.destroy();
      spatialRef.refBlurred.buf.destroy();
      await gpu.device.queue.onSubmittedWorkDone();
    }
    const frameMs = performance.now() - tf0;
    timings.frames.push({ frame: slot, totalMs: frameMs });
    timings.alignMergeMs += frameMs;
    onProgress?.({ stage: 'align+merge', frame: slot + 1, total: nImages });
  }

  // finalize strips: convert + read back core rows
  const tFin = performance.now();
  for (const strip of strips) {
    const u16Plane = new Plane(gpu.zeros('stream-u16', W * strip.stripH * 4), W, strip.stripH);
    gpu.dispatch('convert_to_u16',
      [{ buffer: strip.out.buf }, { buffer: refBlack4 }, { buffer: u16Plane.buf },
       { buffer: packUniforms(['i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'i32'],
         [W, strip.stripH, whiteLevel, 1, mosaic, ...blkParams(null, W, strip.stripH)]) }],
      groups(W, strip.stripH));
    const raw = await gpu.readBack(u16Plane.buf, W * strip.stripH * 4);
    const u32 = new Uint32Array(raw);
    const row0 = strip.y0 - strip.srcY0;
    for (let y = 0; y < strip.coreH; y++) {
      pixels.set(u32.subarray((row0 + y) * W, (row0 + y + 1) * W), (strip.y0 + y) * W);
    }
    u16Plane.buf.destroy();
    strip.out.buf.destroy();
  }
  refBlack4.destroy();
  refFrame = null;
  timings.prepareMs = timings.alignMergeMs;
  timings.alignMs = timings.alignMergeMs;
  timings.finalizeMs = performance.now() - tFin;
  timings.totalMs = performance.now() - t0;
  return { width: W, height: H, pixels, timings, noiseSd: noiseSdWeighted / H, robustness };
}

// ---------------------------------------------------------------------------
// stage helpers (plane stages live in src/burst/planes.js; buildPyramid below
// is the pyramid builder used by the alignment search in src/burst/align.js)

function upsampleBilinear(gpu, plane, outW, outH, win = null) {
  const out = new Plane(gpu.zeros('ups-bl', outW * outH * 4), outW, outH);
  const w = win ?? { x0: 0, y0: 0, x1: outW, y1: outH };
  gpu.dispatch('upsample_bilinear',
    [{ buffer: plane.buf }, { buffer: out.buf },
     { buffer: packUniforms(['i32', 'i32', 'i32', 'i32', 'f32', 'f32', 'i32', 'i32', 'i32', 'i32'],
       [plane.w, plane.h, outW, outH, outW / plane.w, outH / plane.h, ...blkParams(w, outW, outH)]) }],
    groups(w.x1 - w.x0, w.y1 - w.y0));
  return out;
}

function addWeighted(gpu, plane1, plane2, weight, win = null) {
  const out = new Plane(gpu.zeros('add-weighted', plane1.size), plane1.w, plane1.h);
  const w = win ?? { x0: 0, y0: 0, x1: plane1.w, y1: plane1.h };
  gpu.dispatch('add_texture_weighted',
    [{ buffer: plane1.buf }, { buffer: plane2.buf }, { buffer: weight.buf }, { buffer: out.buf },
     { buffer: packUniforms(['i32', 'i32', 'i32', 'i32', 'i32', 'i32'],
       [plane1.w, plane1.h, ...blkParams(w, plane1.w, plane1.h)]) }], groups(w.x1 - w.x0, w.y1 - w.y0));
  return out;
}

function accumulate(gpu, outPlane, plane, nImages, win = null) {
  const w = win ?? { x0: 0, y0: 0, x1: plane.w, y1: plane.h };
  gpu.dispatch('accumulate',
    [{ buffer: plane.buf }, { buffer: outPlane.buf },
     { buffer: packUniforms(['i32', 'i32', 'f32', 'i32', 'i32', 'i32', 'i32'],
       [plane.w, plane.h, nImages, ...blkParams(w, plane.w, plane.h)]) }], groups(w.x1 - w.x0, w.y1 - w.y0));
}
