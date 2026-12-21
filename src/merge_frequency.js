// WebGPU port of Burst Photo's frequency-domain align+merge pipeline
// (burstphoto/merge/frequency.swift + burstphoto/merge/frequency.metal) — the app's
// "Higher quality" merging algorithm.
//
// CFA support: Bayer (2x2) AND Fujifilm X-Trans (6x6). The Swift original rejects
// non-Bayer mosaics here (denoise.swift: "Currently only supports Bayer raw files");
// this port generalizes the mosaic→RGBA packing instead, which the pipeline tolerates
// because every geometry stage is translation-only: the alignment warp shifts samples
// by multiples of the mosaic width (which is even, so x%2 — the 2×2 packing phase — is
// preserved), and convert_to_rgba / convert_to_bayer just group
// and ungroup canvas 2x2 neighborhoods without looking at colors. The X-Trans channels
// therefore carry a FIXED mix of colors each (1/9 R+B positions per 2x2 cell on a
// period-3 lattice) instead of one color per channel. Consequences, measured on
// synthetic bursts (see test/smoke.browser.mjs):
//  - identical-frame merges stay exact and shifted frames still track (the CFA
//    structure is part of the signal in both ref and comp, so Wiener shrinkage treats
//    it as signal);
//  - the per-tile RMS sees the inter-color variance of the mixed channels, so noise
//    estimates are higher than on Bayer and flat-area denoising is correspondingly
//    weaker — the noiseReduction slider reads slightly "softer" on X-Trans.
// (Swift's frequency path would refuse these files outright.)
//
// Deviations from the Swift original (documented where they occur):
//  - Uniform-exposure bursts only: exposure_corr1/corr2 are 1, the highlights-norm
//    kernel is dropped (it writes 1.0 for uniform exposure), and the mismatch
//    kernel's exposure_factor is 1.
//  - The alignment runs ONCE per comparison frame on the shared alignment padding
//    (deriveAlignmentSetup — identical to the spatial pipeline and the inspection
//    session), instead of four times on per-iteration asymmetric padding. The 8-px
//    tile_size_merge shifts of the four iterations are realized by re-PLACING the
//    prepared/aligned frames into per-iteration merge canvases (place_f32, zero-filled)
//    — the same coordinates Swift's prepare_texture produces, but the alignment grids
//    stay identical to the inspection session's, so retained grids can be reused
//    bit-identically (and the pyramid search runs 1× instead of 4×).
//  - tile_size_merge is pinned to 8 (the Swift value), so only the FFT path exists.
//
// Buffer layout convention: f32 planes use Plane.size for their byte length; vec4
// planes are allocated with explicit w*h*16 byte counts (Plane.size is f32-only).
//
// frames: [{ width, height, mosaic, data: Uint16Array (CFA mosaic),
//            blackLevel: number[mosaic²], whiteLevel: number }] — all frames must share
//          dimensions, reference first.
// options: { tileSize: 8|16|32|64, searchDistance: 32|64|128, noiseReduction: 0..23,
//            prealigned?: [{texels, w, h}|null], frameLoader?: (slot) => Promise<frame> } —
//            prealigned grids from an inspection session (entry 0 = the reference =
//            null), as in alignMergeSpatial. With `frameLoader` (and no prealigned
//            grids) the merge runs strip-by-strip (alignMergeFrequencyDomainStriped):
//            frames are decoded per band and sliced, the ordinary pipeline runs on
//            each band, and core rows are composited — peak GPU memory scales with
//            band height instead of the full-frame FT/RGBA planes. Trade-offs (as in
//            the SR striped path): alignment recomputes per band, the mismatch
//            normalization is per-band, inspector grids and painted robustness
//            overrides are not reused; the merge-tile phase is kept global (see
//            _freqGlobal in the striped entry) so band seams don't shift the tiling.
//
// returns { width, height, pixels: Uint16Array, timings: {...} }

import { packUniforms } from './gpu.js';
import {
  Plane, groups, prepareFrame, cropRectFn, alignTextureEx, warpPlane, buildPyramid,
  alignmentGridGeometry, deriveAlignmentSetup,
} from './pipeline.js';
import { TILE_MERGE, ITERATION_SHIFTS, deriveFrequencySetup } from './burst/setup.js';
import { roundTexels } from './mesh_warp.js';
import {
  placeF32, convertToRGBA, calculateRms, calculateAbsDiff, calculateMismatch, normalizeMismatch,
  computeFrequencyMismatch, uploadRobustnessPlanes, applyRobustnessMismatch,
} from './burst/trust.js';

// TILE_MERGE / deriveFrequencySetup live in src/burst/setup.js (phase 1) and
// are re-exported for existing importers (inspect.js, tests).
export { TILE_MERGE, ITERATION_SHIFTS, deriveFrequencySetup };
// The mismatch-chain wrappers live in src/burst/trust.js (phase 3) and are
// re-exported for existing importers (inspect.js, tests).
export { placeF32, convertToRGBA, calculateRms, calculateAbsDiff, calculateMismatch, normalizeMismatch };

// Robustness parameter derivation, port of the uniform-exposure path of
// align_merge_frequency_domain (exposure_corr1 == exposure_corr2 == 1).
export function frequencyMergeParams(noiseReduction) {
  // two steps in noise_reduction → factor 2 in the robustness norm (uniform-exposure constant 26.5)
  const robustnessRev = 0.5 * (26.5 - Math.round(noiseReduction));
  const robustnessNorm = Math.pow(2.0, -robustnessRev + 7.5);
  // read noise grows ~3× per iso level (1.6 power) → more smoothing in the shadows
  const readNoise = Math.pow(Math.pow(2.0, -robustnessRev + 10.0), 1.6);
  // stronger denoising where alignment is good (daylight 1 … extreme low-light 25 in
  // the Google paper — a continuous curve derived from the robustness value here)
  const maxMotionNorm = Math.max(1.0, Math.pow(1.3, 11.0 - robustnessRev));
  return { robustnessRev, robustnessNorm, readNoise, maxMotionNorm };
}

// ---- thin GPU-stage wrappers around the WGSL kernels -----------------------
// (the mismatch-chain wrappers are also used by the alignment inspector's
// Robustness view — src/inspect.js — so they are exported)

export function convertToBayer(gpu, rgbaPlane) {
  const outW = rgbaPlane.w * 2, outH = rgbaPlane.h * 2;
  const out = new Plane(gpu.zeros('bayer', outW * outH * 4), outW, outH);
  gpu.dispatch('convert_to_bayer',
    [{ buffer: rgbaPlane.buf }, { buffer: out.buf },
     { buffer: packUniforms(['i32'], [outW]) }],
    groups(outW / 2, outH / 2));
  return out;
}

function forwardFft(gpu, rgbaPlane, nTiles) {
  const ftW = rgbaPlane.w * 2; // interleaved Re/Im complex pairs
  const out = new Plane(gpu.zeros('ft', ftW * rgbaPlane.h * 16), ftW, rgbaPlane.h); // vec4
  gpu.dispatch('forward_fft',
    [{ buffer: rgbaPlane.buf }, { buffer: out.buf },
     { buffer: packUniforms(['i32', 'i32', 'i32', 'i32', 'f32'], [rgbaPlane.w, ftW, nTiles.x, nTiles.y, 0]) }],
    groups(nTiles.x, nTiles.y));
  return out;
}

function backwardFft(gpu, ftPlane, rgbaW, nTiles, nTextures) {
  const out = new Plane(gpu.zeros('bft', rgbaW * ftPlane.h * 16), rgbaW, ftPlane.h); // vec4
  gpu.dispatch('backward_fft',
    [{ buffer: ftPlane.buf }, { buffer: out.buf },
     { buffer: packUniforms(['i32', 'i32', 'i32', 'i32', 'f32'],
       [rgbaW, ftPlane.w, nTiles.x, nTiles.y, nTextures * TILE_MERGE * TILE_MERGE]) }],
    groups(nTiles.x, nTiles.y));
  return out;
}

function mergeFrequencyDomain(gpu, refFT, compFT, outFT, rms, mismatch, params, nTiles) {
  gpu.dispatch('merge_frequency_domain',
    [{ buffer: refFT.buf }, { buffer: compFT.buf }, { buffer: outFT.buf },
     { buffer: rms.buf }, { buffer: mismatch.buf },
     { buffer: packUniforms(['i32', 'i32', 'i32', 'f32', 'f32', 'f32'],
       [refFT.w, nTiles.x, nTiles.y, params.robustnessNorm, params.readNoise, params.maxMotionNorm]) }],
    groups(nTiles.x, nTiles.y));
}

function deconvolute(gpu, finalFT, totalMismatch, nTiles) {
  gpu.dispatch('deconvolute_frequency_domain',
    [{ buffer: finalFT.buf }, { buffer: totalMismatch.buf },
     { buffer: packUniforms(['i32', 'i32', 'i32', 'f32', 'f32', 'f32'],
       [finalFT.w, nTiles.x, nTiles.y, 0, 0, 0]) }], // only dims are read
    groups(nTiles.x, nTiles.y));
}

function reduceArtifactsTileBorder(gpu, outRGBA, refRGBA, blackLevel, nTiles, channelBlacks = null) {
  // channelBlacks: per-packed-channel black levels for non-Bayer mosaics (see below);
  // Bayer keeps the plane-anchored image-origin levels, exactly as before.
  const bl = channelBlacks ?? blackLevel;
  gpu.dispatch('reduce_artifacts_tile_border',
    [{ buffer: outRGBA.buf }, { buffer: refRGBA.buf },
     { buffer: packUniforms(['i32', 'i32', 'i32', 'f32', 'f32', 'f32', 'f32'],
       [outRGBA.w, nTiles.x, nTiles.y, bl[0], bl[1], bl[2], bl[3]]) }],
    groups(nTiles.x, nTiles.y));
}

// Per-packed-channel black levels for a non-Bayer mosaic: the merge canvas is the image
// translated by (2·padX − ox′, 2·padY − oy′) (ox′ = padMerge + iteration shift), so
// packed channel c (= canvas (2i + c%2, 2j + ⌊c/2⌋)) lands on CFA position
// ((2·padX − ox′ + c%2) mod mosaic, (2·padY − oy′ + ⌊c/2⌋) mod mosaic) of the image —
// look the per-position black levels up there. (`ox`, `oy` are the canvas placement
// offsets the merge passes: padMerge + iteration shift.)
function canvasChannelBlackLevels(blackLevel, mosaic, ox, oy, padX, padY) {
  const imgOx = 2 * padX - ox, imgOy = 2 * padY - oy;
  return [0, 1, 2, 3].map((c) => {
    const x = ((imgOx + (c % 2)) % mosaic + mosaic) % mosaic;
    const y = ((imgOy + Math.floor(c / 2)) % mosaic + mosaic) % mosaic;
    return blackLevel[y * mosaic + x];
  });
}

function accumulate(gpu, outPlane, plane, n) {
  gpu.dispatch('accumulate',
    [{ buffer: plane.buf }, { buffer: outPlane.buf },
     { buffer: packUniforms(['i32', 'i32', 'f32', 'i32', 'i32', 'i32', 'i32'],
       [plane.w, plane.h, n, 0, 0, plane.w, plane.h]) }], groups(plane.w, plane.h));
}

// ---- main pipeline ----------------------------------------------------------

/**
 * Frequency-domain align+merge (Burst Photo "Higher quality" algorithm).
 * Same signature and return shape as alignMergeSpatial.
 */
export async function alignMergeFrequencyDomain(gpu, frames, options, onProgress) {
  // Streaming entry (memory-constrained devices): opts.frameLoader decodes
  // frames on demand per band; see alignMergeFrequencyDomainStriped below.
  // Prealigned grids take precedence (they already imply materialized frames).
  if (options.frameLoader && !options.prealigned && !options._stripInner) {
    return alignMergeFrequencyDomainStriped(gpu, frames, options.frameLoader, options, onProgress);
  }
  // Strip-inner bands batch their dispatches into shared command buffers
  // (see GPUContext.setBatching): ~900 per-kernel submits per band grew
  // iOS driver-side memory until jetsam despite accounted live buffers
  // returning to zero between bands.
  if (options._stripInner) {
    gpu.setBatching(true);
    gpu.setPooling(true);
    try {
      return await alignMergeFrequencyDomainImpl(gpu, frames, options, onProgress);
    } finally {
      gpu.setBatching(false); // flush first: deferred releases pool buffers while pooling is on
      gpu.setPooling(false);
    }
  }
  return alignMergeFrequencyDomainImpl(gpu, frames, options, onProgress);
}

async function alignMergeFrequencyDomainImpl(gpu, frames, options, onProgress) {
  const t0 = performance.now();
  const { device } = gpu;
  const nImages = frames.length;
  const { width: W, height: H } = frames[0];
  const { tileSize, searchDistance, noiseReduction } = options;
  const mosaic = frames[0].mosaic ?? 2; // 2 Bayer / 6 X-Trans

  const alignment = deriveAlignmentSetup(W, H, tileSize, searchDistance, mosaic);
  const freq = deriveFrequencySetup(W, H, alignment);
  const params = frequencyMergeParams(noiseReduction);
  // nTiles is per-iteration: full-frame merges keep one canvas, but striped
  // bands (_freqGlobal) size their canvas per iteration — see below.
  const blackMean = (f) => Math.max(0, f.blackLevel.reduce((a, b) => a + b, 0) / f.blackLevel.length);

  // Warp geometry of the level-0 alignment grid — computed on the pyramid base, which
  // is the padded frame downscaled by the mosaic width (2 Bayer / 6 X-Trans): identical
  // numbers to the spatial pipeline / inspection session.
  const gridGeometry = alignmentGridGeometry(
    Math.floor((W + 2 * alignment.padX) / mosaic), Math.floor((H + 2 * alignment.padY) / mosaic),
    alignment.downscaleFactorArray, alignment.tileSizeArray);

  // ---- reference pyramid for the fresh-alignment path (identical setup to the spatial
  // pipeline and the inspection session, so fresh grids match retained grids exactly) ----
  const refPadded = await prepareFrame(gpu, frames[0], alignment.padX, alignment.padY);
  const refPyramid = buildPyramid(gpu, refPadded, alignment.downscaleFactorArray, blackMean(frames[0]));
  refPadded.buf.destroy(); // the pyramid holds its own pooled copies

  // ---- pass 1: alignment grid per comparison frame (fresh pyramid search, or an
  // inspection session's retained grid — same geometry either way) -----------------
  const prealigned = options.prealigned ?? null;
  const gridBuffers = new Map(); // frames[] index (≥ 1) -> {buf, w, h}
  const tAlignStart = performance.now();
  for (let f = 1; f < nImages; f++) {
    onProgress?.({ stage: 'align', frame: f, total: nImages - 1 });
    const pre = prealigned ? prealigned[f] : null;
    if (pre) {
      gridBuffers.set(f, { buf: gpu.storageFromData(`falign-reuse-${f}`, roundTexels(pre.texels)), w: pre.w, h: pre.h }); // float grids round for the integer warp
    } else {
      const compPadded = await prepareFrame(gpu, frames[f], alignment.padX, alignment.padY);
      const { warped, alignment: grid } = alignTextureEx(gpu, refPyramid, compPadded, {
        nLevels: alignment.nLevels, downscaleFactorArray: alignment.downscaleFactorArray,
        tileSizeArray: alignment.tileSizeArray, compBlackMean: blackMean(frames[f]),
      });
      warped.buf.destroy();
      compPadded.buf.destroy();
      gridBuffers.set(f, { buf: grid.buf, w: grid.w, h: grid.h });
    }
    gpu.flushBatch(); // no-op unless strip-inner batching is on; the drain must cover batched work
    await device.queue.onSubmittedWorkDone();
  }
  const tAlignEnd = performance.now();
  for (const p of refPyramid) p.buf.destroy(); // grids are retained; the pyramid is not needed

  // ---- burst accumulator ---------------------------------------------------------
  const finalPlane = new Plane(gpu.zeros('freq-accumulator', W * H * 4), W, H);

  // ---- four displaced merge iterations, summed (each is already a burst average) --
  const iterationMs = [];
  for (let iter = 0; iter < ITERATION_SHIFTS.length; iter++) {
    const tIter = performance.now();
    const shift = ITERATION_SHIFTS[iter];
    let ox = freq.padMergeX + shift.left;  // content offset in the merge canvas (bayer px)
    let oy = freq.padMergeY + shift.top;
    let canvasW = freq.canvasW, canvasH = freq.canvasH;
    // Striped bands (_freqGlobal = the FULL frame's geometry + this band's
    // first sensor row): keep the merge-tile grid at its global phase —
    // tile boundaries every 2·TILE_MERGE px from the full-frame canvas
    // origin — by placing the band content at (ox, oy) ≡ (global offsets)
    // (mod period) and sizing the band canvas to cover the band plus the
    // full frame's per-iteration margins, rounded up to the period. The
    // tile partition, FFT windows and border blending then match the
    // full-frame merge exactly inside the band; only band-edge tiles see
    // zero padding sooner (they sit in the halo).
    const gf = options._freqGlobal ?? null;
    if (gf) {
      const P = 2 * TILE_MERGE;
      const oxF = gf.padMergeX + shift.left, oyF = gf.padMergeY + shift.top;
      ox = ((oxF % P) + P) % P;
      oy = (((oyF + gf.srcY0) % P) + P) % P;
      canvasW = Math.ceil((ox + W + (gf.canvasW - oxF - W)) / P) * P;
      canvasH = Math.ceil((oy + H + (gf.canvasH - oyF - gf.height)) / P) * P;
    }
    const nTiles = { x: canvasW / (2 * TILE_MERGE), y: canvasH / (2 * TILE_MERGE) };

    // reference: prepare → place → rgba → per-tile noise → spectrum → accumulator seed
    const refPadded = await prepareFrame(gpu, frames[0], alignment.padX, alignment.padY);
    const refCanvas = placeF32(gpu, refPadded, canvasW, canvasH, ox - alignment.padX, oy - alignment.padY);
    refPadded.buf.destroy();
    const refRGBA = convertToRGBA(gpu, refCanvas);
    refCanvas.buf.destroy();
    const rms = calculateRms(gpu, refRGBA, nTiles);
    const refFT = forwardFft(gpu, refRGBA, nTiles);
    const finalFT = new Plane(gpu.copyBuffer('final-ft', refFT.buf, refFT.w * refFT.h * 16), refFT.w, refFT.h);
    const totalMismatch = new Plane(gpu.zeros('total-mismatch', nTiles.x * nTiles.y * 4), nTiles.x, nTiles.y);

    // per comparison frame: prepare → warp (alignment padding) → place → rgba →
    // mismatch → spectrum → merge into the accumulator
    for (let f = 1; f < nImages; f++) {
      onProgress?.({ stage: `merge ${iter + 1}/4`, frame: f, total: nImages - 1 });
      const compPadded = await prepareFrame(gpu, frames[f], alignment.padX, alignment.padY);
      const grid = gridBuffers.get(f);
      const alignedPadded = warpPlane(gpu, compPadded, grid, gridGeometry);
      compPadded.buf.destroy();
      const compCanvas = placeF32(gpu, alignedPadded, canvasW, canvasH, ox - alignment.padX, oy - alignment.padY);
      alignedPadded.buf.destroy();
      const compRGBA = convertToRGBA(gpu, compCanvas);
      compCanvas.buf.destroy();

      const mismatch = await computeFrequencyMismatch(gpu, refRGBA, compRGBA, rms, nTiles, shift);
      // user-painted robustness override: blended in weight space and stored
      // back as the mismatch reproducing it under the kernel's ramp (canvas
      // placement shifts per iteration are sub-tile; overrides resample to
      // the tile grid in normalized frame fractions)
      const robustUp = uploadRobustnessPlanes(gpu, options.robustnessOverrides?.[f] ?? null, mismatch.w, mismatch.h, `robust-${f}`);
      if (robustUp) {
        applyRobustnessMismatch(gpu, mismatch, robustUp);
        robustUp.destroy();
      }
      accumulate(gpu, totalMismatch, mismatch, nImages); // total += mismatch / n_images

      const compFT = forwardFft(gpu, compRGBA, nTiles);
      compRGBA.buf.destroy();
      mergeFrequencyDomain(gpu, refFT, compFT, finalFT, rms, mismatch, params, nTiles);
      mismatch.buf.destroy(); // consumed by the merge dispatch above
      compFT.buf.destroy();
      // Striped bands: drain the queue per comparison frame so the just-
      // destroyed planes' GPU memory is actually reclaimed (Metal keeps
      // buffers backing enqueued work alive) before the next frame
      // allocates its own — the queue would otherwise accumulate a
      // second frame's working set on top of this one's.
      if (options._stripInner) { gpu.flushBatch(); await device.queue.onSubmittedWorkDone(); }
    }

    // mild deconvolution, then back to the image domain
    deconvolute(gpu, finalFT, totalMismatch, nTiles);
    totalMismatch.buf.destroy();
    rms.buf.destroy();
    refFT.buf.destroy();
    const outRGBA = backwardFft(gpu, finalFT, canvasW / 2, nTiles, nImages);
    finalFT.buf.destroy();
    reduceArtifactsTileBorder(gpu, outRGBA, refRGBA, frames[0].blackLevel, nTiles,
      mosaic === 2 ? null : canvasChannelBlackLevels(frames[0].blackLevel, mosaic, ox, oy, alignment.padX, alignment.padY));
    refRGBA.buf.destroy();
    const outBayer = convertToBayer(gpu, outRGBA);
    outRGBA.buf.destroy();
    const cropped = cropRectFn(gpu, outBayer, W, H, ox, oy);
    outBayer.buf.destroy();
    accumulate(gpu, finalPlane, cropped, 1); // the four iterations are simply summed
    cropped.buf.destroy();

    gpu.flushBatch();
    await device.queue.onSubmittedWorkDone();
    iterationMs.push(performance.now() - tIter);
    onProgress?.({ stage: `merge ${iter + 1}/4`, frame: nImages - 1, total: nImages - 1 });
  }

  for (const g of gridBuffers.values()) g.buf.destroy();

  // ---- finalize: float → uint16 (identical to the spatial pipeline) ---------------
  const whiteLevel = frames[0].whiteLevel > 0 ? frames[0].whiteLevel : 65535;
  const refBlack4 = gpu.storageFromData('freq-black4', new Float32Array(frames[0].blackLevel));
  const u16Plane = new Plane(gpu.zeros('freq-u16', W * H * 4), W, H);
  gpu.dispatch('convert_to_u16',
    [{ buffer: finalPlane.buf }, { buffer: refBlack4 }, { buffer: u16Plane.buf },
     { buffer: packUniforms(['i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'i32'],
       [W, H, whiteLevel, 1, mosaic, 0, 0, W, H]) }], groups(W, H));
  refBlack4.destroy();
  finalPlane.buf.destroy();

  const raw = await gpu.readBack(u16Plane.buf, W * H * 4);
  u16Plane.buf.destroy();
  const u32 = new Uint32Array(raw);
  const pixels = new Uint16Array(W * H);
  for (let i = 0; i < pixels.length; i++) pixels[i] = u32[i];

  const tEnd = performance.now();
  const timings = {
    prepareMs: 0,
    alignMs: tAlignEnd - tAlignStart,
    mergeMs: tEnd - tAlignEnd,
    finalizeMs: tAlignStart - t0,
    totalMs: tEnd - t0,
    iterationsMs: iterationMs,
    frames: [],
  };
  return { width: W, height: H, pixels, timings, params, freq };
}

/** Strip-wise streaming frequency merge for memory-constrained devices: for
 *  each output band (sensor-row core + halo), decode every frame via
 *  `loadFrame(slot)`, slice its band, run the ordinary pipeline on the
 *  band, and composite the core output rows. Peak memory scales with band
 *  height (the full-frame canvas/FT/RGBA planes are the dominant cost —
 *  ~hundreds of MB at 24 MP otherwise). Trade-offs vs the full-frame
 *  path: frames decode once per band (the caller's OPFS frame cache makes
 *  that a read, not a decode), alignment and the mismatch interior-mean
 *  normalization are per-band, and inspector grids / painted robustness
 *  overrides are not reused. Core boundaries and halos snap to
 *  lcm(2·TILE_MERGE, mosaic) so band slices keep both the global CFA
 *  phase and (via _freqGlobal) the global merge-tile phase; only the
 *  LAST band may end mid-period (at H). With `options.outDir` the
 *  output is streamed to OPFS (freq-out.bin) instead of a resident
 *  pixels array, as in the SR striped path. `metas` need only
 *  dims/black/white/mosaic. */
export async function alignMergeFrequencyDomainStriped(gpu, metas, loadFrame, options, onProgress) {
  const mosaic = metas[0].mosaic ?? 2;
  const W = metas[0].width, H = metas[0].height;
  const period = (() => { // lcm(merge-tile period, CFA period)
    const a = 2 * TILE_MERGE, b = mosaic;
    let x = a, y = b;
    while (y) { const t = x % y; x = y; y = t; }
    return (a / x) * b;
  })();
  const roundTo = (v, m) => Math.max(m, Math.round(v / m) * m);
  const roundUpTo = (v, m) => Math.max(m, Math.ceil(v / m) * m);
  // Band sizing follows SR's strip budget, not a fixed row count: cap
  // the BAND PIXELS (core + both halos) at ~3 MP — at 6064 wide that's
  // ~480 band rows (96 core + 2×192 halo at the default search setting).
  // The FT planes are ~8 B/px with three live per iteration, on top of
  // the retained JS band slices, so band AREA — not height — is the
  // budgeted quantity. Halo covers the alignment search window
  // (level-0 tile + ±2-tile search, scaled by the searchDistance
  // setting), floored at 192 rows.
  // History (iOS, 6064×4040): ~480-row bands complete the merge with
  // GPU buffer/bind-group pooling bounding per-band allocation churn
  // (18k buffers / 38k bind groups over 43 tiny bands jetsam'd despite
  // live memory returning to zero between bands, until pooling
  // landed). Raising the budget to ~768-row bands jetsam'd again in
  // band 3 even with pooling (peak + per-band slice churn at that
  // size), so ~3 MP is the proven budget on this device class — do
  // not raise it casually; the failure returns within the first
  // few bands.
  const HALO = roundUpTo(options._stripHalo ?? Math.max(192, 2 * (options.searchDistance ?? 64) + 64), period);
  const CORE = options._stripCore != null
    ? roundTo(options._stripCore, period)
    : Math.min(roundTo(256, period),
        Math.max(period, Math.floor(((options._stripTargetPx ?? 3_000_000) / W - 2 * HALO) / period) * period));
  if (options.prealigned || options.robustnessOverrides?.some(Boolean)) {
    console.warn('[freq-stream] strip mode (memory-constrained device): alignment recomputed per strip; inspector grids and painted robustness overrides are not reused');
  }
  // Full-frame frequency geometry — bands keep its tile phase (see the
  // _freqGlobal branch in alignMergeFrequencyDomain).
  const freqGlobal = deriveFrequencySetup(W, H,
    deriveAlignmentSetup(W, H, options.tileSize, options.searchDistance, mosaic));
  // Streamed output (SR precedent): with options.outDir (an OPFS
  // directory), core rows are appended to freq-out.bin per band instead
  // of compositing into a resident full-frame Uint16Array (~49 MB at
  // 24 MP held for the whole merge, on top of which main.js would also
  // develop and discard a full-res preview). The caller writes the DNG
  // from the file (writeDNGFromOpfs); pixels stays null.
  let outWritable = null, outHandle = null;
  if (options.outDir) {
    try {
      outHandle = await options.outDir.getFileHandle('freq-out.bin', { create: true });
      outWritable = await outHandle.createWritable();
    } catch { outWritable = null; outHandle = null; }
  }
  const pixels = outWritable ? null : new Uint16Array(W * H);
  const timings = { prepareMs: 0, alignMs: 0, mergeMs: 0, finalizeMs: 0, totalMs: 0, iterationsMs: [0, 0, 0, 0], frames: [] };
  let first = null;
  const t0 = performance.now();
  for (let y0 = 0; y0 < H; y0 += CORE) {
    const coreH = Math.min(CORE, H - y0);
    const srcY0 = Math.max(0, y0 - HALO);
    const srcY1 = Math.min(H, y0 + coreH + HALO);
    const heapNote = performance.memory ? `js heap ${Math.round(performance.memory.usedJSHeapSize / 1048576)} MB` : 'js heap n/a';
    console.warn(`[freq-stream] strip rows ${srcY0}..${srcY1} (core ${y0}..${y0 + coreH} of ${H}); gpu live: ${gpu.liveMemory?.() ?? 'n/a'}; ${heapNote}`);
    const bandFrames = [];
    for (let slot = 0; slot < metas.length; slot++) {
      // Prefer a ranged load: loaders that accept {y0, y1} return only the
      // band rows (an OPFS range read of ~6 MB at 24 MP instead of the
      // full ~49 MB frame). Reading whole frames per band per slot
      // churned the iOS JS heap until jetsam killed the tab during the
      // SECOND band's loads (band 1 completes cleanly, GPU live 0 MB).
      // Loaders that ignore the range return the full frame — slice here.
      let full = await loadFrame(slot, { y0: srcY0, y1: srcY1 });
      const bandH = srcY1 - srcY0;
      if (full.height === bandH && full.data.length === W * bandH) {
        bandFrames.push(full);
      } else {
        bandFrames.push({
          ...full,
          height: bandH,
          data: full.data.slice(srcY0 * W, srcY1 * W),
        });
      }
      // Drop the loader's full-frame pixels explicitly (the ranged path
      // already returns only the band): leaving a fresh ~49 MB decode/
      // cache read per slot to scope/GC timing lets a whole burst's
      // worth of full frames pile up behind the band slices on iOS.
      // Never mutate the caller's object — just the local binding.
      full = null;
    }
    // Stage-transition logging (persisted across an iOS jetsam via the
    // crash-surviving log): if the tab dies mid-band, the last stage
    // line says whether it was still loading frames, aligning, or in
    // merge iteration k — and the live GPU total at that point.
    console.warn(`[freq-stream] strip rows ${srcY0}..${srcY1}: frames loaded`);
    let lastStage = '';
    const bandProgress = (p) => {
      if (p.stage !== lastStage || p.frame >= p.total) {
        console.warn(`[freq-stream] strip rows ${srcY0}..${srcY1}: ${p.stage} ${p.frame}/${p.total}; gpu live: ${gpu.liveMemory?.() ?? 'n/a'}; ${heapNote}`);
        lastStage = p.stage;
      }
    };
    let res = await alignMergeFrequencyDomain(gpu, bandFrames, {
      ...options,
      _stripInner: true,
      _freqGlobal: {
        canvasW: freqGlobal.canvasW, canvasH: freqGlobal.canvasH,
        padMergeX: freqGlobal.padMergeX, padMergeY: freqGlobal.padMergeY,
        height: H, srcY0,
      },
      frameLoader: null,
      prealigned: null,
      robustnessOverrides: null,
    }, bandProgress);
    first ??= res;
    const row0 = y0 - srcY0;
    if (outWritable) {
      // exact-length copy: Safari's OPFS write() ignores TypedArray view
      // bounds (writes from the underlying buffer), which would scramble
      // strip placement in the output file (SR precedent)
      const start = row0 * W * 2;
      await outWritable.write(res.pixels.buffer.slice(start, start + coreH * W * 2));
    } else {
      pixels.set(res.pixels.subarray(row0 * W, (row0 + coreH) * W), y0 * W);
    }
    timings.alignMs += res.timings.alignMs;
    timings.mergeMs += res.timings.mergeMs;
    timings.finalizeMs += res.timings.finalizeMs;
    res.timings.iterationsMs?.forEach((ms, i) => { timings.iterationsMs[i] += ms; });
    onProgress?.({ stage: 'align+merge', frame: Math.floor(y0 / CORE) + 1, total: Math.ceil(H / CORE) });
    // free this band's buffers explicitly before the next band decodes
    // (GC timing on iOS is lazy; peak overlap kills the tab)
    res.pixels = null;
    res = null;
    for (const bf of bandFrames) bf.data = null;
    bandFrames.length = 0;
    await gpu.device.queue.onSubmittedWorkDone();
    console.warn(`[freq-stream] strip done; gpu live: ${gpu.liveMemory?.() ?? 'n/a'}`);
    // Macrotask yield between bands: lets JSC GC / the compositor run
    // before the next band allocates its working set (iOS GC timing is
    // lazy; back-to-back bands otherwise stack heap high-water marks).
    await new Promise((r) => setTimeout(r, 0));
  }
  timings.totalMs = performance.now() - t0;
  let outputFile = null;
  if (outWritable) {
    await outWritable.close();
    outputFile = await outHandle.getFile();
    const expectBytes = W * H * 2;
    if (outputFile.size !== expectBytes) {
      console.warn(`[freq-stream] output size mismatch: ${outputFile.size} bytes, expected ${expectBytes}`);
    }
  }
  return {
    ...first,
    width: W,
    height: H,
    pixels,
    outputFile,
    timings,
    freq: freqGlobal,
  };
}
