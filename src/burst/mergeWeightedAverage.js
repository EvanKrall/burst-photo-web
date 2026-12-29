// Generic weighted-average merge (phase 5 hybrid operator): materialize
// each comparison frame through the plan's alignment/warp, derive a
// sensor-resolution trust weight from the plan's trust provider, and
// accumulate a GLOBAL num += w·x / den += w (reference weight 1), finalized
// as num/den onto the mosaic. This is the combiner that makes foreign
// trust × warp combinations meaningful; it deliberately differs from
// spatial-pairwise's pairwise-vs-reference math (REFACTOR-COMPOSABLE-MERGE.md
// §2.2/§5.2).
//
// Supported plans:
//   align: 'pyramid'        integer grid + materialized mosaic warp
//          'pyramid+srLK'   float LK-refined grid + packed-channel warp
//                           (per-phase interpolation; never a float warp
//                           on the mosaic plane, which would mix CFA colors)
//   trust: 'spatial' | 'freqMismatch' | 'srRhat' | 'none'
// Output: mosaic (convert_to_u16 like the spatial pipeline).

import { packUniforms } from '../gpu.js';
import {
  Plane, groups, prepareFrame, crop, cropRectFn, avgPool, upsampleBilinear,
} from './planes.js';
import {
  deriveAlignmentSetup, alignmentGridGeometry, srGuideBlock, frameCfa, blackMean as frameBlackMean,
} from './setup.js';
import {
  buildPyramid, alignTextureEx, warpWithGrid, buildLKGradHess,
  intGridPlaneToFloatFlow, texelsToFloatFlow, refineFlowLK, sampleAffineLocalGrids, sampleGlobalAffineGrids,
  computeAffineSeededPyramidGrids, computeRoundedRefinedGrids,
  blendFlowPlaneTowardSeed,
} from './align.js';
import {
  buildSpatialRefState, computeSpatialWeight, buildFrequencyMaskState,
  computeFrequencyMismatch, buildSrMaskRefState, computeSrTrust, spatialRobustnessFromNR,
  uploadRobustnessPlanes, applyRobustnessBlend,
} from './trust.js';
import { ITERATION_SHIFTS } from './setup.js';
import { placeF32, convertToRGBA } from './trust.js';
import { convertToBayer } from '../merge_frequency.js';
import { roundTexels } from '../mesh_warp.js';

function makeOnes(gpu, w, h, label) {
  const plane = new Plane(gpu.zeros(label, w * h * 4), w, h);
  gpu.dispatch('lk_fill1', [{ buffer: plane.buf },
    { buffer: packUniforms(['u32', 'f32', 'u32', 'u32'], [w * h, 1.0, 0, 0]) }],
    [Math.ceil(w * h / 256), 1, 1]);
  return plane;
}

export async function alignMergeWeightedAverage(gpu, frames, options, onProgress) {
  const t0 = performance.now();
  const { device } = gpu;
  const nImages = frames.length;
  const { width: W, height: H } = frames[0];
  const mosaic = frames[0].mosaic ?? 2;
  const align = options.plan?.align ?? options.align ?? 'pyramid';
  const trustKind = options.plan?.trust ?? options.trust ?? 'spatial';
  if (align !== 'pyramid' && align !== 'pyramid+srLK' && align !== 'pyramid+affineLocal' && align !== 'pyramid+globalAffine' && align !== 'pyramid+affineSeed' && align !== 'pyramid+affineSeedGPU' && align !== 'pyramid+probLK' && align !== 'pyramid+temporalPrior') {
    throw new Error(`weighted-average merge: aligner '${align}' is not supported (use 'pyramid', 'pyramid+srLK', 'pyramid+affineLocal', 'pyramid+globalAffine', 'pyramid+affineSeed', 'pyramid+affineSeedGPU', 'pyramid+probLK' or 'pyramid+temporalPrior')`);
  }
  if (!['spatial', 'freqMismatch', 'srRhat', 'none'].includes(trustKind)) {
    throw new Error(`weighted-average merge: trust '${trustKind}' is not supported (use spatial | freqMismatch | srRhat | none)`);
  }
  const floatAlign = align === 'pyramid+srLK';

  const { downscaleFactorArray, tileSizeArray, nLevels, padX, padY } =
    deriveAlignmentSetup(W, H, options.tileSize, options.searchDistance, mosaic);
  const gridGeometry = alignmentGridGeometry(
    Math.floor((W + 2 * padX) / mosaic), Math.floor((H + 2 * padY) / mosaic),
    downscaleFactorArray, tileSizeArray);
  const { nTilesX, nTilesY } = gridGeometry;
  const guideBlock = srGuideBlock(mosaic);
  const lkScale = guideBlock;
  const lkRatio = downscaleFactorArray[0] / lkScale;
  const lkTile = tileSizeArray[0] * lkRatio;
  const tileSensor = (tileSizeArray[0] * mosaic) / 2;
  const cfa = frameCfa(frames[0]);

  onProgress?.({ stage: 'prepare', frame: 0, total: nImages });
  const refPadded = await prepareFrame(gpu, frames[0], padX, padY);
  const refCropped = crop(gpu, refPadded, padX, padY);
  const refPyramid = buildPyramid(gpu, refPadded, downscaleFactorArray, frameBlackMean(frames[0]));

  // trust / refinement reference states (built once, per provider)
  const spatialRef = trustKind === 'spatial'
    ? await buildSpatialRefState(gpu, refCropped, mosaic) : null;
  const freqRef = trustKind === 'freqMismatch'
    ? await buildFrequencyMaskState(gpu, frames[0], {
        width: W, height: H, padX, padY,
        alignmentSetup: { downscaleFactorArray, tileSizeArray, nLevels },
      }) : null;
  let srRef = null, lkRef = null;
  if (trustKind === 'srRhat') {
    if (!cfa) throw new Error('weighted-average merge: srRhat trust needs the mosaic² CFA table');
    srRef = await buildSrMaskRefState(gpu, frames[0], {
      padX, padY, nTilesX, nTilesY, lkTile, tileSensor,
      downscale: downscaleFactorArray[0], guideBlock, mosaic, cfa,
      noiseReduction: options.noiseReduction,
      });
    lkRef = srRef; // carries refL0/refGrad/hess
  } else if (floatAlign) {
    const refL0 = avgPool(gpu, refPadded, lkScale, frameBlackMean(frames[0]));
    lkRef = { refL0, ...buildLKGradHess(gpu, refL0, { nTilesX, nTilesY, lkTile }) };
  }

  const num = new Plane(gpu.zeros('wa-num', W * H * 4), W, H);
  const den = new Plane(gpu.zeros('wa-den', W * H * 4), W, H);
  const waParams = () => packUniforms(['i32', 'i32', 'u32', 'u32'], [W, H, 0, 0]);
  const accumulateW = (plane, weight) => gpu.dispatch('wa_accumulate',
    [{ buffer: plane.buf }, { buffer: weight.buf }, { buffer: num.buf }, { buffer: den.buf },
     { buffer: waParams() }], groups(W, H));

  // reference joins with weight 1
  {
    const ones = makeOnes(gpu, W, H, 'wa-ref-weight');
    accumulateW(refCropped, ones);
    ones.buf.destroy();
  }

  // affineSeed without caller grids: compute the seeded grids here so a
  // direct call cannot silently degrade to the plain pyramid search.
  // (pyramid+temporalPrior + affineFirst is exempt from the seeded-grids
  // compute: its refined-grids call below estimates the affine grids
  // itself in innovation form; seeded grids would only feed its mesh
  // blend, at the cost of a redundant affine-seeded pyramid search.)
  const prealigned = options.prealigned
    ?? (align === 'pyramid+affineSeed' || align === 'pyramid+affineSeedGPU'
        || (options.plan?.affineFirst && align !== 'pyramid+temporalPrior')
      ? await computeAffineSeededPyramidGrids(gpu, frames, {
          tileSize: options.tileSize, searchDistance: options.searchDistance, ncc: !!options.pyramidNcc,
          gpuAffine: align === 'pyramid+affineSeedGPU' || !!options.plan?.affineFirst,
        })
      : null);
  // affine-local seed field sampled to level-0 grids (converted to LK units
  // at upload below so the packed warp and srRhat trust share one scale)
  const probSampled = (align === 'pyramid+probLK' || align === 'pyramid+temporalPrior')
    ? (await computeRoundedRefinedGrids(gpu, frames, {
        align, tileSize: options.tileSize, searchDistance: options.searchDistance,
        prealigned, floatGrids: true, pyramidNcc: !!options.pyramidNcc,
        probLKOptions: options.probLKOptions ?? null,
        temporalPriorOptions: options.temporalPriorOptions ?? null,
        affineFirst: !!options.plan?.affineFirst,
            temporalIndices: options.temporalIndices ?? null,
        edgeMap: options.edgeMap ?? null,
        meshAlphaGrid: options.meshAlphaGrid ?? null,
      })).map((g) => g?.texels ?? null)
    : null;
  const affineSampled = align === 'pyramid+affineLocal'
    ? await sampleAffineLocalGrids(gpu, frames, {
        tileSize: options.tileSize, searchDistance: options.searchDistance,
        prealigned, localSeedMax: options.localSeedMax ?? null,
      })
    : align === 'pyramid+globalAffine'
      ? await sampleGlobalAffineGrids(gpu, frames, {
          tileSize: options.tileSize, searchDistance: options.searchDistance,
          prealigned,
        })
      : null;
  const frameTimings = [];
  for (let f = 1; f < nImages; f++) {
    const tf0 = performance.now();
    const comp = frames[f];
    const compPadded = await prepareFrame(gpu, comp, padX, padY);
    const pre = prealigned ? prealigned[f] : null;

    let alignedPadded = null;
    let flow = null; // float grid plane (owned here when created)
    const refineFlow = async (gridFloat, seedTexels = null) => {
      const compL0 = avgPool(gpu, compPadded, lkScale, frameBlackMean(comp));
      let refined = refineFlowLK(gpu, lkRef, compL0, gridFloat,
        { lkTile, lkRatio, label: `wa-lk-${f}`,
          });
      compL0.buf.destroy();
      // Mesh-warp override: keep the seed flow inside the mask (see merge_superres).
      if (seedTexels && options.meshAlphaGrid?.length === nTilesX * nTilesY) {
        refined = await blendFlowPlaneTowardSeed(gpu, refined, seedTexels, options.meshAlphaGrid, lkRatio, `wa-mesh-${f}`);
      }
      return refined;
    };

    if (floatAlign || align === 'pyramid+affineLocal' || align === 'pyramid+globalAffine' || align === 'pyramid+probLK' || align === 'pyramid+temporalPrior') {
      let gridFloat;
      if (pre) {
        if (pre.w !== nTilesX || pre.h !== nTilesY) {
          throw new Error(`weighted-average merge: prealigned grid ${pre.w}×${pre.h} does not match the derived tile grid ${nTilesX}×${nTilesY}`);
        }
        gridFloat = texelsToFloatFlow(gpu, pre.texels, nTilesX, nTilesY, lkRatio, `wa-grid-${f}`);
      } else {
        const { alignment: grid32 } = alignTextureEx(gpu, refPyramid, compPadded, {
          nLevels, downscaleFactorArray, tileSizeArray,
          compBlackMean: frameBlackMean(comp), skipWarp: true, ncc: !!options.pyramidNcc,
        });
        gridFloat = intGridPlaneToFloatFlow(gpu, grid32, lkRatio, `wa-grid-${f}`);
        grid32.buf.destroy();
      }
      if (floatAlign) {
        flow = await refineFlow(gridFloat, pre?.texels ?? null);
      } else {
        // sampled level-0 texels -> LK units (packed warp + srRhat trust)
        const sampled = (align === 'pyramid+probLK' || align === 'pyramid+temporalPrior') ? probSampled[f] : affineSampled[f];
        const texLK = Float32Array.from(sampled, (v) => v * lkRatio);
        flow = new Plane(gpu.storageFromData(`wa-affine-${f}`, texLK), nTilesX, nTilesY, 'vec2f');
      }
      // packed-channel warp: convert padded mosaic -> packed planes, warp
      // per phase plane, unpack. Zero flow is exact; fractional flow never
      // mixes CFA phases.
      const packed = convertToRGBA(gpu, compPadded);
      const warpedPacked = new Plane(gpu.zeros('wa-warped-packed', packed.w * packed.h * 16), packed.w, packed.h, 'vec4f');
      gpu.dispatch('warp_float_packed',
        [{ buffer: packed.buf }, { buffer: warpedPacked.buf }, { buffer: flow.buf },
         { buffer: packUniforms(['i32', 'i32', 'i32', 'i32', 'f32', 'f32', 'u32', 'u32'],
           [packed.w, packed.h, nTilesX, nTilesY, tileSensor, guideBlock / 2, 0, 0]) }],
        groups(packed.w, packed.h));
      packed.buf.destroy();
      alignedPadded = convertToBayer(gpu, warpedPacked);
      warpedPacked.buf.destroy();
    } else {
      // integer path: retain the grid plane if srRhat needs it for LK flow
      let grid32Plane = null;
      if (pre) {
        if (pre.w !== nTilesX || pre.h !== nTilesY) {
          throw new Error(`weighted-average merge: prealigned grid ${pre.w}×${pre.h} does not match the derived tile grid ${nTilesX}×${nTilesY}`);
        }
        const preBuf = gpu.storageFromData(`wa-reuse-${f}`, roundTexels(pre.texels)); // float grids round for the integer warp path
        grid32Plane = new Plane(preBuf, pre.w, pre.h, 'vec2i');
        alignedPadded = warpWithGrid(gpu, refPyramid, compPadded, grid32Plane,
          { downscaleFactorArray, tileSizeArray });
      } else {
        const { warped, alignment } = alignTextureEx(gpu, refPyramid, compPadded, {
          nLevels, downscaleFactorArray, tileSizeArray,
          compBlackMean: frameBlackMean(comp), ncc: !!options.pyramidNcc,
        });
        alignedPadded = warped;
        grid32Plane = alignment;
      }
      if (trustKind === 'srRhat') {
        flow = await refineFlow(intGridPlaneToFloatFlow(gpu, grid32Plane, lkRatio, `wa-grid-${f}`), pre?.texels ?? null);
      }
      grid32Plane.buf.destroy();
    }
    const aligned = crop(gpu, alignedPadded, padX, padY);

    // sensor-resolution trust weight
    let weightPlane = null;
    const enclosed = [];
    if (trustKind === 'spatial') {
      const { weight: cellWeight } = computeSpatialWeight(gpu, spatialRef, aligned, options.noiseReduction);
      weightPlane = upsampleBilinear(gpu, cellWeight, W, H);
      enclosed.push(cellWeight);
    } else if (trustKind === 'none') {
      weightPlane = makeOnes(gpu, W, H, `wa-weight-${f}`);
    } else if (trustKind === 'freqMismatch') {
      const compCanvas = placeF32(gpu, alignedPadded, freqRef.canvasW, freqRef.canvasH, freqRef.placeOx, freqRef.placeOy);
      const compRGBA = convertToRGBA(gpu, compCanvas);
      compCanvas.buf.destroy();
      const mismatch = await computeFrequencyMismatch(gpu, freqRef.refRGBA, compRGBA, freqRef.rms,
        { x: freqRef.nTilesX, y: freqRef.nTilesY }, ITERATION_SHIFTS[0]);
      compRGBA.buf.destroy();
      const tileW = new Plane(gpu.zeros('wa-mw', mismatch.w * mismatch.h * 4), mismatch.w, mismatch.h);
      gpu.dispatch('wa_mismatch_weight',
        [{ buffer: mismatch.buf }, { buffer: tileW.buf },
         { buffer: packUniforms(['u32', 'u32', 'u32', 'u32'], [mismatch.w * mismatch.h, 0, 0, 0]) }],
        [Math.ceil((mismatch.w * mismatch.h) / 256), 1, 1]);
      mismatch.buf.destroy();
      const upFull = upsampleBilinear(gpu, tileW, freqRef.canvasW, freqRef.canvasH);
      tileW.buf.destroy();
      // canvas tile (tx,ty) covers image pixels offset by (placeOx+padX, placeOy+padY)
      weightPlane = cropRectFn(gpu, upFull, W, H, freqRef.placeOx + padX, freqRef.placeOy + padY);
      upFull.buf.destroy();
    } else { // srRhat
      const rob = computeSrTrust(gpu, srRef, compPadded, flow, { W, H, mosaic, cfa, slopeRobustness: !!options.srSlopeRobustness, slopeK: options.srSlopeK ?? 0.1 });
      const guideScalar = new Plane(gpu.zeros('wa-rob-x', srRef.gw * srRef.gh * 4), srRef.gw, srRef.gh);
      gpu.dispatch('wa_extract_x',
        [{ buffer: rob.buf }, { buffer: guideScalar.buf },
         { buffer: packUniforms(['u32', 'u32', 'u32', 'u32'], [srRef.gw * srRef.gh, 0, 0, 0]) }],
        [Math.ceil((srRef.gw * srRef.gh) / 256), 1, 1]);
      rob.buf.destroy();
      weightPlane = upsampleBilinear(gpu, guideScalar, W, H);
      enclosed.push(guideScalar);
    }

    // user-painted robustness override (sensor-resolution weight plane;
    // applies to every trust kind, including 'none')
    const robustUp = uploadRobustnessPlanes(gpu, options.robustnessOverrides?.[f] ?? null, W, H, `robust-${f}`);
    if (robustUp) {
      applyRobustnessBlend(gpu, weightPlane, robustUp);
      robustUp.destroy();
    }

    accumulateW(aligned, weightPlane);
    for (const p of enclosed) p.buf.destroy();
    weightPlane.buf.destroy();
    aligned.buf.destroy();
    alignedPadded.buf.destroy();
    compPadded.buf.destroy();
    if (flow) flow.buf.destroy();
    await device.queue.onSubmittedWorkDone();
    const timings = {
      frame: f, reused: !!pre,
      prepareMs: 0, alignMs: 0,
      mergeMs: performance.now() - tf0, totalMs: performance.now() - tf0,
    };
    frameTimings.push(timings);
    onProgress?.({ stage: 'weighted-average', frame: f, total: nImages, timings });
  }

  // finalize: num/den -> mosaic f32 -> u16 (spatial pipeline's convert)
  const outF32 = new Plane(gpu.zeros('wa-out', W * H * 4), W, H);
  gpu.dispatch('wa_divide',
    [{ buffer: num.buf }, { buffer: den.buf }, { buffer: outF32.buf },
     { buffer: packUniforms(['i32', 'i32', 'u32', 'u32'], [W, H, 0, 0]) }], groups(W, H));
  num.buf.destroy(); den.buf.destroy();

  const whiteLevel = frames[0].whiteLevel > 0 ? frames[0].whiteLevel : 65535;
  const refBlack4 = gpu.storageFromData('wa-black4', new Float32Array(frames[0].blackLevel));
  const u16Plane = new Plane(gpu.zeros('wa-u16', W * H * 4), W, H);
  gpu.dispatch('convert_to_u16',
    [{ buffer: outF32.buf }, { buffer: refBlack4 }, { buffer: u16Plane.buf },
     { buffer: packUniforms(['i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'i32', 'i32'],
       [W, H, whiteLevel, 1, mosaic, 0, 0, W, H]) }], groups(W, H));
  refBlack4.destroy();
  outF32.buf.destroy();

  const raw = await gpu.readBack(u16Plane.buf, W * H * 4);
  u16Plane.buf.destroy();
  const u32 = new Uint32Array(raw);
  const pixels = new Uint16Array(W * H);
  for (let i = 0; i < pixels.length; i++) pixels[i] = u32[i];

  const totalMs = performance.now() - t0;
  return {
    width: W, height: H, pixels,
    timings: {
      prepareMs: 0, alignMergeMs: totalMs, alignMs: totalMs, mergeMs: totalMs,
      finalizeMs: 0, totalMs, frames: frameTimings,
    },
    noiseSd: spatialRef?.noiseSd,
    robustness: spatialRef ? spatialRobustnessFromNR(options.noiseReduction) : undefined,
  };
}

