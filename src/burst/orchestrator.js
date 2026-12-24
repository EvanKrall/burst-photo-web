// Composable merge orchestrator (REFACTOR-COMPOSABLE-MERGE.md phase 4).
//
// A *plan* names the three composable choices — alignment provider, trust
// provider, merge operator — plus the output domain. The four historical
// algorithms are presets (bit-identical dispatch to the original entry
// points); hybrids are plans that mix stages, validated against the
// compatibility rules in validatePlan (see the report §5 for the matrix and
// why every rule exists: CFA phase under float warps, pairwise-vs-global
// normalization, multi-role frequency mismatch, closed-loop LKR trust).

import { alignMergeSpatial, alignMergeSpatialStreaming } from '../pipeline.js';
import { alignMergeFrequencyDomain } from '../merge_frequency.js';
import { alignMergeSuperres } from '../merge_superres.js';
import { alignMergeLkr } from '../merge_lkreloaded.js';
import { alignMergeWeightedAverage } from './mergeWeightedAverage.js';
import { computeRoundedRefinedGrids, computeEdgePriorGrids } from './align.js';
import { computeSlimSamEmbGrids } from '../slimsam_align.js';

export const ALIGNERS = ['pyramid', 'pyramid+srLK', 'pyramid+gnRefine', 'pyramid+affineLocal', 'pyramid+globalAffine', 'pyramid+affineSeed', 'pyramid+edgePrior', 'pyramid+slimsamEmb'];
export const TRUSTS = ['spatial', 'freqMismatch', 'srRhat', 'lkrIterative', 'none'];
export const MERGES = ['spatial-pairwise', 'freq-wiener', 'sr-gather', 'lkr-hqs', 'weighted-average'];
export const OUTPUTS = ['mosaic', 'linearRGB'];

// Output domain each merge operator produces (the operator determines it;
// crossing domains needs a demosaic/remosaic adapter and is rejected).
const MERGE_OUTPUT = {
  'spatial-pairwise': 'mosaic',
  'freq-wiener': 'mosaic',
  'sr-gather': 'linearRGB',
  'lkr-hqs': 'linearRGB',
  'weighted-average': 'mosaic',
};
// sr-gather accepts any (fractional) zoom in range; the others are
// integer-only (their output grids are sensor-aligned by construction).
const MERGE_ZOOM = {
  'spatial-pairwise': [1, 1],
  'freq-wiener': [1, 1],
  'sr-gather': [1, 3],
  'lkr-hqs': [1, 2],
  'weighted-average': [1, 1],
};
// Float fields (sub-pixel refined grids): gather/forward-model merges
// consume them directly; materializing merges (spatial-pairwise,
// freq-wiener) consume them rounded to the nearest integer level-0 grid
// (computeRoundedRefinedGrids in mergeBurst — CFA-phase safe, residual
// ≤ mosaic/2 sensor px discarded; fine on Bayer, coarse on X-Trans).
const FLOAT_ALIGNERS = ['pyramid+srLK', 'pyramid+gnRefine'];
const FLOAT_OK_MERGES = ['sr-gather', 'lkr-hqs', 'weighted-average', 'spatial-pairwise', 'freq-wiener'];

/**
 * A preset plan for one of the UI's algorithm values:
 * fast | hq | sr (any zoom 1-3) | lkr (zoom 1-2). Pure data, no GPU work.
 */
export function planForAlgorithm(algorithm, zoom = 1) {
  switch (algorithm) {
    case 'fast':
      return { algorithm, align: 'pyramid', trust: 'spatial', merge: 'spatial-pairwise', output: 'mosaic', zoom: 1 };
    case 'hq':
      return { algorithm, align: 'pyramid', trust: 'freqMismatch', merge: 'freq-wiener', output: 'mosaic', zoom: 1 };
    case 'sr':
      return { algorithm, align: 'pyramid+srLK', trust: 'srRhat', merge: 'sr-gather', output: 'linearRGB', zoom: Math.max(1, Math.min(3, zoom || 1)) };
    case 'lkr':
      return { algorithm, align: 'pyramid+affineLocal', trust: 'lkrIterative', merge: 'lkr-hqs', output: 'linearRGB', zoom: Math.max(1, Math.min(2, zoom || 1)) };
    default:
      throw new Error(`planForAlgorithm: unknown algorithm '${algorithm}'`);
  }
}

export const PRESETS = Object.freeze({
  fast: planForAlgorithm('fast'),
  hq: planForAlgorithm('hq'),
  sr1: planForAlgorithm('sr', 1),
  sr14: planForAlgorithm('sr', 1.4),
  sr15: planForAlgorithm('sr', 1.5),
  sr2: planForAlgorithm('sr', 2),
  sr3: planForAlgorithm('sr', 3),
  lk1: planForAlgorithm('lkr', 1),
  lk2: planForAlgorithm('lkr', 2),
});

/**
 * Validate a plan against the compatibility matrix. Throws with the reason
 * (and, where useful, the adapter that would make it valid). Stage names a
 * merge operator has not yet been taught to consume are intrinsic to it
 * (e.g. freq-wiener's mismatch is computed by its own driver, lkr-hqs's
 * trust/motion are closed-loop) — those combinations must use the
 * operator's native trust, which the preset does.
 */
export function validatePlan(plan) {
  if (!plan || typeof plan !== 'object') throw new Error('validatePlan: plan must be an object');
  const { align, trust, merge, output, zoom = 1 } = plan;
  if (!ALIGNERS.includes(align)) throw new Error(`unknown aligner '${align}' (known: ${ALIGNERS.join(', ')})`);
  if (!TRUSTS.includes(trust)) throw new Error(`unknown trust provider '${trust}' (known: ${TRUSTS.join(', ')})`);
  if (!MERGES.includes(merge)) throw new Error(`unknown merge operator '${merge}' (known: ${MERGES.join(', ')})`);
  if (!OUTPUTS.includes(output)) throw new Error(`unknown output domain '${output}' (known: ${OUTPUTS.join(', ')})`);
  if (MERGE_OUTPUT[merge] !== output) {
    throw new Error(`merge '${merge}' produces ${MERGE_OUTPUT[merge]} output, not '${output}' (cross-domain plans need a demosaic/remosaic adapter)`);
  }
  const [zLo, zHi] = MERGE_ZOOM[merge];
  const fractionalZoom = merge === 'sr-gather';
  if (!Number.isFinite(zoom) || zoom < zLo || zoom > zHi || (!fractionalZoom && !Number.isInteger(zoom))) {
    throw new Error(`merge '${merge}' supports zoom ${zLo}..${zHi}${fractionalZoom ? ' (any value)' : ' (integer)'}, got ${zoom}`);
  }
  if (FLOAT_ALIGNERS.includes(align) && !FLOAT_OK_MERGES.includes(merge)) {
    throw new Error(`aligner '${align}' produces a float field, which cannot drive '${merge}' (materializing it on the mosaic plane mixes CFA colors); use 'pyramid', or a gather/forward-model merge`);
  }
  // Intrinsic-stage rules: these operators compute their trust (and, for
  // freq, confirm the mismatch chain) internally — a foreign trust name is
  // only meaningful once the operator grows an injection port (phase 5/6).
  if (merge === 'weighted-average') {
    if (trust === 'lkrIterative') {
      throw new Error(`trust 'lkrIterative' is closed-loop inside the LKR solver and cannot feed 'weighted-average' (use a finished solve's pooled weights via a two-pass hybrid, or spatial/freqMismatch/srRhat)`);
    }
    if (align === 'pyramid+gnRefine') {
      throw new Error(`aligner 'pyramid+gnRefine' is not yet supported by 'weighted-average' (its packed warp consumes srLK flow); use 'pyramid+srLK'`);
    }
    return plan;
  }
  const nativeTrust = { 'spatial-pairwise': 'spatial', 'freq-wiener': 'freqMismatch', 'sr-gather': 'srRhat', 'lkr-hqs': 'lkrIterative' }[merge];
  if (trust !== nativeTrust && trust !== 'none') {
    throw new Error(`merge '${merge}' consumes its intrinsic trust '${nativeTrust}', not '${trust}' (foreign trust injection is not implemented for this operator yet)`);
  }
  // 'pyramid+affineLocal' / 'pyramid+globalAffine' are sampled back onto
  // the alignment grid for every merge: rounded integer grids for
  // spatial/freq/SR-seed, packed float warp for weighted-average, and the
  // solver's own seed for lkr-hqs.
  return plan;
}

/**
 * Run one burst under a plan. Dispatches to the operator entry points with
 * the caller's options (tileSize/searchDistance/noiseReduction/prealigned/
 * zoom override, onProgress); the returned result gains `plan` (the
 * validated descriptor, recorded in mergeContext by the caller).
 */
export async function mergeBurst(gpu, frames, plan, options = {}, onProgress) {
  validatePlan(plan);
  const opts = { ...options, zoom: plan.zoom ?? options.zoom ?? 1, plan };
  // 'pyramid+edgePrior': fresh pyramid searches with the dense edge prior
  // active at every level, computed once here and fed to every operator via
  // its prealigned path (integer level-0 grids, CFA-phase safe — behaves
  // exactly like 'pyramid' downstream). The edge map (SlimSAM/depth, frame
  // fractions of frames[0]) is the caller's; a caller-supplied prealigned
  // set (e.g. an edge-prior inspection) takes precedence and is used as-is.
  if (plan.align === 'pyramid+edgePrior' && !opts.prealigned) {
    opts.prealigned = await computeEdgePriorGrids(gpu, frames, {
      tileSize: options.tileSize ?? 32,
      searchDistance: options.searchDistance ?? 64,
      edgeMap: options.edgeMap ?? null,
      strength: options.edgePriorStrength ?? 3,
      onProgress,
    });
  }
  // 'pyramid+slimsamEmb': fresh pyramid searches scoring the coarsest levels
  // by SlimSAM embedding cosine distance (integer level-0 grids, fed to every
  // operator via its prealigned path exactly like the edge prior). Fields are
  // encoded here (sequentially, frames[0] is the reference) unless the caller
  // supplies options.slimSamEmbFields; any failure falls back to the plain
  // pyramid search rather than failing the merge.
  if (plan.align === 'pyramid+slimsamEmb' && !opts.prealigned) {
    try {
      opts.prealigned = await computeSlimSamEmbGrids(gpu, frames, {
        tileSize: options.tileSize ?? 32,
        searchDistance: options.searchDistance ?? 64,
        embeddingFields: options.slimSamEmbFields ?? null,
        embeddingLevels: options.slimSamEmbLevels ?? 3,
        onProgress,
      });
    } catch (err) {
      console.warn('SlimSAM embedding alignment failed (falling back to the plain pyramid):', err?.stack ?? err);
      opts.prealigned = null;
    }
  }
  // 'pyramid+affineSeed': global affine first (coarse-seeded), then a
  // shallow pyramid search seeded per-tile from it — searchDistance is
  // residual capture on top of the affine. Integer level-0 grids, fed to
  // every operator via its prealigned path exactly like the edge prior.
  if (plan.align === 'pyramid+affineSeed') {
    opts.prealigned = await computeRoundedRefinedGrids(gpu, frames, {
      align: plan.align,
      tileSize: options.tileSize ?? 32,
      searchDistance: options.searchDistance ?? 64,
      prealigned: options.prealigned ?? null,
      meshAlphaGrid: options.meshAlphaGrid ?? null,
    });
  }
  let result;
  switch (plan.merge) {
    case 'spatial-pairwise':
    case 'freq-wiener': {
      // Float aligner -> round to integer level-0 grids and feed the
      // operator's prealigned path (bit-identical warp/trust/merge).
      let opOpts = opts;
      if (FLOAT_ALIGNERS.includes(plan.align) || plan.align === 'pyramid+affineLocal' || plan.align === 'pyramid+globalAffine') {
        opOpts = {
          ...opts,
          prealigned: await computeRoundedRefinedGrids(gpu, frames, {
            align: plan.align,
            tileSize: options.tileSize ?? 32,
            searchDistance: options.searchDistance ?? 64,
            prealigned: options.prealigned ?? null,
            meshAlphaGrid: options.meshAlphaGrid ?? null,
          }),
        };
      }
      result = plan.merge === 'spatial-pairwise' && opts.frameLoader && plan.align === 'pyramid' && !opts.prealigned
        ? await alignMergeSpatialStreaming(gpu, frames, opts.frameLoader, opOpts, onProgress)
        : plan.merge === 'spatial-pairwise'
          ? await alignMergeSpatial(gpu, frames, opOpts, onProgress)
          : await alignMergeFrequencyDomain(gpu, frames, opOpts, onProgress);
      break;
    }
    case 'sr-gather': {
      // affineLocal/globalAffine seed SR via rounded sampled grids (then
      // its usual int->float conversion + LK polish); other aligner labels
      // alias to the operator's native pyramid+srLK pipeline.
      let opOpts = opts;
      if (plan.align === 'pyramid+affineLocal' || plan.align === 'pyramid+globalAffine') {
        opOpts = {
          ...opts,
          prealigned: await computeRoundedRefinedGrids(gpu, frames, {
            align: plan.align,
            tileSize: options.tileSize ?? 32,
            searchDistance: options.searchDistance ?? 64,
            prealigned: options.prealigned ?? null,
            meshAlphaGrid: options.meshAlphaGrid ?? null,
          }),
        };
      }
      result = await alignMergeSuperres(gpu, frames, opOpts, onProgress);
      break;
    }
    case 'lkr-hqs': {
      // globalAffine seeds the solver through its prealigned path: the
      // rounded sampled grid's affine decomposition is the one global
      // transform, with only rounding-scale local residuals.
      let opOpts = opts;
      if (plan.align === 'pyramid+globalAffine') {
        opOpts = {
          ...opts,
          prealigned: await computeRoundedRefinedGrids(gpu, frames, {
            align: plan.align,
            tileSize: options.tileSize ?? 32,
            searchDistance: options.searchDistance ?? 64,
            prealigned: options.prealigned ?? null,
            meshAlphaGrid: options.meshAlphaGrid ?? null,
          }),
        };
      }
      result = await alignMergeLkr(gpu, frames, opOpts, onProgress);
      break;
    }
    case 'weighted-average':
      result = await alignMergeWeightedAverage(gpu, frames, opts, onProgress);
      break;
    default:
      throw new Error(`mergeBurst: unimplemented merge operator '${plan.merge}'`);
  }
  return { ...result, plan: { ...plan } };
}

/**
 * Build (and validate) a custom plan from UI stage selects. Output domain
 * follows the merge operator. Throws the validatePlan reason on invalid
 * combinations — callers surface it verbatim.
 */
export function makePlan({ align, trust, merge, zoom = 1, algorithm = 'custom' } = {}) {
  return validatePlan({ algorithm, align, trust, merge, output: MERGE_OUTPUT[merge], zoom });
}
