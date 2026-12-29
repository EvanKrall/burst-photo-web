// CPU checks for the composable merge plans (src/burst/orchestrator.js):
// presets reconstruct the four algorithms, validation enforces the
// compatibility matrix (REFACTOR-COMPOSABLE-MERGE.md §5).

let failures = 0;
function check(name, cond, detail = '') {
  console.log(`${cond ? 'PASS' : 'FAIL'}  ${name}${detail ? ' — ' + detail : ''}`);
  if (!cond) failures++;
}
function throws(fn) {
  try { fn(); return false; } catch { return true; }
}

const { PRESETS, planForAlgorithm, validatePlan, makePlan } =
  await import('../src/burst/orchestrator.js');
const { srRobustTFromNR } = await import('../src/burst/trust.js');

// presets
check('preset fast = pyramid + spatial + spatial-pairwise/mosaic',
  PRESETS.fast.align === 'pyramid' && PRESETS.fast.trust === 'spatial'
  && PRESETS.fast.merge === 'spatial-pairwise' && PRESETS.fast.output === 'mosaic');
check('preset hq = pyramid + freqMismatch + freq-wiener/mosaic',
  PRESETS.hq.trust === 'freqMismatch' && PRESETS.hq.merge === 'freq-wiener' && PRESETS.hq.output === 'mosaic');
check('preset sr2 zoom scaling + sr-gather/linearRGB',
  PRESETS.sr2.zoom === 2 && PRESETS.sr2.merge === 'sr-gather' && PRESETS.sr2.output === 'linearRGB'
  && PRESETS.sr2.align === 'pyramid+srLK' && PRESETS.sr2.trust === 'srRhat');
check('preset sr15 fractional zoom + sr-gather/linearRGB',
  PRESETS.sr15.zoom === 1.5 && PRESETS.sr15.merge === 'sr-gather' && PRESETS.sr15.output === 'linearRGB');
check('planForAlgorithm sr passes fractional zoom through (clamped to 1..3)',
  planForAlgorithm('sr', 1.5).zoom === 1.5 && planForAlgorithm('sr', 1.37).zoom === 1.37
  && planForAlgorithm('sr', 0.5).zoom === 1);
check('preset lk1 = affineLocal seed + lkrIterative + lkr-hqs/linearRGB',
  PRESETS.lk1.align === 'pyramid+affineLocal' && PRESETS.lk1.trust === 'lkrIterative'
  && PRESETS.lk1.merge === 'lkr-hqs' && PRESETS.lk1.output === 'linearRGB');
for (const [name, plan] of Object.entries(PRESETS)) {
  check(`preset ${name} validates`, validatePlan({ ...plan }) === plan || validatePlan({ ...plan }).merge === plan.merge);
}
check('planForAlgorithm sr clamps zoom to 3', planForAlgorithm('sr', 9).zoom === 3);
check('planForAlgorithm lkr clamps zoom to 2', planForAlgorithm('lkr', 9).zoom === 2);
check('planForAlgorithm unknown throws', throws(() => planForAlgorithm('nope')));

// valid hybrids
check('hybrid: srLK float + freq trust + weighted-average validates',
  makePlan({ align: 'pyramid+srLK', trust: 'freqMismatch', merge: 'weighted-average' }).output === 'mosaic');
check('hybrid: int pyramid + srRhat trust + weighted-average validates',
  makePlan({ align: 'pyramid', trust: 'srRhat', merge: 'weighted-average' }).merge === 'weighted-average');
check('hybrid: pyramid + none trust + weighted-average validates',
  makePlan({ align: 'pyramid', trust: 'none', merge: 'weighted-average' }).trust === 'none');
check('preset-equivalent custom plan validates',
  makePlan({ align: 'pyramid', trust: 'spatial', merge: 'spatial-pairwise' }).output === 'mosaic');
check('valid: edgePrior integer aligner feeds every merge operator',
  makePlan({ align: 'pyramid+edgePrior', trust: 'spatial', merge: 'spatial-pairwise' }).merge === 'spatial-pairwise'
  && makePlan({ align: 'pyramid+edgePrior', trust: 'srRhat', merge: 'sr-gather' }).merge === 'sr-gather'
  && makePlan({ align: 'pyramid+edgePrior', trust: 'none', merge: 'weighted-average' }).merge === 'weighted-average');
check('valid: slimsamEmb integer aligner feeds every merge operator',
  makePlan({ align: 'pyramid+slimsamEmb', trust: 'spatial', merge: 'spatial-pairwise' }).merge === 'spatial-pairwise'
  && makePlan({ align: 'pyramid+slimsamEmb', trust: 'srRhat', merge: 'sr-gather' }).merge === 'sr-gather'
  && makePlan({ align: 'pyramid+slimsamEmb', trust: 'none', merge: 'weighted-average' }).merge === 'weighted-average');

// SlimSAM embedding helpers (src/slimsam_align.js + resample in burst/align.js)
{
  const { extractEmbeddingTokens, projectEmbeddingTokens } = await import('../src/slimsam_align.js');
  const { resampleEmbeddingField } = await import('../src/burst/align.js');
  // NCHW [1,2,2,2]: ch0 = [[1,2],[3,4]], ch1 = [[5,6],[7,8]]; reshaped [1024,512]
  // keeps only the left token column (grid 1x2).
  const ext = extractEmbeddingTokens({
    device: 'test', reshaped: [1024, 512],
    embeddings: { image_embeddings: { dims: [1, 2, 2, 2], data: Float32Array.from([1, 2, 3, 4, 5, 6, 7, 8]) } },
  });
  check('extractEmbeddingTokens: valid-region crop + token-major layout',
    ext.gridW === 1 && ext.gridH === 2 && ext.D === 2
    && [...ext.tokens].join(',') === '1,5,3,7', JSON.stringify({ gridW: ext.gridW, gridH: ext.gridH, tokens: [...ext.tokens] }));
  const proj = projectEmbeddingTokens(ext.tokens, ext.N, ext.D, { outDims: 4 });
  const proj2 = projectEmbeddingTokens(ext.tokens, ext.N, ext.D, { outDims: 4 });
  const norms = [0, 1].map((n) => Math.hypot(...proj.subarray(n * 4, n * 4 + 4)));
  check('projectEmbeddingTokens: deterministic, unit-normalized rows',
    proj.length === 8 && proj.every((v, i) => v === proj2[i]) && norms.every((v) => Math.abs(v - 1) < 1e-6),
    `norms=${norms.map((v) => v.toFixed(4)).join(',')}`);
  // 2x1 field [1,0] | [0,1] resampled to 4x1 over a 2x1 frame: every sample
  // must stay unit-normalized, with the ends dominated by their own token.
  const rs = resampleEmbeddingField(
    { data: Float32Array.from([1, 0, 0, 1]), width: 2, height: 1, channels: 2 },
    4, 1, { cumDownscale: 1, padX: 0, padY: 0, frameW: 2, frameH: 1 });
  const rsNorms = [0, 1, 2, 3].map((i) => Math.hypot(rs[2 * i], rs[2 * i + 1]));
  check('resampleEmbeddingField: shape + unit norms + end dominance',
    rs.length === 8 && rsNorms.every((v) => Math.abs(v - 1) < 1e-6)
    && rs[0] > 0.8 && rs[7] > 0.8,
    `norms=${rsNorms.map((v) => v.toFixed(3)).join(',')} ends=${rs[0].toFixed(2)}/${rs[7].toFixed(2)}`);
}

// rejections (the §5 matrix)
check('valid (rounded): srLK float -> spatial-pairwise',
  makePlan({ align: 'pyramid+srLK', trust: 'spatial', merge: 'spatial-pairwise' }).merge === 'spatial-pairwise');
check('valid (rounded): gnRefine float -> freq-wiener',
  makePlan({ align: 'pyramid+gnRefine', trust: 'freqMismatch', merge: 'freq-wiener' }).merge === 'freq-wiener');
check('valid (float): probLK -> spatial-pairwise / freq-wiener / sr-gather / weighted-average / lkr-hqs + affineFirst',
  makePlan({ align: 'pyramid+probLK', trust: 'spatial', merge: 'spatial-pairwise' }).merge === 'spatial-pairwise'
  && makePlan({ align: 'pyramid+probLK', trust: 'freqMismatch', merge: 'freq-wiener' }).merge === 'freq-wiener'
  && makePlan({ align: 'pyramid+probLK', trust: 'srRhat', merge: 'sr-gather' }).merge === 'sr-gather'
  && makePlan({ align: 'pyramid+probLK', trust: 'spatial', merge: 'weighted-average' }).merge === 'weighted-average'
  && makePlan({ align: 'pyramid+probLK', trust: 'lkrIterative', merge: 'lkr-hqs' }).merge === 'lkr-hqs'
  && makePlan({ align: 'pyramid+probLK', trust: 'srRhat', merge: 'sr-gather', affineFirst: true }).affineFirst === true);
check('valid (float): temporalPrior -> spatial-pairwise / freq-wiener / sr-gather / weighted-average / lkr-hqs',
  makePlan({ align: 'pyramid+temporalPrior', trust: 'spatial', merge: 'spatial-pairwise' }).merge === 'spatial-pairwise'
  && makePlan({ align: 'pyramid+temporalPrior', trust: 'freqMismatch', merge: 'freq-wiener' }).merge === 'freq-wiener'
  && makePlan({ align: 'pyramid+temporalPrior', trust: 'srRhat', merge: 'sr-gather' }).merge === 'sr-gather'
  && makePlan({ align: 'pyramid+temporalPrior', trust: 'spatial', merge: 'weighted-average' }).merge === 'weighted-average'
  && makePlan({ align: 'pyramid+temporalPrior', trust: 'lkrIterative', merge: 'lkr-hqs' }).merge === 'lkr-hqs');
check('valid: temporalPrior + affineFirst (innovation form: affine carries global motion, chain prior penalizes flow-A residual)',
  makePlan({ align: 'pyramid+temporalPrior', trust: 'spatial', merge: 'spatial-pairwise', affineFirst: true }).affineFirst === true
  && makePlan({ align: 'pyramid+temporalPrior', trust: 'srRhat', merge: 'sr-gather', affineFirst: true }).affineFirst === true
  && makePlan({ align: 'pyramid+temporalPrior', trust: 'spatial', merge: 'weighted-average', affineFirst: true }).affineFirst === true);
check('reject: lkrIterative (closed-loop) feeding weighted-average',
  throws(() => makePlan({ align: 'pyramid', trust: 'lkrIterative', merge: 'weighted-average' })));
check('reject: gnRefine float not yet supported by weighted-average',
  throws(() => makePlan({ align: 'pyramid+gnRefine', trust: 'spatial', merge: 'weighted-average' })));
check('valid (sampled): affineLocal -> spatial-pairwise / freq-wiener / sr-gather / weighted-average',
  makePlan({ align: 'pyramid+affineLocal', trust: 'spatial', merge: 'spatial-pairwise' }).merge === 'spatial-pairwise'
  && makePlan({ align: 'pyramid+affineLocal', trust: 'freqMismatch', merge: 'freq-wiener' }).merge === 'freq-wiener'
  && makePlan({ align: 'pyramid+affineLocal', trust: 'srRhat', merge: 'sr-gather' }).merge === 'sr-gather'
  && makePlan({ align: 'pyramid+affineLocal', trust: 'spatial', merge: 'weighted-average' }).merge === 'weighted-average');
check('valid (sampled): globalAffine -> spatial-pairwise / freq-wiener / sr-gather / weighted-average / lkr-hqs',
  makePlan({ align: 'pyramid+globalAffine', trust: 'spatial', merge: 'spatial-pairwise' }).merge === 'spatial-pairwise'
  && makePlan({ align: 'pyramid+globalAffine', trust: 'freqMismatch', merge: 'freq-wiener' }).merge === 'freq-wiener'
  && makePlan({ align: 'pyramid+globalAffine', trust: 'srRhat', merge: 'sr-gather' }).merge === 'sr-gather'
  && makePlan({ align: 'pyramid+globalAffine', trust: 'spatial', merge: 'weighted-average' }).merge === 'weighted-average'
  && makePlan({ align: 'pyramid+globalAffine', trust: 'lkrIterative', merge: 'lkr-hqs' }).merge === 'lkr-hqs');
check('valid: affineSeedGPU integer aligner feeds every merge operator',
  makePlan({ align: 'pyramid+affineSeedGPU', trust: 'spatial', merge: 'spatial-pairwise' }).merge === 'spatial-pairwise'
  && makePlan({ align: 'pyramid+affineSeedGPU', trust: 'freqMismatch', merge: 'freq-wiener' }).merge === 'freq-wiener'
  && makePlan({ align: 'pyramid+affineSeedGPU', trust: 'srRhat', merge: 'sr-gather' }).merge === 'sr-gather'
  && makePlan({ align: 'pyramid+affineSeedGPU', trust: 'spatial', merge: 'weighted-average' }).merge === 'weighted-average'
  && makePlan({ align: 'pyramid+affineSeedGPU', trust: 'lkrIterative', merge: 'lkr-hqs' }).merge === 'lkr-hqs');
check('valid: affineFirst applies to every pyramid-beginning aligner',
  makePlan({ align: 'pyramid', trust: 'spatial', merge: 'spatial-pairwise', affineFirst: true }).affineFirst === true
  && makePlan({ align: 'pyramid+srLK', trust: 'srRhat', merge: 'sr-gather', affineFirst: true }).affineFirst === true
  && makePlan({ align: 'pyramid+gnRefine', trust: 'freqMismatch', merge: 'freq-wiener', affineFirst: true }).affineFirst === true
  && makePlan({ align: 'pyramid+affineLocal', trust: 'spatial', merge: 'weighted-average', affineFirst: true }).affineFirst === true
  && makePlan({ align: 'pyramid+globalAffine', trust: 'spatial', merge: 'weighted-average', affineFirst: true }).affineFirst === true
  && makePlan({ align: 'pyramid+edgePrior', trust: 'spatial', merge: 'spatial-pairwise', affineFirst: true }).affineFirst === true
  && makePlan({ align: 'pyramid+temporalPrior', trust: 'spatial', merge: 'spatial-pairwise', affineFirst: true }).affineFirst === true
  && makePlan({ align: 'pyramid+slimsamEmb', trust: 'spatial', merge: 'spatial-pairwise', affineFirst: true }).affineFirst === true);
check('reject: affineFirst redundant on affineSeed aligners',
  throws(() => makePlan({ align: 'pyramid+affineSeed', trust: 'spatial', merge: 'spatial-pairwise', affineFirst: true }))
  && throws(() => makePlan({ align: 'pyramid+affineSeedGPU', trust: 'spatial', merge: 'spatial-pairwise', affineFirst: true })));
check('srRobustTFromNR: inverse mapping around the NR 13 anchor',
  Math.abs(srRobustTFromNR(13) - 0.12) < 1e-12
  && Math.abs(srRobustTFromNR(0) - 0.12 * 2 ** 1.3) < 1e-12
  && Math.abs(srRobustTFromNR(23) - 0.12 * 2 ** -1) < 1e-12
  && srRobustTFromNR(23) < srRobustTFromNR(13) && srRobustTFromNR(13) < srRobustTFromNR(0)
  && srRobustTFromNR(undefined) === 0.12 && srRobustTFromNR(99) === srRobustTFromNR(23));
check('valid: affineSeed integer aligner feeds every merge operator',
  makePlan({ align: 'pyramid+affineSeed', trust: 'spatial', merge: 'spatial-pairwise' }).merge === 'spatial-pairwise'
  && makePlan({ align: 'pyramid+affineSeed', trust: 'freqMismatch', merge: 'freq-wiener' }).merge === 'freq-wiener'
  && makePlan({ align: 'pyramid+affineSeed', trust: 'srRhat', merge: 'sr-gather' }).merge === 'sr-gather'
  && makePlan({ align: 'pyramid+affineSeed', trust: 'spatial', merge: 'weighted-average' }).merge === 'weighted-average'
  && makePlan({ align: 'pyramid+affineSeed', trust: 'lkrIterative', merge: 'lkr-hqs' }).merge === 'lkr-hqs');
check('reject: foreign trust into sr-gather (no injection port yet)',
  throws(() => makePlan({ align: 'pyramid+srLK', trust: 'spatial', merge: 'sr-gather' })));
check('reject: foreign trust into freq-wiener (multi-role mismatch)',
  throws(() => makePlan({ align: 'pyramid', trust: 'srRhat', merge: 'freq-wiener' })));
check('reject: zoom out of operator range',
  throws(() => makePlan({ align: 'pyramid+srLK', trust: 'srRhat', merge: 'sr-gather', zoom: 4 })));
check('valid: sr-gather accepts fractional zoom anywhere in 1..3',
  makePlan({ align: 'pyramid+srLK', trust: 'srRhat', merge: 'sr-gather', zoom: 1.4 }).zoom === 1.4
  && makePlan({ align: 'pyramid+srLK', trust: 'srRhat', merge: 'sr-gather', zoom: 2.71 }).zoom === 2.71);
check('reject: fractional zoom below 1 / NaN for sr-gather',
  throws(() => makePlan({ align: 'pyramid+srLK', trust: 'srRhat', merge: 'sr-gather', zoom: 0.9 }))
  && throws(() => makePlan({ align: 'pyramid+srLK', trust: 'srRhat', merge: 'sr-gather', zoom: NaN })));
check('reject: fractional zoom for integer-only operators (lkr-hqs)',
  throws(() => makePlan({ align: 'pyramid+affineLocal', trust: 'lkrIterative', merge: 'lkr-hqs', zoom: 1.5 })));
check('reject: weighted-average zoom > 1',
  throws(() => makePlan({ align: 'pyramid', trust: 'spatial', merge: 'weighted-average', zoom: 2 })));
check('reject: output domain mismatching the operator',
  throws(() => validatePlan({ align: 'pyramid', trust: 'spatial', merge: 'spatial-pairwise', output: 'linearRGB', zoom: 1 })));
check('reject: unknown stage names',
  throws(() => makePlan({ align: 'nope', trust: 'spatial', merge: 'weighted-average' }))
  && throws(() => makePlan({ align: 'pyramid', trust: 'nope', merge: 'weighted-average' }))
  && throws(() => makePlan({ align: 'pyramid', trust: 'spatial', merge: 'nope' })));

console.log(failures === 0 ? '\nAll plan checks passed.' : `\n${failures} plan check(s) FAILED`);
process.exit(failures ? 1 : 0);
