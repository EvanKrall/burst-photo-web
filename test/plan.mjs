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

// rejections (the §5 matrix)
check('valid (rounded): srLK float -> spatial-pairwise',
  makePlan({ align: 'pyramid+srLK', trust: 'spatial', merge: 'spatial-pairwise' }).merge === 'spatial-pairwise');
check('valid (rounded): gnRefine float -> freq-wiener',
  makePlan({ align: 'pyramid+gnRefine', trust: 'freqMismatch', merge: 'freq-wiener' }).merge === 'freq-wiener');
check('reject: lkrIterative (closed-loop) feeding weighted-average',
  throws(() => makePlan({ align: 'pyramid', trust: 'lkrIterative', merge: 'weighted-average' })));
check('reject: gnRefine float not yet supported by weighted-average',
  throws(() => makePlan({ align: 'pyramid+gnRefine', trust: 'spatial', merge: 'weighted-average' })));
check('valid (sampled): affineLocal -> spatial-pairwise / freq-wiener / sr-gather / weighted-average',
  makePlan({ align: 'pyramid+affineLocal', trust: 'spatial', merge: 'spatial-pairwise' }).merge === 'spatial-pairwise'
  && makePlan({ align: 'pyramid+affineLocal', trust: 'freqMismatch', merge: 'freq-wiener' }).merge === 'freq-wiener'
  && makePlan({ align: 'pyramid+affineLocal', trust: 'srRhat', merge: 'sr-gather' }).merge === 'sr-gather'
  && makePlan({ align: 'pyramid+affineLocal', trust: 'spatial', merge: 'weighted-average' }).merge === 'weighted-average');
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
