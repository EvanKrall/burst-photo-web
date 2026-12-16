// CPU checks for the unified progress planner (src/progress.js): one
// monotonic bar across decode → inspection → merge → DNG → preview.

let failures = 0;
function check(name, cond, detail = '') {
  console.log(`${cond ? 'PASS' : 'FAIL'}  ${name}${detail ? ' — ' + detail : ''}`);
  if (!cond) failures++;
}
const near = (a, b, eps = 1e-9) => Math.abs(a - b) <= eps;

const { planProgressStages, stageFraction, mergeStageInner, inspectStageInner, zoomWorkFactor, mpScaleOf } =
  await import('../src/progress.js');

const est = {
  decodePerShot: 100, inspectPrep: 1000, inspectPerShot: 200,
  alignMergePerShot: 800, alignMergePerShotHQ: 3000, alignMergePerShotSR: 2000,
  alignMergePerShotLKR: 1200, dng: 600, preview: 400,
};

// contiguous tiling of [0,1], stage order decode<inspectPrep<inspect<alignMerge<dng<preview
{
  const s = planProgressStages({ nShots: 10, algorithm: 'fast', inspect: true, inspectPrep: true, estimates: est });
  const order = ['decode', 'inspectPrep', 'inspect', 'alignMerge', 'dng', 'preview'];
  check('stages tile [0,1] contiguously',
    near(s.decode[0], 0) && near(s.preview[1], 1)
    && order.every((k, i) => i === 0 || near(s[k][0], s[order[i - 1]][1])));
  check('weights follow estimates (decode 1000 of 1000+1000+2000+8000+600+400)',
    near(s.decode[1], 1000 / 13000) && near(s.alignMerge[1] - s.alignMerge[0], 8000 / 13000));
}
// no-inspection flows zero-weight the inspect stages but keep them defined
{
  const s = planProgressStages({ nShots: 10, algorithm: 'fast', inspect: false, inspectPrep: true, estimates: est });
  check('inspect stages zero-width when not inspecting',
    s.inspectPrep[0] === s.inspectPrep[1] && s.inspect[0] === s.inspect[1]
    && s.alignMerge[0] === s.decode[1]); // contiguous: no gap where inspection would have been
}
// zoom scaling: SR/LKR merge weight grows with zoom²-ish, fast/HQ unaffected
{
  const z1 = planProgressStages({ nShots: 10, algorithm: 'sr', zoom: 1, estimates: est });
  const z2 = planProgressStages({ nShots: 10, algorithm: 'sr', zoom: 2, estimates: est });
  const w = (s) => s.alignMerge[1] - s.alignMerge[0];
  // shares saturate near 1 when merge dominates; compare odds (share/(1-share) ∝ weight)
  check('SR zoom 2 widens the merge slice', (w(z2) / (1 - w(z2))) > (w(z1) / (1 - w(z1))) * 2,
    `${w(z1).toFixed(3)} -> ${w(z2).toFixed(3)}`);
  check('zoomWorkFactor(1) = 1, clamped range', near(zoomWorkFactor(1), 1) && zoomWorkFactor(9) === zoomWorkFactor(3));
  const f1 = planProgressStages({ nShots: 10, algorithm: 'hq', zoom: 1, estimates: est });
  const f2 = planProgressStages({ nShots: 10, algorithm: 'hq', zoom: 2, estimates: est });
  check('HQ ignores zoom', near(w(f1), w(f2)));
}
// MP scaling for dng/preview
{
  const small = planProgressStages({ nShots: 10, outMP: 2.4, estimates: est });
  const big = planProgressStages({ nShots: 10, outMP: 48, estimates: est });
  const dw = (s) => s.dng[1] - s.dng[0];
  check('dng slice scales with megapixels', dw(big) > dw(small) * 3, `${dw(small).toFixed(4)} -> ${dw(big).toFixed(4)}`);
  check('mpScaleOf clamps', near(mpScaleOf(null), 1) && near(mpScaleOf(24), 1) && mpScaleOf(0.1) === 0.2 && mpScaleOf(1000) === 3);
}
// stageFraction endpoints + clamping
{
  const s = planProgressStages({ nShots: 5, inspect: true, inspectPrep: true, estimates: est });
  check('stageFraction endpoints', near(stageFraction(s, 'decode', 0), 0) && near(stageFraction(s, 'preview', 1), 1));
  check('stageFraction clamps inner', near(stageFraction(s, 'decode', 7), s.decode[1]) && near(stageFraction(s, 'decode', -2), 0));
  check('stageFraction unknown stage -> 0', stageFraction(s, 'nope', 0.5) === 0);
}
// mergeStageInner: per-pipeline sequences fold into one monotonic pass
{
  const seq = (events) => events.map(mergeStageInner);
  const mono = (xs) => xs.every((x, i) => i === 0 || x >= xs[i - 1] - 1e-12);
  // frequency: align pass (9 frames), then merge iterations 1..4 (9 each)
  const freq = [
    ...Array.from({ length: 10 }, (_, f) => ({ stage: 'align', frame: f, total: 9 })),
    ...[1, 2, 3, 4].flatMap((it) => Array.from({ length: 10 }, (_, f) => ({ stage: `merge ${it}/4`, frame: f, total: 9 }))),
  ];
  const fi = seq(freq);
  check('frequency events monotonic, align ends at 0.2, ends at 1',
    mono(fi) && near(fi[9], 0.2) && near(fi[fi.length - 1], 1), JSON.stringify(fi.slice(0, 3)));
  // spatial per-frame
  const sp = seq([{ stage: 'prepare', frame: 0, total: 10 }, ...Array.from({ length: 9 }, (_, i) => ({ stage: 'align+merge', frame: i + 1, total: 10 })), { stage: 'accumulate-ref', frame: 10, total: 10 }]);
  check('spatial events monotonic to 1', mono(sp) && near(sp[sp.length - 1], 1));
  // SR: prepare / merge-ref / superres per frame
  const sr = seq([{ stage: 'prepare', frame: 0, total: 10 }, { stage: 'merge-ref', frame: 1, total: 10 },
    ...Array.from({ length: 9 }, (_, i) => ({ stage: 'superres', frame: i + 1, total: 10 }))]);
  check('SR events monotonic, prelude small', mono(sr) && sr[1] <= 0.06 && sr[sr.length - 1] > 0.9);
  // LKR: noise / coarse-align / per-tile jobs
  const lk = seq([{ stage: 'noise', frame: 0, total: 10 }, { stage: 'coarse-align', frame: 0, total: 10 },
    ...Array.from({ length: 5 }, (_, i) => ({ stage: 'lkr', frame: (i + 1) * 20, total: 100 }))]);
  check('LKR events monotonic, prelude ~12%', mono(lk) && near(lk[2], 0.12 + 0.88 * 0.2));
  // striped wrappers report band fractions as align+merge
  check('striped band event maps by band fraction', near(mergeStageInner({ stage: 'align+merge', frame: 3, total: 8 }), 3 / 8));
  check('degenerate events clamp', near(mergeStageInner({ stage: 'align+merge', frame: 99, total: 0 }), 1)
    && near(mergeStageInner(null), 0));
}
// whole-process simulation: decode -> prep -> inspect -> merge(freq) -> dng -> preview is monotonic
{
  const s = planProgressStages({ nShots: 10, algorithm: 'hq', inspect: true, inspectPrep: true, estimates: est });
  const points = [
    stageFraction(s, 'decode', 0.5),
    stageFraction(s, 'decode', 1),
    stageFraction(s, 'inspectPrep', 0.4),
    stageFraction(s, 'inspect', 0.5),
    stageFraction(s, 'inspect', 1),
    stageFraction(s, 'alignMerge', mergeStageInner({ stage: 'align', frame: 9, total: 9 })),
    stageFraction(s, 'alignMerge', mergeStageInner({ stage: 'merge 2/4', frame: 9, total: 9 })),
    stageFraction(s, 'alignMerge', 1),
    stageFraction(s, 'dng', 0.5),
    stageFraction(s, 'dng', 1),
    stageFraction(s, 'preview', 1),
  ];
  check('whole-process fractions monotonic 0->1',
    points.every((x, i) => i === 0 || x >= points[i - 1] - 1e-12) && near(points[points.length - 1], 1),
    points.map((x) => x.toFixed(3)).join(' '));
}

// inspectStageInner: trial first (~35%), then main alignment
{
  const xs = [
    inspectStageInner({ stage: 'ref-trial', frame: 0, total: 10 }),
    inspectStageInner({ stage: 'ref-trial', frame: 10, total: 10 }),
    inspectStageInner({ stage: 'ref-trial-done' }),
    inspectStageInner({ stage: 'align', frame: 0, total: 9 }),
    inspectStageInner({ stage: 'align', frame: 9, total: 9 }),
  ];
  check('inspectStageInner trial->align monotonic to 1',
    xs.every((x, i) => i === 0 || x >= xs[i - 1] - 1e-12) && near(xs[0], 0) && near(xs[1], 0.35) && near(xs[4], 1),
    xs.map((x) => x.toFixed(2)).join(' '));
}

console.log(failures === 0 ? '\nAll progress checks passed.' : `\n${failures} progress check(s) FAILED`);
process.exit(failures ? 1 : 0);
