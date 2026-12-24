// CPU checks for the global affine aligner (src/burst/globalAffine.js):
// one ref->comp affine per frame, estimated coarse-to-fine with robust
// Gauss-Newton on guide planes.

let failures = 0;
function check(name, cond, detail = '') {
  console.log(`${cond ? 'PASS' : 'FAIL'}  ${name}${detail ? ' — ' + detail : ''}`);
  if (!cond) failures++;
}

const { estimateGlobalAffine, estimateCoarseTranslation, invertAffine, applyAffine, sampleAffineFlow, IDENTITY_AFFINE } =
  await import('../src/burst/globalAffine.js');

// Deterministic textured guide: sum of sinusoids at several scales and
// orientations (smooth enough for bilinear warping, structured enough to
// constrain rotation/scale/shear).
function makeTexture(w, h) {
  const data = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      data[y * w + x] = 0.5
        + 0.18 * Math.sin(x * 0.021 + y * 0.013)
        + 0.14 * Math.sin(x * -0.008 + y * 0.031 + 1.7)
        + 0.10 * Math.sin((x + y) * 0.047 + 0.6)
        + 0.07 * Math.sin(x * 0.11 - y * 0.073 + 3.1)
        + 0.05 * Math.cos(x * 0.23 + y * 0.19);
    }
  }
  return { data, width: w, height: h };
}

function sampleBilinear(plane, x, y) {
  const { data, width: w, height: h } = plane;
  const cx = Math.min(w - 1.001, Math.max(0, x));
  const cy = Math.min(h - 1.001, Math.max(0, y));
  const x0 = Math.floor(cx), y0 = Math.floor(cy);
  const fx = cx - x0, fy = cy - y0;
  const i = y0 * w + x0;
  return data[i] * (1 - fx) * (1 - fy) + data[i + 1] * fx * (1 - fy)
    + data[i + w] * (1 - fx) * fy + data[i + w + 1] * fx * fy;
}

// comp(q) = ref(A^-1 q) + bias, i.e. content at ref x appears at comp A x.
function warpByAffine(ref, A, bias = 0) {
  const inv = invertAffine(A);
  const data = new Float32Array(ref.width * ref.height);
  for (let y = 0; y < ref.height; y++) {
    for (let x = 0; x < ref.width; x++) {
      const [sx, sy] = applyAffine(inv, x, y);
      data[y * ref.width + x] = sampleBilinear(ref, sx, sy) + bias;
    }
  }
  return { data, width: ref.width, height: ref.height };
}

function affineError(A, B, w, h) {
  // Max point-mapping disagreement over the frame corners + center.
  let max = 0;
  for (const [x, y] of [[0, 0], [w, 0], [0, h], [w, h], [w / 2, h / 2]]) {
    const [ax, ay] = applyAffine(A, x, y);
    const [bx, by] = applyAffine(B, x, y);
    max = Math.max(max, Math.hypot(ax - bx, ay - by));
  }
  return max;
}

const W = 640, H = 480;
const ref = makeTexture(W, H);

// Identity: comp == ref estimates (near-)identity.
{
  const est = estimateGlobalAffine(ref, ref);
  check('identity: recovers identity', affineError(est.affine, IDENTITY_AFFINE, W, H) < 0.01,
    `err=${affineError(est.affine, IDENTITY_AFFINE, W, H).toFixed(5)}px`);
  check('identity: residual ~0', est.rms < 1e-6, `rms=${est.rms}`);
}

// Pure translation, from identity seed.
{
  const truth = [1, 0, 7.35, 0, 1, -4.62];
  const comp = warpByAffine(ref, truth);
  const est = estimateGlobalAffine(ref, comp);
  check('translation: recovered from identity seed',
    affineError(est.affine, truth, W, H) < 0.05,
    `err=${affineError(est.affine, truth, W, H).toFixed(4)}px`);
}

// Rotation + scale + shear + translation, from a pyramid-grid-like seed
// (truth perturbed by ~2 px / 0.2% — the seed quality the pipeline gives).
{
  const th = 0.011, sc = 1.004;
  const truth = [
    sc * Math.cos(th), -sc * Math.sin(th) + 0.0015, 12.4,
    sc * Math.sin(th), sc * Math.cos(th) - 0.001, -8.9,
  ];
  const comp = warpByAffine(ref, truth, 0.013); // + photometric bias
  const seed = [truth[0] * 1.002, truth[1], truth[2] + 2.1, truth[3], truth[4] * 0.998, truth[5] - 1.7];
  const est = estimateGlobalAffine(ref, comp, { initial: seed });
  check('full affine: recovered from perturbed seed',
    affineError(est.affine, truth, W, H) < 0.05,
    `err=${affineError(est.affine, truth, W, H).toFixed(4)}px`);
  check('full affine: photometric bias absorbed', Math.abs(est.bias + 0.013) < 0.002,
    `bias=${est.bias.toFixed(4)}`);
  check('full affine: high inlier fraction', est.inlierFraction > 0.9,
    `inliers=${est.inlierFraction.toFixed(3)}`);
}

// Robustness: a moving subject (a block warped by a DIFFERENT transform)
// must not drag the single global affine away from the background motion.
{
  const truth = [1, 0, 5.2, 0, 1, 3.8];
  const comp = warpByAffine(ref, truth);
  const subject = warpByAffine(ref, [1, 0, -14, 0, 1, 9]);
  for (let y = 150; y < 330; y++) {
    for (let x = 220; x < 430; x++) comp.data[y * W + x] = subject.data[y * W + x];
  }
  const est = estimateGlobalAffine(ref, comp, { initial: [1, 0, 4, 0, 1, 3] });
  check('moving subject: global affine follows the background',
    affineError(est.affine, truth, W, H) < 0.15,
    `err=${affineError(est.affine, truth, W, H).toFixed(4)}px inliers=${est.inlierFraction.toFixed(3)}`);
}

// Noise: deterministic pseudo-noise on comp still recovers the transform.
{
  const truth = [0.999, 0.004, -6.25, -0.004, 1.001, 5.5];
  const comp = warpByAffine(ref, truth);
  let st = 123456789;
  const rnd = () => { st = (Math.imul(st, 1103515245) + 12345) & 0x7fffffff; return st / 0x7fffffff - 0.5; };
  for (let i = 0; i < comp.data.length; i++) comp.data[i] += rnd() * 0.02;
  const est = estimateGlobalAffine(ref, comp, { initial: [1, 0, -5, 0, 1, 4] });
  check('noise: recovered within 0.1px', affineError(est.affine, truth, W, H) < 0.1,
    `err=${affineError(est.affine, truth, W, H).toFixed(4)}px`);
}

// sampleAffineFlow: every grid node lies exactly on the one affine.
{
  const A = [1.002, -0.003, 4.5, 0.003, 0.999, -2.25];
  const centersX = Float64Array.from([31.5, 95.5, 159.5]);
  const centersY = Float64Array.from([31.5, 95.5]);
  const flow = sampleAffineFlow(A, centersX, centersY, 2);
  let maxErr = 0;
  let o = 0;
  for (const y of centersY) for (const x of centersX) {
    const [qx, qy] = applyAffine(A, x, y);
    maxErr = Math.max(maxErr,
      Math.abs(flow[o++] - (qx - x) / 2), Math.abs(flow[o++] - (qy - y) / 2));
  }
  check('sampleAffineFlow: nodes exactly on the affine', maxErr < 1e-6, `maxErr=${maxErr}`);
}

// invertAffine round-trip + singular guard.
{
  const A = [1.01, 0.02, 3, -0.015, 0.99, -4];
  const inv = invertAffine(A);
  const [x, y] = applyAffine(inv, ...applyAffine(A, 123, 456));
  check('invertAffine: round-trips', Math.hypot(x - 123, y - 456) < 1e-9);
  check('invertAffine: singular -> null', invertAffine([1, 2, 0, 2, 4, 0]) === null);
}

// estimateCoarseTranslation: large-shift seed beyond the estimator's
// identity basin, then coarse-seeded affine recovery end to end.
{
  const truth = [0.999, 0.006, 180, -0.006, 1.001, -120];
  const comp = warpByAffine(ref, truth);
  const coarse = estimateCoarseTranslation(ref, comp, {});
  check('coarse translation: large shift found within a guide texel block',
    coarse && Math.abs(coarse.dx - 180) <= 16 && Math.abs(coarse.dy - (-120)) <= 16,
    `got (${coarse?.dx}, ${coarse?.dy})`);
  const est = estimateGlobalAffine(ref, comp, {
    initial: [1, 0, coarse.dx, 0, 1, coarse.dy],
  });
  check('coarse-seeded affine: large shift recovered within 0.5px',
    affineError(est.affine, truth, W, H) < 0.5,
    `err=${affineError(est.affine, truth, W, H).toFixed(4)}px`);
  const zero = estimateCoarseTranslation(ref, ref, {});
  check('coarse translation: identical frames -> (0,0)',
    zero && zero.dx === 0 && zero.dy === 0, `got (${zero?.dx}, ${zero?.dy})`);
}

console.log(failures ? `\n${failures} FAILURES` : '\nALL CHECKS PASSED');
process.exit(failures ? 1 : 0);
