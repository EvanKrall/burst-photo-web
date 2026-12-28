// Control-point mesh warp checks (pure math in src/mesh_warp.js):
// exactness at control points, smoothness between them, mask feathering
// (bit-identical base outside the mask), degenerate point sets.
// Run: node test/mesh_warp.mjs

import {
  nodeCenterL0, fractionToL0, l0ToFraction, sampleGridShift,
  solveResidualField, evalResidual, meshAlphaGrid, applyMeshWarpTexels,
  optimizePinShifts, tileNodeSourceFractions,
} from '../src/mesh_warp.js';

let failures = 0;
const check = (label, ok, detail = '') => {
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${label}${detail ? ` — ${detail}` : ''}`);
  if (!ok) failures++;
};
const near = (a, b, tol) => Math.abs(a - b) <= tol;

// Geometry: 24x18 tile grid, tileSize 16 level-0 px (half pitch 8), downscale 2.
// Frame 384x288 sensor px -> level-0 192x144 (+ pads).
const geom = {
  gridW: 24, gridH: 18, tileSize: 16, downscale: 2,
  frameW: 384, frameH: 288, padX: 64, padY: 48,
};
const base = new Int32Array(geom.gridW * geom.gridH * 2);
for (let i = 0; i < base.length; i += 2) { base[i] = (i / 2) % 7 - 3; base[i + 1] = ((i / 2) % 5) - 2; }

// ---- coordinate helpers round-trip ----
{
  const p = fractionToL0(0.25, 0.75, geom);
  const f = l0ToFraction(p.x, p.y, geom);
  check('fraction <-> level-0 round-trip', near(f.u, 0.25, 1e-12) && near(f.v, 0.75, 1e-12), JSON.stringify(f));
  const c = nodeCenterL0(3, 2, geom);
  check('node center', c.x === 32 && c.y === 24, JSON.stringify(c));
  const s = sampleGridShift(base, geom, c.x, c.y);
  const i = (2 * geom.gridW + 3) * 2;
  check('sampleGridShift at a node returns its texel', s[0] === base[i] && s[1] === base[i + 1], JSON.stringify(s));
  // Wireframe node source: node center + the node's own shift, in frame
  // fractions (l0 shift * downscale sensor px). Node (3,2): center
  // (32,24) padded l0, texel (base[i], base[i+1]) — expected fractions
  // ((32+dx)*2-64)/384, ((24+dy)*2-48)/288.
  const src = tileNodeSourceFractions(base, geom, 3, 2);
  const expU = ((c.x + base[i]) * geom.downscale - geom.padX) / geom.frameW;
  const expV = ((c.y + base[i + 1]) * geom.downscale - geom.padY) / geom.frameH;
  check('tileNodeSourceFractions = center + node shift (fractions)',
    near(src.u, expU, 1e-12) && near(src.v, expV, 1e-12), JSON.stringify(src));
  const zero = tileNodeSourceFractions(null, geom, 3, 2);
  const ctr = l0ToFraction(c.x, c.y, geom);
  check('tileNodeSourceFractions with no texels = node center',
    near(zero.u, ctr.u, 1e-12) && near(zero.v, ctr.v, 1e-12), JSON.stringify(zero));
}

// ---- no points: identity ----
{
  const out = applyMeshWarpTexels(base, geom, [], null);
  let same = out.length === base.length;
  for (let i = 0; i < base.length; i++) if (out[i] !== base[i]) same = false;
  check('no control points -> base unchanged', same);
}

// ---- one point: constant ABSOLUTE shift inside (override), alpha gates ----
{
  const pts = [{ x: 96, y: 80, dx: 2, dy: -1 }];
  const allOne = new Float32Array(geom.gridW * geom.gridH).fill(1);
  const out = applyMeshWarpTexels(base, geom, pts, allOne);
  let ok = true;
  for (let i = 0; i < out.length; i += 2) {
    if (!near(out[i], 2, 1e-9) || !near(out[i + 1], -1, 1e-9)) ok = false;
  }
  check('single point, alpha=1 -> fully overridden to the target shift', ok);
  const allZero = new Float32Array(geom.gridW * geom.gridH);
  const out0 = applyMeshWarpTexels(base, geom, pts, allZero);
  let same = true;
  for (let i = 0; i < base.length; i++) if (out0[i] !== base[i]) same = false;
  check('single point, alpha=0 -> base bit-identical', same);
  // alpha=0.5 blends halfway between base and the absolute field
  const half = new Float32Array(geom.gridW * geom.gridH).fill(0.5);
  const outH = applyMeshWarpTexels(base, geom, pts, half);
  check('alpha=0.5 blends base and target field',
    near(outH[0], (base[0] + 2) / 2, 1e-9) && near(outH[1], (base[1] - 1) / 2, 1e-9),
    `${outH[0]},${outH[1]} base ${base[0]},${base[1]}`);
}

// ---- TPS interpolates its control points (lambda ~ 0) ----
{
  const pts = [
    { x: 40, y: 40, dx: 3, dy: 0 },
    { x: 150, y: 50, dx: -2, dy: 4 },
    { x: 60, y: 120, dx: 1, dy: -3 },
    { x: 160, y: 130, dx: 0, dy: 2 },
  ];
  const model = solveResidualField(pts, { lambdaRel: 0 });
  check('TPS kind selected for 4 points', model.kind === 'tps', model.kind);
  let maxErr = 0;
  for (const p of pts) {
    const [dx, dy] = evalResidual(model, p.x, p.y);
    maxErr = Math.max(maxErr, Math.abs(dx - p.dx), Math.abs(dy - p.dy));
  }
  check('TPS interpolates control points', maxErr < 1e-6, `maxErr=${maxErr.toExponential(2)}`);
  // symmetry: midpoint between opposing residuals (dx +3 at left, -3 at right
  // with the same y) reads ~0 by the TPS's own symmetry.
  const sym = [
    { x: 40, y: 80, dx: 3, dy: 0 },
    { x: 160, y: 80, dx: -3, dy: 0 },
    { x: 100, y: 30, dx: 0, dy: 0 },
    { x: 100, y: 130, dx: 0, dy: 0 },
  ];
  const m2 = solveResidualField(sym, { lambdaRel: 0 });
  const [mx] = evalResidual(m2, 100, 80);
  check('TPS midpoint of opposing residuals ~0', Math.abs(mx) < 1e-6, `mid=${mx}`);
}

// ---- two points: affine extension exact at both ----
{
  const pts = [{ x: 20, y: 20, dx: 4, dy: 1 }, { x: 120, y: 60, dx: -2, dy: 3 }];
  const model = solveResidualField(pts);
  const a = evalResidual(model, 20, 20), b = evalResidual(model, 120, 60);
  check('2-point affine exact at pins', near(a[0], 4, 1e-9) && near(a[1], 1, 1e-9) && near(b[0], -2, 1e-9) && near(b[1], 3, 1e-9));
  const [mx, my] = evalResidual(model, 70, 40);
  check('2-point affine midpoint is the average', near(mx, 1, 1e-9) && near(my, 2, 1e-9), `mid=${mx},${my}`);
}

// ---- collinear points: singular TPS falls back, still near-exact ----
{
  const pts = [
    { x: 20, y: 50, dx: 2, dy: 0 },
    { x: 80, y: 50, dx: -1, dy: 2 },
    { x: 140, y: 50, dx: 3, dy: -1 },
  ];
  const model = solveResidualField(pts, { lambdaRel: 0 });
  let maxErr = 0;
  for (const p of pts) {
    const [dx, dy] = evalResidual(model, p.x, p.y);
    maxErr = Math.max(maxErr, Math.abs(dx - p.dx), Math.abs(dy - p.dy));
  }
  check('collinear points handled (rbf fallback, near-exact)', maxErr < 0.05, `kind=${model.kind} maxErr=${maxErr.toFixed(4)}`);
}

// ---- coincident points dedupe (averaged, no singularity) ----
{
  const pts = [
    { x: 50, y: 50, dx: 0, dy: 0 },
    { x: 50, y: 50, dx: 4, dy: 2 },
    { x: 120, y: 50, dx: 0, dy: 0 },
    { x: 50, y: 120, dx: 0, dy: 0 },
  ];
  const model = solveResidualField(pts, { lambdaRel: 0 });
  const [dx, dy] = evalResidual(model, 50, 50);
  check('coincident points average', near(dx, 2, 1e-6) && near(dy, 1, 1e-6), `${dx},${dy}`);
}

// ---- smoothing ridge relaxes exactness monotonically ----
{
  const pts = [
    { x: 40, y: 40, dx: 6, dy: 0 },
    { x: 90, y: 45, dx: -6, dy: 0 },
    { x: 50, y: 120, dx: 0, dy: 5 },
    { x: 150, y: 130, dx: 0, dy: -5 },
  ];
  const errAt = (lambdaRel) => {
    const m = solveResidualField(pts, { lambdaRel });
    const [dx] = evalResidual(m, 40, 40);
    return Math.abs(dx - 6);
  };
  check('smoothing relaxes interpolation', errAt(0.1) > errAt(0) + 0.01, `err0=${errAt(0)} err.1=${errAt(0.1).toFixed(3)}`);
}

// ---- mask feather: inside = full residual, outside = base, band between ----
{
  const gw = geom.gridW, gh = geom.gridH;
  const coverage = new Float32Array(gw * gh);
  for (let ty = 6; ty < 12; ty++) for (let tx = 8; tx < 16; tx++) coverage[ty * gw + tx] = 1;
  const alpha = meshAlphaGrid(coverage, gw, gh, 2);
  const at = (tx, ty) => alpha[ty * gw + tx];
  check('alpha=1 deep inside mask', at(11, 9) === 1);
  check('alpha=1 at the mask boundary tile (feather falls off outside only)',
    at(11, 6) === 1 && at(8, 6) === 1 && at(15, 11) === 1);
  check('alpha=0 far outside mask', at(0, 0) === 0 && at(23, 17) === 0);
  check('alpha transitions through the feather band',
    at(11, 5) > 0 && at(11, 5) < 1 && at(11, 4) >= 0 && at(11, 4) < at(11, 5),
    `band=${at(11, 5).toFixed(2)} outer=${at(11, 4).toFixed(2)}`);
  // A point inside the mask must not move any node beyond the feather reach.
  const pts = [{ x: 96, y: 80, dx: 3, dy: 3 }];
  const out = applyMeshWarpTexels(base, geom, pts, alpha);
  let outsideSame = true, insideMoved = false;
  for (let ty = 0; ty < gh; ty++) {
    for (let tx = 0; tx < gw; tx++) {
      const i = (ty * gw + tx) * 2;
      if (alpha[ty * gw + tx] === 0 && (out[i] !== base[i] || out[i + 1] !== base[i + 1])) outsideSame = false;
      if (tx === 11 && ty === 9 && (out[i] !== base[i])) insideMoved = true;
    }
  }
  check('warp leaves alpha=0 nodes bit-identical', outsideSame);
  check('warp moves masked nodes', insideMoved);
}

// ---- extrapolation clamp: field stays within the pins' range + pad ----
{
  const pts = [
    { x: 30, y: 30, dx: 100, dy: 0 },
    { x: 60, y: 35, dx: -100, dy: 0 },
    { x: 35, y: 100, dx: 0, dy: 100 },
  ];
  const out = applyMeshWarpTexels(base, geom, pts, null, { lambdaRel: 0 });
  // dx range [-100,100] pad 100 -> [-200,200]; dy range [0,100] pad 50 -> [-50,150]
  let ok = true;
  for (let i = 0; i < out.length; i += 2) {
    if (out[i] < -200.01 || out[i] > 200.01 || out[i + 1] < -50.01 || out[i + 1] > 150.01) ok = false;
  }
  check('field clamped to pin range + half-range pad', ok);
}

// ---- InspectionSession integration (headless: stub GPU, sync texel path) ----
{
  const { InspectionSession } = await import('../src/inspect.js');
  const { alignmentStats } = await import('../src/viz.js');
  const gpuStub = { device: {} };
  const framesIn = [{ name: 'ref' }, { name: 'comp' }];
  const sess = new InspectionSession(gpuStub, framesIn, 0, {
    width: geom.frameW, height: geom.frameH, padX: geom.padX, padY: geom.padY,
    refCropped: null,
    tileInfo: { w: geom.gridW, h: geom.gridH, tileSize: geom.tileSize, downscale: geom.downscale },
    alignmentSetup: null, searchDistance: 64,
  });
  sess.addFrame({ idx: 0, name: 'ref', isRef: true, texels: null, stats: null });
  const baseCopy = Int32Array.from(base);
  sess.addFrame({ idx: 1, name: 'comp', isRef: false, texels: Int32Array.from(baseCopy), stats: alignmentStats(baseCopy) });

  const subject = { kind: 'box', roi: { x0: 0.4, y0: 0.4, x1: 0.6, y1: 0.6 } };
  // Absolute target (10,-4) sensor px = (5,-2) level-0 px: inside the mask
  // the grid OVERRIDES toward that target (base at tile (15,11) is (3,2)).
  const r1 = sess.applyMeshWarp(1, [{ u: 0.5, v: 0.5, dx: 10, dy: -4 }], subject, { featherTiles: 2 });
  const f1 = sess.frame(1);
  const corner = 0; // tile (0,0): far outside the box + feather
  check('session: warp changed tiles', r1.updated > 0, `updated=${r1.updated}`);
  check('session: texels stay float (no quantization)', f1.texels instanceof Float32Array);
  check('session: base snapshot taken', !!f1.meshBaseTexels && f1.meshBaseTexels[corner] === baseCopy[corner]);
  check('session: far-outside-mask texel unchanged', f1.texels[corner] === baseCopy[corner] && f1.texels[corner + 1] === baseCopy[corner + 1],
    `got ${f1.texels[corner]},${f1.texels[corner + 1]} want ${baseCopy[corner]},${baseCopy[corner + 1]}`);
  // Tile (15,11) hosts the pin (node center = padded L0 (128,96)). The box
  // is only ~5 tiles wide, so the 2-tile feather keeps alpha there < 1:
  // the texel must move toward the absolute target (5,-2) but stay partial.
  const centerTile = (11 * geom.gridW + 15) * 2;
  const mdx = f1.texels[centerTile] - baseCopy[centerTile];
  const mdy = f1.texels[centerTile + 1] - baseCopy[centerTile + 1];
  check('session: masked texel overridden toward the absolute target',
    mdx >= 0.5 && mdx <= 2 && mdy <= -1 && mdy >= -4, `got ${mdx.toFixed(2)},${mdy.toFixed(2)}`);
  check('session: rect reported for the Merged update', !!r1.rect);

  // A (0,0) target does NOT restore the base — it overrides toward zero
  // shift inside the mask (clearing is clearMeshWarp's job, tested below).
  const r2 = sess.applyMeshWarp(1, [{ u: 0.5, v: 0.5, dx: 0, dy: 0 }], subject, { featherTiles: 2 });
  const zdy = f1.texels[centerTile + 1];
  check('session: zero target pulls masked texel toward zero shift',
    r2.updated > 0 && Math.abs(zdy) < Math.abs(baseCopy[centerTile + 1]), `dy=${zdy}`);

  // meshBaseShiftAt interpolates the SNAPSHOT (still base here).
  const nodeC = nodeCenterL0(15, 11, geom);
  const frac = l0ToFraction(nodeC.x, nodeC.y, geom);
  const bs = sess.meshBaseShiftAt(1, frac.u, frac.v);
  check('session: meshBaseShiftAt at a node (sensor px)',
    near(bs[0], baseCopy[centerTile] * 2, 1e-9) && near(bs[1], baseCopy[centerTile + 1] * 2, 1e-9), JSON.stringify(bs));

  // Multiple warps compose in order: a second whole-frame warp with a
  // (0,0) target overrides the first warp's result everywhere.
  const alphaBox = (await import('../src/mesh_warp.js')).meshAlphaGrid(
    (await import('../src/segment_prior.js')).subjectCoverageGrid(subject, geom), geom.gridW, geom.gridH, 2);
  sess.applyMeshWarps(1, [
    { points: [{ u: 0.5, v: 0.5, dx: 10, dy: -4 }], alphaGrid: alphaBox, lambdaRel: 0.002 },
    { points: [{ u: 0.5, v: 0.5, dx: 0, dy: 0 }], alphaGrid: null, lambdaRel: 0.002 },
  ]);
  check('session: later warp overrides earlier warp', near(f1.texels[centerTile], 0, 1e-6) && near(f1.texels[centerTile + 1], 0, 1e-6),
    `${f1.texels[centerTile]},${f1.texels[centerTile + 1]}`);

  // clearMeshWarp restores and drops the snapshot.
  sess.applyMeshWarp(1, [{ u: 0.5, v: 0.5, dx: 8, dy: 0 }], subject, { featherTiles: 2 });
  const rc = sess.clearMeshWarp(1);
  let cleared = f1.meshBaseTexels == null;
  for (let i = 0; i < baseCopy.length; i++) if (f1.texels[i] !== baseCopy[i]) cleared = false;
  check('session: clearMeshWarp restores base + drops snapshot', rc.updated > 0 && cleared);
}

// ---- seeded session display: affine-first pyramid plans show the session
// texels verbatim; only a non-affine-first switch recomputes plain pyramid --
{
  const { InspectionSession } = await import('../src/inspect.js');
  const { alignmentStats } = await import('../src/viz.js');
  const sess3 = new InspectionSession({ device: {} }, [{ name: 'ref' }, { name: 'comp' }], 0, {
    width: geom.frameW, height: geom.frameH, padX: geom.padX, padY: geom.padY,
    refCropped: null,
    tileInfo: { w: geom.gridW, h: geom.gridH, tileSize: geom.tileSize, downscale: geom.downscale },
    alignmentSetup: null, searchDistance: 64,
  });
  sess3.addFrame({ idx: 0, name: 'ref', isRef: true, texels: null, stats: null });
  sess3.addFrame({ idx: 1, name: 'comp', isRef: false, texels: Int32Array.from(base), stats: alignmentStats(base) });
  sess3.seededSessionAlign = 'pyramid+affineSeedGPU';
  // Plain-pyramid recompute stand-in: garbage texels + a call counter. The
  // seeded display paths must never consult it under an affine-first plan.
  let plainCalls = 0;
  const garbage = new Float32Array(base.length).fill(999);
  sess3._pyramidSessionTexelsMap = async () => { plainCalls++; return new Map([[1, garbage]]); };
  const eqBase = (tex) => !!tex && tex.length === base.length && [...tex].every((v, i) => v === base[i]);

  sess3.setDisplayPlan({ align: 'pyramid', merge: 'spatial-pairwise', affineFirst: true });
  check('seeded session + affine-first Fast plan: display is the seeded session',
    sess3._seededSessionIsDisplay() === true);
  const disp = await sess3.displayTexels(1);
  const dispF = await sess3.displayFloatTexels(1);
  const meshOrig = await sess3.meshOriginalAlignTexels(1);
  check('seeded display texels are the session texels (no plain-pyramid recompute)',
    eqBase(disp) && plainCalls === 0, `plainCalls=${plainCalls}`);
  check('seeded float display + mesh-original texels are the session texels',
    eqBase(dispF) && eqBase(meshOrig) && plainCalls === 0, `plainCalls=${plainCalls}`);

  // Switching the plan to non-affine-first pyramid: the lazy plain-pyramid
  // recompute is the defined display (existing behavior preserved).
  sess3.setDisplayPlan({ align: 'pyramid', merge: 'spatial-pairwise', affineFirst: false });
  const plain = await sess3.displayTexels(1);
  check('seeded session + non-affine-first pyramid plan recomputes plain pyramid',
    sess3._seededSessionIsDisplay() === false && plainCalls > 0 && plain?.[0] === 999,
    `plainCalls=${plainCalls}, plain0=${plain?.[0]}`);
}

// ---- merge-time refinement override: combined alpha + flow blend ----
{
  const { InspectionSession } = await import('../src/inspect.js');
  const { alignmentStats } = await import('../src/viz.js');
  const { blendFlowArrayTowardSeed } = await import('../src/burst/align.js');
  const sess2 = new InspectionSession({ device: {} }, [{ name: 'ref' }, { name: 'comp' }], 0, {
    width: geom.frameW, height: geom.frameH, padX: geom.padX, padY: geom.padY,
    refCropped: null,
    tileInfo: { w: geom.gridW, h: geom.gridH, tileSize: geom.tileSize, downscale: geom.downscale },
    alignmentSetup: null, searchDistance: 64,
  });
  sess2.addFrame({ idx: 0, name: 'ref', isRef: true, texels: null, stats: null });
  sess2.addFrame({ idx: 1, name: 'comp', isRef: false, texels: Int32Array.from(base), stats: alignmentStats(base) });
  check('combined alpha null with no mesh specs', sess2.meshCombinedAlphaGrid() === null);
  const subj2 = { kind: 'box', roi: { x0: 0.4, y0: 0.4, x1: 0.6, y1: 0.6 } };
  const aBox = meshAlphaGrid(
    (await import('../src/segment_prior.js')).subjectCoverageGrid(subj2, geom), geom.gridW, geom.gridH, 2);
  const aHalf = new Float32Array(geom.gridW * geom.gridH).fill(0.5);
  sess2.applyMeshWarps(1, [
    { points: [{ u: 0.5, v: 0.5, dx: 10, dy: -4 }], alphaGrid: aBox, lambdaRel: 0.002 },
    { points: [{ u: 0.5, v: 0.5, dx: 0, dy: 0 }], alphaGrid: aHalf, lambdaRel: 0.002 },
  ]);
  const comb = sess2.meshCombinedAlphaGrid();
  const ci = 11 * geom.gridW + 15;
  check('combined alpha = 1 - prod(1 - alpha_w)',
    near(comb[ci], 1 - (1 - aBox[ci]) * 0.5, 1e-6) && comb[0] === 0.5,
    `center=${comb[ci]} aBox=${aBox[ci]} corner=${comb[0]}`);
  sess2.clearMeshWarp(1);
  check('combined alpha null after clear', sess2.meshCombinedAlphaGrid() === null);

  const vals = Float32Array.from([10, 20, 10, 20, 10, 20]);
  const seed = Int32Array.from([2, 4, 2, 4, 2, 4]);
  blendFlowArrayTowardSeed(vals, seed, Float32Array.from([1, 0.5, 0]), 2);
  check('flow blend: alpha1=seed, alpha.5=lerp, alpha0=refined',
    vals[0] === 4 && vals[1] === 8 && vals[2] === 7 && vals[3] === 14 && vals[4] === 10 && vals[5] === 20,
    JSON.stringify([...vals]));
}

// ---- LK pin optimization over the whole mask (synthetic recovery) ----
// Reference texture of smooth multi-sine detail; the comparison frame is
// the reference displaced by the TPS field through TRUE pin shifts
// (comp(p) ~ ref(p - F(p))). Starting from perturbed shifts, the optimizer
// (whole-mask Gauss-Newton with exact TPS basis Jacobian) must recover the
// true shifts, also under a comp gain/offset change.
{
  const FW = geom.frameW, FH = geom.frameH;
  const texAt = (x, y) => 128
    + 55 * Math.sin(0.09 * x + 1.7 * Math.sin(0.05 * y)) * Math.cos(0.07 * y + 0.8 * Math.sin(0.04 * x))
    + 28 * Math.sin(0.23 * x + 0.4) * Math.sin(0.19 * y)
    + 14 * Math.sin(0.41 * x - 0.3 * y) * Math.cos(0.33 * y + 0.2 * x);
  const refL = new Float32Array(FW * FH);
  for (let y = 0; y < FH; y++) for (let x = 0; x < FW; x++) refL[y * FW + x] = texAt(x, y);
  const bilinear = (img, x, y) => {
    const cx = Math.min(Math.max(x, 0), FW - 1), cy = Math.min(Math.max(y, 0), FH - 1);
    const x0 = Math.floor(cx), y0 = Math.floor(cy);
    const x1 = Math.min(FW - 1, x0 + 1), y1 = Math.min(FH - 1, y0 + 1);
    const fx = cx - x0, fy = cy - y0;
    return (img[y0 * FW + x0] * (1 - fx) + img[y0 * FW + x1] * fx) * (1 - fy)
      + (img[y1 * FW + x0] * (1 - fx) + img[y1 * FW + x1] * fx) * fy;
  };
  const anchors = [
    fractionToL0(0.25, 0.3, geom), fractionToL0(0.72, 0.25, geom),
    fractionToL0(0.3, 0.75, geom), fractionToL0(0.75, 0.7, geom),
  ];
  const trueShifts = [[6, -2], [-4, 5], [3, 7], [-6, -4]];
  const trueModel = solveResidualField(anchors.map((a, i) => ({ x: a.x, y: a.y, dx: trueShifts[i][0], dy: trueShifts[i][1] })));
  const mkComp = (gain, off) => {
    const comp = new Float32Array(FW * FH);
    for (let y = 0; y < FH; y++) {
      for (let x = 0; x < FW; x++) {
        const c = fractionToL0(x / FW, y / FH, geom);
        const [fx, fy] = evalResidual(trueModel, c.x, c.y);
        comp[y * FW + x] = gain * bilinear(refL, x - fx * geom.downscale, y - fy * geom.downscale) + off;
      }
    }
    return comp;
  };
  const startPts = anchors.map((a, i) => ({
    x: a.x, y: a.y,
    dx: trueShifts[i][0] + [2.5, -2, 1.5, -3][i],
    dy: trueShifts[i][1] + [-2, 2.5, -3, 1.5][i],
  }));
  for (const [gain, off, tag] of [[1, 0, 'exact exposure'], [1.15, 12, 'gain+offset change']]) {
    const res = optimizePinShifts({
      refLuma: refL, compLuma: mkComp(gain, off), width: FW, height: FH, geom,
      points: startPts, iterations: 8,
    });
    let maxErr = 0;
    res.points.forEach((p, i) => {
      maxErr = Math.max(maxErr, Math.abs(p.dx - trueShifts[i][0]), Math.abs(p.dy - trueShifts[i][1]));
    });
    check(`LK pin optimization recovers true shifts (${tag})`,
      res.samples > 100 && res.rmsAfter < res.rmsBefore * 0.5 && maxErr < 1.0,
      `rms ${res.rmsBefore.toFixed(2)} -> ${res.rmsAfter.toFixed(2)}, maxErr=${maxErr.toFixed(3)} l0 px, samples=${res.samples}`);
  }
}

console.log(failures ? `\n${failures} FAILURE(S)` : '\nall mesh_warp checks passed');
process.exit(failures ? 1 : 0);
