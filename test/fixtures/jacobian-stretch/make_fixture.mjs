// Generates the Jacobian-stretch test case in this directory:
//   jacobian_ref.dng  — 160x160 RGGB, every photosite = 625
//   jacobian_comp.dng — 160x160 RGGB, every photosite = 600
//   jacobian-stretch-state.json          — Load State file (see README.md here)
// The values/WB are chosen so the developed inspector views are neutral
// middle grey: white balance [1,1,1,1] (a realistic WB like [2.1,1,1.9] on
// raw-uniform photosites clips R/B and renders magenta), and 625/600 raw
// (black ~202, white 4000) develop to ~128/~123 through flashraw. The comp
// is deliberately 25 counts darker than the ref: with uniform frames the
// merged value then also shows the weighting (closer to the ref's 625 where
// the stretched comp tile is downweighted).
//
// Geometry (asserted below from the app's own derivation): tileSize 32 +
// searchDistance 128 on a 160x160 frame gives a 5x5 alignment-tile grid
// (tile grids are always odd-sized here: padding rounds the padded frame to
// an even multiple of the tile pitch, so 4x4 is unattainable — 5x5 is the
// closest). Pitch = 16 level-0 px = 32 sensor px.
//
// Artificial field on the comparison frame (absolute level-0 texels):
// separable ramps in BOTH axes, so the middle tile stretches diagonally:
//   dx by tile column: [0, 0, -15, -15, -15]
//   dy by tile row:    [0, 0, -15, -15, -15]
// Across the column 1->2 interval d(flow_x)/d(x) = -15/16 = -0.9375 (sensor
// units) and across the row 1->2 interval d(flow_y)/d(y) = -0.9375, cross
// terms zero. Jacobian det(I + grad flow) by region:
//   neither ramp:  (1)(1)             = 1
//   x-ramp only:   (1-0.9375)(1)      = 0.0625   (16x linear stretch)
//   y-ramp only:   (1)(1-0.9375)      = 0.0625   (16x linear stretch)
//   corner cell:   (0.0625)(0.0625)   = 0.0039   (16x in both axes; the area
//                  factor clamps it to SR_AREA_MIN = 0.05)
// i.e. a cross/plus-shaped downweighted region (output x/y ≈ 95..159 at 2x)
// with the diagonally-stretched corner cell at its centre. With "Disable SR
// Jacobian (area) correction" checked the factor is 1 everywhere. To move
// the ramps or change their strength, edit DX_BY_COLUMN / DY_BY_ROW and
// rerun: node test/fixtures/jacobian-stretch/make_fixture.mjs

import { writeFile } from 'node:fs/promises';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { writeDNG } from '../../../src/dng_writer.js';
import { deriveAlignmentSetup, alignmentGridGeometry } from '../../../src/burst/setup.js';

const dir = dirname(fileURLToPath(import.meta.url));
const W = 160, H = 160, REF_VALUE = 625, COMP_VALUE = 600; // ref ~128 grey, comp ~123 grey at neutral WB (see header)
const BLACK = [200, 204, 200, 206], WHITE = 4000;
const DX_BY_COLUMN = [0, 0, -15, -15, -15];
const DY_BY_ROW = [0, 0, -15, -15, -15];

const TILE_SIZE = 32, SEARCH = 128;
const setup = deriveAlignmentSetup(W, H, TILE_SIZE, SEARCH, 2);
const geom = alignmentGridGeometry(
  Math.floor((W + 2 * setup.padX) / 2), Math.floor((H + 2 * setup.padY) / 2),
  setup.downscaleFactorArray, setup.tileSizeArray);
if (geom.nTilesX !== 5 || geom.nTilesY !== 5 || DX_BY_COLUMN.length !== geom.nTilesX || DY_BY_ROW.length !== geom.nTilesY) {
  throw new Error(`expected a 5x5 tile grid, got ${geom.nTilesX}x${geom.nTilesY} — DX_BY_COLUMN/DY_BY_ROW no longer match the geometry`);
}
const pitchL0 = setup.tileSizeArray[0] / 2; // level-0 px per tile pitch (16)

const meta = {
  width: W, height: H, blackLevel: BLACK, whiteLevel: WHITE, cfa: [0, 1, 1, 2],
  colorMatrix: [0.9505, 0, -0.0006, 0.3181, 0.7288, 0.0248, 0.0447, -0.0178, 0.9622],
  orientation: 1, make: 'TestCam', model: 'PoC-1', whiteBalance: [1, 1, 1, 1], // neutral: raw-uniform photosites develop grey, not magenta
  exif: { exposureTime: 0.032, iso: 25, fNumber: 4, focalLength: 50, captureTime: '2024-06-01T12:00:00Z' },
};
for (const [name, value] of [['jacobian_ref.dng', REF_VALUE], ['jacobian_comp.dng', COMP_VALUE]]) {
  const pixels = new Uint16Array(W * H).fill(value);
  await writeFile(join(dir, name), await writeDNG(pixels, meta, { thumbnail: null }));
}

// Sparse/absolute refinement overrides: every tile of the comparison frame
// (index 1), absolute level-0 texels [tileIndex, dx, dy, ...] row-major.
const tiles = [];
for (let ty = 0; ty < geom.nTilesY; ty++) {
  for (let tx = 0; tx < geom.nTilesX; tx++) {
    tiles.push(ty * geom.nTilesX + tx, DX_BY_COLUMN[tx], DY_BY_ROW[ty]);
  }
}

const state = {
  format: 'burst-photo-web/state',
  version: 2,
  savedAt: '2024-06-01T12:00:00.000Z',
  frame: { width: W, height: H },
  inputs: [
    { index: 0, name: 'jacobian_ref.dng', included: true, isReference: true, width: W, height: H },
    { index: 1, name: 'jacobian_comp.dng', included: true, isReference: false, width: W, height: H },
  ],
  reference: { index: 0, name: 'jacobian_ref.dng' },
  merge: {
    algorithm: 'sr',
    plan: { algorithm: 'sr', align: 'pyramid+srLK', trust: 'srRhat', merge: 'sr-gather', output: 'linearRGB', zoom: 2 },
    settings: {
      mergeAlgorithm: 'sr2',
      planAlign: 'pyramid', planAffineFirst: false, planTrust: 'srRhat', planMerge: 'sr-gather', planZoom: '2',
      noiseReduction: '13', tileSize: '32', searchDistance: '128', refMode: 'center', srKernelSize: '1',
      inspectFirst: true,
      srSmoothFlow: false, srSlopeRobustness: false, srSlopeK: '0.1', srHighPassAlign: false,
      srExposureComp: false, srDisableJacobian: false,
      srLkDamping: false, pyramidNcc: false, lkrPrior: false, depthEdgePrior: false,
    },
  },
  displayAlign: 'pyramid+srLK',
  subject: { source: 'none', roi: null, roiTouched: false, mask: null },
  refineArea: null,
  refinements: {
    1: { w: geom.nTilesX, h: geom.nTilesY, tiles },
  },
  refinementBaseline: 'pyramid',
  robustness: {},
  meshWarps: [],
};

await writeFile(join(dir, 'jacobian-stretch-state.json'), JSON.stringify(state, null, 2) + '\n');
const gx = (DX_BY_COLUMN[2] - DX_BY_COLUMN[1]) / pitchL0;
const gy = (DY_BY_ROW[2] - DY_BY_ROW[1]) / pitchL0;
console.log(`wrote jacobian_ref.dng, jacobian_comp.dng, jacobian-stretch-state.json (${W}x${H}, ${geom.nTilesX}x${geom.nTilesY} tiles, pad ${setup.padX})`);
console.log(`diagonal stretch: dFlow/dx = ${gx}, dFlow/dy = ${gy}; det normal=1, x/y-only=${(1 + gx).toFixed(4)}, corner=${((1 + gx) * (1 + gy)).toFixed(4)} (area factor clamps corner to 0.05)`);
