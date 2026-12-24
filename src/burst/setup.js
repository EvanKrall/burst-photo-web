// Burst-wide geometry and frame-metadata derivations shared by every merge
// algorithm and the alignment inspector. Extracted verbatim from pipeline.js /
// merge_frequency.js / merge_superres.js (see REFACTOR-COMPOSABLE-MERGE.md,
// phase 1); the old modules re-export these names so existing imports and
// tests are unchanged.

// Derivation of the pyramid/padding parameters shared verbatim by the merge pipeline
// (alignMergeSpatial), the frequency-domain merge and the alignment inspector
// (src/inspect.js) — all must use exactly the same alignment setup so the visualization
// shows what the merge would use. `mosaic` is the CFA repeat-cell width (2 Bayer,
// 6 X-Trans): the pyramid BASE is the frame downscaled by it (Swift's
// downscale_factorArray[0] = mosaic_pattern_width), so tile grids and warps are
// defined on that base.
// Returns { downscaleFactorArray, searchDistArray, tileSizeArray, nLevels, padX, padY }.
export function deriveAlignmentSetup(width, height, tileSize, searchDistance, mosaic = 2) {
  const minImageDim = Math.min(width, height);
  const downscaleFactorArray = [mosaic];
  const searchDistArray = [2];
  const tileSizeArray = [tileSize];
  let res = minImageDim / downscaleFactorArray[0];
  while (res > searchDistance) {
    downscaleFactorArray.push(2);
    searchDistArray.push(2);
    tileSizeArray.push(Math.max(tileSizeArray[tileSizeArray.length - 1] / 2, 8));
    res /= 2;
  }
  const nLevels = downscaleFactorArray.length;

  // padding so every pyramid level is a multiple of its tile size
  const tileFactor = tileSizeArray[nLevels - 1] * downscaleFactorArray.reduce((a, b) => a * b, 1);
  const padAlignX = Math.ceil(width / tileFactor);
  const padX = Math.trunc((padAlignX * tileFactor - width) / 2);
  const padAlignY = Math.ceil(height / tileFactor);
  const padY = Math.trunc((padAlignY * tileFactor - height) / 2);
  return { downscaleFactorArray, searchDistArray, tileSizeArray, nLevels, padX, padY };
}

/**
 * Seed level for affine-seeded pyramid alignment ('pyramid+affineSeed'):
 * the pyramid level at which the global affine's per-tile displacement
 * seeds the search, so only levels at or finer than it run. The existing
 * searchDistance setting is reinterpreted as RESIDUAL search distance —
 * how much local motion (parallax, subject movement) the pyramid may
 * still explain on top of the affine — preserving the UI labels' meaning
 * (Large 32 = most residual capture, Small 128 = least, i.e. most trust
 * in the affine). Target cumulative downscale at the seed level is
 * 1024/searchDistance sensor px (Large 32, Medium 16, Small 8 on Bayer),
 * giving residual capture of roughly +-124 / +-60 / +-28 sensor px
 * (sum of +-2 level-px over the remaining levels) instead of the plain
 * pyramid's +-508 / +-252 / +-124. Seeding shallower is the point: the
 * deep coarse levels (1024px tile footprint, candidates 128px apart on
 * Large) are where the plain search gets fooled into silly alignments
 * that finer levels cannot undo, and the affine makes that capture
 * range unnecessary for rigid camera motion.
 * Returns { level, cumDownscale, residualCapture } (sensor px).
 */
export function affineSeedLevel(setup, searchDistance) {
  const targetCum = 1024 / Math.max(1, searchDistance);
  let cum = 1, level = 0, cumAtLevel = setup.downscaleFactorArray[0];
  for (let i = 0; i < setup.downscaleFactorArray.length; i++) {
    cum *= setup.downscaleFactorArray[i];
    if (cum <= targetCum) { level = i; cumAtLevel = cum; }
  }
  // residual capture: +-2 level-px at every level from the seed level down
  // to level 0, in sensor px (geometric sum over cumulative downscales)
  let residualCapture = 0, c = 1;
  for (let i = 0; i <= level; i++) {
    c *= setup.downscaleFactorArray[i];
    residualCapture += 2 * c;
  }
  return { level, cumDownscale: cumAtLevel, residualCapture };
}

/**
 * Tile geometry of the level-0 alignment grid for a padded frame: tiles of `tileSize`
 * level-0 px with 50% overlap (grid pitch = tileSize/2), tile (ix, iy) centered at
 * level-0 (ix+1, iy+1)*tileSize/2 (Bayer). `halfTile` is what the warp kernel receives —
 * Metal passes (downscale==2 ? 1 : downscale) * tile_size: for Bayer the grid PITCH in
 * sensor px (tile_size), for X-Trans the tile WIDTH in sensor px (downscale*tile_size,
 * named tile_width by the warp_xtrans kernel).
 */
export function alignmentGridGeometry(paddedW, paddedH, downscaleFactorArray, tileSizeArray) {
  const downscale = downscaleFactorArray[0];
  return {
    nTilesX: Math.floor(paddedW / (tileSizeArray[0] / 2)) - 1,
    nTilesY: Math.floor(paddedH / (tileSizeArray[0] / 2)) - 1,
    halfTile: (downscale === 2 ? 1 : downscale) * tileSizeArray[0],
    downscale,
    paddedW,   // whatever the caller passed — the LKR seed helpers require the
    paddedH,   // PADDED SENSOR dims (the warp's node centers live in sensor px)
  };
}

// Merge tile size in RGBA px (fixed by Swift's frequency implementation).
export const TILE_MERGE = 8;

// Per-iteration zero-padding shifts, port of:
//   shift_left   = i % 2 == 0 ? ts : 0;  shift_right = i % 2 == 1 ? ts : 0;
//   shift_top    = i < 3       ? ts : 0;  shift_bottom = i >= 3      ? ts : 0;
// The four displaced merge-tile grids suppress frequency-tiling artifacts; the four
// runs' results are averaged.
export const ITERATION_SHIFTS = [
  { left: 0, right: TILE_MERGE, top: TILE_MERGE, bottom: 0 },
  { left: TILE_MERGE, right: 0, top: TILE_MERGE, bottom: 0 },
  { left: 0, right: TILE_MERGE, top: 0, bottom: TILE_MERGE },
  { left: TILE_MERGE, right: 0, top: 0, bottom: TILE_MERGE },
];

/**
 * Frequency-merge geometry, port of the padding math in
 * align_merge_frequency_domain. The alignment pyramid uses
 * deriveAlignmentSetup (shared with the spatial pipeline); the merge canvas
 * fits image + tile_size_merge plus enough margin that
 * (W + 8 + 2·pad_merge) is a multiple of the 16-px merge-tile period.
 * Sensor-pixel dims.
 */
export function deriveFrequencySetup(width, height, alignment) {
  const tileFactor = alignment.tileSizeArray[alignment.nLevels - 1]
    * alignment.downscaleFactorArray.reduce((a, b) => a * b, 1);
  const padAlignX = Math.trunc((Math.ceil((width + TILE_MERGE) / tileFactor) * tileFactor - width - TILE_MERGE) / 2);
  const padAlignY = Math.trunc((Math.ceil((height + TILE_MERGE) / tileFactor) * tileFactor - height - TILE_MERGE) / 2);
  // Swift: crop_merge = floor(pad_align / (2·tile_size_merge)) · 2·tile_size_merge.
  // The canvas here already IS the post-crop size, so only the remainder survives as
  // pad_merge (the 0..15 px margin each side inside the canvas).
  const padMergeX = padAlignX % (2 * TILE_MERGE);
  const padMergeY = padAlignY % (2 * TILE_MERGE);
  const canvasW = width + TILE_MERGE + 2 * padMergeX;
  const canvasH = height + TILE_MERGE + 2 * padMergeY;
  const nTilesX = canvasW / (2 * TILE_MERGE);
  const nTilesY = canvasH / (2 * TILE_MERGE);
  if (!Number.isInteger(nTilesX) || !Number.isInteger(nTilesY)) {
    throw new Error(`frequency merge geometry: canvas ${canvasW}×${canvasH} is not a multiple of the ${2 * TILE_MERGE}-px merge-tile period`);
  }
  return { canvasW, canvasH, rgbaW: canvasW / 2, rgbaH: canvasH / 2, nTilesX, nTilesY, padMergeX, padMergeY };
}

// Guide texel size in sensor px: the CFA repeat width for Bayer (2), but 3
// for X-Trans — each 3×3 quadrant of the 6×6 cell (two transposes of each
// other on real RAF phase) contains all three colors, so the guide keeps
// 3-px texels and the unchanged 3×3 sr_stats window spans 9×9 sensor px
// (vs 18×18 at block=6, 6×6 on Bayer). The alignment pyramid base stays at
// the mosaic width — guideBlock is a guide/robustness/Ω quantity only.
export function srGuideBlock(mosaic) {
  return mosaic === 6 ? 3 : mosaic;
}

// CFA repeat-cell width of a decoded/test frame (2 Bayer / 6 X-Trans).
export function frameMosaic(frame) {
  return frame.mosaic ?? 2;
}

// Row-major per-position black levels are carried on the frame; several
// stages need only the (clamped) mean for pyramid pooling.
export function blackMean(frame) {
  return Math.max(0, frame.blackLevel.reduce((a, b) => a + b, 0) / frame.blackLevel.length);
}

// The frame's mosaic² CFA color table (0=R 1=G 2=B, row-major) when present
// and well-formed; Bayer falls back to RGGB (tests/synthetic frames may omit
// the table), other mosaics return null so callers can fail loudly instead
// of sampling the wrong colors.
export function frameCfa(frame) {
  const mosaic = frameMosaic(frame);
  if (Array.isArray(frame.cfa) && frame.cfa.length === mosaic * mosaic) return frame.cfa;
  return mosaic === 2 ? [0, 1, 1, 2] : null;
}

// Per-channel mean black pedestal [R,G,B] for a mosaic — the convention the
// linear-RGB DNGs (SR and LK-Reloaded) declare and invert. (Previously
// duplicated in merge_lkreloaded.js and main.js.)
export function black3(frame) {
  const mosaic = frameMosaic(frame);
  const cfa = frameCfa(frame) ?? [0, 1, 1, 2];
  const sum = [0, 0, 0], cnt = [0, 0, 0];
  for (let i = 0; i < mosaic * mosaic; i++) {
    const c = Math.min(2, Math.max(0, cfa[i % cfa.length] | 0));
    sum[c] += frame.blackLevel[i];
    cnt[c] += 1;
  }
  return sum.map((v, c) => v / Math.max(1, cnt[c]));
}

/**
 * Everything derivable from (reference frame, alignment options) once,
 * shared by the merges and (incrementally) the inspector. Pure derivation —
 * no GPU work, no numeric change versus computing the pieces inline.
 */
export function makeBurstSetup(frame, { tileSize, searchDistance } = {}) {
  const mosaic = frameMosaic(frame);
  const { width: W, height: H } = frame;
  const alignment = deriveAlignmentSetup(W, H, tileSize, searchDistance, mosaic);
  const gridGeometry = alignmentGridGeometry(
    Math.floor((W + 2 * alignment.padX) / mosaic),
    Math.floor((H + 2 * alignment.padY) / mosaic),
    alignment.downscaleFactorArray, alignment.tileSizeArray);
  return {
    W, H, mosaic,
    cfa: frameCfa(frame),
    white: frame.whiteLevel > 0 ? frame.whiteLevel : 65535,
    alignment, ...alignment,
    gridGeometry,
    guideBlock: srGuideBlock(mosaic),
    // Tile pitch in sensor px — what grid lookups interpolate over (see
    // merge_superres.js for the Bayer/X-Trans derivation).
    tileSensor: (alignment.tileSizeArray[0] * mosaic) / 2,
  };
}
