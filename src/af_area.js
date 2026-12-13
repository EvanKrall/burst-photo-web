// AF-area detection for the alignment inspector — reads the autofocus area from the
// reference frame's RAW maker notes and returns it as frame fractions, so the default
// subject area matches what the camera actually focused on (the Swift visualize branch
// read the same metadata from Nikon maker notes; flashraw does not expose it).
//
// Powered by @uswriting/exiftool: a full exiftool (13.42) running under zeroperl, a
// WASM Perl interpreter. The stack is big (~25 MB wasm + ~140 KB script) and slow to
// start (~0.5-3 s after the interpreter is compiled), so it is loaded lazily on the
// first inspection and run on the reference frame only. Requires the vendored copy in
// vendor/exiftool/ (scripts/vendor.mjs, run on postinstall/build).
//
// Nikon Z: AFInfo2 v0401 carries the AF area box + AFImageWidth/Height (the active
// sensor area flashraw decodes) — used verbatim. Fujifilm: FocusPixel is only a
// POINT (x y in the recorded-JPEG/EXIF image frame — ExifImageWidth/Height, e.g.
// 4416x2944 on a 6246x4170 decode; verified empirically on a real burst: the point
// sits at the ~98th detail percentile in all 12 frames under this reading and on
// flat background under the decoded-size reading). No box size is recorded
// (AFAreaPointSize is n/a in Wide/Tracking), so a 12%-of-frame box is synthesized
// around the point — subject-local, with enough alignment tiles/patches to rank
// and trial-align over. Sony: FocusLocation is [imageW, imageH, x, y] (origin
// top-left, self-contained fractions; point only → synthesized box as above).
// Panasonic: AFPointPosition is [x, y] fractions of the frame (point), with
// AFAreaSize [w, h] fractions on bodies that record it (real box when present).
// Olympus/OM: AFSelectedArea (else AFFocusArea) is [x, y, w, h] in AFFrameSize
// coordinates — a real box. Canon: AFInfo2/3 per-point center-origin lists
// (Y up on EOS) + selection/in-focus bitmasks — union of the selected points'
// boxes (verified on EOS RP/R5 samples: the R5 spot point lands mid-subject
// only under Y-up). Pentax (binary AFInfo tables) is NOT handled: its
// selection semantics need per-body verification first. Other makes either
// lack these tags or need extra work — the caller falls back to the default
// subject area.
//
// All coordinates above are in STORED (sensor) image space. decodeRaw rotates
// the mosaic into display orientation, so detectAfAreaRoi takes the frame's
// sensorOrientation and returns the roi transformed into the decoded frame's
// normalized coordinates (transformOrientationBox in src/raw.js).

let modPromise = null;
function loadExiftool() {
  if (!modPromise) modPromise = import('../vendor/exiftool/exiftool.js');
  return modPromise;
}

// zeroperl resolves its wasm relative to the *document* URL, not the module — override
// so it always loads the vendored copy regardless of where the page lives
const WASM_URL = new URL('../vendor/exiftool/zeroperl.wasm', import.meta.url);

// Synthesized box size (fraction of frame width/height) around a focus POINT
// (Fujifilm FocusPixel, Sony FocusLocation, Panasonic AFPointPosition).
export const FUJI_AF_BOX_FRACTION = 0.12;

// Numeric tag lookup: exact name, then Nikon:-prefixed, then any group
// (exiftool -G1 keys are "Group:Tag"; e.g. "EXIF:ExifImageWidth").
const num = (tags, name) => {
  let v = tags[name] ?? tags[`Nikon:${name}`];
  if (v == null) {
    const key = Object.keys(tags).find((k) => k.endsWith(`:${name}`));
    if (key) v = tags[key];
  }
  return typeof v === 'number' && Number.isFinite(v) ? v : null;
};

// exiftool -json reports multi-value tags as space-separated strings on some
// versions and number arrays on others (and -n changes rational formatting) —
// accept both, returning finite numbers or null.
function parseNumList(v) {
  if (Array.isArray(v)) {
    const out = v.map(Number);
    return out.length && out.every(Number.isFinite) ? out : null;
  }
  if (typeof v === 'string') {
    const out = v.trim().split(/\s+/).map(Number);
    return out.length && out.every(Number.isFinite) ? out : null;
  }
  if (typeof v === 'number' && Number.isFinite(v)) return [v];
  return null;
}

const tagList = (tags, name) => {
  let v = tags[name];
  if (v == null) {
    const key = Object.keys(tags).find((k) => k.endsWith(`:${name}`));
    if (key) v = tags[key];
  }
  return parseNumList(v);
};

// Box of `size` (frame fraction, per dimension) centered on a point, shifted
// inward at the edges so the size is preserved.
function pointBox(cx, cy, size = FUJI_AF_BOX_FRACTION) {
  if (!(cx >= 0 && cx <= 1 && cy >= 0 && cy <= 1)) return null;
  const x0 = Math.min(Math.max(cx - size / 2, 0), 1 - size);
  const y0 = Math.min(Math.max(cy - size / 2, 0), 1 - size);
  return { x0, y0, x1: x0 + size, y1: y0 + size };
}

/**
 * Fixed-size box (fraction of frame per dimension) centered on a roi's
 * center (shifted inward at edges). For SCORING (ROI sharpness ranking +
 * trial), the recorded AF box size is a camera setting (point size), not
 * subject information — and it is often only a few tiles across — so callers
 * use this fixed 12% box around the AF point instead of the recorded size.
 * (The inspector's displayed subject box keeps the recorded AF box.)
 */
export function fixedAfBox(roi, fraction = FUJI_AF_BOX_FRACTION) {
  if (!roi || !(fraction > 0)) return null;
  const s = Math.min(fraction, 1);
  const cx = (roi.x0 + roi.x1) / 2, cy = (roi.y0 + roi.y1) / 2;
  const x0 = Math.min(Math.max(cx - s / 2, 0), 1 - s);
  const y0 = Math.min(Math.max(cy - s / 2, 0), 1 - s);
  return { x0, y0, x1: x0 + s, y1: y0 + s };
}

const validBox = (roi) => roi
  && Object.values(roi).every((v) => Number.isFinite(v))
  && roi.x1 > roi.x0 && roi.y1 > roi.y0 && roi.x0 >= 0 && roi.y0 >= 0 && roi.x1 <= 1.001 && roi.y1 <= 1.001
  ? roi : null;

const unionBox = (a, b) => ({
  x0: Math.min(a.x0, b.x0), y0: Math.min(a.y0, b.y0),
  x1: Math.max(a.x1, b.x1), y1: Math.max(a.y1, b.y1),
});

// Canon AFInfo2/3: per-point lists in center-origin AFImage coordinates (Y
// up on EOS bodies, down on PowerShot — exiftool's tables). Selected points
// come from the AFPointsSelected bitmask (16-bit words), then AFPointsInFocus,
// then PrimaryAFPoint, then the single-valid-point case (ValidAFPoints==1,
// spot/single-point modes record only that entry). Box = union over points.
function canonAfRoi(tags) {
  const xs = tagList(tags, 'AFAreaXPositions');
  const ys = tagList(tags, 'AFAreaYPositions');
  const afw = num(tags, 'AFImageWidth');
  const afh = num(tags, 'AFImageHeight');
  if (!xs || !ys || !afw || !afh) return null;
  const n = Math.min(xs.length, ys.length);
  if (!n) return null;
  const widths = tagList(tags, 'AFAreaWidths');
  const heights = tagList(tags, 'AFAreaHeights');
  const scalarW = num(tags, 'AFAreaWidth');
  const scalarH = num(tags, 'AFAreaHeight');
  const sizeAt = (list, scalar, i) => (list && i < list.length ? list[i] : scalar);
  const decodeBits = (words) => {
    const out = [];
    if (words) words.forEach((word, wi) => {
      for (let b = 0; b < 16; b++) if ((word >>> b) & 1) out.push(wi * 16 + b);
    });
    return out;
  };
  let selected = decodeBits(tagList(tags, 'AFPointsSelected'));
  if (!selected.length) selected = decodeBits(tagList(tags, 'AFPointsInFocus'));
  if (!selected.length) {
    const primary = num(tags, 'PrimaryAFPoint');
    if (primary != null && primary >= 0 && primary < n) selected = [primary];
    else if (num(tags, 'ValidAFPoints') === 1) selected = [0];
    else return null;
  }
  const modelKey = tags['EXIF:Model'] != null ? 'EXIF:Model'
    : Object.keys(tags).find((k) => k.endsWith(':Model'));
  const yUp = !/powershot/i.test(String(tags[modelKey] ?? ''));
  let roi = null;
  for (const i of selected) {
    if (i >= n) continue;
    const cx = 0.5 + xs[i] / afw;
    const cy = yUp ? 0.5 - ys[i] / afh : 0.5 + ys[i] / afh;
    const w = sizeAt(widths, scalarW, i), h = sizeAt(heights, scalarH, i);
    let b;
    if (w > 0 && h > 0) {
      const wf = w / afw, hf = h / afh;
      b = { x0: cx - wf / 2, y0: cy - hf / 2, x1: cx + wf / 2, y1: cy + hf / 2 };
    } else {
      b = pointBox(cx, cy);
    }
    if (b) roi = roi ? unionBox(roi, b) : b;
  }
  return validBox(roi);
}

/**
 * Pure core: exiftool tag dict (one file, -G1 -json) → AF roi as frame fractions
 * {x0,y0,x1,y1} or null. Exported for unit tests (test/reference.mjs).
 */
export function afRoiFromTags(tags) {
  if (!tags || typeof tags !== 'object') return null;
  // Nikon: full AF area box relative to AFImageWidth/Height (the active area)
  const x = num(tags, 'AFAreaXPosition');
  const y = num(tags, 'AFAreaYPosition');
  const w = num(tags, 'AFAreaWidth');
  const h = num(tags, 'AFAreaHeight');
  const fw = num(tags, 'AFImageWidth');
  const fh = num(tags, 'AFImageHeight');
  if (x != null && y != null && w != null && h != null && fw && fh) {
    const roi = validBox({ x0: x / fw, y0: y / fh, x1: (x + w) / fw, y1: (y + h) / fh });
    if (roi) return roi;
  }
  // Olympus/OM: AFSelectedArea (else AFFocusArea) [x y w h] in AFFrameSize coords
  const afFrame = tagList(tags, 'AFFrameSize');
  if (afFrame && afFrame.length >= 2 && afFrame[0] > 0 && afFrame[1] > 0) {
    for (const name of ['AFSelectedArea', 'AFFocusArea']) {
      const b = tagList(tags, name);
      if (b && b.length >= 4 && b[2] > 0 && b[3] > 0) {
        const roi = validBox({
          x0: b[0] / afFrame[0], y0: b[1] / afFrame[1],
          x1: (b[0] + b[2]) / afFrame[0], y1: (b[1] + b[3]) / afFrame[1],
        });
        if (roi) return roi;
      }
    }
  }
  // Panasonic: AFPointPosition [x y] fractions (+ AFAreaSize [w h] fractions
  // on bodies that record it)
  const pana = tagList(tags, 'AFPointPosition');
  if (pana && pana.length >= 2) {
    const [cx, cy] = pana;
    const size = tagList(tags, 'AFAreaSize');
    if (size && size.length >= 2 && size[0] > 0 && size[1] > 0 && size[0] < 1 && size[1] < 1) {
      const x0 = Math.min(Math.max(cx - size[0] / 2, 0), 1 - size[0]);
      const y0 = Math.min(Math.max(cy - size[1] / 2, 0), 1 - size[1]);
      const roi = validBox({ x0, y0, x1: x0 + size[0], y1: y0 + size[1] });
      if (roi) return roi;
    }
    const roi = pointBox(cx, cy);
    if (roi) return roi;
  }
  // Canon: AFInfo2/3 point lists + selection bitmasks (center-origin coords)
  const canon = canonAfRoi(tags);
  if (canon) return canon;
  // Sony: FocusLocation [imageW imageH x y] (origin top-left), self-contained
  const sony = tagList(tags, 'FocusLocation');
  if (sony && sony.length >= 4 && sony[0] > 0 && sony[1] > 0) {
    const roi = pointBox(sony[2] / sony[0], sony[3] / sony[1]);
    if (roi) return roi;
  }
  // Fujifilm: focus point (EXIF-image coordinates) → synthesized box
  const point = tagList(tags, 'FocusPixel');
  if (point && point.length >= 2) {
    const exifW = num(tags, 'ExifImageWidth') ?? num(tags, 'ImageWidth');
    const exifH = num(tags, 'ExifImageHeight') ?? num(tags, 'ImageHeight');
    if (exifW && exifH) {
      const roi = pointBox(point[0] / exifW, point[1] / exifH);
      if (roi) return roi;
    }
  }
  return null;
}

/**
 * Detect the AF area of one RAW file.
 * @param {string} name file name (extension drives exiftool's format detection)
 * @param {Blob|File} file the RAW file
 * @param {number} [orientation=1] the frame's sensorOrientation (EXIF code the
 *   decode rotated by): the returned fractions are in the DECODED frame's
 *   coordinates, i.e. the sensor-order roi transformed by that orientation.
 * @returns {Promise<{x0:number,y0:number,x1:number,y1:number}|null>} AF area as
 *   fractions of the (display-oriented) frame (top-left origin), or null when
 *   unavailable/undecodable.
 */
export async function detectAfAreaRoi(name, file, orientation = 1) {
  const { parseMetadata } = await loadExiftool();
  const result = await parseMetadata(
    { name, data: new Uint8Array(await file.arrayBuffer()) },
    {
      args: ['-json', '-n', '-G1',
             '-Nikon:AFImageWidth', '-Nikon:AFImageHeight',
             '-Nikon:AFAreaXPosition', '-Nikon:AFAreaYPosition',
             '-Nikon:AFAreaWidth', '-Nikon:AFAreaHeight',
             '-FujiFilm:FocusPixel',
             '-Sony:FocusLocation',
             '-Canon:AFAreaXPositions', '-Canon:AFAreaYPositions',
             '-Canon:AFAreaWidths', '-Canon:AFAreaHeights',
             '-Canon:AFAreaWidth', '-Canon:AFAreaHeight',
             '-Canon:AFImageWidth', '-Canon:AFImageHeight',
             '-Canon:AFPointsSelected', '-Canon:AFPointsInFocus',
             '-Canon:PrimaryAFPoint', '-Canon:ValidAFPoints',
             '-EXIF:Model',
             '-Panasonic:AFPointPosition', '-Panasonic:AFAreaSize',
             '-Olympus:AFFrameSize', '-Olympus:AFSelectedArea', '-Olympus:AFFocusArea',
             '-EXIF:ExifImageWidth', '-EXIF:ExifImageHeight',
             '-File:ImageWidth', '-File:ImageHeight'],
      transform: (data) => JSON.parse(data),
      fetch: () => fetch(WASM_URL),
    },
  );
  if (!result.success || !Array.isArray(result.data) || !result.data.length) return null;
  const roi = afRoiFromTags(result.data[0]);
  if (!roi || orientation === 1) return roi;
  // maker-note coordinates are sensor-order; the decoded frame is display-order
  const { transformOrientationBox } = await import('./raw.js');
  return transformOrientationBox(roi, orientation);
}
