// Minimal DNG writer: produces an uncompressed 16-bit Bayer DNG (the same raw
// layout Android phones emit via the Camera2 API) with CFA / black / white
// level / color matrix tags derived from the reference frame, plus an EXIF
// sub-IFD carrying burst-adjusted capture parameters.
//
// File structure follows the DNG spec: IFD0 holds a reduced-resolution RGB
// thumbnail (≤256 px, uncompressed TIFF — what Adobe DNG Converter embeds and
// what macOS Finder uses for file icons; without one, Finder falls back to
// decoding the raw itself and shows black icons for our minimal DNGs), and the
// raw image lives in a SubIFD referenced by the SubIFDs tag (330). The
// thumbnail is developed with the SAME flashraw chain as the in-app views and
// Quick Look (src/raw.js developPreview: demosaic, as-shot WB, color matrix,
// sRGB) on a parity-preserving pooled-down copy of the Bayer mosaic — so the
// icon matches what the user sees everywhere else.
//
// This is a PoC subset of Burst Photo's texture_to_dng() (Adobe DNG SDK based):
// it does not copy lens-correction opcodes, profiles, or the full EXIF/maker-note
// blocks. Metadata semantics follow Google's HDR+ convention:
//   - ExposureTime = TOTAL integration time (sum over the burst)
//   - ISOSpeedRatings = reference ISO / number of shots
//
// Linear DNG output (meta.linear === true, used by the super-resolution merge,
// which produces full RGB instead of a Bayer mosaic): the raw SubIFD stores
// interleaved 16-bit RGB with PhotometricInterpretation = LinearRaw (34892)
// instead of CFA — a "pre-demosaicked DNG" per the DNG spec. All other tags
// (color matrix, AsShotNeutral, EXIF) are unchanged, so RAW converters treat it
// like camera raw. blackLevel must be [r, g, b] (one value per channel) for
// linear output; a UNIFORM black level is baked into the sample data and
// retagged BlackLevel=0 — darktable/RawSpeed doesn't subtract BlackLevel from
// LinearRaw samples (pink cast), and Adobe's merged linear DNGs use the same
// zero-black convention. Linear raw data is compressed
// with lossless JPEG (ISO/IEC 14495-1, Compression tag 259 = 7, src/ljpeg.js)
// — the same raw compression Adobe DNG Converter, Google's HDR+ linear DNGs
// and the Burst Photo desktop app use — typically halving the download size,
// or with JPEG XL (DNG 1.7, Compression 52546, src/jxl.js) when the smallest
// download (lossy) or the tightest lossless encoding matters more than
// universal reader support: the image is tiled (1024 px, TIFF tiling tags) and
// each tile is an independent JXL bare codestream — lossy at a butteraugli
// distance scaled to the white level (max error ~0.5–1% of white, near 5–15%
// of the raw size) or lossless (bit-exact, usually smaller than the LJPEG
// encoding). JXL requires DNGVersion/DNGBackwardVersion 1.7.0.0 and a 1.7
// reader (Adobe, LibRaw, flashraw — the in-app decoder — decode it;
// darktable/RawSpeed still reject Compression 52546 and drop the image).
// flashraw decodes all of this, so the in-app Merged view and thumbnails
// develop the compressed bytes unchanged. Bayer DNGs stay uncompressed
// (phone-DNG style); pass compression: 'ljpeg' | 'jxl' | 'jxl-lossless' |
// 'none' to override.
//
// @param {Uint16Array} pixels CFA mosaic (Bayer 2x2 / X-Trans 6x6), width*height
// @param {object} meta {
//   width, height,
//   blackLevel: number|number[] (mosaic² per-position values, or a scalar), whiteLevel,
//   cfa: number[mosaic²] (0=R,1=G,2=B row-major),
//   colorMatrix: number[9]|null, whiteBalance: [r,g,b,g2]|null,
//   orientation: 1..8, make, model,
//   exif: { exposureTime (s, TOTAL), iso (effective), fNumber, focalLength, captureTime }
// }
// @returns {Promise<Uint8Array>} DNG file bytes

import { developPreview } from './raw.js'; // lazy cycle: raw.js needs writeDNG for developBayer
import { encodeLosslessJPEG, encodeLosslessJPEGParallel, encodeLosslessJPEGStreamed } from './ljpeg.js';
import { encodeJxlTilesParallel, encodeJxlTilesStreamed, jxlDistanceForWhite, JXL_TILE, JXL_QUALITY_DEFAULT } from './jxl.js';

// TIFF field types
const BYTE = 1, ASCII = 2, SHORT = 3, LONG = 4, RATIONAL = 5, UNDEFINED = 7, SRATIONAL = 10;

// Host byte order probe (for the uncompressed-strip fast memcpy below).
const HOST_LITTLE_ENDIAN = new Uint8Array(new Uint16Array([1]).buffer)[0] === 1;

// EXIF tags (subset)
const TAG_EXIF_IFD_POINTER = 34665;
const TAG_EXPOSURE_TIME = 33434;
const TAG_F_NUMBER = 33437;
const TAG_ISO_SPEED_RATINGS = 34855;
const TAG_EXIF_VERSION = 0x9000;      // 36864
const TAG_DATE_TIME_ORIGINAL = 0x9003; // 36867
const TAG_FOCAL_LENGTH = 0x920A;      // 37386

class IFDEntry {
  constructor(tag, type, values) {
    this.tag = tag;
    this.type = type;
    this.values = values;
    this.outOfLineOffset = null; // assigned during layout for values > 4 bytes
  }
  get count() {
    return Array.isArray(this.values) ? this.values.length : 1;
  }
  get byteLength() {
    const n = this.count;
    switch (this.type) {
      case BYTE: case ASCII: case UNDEFINED: return n;
      case SHORT: return n * 2;
      case LONG: return n * 4;
      case RATIONAL: case SRATIONAL: return n * 8;
      default: throw new Error(`unsupported type ${this.type}`);
    }
  }
}

function rational(num, den = 1) {
  return [num, den];
}

// DNG spec: IFD0 thumbnail ≤ 256 px per side.
const THUMB_MAX_PX = 256;
// Placeholder thumbnail for DNGs that don't need a real one (developBayer's
// temp files, or the rare case where the thumbnail develop itself fails): keeps
// the IFD0 structure identical (always a thumbnail image) at 3 bytes' cost.
const ONE_PIXEL_THUMB = { width: 1, height: 1, bytes: new Uint8Array([0, 0, 0]) };

function strBytes(s) {
  return [...new TextEncoder().encode(s), 0]; // NUL-terminated
}

const align2 = (n) => n + (n % 2);

function tiffDateTime(iso) {
  // "2024-06-01T12:00:00.123+02:00" -> "2024:06:01 12:00:00"
  if (typeof iso !== 'string' || iso.length < 19) return null;
  const s = iso.slice(0, 19).replace(/-/g, ':').replace('T', ' ');
  return /^\d{4}:\d{2}:\d{2} \d{2}:\d{2}:\d{2}$/.test(s) ? s : null;
}

// Opt-in phase timing: pass a plain object as `profile` and writeDNG fills it
// with cumulative milliseconds per phase (thumbnail.pool, ljpeg.histogram, …).
// The calls are guarded so the normal path pays only a property check.
function timed(profile, name, fn) {
  if (!profile) return fn();
  const t = performance.now();
  const r = fn();
  profile[name] = (profile[name] || 0) + (performance.now() - t);
  return r;
}

export async function writeDNG(pixels, meta, { thumbnail = 'auto', compression = 'auto', predictor, restartRows, profile = null, workers = 0, jxlQuality = JXL_QUALITY_DEFAULT } = {}) {
  // 'auto': lossless JPEG for linear RGB output (the big pre-demosaicked
  // downloads), uncompressed phone-DNG style Bayer otherwise.
  const rawCompression = compression === 'auto'
    ? (meta.linear === true ? 'ljpeg' : 'none')
    : compression;
  if (rawCompression !== 'ljpeg' && rawCompression !== 'jxl' && rawCompression !== 'jxl-lossless' && rawCompression !== 'none') {
    throw new Error(`writeDNG: compression must be 'auto' | 'ljpeg' | 'jxl' | 'jxl-lossless' | 'none', got ${compression}`);
  }
  if ((rawCompression === 'jxl' || rawCompression === 'jxl-lossless') && meta.linear !== true) {
    throw new Error("writeDNG: JPEG XL compression applies to linear RGB DNGs only (Bayer output stays uncompressed)");
  }
  // Linear RGB only: bake a uniform black level into the sample data and retag
  // BlackLevel=0 / WhiteLevel−black. darktable/RawSpeed never subtracts
  // BlackLevel from LinearRaw samples, so the leftover +black offset gets
  // white-balanced per channel downstream and renders as a strong pink/magenta
  // cast (Apple ImageIO and RawTherapee subtract it correctly). Adobe's own
  // merged linear DNGs use the same zero-black convention, so this is strictly
  // more portable. Non-uniform per-channel black is left alone (it would need
  // per-channel WhiteLevel tags); Bayer is untouched (darktable handles CFA
  // black levels correctly). The data is copied, never mutated in place: the
  // caller may re-encode the same buffer (e.g. after toggling compression)
  // and would otherwise double-subtract.
  if (meta.linear === true
      && Array.isArray(meta.blackLevel) && meta.blackLevel.length === 3
      && meta.blackLevel.every((b) => Number.isFinite(b) && b === meta.blackLevel[0] && b > 0)) {
    const bl = meta.blackLevel[0];
    const white = Number.isFinite(meta.whiteLevel) && meta.whiteLevel > 0 ? meta.whiteLevel : 65535;
    const baked = new Uint16Array(pixels.length);
    for (let i = 0; i < pixels.length; i++) {
      const v = pixels[i] - bl;
      baked[i] = v < 0 ? 0 : v;
    }
    pixels = baked;
    meta = { ...meta, blackLevel: [0, 0, 0], whiteLevel: white - bl };
  }
  // Compress before layout: the stream length feeds the IFD/strip sizes, and
  // the worker-parallel encoder is async. Start it before the thumbnail so the
  // large frame's box-pooling (main thread) overlaps the workers' entropy
  // coding. buildDng still handles the sync case (thumbnail temp DNGs).
  let rawStreamResult = null;
  let rawStream = null;
  if (rawCompression === 'ljpeg') {
    const t = profile ? performance.now() : 0;
    const encode = encodeLosslessJPEGParallel(pixels, {
      width: meta.width,
      height: meta.height,
      components: meta.linear === true ? 3 : 1,
      predictor: predictor ?? 1,
      restartRows,
      profile,
      workers,
    });
    // settle errors into a value so an early rejection is not reported as
    // unhandled while the thumbnail below is being developed
    rawStreamResult = encode.then(
      (bytes) => {
        if (profile) profile['ljpeg.total'] = (profile['ljpeg.total'] || 0) + (performance.now() - t);
        return { bytes };
      },
      (error) => {
        if (profile) profile['ljpeg.total'] = (profile['ljpeg.total'] || 0) + (performance.now() - t);
        return { error };
      },
    );
  }
  let jxlResult = null;
  if (rawCompression === 'jxl' || rawCompression === 'jxl-lossless') {
    const lossless = rawCompression === 'jxl-lossless';
    if (!lossless && !(Number.isFinite(jxlQuality) && jxlQuality > 0 && jxlQuality <= 25)) {
      throw new Error(`writeDNG: jxlQuality must be a distance multiplier in (0, 25], got ${jxlQuality}`);
    }
    const t = profile ? performance.now() : 0;
    const encode = encodeJxlTilesParallel(pixels, {
      width: meta.width,
      height: meta.height,
      components: 3,
      lossless,
      distance: lossless ? 0 : jxlDistanceForWhite(meta.whiteLevel, jxlQuality),
      profile,
      workers,
    });
    // settle errors into a value so an early rejection is not reported as
    // unhandled while the thumbnail below is being developed
    jxlResult = encode.then(
      (result) => {
        if (profile) profile['jxl.total'] = (profile['jxl.total'] || 0) + (performance.now() - t);
        return { tiles: result.tiles };
      },
      (error) => {
        if (profile) profile['jxl.total'] = (profile['jxl.total'] || 0) + (performance.now() - t);
        return { error };
      },
    );
  }

  let thumb = ONE_PIXEL_THUMB;
  if (thumbnail === 'auto') {
    const t = profile ? performance.now() : 0;
    try {
      thumb = await developThumbnail(pixels, meta, profile);
    } catch (err) {
      console.warn(`[dng_writer] thumbnail develop failed (${err.message}) — embedding a placeholder`);
    }
    if (profile) profile['thumbnail.total'] = (profile['thumbnail.total'] || 0) + (performance.now() - t);
  } else if (thumbnail) {
    thumb = thumbnail;
  }

  if (rawStreamResult) {
    const result = await rawStreamResult;
    if (result.error) throw result.error;
    rawStream = result.bytes;
  }
  let jxlTiles = null;
  if (jxlResult) {
    const result = await jxlResult;
    if (result.error) throw result.error;
    jxlTiles = result.tiles;
  }
  return buildDng(pixels, meta, thumb, { compression: rawCompression, predictor, restartRows, profile, rawStream, jxlTiles });
}

/** Streamed thumbnail development for writeDNGFromOpfs: box-pool rows
 *  straight from the row source (never materializing the full image),
 *  then run the same flashraw develop chain as developThumbnail.
 *  Linear RGB pools triplets; Bayer pools same-CFA sites only (the
 *  poolBayer contract: output (bx,by) averages block sites whose
 *  global col/row mod mosaic equal bx/by mod mosaic — factor is a
 *  mosaic multiple, so in-block offsets carry the global phase). */
async function developThumbnailFromRows(readRows, meta, profile = null) {
  const mosaic = Array.isArray(meta.cfa) && Number.isInteger(Math.sqrt(meta.cfa.length))
    ? Math.sqrt(meta.cfa.length) : 2;
  const target = THUMB_MAX_PX;
  const f = Math.max(mosaic, Math.ceil(Math.max(meta.width, meta.height) / target));
  const factor = f + ((mosaic - (f % mosaic)) % mosaic);
  const sw = Math.max(2, Math.floor(meta.width / factor));
  const sh = Math.max(2, Math.floor(meta.height / factor));
  const linear = meta.linear === true;
  const small = new Uint16Array(sw * sh * (linear ? 3 : 1));
  await timedAsync(profile, 'thumbnail.pool', async () => {
    for (let by = 0; by < sh; by++) {
      const ry0 = by * factor;
      const ry1 = Math.min(meta.height, ry0 + factor);
      const rows = await readRows(ry0, ry1);
      const rowCount = ry1 - ry0;
      for (let bx = 0; bx < sw; bx++) {
        const rx0 = bx * factor;
        const cols = Math.min(factor, meta.width - rx0);
        if (linear) {
          let r = 0, g = 0, b = 0;
          for (let dy = 0; dy < rowCount; dy++) {
            let i = (dy * meta.width + rx0) * 3;
            for (let dx = 0; dx < cols; dx++, i += 3) {
              r += rows[i]; g += rows[i + 1]; b += rows[i + 2];
            }
          }
          const n = rowCount * cols;
          const o = (by * sw + bx) * 3;
          small[o] = Math.round(r / n);
          small[o + 1] = Math.round(g / n);
          small[o + 2] = Math.round(b / n);
        } else {
          let sum = 0, n = 0;
          for (let dy = 0; dy < rowCount; dy++) {
            if ((ry0 + dy) % mosaic !== by % mosaic) continue;
            const base = dy * meta.width + rx0;
            for (let dx = 0; dx < cols; dx++) {
              if ((rx0 + dx) % mosaic !== bx % mosaic) continue;
              sum += rows[base + dx]; n++;
            }
          }
          small[by * sw + bx] = n ? Math.round(sum / n) : 0;
        }
      }
    }
  });
  const temp = timed(profile, 'thumbnail.tempDng', () =>
    buildDng(small, { ...meta, width: sw, height: sh }, ONE_PIXEL_THUMB, { compression: 'none', profile }));
  const dev = await timed(profile, 'thumbnail.develop', () =>
    developPreview(temp, { demosaic: 'bilinear' }));
  const out = new Uint8Array(dev.width * dev.height * 3);
  for (let i = 0, j = 0; i < dev.rgba.length; i += 4) {
    out[j++] = dev.rgba[i];
    out[j++] = dev.rgba[i + 1];
    out[j++] = dev.rgba[i + 2];
  }
  return { width: dev.width, height: dev.height, bytes: out };
}

async function timedAsync(profile, key, fn) {
  if (!profile) return fn();
  const t = performance.now();
  try { return await fn(); } finally { profile[key] = (profile[key] || 0) + (performance.now() - t); }
}

/**
 * Streamed twin of writeDNG for pixel data that lives in a File (typically
 * OPFS) instead of a resident Uint16Array: rows are read on demand for the
 * thumbnail pool and the LJPEG encode (written band-by-band to a temp OPFS
 * file), and the returned Blob is [header, rawFile] — no full-image or
 * full-file buffer is ever allocated. Used by the SR streaming path
 * (linear RGB) and the frequency striped path (Bayer mosaic).
 *
 * @param {File|Blob} file  interleaved 16-bit samples, row-major
 * @param {object} meta     same shape as writeDNG's meta
 * @param {object} opts     { compression, predictor, restartRows, profile,
 *   rawTempHandle } — rawTempHandle is an OPFS file handle for the encoded
 *   stream temp file (required when compressing or baking black level).
 * @returns {Promise<Blob>} the complete DNG
 */
export async function writeDNGFromOpfs(file, meta, { compression = 'auto', predictor, restartRows, profile = null, rawTempHandle = null, thumbnail = true, jxlQuality = JXL_QUALITY_DEFAULT } = {}) {
  const linear = meta.linear === true;
  const components = linear ? 3 : 1;
  const rawCompression = compression === 'auto'
    ? (linear ? 'ljpeg' : 'none')
    : compression;
  if (rawCompression !== 'ljpeg' && rawCompression !== 'jxl' && rawCompression !== 'jxl-lossless' && rawCompression !== 'none') {
    throw new Error(`writeDNGFromOpfs: compression must be 'auto' | 'ljpeg' | 'jxl' | 'jxl-lossless' | 'none', got ${compression}`);
  }
  if ((rawCompression === 'jxl' || rawCompression === 'jxl-lossless') && !linear) {
    throw new Error("writeDNGFromOpfs: JPEG XL compression applies to linear RGB DNGs only (Bayer output stays uncompressed)");
  }
  // mirror writeDNG's uniform-black bake for linear output (per row chunk)
  let meta2 = meta;
  let bakeBl = 0;
  if (linear
    && Array.isArray(meta.blackLevel) && meta.blackLevel.length === 3
    && meta.blackLevel.every((b) => Number.isFinite(b) && b === meta.blackLevel[0] && b > 0)) {
    bakeBl = meta.blackLevel[0];
    const white = Number.isFinite(meta.whiteLevel) && meta.whiteLevel > 0 ? meta.whiteLevel : 65535;
    meta2 = { ...meta, blackLevel: [0, 0, 0], whiteLevel: white - bakeBl };
  }
  const rowBytes = meta.width * components * 2;
  const readRows = async (y0, y1) => {
    const buf = await file.slice(y0 * rowBytes, y1 * rowBytes).arrayBuffer();
    const px = new Uint16Array(buf);
    if (bakeBl > 0) {
      for (let i = 0; i < px.length; i++) {
        const v = px[i] - bakeBl;
        px[i] = v < 0 ? 0 : v;
      }
    }
    return px;
  };

  let thumb = ONE_PIXEL_THUMB;
  try {
    thumb = thumbnail === false ? ONE_PIXEL_THUMB
      : await developThumbnailFromRows(readRows, meta2, profile);
  } catch (err) {
    console.warn(`[dng_writer] streamed thumbnail failed (${err.message}) — embedding a placeholder`);
  }

  let rawBlob;
  let rawLength;
  let jxlTiles = null;
  if (rawCompression === 'ljpeg') {
    if (!rawTempHandle) throw new Error('writeDNGFromOpfs: ljpeg compression needs a rawTempHandle (OPFS temp file)');
    const writable = await rawTempHandle.createWritable();
    try {
      const enc = await encodeLosslessJPEGStreamed(readRows, {
        width: meta.width, height: meta.height, components, precision: 16,
        predictor: predictor ?? 1, restartRows, profile,
        onHead: async (head) => { await writable.write(head); },
      }, async (chunk) => { await writable.write(chunk); });
      await writable.write(new Uint8Array([0xff, 0xd9]));
      rawLength = enc.encodedLength;
    } finally {
      await writable.close();
    }
    rawBlob = await rawTempHandle.getFile();
    rawLength = rawBlob.size;
  } else if (rawCompression === 'jxl' || rawCompression === 'jxl-lossless') {
    // one tile-row of pixels is resident at a time; tiles stream to the temp
    // file in row-major order as they are encoded, so the tile offsets the
    // header records (cumulative sums of the tile byte counts) match the file
    const lossless = rawCompression === 'jxl-lossless';
    if (!lossless && !(Number.isFinite(jxlQuality) && jxlQuality > 0 && jxlQuality <= 25)) {
      throw new Error(`writeDNGFromOpfs: jxlQuality must be a distance multiplier in (0, 25], got ${jxlQuality}`);
    }
    if (!rawTempHandle) throw new Error('writeDNGFromOpfs: jxl compression needs a rawTempHandle (OPFS temp file)');
    const writable = await rawTempHandle.createWritable();
    try {
      const encoded = await encodeJxlTilesStreamed(readRows, {
        width: meta.width, height: meta.height, components,
        lossless,
        distance: lossless ? 0 : jxlDistanceForWhite(meta2.whiteLevel, jxlQuality),
        profile,
      }, async (bytes) => { await writable.write(bytes); });
      jxlTiles = encoded.tiles;
    } finally {
      await writable.close();
    }
    rawBlob = await rawTempHandle.getFile();
    rawLength = rawBlob.size;
  } else if (bakeBl > 0) {
    if (!rawTempHandle) throw new Error('writeDNGFromOpfs: black-level bake needs a rawTempHandle (OPFS temp file)');
    const writable = await rawTempHandle.createWritable();
    try {
      for (let y0 = 0; y0 < meta.height; y0 += 64) {
        await writable.write(await readRows(y0, Math.min(meta.height, y0 + 64)));
      }
    } finally {
      await writable.close();
    }
    rawBlob = await rawTempHandle.getFile();
    rawLength = rawBlob.size;
  } else {
    rawBlob = file;
    rawLength = meta.width * meta.height * components * 2;
  }

  const { head } = buildDng(null, meta2, thumb, {
    compression: rawCompression, predictor, restartRows, profile,
    rawStream: new Uint8Array(0), rawLengthOverride: rawLength, skipRawCopy: true, jxlTiles,
  });
  return new Blob([head, rawBlob], { type: 'image/x-adobe-dng' });
}

// Pool the CFA mosaic down by a factor f that is a MULTIPLE of the mosaic cell width
// m (2 Bayer / 6 X-Trans): output site (x, y) averages the input sites of the SAME CFA
// position inside its f×f block. f ≡ 0 (mod m) is what preserves the phase — input site
// (x·f + a, y·f + b) has CFA position (a % m, b % m), so scanning each axis from
// x % m / y % m in steps of m lands on matching CFA sites.
function poolBayer(pixels, W, H, outW, outH, f, m = 2) {
  const out = new Uint16Array(outW * outH);
  for (let y = 0; y < outH; y++) {
    const sy0 = y * f;
    const rows = Math.min(f, H - sy0);
    const offY = y % m;
    for (let x = 0; x < outW; x++) {
      const sx0 = x * f;
      const cols = Math.min(f, W - sx0);
      let sum = 0, n = 0;
      for (let b = offY; b < rows; b += m) {
        let i = (sy0 + b) * W + sx0;
        for (let a = x % m; a < cols; a += m) {
          sum += pixels[i + a];
          n++;
        }
      }
      out[y * outW + x] = n ? Math.round(sum / n) : 0;
    }
  }
  return out;
}

// Box-average an interleaved RGB image down by an integer factor (linear DNG
// thumbnails). Every channel is averaged over the same pixels, so no parity
// bookkeeping is needed. Bounds are resolved once per output pixel rather than
// tested per sample — this runs over the whole 100+ Mpx frame.
function poolRgb(pixels, W, H, outW, outH, f) {
  const out = new Uint16Array(outW * outH * 3);
  for (let y = 0; y < outH; y++) {
    const sy0 = y * f;
    const rows = Math.min(f, H - sy0);
    for (let x = 0; x < outW; x++) {
      const sx0 = x * f;
      const cols = Math.min(f, W - sx0);
      let r = 0, g = 0, b = 0;
      for (let dy = 0; dy < rows; dy++) {
        let i = ((sy0 + dy) * W + sx0) * 3;
        for (let dx = 0; dx < cols; dx++, i += 3) {
          r += pixels[i]; g += pixels[i + 1]; b += pixels[i + 2];
        }
      }
      const n = rows * cols;
      const o = (y * outW + x) * 3;
      out[o] = Math.round(r / n);
      out[o + 1] = Math.round(g / n);
      out[o + 2] = Math.round(b / n);
    }
  }
  return out;
}

// Develop the ≤256 px thumbnail through the flashraw chain on a pooled-down
// copy of the mosaic (developing the full ~24 MP frame would be 100× the work
// for the same 252×168 result). Uses buildDng on the small mosaic — NOT
// writeDNG — to avoid infinite recursion. Linear RGB input is pooled with a
// plain box average and marked linear so the temp DNG decodes the same way.
async function developThumbnail(pixels, meta, profile = null) {
  const mosaic = Array.isArray(meta.cfa) && Number.isInteger(Math.sqrt(meta.cfa.length))
    ? Math.sqrt(meta.cfa.length) : 2;
  // Pool target: the Bayer raw path develops with 'half-size' (dims halve), so pool
  // toward 2·THUMB_MAX_PX; every full-size develop (X-Trans 'auto', linear 'bilinear')
  // pools directly to THUMB_MAX_PX — otherwise the embedded thumbnail would exceed the
  // DNG spec's 256-px IFD0 limit. Round UP to a multiple of the mosaic cell —
  // f + (f % mosaic) happens to work for Bayer (m=2 is always even after this) but is
  // wrong for m=6: 25 → 26, and a 26-px pool block shifts the CFA phase every block,
  // scrambling the pooled mosaic's colors.
  const target = meta.linear || mosaic !== 2 ? THUMB_MAX_PX : 2 * THUMB_MAX_PX;
  // Long side drives the factor: frames are display-oriented at decode, so a
  // portrait frame's long side is its height (width-based sizing would embed
  // an over-spec >256px thumbnail).
  const f = Math.max(mosaic, Math.ceil(Math.max(meta.width, meta.height) / target));
  const factor = f + ((mosaic - (f % mosaic)) % mosaic);
  const sw = Math.max(2, Math.floor(meta.width / factor));
  const sh = Math.max(2, Math.floor(meta.height / factor));
  const small = timed(profile, 'thumbnail.pool', () => meta.linear
    ? poolRgb(pixels, meta.width, meta.height, sw, sh, factor)
    : poolBayer(pixels, meta.width, meta.height, sw, sh, factor, mosaic));
  const temp = timed(profile, 'thumbnail.tempDng', () =>
    buildDng(small, { ...meta, width: sw, height: sh }, ONE_PIXEL_THUMB, { compression: 'none', profile }));
  // Bayer keeps 'half-size' (cheap, exact 2x2 subsample). flashraw's half-size is
  // Bayer-specific — on X-Trans it samples a fixed subset of the 6-periodic CFA
  // (residual dot lattice, G−R swings >100 levels across (x%3,y%3) phases), so the
  // thumbnail develops with 'auto' instead; at ≤256 px the cost is negligible.
  const dev = await timed(profile, 'thumbnail.develop', () =>
    developPreview(temp, { demosaic: meta.linear ? 'bilinear' : mosaic === 2 ? 'half-size' : 'auto' }));
  const bytes = timed(profile, 'thumbnail.rgbCopy', () => {
    const out = new Uint8Array(dev.width * dev.height * 3);
    for (let i = 0, j = 0; i < dev.rgba.length; i += 4) {
      out[j++] = dev.rgba[i];
      out[j++] = dev.rgba[i + 1];
      out[j++] = dev.rgba[i + 2];
    }
    return out;
  });
  return { width: dev.width, height: dev.height, bytes };
}

function buildDng(pixels, meta, thumb, { compression = 'none', predictor, restartRows, profile = null, rawStream = null, jxlTiles = null, rawLengthOverride = null, skipRawCopy = false } = {}) {
  const thumbW = thumb.width;
  const thumbH = thumb.height;
  const thumbBytes = thumb.bytes;
  const { width, height } = meta;
  const orientation =
    Number.isFinite(meta.orientation) && meta.orientation >= 1 && meta.orientation <= 8
      ? meta.orientation
      : 1;
  const linear = meta.linear === true;
  const bytesPerPixel = linear ? 6 : 2; // interleaved RGB16 vs single-channel Bayer
  const ljpeg = compression === 'ljpeg';
  // DNG 1.7: tiled, one bare JXL codestream per tile (Compression 52546 covers
  // lossy and lossless alike — the tiles themselves carry that distinction)
  const jxl = compression === 'jxl' || compression === 'jxl-lossless';
  const tiled = jxl;
  // Tile geometry (TIFF tiling: TileWidth/TileLength are the FULL tile; edge
  // tiles store their partial extent). Row-major order everywhere — the
  // offsets/byte-counts arrays and the mux both follow the grid.
  const tileW = tiled ? Math.min(JXL_TILE, width) : 0;
  const tileH = tiled ? Math.min(JXL_TILE, height) : 0;
  const tilesDown = tiled ? Math.ceil(height / tileH) : 0;
  const tilesAcross = tiled ? Math.ceil(width / tileW) : 0;
  const tileCount = tiled ? tilesAcross * tilesDown : 0;
  if (jxlTiles && jxlTiles.length !== tileCount) {
    throw new Error(`buildDng: expected ${tileCount} JXL tiles for ${width}×${height}, got ${jxlTiles.length}`);
  }
  const tileLen = (t) => (t.bytes ? t.bytes.length : t.length); // resident vs streamed-table entries
  const tileCounts = tiled ? jxlTiles.map(tileLen) : null;
  // Compress up front: the JPEG stream length feeds the IFD layout (strip byte
  // count and file length) below. Single-component for Bayer, 3 for linear RGB.
  // writeDNG pre-encodes (possibly on workers) and passes rawStream / jxlTiles;
  // the temp thumbnail DNGs call buildDng directly and use the sync encoder here.
  const jpegBytes = ljpeg
    ? (rawStream ?? timed(profile, 'ljpeg.total', () => encodeLosslessJPEG(pixels, {
        width,
        height,
        components: linear ? 3 : 1,
        // Predictor 1 (the default here) is the DNG raw convention (Adobe DNG
        // Converter, Google HDR+ linear DNGs) and the only predictor whose
        // restart-interval boundary handling agrees across the spec (T.81
        // §H.1.2.1), the Adobe DNG SDK and flashraw's decoder — flashraw
        // continues the row-above context across restarts for predictors ≥ 2
        // instead of resetting it. Other predictors remain selectable for
        // single-interval streams via the writeDNG `predictor` option.
        predictor: predictor ?? 1,
        restartRows,
        profile,
      })))
    : null;
  const rawByteCount = skipRawCopy ? rawLengthOverride
    : ljpeg ? jpegBytes.length
    : jxl ? tileCounts.reduce((s, n) => s + n, 0)
    : width * height * bytesPerPixel;

  const blackLevels = Array.isArray(meta.blackLevel) ? meta.blackLevel : [meta.blackLevel];
  // CFA repeat-cell width: 4 entries → 2x2 Bayer, 36 → 6x6 X-Trans (generic m×m).
  const mosaic = Array.isArray(meta.cfa) && Number.isInteger(Math.sqrt(meta.cfa.length))
    ? Math.sqrt(meta.cfa.length) : 2;
  const perCell = !linear && blackLevels.length === mosaic * mosaic && blackLevels.every((b) => Number.isFinite(b));
  const white = Number.isFinite(meta.whiteLevel) && meta.whiteLevel > 0 ? meta.whiteLevel : 65535;
  const cfa = Array.isArray(meta.cfa) && meta.cfa.length === mosaic * mosaic
    ? meta.cfa
    : mosaic === 6
      // canonical Fuji X-Trans 6x6 (R=0 G=1 B=2), used only when the CFA metadata is missing
      ? [1,1,2,1,1,0, 2,0,1,0,2,1, 1,1,2,1,1,0, 1,1,0,1,1,2, 0,2,1,2,0,1, 1,1,0,1,1,2]
      : [0, 1, 1, 2]; // RGGB fallback
  const cameraName = meta.model ? `${meta.make || ''} ${meta.model}`.trim() : 'burst-photo-web';
  const dt = tiffDateTime(meta.exif?.captureTime);

  // ---- IFD0: the thumbnail IFD (DNG spec: reduced-resolution image) + camera-level tags ----
  const entries = [
    new IFDEntry(254, LONG, [1]),                        // NewSubfileType: reduced resolution
    new IFDEntry(256, LONG, [thumbW]),                   // ImageWidth
    new IFDEntry(257, LONG, [thumbH]),                   // ImageLength
    new IFDEntry(258, SHORT, [8, 8, 8]),                 // BitsPerSample
    new IFDEntry(259, SHORT, [1]),                       // Compression: none (TIFF RGB)
    new IFDEntry(262, SHORT, [2]),                       // PhotometricInterpretation: RGB
    new IFDEntry(274, SHORT, [1]),                       // Orientation: 1 — developPreview applies
                                                         // the orientation, thumbnail is display-oriented
    new IFDEntry(273, LONG, [0]),                        // StripOffsets (patched)
    new IFDEntry(277, SHORT, [3]),                       // SamplesPerPixel
    new IFDEntry(278, LONG, [thumbH]),                   // RowsPerStrip
    new IFDEntry(279, LONG, [thumbW * thumbH * 3]),      // StripByteCounts
    new IFDEntry(282, RATIONAL, [rational(72)]),         // XResolution
    new IFDEntry(283, RATIONAL, [rational(72)]),         // YResolution
    new IFDEntry(296, SHORT, [2]),                       // ResolutionUnit: inch
    new IFDEntry(305, ASCII, strBytes('burst-photo-web (Burst Photo PoC)')), // Software
    new IFDEntry(330, LONG, [0]),                        // SubIFDs (patched → raw IFD)
    // JPEG XL compressed raw requires DNG 1.7 readers, so both version tags
    // move up (spec appendix, Compatibility Issue 18: DNGBackwardVersion ≥
    // 1.7.0.0 when the main image IFD uses Compression 52546). Everything else
    // the file uses exists since 1.4/1.1.
    new IFDEntry(50706, BYTE, jxl ? [1, 7, 0, 0] : [1, 4, 0, 0]),  // DNGVersion
    new IFDEntry(50707, BYTE, jxl ? [1, 7, 0, 0] : [1, 1, 0, 0]),  // DNGBackwardVersion
    new IFDEntry(50708, ASCII, strBytes(cameraName)),    // UniqueCameraModel
  ];

  // ---- raw SubIFD: the full-resolution image (Bayer CFA, or linear RGB for
  //      pre-demosaicked / super-resolution output) ----
  const rawEntries = [
    new IFDEntry(254, LONG, [0]),                        // NewSubfileType: full resolution
    new IFDEntry(256, LONG, [width]),                    // ImageWidth
    new IFDEntry(257, LONG, [height]),                   // ImageLength
    new IFDEntry(258, SHORT, linear ? [16, 16, 16] : [16]), // BitsPerSample
    new IFDEntry(259, SHORT, [jxl ? 52546 : ljpeg ? 7 : 1]), // Compression: JPEG XL (DNG 1.7) / lossless JPEG (ISO 14495-1) / none
    new IFDEntry(262, SHORT, [linear ? 34892 : 32803]),  // PhotometricInterpretation: LinearRaw / CFA
    new IFDEntry(274, SHORT, [orientation]),             // Orientation
    new IFDEntry(277, SHORT, [linear ? 3 : 1]),          // SamplesPerPixel
    new IFDEntry(284, SHORT, [1]),                       // PlanarConfiguration: chunky
  ];
  if (tiled) {
    // TIFF tiling replaces the strip tags entirely (TileOffsets/TileByteCounts
    // take precedence; StripOffsets/RowsPerStrip/StripByteCounts must be absent).
    rawEntries.push(new IFDEntry(322, SHORT, [tileW]));              // TileWidth
    rawEntries.push(new IFDEntry(323, SHORT, [tileH]));              // TileLength
    rawEntries.push(new IFDEntry(324, LONG, Array(tileCount).fill(0))); // TileOffsets (filled during mux)
    rawEntries.push(new IFDEntry(325, LONG, tileCounts));            // TileByteCounts
  } else {
    rawEntries.push(new IFDEntry(273, LONG, [0]),        // StripOffsets (patched)
      new IFDEntry(278, LONG, [height]),                 // RowsPerStrip
      new IFDEntry(279, LONG, [rawByteCount]));          // StripByteCounts (JPEG stream when compressed)
  }
  if (linear) {
    // LinearRaw: one black level per channel (BlackLevelRepeatDim [1,1] × 3 samples)
    const bl3 = blackLevels.length === 3 && blackLevels.every((b) => Number.isFinite(b))
      ? blackLevels : [0, 0, 0];
    rawEntries.push(new IFDEntry(50714, RATIONAL, bl3.map((b) => rational(b)))); // BlackLevel
    rawEntries.push(new IFDEntry(50713, SHORT, [1, 1]));    // BlackLevelRepeatDim
  } else {
    rawEntries.push(new IFDEntry(33421, SHORT, [mosaic, mosaic])); // CFARepeatPatternDim
    rawEntries.push(new IFDEntry(33422, BYTE, cfa));               // CFAPattern (4 Bayer / 36 X-Trans)
    rawEntries.push(blackTag(perCell, blackLevels));
    rawEntries.push(new IFDEntry(50713, SHORT, perCell ? [mosaic, mosaic] : [1, 1]));  // BlackLevelRepeatDim (0xC619)
  }
  rawEntries.push(new IFDEntry(50717, LONG, [white]));    // WhiteLevel
  // (A crop of a larger frame is written as a standalone image of its own size;
  // DefaultCropOrigin/Size are deliberately NOT set — they are defined in the
  // coordinates of the stored image, and pointing them at the parent frame
  // would make a processor that honours them read past the buffer. The crop's
  // place on the sensor travels in the filename and the inspector label.)

  if (meta.make) entries.push(new IFDEntry(271, ASCII, strBytes(meta.make)));   // Make
  if (meta.model) entries.push(new IFDEntry(272, ASCII, strBytes(meta.model))); // Model
  if (dt) entries.push(new IFDEntry(306, ASCII, strBytes(dt)));                 // DateTime
  if (meta.colorMatrix && meta.colorMatrix.length === 9) {
    entries.push(new IFDEntry(50721, SRATIONAL, meta.colorMatrix.map((v) => rational(Math.round(v * 10000), 10000)))); // ColorMatrix1
    entries.push(new IFDEntry(50778, SHORT, [21]));      // CalibrationIlluminant1: D65
  }
  if (Array.isArray(meta.whiteBalance) && meta.whiteBalance.length === 4 && !meta.whiteBalanceApplied) {
    // AsShotNeutral: invert as-shot multipliers, normalize so max = 1.
    // Skipped when the camera already applied WB to the samples (sNEF, Sony
    // lossless YCbCr): we then write an explicit [1, 1, 1] below so developers
    // do not balance the samples a second time.
    const [wr, , wb] = meta.whiteBalance;
    const neutral = [1 / wr, 1, 1 / wb];
    const max = Math.max(...neutral);
    entries.push(new IFDEntry(50728, RATIONAL, neutral.map((v) => rational(Math.round((v / max) * 100000), 100000))));
  } else if (meta.whiteBalanceApplied) {
    entries.push(new IFDEntry(50728, RATIONAL, [rational(100000, 100000), rational(100000, 100000), rational(100000, 100000)]));
  }

  // ---- EXIF sub-IFD ----
  const exif = meta.exif ?? {};
  const exifEntries = [new IFDEntry(TAG_EXIF_VERSION, UNDEFINED, [0x30, 0x32, 0x33, 0x00])]; // "0230"
  if (Number.isFinite(exif.exposureTime) && exif.exposureTime > 0) {
    // TOTAL integration time across the burst (Google HDR+ convention)
    exifEntries.push(new IFDEntry(TAG_EXPOSURE_TIME, RATIONAL, [rational(Math.round(exif.exposureTime * 1e6), 1e6)]));
  }
  if (Number.isFinite(exif.fNumber) && exif.fNumber > 0) {
    exifEntries.push(new IFDEntry(TAG_F_NUMBER, RATIONAL, [rational(Math.round(exif.fNumber * 100), 100)]));
  }
  if (Number.isFinite(exif.iso) && exif.iso >= 1) {
    exifEntries.push(new IFDEntry(TAG_ISO_SPEED_RATINGS, SHORT, [Math.round(exif.iso)]));
  }
  if (dt) exifEntries.push(new IFDEntry(TAG_DATE_TIME_ORIGINAL, ASCII, strBytes(dt)));
  if (Number.isFinite(exif.focalLength) && exif.focalLength > 0) {
    exifEntries.push(new IFDEntry(TAG_FOCAL_LENGTH, RATIONAL, [rational(Math.round(exif.focalLength * 100), 100)]));
  }
  exifEntries.sort((a, b) => a.tag - b.tag);
  const hasExif = exifEntries.length > 1; // version alone isn't worth an IFD
  if (hasExif) entries.push(new IFDEntry(TAG_EXIF_IFD_POINTER, LONG, [0])); // patched
  entries.sort((a, b) => a.tag - b.tag);
  rawEntries.sort((a, b) => a.tag - b.tag);

  // ---- layout: header | IFD0 | IFD0 values | EXIF IFD | EXIF values |
  //              raw IFD | raw IFD values | thumbnail pixels | raw pixels ----
  const ifd0Off = 8;
  const ifd0Size = 2 + entries.length * 12 + 4;
  const ifd0ValOff = ifd0Off + ifd0Size;
  // region chain flows through every region unconditionally (exifSize / exif
  // values size are simply 0 when there is no EXIF IFD)
  const exifIfdOff = align2(ifd0ValOff + valuesSize(entries));
  const exifSize = hasExif ? 2 + exifEntries.length * 12 + 4 : 0;
  const exifValOff = align2(exifIfdOff + exifSize);
  const rawIfdOff = align2(exifValOff + valuesSize(exifEntries));
  const rawIfdSize = 2 + rawEntries.length * 12 + 4;
  const rawIfdValOff = rawIfdOff + rawIfdSize;
  const thumbOffset = align2(rawIfdValOff + valuesSize(rawEntries));
  const pixelOffset = align2(thumbOffset + thumbBytes.length);
  const fileLength = pixelOffset + rawByteCount;

  const buf = timed(profile, 'mux.alloc', () => new ArrayBuffer(skipRawCopy ? pixelOffset : fileLength));
  const dv = new DataView(buf);
  const u8 = new Uint8Array(buf);

  dv.setUint16(0, 0x4949, true); // 'II'
  dv.setUint16(2, 42, true);
  dv.setUint32(4, ifd0Off, true);

  // assign out-of-line value offsets
  let c = ifd0ValOff;
  for (const e of entries) if (e.byteLength > 4) { e.outOfLineOffset = c; c += align2(e.byteLength); }
  c = exifValOff;
  for (const e of exifEntries) if (e.byteLength > 4) { e.outOfLineOffset = c; c += align2(e.byteLength); }
  c = rawIfdValOff;
  for (const e of rawEntries) if (e.byteLength > 4) { e.outOfLineOffset = c; c += align2(e.byteLength); }

  const writeIfd = (off, list) => {
    dv.setUint16(off, list.length, true);
    let cur = off + 2;
    for (const e of list) {
      dv.setUint16(cur, e.tag, true);
      dv.setUint16(cur + 2, e.type, true);
      dv.setUint32(cur + 4, e.count, true);
      if (e.byteLength <= 4) writeValues(dv, u8, cur + 8, e);
      else {
        dv.setUint32(cur + 8, e.outOfLineOffset, true);
        writeValues(dv, u8, e.outOfLineOffset, e);
      }
      cur += 12;
    }
    dv.setUint32(cur, 0, true); // no next IFD
  };

  writeIfd(ifd0Off, entries);
  if (hasExif) writeIfd(exifIfdOff, exifEntries);
  writeIfd(rawIfdOff, rawEntries);

  // patches (IFD0: thumbnail strip, raw SubIFD pointer, EXIF pointer; raw IFD: strip)
  const patchLong = (list, ifdOff, tag, value) => {
    const e = list.find((x) => x.tag === tag);
    dv.setUint32(ifdOff + 2 + list.indexOf(e) * 12 + 8, value, true);
  };
  patchLong(entries, ifd0Off, 273, thumbOffset);      // thumbnail StripOffsets
  patchLong(entries, ifd0Off, 330, rawIfdOff);        // SubIFDs → raw IFD
  if (hasExif) patchLong(entries, ifd0Off, TAG_EXIF_IFD_POINTER, exifIfdOff);
  if (tiled) {
    // TileOffsets: cumulative sums from pixelOffset (single tile → the value is
    // inline and patched like a strip offset; larger tables are out-of-line).
    let off = pixelOffset;
    if (tileCount === 1) {
      patchLong(rawEntries, rawIfdOff, 324, off);
    } else {
      const tileEntry = rawEntries.find((x) => x.tag === 324);
      for (let i = 0; i < tileCount; i++) {
        dv.setUint32(tileEntry.outOfLineOffset + i * 4, off, true);
        off += tileCounts[i];
      }
    }
  } else {
    patchLong(rawEntries, rawIfdOff, 273, pixelOffset); // raw StripOffsets
  }

  // ---- thumbnail pixels: RGB8, display-oriented (flashraw applied the orientation) ----
  u8.set(thumbBytes, thumbOffset);

  // ---- pixel data: the raw strip — a lossless JPEG stream when compressed,
  //      independent JXL codestreams per tile for Compression 52546, otherwise
  //      little-endian 16-bit samples (Bayer, or interleaved RGB for linear
  //      DNG output) ----
  if (skipRawCopy) {
    // streamed assembly: caller appends the raw blob after this header;
    // all absolute offsets above already account for rawLengthOverride
    return { head: new Uint8Array(buf), rawOffset: pixelOffset };
  }
  if (ljpeg) {
    timed(profile, 'mux.copyRaw', () => u8.set(jpegBytes, pixelOffset));
  } else if (jxl) {
    timed(profile, 'mux.copyRaw', () => {
      let p = pixelOffset;
      for (const t of jxlTiles) {
        u8.set(t.bytes, p);
        p += t.bytes.length;
      }
    });
  } else {
    timed(profile, 'mux.writeUncompressed', () => {
      // The file is little-endian ('II'): on a little-endian host the u16
      // samples memcpy verbatim (was a per-sample setUint16 loop, ~40 ms at
      // 24 MP); big-endian hosts keep the explicit-swap loop.
      if (HOST_LITTLE_ENDIAN && pixels instanceof Uint16Array) {
        u8.set(new Uint8Array(pixels.buffer, pixels.byteOffset, pixels.byteLength), pixelOffset);
      } else {
        let p = pixelOffset;
        for (let i = 0; i < pixels.length; i++) {
          dv.setUint16(p, pixels[i], true);
          p += 2;
        }
      }
    });
  }
  return new Uint8Array(buf);
}

function blackTag(perCell, blackLevels) {
  if (perCell) {
    return new IFDEntry(50714, RATIONAL, blackLevels.map((b) => rational(b))); // BlackLevel
  }
  const b = Math.max(...blackLevels.map((v) => (Number.isFinite(v) ? v : 0)));
  return new IFDEntry(50714, RATIONAL, [rational(b)]);
}

function valuesSize(list) {
  return list.reduce((sum, e) => (e.byteLength > 4 ? sum + align2(e.byteLength) : sum), 0);
}

function writeValues(dv, u8, offset, entry) {
  const { type, values } = entry;
  const arr = Array.isArray(values) ? values : [values];
  let o = offset;
  for (const v of arr) {
    switch (type) {
      case BYTE: case ASCII: case UNDEFINED: u8[o++] = v; break;
      case SHORT: dv.setUint16(o, v, true); o += 2; break;
      case LONG: dv.setUint32(o, v, true); o += 4; break;
      case RATIONAL: case SRATIONAL: {
        const [num, den] = Array.isArray(v) ? v : [v, 1];
        if (type === RATIONAL) { dv.setUint32(o, num >>> 0, true); dv.setUint32(o + 4, den >>> 0, true); }
        else { dv.setInt32(o, Math.round(num), true); dv.setInt32(o + 4, Math.round(den), true); }
        o += 8;
        break;
      }
      default: throw new Error(`unsupported type ${type}`);
    }
  }
}
