// JPEG XL tile encoder behind the JPEG XL linear-DNG options (DNG 1.7,
// Compression tag 259 = 52546). Each tile of the raw image is encoded as an
// independent JXL bare codestream (the DNG spec's recommended shape for
// multi-tile images), so tiles can be produced in parallel and assembled in
// any order. Encoding uses @cornerstonejs/codec-libjxl — the only npm WASM
// libjxl build that exposes raw 16-bit 1-/3-sample encoding with distance and
// effort controls (the sRGB-oriented packs take ImageData and clamp to 8 bit).
//
// Why JXL: a super-resolution merge output is linear RGB, 6 bytes per pixel —
// lossless JPEG (the default) roughly halves it, while lossy JXL at the
// distance this module ships (see jxlDistanceForWhite) lands near 5–15% of the
// raw size at a maximum error of ~0.5–1% of the white level (calibrated on
// merged-like content; see test/jxl.mjs for the round-trip bounds), and
// lossless JXL (`lossless: true`, no distance) is bit-exact and usually
// encodes smaller than the LJPEG stream. The trade is compatibility: JPEG XL
// DNGs need DNG 1.7 readers — darktable/RawSpeed still rejects Compression
// 52546, while Adobe, LibRaw and flashraw (the in-app decoder) decode it.
// That is what the dropdown's two JPEG XL options mean; "Lossless (JPEG)"
// keeps LJPEG for maximum compatibility, "Uncompressed" the phone-DNG layout.
//
// Distance semantics: libjxl's butteraugli distance is anchored to an 8-bit
// full range, so the SAME distance produces roughly the same ABSOLUTE error in
// 16-bit counts regardless of the image's white level. Scaling the distance
// with whiteLevel/65535 therefore keeps the RELATIVE error (and the visual
// penalty) constant across 12-bit and 14-bit cameras.
//
// Cornerstone buffers are plain byte views over WASM memory: 16-bit samples
// cross the boundary as raw bytes and must be copied out with explicit byte
// views (Uint8Array over the buffer) — TypedArray.set on the embind views
// would truncate. One quirk: libjxl wraps LOSSLESS codestreams in the JXL
// container format (ISO-BMFF signature + ftyp + jxll level box + jxlc data
// box, because uses_original_profile with >12-bit samples pushes the
// codestream to level 10, and level ≠ 5 forces the container) — the DNG spec
// allows both shapes, but recommends bare codestreams for tiles, so the
// container is stripped back down to the codestream inside the jxlc box
// (see bareJxlCodestream). The module is loaded through the same fallback
// chain as flashraw in src/raw.js (bare specifier under Node/tests, vendored
// copy for static hosting, dev-server path, CDN last), and the encoder runs in
// module workers exactly like the LJPEG encoder (src/jxl_worker.js).

const ENCODER_PACKAGE = '@cornerstonejs/codec-libjxl';
const ENCODER_JS = 'dist/jpegxlwasm_encode.js';
const ENCODER_WASM = 'dist/jpegxlwasm_encode.wasm';

// Tile side for JXL-compressed raw images. The DNG spec leaves tile geometry
// to the writer (the Adobe SDK targets ~836² for 16-bit RGB); 1024 matches the
// SDK's JXL padding multiple and keeps edge tiles rare for camera shapes.
export const JXL_TILE = 1024;

// Compression settings for the "lossy" option. Effort 5 measures identical
// error/size to effort 7 on merged-like content at roughly half the time;
// distance scales with the white level (see the module comment), and the
// quality presets in the UI are multipliers on that distance
// (jxlDistanceForWhite's quality argument: 1 = Fast, 0.5 = Balanced, 0.25 =
// High (the default), 0.125 = Maximum — measured in test/jxl.mjs: halving the
// distance buys meaningfully smaller error mainly at 14–16-bit white levels,
// where the absolute distance is larger; at 10–12-bit the ×1 distance already
// sits near the encoder's noise-rejection floor, and below ×0.125 the encoder
// saturates on 14-bit content (the full owl benchmark's ×0.125 and ×0.0625
// encodes were byte-identical), so the ladder stops at Maximum).
export const JXL_EFFORT = 5;

// Default quality multiplier (the UI's "High" preset): a quarter of the
// originally calibrated distance. Shared by the UI and the DNG writer so the
// two defaults cannot drift.
export const JXL_QUALITY_DEFAULT = 0.25;

/**
 * Butteraugli distance for a raw white level (clamped 10–16 bit) at a
 * quality multiplier: 1 = Fast (the calibrated point), 0.5 = Balanced,
 * 0.25 = High (default), 0.125 = Maximum. The clamp applies first, so the
 * presets scale whatever the white-level calibration produced.
 */
export function jxlDistanceForWhite(whiteLevel, quality = 1) {
  const white = Number.isFinite(whiteLevel) && whiteLevel > 0 ? whiteLevel : 65535;
  return Math.min(0.12, Math.max(0.003, 0.2 * white / 65535)) * quality;
}

/** Tile grid (row-major) covering width×height with JXL_TILE tiles. */
export function jxlTileGrid(width, height, tile = JXL_TILE) {
  const tiles = [];
  for (let y0 = 0; y0 < height; y0 += tile) {
    for (let x0 = 0; x0 < width; x0 += tile) {
      tiles.push({ x0, y0, width: Math.min(tile, width - x0), height: Math.min(tile, height - y0) });
    }
  }
  return tiles;
}

// ---- module loading (same fallback shape as src/raw.js) ----
// The cornerstone glue is built for web/worker environments: in the browser it
// fetches the .wasm relative to its own module URL, so the two files just need
// to sit side by side. Under Node nothing in the glue reads the .wasm from
// disk — the factory must be given `wasmBinary` explicitly (their own test
// does the same), which is also why the bare-specifier entry carries the wasm
// path resolved from this module's location.

let modulePromise = null;

async function loadEncoderFactory() {
  if (!modulePromise) {
    modulePromise = (async () => {
      const isNode = typeof process !== 'undefined' && process.versions?.node;
      const sources = [];
      if (isNode) {
        // bare specifier: Node.js / bundlers (the glue is web/worker-only and
        // needs the .wasm handed over as wasmBinary under Node)
        const { createRequire } = await import('node:module');
        const require = createRequire(import.meta.url);
        sources.push({
          js: `${ENCODER_PACKAGE}/encodewasmjs`,
          wasmPath: require.resolve(`${ENCODER_PACKAGE}/encodewasm`),
        });
      }
      // vendored copy for static hosting (works at any subpath):
      //   npm run vendor  →  cp node_modules/…/dist → vendor/libjxl/
      sources.push({
        js: new URL('../vendor/libjxl/jpegxlwasm_encode.js', import.meta.url).href,
        wasmPath: new URL('../vendor/libjxl/jpegxlwasm_encode.wasm', import.meta.url).href,
      });
      sources.push({
        js: `/node_modules/${ENCODER_PACKAGE}/${ENCODER_JS}`, // npm install + server.mjs dev flow
        wasmPath: `/node_modules/${ENCODER_PACKAGE}/${ENCODER_WASM}`,
      });
      sources.push({
        js: `https://cdn.jsdelivr.net/npm/${ENCODER_PACKAGE}/${ENCODER_JS}`, // best-effort
        wasmPath: `https://cdn.jsdelivr.net/npm/${ENCODER_PACKAGE}/${ENCODER_WASM}`,
      });

      let lastErr = null;
      for (const src of sources) {
        try {
          const mod = await import(/* @vite-ignore */ src.js);
          const factory = mod.default ?? mod;
          if (isNode) {
            const { readFileSync } = await import('node:fs');
            const { fileURLToPath } = await import('node:url');
            const wasmPath = src.wasmPath.startsWith('file:')
              ? fileURLToPath(src.wasmPath)
              : src.wasmPath;
            const wasmBinary = readFileSync(wasmPath);
            return (options = {}) => factory({ ...options, wasmBinary });
          }
          return factory;
        } catch (err) {
          lastErr = err;
          console.warn(`[jxl.js] could not load the JXL encoder from ${src.js}: ${err.message}`);
        }
      }
      throw new Error(
        `Failed to load the JPEG XL encoder (${lastErr?.message}). Run \`npm install\` in burst-photo-web/ and \`npm run vendor\` — the WASM binaries are import.meta.url assets and are served reliably from a local install.`
      );
    })();
  }
  return modulePromise;
}

/**
 * Encode one tile as a JXL bare codestream (FF 0A signature).
 *
 * @param {Uint16Array} pixels width*height*components interleaved samples
 * @param {object} opts { width, height, components = 3, lossless = false,
 *   distance (required unless lossless), effort = JXL_EFFORT, decodingSpeed = 0 }
 * @returns {Promise<Uint8Array>} encoded bytes (an exact copy, safe to keep
 *   after the encoder's WASM memory is released)
 */
export async function encodeJxlTile(pixels, opts = {}) {
  const { width, height, components = 3, lossless = false, distance = 0, effort = JXL_EFFORT, decodingSpeed = 0 } = opts;
  if (!(Number.isInteger(width) && width >= 1) || !(Number.isInteger(height) && height >= 1)) {
    throw new Error(`jxl: bad dimensions ${width}×${height}`);
  }
  if (components !== 1 && components !== 3) {
    throw new Error(`jxl: unsupported component count ${components} (DNG allows 1 or 3 planes)`);
  }
  if (pixels.length !== width * height * components) {
    throw new Error(`jxl: expected ${width * height * components} samples, got ${pixels.length}`);
  }
  if (!lossless && !(Number.isFinite(distance) && distance > 0 && distance <= 25)) {
    throw new Error(`jxl: distance must be (0, 25], got ${distance}`);
  }
  const factory = await loadEncoderFactory();
  const enc = new (await factory()).JpegXLEncoder();
  try {
    // Cornerstone's getDecodedBuffer returns a byte view over WASM memory:
    // copy the 16-bit samples in as raw bytes (a TypedArray.set of u16 values
    // onto it would truncate them).
    const buf = enc.getDecodedBuffer({ width, height, bitsPerSample: 16, componentCount: components, isSigned: false });
    new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength)
      .set(new Uint8Array(pixels.buffer, pixels.byteOffset, pixels.byteLength));
    enc.setLossless(lossless);
    if (!lossless) enc.setDistance(distance);
    enc.setEffort(effort);
    enc.setDecodingSpeed(decodingSpeed);
    enc.encode();
    const out = enc.getEncodedBuffer();
    const encoded = new Uint8Array(out.buffer, out.byteOffset, out.byteLength);
    return lossless ? bareJxlCodestream(encoded) : encoded.slice();
  } finally {
    enc.delete?.();
  }
}

/**
 * Strips the ISO-BMFF container libjxl wraps lossless codestreams in down to
 * the bare FF 0A codestream inside the jxlc box — the shape the DNG spec
 * recommends for tiles (each container box would cost ~49 bytes of per-tile
 * overhead). The container is also valid DNG, so a box walk that finds no
 * jxlc (a future encoder shape) keeps the whole output rather than failing.
 */
function bareJxlCodestream(bytes) {
  let off = 0;
  while (off + 8 <= bytes.length) {
    const size = ((bytes[off] << 24) | (bytes[off + 1] << 16) | (bytes[off + 2] << 8) | bytes[off + 3]) >>> 0;
    if (bytes[off + 4] === 0x6a && bytes[off + 5] === 0x78 && bytes[off + 6] === 0x6c && bytes[off + 7] === 0x63) { // 'jxlc'
      return bytes.slice(off + 8);
    }
    if (size < 8) break; // extended/invalid size — outside the shapes libjxl writes
    off += size;
  }
  console.warn('[jxl.js] no jxlc box in the lossless output — keeping the container format (valid, but larger)');
  return bytes.slice();
}

/**
 * Worker-parallel variant: encodes every tile of the grid in parallel module
 * workers (each instantiates its own WASM encoder once and serves a contiguous
 * band of tiles). Falls back to sequential in-thread encoding for small
 * images or when workers cannot start. Tiles come back in row-major grid
 * order; the input buffer is copied per tile and never mutated.
 *
 * @param {Uint16Array} pixels the full image (interleaved samples)
 * @param {object} opts { width, height, components = 3, tile = JXL_TILE,
 *   lossless = false, distance, effort = JXL_EFFORT, workers = 0, profile }
 * @returns {Promise<{ tiles: Array<{ bytes: Uint8Array, width: number, height: number }> }>}
 */
export async function encodeJxlTilesParallel(pixels, opts = {}) {
  const { width, height, components = 3, tile = JXL_TILE, lossless = false, distance = jxlDistanceForWhite(65535), effort = JXL_EFFORT, workers = 0, profile = null } = opts;
  const grid = jxlTileGrid(width, height, tile);
  const cores = (typeof navigator !== 'undefined' && navigator.hardwareConcurrency) || 4;
  const requested = workers > 0 ? workers : Math.min(8, Math.max(1, cores - 1));
  const workerCount = Math.min(requested, grid.length);
  const worthIt = workers > 0 || (pixels.length >= 6_000_000 && grid.length >= workerCount * 2);
  if (workerCount < 2 || !worthIt) {
    const tiles = [];
    for (const g of grid) {
      tiles.push({ bytes: await encodeJxlTile(tilePixels(pixels, width, components, g), { width: g.width, height: g.height, components, lossless, distance, effort }), width: g.width, height: g.height });
    }
    return { tiles };
  }

  const per = Math.ceil(grid.length / workerCount);
  const bands = [];
  for (let start = 0; start < grid.length; start += per) {
    bands.push(grid.slice(start, Math.min(grid.length, start + per)));
  }

  const spawn = async () => {
    const url = new URL('./jxl_worker.js', import.meta.url);
    if (typeof Worker !== 'undefined') return new Worker(url, { type: 'module' });
    const { Worker: NodeWorker } = await import('node:worker_threads');
    return new NodeWorker(url);
  };

  const live = [];
  try {
    for (const band of bands) live.push(await spawn());
  } catch {
    for (const w of live) w.terminate();
    return encodeJxlTilesParallel(pixels, { ...opts, workers: 0 });
  }

  const settings = { components, lossless, distance, effort };
  const replies = bands.map(async (band, i) => {
    // copy the band's tiles out of the source (transferred, so the workers own
    // them; the source buffer stays intact for the thumbnail/mux)
    const buffers = band.map((g) => tilePixels(pixels, width, components, g));
    const reply = workerReply(live[i]);
    live[i].postMessage({
      tiles: buffers.map((buf, k) => ({ pixels: buf, width: band[k].width, height: band[k].height })),
      ...settings,
    }, buffers.map((buf) => buf.buffer));
    const msg = await reply;
    if (msg.error) throw new Error(msg.error); // worker-side failure → sync fallback below
    live[i].terminate();
    return band.map((g, k) => ({ bytes: msg.tiles[k], width: g.width, height: g.height }));
  });

  let tileResults;
  try {
    tileResults = await Promise.all(replies);
  } catch {
    for (const w of live) w.terminate();
    return encodeJxlTilesParallel(pixels, { ...opts, workers: 0 });
  }
  if (profile) profile['jxl.tiles'] = tileResults.reduce((s, b) => s + b.length, 0);
  return { tiles: tileResults.flat() };
}

/**
 * Streaming variant for OPFS-backed output: tiles are encoded one tile-row at
 * a time (only tileH rows of pixels are ever resident) and handed to
 * `onTile(bytes)` in row-major order as they are produced — the caller writes
 * them to the temp file sequentially and records the byte counts. Returns the
 * tile table { length, width, height } for the IFD.
 *
 * @returns {Promise<{ tiles: Array<{ length: number, width: number, height: number }> }>}
 */
export async function encodeJxlTilesStreamed(readRows, opts = {}, onTile) {
  const { width, height, components = 3, tile = JXL_TILE, lossless = false, distance = jxlDistanceForWhite(65535), effort = JXL_EFFORT, profile = null } = opts;
  const tiles = [];
  for (let y0 = 0; y0 < height; y0 += tile) {
    const y1 = Math.min(height, y0 + tile);
    const rows = await readRows(y0, y1); // (y1-y0) × width × components samples
    if (rows.length !== (y1 - y0) * width * components) {
      throw new Error(`jxl streamed: readRows(${y0}, ${y1}) returned ${rows.length} samples, expected ${(y1 - y0) * width * components}`);
    }
    for (let x0 = 0; x0 < width; x0 += tile) {
      const w = Math.min(tile, width - x0);
      const h = y1 - y0;
      // compact the tile out of the row block (rows are strided by width)
      const tilePx = new Uint16Array(w * h * components);
      for (let y = 0; y < h; y++) {
        tilePx.set(rows.subarray((y * width + x0) * components, (y * width + x0 + w) * components), y * w * components);
      }
      const bytes = await encodeJxlTile(tilePx, { width: w, height: h, components, lossless, distance, effort });
      tiles.push({ length: bytes.length, width: w, height: h });
      await onTile(bytes);
    }
  }
  if (profile) profile['jxl.tiles'] = tiles.length;
  return { tiles };
}

// Compact one grid tile out of the full image (rows are strided by width).
function tilePixels(pixels, width, components, g) {
  const out = new Uint16Array(g.width * g.height * components);
  for (let y = 0; y < g.height; y++) {
    const src = ((g.y0 + y) * width + g.x0) * components;
    out.set(pixels.subarray(src, src + g.width * components), y * g.width * components);
  }
  return out;
}

function workerReply(worker) {
  return new Promise((resolve, reject) => {
    if (typeof worker.addEventListener === 'function') {
      worker.addEventListener('message', (e) => resolve(e.data), { once: true });
      worker.addEventListener('error', (e) => reject(e.error ?? new Error(e.message ?? 'jxl worker error')), { once: true });
    } else {
      worker.once('message', resolve);
      worker.once('error', reject);
    }
  });
}
