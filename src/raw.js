import { writeDNG } from './dng_writer.js';

// flashraw wrapper: RAW/DNG file → raw CFA frame (Bayer / X-Trans mosaic) + interpretation metadata.
//
// decodeRaw decodes in a pool of workers (flashraw/worker: module Web Workers in the
// browser, worker_threads in Node) so burst frames decode in parallel while the main
// thread stays free — with a same-thread FlashRaw fallback when workers are unavailable.
//
// API verified against flashraw v0.5.3 source (npm/src/index.d.ts, npm/README.md):
//   import { FlashRaw } from "flashraw";
//   const raw = await FlashRaw.open(arrayBuffer);        // RawInput accepts ArrayBuffer
//   raw.metadata                                         // RawMetadata (camera.{make,model}, orientation, …)
//   const frame = await raw.decode({ backend: "cpu", output: "raw-u16", crop: "active" });
//   frame.data                                           // Uint16Array for raw-u16 (FrameData['raw-u16'])
//   frame.{width, height, cfa, blackLevel, whiteLevel, colorMatrices, origin, incomplete, warnings}
//   frame.zeroCopy / frame.detach() / raw.close()
//
// Worker equivalent (flashraw/worker):
//   import { createWorkerPool } from "flashraw/worker";
//   const pool = createWorkerPool();                     // size: min(4, hardwareConcurrency - 1)
//   const remote = await pool.open(input);               // file opens in a worker; remote.metadata arrives eagerly
//   const frame = await remote.decode({ backend: "cpu", output: "raw-u16", crop: "active" });
//   await remote.close();                                // FrameFields + standalone `data` (transferred, zeroCopy n/a)
//
// Orientation: flashraw's raw-u16 output is sensor-order, and its rgba8 output
// applies the orientation for native camera files — but our own develop path
// (developBayer → writeDNG → developPreview) re-encodes through a temp DNG
// whose IFD0 thumbnail orientation is 1, and flashraw resolves a DNG's
// orientation from IFD0, ignoring the raw IFD's tag. Developed views therefore
// came back in sensor order (portrait shots displayed sideways). The fix is at
// decode time: finalizeFrame rotates the mosaic itself (pixels, CFA pattern
// and per-position black levels) by the EXIF orientation, so the frame record
// IS display-oriented (orientation: 1, original in sensorOrientation) and every
// downstream consumer — alignment, inspector geometry, segmentation probes,
// developed photo views, the written DNG — sees one consistent frame. The
// helpers below are the single definition of the orientation transforms;
// transformOrientationBox converts sensor-normalized rects (e.g. AF areas read
// from maker notes) into the rotated frame's normalized coordinates.
//
// Key semantics (DecodeOptions.crop docs):
//   - `crop: "active"` → frame is the DNG ActiveArea; `frame.origin` is its position in the
//     sensor buffer; `cfa` is anchored at the frame origin, while `blackLevel` keeps buffer
//     anchoring (pattern anchored at sensor (0,0)) — we pre-rotate the black pattern here so
//     the GPU kernels can assume plane-anchored 2×2 black levels.
//   - "raw-u16" output never falls back to the embedded preview and retains raw black-offset
//     sensor values — exactly what prepare_bayer expects (it subtracts black level on GPU).

const FLASHRAW_SOURCES = [
  'flashraw',                                      // bare specifier: Node.js / bundlers
  // vendored copy for static hosting (works at any subpath):
  //   cp -r node_modules/flashraw/dist  <site>/vendor/flashraw/dist
  new URL('../vendor/flashraw/dist/browser.js', import.meta.url).href,
  '/node_modules/flashraw/dist/browser.js',        // npm install + server.mjs dev flow
  'https://cdn.jsdelivr.net/npm/flashraw/+esm',    // jsDelivr ESM build (best-effort)
  'https://esm.sh/flashraw',                       // esm.sh fallback (best-effort)
];

// Worker pool (flashraw/worker): same decode, one worker per file, N files at a time.
const FLASHRAW_WORKER_SOURCES = [
  'flashraw/worker',                                                // bare specifier: Node.js / bundlers
  // vendored copy for static hosting (works at any subpath):
  //   cp -r node_modules/flashraw/dist  <site>/vendor/flashraw/dist
  new URL('../vendor/flashraw/dist/worker.browser.js', import.meta.url).href,
  '/node_modules/flashraw/dist/worker.browser.js',                  // npm install + server.mjs dev flow
  'https://cdn.jsdelivr.net/npm/flashraw/dist/worker.browser.js',   // raw dist on jsDelivr (best-effort)
  'https://esm.sh/flashraw/worker',                                 // esm.sh fallback (best-effort)
];

let modulePromise = null;
let workerPoolPromise = null;
let gpuWorkerPoolPromise = null;

async function loadFlashraw() {
  if (!modulePromise) {
    modulePromise = (async () => {
      // The sources are probes for mutually exclusive hosting layouts: the bare
      // specifier only resolves under Node/a bundler (never in a plain browser),
      // the vendored copy only exists in the built dist/, and /node_modules only
      // in the dev server — so early failures are expected, not worth a warning
      // each. Only a total failure is reported (in the thrown error).
      const failures = [];
      for (const url of FLASHRAW_SOURCES) {
        try {
          return await import(/* @vite-ignore */ url);
        } catch (err) {
          failures.push(`${url}: ${err.message}`);
        }
      }
      throw new Error(
        `Failed to load flashraw (${failures.join('; ')}). Run \`npm install flashraw\` in burst-photo-web/ — the WASM binaries are import.meta.url assets and are served reliably from a local install.`
      );
    })();
  }
  return modulePromise;
}

async function loadFlashrawWorker() {
  const failures = [];
  for (const url of FLASHRAW_WORKER_SOURCES) {
    try {
      return { module: await import(/* @vite-ignore */ url), url };
    } catch (err) {
      failures.push(`${url}: ${err.message}`);
    }
  }
  throw new Error(`Failed to load flashraw/worker (${failures.join('; ')})`);
}

// URL of the pool's worker entry script. The browser build's default resolves
// `./worker-entry.browser.js` against the loaded module URL — correct while the whole
// flashraw dist directory is served (vendored copy, /node_modules, jsDelivr /dist).
// Transformed CDN builds (esm.sh) relocate the module, so pin the entry script to the
// raw dist there. The Node build spawns its own worker_threads entry (null → default).
function workerEntryUrl(moduleUrl) {
  if (moduleUrl === 'flashraw/worker') return null;
  if (moduleUrl === 'https://esm.sh/flashraw/worker') {
    return 'https://cdn.jsdelivr.net/npm/flashraw/dist/worker-entry.browser.js';
  }
  try {
    return new URL('./worker-entry.browser.js', moduleUrl).href;
  } catch {
    return null;
  }
}

// Create the worker pool once, or resolve to null when it is unavailable (no Worker
// support, entry script failed to load) so decodeRaw falls back to the main thread.
// Workers spawn lazily, so probe with getCapabilities() — it proves a worker can spawn
// and round-trip messages before any real burst depends on it (a bad entry URL would
// otherwise only surface at the first decode).
function getWorkerPool() {
  if (!workerPoolPromise) {
    workerPoolPromise = (async () => {
      try {
        const { module, url } = await loadFlashrawWorker();
        const workerUrl = workerEntryUrl(url);
        // One frame decode per worker; leave one core for the main thread (UI, GPU).
        // Sane floor of 2 (parallelism is the point), cap 6 (transient decode memory).
        const hc = typeof navigator !== 'undefined' ? navigator.hardwareConcurrency : 0;
        const size = hc ? Math.min(6, Math.max(2, hc - 1)) : undefined; // Node: library default
        const pool = module.createWorkerPool({ ...(size ? { size } : {}), ...(workerUrl ? { workerUrl } : {}) });
        await pool.getCapabilities();
        return pool;
      } catch (err) {
        console.warn(`[raw.js] RAW decoding stays on the main thread (no worker pool: ${err.message})`);
        return null;
      }
    })();
  }
  return workerPoolPromise;
}

/**
 * Dedicated GPU develop pool: workers load the WebGPU build
 * (`init: { gpu: true }`, single-threaded binary) and each owns a WebGPU
 * device. Measured ~3x faster than the tiled CPU develop for a full frame
 * (49–82 ms vs ~140 ms at 24 MP, host-downloaded rgba8); size 2 bounds the
 * per-worker device/buffer memory. Resolves null when the GPU build or a
 * WebGPU adapter is unavailable (capabilities probe) so callers fall back
 * to the CPU pool / tiled CPU develop.
 */
function getGpuWorkerPool() {
  if (typeof window === 'undefined') return Promise.resolve(null); // Node tests: no WebGPU build probing
  if (!gpuWorkerPoolPromise) {
    gpuWorkerPoolPromise = (async () => {
      try {
        const { module, url } = await loadFlashrawWorker();
        const workerUrl = workerEntryUrl(url);
        const pool = module.createWorkerPool({ size: 2, init: { gpu: true }, ...(workerUrl ? { workerUrl } : {}) });
        const caps = await pool.getCapabilities();
        if (caps?.gpu?.available !== true) {
          pool.terminate?.();
          return null;
        }
        return pool;
      } catch (err) {
        console.warn(`[raw.js] GPU develop unavailable (${err.message}); CPU develop paths remain`);
        return null;
      }
    })();
  }
  return gpuWorkerPoolPromise;
}

/** Terminate the decode worker pools and forget them (later calls respawn
 *  lazily). Each worker's WASM heap stays at its decode high-water mark for
 *  as long as the pool lives; on memory-constrained devices that retained
 *  baseline sits under the whole merge working set, so the constrained
 *  load path disposes the pools once every frame is decoded and safely in
 *  the OPFS cache. */
export async function disposeFlashrawWorkers() {
  const pending = workerPoolPromise;
  const pendingGpu = gpuWorkerPoolPromise;
  workerPoolPromise = null;
  gpuWorkerPoolPromise = null;
  for (const p of [pending, pendingGpu]) {
    if (!p) continue;
    try {
      const pool = await p;
      pool?.terminate?.();
    } catch { /* pool never came up; nothing to release */ }
  }
}

export async function decodeRaw(input, name = 'frame') {
  // Works for every format flashraw supports (DNG, NEF, ARW, CR3, RAF, …) —
  // decoding is format-agnostic; flashraw normalizes metadata into the same shape.
  // `input` is anything flashraw reads (RawInput): ArrayBuffer/TypedArray, or a
  // File/Blob — the latter is streamed inside the worker, with no main-thread copy.

  // Preferred path: open + decode + close inside a pool worker. `pool.open` returns
  // a remote handle with its RawMetadata attached; the decode result is a plain
  // FrameFields object whose pixel buffer was copied out of WASM in the worker and
  // transferred here (detach()/zeroCopy do not apply). Calls on one handle pin to
  // the worker holding that file, so concurrent decodeRaw calls spread across the pool.
  const pool = await getWorkerPool();
  if (pool) {
    const remote = await pool.open(input);
    try {
      return finalizeFrame(
        await remote.decode({ backend: 'cpu', output: 'raw-u16', crop: 'active' }),
        remote.metadata,
        name,
      );
    } finally {
      await remote.close();
    }
  }

  // Fallback: one FlashRaw instance on the calling thread (workers unavailable).
  const { FlashRaw } = await loadFlashraw();
  const raw = await FlashRaw.open(input);
  try {
    return finalizeFrame(
      await raw.decode({ backend: 'cpu', output: 'raw-u16', crop: 'active' }),
      raw.metadata,
      name,
    );
  } finally {
    raw.close();
  }
}

/**
 * The file's embedded preview bytes (usually JPEG) without decoding the RAW
 * sensor data: pool.extractThumbnail/extractPreview (smallest first, so card
 * thumbnails stay cheap) or the main-thread equivalents. Returns
 * { data (copied out), mimeType, width, height, kind } or null when the file
 * carries no usable preview — previews <8 px (e.g. our own placeholder
 * thumbnails) and encodings a browser <img> cannot render (raw rgb8) are
 * rejected so callers fall back to developing. The browser decodes the JPEG
 * itself, so no demosaic ever runs.
 */
const RENDERABLE_PREVIEW_MIMES = new Set([
  'image/jpeg', 'image/png', 'image/webp', 'image/avif', 'image/gif', 'image/jxl', 'image/heif', 'image/heic',
]);
function usablePreviewBytes(pv) {
  return pv && pv.width >= 8 && pv.height >= 8 && RENDERABLE_PREVIEW_MIMES.has(pv.mimeType);
}
export async function fetchPreviewBytes(input) {
  const pack = (pv) => ({ data: pv.data.slice(), mimeType: pv.mimeType, width: pv.width, height: pv.height, kind: pv.kind });
  const pool = await getWorkerPool();
  if (pool) {
    const thumb = await pool.extractThumbnail(input).catch(() => null);
    if (usablePreviewBytes(thumb)) return pack(thumb);
    const pv = await pool.extractPreview(input).catch(() => null);
    return usablePreviewBytes(pv) ? pack(pv) : null;
  }
  const { FlashRaw } = await loadFlashraw();
  const raw = await FlashRaw.open(input);
  try {
    const thumb = await raw.thumbnail();
    if (usablePreviewBytes(thumb)) return pack(thumb);
    const pv = await raw.preview();
    return usablePreviewBytes(pv) ? pack(pv) : null;
  } finally {
    raw.close();
  }
}

/**
 * Which embedded preview to decode for a coarse purpose (burst detection):
 * the smallest preview whose long edge reaches `targetLongEdge`, else the
 * largest available — but never one smaller than `minLongEdge` (a 1×1
 * placeholder thumbnail is not a picture). Returns the descriptor index for
 * PreviewOptions.index, or null when no preview qualifies. Pure.
 */
export function pickPreviewIndex(previews, targetLongEdge = 1024, minLongEdge = 256) {
  if (!previews?.length) return null;
  const sorted = [...previews].sort(
    (a, b) => Math.max(a.width, a.height) - Math.max(b.width, b.height));
  const chosen = sorted.find((p) => Math.max(p.width, p.height) >= targetLongEdge)
    ?? sorted[sorted.length - 1];
  return Math.max(chosen.width, chosen.height) >= minLongEdge ? chosen.index : null;
}

/**
 * Decode a file's embedded preview to display-oriented RGBA8 (no RAW sensor
 * decode, no demosaic) for burst detection. Returns { rgba, width, height,
 * captureTime } or null when the file has no preview at/above the size floor
 * (see pickPreviewIndex) — callers fall back to a full decode. The returned
 * buffer is a standalone copy, valid after the file is closed.
 */
export async function decodePreviewRgba(input) {
  const finish = (pv, captureTime) => {
    if (!pv) return null;
    const rot = rotateRgbaData(pv.data, pv.width, pv.height, pv.orientation);
    return {
      rgba: rot.data === pv.data ? pv.data.slice() : rot.data,
      width: rot.width, height: rot.height,
      captureTime: captureTime ?? null,
    };
  };
  const pool = await getWorkerPool();
  if (pool) {
    const remote = await pool.open(input).catch(() => null);
    if (!remote) return null;
    try {
      const idx = pickPreviewIndex(remote.metadata.previews);
      if (idx == null) return null;
      const pv = await remote.preview({ format: 'rgba8', index: idx }).catch(() => null);
      return finish(pv, remote.metadata.captureTime);
    } finally {
      await remote.close().catch(() => {});
    }
  }
  const { FlashRaw } = await loadFlashraw();
  const raw = await FlashRaw.open(input);
  try {
    const idx = pickPreviewIndex(raw.metadata.previews);
    if (idx == null) return null;
    return finish(await raw.preview({ format: 'rgba8', index: idx }), raw.metadata.captureTime);
  } finally {
    raw.close();
  }
}

// Post-process a decoded frame (from a pool worker or the main thread) plus its
// RawMetadata into the app's frame record. `frame` is a DecodedFrame (main thread,
// may zeroCopy-view WASM memory) or the pool's plain FrameFields object.
function finalizeFrame(frame, meta, name) {
  if (meta.layout !== 'bayer' && meta.layout !== 'quad-bayer' && meta.layout !== 'x-trans') {
    throw new Error(
      `${name}: sensor layout "${meta.layout}" is out of scope for this PoC (bayer / X-Trans only)`);
  }
  // Mosaic repeat-cell width: 2 for Bayer (and quad-Bayer, which is CFA-wise 2x2 too),
  // 6 for Fujifilm X-Trans — the "mosaic_pattern_width" of the Swift original. It scales
  // the alignment pyramid base, the same-color blur stride, the robustness-cell size and
  // the per-position black-level count (4 / 36).
  const mosaic = meta.layout === 'x-trans' ? 6 : 2;

  const width = frame.width;
  const height = frame.height;
  const channels = frame.channels;
  if (channels !== 1) throw new Error(`${name}: expected 1-channel CFA frame, got ${channels}`);

  // zeroCopy frames view WASM memory directly; copy out before closing the file.
  // Worker frames arrive with a standalone `data` and no detach()/zeroCopy.
  const data = frame.zeroCopy ? frame.detach() : frame.data;
  if (!(data instanceof Uint16Array) || data.length < width * height) {
    throw new Error(`${name}: unexpected pixel buffer (${data?.constructor?.name}, ${data?.length} samples for ${width}x${height})`);
  }
  if (frame.incomplete) {
    console.warn(`[raw.js] ${name}: incomplete decode:`, frame.warnings?.map((w) => w.message).join('; '));
  }

  let blackLevel = extractBlackLevels(frame.blackLevel, frame.origin, name, mosaic);
  const whiteLevel = Math.max(...(frame.whiteLevel?.length ? frame.whiteLevel : [65535]));
  const whiteBalance = frame.whiteBalance ?? meta.whiteBalance ?? null;
  const whiteBalanceApplied = Boolean(frame.whiteBalanceApplied ?? meta.whiteBalanceApplied ?? false);
  let cfa = cfaToNumbers(frame.cfa, name, mosaic);
  const colorMatrix = pickColorMatrix(frame.colorMatrices ?? meta.colorMatrices, name);

  // Rotate the mosaic into display orientation (see the header note): pixels,
  // CFA cell pattern and per-position black levels all permute with the same
  // transform, so the record's width/height swap for the axis-swapping codes.
  const sensorOrientation =
    Number.isInteger(meta.orientation) && meta.orientation >= 1 && meta.orientation <= 8
      ? meta.orientation : 1;
  let pixels = data, dispWidth = width, dispHeight = height;
  if (sensorOrientation !== 1) {
    const rotated = rotateMosaicData(data, width, height, sensorOrientation);
    pixels = rotated.data;
    dispWidth = rotated.width;
    dispHeight = rotated.height;
    cfa = transformMosaicPattern(cfa, width, height, mosaic, sensorOrientation);
    blackLevel = transformMosaicPattern(blackLevel, width, height, mosaic, sensorOrientation);
  }

  return {
    name,
    width: dispWidth,
    height: dispHeight,
    data: pixels,         // Uint16Array, W*H CFA mosaic (active area, raw black-offset values), display-oriented
    mosaic,               // 2 (Bayer) | 6 (X-Trans) — repeat-cell width of the CFA
    blackLevel,           // number[mosaic²], plane-anchored (pre-rotated by frame.origin, then by the orientation)
    whiteLevel,
    cfa,                  // number[mosaic²] row-major, 0=R 1=G 2=B
    colorMatrix,          // number[9] | null  (XYZ→camera, illuminant D65 preferred)
    whiteBalance,         // [R, G, B, G2] as-shot multipliers normalized to G=1, or null
    whiteBalanceApplied,  // true when samples are ALREADY white-balanced (sNEF, Sony
                          // lossless YCbCr): never apply WB gains to these
    orientation: 1,        // pixels are already display-oriented (see sensorOrientation)
    sensorOrientation,     // EXIF orientation the pixels were rotated by at decode (1 = none)
    make: meta.camera?.make ?? null,
    model: meta.camera?.model ?? null,
    // EXIF-relevant capture parameters of this frame (null when unknown)
    exif: {
      iso: meta.exposure?.iso ?? null,
      exposureTime: meta.exposure?.exposureTime ?? null,   // seconds
      fNumber: meta.exposure?.fNumber ?? null,
      focalLength: meta.exposure?.focalLength ?? null,     // mm
      captureTime: meta.captureTime ?? null,               // ISO-8601-ish string
    },
  };
}

/**
 * Fully develop raw Bayer data with the whole flashraw chain (demosaic, as-shot white
 * balance, color matrix, sRGB encoding) and return display-ready RGBA. `frame` is a
 * decodeRaw-style record whose fields double as the writeDNG metadata (width, height,
 * data, blackLevel, whiteLevel, cfa, colorMatrix, whiteBalance, …). This is how the
 * inspector renders its photo views (Original/Warped/Reference/Merged) as true RGB.
 * The temp DNG skips the embedded thumbnail ({ thumbnail: null }) — it exists only
 * to be developed, and writeDNG's own thumbnail path develops through this module.
 */
export async function developBayer(frame, { demosaic = 'bilinear' } = {}) {
  // DNG BYTES are not a frame record — the misuse builds a temp DNG from
  // undefined dims (NaN length) and crashes with an opaque RangeError. The
  // bytes entry point is developPreview below.
  if (frame instanceof Uint8Array || frame instanceof ArrayBuffer) {
    throw new TypeError('developBayer expects a decodeRaw-style frame record — for DNG bytes use developPreview');
  }
  // Large mosaic frames: when the GPU develop pool is unavailable, tile the
  // develop across the CPU worker pool (Bayer crops + per-tile temp DNGs)
  // instead of one full-frame decode. With GPU available the single decode
  // in developPreview below is faster than the tiled CPU path. Falls back
  // to the single decode on any failure.
  if (!frame.linear && frame.width * frame.height >= 4_000_000 && !(await getGpuWorkerPool())) {
    try {
      const tiled = await developBayerTiled(frame, demosaic);
      if (tiled) return tiled;
    } catch (err) {
      console.warn(`[raw.js] tiled develop failed (${err.message}); developing in one piece`);
    }
  }
  const dng = await writeDNG(frame.data, frame, { thumbnail: null });
  // linear DNGs (pre-demosaicked super-resolution output) need no demosaic —
  // flashraw decodes the 3-channel raw directly; ppg/rcd demosaic are Bayer-only,
  // everything else here also works on X-Trans mosaics
  return developPreview(dng, frame.linear ? { demosaic: 'auto' } : { demosaic });
}

// Fully develop a DNG (e.g. our own merged output) with flashraw and return display-ready
// RGBA. This gives the preview the whole development chain — demosaic, white balance,
// color matrix, sRGB encoding, orientation. `demosaic: 'half-size'` (2×2 block per
// channel) keeps it fast. Also used by dng_writer.js to develop the embedded thumbnail.
/**
 * Tiled develop for large mosaic frames: partition the frame into a grid of
 * Bayer crops (each expanded by OVERLAP px of context for demosaic borders),
 * encode + develop each tile in the worker pool in parallel, and assemble
 * the cores. Cropping the Bayer data first keeps every temp DNG small, so
 * workers open a few-MB file instead of re-parsing the full-frame DNG.
 * Returns null when workers are unavailable; throws on any tile failure so
 * the caller falls back to a single develop.
 */
async function developBayerTiled(frame, demosaic) {
  const pool = await getWorkerPool();
  if (!pool) return null;
  const W = frame.width, H = frame.height;
  const OVERLAP = 2;
  const nWorkers = Math.max(1, Math.min(pool.size || 4, 6));
  const targetTiles = nWorkers * 2;
  const step = 2 * (frame.mosaic ?? 2);
  const cols = Math.min(Math.ceil(W / step), Math.max(1, Math.round(Math.sqrt(targetTiles * W / H))));
  const rows = Math.min(Math.ceil(H / step), Math.max(1, Math.ceil(targetTiles / cols)));
  const tileW = Math.ceil(W / cols / step) * step;
  const tileH = Math.ceil(H / rows / step) * step;
  const jobs = [];
  for (let ty = 0; ty * tileH < H; ty++) {
    for (let tx = 0; tx * tileW < W; tx++) {
      const core = {
        x0: tx * tileW, y0: ty * tileH,
        x1: Math.min(W, (tx + 1) * tileW), y1: Math.min(H, (ty + 1) * tileH),
      };
      // Expand by OVERLAP rounded up to a whole alignment step: cropBayerFrame
      // keeps origins/sizes on the 2*mosaic grid, and a margin that is itself
      // a multiple of step keeps the crop aligned so it reaches the frame's
      // right/bottom edges exactly instead of trimming short of the core.
      const marg = Math.ceil(OVERLAP / step) * step;
      const tf = cropBayerFrame(frame, {
        x0: core.x0 - marg, y0: core.y0 - marg,
        x1: core.x1 + marg, y1: core.y1 + marg,
      }, { minSize: 32 });
      if (!tf) return null; // degenerate grid (single tile): caller develops singly
      jobs.push({ core, tf });
    }
  }
  const results = await Promise.all(jobs.map(async ({ core, tf }) => {
    const dng = await writeDNG(tf.data, tf, { thumbnail: null });
    const dev = await developPreview(dng, { demosaic, preferGpu: false });
    return { core, tf, dev };
  }));
  const rgba = new Uint8ClampedArray(W * H * 4);
  for (const { core, tf, dev } of results) {
    if (dev.width !== tf.width || dev.height !== tf.height) {
      throw new Error(`tiled develop: tile ${tf.width}x${tf.height} returned ${dev.width}x${dev.height}`);
    }
    const ox = tf.cropOrigin.x, oy = tf.cropOrigin.y;
    const cx0 = Math.max(core.x0, ox), cy0 = Math.max(core.y0, oy);
    const cx1 = Math.min(core.x1, ox + tf.width), cy1 = Math.min(core.y1, oy + tf.height);
    if (cx1 - cx0 !== core.x1 - core.x0 || cy1 - cy0 !== core.y1 - core.y0) {
      throw new Error('tiled develop: crop does not cover its core');
    }
    const src = dev.rgba;
    const cw = cx1 - cx0, ch = cy1 - cy0;
    for (let row = 0; row < ch; row++) {
      const srcOff = ((cy0 - oy + row) * tf.width + (cx0 - ox)) * 4;
      rgba.set(src.subarray(srcOff, srcOff + cw * 4), ((cy0 + row) * W + cx0) * 4);
    }
  }
  return { width: W, height: H, rgba };
}

export async function developPreview(dngBytes, { demosaic = 'half-size', preferGpu = true } = {}) {
  // Preferred: the GPU develop pool (WebGPU build, host rgba8 download) —
  // measured ~3x the tiled CPU develop for a full frame. Then the CPU
  // worker pool (the same pool burst decoding uses). Any failure falls
  // through to the next path, ending at main-thread FlashRaw below.
  // `preferGpu: false` is for the tiled path's per-tile develops.
  if (preferGpu) {
    const gpuPool = await getGpuWorkerPool();
    if (gpuPool) {
      try {
        const frame = await gpuPool.decode(dngBytes, {
          backend: 'gpu',
          output: 'rgba8',
          demosaic,
          whiteBalance: 'as-shot',
        });
        return { width: frame.width, height: frame.height, rgba: frame.data };
      } catch (err) {
        console.warn(`[raw.js] GPU develop failed (${err.message}); falling back to CPU`);
      }
    }
  }
  const pool = await getWorkerPool();
  if (pool) {
    try {
      const remote = await pool.open(dngBytes);
      try {
        const frame = await remote.decode({
          backend: 'cpu',
          output: 'rgba8',
          demosaic,
          whiteBalance: 'as-shot',
        });
        return { width: frame.width, height: frame.height, rgba: frame.data };
      } finally {
        await remote.close();
      }
    } catch (err) {
      console.warn(`[raw.js] worker develop failed (${err.message}); developing on the main thread`);
    }
  }
  const { FlashRaw } = await loadFlashraw();
  const raw = await FlashRaw.open(dngBytes);
  try {
    const frame = await raw.decode({
      backend: 'cpu',
      output: 'rgba8',
      demosaic,
      whiteBalance: 'as-shot',
    });
    const data = frame.zeroCopy ? frame.detach() : frame.data;
    return { width: frame.width, height: frame.height, rgba: data };
  } finally {
    raw.close();
  }
}

// ---- EXIF orientation -----------------------------------------------------

// Destination -> source pixel mapping for each EXIF orientation code (the
// transform to APPLY to the stored image to display it). Codes 5-8 swap the
// axes. (x, y) is a destination pixel; W, H are the SOURCE dimensions.
function orientationSrcXY(x, y, W, H, orientation) {
  switch (orientation) {
    case 2: return [W - 1 - x, y];            // mirror horizontal
    case 3: return [W - 1 - x, H - 1 - y];    // rotate 180
    case 4: return [x, H - 1 - y];            // mirror vertical
    case 5: return [y, x];                    // transpose
    case 6: return [y, H - 1 - x];            // rotate 90 CW
    case 7: return [W - 1 - y, H - 1 - x];    // transverse (anti-diagonal flip)
    case 8: return [W - 1 - y, x];            // rotate 270 CW (90 CCW)
    default: return [x, y];
  }
}

/**
 * Rotate/flip a W×H pixel buffer by an EXIF orientation code so it is
 * display-oriented. Returns { data, width, height } (the input buffer and
 * dims unchanged for orientation 1 or an invalid code).
 */
export function rotateMosaicData(data, width, height, orientation) {
  if (!Number.isInteger(orientation) || orientation < 2 || orientation > 8) {
    return { data, width, height };
  }
  const W = width, H = height;
  const swap = orientation >= 5;
  const outW = swap ? H : W, outH = swap ? W : H;
  const out = new Uint16Array(W * H);
  switch (orientation) {
    case 2: // mirror horizontal: reverse each row
      for (let y = 0; y < H; y++) {
        const row = y * W, orow = y * outW;
        for (let x = 0; x < W; x++) out[orow + x] = data[row + (W - 1 - x)];
      }
      break;
    case 3: // rotate 180: reverse row order and each row
      for (let y = 0; y < H; y++) {
        const row = y * W, orow = (H - 1 - y) * outW;
        for (let x = 0; x < W; x++) out[orow + x] = data[row + (W - 1 - x)];
      }
      break;
    case 4: // mirror vertical: reverse row order (bulk row copies)
      for (let y = 0; y < H; y++) out.set(data.subarray(y * W, (y + 1) * W), (H - 1 - y) * outW);
      break;
    case 5: // transpose: dest(x, y) = src(y, x)
      for (let y = 0; y < H; y++) {
        const row = y * W;
        for (let x = 0; x < W; x++) out[x * outW + y] = data[row + x];
      }
      break;
    case 6: // rotate 90 CW: dest(x, y) = src(y, H-1-x)
      for (let y = 0; y < outH; y++) {
        const orow = y * outW;
        for (let x = 0; x < outW; x++) out[orow + x] = data[(H - 1 - x) * W + y];
      }
      break;
    case 7: // transverse: dest(x, y) = src(W-1-y, H-1-x)
      for (let y = 0; y < outH; y++) {
        const orow = y * outW, sx = W - 1 - y;
        for (let x = 0; x < outW; x++) out[orow + x] = data[(H - 1 - x) * W + sx];
      }
      break;
    case 8: // rotate 270 CW: dest(x, y) = src(W-1-y, x)
      for (let y = 0; y < outH; y++) {
        const orow = y * outW, sx = W - 1 - y;
        for (let x = 0; x < outW; x++) out[orow + x] = data[x * W + sx];
      }
      break;
  }
  return { data: out, width: outW, height: outH };
}

/**
 * Rotate/flip an RGBA8 buffer by an EXIF orientation code so it is
 * display-oriented (the 4-channel sibling of rotateMosaicData, using the
 * shared orientationSrcXY dest→src mapping). Returns { data, width, height }
 * (the input buffer and dims unchanged for orientation 1 or an invalid code).
 */
export function rotateRgbaData(data, width, height, orientation) {
  if (!Number.isInteger(orientation) || orientation < 2 || orientation > 8) {
    return { data, width, height };
  }
  const W = width, H = height;
  const swap = orientation >= 5;
  const outW = swap ? H : W, outH = swap ? W : H;
  const out = new Uint8ClampedArray(W * H * 4);
  for (let y = 0; y < outH; y++) {
    for (let x = 0; x < outW; x++) {
      const [sx, sy] = orientationSrcXY(x, y, W, H, orientation);
      const s = (sy * W + sx) * 4, d = (y * outW + x) * 4;
      out[d] = data[s]; out[d + 1] = data[s + 1]; out[d + 2] = data[s + 2]; out[d + 3] = data[s + 3];
    }
  }
  return { data: out, width: outW, height: outH };
}

/**
 * Permute a mosaic² pattern (CFA colors or per-position black levels,
 * row-major) by an orientation transform applied to a width×height source.
 * The pattern stays mosaic-periodic under every orientation (90° rotations
 * swap the axes; flips keep them), and destination cell (x % m, y % m) takes
 * the value of the source cell the destination pixel samples — evaluated for
 * the pattern block at the destination origin, where the source coordinates
 * still see the true W/H (their parities matter for the cell phase).
 */
export function transformMosaicPattern(values, width, height, mosaic, orientation) {
  if (!Number.isInteger(orientation) || orientation < 2 || orientation > 8) return [...values];
  const m = mosaic;
  const out = new Array(m * m);
  for (let y = 0; y < m; y++) {
    for (let x = 0; x < m; x++) {
      const [sx, sy] = orientationSrcXY(x, y, width, height, orientation);
      out[y * m + x] = values[(((sy % m) + m) % m) * m + (((sx % m) + m) % m)];
    }
  }
  return out;
}

/** Sensor-normalized point (u, v) → display-normalized point under an orientation. */
export function transformOrientationPoint(u, v, orientation) {
  switch (orientation) {
    case 2: return [1 - u, v];
    case 3: return [1 - u, 1 - v];
    case 4: return [u, 1 - v];
    case 5: return [v, u];
    case 6: return [1 - v, u];
    case 7: return [1 - v, 1 - u];
    case 8: return [v, 1 - u];
    default: return [u, v];
  }
}

/**
 * Sensor-normalized rect {x0,y0,x1,y1} → display-normalized rect under an
 * orientation (e.g. an AF area read from maker notes in stored-image
 * coordinates, expressed in the rotated frame's coordinates).
 */
export function transformOrientationBox(roi, orientation) {
  if (!roi || !Number.isInteger(orientation) || orientation < 2 || orientation > 8) return roi;
  const corners = [
    transformOrientationPoint(roi.x0, roi.y0, orientation),
    transformOrientationPoint(roi.x1, roi.y0, orientation),
    transformOrientationPoint(roi.x0, roi.y1, orientation),
    transformOrientationPoint(roi.x1, roi.y1, orientation),
  ];
  const xs = corners.map((c) => c[0]), ys = corners.map((c) => c[1]);
  return {
    x0: Math.min(...xs), y0: Math.min(...ys),
    x1: Math.max(...xs), y1: Math.max(...ys),
  };
}

// ---- crop ----------------------------------------------------------------

/**
 * Crop a decoded CFA frame to a sensor-pixel rectangle, keeping the mosaic phase
 * intact: the origin is rounded DOWN to a multiple of `mosaic` and the size to a
 * multiple of `2·mosaic` (CFA phase + an even half-res pyramid level), so `cfa` and
 * the plane-anchored `blackLevel` carry over unchanged and every tile/level of the
 * pipelines divides evenly. All interpretation metadata is copied by reference;
 * `cropOrigin` records where the crop sits in the parent (sensor px) and
 * `fullWidth/fullHeight` the parent's size.
 *
 * `rect` is in sensor px of `frame`. `minSize` is the smallest accepted crop
 * edge (the alignment pyramid needs a couple of tiles of context); a rect
 * smaller than that in either dimension is grown around its centre. Returns
 * null for a rect that covers the whole frame.
 */
export function cropBayerFrame(frame, rect, { minSize = 96, pool = null } = {}) {
  const m = frame.mosaic ?? 2;
  const W = frame.width, H = frame.height;
  const minW = Math.min(minSize, W), minH = Math.min(minSize, H);
  let x0 = Math.max(0, Math.min(W, Math.round(rect.x0)));
  let y0 = Math.max(0, Math.min(H, Math.round(rect.y0)));
  let x1 = Math.max(x0, Math.min(W, Math.round(rect.x1)));
  let y1 = Math.max(y0, Math.min(H, Math.round(rect.y1)));
  // too small: grow around the centre
  if (x1 - x0 < minW) { const c = (x0 + x1) / 2; x0 = c - minW / 2; x1 = c + minW / 2; }
  if (y1 - y0 < minH) { const c = (y0 + y1) / 2; y0 = c - minH / 2; y1 = c + minH / 2; }
  // origin a multiple of mosaic (CFA phase), size a multiple of 2·mosaic (CFA + even
  // pyramid level — for Bayer: even origin, multiple-of-4 size, as before)
  x0 = Math.floor(Math.max(0, x0) / m) * m;
  y0 = Math.floor(Math.max(0, y0) / m) * m;
  const step = 2 * m;
  x1 = x0 + Math.min(W - x0, Math.ceil((x1 - x0) / step) * step);
  y1 = y0 + Math.min(H - y0, Math.ceil((y1 - y0) / step) * step);
  x1 -= (x1 - x0) % step;
  y1 -= (y1 - y0) % step;
  const w = x1 - x0, h = y1 - y0;
  if (w === W && h === H) return null;
  const src = frame.data;
  // Optional caller-supplied buffer pool (Map<length, Uint16Array[]>): the
  // caller owns releasing the buffer back after use (e.g. after developBayer
  // has encoded it) — avoids a fresh multi-MB allocation per crop.
  let data = pool?.get(w * h)?.pop();
  if (!data || data.length !== w * h) data = new Uint16Array(w * h);
  if (x0 === 0 && w === W) {
    data.set(src.subarray(y0 * W, (y0 + h) * W));
  } else {
    for (let y = 0; y < h; y++) {
      const row = (y0 + y) * W + x0;
      data.set(src.subarray(row, row + w), y * w);
    }
  }
  return {
    ...frame,
    width: w,
    height: h,
    data,
    cropOrigin: { x: x0, y: y0 },
    fullWidth: W,
    fullHeight: H,
  };
}

// ---- extraction helpers (also used by test/roundtrip.mjs) ------------------

// BlackLevel { rows, cols, samples, values[], mean } is anchored at sensor-buffer (0,0);
// the GPU kernels expect a plane-anchored mosaic² array indexed
// [(y % mosaic) * mosaic + (x % mosaic)]. Rotate the pattern by the frame origin so both
// agree. `mosaic` is 2 for Bayer, 6 for X-Trans. The sensor pattern repeats every
// rows×cols, so any single-sample pattern whose period divides the mosaic tiles
// into the plane array — including the common 1×1 case (Nikon NEF: one level for
// the whole sensor) and 2×2 on an X-Trans mosaic. Anything else (e.g. multi-sample
// patterns, which have no per-position scalar) falls back to the mean, warned once
// per pattern shape — a burst of 100 frames must not spam 100 identical lines.
const warnedBlackPatterns = new Set();
export function extractBlackLevels(blackLevel, origin, name, mosaic = 2) {
  const oy = origin?.y ?? 0;
  const ox = origin?.x ?? 0;
  const { rows = mosaic, cols = mosaic, samples = 1, values = [], mean } = blackLevel ?? {};
  if (samples === 1 && Number.isInteger(rows) && Number.isInteger(cols)
    && rows >= 1 && cols >= 1 && mosaic % rows === 0 && mosaic % cols === 0
    && values.length === rows * cols) {
    const out = new Array(mosaic * mosaic);
    for (let y = 0; y < mosaic; y++) {
      for (let x = 0; x < mosaic; x++) {
        out[y * mosaic + x] = values[((oy + y) % rows) * cols + ((ox + x) % cols)];
      }
    }
    return out;
  }
  const pattern = `${rows}x${cols}x${samples}`;
  if (!warnedBlackPatterns.has(pattern)) {
    warnedBlackPatterns.add(pattern);
    console.warn(`[raw.js] ${name}: black level pattern ${pattern} not supported, using mean (${mean})`);
  }
  const m = Number.isFinite(mean) ? mean : 0;
  return new Array(mosaic * mosaic).fill(m);
}

// Bayer-era alias (2×2, still used by test/roundtrip.mjs).
export const extractBlack4 = (bl, origin, name) => extractBlackLevels(bl, origin, name, 2);

// CfaInfo { pattern: "RGGB" | 36-letter X-Trans string, width, height, colors } anchored
// at the frame origin. Returns numbers (0=R 1=G 2=B) of length mosaic².
export function cfaToNumbers(cfa, name, mosaic = 2) {
  const map = { R: 0, G: 1, B: 2 };
  if (!cfa || typeof cfa.pattern !== 'string') {
    if (mosaic === 2) {
      console.warn(`[raw.js] ${name}: no CFA info; assuming RGGB`);
      return [0, 1, 1, 2];
    }
    throw new Error(`${name}: no CFA info for a ${mosaic}x${mosaic} sensor`);
  }
  const n = (cfa.width || mosaic) * (cfa.height || mosaic);
  const letters = cfa.pattern.toUpperCase().slice(0, n);
  if (cfa.width !== mosaic || cfa.height !== mosaic || letters.length !== mosaic * mosaic) {
    throw new Error(`${name}: CFA pattern is ${cfa.width}x${cfa.height} ("${cfa.pattern.slice(0, 12)}…") — expected ${mosaic}x${mosaic}`);
  }
  return [...letters].map((ch) => map[ch] ?? 1);
}

// ColorMatrices.color: ColorMatrix[] { illuminant, temperature, rows, values } (XYZ→camera).
// Prefer DNG ColorMatrix1-equivalent: illuminant 21 (D65), else Standard A (17), else first.
export function pickColorMatrix(matrices, name) {
  const color = matrices?.color;
  if (!Array.isArray(color) || color.length === 0) return null;
  const pick =
    color.find((m) => m.illuminant === 21) ??
    color.find((m) => m.illuminant === 17) ??
    color[0];
  if (pick.rows !== 3 || !Array.isArray(pick.values) || pick.values.length < 9) {
    console.warn(`[raw.js] ${name}: color matrix has ${pick.rows} rows, expected 3 — omitting from output DNG`);
    return null;
  }
  return pick.values.slice(0, 9).map(Number);
}

// Deprecated alias — decoding is not DNG-specific.
export const decodeDNG = decodeRaw;
