import { writeDNG } from './dng_writer.js';

// flashraw wrapper: DNG file → raw Bayer frame + interpretation metadata.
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

async function loadFlashraw() {
  if (!modulePromise) {
    modulePromise = (async () => {
      let lastErr = null;
      for (const url of FLASHRAW_SOURCES) {
        try {
          return await import(/* @vite-ignore */ url);
        } catch (err) {
          lastErr = err;
          console.warn(`[raw.js] could not load flashraw from ${url}: ${err.message}`);
        }
      }
      throw new Error(
        `Failed to load flashraw (${lastErr?.message}). Run \`npm install flashraw\` in burst-photo-web/ — the WASM binaries are import.meta.url assets and are served reliably from a local install.`
      );
    })();
  }
  return modulePromise;
}

async function loadFlashrawWorker() {
  let lastErr = null;
  for (const url of FLASHRAW_WORKER_SOURCES) {
    try {
      return { module: await import(/* @vite-ignore */ url), url };
    } catch (err) {
      lastErr = err;
      console.warn(`[raw.js] could not load flashraw/worker from ${url}: ${err.message}`);
    }
  }
  throw new Error(`Failed to load flashraw/worker (${lastErr?.message})`);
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

// Post-process a decoded frame (from a pool worker or the main thread) plus its
// RawMetadata into the app's frame record. `frame` is a DecodedFrame (main thread,
// may zeroCopy-view WASM memory) or the pool's plain FrameFields object.
function finalizeFrame(frame, meta, name) {
  if (meta.layout !== 'bayer' && meta.layout !== 'quad-bayer') {
    throw new Error(
      `${name}: sensor layout "${meta.layout}" is out of scope for this PoC (bayer only)` +
      (meta.layout === 'x-trans' ? ' — X-Trans is not ported yet.' : '')
    );
  }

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

  const blackLevel = extractBlack4(frame.blackLevel, frame.origin, name);
  const whiteLevel = Math.max(...(frame.whiteLevel?.length ? frame.whiteLevel : [65535]));
  const whiteBalance = frame.whiteBalance ?? meta.whiteBalance ?? null;
  const whiteBalanceApplied = Boolean(frame.whiteBalanceApplied ?? meta.whiteBalanceApplied ?? false);
  const cfa = cfaToNumbers(frame.cfa, name);
  const colorMatrix = pickColorMatrix(frame.colorMatrices ?? meta.colorMatrices, name);

  return {
    name,
    width,
    height,
    data,                 // Uint16Array, W*H Bayer mosaic (active area, raw black-offset values)
    blackLevel,           // number[4], plane-anchored (pre-rotated by frame.origin)
    whiteLevel,
    cfa,                  // [c0,c1,c2,c3] row-major, 0=R 1=G 2=B
    colorMatrix,          // number[9] | null  (XYZ→camera, illuminant D65 preferred)
    whiteBalance,         // [R, G, B, G2] as-shot multipliers normalized to G=1, or null
    whiteBalanceApplied,  // true when samples are ALREADY white-balanced (sNEF, Sony
                          // lossless YCbCr): never apply WB gains to these
    orientation: meta.orientation ?? 1,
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
  const dng = await writeDNG(frame.data, frame, { thumbnail: null });
  // linear DNGs (pre-demosaicked super-resolution output) need no demosaic —
  // flashraw decodes the 3-channel raw directly, and only 'edge-aware'/'bilinear'
  // /'auto' are even accepted for non-Bayer sensors
  return developPreview(dng, frame.linear ? { demosaic: 'auto' } : { demosaic });
}

// Fully develop a DNG (e.g. our own merged output) with flashraw and return display-ready
// RGBA. This gives the preview the whole development chain — demosaic, white balance,
// color matrix, sRGB encoding, orientation. `demosaic: 'half-size'` (2×2 block per
// channel) keeps it fast. Also used by dng_writer.js to develop the embedded thumbnail.
export async function developPreview(dngBytes, { demosaic = 'half-size' } = {}) {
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

// ---- crop ----------------------------------------------------------------

/**
 * Crop a decoded Bayer frame to a sensor-pixel rectangle, keeping the 2x2 CFA
 * phase intact: the origin is rounded DOWN to even and the size to a multiple
 * of 4 (even for the CFA, x2 so the half-res pyramid level stays even too), so
 * `cfa` and the plane-anchored `blackLevel` carry over unchanged and every
 * tile/level of the pipelines divides evenly. All interpretation metadata is
 * copied by reference; `cropOrigin` records where the crop sits in the parent
 * (sensor px) and `fullWidth/fullHeight` the parent's size.
 *
 * `rect` is in sensor px of `frame`. `minSize` is the smallest accepted crop
 * edge (the alignment pyramid needs a couple of tiles of context); a rect
 * smaller than that in either dimension is grown around its centre. Returns
 * null for a rect that covers the whole frame.
 */
export function cropBayerFrame(frame, rect, { minSize = 96 } = {}) {
  const W = frame.width, H = frame.height;
  const minW = Math.min(minSize, W), minH = Math.min(minSize, H);
  let x0 = Math.max(0, Math.min(W, Math.round(rect.x0)));
  let y0 = Math.max(0, Math.min(H, Math.round(rect.y0)));
  let x1 = Math.max(x0, Math.min(W, Math.round(rect.x1)));
  let y1 = Math.max(y0, Math.min(H, Math.round(rect.y1)));
  // too small: grow around the centre
  if (x1 - x0 < minW) { const c = (x0 + x1) / 2; x0 = c - minW / 2; x1 = c + minW / 2; }
  if (y1 - y0 < minH) { const c = (y0 + y1) / 2; y0 = c - minH / 2; y1 = c + minH / 2; }
  // even origin (CFA phase), size a multiple of 4 (CFA + half-res pyramid level)
  x0 = Math.floor(Math.max(0, x0) / 2) * 2;
  y0 = Math.floor(Math.max(0, y0) / 2) * 2;
  x1 = x0 + Math.min(W - x0, Math.ceil((x1 - x0) / 4) * 4);
  y1 = y0 + Math.min(H - y0, Math.ceil((y1 - y0) / 4) * 4);
  x1 -= (x1 - x0) % 4;
  y1 -= (y1 - y0) % 4;
  const w = x1 - x0, h = y1 - y0;
  if (w === W && h === H) return null;
  const src = frame.data;
  const data = new Uint16Array(w * h);
  for (let y = 0; y < h; y++) {
    const row = (y0 + y) * W + x0;
    data.set(src.subarray(row, row + w), y * w);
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
// our GPU kernels expect a plane-anchored 2×2 array indexed [(y%2)*2 + (x%2)]. Rotate the
// pattern by the frame origin so both agree.
export function extractBlack4(blackLevel, origin, name) {
  const oy = origin?.y ?? 0;
  const ox = origin?.x ?? 0;
  const { rows = 2, cols = 2, samples = 1, values = [], mean } = blackLevel ?? {};
  if (rows === 2 && cols === 2 && samples === 1 && values.length === 4) {
    const at = (y, x) => values[((y % rows) * cols) + (x % cols)];
    return [at(oy, ox), at(oy, ox + 1), at(oy + 1, ox), at(oy + 1, ox + 1)];
  }
  console.warn(`[raw.js] ${name}: black level pattern ${rows}x${cols}x${samples} not supported, using mean (${mean})`);
  const m = Number.isFinite(mean) ? mean : 0;
  return [m, m, m, m];
}

// CfaInfo { pattern: "RGGB", width, height, colors } anchored at the frame origin.
export function cfaToNumbers(cfa, name) {
  const map = { R: 0, G: 1, B: 2 };
  if (!cfa || typeof cfa.pattern !== 'string') {
    console.warn(`[raw.js] ${name}: no CFA info; assuming RGGB`);
    return [0, 1, 1, 2];
  }
  const letters = cfa.pattern.toUpperCase().slice(0, cfa.width * cfa.height || 4);
  if (cfa.width !== 2 || cfa.height !== 2) {
    throw new Error(`${name}: CFA pattern is ${cfa.width}x${cfa.height} ("${cfa.pattern}") — PoC supports 2x2 Bayer only`);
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
