// Depth Anything V3 (DA3-Small, mono) in-browser via ONNX Runtime Web —
// the depth-gradient source for the edge-prior pairwise weights. The model
// (Apache-2.0) is fetched lazily from Hugging Face on first use: the int8
// export by en970 (28.9 MB, produced for the MIT-licensed depth-realtime
// browser viewer) runs on WebGPU measured ~2.8 s at 518×350; fallbacks are
// WASM+q8, then WebGPU+fp16. Nothing is downloaded unless the depth-edge
// prior is enabled. Any failure returns null and callers fall back to the
// SlimSAM-only edge map (see src/edge_prior.js).
//
// Measured contract of the exported graph (onnx-community/en970 DA3-small):
//   input  pixel_values [1, 1, 3, H, W] (batch, views, C — DA3 is a
//          multi-view model; single image = one view), H,W multiples of
//          the ViT patch size 14, ImageNet-normalized RGB in [0,1] scale.
//   output predicted_depth [1, 1, H, W] (relative depth up to scale,
//          larger = farther; log-gradient magnitudes are invariant to the
//          unknown scale/shift conventions), plus confidence/extrinsics/
//          intrinsics we ignore for monocular stills.

import { blurGrid, sampleGridBilinear } from './segment_prior.js';

export const DA3_MODEL_Q8_URL =
  'https://huggingface.co/en970/depth-anything-v3-small-onnx/resolve/main/onnx/model_quantized.onnx';
export const DA3_MODEL_FP16_URL =
  'https://huggingface.co/en970/depth-anything-v3-small-onnx/resolve/main/onnx/model_fp16.onnx';
export const ORT_VERSION = '1.22.0';
const ORT_CDN = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist`;

const PATCH = 14;
const LONG_SIDE = 518;
const MEAN = [0.485, 0.456, 0.406];
const STD = [0.229, 0.224, 0.225];
const CREATE_TIMEOUT_MS = 90_000;
const RUN_TIMEOUT_MS = 180_000;

/**
 * Depth-gradient edge map (pure): edge probability per pixel in [0,1] from
 * a relative-depth field. Works on log-depth (relative gradients are
 * scale-free), blurs the log field first (raw DA3 output speckles on
 * textured surfaces — wood grain reads as micro-relief), then takes the
 * max neighbor |Δlog d|, normalized by its `pct` percentile with a soft
 * knee (v^1.5) suppressing weak speckle. Returns {edge, width, height, stats}.
 */
export function depthToEdgeMap(depth, w, h, { blurRadius = 2, pct = 99 } = {}) {
  const edge = new Float32Array(w * h);
  const stats = { p2: 0, p98: 0, gradP: 0 };
  if (!depth || depth.length < w * h || w < 2 || h < 2) return { edge, width: w, height: h, stats };
  const sorted = Float32Array.from(depth.subarray ? depth.subarray(0, w * h) : depth).sort();
  const at = (q) => sorted[Math.min(sorted.length - 1, Math.max(0, Math.floor(q * sorted.length)))];
  const p2 = at(0.02), p98 = at(0.98);
  stats.p2 = p2; stats.p98 = p98;
  const range = p98 - p2;
  if (!(range > 0)) return { edge, width: w, height: h, stats };
  const eps = 0.02 * range;
  const logd = new Float32Array(w * h);
  for (let i = 0; i < w * h; i++) logd[i] = Math.log(Math.max(depth[i] - p2 + eps, eps));
  const blurred = blurRadius > 0 ? blurGrid(logd, w, h, blurRadius) : logd;
  const grad = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      let m = 0;
      if (x + 1 < w) m = Math.max(m, Math.abs(blurred[i] - blurred[i + 1]));
      if (x > 0) m = Math.max(m, Math.abs(blurred[i] - blurred[i - 1]));
      if (y + 1 < h) m = Math.max(m, Math.abs(blurred[i] - blurred[i + w]));
      if (y > 0) m = Math.max(m, Math.abs(blurred[i] - blurred[i - w]));
      grad[i] = m;
    }
  }
  const gSorted = Float32Array.from(grad).sort();
  const gp = gSorted[Math.min(gSorted.length - 1, Math.floor((pct / 100) * gSorted.length))];
  stats.gradP = gp;
  if (!(gp > 0)) return { edge, width: w, height: h, stats };
  for (let i = 0; i < w * h; i++) {
    const v = Math.min(1, grad[i] / gp);
    edge[i] = Math.pow(v, 1.5);
  }
  return { edge, width: w, height: h, stats };
}

// ------------------------------------------------------------ ORT plumbing

const ortPromises = new Map(); // kind -> Promise<ort namespace>
function loadOrt(kind) {
  if (!ortPromises.has(kind)) {
    const url = `${ORT_CDN}/ort.${kind}.min.mjs`;
    ortPromises.set(kind, import(/* @vite-ignore */ url));
  }
  return ortPromises.get(kind);
}

function withTimeout(promise, ms, label) {
  let timer = null;
  const timeout = new Promise((_, reject) => {
    timer = setTimeout(() => reject(new Error(`${label} timed out after ${ms} ms`)), ms);
  });
  return Promise.race([promise, timeout]).finally(() => clearTimeout(timer));
}

let sessionInfoPromise = null; // Promise<{session, ort, device, modelKey} | null>

async function createSession({ onProgress = null } = {}) {
  const attempts = [];
  if (typeof navigator !== 'undefined' && navigator.gpu) {
    attempts.push({ device: 'webgpu', kind: 'webgpu', ep: 'webgpu', modelKey: 'q8', url: DA3_MODEL_Q8_URL });
  }
  attempts.push({ device: 'wasm', kind: 'wasm', ep: 'wasm', modelKey: 'q8', url: DA3_MODEL_Q8_URL });
  if (typeof navigator !== 'undefined' && navigator.gpu) {
    attempts.push({ device: 'webgpu', kind: 'webgpu', ep: 'webgpu', modelKey: 'fp16', url: DA3_MODEL_FP16_URL });
  }
  for (const a of attempts) {
    try {
      onProgress?.({ stage: 'depth-load', attempt: `${a.device}/${a.modelKey}` });
      const ort = await loadOrt(a.kind);
      ort.env.wasm.wasmPaths = `${ORT_CDN}/`;
      if (a.ep === 'wasm') ort.env.wasm.numThreads = 1; // no COOP/COEP on static hosting
      const session = await withTimeout(
        ort.InferenceSession.create(a.url, { executionProviders: [a.ep] }),
        CREATE_TIMEOUT_MS, `Depth Anything session create (${a.device}/${a.modelKey})`);
      return { session, ort, device: a.device, modelKey: a.modelKey };
    } catch (err) {
      console.warn(`Depth Anything ${a.device}/${a.modelKey} unavailable, trying next:`, err?.message ?? err);
    }
  }
  return null;
}

function getSession(onProgress) {
  if (!sessionInfoPromise) {
    sessionInfoPromise = createSession({ onProgress }).catch(() => null);
  }
  return sessionInfoPromise;
}

/** Drop the cached session (after a failed run) so the next call recreates it. */
function invalidateSession(info) {
  sessionInfoPromise = null;
  try { info?.session?.release?.(); } catch { /* best-effort */ }
}

// ---------------------------------------------------------------- inference

/**
 * Monocular relative depth for an RGBA image ({rgba, width, height}).
 * Returns {depth: {data, width, height} (bilinear-upsampled to the image
 * size), device, modelKey, inputSize: [tw, th], ms} or null on any failure.
 */
export async function estimateDepth(image, { onProgress = null, cancelled = null, longSide = LONG_SIDE } = {}) {
  const { rgba, width, height } = image ?? {};
  if (!rgba || !width || !height || cancelled?.()) return null;
  const info = await getSession(onProgress);
  if (!info || cancelled?.()) return null;
  const { session, ort, device, modelKey } = info;

  // resize to a multiple-of-14 input at ~longSide px (canvas smoothing)
  const scale = longSide / Math.max(width, height);
  const tw = Math.max(PATCH, Math.round((width * scale) / PATCH) * PATCH);
  const th = Math.max(PATCH, Math.round((height * scale) / PATCH) * PATCH);
  const srcCanvas = new OffscreenCanvas(width, height);
  srcCanvas.getContext('2d').putImageData(new ImageData(new Uint8ClampedArray(rgba), width, height), 0, 0);
  const dstCanvas = new OffscreenCanvas(tw, th);
  const dctx = dstCanvas.getContext('2d');
  dctx.imageSmoothingEnabled = true;
  dctx.imageSmoothingQuality = 'high';
  dctx.drawImage(srcCanvas, 0, 0, tw, th);
  const px = dctx.getImageData(0, 0, tw, th).data;

  const data = new Float32Array(3 * tw * th);
  for (let i = 0; i < tw * th; i++) {
    for (let c = 0; c < 3; c++) {
      data[c * tw * th + i] = (px[4 * i + c] / 255 - MEAN[c]) / STD[c];
    }
  }
  if (cancelled?.()) return null;

  const inputName = session.inputNames?.[0] ?? 'pixel_values';
  const tensor = new ort.Tensor('float32', data, [1, 1, 3, th, tw]);
  onProgress?.({ stage: 'depth-run', device, modelKey });
  const t0 = performance.now();
  let out;
  try {
    out = await withTimeout(session.run({ [inputName]: tensor }), RUN_TIMEOUT_MS, 'Depth Anything inference');
  } catch (err) {
    console.warn('Depth Anything inference failed (session reset):', err?.message ?? err);
    invalidateSession(info);
    return null;
  }
  const ms = performance.now() - t0;
  const depthOut = out?.predicted_depth ?? out?.[session.outputNames?.[0]];
  if (!depthOut?.data) return null;
  const dims = depthOut.dims ?? [];
  // [1,1,H,W] (or [1,V,H,W] multi-view: take view 0)
  const dw = dims[dims.length - 1], dh = dims[dims.length - 2];
  if (!dw || !dh || depthOut.data.length < dw * dh) return null;
  const native = Float32Array.from(depthOut.data.subarray(0, dw * dh));

  // bilinear upsample to the source image size
  const up = new Float32Array(width * height);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      up[y * width + x] = sampleGridBilinear(native, dw, dh, (x + 0.5) / width, (y + 0.5) / height);
    }
  }
  return {
    depth: { data: up, width, height },
    device, modelKey, inputSize: [tw, th], ms: Math.round(ms),
  };
}

/**
 * Depth-gradient edge map for an RGBA image: estimateDepth + depthToEdgeMap.
 * Returns {edgeMap: {edge,width,height}, depth, edgeStats, device, ...} | null.
 */
export async function estimateDepthEdgeMap(image, opts = {}) {
  const r = await estimateDepth(image, opts);
  if (!r) return null;
  const em = depthToEdgeMap(r.depth.data, r.depth.width, r.depth.height, {
    blurRadius: opts.blurRadius ?? 2,
  });
  return {
    ...r,
    edgeMap: { edge: em.edge, width: em.width, height: em.height },
    edgeStats: em.stats,
  };
}
