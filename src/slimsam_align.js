// SlimSAM-embedding alignment provider (the 'pyramid+slimsamEmb' aligner):
// encodes each frame once with the SlimSAM image encoder (src/segment.js —
// the same model as subject segmentation, fetched lazily from Hugging Face)
// and hands the spatial embedding tokens to the pyramid search as a feature
// field. alignTextureEx (src/burst/align.js) resamples the field onto the
// coarsest pyramid levels and scores those levels' tile candidates by mean
// cosine distance instead of intensity differences; the finer levels then
// refine with the plain intensity search. Encodes run strictly sequentially
// (the shared ONNX session cannot run concurrently — see the module header
// of segment.js), so a burst costs ~0.7 s of encoder time per frame warm.
//
// Token handling: the encoder returns image_embeddings [1, C, 64, 64] (the
// SAM neck output over the processor's 1024x1024 padded square). Only the
// valid (non-padding) top-left region — the processor's reshaped size at
// token resolution — is kept; tokens are projected once onto a fixed seeded
// Rademacher basis (outDims dims, Johnson–Lindenstrauss: pairwise cosines are
// preserved in expectation) shared by every frame, and L2-normalized, which
// keeps the per-level feature planes small (32 channels instead of 256).

import { developBayer, decodePreviewRgba } from './raw.js';
import { downsampleRGBA } from './viz.js';
import { prepareSegmentation } from './segment.js';
import { alignTextureEx, buildPyramid } from './burst/align.js';
import { prepareFrame } from './burst/planes.js';
import { deriveAlignmentSetup, alignmentGridGeometry } from './burst/setup.js';

export const SLIMSAM_EMB_DIMS = 32;
export const SLIMSAM_EMB_LEVELS = 3;

// ------------------------------------------------------------ token extraction

/**
 * Pull token vectors out of a prepareSegmentation handle: the SAM neck output
 * image_embeddings tensor ([1,C,H,W], or NHWC [1,H,W,C] — the square spatial
 * dims disambiguate), cropped to the processor's valid (non-padding) top-left
 * region at token resolution. Returns token-major vectors
 * (tokens[(y·gridW+x)·C + c]) plus geometry.
 */
export function extractEmbeddingTokens(handle) {
  const embObj = handle?.embeddings ?? {};
  let t = embObj.image_embeddings ?? embObj.image_embeds ?? embObj.vision_embeds ?? null;
  if (!t) {
    for (const v of Object.values(embObj)) if (v?.data && v?.dims?.length) { t = v; break; }
  }
  if (!t?.data || !t.dims?.length) throw new Error('extractEmbeddingTokens: no image_embeddings tensor in the handle');
  const dims = [...t.dims];
  let C, H, W, nhwc = false;
  if (dims.length === 4 && dims[0] === 1) {
    if (dims[2] === dims[3]) { C = dims[1]; H = dims[2]; W = dims[3]; }
    else if (dims[1] === dims[2]) { nhwc = true; H = dims[1]; W = dims[2]; C = dims[3]; }
    else { C = dims[1]; H = dims[2]; W = dims[3]; }
  } else if (dims.length === 3) {
    if (dims[1] === dims[2]) { C = dims[0]; H = dims[1]; W = dims[2]; }
    else { nhwc = true; H = dims[0]; W = dims[1]; C = dims[2]; }
  } else {
    throw new Error(`extractEmbeddingTokens: unexpected image_embeddings dims [${dims.join(', ')}]`);
  }
  const data = t.data;
  if (data.length < C * H * W) throw new Error(`extractEmbeddingTokens: tensor too short (${data.length} < ${C * H * W})`);
  const reshaped = handle.reshaped ?? handle.reshapedInputSizes?.[0] ?? null;
  const gridW = reshaped ? Math.min(W, Math.max(1, Math.round(reshaped[1] / 1024 * W))) : W;
  const gridH = reshaped ? Math.min(H, Math.max(1, Math.round(reshaped[0] / 1024 * H))) : H;
  const tokens = new Float32Array(gridW * gridH * C);
  const HW = H * W;
  for (let y = 0; y < gridH; y++) {
    for (let x = 0; x < gridW; x++) {
      const dst = (y * gridW + x) * C;
      const srcTok = y * W + x;
      if (nhwc) {
        const src = srcTok * C;
        for (let c = 0; c < C; c++) tokens[dst + c] = data[src + c];
      } else {
        for (let c = 0; c < C; c++) tokens[dst + c] = data[c * HW + srcTok];
      }
    }
  }
  return { tokens, N: gridW * gridH, D: C, gridW, gridH, embW: W, embH: H, device: handle.device ?? null, dims };
}

// ------------------------------------------------------------ random projection

function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6D2B79F5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const projCache = new Map(); // `${D}x${K}x${seed}` -> Float32Array(D*K) Rademacher basis

/**
 * Project token-major vectors (N×D) onto a fixed seeded Rademacher basis
 * (±1/√K entries — the same basis for every frame and call, so projected
 * cosines stay comparable) and L2-normalize each output vector. Returns a
 * token-major Float32Array(N × outDims).
 */
export function projectEmbeddingTokens(tokens, N, D, { outDims = SLIMSAM_EMB_DIMS, seed = 0x51A5EED } = {}) {
  const K = Math.max(1, Math.round(outDims));
  const key = `${D}x${K}x${seed >>> 0}`;
  let basis = projCache.get(key);
  if (!basis) {
    const rand = mulberry32((seed ^ Math.imul(D, 0x85EBCA6B) ^ Math.imul(K, 0x27D4EB2F)) >>> 0);
    const scale = 1 / Math.sqrt(K);
    basis = new Float32Array(D * K);
    for (let i = 0; i < basis.length; i++) basis[i] = rand() < 0.5 ? -scale : scale;
    projCache.set(key, basis);
  }
  const out = new Float32Array(N * K);
  for (let n = 0; n < N; n++) {
    const srcOff = n * D, dstOff = n * K;
    for (let d = 0; d < D; d++) {
      const x = tokens[srcOff + d];
      if (!x) continue;
      const bOff = d * K;
      for (let k = 0; k < K; k++) out[dstOff + k] += x * basis[bOff + k];
    }
    let norm = 0;
    for (let k = 0; k < K; k++) norm += out[dstOff + k] * out[dstOff + k];
    norm = Math.sqrt(norm);
    if (norm > 1e-12) for (let k = 0; k < K; k++) out[dstOff + k] /= norm;
  }
  return out;
}

// ------------------------------------------------------------ per-frame fields

const fieldCache = new Map(); // frameKey -> Promise<field|null>
const FIELD_CACHE_MAX = 8;

function frameKeyFor(frame) {
  const crop = frame.cropOrigin ? `${frame.cropOrigin.x},${frame.cropOrigin.y}` : '';
  return `${frame.name}|${frame.width}x${frame.height}|${crop}`;
}

/** Encoder input for one frame: the embedded preview when usable (no demosaic; aspect-checked), else the app's half-size develop. */
async function encoderImageForFrame(frame) {
  if (frame.file) {
    try {
      const pv = await decodePreviewRgba(frame.file);
      if (pv && Math.max(pv.width, pv.height) >= 256
        && Math.abs(pv.width / pv.height - frame.width / frame.height) <= 0.02 * (frame.width / frame.height)) {
        return { rgba: pv.rgba, width: pv.width, height: pv.height, via: 'preview' };
      }
    } catch { /* fall through to the developed image */ }
  }
  const dev = await developBayer(frame, { demosaic: 'half-size' });
  return { rgba: dev.rgba, width: dev.width, height: dev.height, via: 'developed' };
}

/**
 * SlimSAM embedding field for one raw frame: {data (token-major, L2-normalized
 * per token), width, height, channels, device, via, encodeMs} or null on any
 * failure (model download/runtime unavailable, cancelled). Cached per frame
 * identity (name + dims + crop origin), like the edge-prior cache.
 */
export async function slimSamEmbeddingFieldForFrame(frame, { onProgress = null, cancelled = null, outDims = SLIMSAM_EMB_DIMS } = {}) {
  if (!frame?.data && !frame?.file) return null;
  if (cancelled?.()) return null;
  const key = `${frameKeyFor(frame)}|d${outDims}`;
  let promise = fieldCache.get(key);
  if (!promise) {
    promise = (async () => {
      try {
        const src = await encoderImageForFrame(frame);
        if (cancelled?.()) return null;
        const scale = 1024 / Math.max(src.width, src.height);
        const ew = Math.max(1, Math.round(src.width * scale)), eh = Math.max(1, Math.round(src.height * scale));
        const enc = ew === src.width && eh === src.height
          ? src
          : { ...downsampleRGBA(src.rgba instanceof Uint8ClampedArray ? src.rgba : new Uint8ClampedArray(src.rgba), src.width, src.height, ew, eh), via: src.via };
        const t0 = performance.now();
        const handle = await prepareSegmentation({ rgba: enc.rgba, width: enc.width, height: enc.height }, { onProgress });
        const encodeMs = performance.now() - t0;
        if (!handle || cancelled?.()) return null;
        const ext = extractEmbeddingTokens(handle);
        const projected = projectEmbeddingTokens(ext.tokens, ext.N, ext.D, { outDims });
        return {
          data: projected, width: ext.gridW, height: ext.gridH, channels: outDims,
          device: ext.device, via: src.via, encodeMs: Math.round(encodeMs),
        };
      } catch (err) {
        console.warn('SlimSAM embedding field failed:', err?.stack ?? err);
        return null;
      }
    })();
    fieldCache.set(key, promise);
    while (fieldCache.size > FIELD_CACHE_MAX) fieldCache.delete(fieldCache.keys().next().value);
  }
  const field = await promise;
  if (!field) fieldCache.delete(key); // failures/cancellations are not cached
  return field;
}

/** Drop the cached embedding fields. */
export function clearSlimSamFieldCache() { fieldCache.clear(); }

// ------------------------------------------------------------ grid computation

function validateField(field, label) {
  if (!field?.data || !field.width || !field.height || !field.channels) {
    throw new Error(`computeSlimSamEmbGrids: ${label} is missing or malformed`);
  }
  if (field.data.length < field.width * field.height * field.channels) {
    throw new Error(`computeSlimSamEmbGrids: ${label} data too short`);
  }
}

/**
 * Fresh pyramid alignment with SlimSAM embedding similarity at the coarsest
 * `embeddingLevels` levels (the 'pyramid+slimsamEmb' aligner): returns
 * prealigned-style integer grids parallel to `frames` (entry 0 = null; the
 * operators' reference is frames[0]). `embeddingFields` (one field per frame,
 * from slimSamEmbeddingFieldForFrame) may be supplied to skip encoding;
 * otherwise every frame is encoded here, sequentially. Throws when a field
 * cannot be produced — callers fall back to the plain pyramid.
 */
export async function computeSlimSamEmbGrids(gpu, frames, { tileSize, searchDistance, embeddingFields = null, embeddingLevels = SLIMSAM_EMB_LEVELS, onProgress = null, cancelled = null }) {
  if (!frames?.length) throw new Error('computeSlimSamEmbGrids: no frames');
  let fields = embeddingFields;
  if (!fields) {
    fields = [];
    for (let i = 0; i < frames.length; i++) {
      if (cancelled?.()) return null;
      fields.push(await slimSamEmbeddingFieldForFrame(frames[i], {
        cancelled,
        onProgress: (p) => onProgress?.({ stage: 'slimsam-emb-encode', frame: i, total: frames.length, ...p }),
      }));
      onProgress?.({ stage: 'slimsam-emb-encode', frame: i + 1, total: frames.length });
    }
  }
  if (fields.length !== frames.length) throw new Error('computeSlimSamEmbGrids: embeddingFields must parallel frames');
  fields.forEach((f, i) => validateField(f, `embedding field ${i} (${frames[i].name})`));
  const channels = fields[0].channels;
  if (!fields.every((f) => f.channels === channels)) {
    throw new Error('computeSlimSamEmbGrids: embedding fields have mismatched channel counts');
  }

  const mosaic = frames[0].mosaic ?? 2;
  const W = frames[0].width, H = frames[0].height;
  const setup = deriveAlignmentSetup(W, H, tileSize, searchDistance, mosaic);
  const { downscaleFactorArray, tileSizeArray, nLevels, padX, padY } = setup;
  const geom = alignmentGridGeometry(Math.floor((W + 2 * padX) / mosaic), Math.floor((H + 2 * padY) / mosaic), downscaleFactorArray, tileSizeArray);
  const { nTilesX, nTilesY } = geom;
  const meanBlack = (f) => Math.max(0, f.blackLevel.reduce((a, b) => a + b, 0) / f.blackLevel.length);
  const embeddingFrame = { frameW: W, frameH: H, padX, padY };

  const refPadded = await prepareFrame(gpu, frames[0], padX, padY);
  const refPyramid = buildPyramid(gpu, refPadded, downscaleFactorArray, meanBlack(frames[0]));
  refPadded.buf.destroy();
  const grids = new Array(frames.length).fill(null);
  for (let f = 1; f < frames.length; f++) {
    if (cancelled?.()) {
      for (const p of refPyramid) p.buf.destroy();
      return null;
    }
    const compPadded = await prepareFrame(gpu, frames[f], padX, padY);
    const { alignment } = alignTextureEx(gpu, refPyramid, compPadded, {
      nLevels, downscaleFactorArray, tileSizeArray,
      compBlackMean: meanBlack(frames[f]), skipWarp: true,
      slimSamEmb: { refField: fields[0], compField: fields[f], levels: embeddingLevels },
      embeddingFrame,
    });
    const texels = new Int32Array(await gpu.readBack(alignment.buf, nTilesX * nTilesY * 8));
    alignment.buf.destroy();
    compPadded.buf.destroy();
    grids[f] = { texels, w: nTilesX, h: nTilesY };
    onProgress?.({ stage: 'slimsam-emb-align', frame: f, total: frames.length - 1 });
  }
  for (const p of refPyramid) p.buf.destroy();
  return grids;
}
