// Subject segmentation with SlimSAM-77 (SAM architecture, ~77M params) running
// entirely in-browser via transformers.js + ONNX Runtime (WebGPU when available,
// WASM otherwise), following Xenova's segment-anything-webgpu demo. The model
// (Xenova/slimsam-77-uniform, Apache-2.0) is vendored locally by
// scripts/fetch-models.mjs into vendor/models/ (shipped in dist/ by the build)
// and loaded same-origin when present; otherwise it is fetched lazily from the
// Hugging Face hub on first use and cached by transformers.js in Cache Storage.
// Nothing is downloaded in the default no-AF flow.
//
// Two entry points:
// - prepareSegmentation(image) runs the (expensive) image encoder ONCE and
//   returns a handle carrying the image embeddings;
// - decodeSegmentation(handle, prompt) runs only the mask decoder for one
//   point/box prompt (~17 ms measured after a ~0.7 s encode on WebGPU), so
//   segmenting many objects in the same frame is nearly free after the first.
// segmentSubject(image, prompt) is the original one-shot convenience wrapper
// (prepare + decode), kept for existing callers: it takes a downscaled developed
// image plus an AF point/box prompt (frame fractions) and returns the chosen
// mask for the object containing the point (IoU argmax, with a subject-size
// preference breaking near-ties — see pickMaskIndex):
// { mask: Uint8Array, width, height, score, coverage, bbox, device,
//   candidates: [{mask,width,height,score,coverage,bbox}], chosenIndex }.
// Any failure (no network, no WebGPU/WASM support, degenerate mask) returns null
// so callers fall back to the AF box.

const MODEL_ID = 'Xenova/slimsam-77-uniform';
const TRANSFORMERS_CDN = 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.3.3';

let libPromise = null;
function loadLib() {
  if (!libPromise) {
    libPromise = import(/* @vite-ignore */ TRANSFORMERS_CDN).catch((err) => {
      libPromise = null;
      throw err;
    });
  }
  return libPromise;
}

let modelPromise = null;
async function loadModel(onProgress) {
  const { SamModel, AutoProcessor, env } = await loadLib();
  env.allowLocalModels = true; // prefer the vendored copy (scripts/fetch-models.mjs)
  env.localModelPath = new URL('../vendor/models/', import.meta.url).href;
  // allowRemoteModels stays enabled: HF-hub fallback when not vendored
  const progress_callback = onProgress
    ? (e) => { try { onProgress(e); } catch { /* progress is best-effort */ } }
    : undefined;
  // WebGPU+fp16 first (fastest, the demo's choice), then WASM+q8 (works everywhere)
  const attempts = [];
  if (typeof navigator !== 'undefined' && navigator.gpu) {
    attempts.push({ device: 'webgpu', dtype: 'fp16' });
  }
  attempts.push({ device: 'wasm', dtype: 'q8' });
  let lastErr = null;
  for (const opts of attempts) {
    try {
      const model = await SamModel.from_pretrained(MODEL_ID, { ...opts, progress_callback });
      const processor = await AutoProcessor.from_pretrained(MODEL_ID, { progress_callback });
      return { model, processor, device: opts.device };
    } catch (err) {
      lastErr = err;
      console.warn(`SlimSAM load failed (${opts.device}/${opts.dtype}), trying next:`, err);
    }
  }
  throw lastErr;
}

// Mask-choice tie-breaking: SAM returns 3 candidate masks (whole / part /
// subpart) with predicted IoUs. The IoU winner stands unless another candidate
// is within MASK_NEAR_TIE_IOU of it — then prefer the candidate whose size is
// subject-like: coverage within [MASK_COVERAGE_MIN, MASK_COVERAGE_MAX] of the
// frame (penalty 0), growing logarithmically outside the band. This stops a
// near-tie from selecting an eye-only mask (too few patches to rank over) or a
// whole-background mask (dilutes the subject) over the actual subject.
export const MASK_NEAR_TIE_IOU = 0.05;
export const MASK_COVERAGE_MIN = 0.005;
export const MASK_COVERAGE_MAX = 0.30;

export function maskSizePenalty(coverage) {
  if (!(coverage > 0)) return 4;
  if (coverage < MASK_COVERAGE_MIN) return Math.log2(MASK_COVERAGE_MIN / coverage);
  if (coverage > MASK_COVERAGE_MAX) return Math.log2(coverage / MASK_COVERAGE_MAX);
  return 0;
}

/** Index of the chosen candidate: best IoU, with the size preference breaking near-ties. */
export function pickMaskIndex(scores, coverages) {
  const n = Math.min(scores?.length ?? 0, coverages?.length ?? 0);
  if (!n) return 0;
  let bestIou = -Infinity;
  for (let i = 0; i < n; i++) if (Number.isFinite(scores[i]) && scores[i] > bestIou) bestIou = scores[i];
  if (!Number.isFinite(bestIou)) bestIou = 0;
  let best = -1, bestPenalty = Infinity, bestScore = -Infinity;
  for (let i = 0; i < n; i++) {
    const s = Number.isFinite(scores[i]) ? scores[i] : -Infinity;
    if (s < bestIou - MASK_NEAR_TIE_IOU) continue;
    const penalty = maskSizePenalty(coverages[i]);
    if (penalty < bestPenalty - 1e-9 || (Math.abs(penalty - bestPenalty) <= 1e-9 && s > bestScore)) {
      best = i; bestPenalty = penalty; bestScore = s;
    }
  }
  return best >= 0 ? best : 0;
}

async function loadSam(onProgress) {
  if (!modelPromise) {
    modelPromise = loadModel(onProgress).catch((err) => { modelPromise = null; throw err; });
  }
  return modelPromise;
}

/**
 * Encode one image once for many prompt decodes. Returns a handle (opaque to
 * callers; pass it to decodeSegmentation) or null on any failure.
 * @param {{rgba: Uint8ClampedArray|Uint8Array, width: number, height: number}} image
 * @param {{onProgress?: (event:any)=>void}} opts download-progress callback
 */
export async function prepareSegmentation(image, { onProgress = null } = {}) {
  const { rgba, width, height } = image ?? {};
  if (!rgba || !width || !height) return null;
  try {
    const { model, processor, device } = await loadSam(onProgress);
    const { RawImage } = await loadLib();

    // transformers.js RawImage input via canvas blob (the demo's upload path)
    const canvas = new OffscreenCanvas(width, height);
    const ctx = canvas.getContext('2d');
    ctx.putImageData(new ImageData(new Uint8ClampedArray(rgba), width, height), 0, 0);
    const blob = await canvas.convertToBlob({ type: 'image/png' });
    const raw = await RawImage.fromBlob(blob);

    const processed = await processor(raw);
    const embeddings = await model.get_image_embeddings(processed);
    return {
      model, processor, device, embeddings,
      reshaped: processed.reshaped_input_sizes[0], // [height, width] at 1024px space
      originalSizes: processed.original_sizes,
      reshapedInputSizes: processed.reshaped_input_sizes,
      width, height,
    };
  } catch (err) {
    console.warn('subject segmentation prepare failed (falling back to AF box):', err?.stack ?? err);
    return null;
  }
}

/**
 * Decode all candidate masks for one prompt against a prepared image handle.
 * Returns the chosen candidate (see the module header for the shape, including
 * every candidate) or null on failure / degenerate output.
 * @param {object} handle from prepareSegmentation()
 * @param {{cx: number, cy: number, box?: {x0,y0,x1,y1}}} prompt (frame fractions;
 *   box is sent only if the decoder graph declares an input_boxes input — the
 *   current SlimSAM export does not, so prompts run point-only)
 */
export async function decodeSegmentation(handle, prompt) {
  const { cx, cy, box = null } = prompt ?? {};
  if (!handle || !(cx >= 0 && cx <= 1) || !(cy >= 0 && cy <= 1)) return null;
  try {
    const { model, processor, device, embeddings } = handle;
    const { Tensor } = await loadLib();
    const reshaped = handle.reshaped;
    const toResized = (fx, fy) => [fx * reshaped[1], fy * reshaped[0]];

    const [px, py] = toResized(cx, cy);
    const inputs = {
      ...embeddings,
      input_points: new Tensor('float32', new Float32Array([px, py]), [1, 1, 1, 2]),
      input_labels: new Tensor('int64', [1n], [1, 1, 1]),
    };
    // The exported SlimSAM decoder graph declares no input_boxes input at all
    // (its 4 inputs are image_embeddings, image_positional_embeddings,
    // input_points, input_labels): transformers.js would forward a box anyway
    // and ORT drops it with a "Too many inputs were provided (5 > 4) ...
    // input_boxes" warning on EVERY decode. Only send the box when the graph
    // actually declares the input — with the current export every prompt is
    // point-only (which is all that has ever run; boxes were silently ignored).
    const decoderInputs = model.sessions?.prompt_encoder_mask_decoder?.inputNames;
    if (box && (!decoderInputs || decoderInputs.includes('input_boxes'))) {
      const [bx0, by0] = toResized(box.x0, box.y0);
      const [bx1, by1] = toResized(box.x1, box.y1);
      inputs.input_boxes = new Tensor('float32', new Float32Array([bx0, by0, bx1, by1]), [1, 1, 4]);
    }
    let out;
    try {
      out = await model(inputs);
    } catch (err) {
      if (!inputs.input_boxes) throw err;
      console.warn('SlimSAM box prompt failed, retrying point-only:', err);
      delete inputs.input_boxes;
      out = await model(inputs);
    }

    const masksOut = await processor.post_process_masks(
      out.pred_masks, handle.originalSizes, handle.reshapedInputSizes);
    // post_process_masks returns one binarized (0/1) bool Tensor per batch item,
    // dims [nMasks, H, W], planes contiguous — take item 0 (defensively unwrap
    // a possible leading batch dim if the shape ever differs).
    const mt = Array.isArray(masksOut) ? masksOut[0] : masksOut;
    const scores = out.iou_scores?.data ? Float32Array.from(out.iou_scores.data) : null;
    const dims = mt?.dims ?? [];
    const [nMasks, mh, mw] = dims.length === 4 ? [dims[1], dims[2], dims[3]] : [dims[0], dims[1], dims[2]];
    if (!mw || !mh || !nMasks || mt.data.length < nMasks * mw * mh) return null;

    // Materialize every candidate (the decoder's whole/part/subpart triplet —
    // multi-object callers want the runners-up too, not just the winner)
    const src = mt.data;
    const planeSize = mw * mh;
    const candidates = [];
    const coverages = new Float32Array(nMasks);
    for (let m = 0; m < nMasks; m++) {
      const mask = new Uint8Array(planeSize);
      const base = m * planeSize;
      let covered = 0, minX = mw, minY = mh, maxX = -1, maxY = -1;
      for (let i = 0; i < planeSize; i++) {
        if (src[base + i] > 0) {
          mask[i] = 1;
          covered++;
          const x = i % mw, y = (i / mw) | 0;
          if (x < minX) minX = x;
          if (x > maxX) maxX = x;
          if (y < minY) minY = y;
          if (y > maxY) maxY = y;
        }
      }
      coverages[m] = covered / planeSize;
      candidates.push({
        mask, width: mw, height: mh,
        score: scores ? (scores[m] ?? null) : null,
        coverage: coverages[m],
        bbox: covered
          ? { x0: minX / mw, y0: minY / mh, x1: (maxX + 1) / mw, y1: (maxY + 1) / mh }
          : { x0: 0, y0: 0, x1: 0, y1: 0 },
      });
    }
    const effScores = scores && Math.min(scores.length, nMasks) ? scores : new Float32Array(nMasks);
    const best = pickMaskIndex(effScores, coverages);
    if (!coverages[best]) return null;
    return { ...candidates[best], device, candidates, chosenIndex: best };
  } catch (err) {
    console.warn('subject segmentation failed (falling back to AF box):', err?.stack ?? err);
    return null;
  }
}

// ---------------------------------------------------------- dense edge map
//
// semanticEdgeMap: a dense semantic-edge probability map from the SAME
// encoder handle — prompt the decoder on a regular point grid (automatic
// mask generation, lite), keep every candidate mask over the score floor,
// and accumulate how often each pixel pair is SPLIT by a mask boundary.
// The result is dark (≈1) along boundaries that separate different objects
// and ≈0 inside one object: a boundary only registers when masks from
// several prompt points agree it exists, while within-object texture
// produces few consistent splits. Measured on a 1024×684 frame: 16×11 grid,
// 393/528 candidates ≥0.8 IoU, ≈0.9% of pixels above split-frequency 0.2.

export const EDGE_MAP_GRID = 16;
export const EDGE_MAP_SCORE_MIN = 0.8;

/**
 * Accumulate mask-boundary split counts over candidate masks ({mask, score}
 * objects or raw Uint8Arrays). Returns {hSplit, vSplit, kept}: hSplit[y][x]
 * counts masks whose boundary separates (x,y)-(x+1,y); vSplit likewise
 * vertically. Candidates below scoreMin (when they carry a score) are skipped.
 */
export function accumulateMaskBoundaries(candidates, width, height, scoreMin = EDGE_MAP_SCORE_MIN) {
  const hSplit = new Uint32Array(width * height);
  const vSplit = new Uint32Array(width * height);
  let kept = 0;
  for (const cand of candidates ?? []) {
    const mask = cand?.mask ?? cand;
    if (!mask || mask.length < width * height) continue;
    const score = cand?.score;
    if (score != null && score < scoreMin) continue;
    kept++;
    for (let y = 0; y < height; y++) {
      const base = y * width;
      for (let x = 0; x < width - 1; x++) {
        if (mask[base + x] !== mask[base + x + 1]) hSplit[base + x]++;
      }
      if (y < height - 1) {
        const base2 = base + width;
        for (let x = 0; x < width; x++) {
          if (mask[base + x] !== mask[base2 + x]) vSplit[base + x]++;
        }
      }
    }
  }
  return { hSplit, vSplit, kept };
}

/**
 * Dense semantic edge map for a prepared handle: grid-prompted decodes,
 * boundary accumulation, normalized by the kept-mask count. Returns
 * {edge: Float32Array (width*height, [0,1]), width, height, kept, points,
 *  grid:[nx,ny], scoreMin, device} or null (no handle / no usable masks /
 * cancelled). Sequential by construction (the exported decoder graph is
 * fixed batch-1); ~60-70 ms per grid point including accumulation.
 */
export async function semanticEdgeMapFromHandle(handle, {
  grid = EDGE_MAP_GRID, scoreMin = EDGE_MAP_SCORE_MIN, onProgress = null, cancelled = null,
} = {}) {
  if (!handle?.width || !handle?.height) return null;
  const { width, height } = handle;
  const nx = Math.max(1, Math.round(grid));
  const ny = Math.max(1, Math.round(nx * height / width));
  const total = nx * ny;
  const hSplit = new Uint32Array(width * height);
  const vSplit = new Uint32Array(width * height);
  let kept = 0, points = 0, done = 0;
  for (let gy = 0; gy < ny; gy++) {
    for (let gx = 0; gx < nx; gx++) {
      if (cancelled?.()) return null;
      const seg = await decodeSegmentation(handle, { cx: (gx + 0.5) / nx, cy: (gy + 0.5) / ny });
      done++;
      onProgress?.({ points: done, total });
      if (!seg) continue;
      points++;
      const acc = accumulateMaskBoundaries(seg.candidates, width, height, scoreMin);
      // seg.candidates are at handle res; offsets line up 1:1
      for (let i = 0; i < hSplit.length; i++) { hSplit[i] += acc.hSplit[i]; vSplit[i] += acc.vSplit[i]; }
      kept += acc.kept;
    }
  }
  if (!kept) return null;
  const edge = new Float32Array(width * height);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const i = y * width + x;
      let e = hSplit[i];
      if (x > 0 && hSplit[i - 1] > e) e = hSplit[i - 1];
      if (vSplit[i] > e) e = vSplit[i];
      if (y > 0 && vSplit[i - width] > e) e = vSplit[i - width];
      edge[i] = Math.min(1, e / kept);
    }
  }
  return { edge, width, height, kept, points, grid: [nx, ny], scoreMin, device: handle.device };
}

/** One-shot dense edge map for an RGBA image (prepare + grid decode). Any failure → null. */
export async function semanticEdgeMap(image, opts = {}) {
  const handle = await prepareSegmentation(image, { onProgress: opts.onProgress });
  if (!handle) return null;
  return semanticEdgeMapFromHandle(handle, opts);
}

/**
 * One-shot segment the object at a prompt point/box (frame fractions) in an
 * RGBA image: prepare + decode. Prefer prepareSegmentation/decodeSegmentation
 * when segmenting more than one prompt in the same image.
 * @param {{rgba: Uint8ClampedArray|Uint8Array, width: number, height: number}} image
 * @param {{cx: number, cy: number, box?: {x0,y0,x1,y1}}} prompt point (+optional box)
 * @param {{onProgress?: (event:any)=>void}} opts download-progress callback
 * @returns {Promise<object|null>} the chosen mask (see module header) or null
 */
export async function segmentSubject(image, prompt, { onProgress = null } = {}) {
  const handle = await prepareSegmentation(image, { onProgress });
  if (!handle) return null;
  return decodeSegmentation(handle, prompt);
}
