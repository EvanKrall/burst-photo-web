// Subject segmentation with SlimSAM-77 (SAM architecture, ~77M params) running
// entirely in-browser via transformers.js + ONNX Runtime (WebGPU when available,
// WASM otherwise), following Xenova's segment-anything-webgpu demo. The model
// (Xenova/slimsam-77-uniform, Apache-2.0) is fetched lazily from the Hugging Face
// hub on first use — quantized encoder+decoder ≈ 14 MB, cached by transformers.js
// in Cache Storage — and nothing is downloaded in the default no-AF flow.
//
// segmentSubject() takes a downscaled developed image plus an AF point/box prompt
// (frame fractions) and returns the best-scoring mask for the object containing
// the point: { mask: Uint8Array, width, height, score, coverage, bbox, device }.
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
  env.allowLocalModels = false; // weights come from the HF hub, never the app origin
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

/**
 * Segment the object at a prompt point/box (frame fractions) in an RGBA image.
 * @param {{rgba: Uint8ClampedArray|Uint8Array, width: number, height: number}} image
 *   developed RGB (sRGB is fine — SAM preprocessing normalizes from 0-255)
 * @param {{cx: number, cy: number, box?: {x0,y0,x1,y1}}} prompt point (+optional box)
 * @param {{onProgress?: (event:any)=>void}} opts download-progress callback
 * @returns {Promise<{mask: Uint8Array, width, height, score, coverage, bbox, device}|null>}
 */
export async function segmentSubject(image, prompt, { onProgress = null } = {}) {
  const { rgba, width, height } = image;
  const { cx, cy, box = null } = prompt ?? {};
  if (!rgba || !width || !height || !(cx >= 0 && cx <= 1) || !(cy >= 0 && cy <= 1)) return null;
  try {
    if (!modelPromise) {
      modelPromise = loadModel(onProgress).catch((err) => { modelPromise = null; throw err; });
    }
    const { model, processor, device } = await modelPromise;
    const { RawImage, Tensor } = await loadLib();

    // transformers.js RawImage input via canvas blob (the demo's upload path)
    const canvas = new OffscreenCanvas(width, height);
    const ctx = canvas.getContext('2d');
    ctx.putImageData(new ImageData(new Uint8ClampedArray(rgba), width, height), 0, 0);
    const blob = await canvas.convertToBlob({ type: 'image/png' });
    const raw = await RawImage.fromBlob(blob);

    const processed = await processor(raw);
    const embeddings = await model.get_image_embeddings(processed);
    const reshaped = processed.reshaped_input_sizes[0]; // [height, width] at 1024px space
    const toResized = (fx, fy) => [fx * reshaped[1], fy * reshaped[0]];

    const [px, py] = toResized(cx, cy);
    const inputs = {
      ...embeddings,
      input_points: new Tensor('float32', new Float32Array([px, py]), [1, 1, 1, 2]),
      input_labels: new Tensor('int64', [1n], [1, 1, 1]),
    };
    if (box) {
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
      out.pred_masks, processed.original_sizes, processed.reshaped_input_sizes);
    // post_process_masks returns one binarized (0/1) bool Tensor per batch item,
    // dims [nMasks, H, W], planes contiguous — take item 0 (defensively unwrap
    // a possible leading batch dim if the shape ever differs).
    const mt = Array.isArray(masksOut) ? masksOut[0] : masksOut;
    const scores = out.iou_scores?.data ? Float32Array.from(out.iou_scores.data) : null;
    const dims = mt?.dims ?? [];
    const [nMasks, mh, mw] = dims.length === 4 ? [dims[1], dims[2], dims[3]] : [dims[0], dims[1], dims[2]];
    if (!mw || !mh || !nMasks || mt.data.length < nMasks * mw * mh) return null;

    let best = 0;
    if (scores) for (let i = 1; i < Math.min(scores.length, nMasks); i++) if (scores[i] > scores[best]) best = i;
    const mask = new Uint8Array(mw * mh);
    const src = mt.data;
    const plane = best * mw * mh;
    let covered = 0, minX = mw, minY = mh, maxX = -1, maxY = -1;
    for (let i = 0; i < mw * mh; i++) {
      if (src[plane + i] > 0) {
        mask[i] = 1;
        covered++;
        const x = i % mw, y = (i / mw) | 0;
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
    if (!covered) return null;
    return {
      mask, width: mw, height: mh,
      score: scores ? scores[best] : null,
      coverage: covered / (mw * mh),
      bbox: { x0: minX / mw, y0: minY / mh, x1: (maxX + 1) / mw, y1: (maxY + 1) / mh },
      device,
    };
  } catch (err) {
    console.warn('subject segmentation failed (falling back to AF box):', err?.stack ?? err);
    return null;
  }
}
