// Dense edge-map provider for the 'pyramid+edgePrior' aligner and the
// refinement pairwise weights: computes (and caches) the edge map of one
// frame from the frame's developed half-size image downscaled to ≤1024 px.
// The source is exclusive, chosen by opts.useDepth: SlimSAM boundary
// accumulation by default, or — when the depth-edge prior is checked —
// Depth Anything v3 depth-gradient edges ONLY (SlimSAM is not computed in
// that mode). Any failure (model download, runtime, degenerate output)
// yields null and callers fall back to the plain pyramid search; there is
// no silent cross-source fallback. Results are cached per frame identity
// (name + dimensions + crop origin); each source map is ~4 MB, caches capped.

import { developBayer } from './raw.js';
import { downsampleRGBA } from './viz.js';
import { prepareSegmentation, semanticEdgeMapFromHandle } from './segment.js';

const samCache = new Map();   // frameKey -> Promise<samEdge|null>
const depthCache = new Map(); // frameKey -> Promise<{edgeMap, depth}|null>
const CACHE_MAX = 4;

export function clearEdgeMapCache() { samCache.clear(); depthCache.clear(); }

function frameKeyFor(frame) {
  const crop = frame.cropOrigin ? `${frame.cropOrigin.x},${frame.cropOrigin.y}` : '';
  return `${frame.name}|${frame.width}x${frame.height}|${crop}`;
}

function cacheSet(cache, key, promise) {
  cache.set(key, promise);
  while (cache.size > CACHE_MAX) cache.delete(cache.keys().next().value);
}

async function developedImage(frame) {
  const dev = await developBayer(frame, { demosaic: 'half-size' });
  const segW = 1024;
  const segH = Math.max(1, Math.round(segW * dev.height / dev.width));
  const small = downsampleRGBA(dev.rgba, dev.width, dev.height, segW, segH);
  return { rgba: small.rgba, width: segW, height: segH };
}

async function samEdgeFor(frame, image, opts) {
  // A caller-supplied pre-encoded handle bypasses the cache (inspector path).
  if (opts.handle) {
    try {
      return await semanticEdgeMapFromHandle(opts.handle, {
        onProgress: (p) => opts.onProgress?.({ stage: 'edge-grid', ...p }),
        cancelled: opts.cancelled ?? null,
      });
    } catch (err) {
      console.warn('semantic edge map failed (falling back):', err?.stack ?? err);
      return null;
    }
  }
  const key = frameKeyFor(frame);
  if (!samCache.has(key)) {
    const promise = (async () => {
      try {
        const handle = await prepareSegmentation(image, { onProgress: opts.onProgress });
        if (!handle || opts.cancelled?.()) return null;
        return await semanticEdgeMapFromHandle(handle, {
          onProgress: (p) => opts.onProgress?.({ stage: 'edge-grid', ...p }),
          cancelled: opts.cancelled ?? null,
        });
      } catch (err) {
        console.warn('semantic edge map failed (falling back):', err?.stack ?? err);
        return null;
      }
    })();
    cacheSet(samCache, key, promise);
  }
  const result = await samCache.get(key);
  if (!result) samCache.delete(key); // failures/cancellations are not cached
  return result;
}

async function depthEdgeFor(frame, image, opts) {
  const key = frameKeyFor(frame);
  if (!depthCache.has(key)) {
    const promise = (async () => {
      try {
        const { estimateDepthEdgeMap } = await import('./depth.js');
        const r = await estimateDepthEdgeMap(image, {
          onProgress: opts.onProgress, cancelled: opts.cancelled ?? null,
        });
        return r ? { edgeMap: r.edgeMap, depth: r.depth } : null;
      } catch (err) {
        console.warn('depth edge map failed (falling back):', err?.stack ?? err);
        return null;
      }
    })();
    cacheSet(depthCache, key, promise);
  }
  const result = await depthCache.get(key);
  if (!result) depthCache.delete(key);
  return result;
}

/**
 * Dense edge map for a raw frame (developed + downscaled inside), from ONE
 * exclusive source: Depth Anything v3 when opts.useDepth, else SlimSAM.
 * opts: {useDepth=false, handle=null (pre-encoded SlimSAM handle, SlimSAM
 * mode only), onProgress({stage, ...}), cancelled()=>bool}
 * Returns {edge, width, height, samEdge?, depthEdge?, depth?, sources} | null.
 */
export async function edgeMapForFrame(frame, opts = {}) {
  try {
    if (opts.cancelled?.()) return null;
    const image = await developedImage(frame);
    let samEdge = null;
    let depthRes = null;
    if (opts.useDepth) {
      if (!opts.cancelled?.()) depthRes = await depthEdgeFor(frame, image, opts);
    } else {
      samEdge = await samEdgeFor(frame, image, opts);
    }
    const depthEdge = depthRes?.edgeMap ?? null;
    if (!samEdge && !depthEdge) return null;
    const base = depthEdge ?? samEdge; // mutually exclusive by construction
    return {
      ...base,
      samEdge: samEdge ?? undefined,
      depthEdge: depthEdge ?? undefined,
      depth: depthRes?.depth ?? undefined,
      sources: { sam: !!samEdge, depth: !!depthEdge },
    };
  } catch (err) {
    console.warn('edge map computation failed (falling back):', err?.stack ?? err);
    return null;
  }
}
