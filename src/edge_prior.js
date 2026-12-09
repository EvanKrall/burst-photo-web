// Dense edge-map provider for the 'pyramid+edgePrior' aligner and the
// refinement pairwise weights: computes (and caches) the combined semantic
// edge map of one frame — SlimSAM boundary accumulation, optionally fused
// with Depth Anything v3 depth-gradient edges — from the frame's developed
// half-size image downscaled to ≤1024 px. Any failure (model download,
// runtime, degenerate output) yields null and callers fall back to the
// plain pyramid search. Results are cached per frame identity (name +
// dimensions + crop origin + source flags); the map itself is ~4 MB.

import { developBayer } from './raw.js';
import { downsampleRGBA } from './viz.js';
import { prepareSegmentation, semanticEdgeMapFromHandle } from './segment.js';
import { combineEdgeMaps } from './segment_prior.js';

const cache = new Map(); // key -> Promise<edgeMap|null>
const CACHE_MAX = 4;

export function clearEdgeMapCache() { cache.clear(); }

function cacheKeyFor(frame, useDepth) {
  const crop = frame.cropOrigin ? `${frame.cropOrigin.x},${frame.cropOrigin.y}` : '';
  return `${frame.name}|${frame.width}x${frame.height}|${crop}|${useDepth ? 'sd' : 's'}`;
}

/**
 * Combined dense edge map for a raw frame (developed + downscaled inside).
 * opts: {useDepth=false, depthGain=0.85, handle=null (pre-encoded SlimSAM
 * handle to reuse), onProgress({stage, ...}), cancelled()=>bool}
 * Returns {edge, width, height, samEdge?, depthEdge?, depth?, sources} | null.
 */
export async function edgeMapForFrame(frame, opts = {}) {
  const { useDepth = false } = opts;
  const key = cacheKeyFor(frame, useDepth);
  if (cache.has(key)) return cache.get(key);
  const promise = (async () => {
    try {
      const dev = await developBayer(frame, { demosaic: 'half-size' });
      const segW = 1024;
      const segH = Math.max(1, Math.round(segW * dev.height / dev.width));
      const small = downsampleRGBA(dev.rgba, dev.width, dev.height, segW, segH);
      const image = { rgba: small.rgba, width: segW, height: segH };

      let samEdge = null;
      try {
        const handle = opts.handle ?? await prepareSegmentation(image, { onProgress: opts.onProgress });
        if (handle && !opts.cancelled?.()) {
          samEdge = await semanticEdgeMapFromHandle(handle, {
            onProgress: (p) => opts.onProgress?.({ stage: 'edge-grid', ...p }),
            cancelled: opts.cancelled ?? null,
          });
        }
      } catch (err) {
        console.warn('semantic edge map failed (falling back):', err?.stack ?? err);
      }

      let depthEdge = null;
      let depth = null;
      if (useDepth && !opts.cancelled?.()) {
        try {
          const { estimateDepthEdgeMap } = await import('./depth.js');
          const r = await estimateDepthEdgeMap(image, {
            onProgress: opts.onProgress, cancelled: opts.cancelled ?? null,
          });
          depthEdge = r?.edgeMap ?? null;
          depth = r?.depth ?? null;
        } catch (err) {
          console.warn('depth edge map failed (falling back):', err?.stack ?? err);
        }
      }

      if (!samEdge && !depthEdge) return null;
      const edge = combineEdgeMaps(samEdge, depthEdge, { gainB: opts.depthGain ?? 0.85 });
      return {
        ...edge,
        samEdge: samEdge ?? undefined,
        depthEdge: depthEdge ?? undefined,
        depth: depth ?? undefined,
        sources: { sam: !!samEdge, depth: !!depthEdge },
      };
    } catch (err) {
      console.warn('edge map computation failed (falling back):', err?.stack ?? err);
      return null;
    }
  })();
  cache.set(key, promise);
  while (cache.size > CACHE_MAX) cache.delete(cache.keys().next().value);
  const result = await promise;
  if (!result) cache.delete(key); // failures/cancellations are not cached
  return result;
}
