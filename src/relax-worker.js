// Worker entry for the parallel segment-refinement relaxation: runs one
// relaxRegion pass per message and streams sweep progress back. The module
// graph is pure JS (segment_prior.js has no imports/DOM), so it loads as a
// module worker in both the dev layout and dist/.
import { relaxRegion } from './segment_prior.js';

self.onmessage = async (e) => {
  const { id, opts } = e.data;
  try {
    const result = await relaxRegion({
      ...opts,
      onSweep: (sweep, changed) => self.postMessage({ id, type: 'progress', sweep, changed }),
    });
    self.postMessage({ id, type: 'done', result }, [result.flows.buffer]);
  } catch (err) {
    self.postMessage({ id, type: 'error', message: String(err?.stack ?? err) });
  }
};
