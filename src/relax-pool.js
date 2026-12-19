// Small pool of web workers running segment-refinement relaxation passes
// (src/relax-worker.js) so all-frames refinement can relax several frames
// concurrently while the main thread does GPU surface scoring. Jobs are
// FIFO; a worker that dies rejects its in-flight jobs (callers fall back
// to the local relaxRegion) and is replaced lazily on the next run() when
// the pool still has capacity — actually simpler: dead workers are dropped
// and the pool shrinks; dispose() ends everything.

export class RelaxPool {
  constructor(maxWorkers = null) {
    this._workers = new Set();
    this._idle = [];
    this._queue = [];
    this._pending = new Map(); // id -> {worker, resolve, reject, onProgress}
    this._nextId = 1;
    this._disposed = false;
    const n = maxWorkers
      ?? Math.max(1, Math.min(4, ((globalThis.navigator?.hardwareConcurrency) || 4) - 1));
    for (let i = 0; i < n; i++) {
      try {
        const w = new Worker(new URL('./relax-worker.js', import.meta.url), { type: 'module' });
        w.onmessage = (e) => this._onMessage(e);
        w.onerror = (e) => this._onWorkerError(w, e);
        this._workers.add(w);
        this._idle.push(w);
      } catch {
        break; // workers unavailable (very old browser / blocked): callers fall back
      }
    }
  }

  get available() {
    return this._workers.size > 0;
  }

  /** Run one relaxation pass. opts is a relaxRegion options object (typed
   *  arrays are structured-cloned to the worker; the caller's copies stay
   *  intact for the data-cost guard). onProgress(sweep, changed) relays
   *  the worker's sweep updates. Rejects on worker failure. */
  run(opts, { onProgress = null } = {}) {
    if (this._disposed || !this.available) {
      return Promise.reject(new Error('relax pool unavailable'));
    }
    return new Promise((resolve, reject) => {
      const job = { opts, onProgress, resolve, reject };
      const w = this._idle.pop();
      if (w) this._dispatch(w, job);
      else this._queue.push(job);
    });
  }

  _dispatch(worker, job) {
    const id = this._nextId++;
    this._pending.set(id, { ...job, worker });
    try {
      worker.postMessage({ id, opts: job.opts });
    } catch (err) {
      this._pending.delete(id);
      job.reject(err);
      this._release(worker);
    }
  }

  _release(worker) {
    if (this._disposed) return;
    const next = this._queue.shift();
    if (next) this._dispatch(worker, next);
    else this._idle.push(worker);
  }

  _onMessage(e) {
    const { id, type } = e.data;
    const pending = this._pending.get(id);
    if (!pending) return;
    if (type === 'progress') {
      pending.onProgress?.(e.data.sweep, e.data.changed);
      return;
    }
    this._pending.delete(id);
    if (type === 'done') pending.resolve(e.data.result);
    else pending.reject(new Error(e.data.message || 'relax worker failed'));
    this._release(pending.worker);
  }

  _onWorkerError(worker, e) {
    this._workers.delete(worker);
    this._idle = this._idle.filter((w) => w !== worker);
    try { worker.terminate(); } catch { /* already gone */ }
    for (const [id, pending] of [...this._pending]) {
      if (pending.worker === worker) {
        this._pending.delete(id);
        pending.reject(new Error(e?.message || 'relax worker crashed'));
      }
    }
    // queued jobs stay queued for the remaining workers; if none remain,
    // run() starts rejecting (available goes false) and callers fall back.
    while (this._queue.length && this._idle.length) {
      this._dispatch(this._idle.pop(), this._queue.shift());
    }
    if (!this.available) {
      for (const job of this._queue.splice(0)) job.reject(new Error('relax pool unavailable'));
    }
  }

  dispose() {
    this._disposed = true;
    for (const w of this._workers) {
      try { w.terminate(); } catch { /* ignore */ }
    }
    this._workers.clear();
    this._idle = [];
    for (const pending of this._pending.values()) pending.reject(new Error('relax pool disposed'));
    this._pending.clear();
    for (const job of this._queue.splice(0)) job.reject(new Error('relax pool disposed'));
  }
}
