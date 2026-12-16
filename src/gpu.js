// Thin WebGPU helpers: device init, buffer management, uniform packing, dispatch.

export async function initGPU() {
  if (!navigator.gpu) {
    throw new Error('WebGPU is not available in this browser. Try Chrome/Edge 113+, Safari 26, or Firefox (with WebGPU enabled).');
  }
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No suitable GPU adapter found.');
  // The frequency-domain merge works on float planes ~8× the image size (the FT plane of
  // a 24 MP burst is ~200 MB), beyond the 128 MiB default binding limit — request the
  // adapter's maximum buffer limits when they are larger.
  const requiredLimits = {};
  for (const key of ['maxStorageBufferBindingSize', 'maxBufferSize']) {
    const max = adapter.limits[key];
    if (max > 128 * 1024 * 1024) requiredLimits[key] = max;
  }
  const device = await adapter.requestDevice({ requiredLimits });
  // Surface device loss / validation errors in the console (mirrored into
  // the persisted on-screen log by main.js) — on iOS a lost device is often
  // the last warning before Safari kills the tab for GPU OOM.
  device.lost?.then((info) => {
    console.error(`[gpu] device lost: ${info.message} (reason: ${info.reason})`);
  });
  device.addEventListener?.('uncapturederror', (e) => {
    console.error(`[gpu] uncaptured error: ${e.error?.message ?? e.error}`);
  });
  return { adapter, device };
}

export class GPUContext {
  constructor(device) {
    this.device = device;
    this.module = null;
    this.pipelines = new Map(); // entryPoint -> GPUComputePipeline
    this.liveBytes = 0;         // accounted live buffer bytes (makeBuffer)
    this.liveBuffers = 0;
    this._batching = false;     // setBatching(): record dispatches into one encoder
    this._batch = null;         // {encoder, uniforms} while a batch is open
    // Buffer/bind-group pooling (setPooling, opt-in): destroyed buffers
    // return to a size-keyed free list for reuse instead of being freed,
    // and bind groups are cached by (kernel, buffer ids). Strip-inner
    // merges create ~430 buffers + ~900 bind groups per band; on iOS
    // Safari each create/destroy cycle retains driver-side resources
    // (accounted live memory returns to zero while process memory grows
    // until jetsam — observed mid-frequency-merge at band ~6-10).
    this._pooling = false;
    this._pool = new Map();          // byteSize -> GPUBuffer[]
    this._poolBytes = 0;
    this._uniformPool = new Map();   // byteSize -> GPUBuffer[] (dispatch temp uniforms)
    this._bindGroupCache = new Map();
    this._bufIds = new WeakMap();    // GPUBuffer -> stable numeric id (bind-group cache keys)
    this._bufRawDestroy = new WeakMap();
    this._bufRevive = new WeakMap();
    this._nextBufId = 1;
  }

  /**
   * Batched dispatch mode (opt-in, used by strip-inner pipelines on
   * memory-constrained devices): dispatches record into a shared command
   * encoder and submit only at flush points (readbacks, buffer uploads/
   * copies, explicit flushBatch(), or setBatching(false)) instead of one
   * submit per kernel. iOS Safari/Metal retains driver-side resources per
   * submitted command buffer; tens of thousands of per-kernel submits in
   * a strip-bounded merge grew process memory until jetsam even with
   * accounted live buffers back at zero between bands. Queue ordering is
   * unchanged: flushes submit in program order before any dependent
   * queue operation (copyBuffer/readBack/storageFromData auto-flush).
   * Callers that drain via device.queue.onSubmittedWorkDone() must
   * flushBatch() first so the await actually covers the batched work.
   */
  setBatching(on) {
    this._batching = !!on;
    if (this._batching) {
      if (!this._batch) this._startBatch();
    } else {
      this._flushBatch();
    }
  }

  flushBatch() {
    this._flushBatch();
  }

  _startBatch() {
    this._batch = { encoder: this.device.createCommandEncoder(), uniforms: [], deferred: [] };
  }

  _flushBatch() {
    if (!this._batch) return;
    const batch = this._batch;
    this._batch = null;
    this.device.queue.submit([batch.encoder.finish()]);
    // Destroying after submit is legal: enqueued work keeps the memory alive.
    for (const ub of batch.uniforms) this._releaseUniform(ub);
    for (const destroy of batch.deferred) destroy();
    if (this._batching) this._startBatch();
  }

  /**
   * Buffer/bind-group pooling (opt-in; see constructor note). While on,
   * destroyed makeBuffer buffers return to a size-keyed pool (bounded:
   * ≤8 per size, ≤192 MB total, ≤64 MB per buffer) for reuse by
   * zeros/storageFromData/copyBuffer, temp uniform buffers recycle,
   * and dispatch bind groups cache by (entryPoint, buffer ids) — hits
   * recur across frames/iterations when the same pooled buffers flow
   * through the same kernel. Turning it off drops the bind-group cache
   * and truly destroys every pooled buffer.
   */
  setPooling(on) {
    on = !!on;
    if (on === this._pooling) return;
    this._pooling = on;
    if (!on) {
      this._bindGroupCache.clear();
      for (const bufs of this._pool.values()) for (const b of bufs) this._bufRawDestroy.get(b)?.();
      this._pool.clear();
      this._poolBytes = 0;
      for (const bufs of this._uniformPool.values()) for (const b of bufs) b.destroy();
      this._uniformPool.clear();
    }
  }

  _acquirePooled(byteSize) {
    const list = this._pool.get(byteSize);
    if (!list?.length) return null;
    const buf = list.pop();
    this._poolBytes -= byteSize;
    this._bufRevive.get(buf)?.();
    this.liveBytes += byteSize;
    this.liveBuffers += 1;
    return buf;
  }

  _releaseUniform(ub) {
    if (this._pooling) {
      let list = this._uniformPool.get(ub.size);
      if (!list) { list = []; this._uniformPool.set(ub.size, list); }
      if (list.length < 16) { list.push(ub); return; }
    }
    ub.destroy();
  }

  _clearBuffer(buf, byteSize) {
    const n = byteSize / 4;
    const gx = Math.min(65535, Math.ceil(n / 256));
    const gy = Math.ceil(Math.ceil(n / 256) / 65535);
    this.dispatch('clear_buffer',
      [{ buffer: buf }, { buffer: packUniforms(['u32', 'u32', 'u32', 'u32'], [n, gx * 256, 0, 0]) }],
      [gx, gy, 1]);
  }

  /** Approximate live GPU buffer memory allocated through makeBuffer. */
  liveMemory() {
    return `${(this.liveBytes / 1048576).toFixed(0)} MB in ${this.liveBuffers} buffers`;
  }

  setShaderModule(wgslSource) {
    this.module = this.device.createShaderModule({ code: wgslSource });
    // Surface compilation info early (async compilation warnings/errors).
    if (this.module.getCompilationInfo) {
      this.module.getCompilationInfo().then((info) => {
        for (const msg of info.messages) {
          if (msg.type === 'error') console.error(`WGSL error @${msg.lineNum}:${msg.linePos}: ${msg.message}`);
          else console.warn(`WGSL ${msg.type} @${msg.lineNum}:${msg.linePos}: ${msg.message}`);
        }
      });
    }
  }

  pipeline(entryPoint) {
    if (!this.pipelines.has(entryPoint)) {
      const p = this.device.createComputePipeline({
        layout: 'auto',
        compute: { module: this.module, entryPoint },
      });
      this.pipelines.set(entryPoint, p);
    }
    return this.pipelines.get(entryPoint);
  }

  makeBuffer(label, byteSize, usage) {
    const buf = this.device.createBuffer({ label, size: byteSize, usage });
    this.liveBytes += byteSize;
    this.liveBuffers += 1;
    this._bufIds.set(buf, this._nextBufId++);
    try {
      const origDestroy = buf.destroy.bind(buf);
      this._bufRawDestroy.set(buf, origDestroy);
      let dead = false;
      this._bufRevive.set(buf, () => { dead = false; });
      buf.destroy = () => {
        if (dead) return;
        dead = true;
        this.liveBytes -= byteSize;
        this.liveBuffers -= 1;
        // While batching, commands referencing this buffer may be recorded
        // in the open batch but not yet submitted — defer the release
        // until that batch submits (see _flushBatch). While pooling, the
        // release returns the buffer to the pool for reuse instead of
        // freeing it; a pooled buffer must never be reused before its
        // last recorded work submits, which the deferral guarantees.
        const release = () => {
          if (this._pooling && byteSize <= 64 * 1024 * 1024 && this._poolBytes + byteSize <= 192 * 1024 * 1024) {
            let list = this._pool.get(byteSize);
            if (!list) { list = []; this._pool.set(byteSize, list); }
            if (list.length < 8) { list.push(buf); this._poolBytes += byteSize; return; }
          }
          // Truly freeing a buffer invalidates cached bind groups that
          // reference it — drop the cache rather than risk a stale hit.
          if (this._bindGroupCache.size) this._bindGroupCache.clear();
          origDestroy();
        };
        if (this._batch) this._batch.deferred.push(release);
        else release();
      };
    } catch { /* non-extensible buffer object: accounting unavailable */ }
    return buf;
  }

  // Create a storage buffer initialized from a typed array (aligned copy).
  storageFromData(label, typedArray) {
    this._flushBatch(); // queue-order: prior batched work must precede this upload's readers
    const size = Math.max(16, aligned4(typedArray.byteLength));
    // A pooled buffer of this size is fully overwritten by the upload below.
    const buf = (this._pooling ? this._acquirePooled(size) : null) ?? this.makeBuffer(
      label,
      size,
      GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC
    );
    this.device.queue.writeBuffer(buf, 0, typedArray.buffer, typedArray.byteOffset, aligned4(typedArray.byteLength));
    return buf;
  }

  zeros(label, byteSize) {
    this._flushBatch(); // deferred releases must land in the pool before acquiring
    const pooled = this._pooling ? this._acquirePooled(byteSize) : null;
    if (pooled) {
      this._clearBuffer(pooled, byteSize); // recycled buffers need re-zeroing
      return pooled;
    }
    const buf = this.makeBuffer(
      label,
      byteSize,
      GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC
    );
    // WebGPU zero-initializes buffers created without mappedAtCreation, so
    // the host-side zero upload this used to do (writeBuffer of a zeroed
    // array) was pure bandwidth — at K=20 it cost ~250 MB of copies per
    // solve tile (every LR-sized scratch buffer is re-created per tile).
    // The driver's own zero-init is cheaper; semantics are identical.
    return buf;
  }

  // GPU-side buffer copy (byteSize must be a multiple of 4) — e.g. seeding the merged
  // frequency-domain accumulator with the reference spectrum.
  copyBuffer(label, src, byteSize) {
    this._flushBatch(); // the copy reads src: batched producers must land first
    // A pooled destination is fully overwritten by the copy below.
    const dst = (this._pooling ? this._acquirePooled(byteSize) : null) ?? this.makeBuffer(
      label,
      byteSize,
      GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC
    );
    const encoder = this.device.createCommandEncoder({ label: `copy:${label}` });
    encoder.copyBufferToBuffer(src, 0, dst, 0, byteSize);
    this.device.queue.submit([encoder.finish()]);
    return dst;
  }

  /**
   * Dispatch a compute kernel.
   * @param {string} entryPoint kernel name
   * @param {Array<{buffer: GPUBuffer|ArrayBuffer}>} resources in shader binding order;
   *        plain ArrayBuffers are uploaded to transient uniform buffers automatically
   * @param {[number, number, number]} groups workgroup count
   */
  dispatch(entryPoint, resources, groups) {
    if (this._batching && !this._batch) this._startBatch();
    const tempUniforms = [];
    const entries = resources.map((r, i) => {
      let buf = r.buffer;
      if (buf instanceof ArrayBuffer) {
        const size = Math.max(16, buf.byteLength);
        let ub = null;
        if (this._pooling) {
          const list = this._uniformPool.get(size);
          if (list?.length) ub = list.pop();
        }
        if (!ub) {
          ub = this.device.createBuffer({
            label: `uniform-${entryPoint}`, size,
            usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
          });
          if (this._pooling && !this._bufIds.has(ub)) this._bufIds.set(ub, this._nextBufId++);
        }
        this.device.queue.writeBuffer(ub, 0, buf);
        tempUniforms.push(ub);
        buf = ub;
      }
      return { binding: i, resource: { buffer: buf } };
    });
    // Bind-group cache (pooling only): pooled buffers recur across frames/
    // iterations, so (kernel, buffer ids) combos repeat and hit. A cached
    // group is dropped whenever a referenced buffer is truly freed (pool
    // trim / setPooling(false) clear the cache — see makeBuffer release).
    let bindGroup = null;
    let cacheKey = null;
    if (this._pooling) {
      cacheKey = entryPoint + '|' + entries.map((e) => this._bufIds.get(e.resource.buffer) ?? 0).join(',');
      bindGroup = this._bindGroupCache.get(cacheKey) ?? null;
    }
    if (!bindGroup) {
      bindGroup = this.device.createBindGroup({ layout: this.pipeline(entryPoint).getBindGroupLayout(0), entries });
      if (cacheKey) {
        if (this._bindGroupCache.size > 1024) this._bindGroupCache.clear();
        this._bindGroupCache.set(cacheKey, bindGroup);
      }
    }
    const batched = !!this._batch;
    const encoder = batched ? this._batch.encoder : this.device.createCommandEncoder({ label: `dispatch:${entryPoint}` });
    const pass = encoder.beginComputePass({ label: entryPoint });
    pass.setPipeline(this.pipeline(entryPoint));
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(groups[0], groups[1] || 1, groups[2] || 1);
    pass.end();
    if (batched) {
      // Uniform buffers stay alive until the batch submits (see _flushBatch).
      this._batch.uniforms.push(...tempUniforms);
    } else {
      this.device.queue.submit([encoder.finish()]);
      // Destroying after submit is legal: enqueued work keeps the memory alive.
      for (const ub of tempUniforms) this._releaseUniform(ub);
    }
  }

  // Copy a storage buffer's contents to a freshly mapped staging buffer.
  async readBack(buffer, byteSize) {
    this._flushBatch(); // the copy must land after all batched producers
    const staging = this.device.createBuffer({
      label: 'staging-readback',
      size: Math.max(16, aligned4(byteSize)),
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const encoder = this.device.createCommandEncoder();
    encoder.copyBufferToBuffer(buffer, 0, staging, 0, aligned4(byteSize));
    this.device.queue.submit([encoder.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const copy = staging.getMappedRange().slice(0);
    staging.unmap();
    staging.destroy();
    return copy;
  }

  /**
   * Read back only a rect of a row-major buffer (per-row strip copies):
   * {srcW, srcX, srcY, w, h, elemBytes} in texels. Returns the packed rect
   * bytes (row-major, no padding).
   */
  async readBackRect(buffer, { srcW, srcX, srcY, w, h, elemBytes = 4 }) {
    this._flushBatch();
    const rowBytes = w * elemBytes;
    const staging = this.device.createBuffer({
      label: 'staging-readback-rect',
      size: Math.max(16, aligned4(rowBytes * h)),
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const encoder = this.device.createCommandEncoder();
    for (let y = 0; y < h; y++) {
      encoder.copyBufferToBuffer(buffer, ((srcY + y) * srcW + srcX) * elemBytes, staging, y * rowBytes, rowBytes);
    }
    this.device.queue.submit([encoder.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const copy = staging.getMappedRange().slice(0, rowBytes * h);
    staging.unmap();
    staging.destroy();
    return copy;
  }
}

export function aligned4(n) {
  return Math.ceil(n / 4) * 4;
}

// Pack scalars into an ArrayBuffer matching a WGSL uniform struct of scalars only.
// Order of entries must match the WGSL struct field order. Uniform structs
// containing arrays (the CFA/black tables) declare them array<vec4<...>, 9>
// (16-byte uniform stride — Safari/Metal enforces it); callers include the
// pad scalars that align such a table to a 16-byte offset as extra entries.
export function packUniforms(types, values) {
  let size = 0;
  const offsets = [];
  for (const t of types) {
    offsets.push(size);
    size += 4;
  }
  const buf = new ArrayBuffer(Math.max(16, size));
  const dv = new DataView(buf);
  for (let i = 0; i < values.length; i++) {
    const t = types[i];
    if (t === 'f32') dv.setFloat32(offsets[i], values[i], true);
    else if (t === 'i32') dv.setInt32(offsets[i], values[i], true);
    else if (t === 'u32') dv.setUint32(offsets[i], values[i], true);
    else throw new Error(`unknown uniform type ${t}`);
  }
  return buf;
}
