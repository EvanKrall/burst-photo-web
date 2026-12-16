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
    for (const ub of batch.uniforms) ub.destroy();
    for (const destroy of batch.deferred) destroy();
    if (this._batching) this._startBatch();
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
    try {
      const origDestroy = buf.destroy.bind(buf);
      let dead = false;
      buf.destroy = () => {
        if (dead) return;
        dead = true;
        this.liveBytes -= byteSize;
        this.liveBuffers -= 1;
        // While batching, commands referencing this buffer may be recorded
        // in the open batch but not yet submitted — defer the actual
        // destruction until that batch submits (see _flushBatch).
        if (this._batch) this._batch.deferred.push(origDestroy);
        else origDestroy();
      };
    } catch { /* non-extensible buffer object: accounting unavailable */ }
    return buf;
  }

  // Create a storage buffer initialized from a typed array (aligned copy).
  storageFromData(label, typedArray) {
    this._flushBatch(); // queue-order: prior batched work must precede this upload's readers
    const buf = this.makeBuffer(
      label,
      Math.max(16, aligned4(typedArray.byteLength)),
      GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC
    );
    this.device.queue.writeBuffer(buf, 0, typedArray.buffer, typedArray.byteOffset, aligned4(typedArray.byteLength));
    return buf;
  }

  zeros(label, byteSize) {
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
    const dst = this.makeBuffer(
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
        const ub = this.device.createBuffer({
          label: `uniform-${entryPoint}`, size: Math.max(16, buf.byteLength),
          usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        });
        this.device.queue.writeBuffer(ub, 0, buf);
        tempUniforms.push(ub);
        buf = ub;
      }
      return { binding: i, resource: { buffer: buf } };
    });
    const bindGroup = this.device.createBindGroup({ layout: this.pipeline(entryPoint).getBindGroupLayout(0), entries });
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
      for (const ub of tempUniforms) ub.destroy();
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
