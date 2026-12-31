import { createAsyncPipelineCache, OwnedBuffers, readMappedBufferCopy } from './computeSupport';
/** An independent compute context borrowing, never destroying, its caller's GPUDevice. */
export class ComputeContext {
  private readonly buffers = new OwnedBuffers<GPUBuffer>();
  private readonly pipelines: ReturnType<typeof createAsyncPipelineCache>;
  private disposed = false;

  constructor(readonly device: GPUDevice) {
    this.pipelines = createAsyncPipelineCache(device);
    // Do not retain a disposed context for the entire lifetime of a shared device.
    const context = new WeakRef(this);
    void device.lost.then(() => context.deref()?.dispose());
  }

  assertActive(): void {
    if (this.disposed) throw new Error('Compute context is disposed or device was lost.');
  }

  allocate(bytes: number, usage: GPUBufferUsageFlags): GPUBuffer {
    this.assertActive();
    if (
      !Number.isSafeInteger(bytes) ||
      bytes <= 0 ||
      bytes % 4 !== 0 ||
      bytes > this.device.limits.maxBufferSize ||
      ((usage & GPUBufferUsage.STORAGE) !== 0 &&
        bytes > this.device.limits.maxStorageBufferBindingSize)
    ) {
      throw new Error('Invalid compute buffer size.');
    }
    const buffer = this.device.createBuffer({ size: bytes, usage });
    this.buffers.add(buffer);
    return buffer;
  }

  upload(data: ArrayBuffer): GPUBuffer {
    const buffer = this.allocate(data.byteLength, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
    try {
      this.device.queue.writeBuffer(buffer, 0, data);
      return buffer;
    } catch (error) {
      this.release(buffer);
      throw error;
    }
  }

  /** Logical bytes of live context-owned GPU buffers, not driver peak memory. */
  get allocatedBytes(): number {
    return this.buffers.bytes;
  }

  owns(buffer: GPUBuffer): boolean {
    return !this.disposed && this.buffers.has(buffer);
  }

  release(buffer: GPUBuffer): void {
    this.buffers.release(buffer);
  }

  async pipeline(code: string): Promise<GPUComputePipeline> {
    this.assertActive();
    const pipeline = await this.pipelines.get(code);
    this.assertActive();
    return pipeline;
  }

  async read(buffer: GPUBuffer): Promise<ArrayBuffer> {
    this.assertActive();
    if (!this.owns(buffer) || !(buffer.usage & GPUBufferUsage.COPY_SRC)) {
      throw new Error('Expected owned, readable GPU buffer.');
    }
    const staging = this.allocate(buffer.size, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ);
    try {
      const encoder = this.device.createCommandEncoder();
      encoder.copyBufferToBuffer(buffer, 0, staging, 0, buffer.size);
      this.device.queue.submit([encoder.finish()]);
      return await readMappedBufferCopy(staging);
    } finally {
      if (staging.mapState === 'mapped') staging.unmap();
      this.release(staging);
    }
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.buffers.clear();
    this.pipelines.clear();
  }
}
