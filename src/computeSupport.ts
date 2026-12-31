/** A cache belongs to one device and one session/layout contract. */
export function createSyncPipelineCache(device: GPUDevice) {
  const pipelines = new Map<string, GPUComputePipeline>();
  return {
    get(code: string, label?: string): GPUComputePipeline {
      let pipeline = pipelines.get(code);
      if (!pipeline) {
        const module = device.createShaderModule({ code, label });
        pipeline = device.createComputePipeline({
          label,
          layout: 'auto',
          compute: { module, entryPoint: 'main' },
        });
        pipelines.set(code, pipeline);
      }
      return pipeline;
    },
    clear() {
      pipelines.clear();
    },
  };
}

/** Cache a pending compilation as well as successful pipelines. Retry failures. */
export function createAsyncPipelineCache(device: GPUDevice) {
  const pipelines = new Map<string, Promise<GPUComputePipeline>>();
  return {
    get(code: string): Promise<GPUComputePipeline> {
      let pending = pipelines.get(code);
      if (!pending) {
        pending = device.createComputePipelineAsync({
          layout: 'auto',
          compute: { module: device.createShaderModule({ code }), entryPoint: 'main' },
        });
        pipelines.set(code, pending);
        void pending.catch(() => {
          if (pipelines.get(code) === pending) pipelines.delete(code);
        });
      }
      return pending;
    },
    clear() {
      pipelines.clear();
    },
  };
}

/** Session-owned allocations only; never destroy a caller-owned GPU device. */
export class OwnedBuffers<B extends { readonly size: number; destroy(): void }> {
  private readonly live = new Set<B>();
  add(buffer: B): B {
    this.live.add(buffer);
    return buffer;
  }
  has(buffer: B): boolean {
    return this.live.has(buffer);
  }
  release(buffer: B): void {
    if (this.live.delete(buffer)) buffer.destroy();
  }
  get bytes(): number {
    let total = 0;
    for (const buffer of this.live) total += buffer.size;
    return total;
  }
  get largestBytes(): number {
    let largest = 0;
    for (const buffer of this.live) largest = Math.max(largest, buffer.size);
    return largest;
  }
  clear(): void {
    for (const buffer of this.live) buffer.destroy();
    this.live.clear();
  }
}

/** Timestamp-query ticks are nanoseconds; subtract as integers before converting. */
export function timestampMilliseconds(ticks: BigUint64Array, begin: number, end: number): number {
  return Number(ticks[end] - ticks[begin]) / 1e6;
}

/** Read a completed GPU copy without retaining a mapped view or reallocating staging. */
export async function readMappedBufferCopy(
  buffer: GPUBuffer,
  range?: { offset: number; size: number },
): Promise<ArrayBuffer> {
  if (range) await buffer.mapAsync(GPUMapMode.READ, range.offset, range.size);
  else await buffer.mapAsync(GPUMapMode.READ);
  try {
    return (
      range ? buffer.getMappedRange(range.offset, range.size) : buffer.getMappedRange()
    ).slice(0);
  } finally {
    buffer.unmap();
  }
}
