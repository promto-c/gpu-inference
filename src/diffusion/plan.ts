import type { TensorBytes } from './tensors';
import { ComputeContext } from '../device';
import type { BoundOperation } from '../fixedOperation';
import { supportsSubgroupMatrix } from '../subgroupMatrix';
import { gemm, pointwise } from './kernels';

export type Region = GPUBuffer | GPUBufferBinding;
export type Commands = BoundOperation[];
/** Completed denoising work. Matrix execution reports whole steps; portable execution may report layers. */
export type DenoisingProgress = (
  step: number,
  layer: number,
  steps: number,
  layers: number,
) => void;
export function region(buffer: GPUBuffer, offset: number, size: number): GPUBufferBinding {
  if (offset % 256 || offset < 0 || size <= 0 || offset + size > buffer.size)
    throw new Error('Invalid buffer view');
  return { buffer, offset, size };
}

/** Pre-bind the static graph. All activations are owned by this context,
 * while the caller owns the device. */
export class KernelPlan extends ComputeContext {
  readonly subgroup: boolean;
  private readonly pending = new Map<Commands, Promise<void>[]>();
  constructor(device: GPUDevice) {
    super(device);
    this.subgroup = supportsSubgroupMatrix(device.features, device.adapterInfo, {
      requireSubgroups: false,
    });
  }
  buffer(elements: number, bytes = 4) {
    return this.allocate(
      elements * bytes,
      GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    );
  }
  // Inference commands can compile while later weights are being read.
  // For one-off setup passes a plain array makes bind wait for compilation,
  // allowing immediate submission and release of staging buffers.
  deferredCommands(): Commands {
    const ops: Commands = [];
    this.pending.set(ops, []);
    return ops;
  }
  async finishBindings() {
    await Promise.all([...this.pending.values()].flat());
    this.assertActive();
    this.pending.clear();
  }
  override dispose() {
    this.pending.clear();
    super.dispose();
  }
  async bind(ops: Commands, code: string, buffers: Region[], x: number, y = 1, z = 1) {
    const pending = this.pending.get(ops);
    const operation = this.operation(code, buffers, x, y, z);
    if (!pending) {
      ops.push(await operation);
      return;
    }
    const index = ops.length++;
    const binding = operation.then((op) => {
      ops[index] = op;
    });
    // Observe failures immediately even if a file read aborts preparation
    // before finishBindings can propagate the original error.
    void binding.catch(() => {});
    pending.push(binding);
  }
  private async operation(
    code: string,
    buffers: Region[],
    x: number,
    y: number,
    z: number,
  ): Promise<BoundOperation> {
    const pipeline = await this.pipeline(code);
    const group = this.device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: buffers.map((item, binding) => ({
        binding,
        resource: 'buffer' in item ? item : { buffer: item },
      })),
    });
    return (pass) => {
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, group);
      pass.dispatchWorkgroups(x, y, z);
    };
  }
  point(ops: Commands, types: string[], count: number, body: string, buffers: Region[]) {
    return this.bind(
      ops,
      pointwise(types, count, body),
      buffers,
      Math.min(65535, Math.ceil(count / 128)),
    );
  }
  product(
    ops: Commands,
    m: number,
    n: number,
    k: number,
    a: Region,
    b: Region,
    y: Region,
    batch = 1,
    headsPerKv = 1,
    portablePacked = false,
  ) {
    const shader = gemm(m, n, k, this.subgroup, batch === 1, headsPerKv, portablePacked);
    return this.bind(ops, shader.code, [a, b, y], shader.x, shader.y, batch);
  }
  submit(ops: Commands, completed?: () => void) {
    this.assertActive();
    if (this.pending.has(ops)) throw new Error('Commands are still compiling');
    const encoder = this.device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    for (const op of ops) op(pass);
    pass.end();
    this.device.queue.submit([encoder.finish()]);
    // A completion observer must never serialize the fast submission path.
    if (completed)
      void this.device.queue
        .onSubmittedWorkDone()
        .then(() => {
          this.assertActive();
          completed();
        })
        .catch(() => {});
  }
  /** Bound portable command buffers to logical dispatch or layer boundaries, yielding to
   * the driver between batches. The qualified matrix route keeps one submit. */
  async submitBatches(
    ops: Commands,
    ends: readonly number[],
    check = (_index: number) => {},
    completed?: (index: number) => void,
  ) {
    let start = 0;
    for (const [index, end] of ends.entries()) {
      if (end <= start || end > ops.length) throw new Error('Invalid command batch');
      check(index);
      this.assertActive();
      this.submit(ops.slice(start, end));
      await this.device.queue.onSubmittedWorkDone();
      this.assertActive();
      completed?.(index);
      start = end;
    }
    if (start !== ops.length) throw new Error('Incomplete command batches');
  }
  // The largest Klein matrix is 108 MiB. Read independent ranges of just
  // this matrix into their final offsets in the same GPU staging buffer.
  async uploadWeight(bytes: TensorBytes) {
    const chunk = 16 * 2 ** 20;
    const raw = this.buffer(bytes.size, 1);
    try {
      if ('readChunks' in bytes) {
        let offset = 0;
        await bytes.readChunks((data) => {
          this.assertActive();
          if (!data.byteLength || data.byteLength % 4 || offset + data.byteLength > bytes.size)
            throw new Error('Invalid weight range');
          this.device.queue.writeBuffer(raw, offset, data);
          offset += data.byteLength;
        });
        if (offset !== bytes.size) throw new Error('Truncated weight');
        this.assertActive();
        return raw;
      }
      await Promise.all(
        Array.from({ length: Math.ceil(bytes.size / chunk) }, async (_, i) => {
          const offset = i * chunk;
          const part = bytes.size <= chunk ? bytes : bytes.slice(offset, offset + chunk);
          const data = await part.arrayBuffer();
          if (data.byteLength !== part.size) throw new Error('Truncated weight');
          if (this.owns(raw)) this.device.queue.writeBuffer(raw, offset, data);
        }),
      );
      this.assertActive();
      return raw;
    } catch (error) {
      this.release(raw);
      throw error;
    }
  }
}
