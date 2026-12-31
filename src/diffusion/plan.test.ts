import { afterEach, expect, it, vi } from 'vitest';
import * as checkpoint from '../flux2/checkpoint';
import { createKleinDenoiser } from '../flux2/denoiser';
import * as tensors from './tensors';
import { createZImageDenoiser } from '../zImage/denoiser';
import { SUBGROUP_MATRIX_FEATURE } from '../subgroupMatrix';
import { KernelPlan } from './plan';
import { KleinWeights } from '../flux2/plan';

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

function fixture(subgroups = false) {
  vi.stubGlobal('GPUBufferUsage', { STORAGE: 128, COPY_DST: 8, COPY_SRC: 4 });
  const pass = {
    setPipeline: vi.fn(),
    setBindGroup: vi.fn(),
    dispatchWorkgroups: vi.fn(),
    end: vi.fn(),
  };
  const pipeline = { getBindGroupLayout: vi.fn() };
  const compile = vi.fn(async () => pipeline);
  const destroy = vi.fn();
  const device = {
    adapterInfo: {
      subgroupMinSize: 32,
      subgroupMaxSize: 32,
      subgroupMatrixConfigs: [
        { M: 16, N: 16, K: 16, componentType: 'f16', resultComponentType: 'f32' },
      ],
    },
    features: new Set(['shader-f16', ...(subgroups ? ['subgroups', SUBGROUP_MATRIX_FEATURE] : [])]),
    limits: {
      maxComputeWorkgroupsPerDimension: 65535,
      maxBufferSize: 2 ** 28,
      maxStorageBufferBindingSize: 2 ** 28,
    },
    lost: new Promise(() => {}),
    createShaderModule: vi.fn(),
    createComputePipelineAsync: compile,
    createBindGroup: vi.fn(),
    createCommandEncoder: () => ({ beginComputePass: () => pass, finish: vi.fn() }),
    createBuffer: vi.fn(({ size }: GPUBufferDescriptor) => ({ size, destroy })),
    queue: { onSubmittedWorkDone: vi.fn(async () => {}), submit: vi.fn(), writeBuffer: vi.fn() },
  } as unknown as GPUDevice;
  return { device, compile, pipeline, pass, destroy };
}

it('uploads verified subarrays directly at consecutive tensor offsets', async () => {
  const { device } = fixture();
  const plan = new KernelPlan(device);
  const arrayBuffer = vi.fn(async () => new ArrayBuffer(0));
  const first = new Uint8Array(16).subarray(12);
  const second = new Uint8Array(16).subarray(0, 8);
  const raw = await plan.uploadWeight({
    size: 12,
    arrayBuffer,
    async readChunks(consume) {
      consume(first);
      consume(second);
    },
  });
  expect(arrayBuffer).not.toHaveBeenCalled();
  expect(device.queue.writeBuffer).toHaveBeenNthCalledWith(1, raw, 0, first);
  expect(device.queue.writeBuffer).toHaveBeenNthCalledWith(2, raw, 4, second);
  expect(vi.mocked(device.queue.writeBuffer).mock.calls[0][2]).toBe(first);
  plan.dispose();
});

it.each([0, 2, 4, 12])('releases staging on an invalid %s-byte upload', async (size) => {
  const { device, destroy } = fixture();
  const plan = new KernelPlan(device);
  await expect(
    plan.uploadWeight({
      size: 8,
      arrayBuffer: async () => new ArrayBuffer(0),
      async readChunks(consume) {
        consume(new Uint8Array(size));
      },
    }),
  ).rejects.toThrow(/weight/);
  expect(destroy).toHaveBeenCalledOnce();
  expect(plan.allocatedBytes).toBe(0);
  plan.dispose();
});

it('submits bindings in graph order even when later shaders compile first', async () => {
  const { device, compile, pipeline, pass } = fixture();
  const plan = new KernelPlan(device);
  const ops = plan.deferredCommands();
  let finish!: () => void;
  compile.mockImplementationOnce(
    () =>
      new Promise((resolve) => {
        finish = () => resolve(pipeline);
      }),
  );
  await plan.bind(ops, 'first', [], 1);
  await plan.bind(ops, 'second', [], 2);
  expect(compile).toHaveBeenCalledTimes(2);
  expect(() => plan.submit(ops)).toThrow(/compiling/);
  finish();
  await plan.finishBindings();
  plan.submit(ops);
  expect(pass.dispatchWorkgroups.mock.calls).toEqual([
    [1, 1, 1],
    [2, 1, 1],
  ]);
  plan.dispose();
});

it('reports queued completion asynchronously without serializing fast submissions', async () => {
  const { device, pass } = fixture(true);
  const plan = new KernelPlan(device);
  const commands = [] as Parameters<KernelPlan['submit']>[0];
  await plan.bind(commands, 'shader', [], 1);
  const completed = vi.fn();
  let release!: () => void;
  vi.mocked(device.queue.onSubmittedWorkDone).mockImplementationOnce(
    () =>
      new Promise<undefined>((resolve) => {
        release = () => resolve(undefined);
      }),
  );
  plan.submit(commands, () => completed(1));
  plan.submit(commands);
  expect(pass.dispatchWorkgroups).toHaveBeenCalledTimes(2);
  expect(completed).not.toHaveBeenCalled();
  expect(device.queue.onSubmittedWorkDone).toHaveBeenCalledOnce();
  release();
  await Promise.resolve();
  await Promise.resolve();
  expect(completed).toHaveBeenCalledWith(1);
  plan.dispose();
});

it('submits portable batches in order and reports only completed work', async () => {
  const { device, pass } = fixture();
  const plan = new KernelPlan(device);
  const commands = [] as Parameters<KernelPlan['submit']>[0];
  for (const x of [1, 2, 3]) await plan.bind(commands, 'shader', [], x);
  let release!: () => void;
  vi.mocked(device.queue.onSubmittedWorkDone).mockImplementationOnce(
    () =>
      new Promise<undefined>((resolve) => {
        release = () => resolve(undefined);
      }),
  );
  const completed = vi.fn();
  const run = plan.submitBatches(commands, [1, 3], () => {}, completed);
  expect(pass.dispatchWorkgroups.mock.calls).toEqual([[1, 1, 1]]);
  expect(completed).not.toHaveBeenCalled();
  release();
  await run;
  expect(pass.dispatchWorkgroups.mock.calls).toEqual([
    [1, 1, 1],
    [2, 1, 1],
    [3, 1, 1],
  ]);
  expect(completed.mock.calls).toEqual([[0], [1]]);
  expect(device.queue.submit).toHaveBeenCalledTimes(2);
  plan.dispose();
});

it('rejects the plan if an overlapped pipeline fails', async () => {
  const { device, compile } = fixture();
  const plan = new KernelPlan(device);
  compile.mockRejectedValueOnce(new Error('compile failure'));
  const ops = plan.deferredCommands();
  await plan.bind(ops, 'bad', [], 1);
  await expect(plan.finishBindings()).rejects.toThrow('compile failure');
  expect(() => plan.submit(ops)).toThrow(/compiling/);
  plan.dispose();
});

// Only the byte counts reach the mock GPU. Exercise the complete plan without
// materializing a multi-gigabyte checkpoint.
class TensorBytes extends ArrayBuffer {
  constructor(private readonly bytes: number) {
    super(0);
  }
  override get byteLength() {
    return this.bytes;
  }
}

class TensorSlice extends Blob {
  constructor(private readonly length: number) {
    super();
  }
  override get size() {
    return this.length;
  }
  override slice(start = 0, end = this.size) {
    return new TensorSlice(Math.min(end, this.size) - start);
  }
  override async arrayBuffer(): Promise<ArrayBuffer> {
    return new TensorBytes(this.length);
  }
}

function pendingRead() {
  let resolve!: (bytes: ArrayBuffer) => void;
  const promise = new Promise<ArrayBuffer>((finish) => {
    resolve = finish;
  });
  return { promise, resolve };
}

it('places out-of-order reads at the correct offsets before expanding a Klein matrix', async () => {
  const { device } = fixture();
  const weights = new KleinWeights(device, vi.fn());
  const chunk = 16 * 2 ** 20;
  const bytes = new TensorSlice(chunk + 4);
  const first = pendingRead();
  const part = new TensorSlice(chunk);
  vi.spyOn(part, 'arrayBuffer').mockReturnValue(first.promise);
  vi.spyOn(bytes, 'slice').mockReturnValueOnce(part);
  const ready = weights.expand({ dtype: 'BF16', bytes, scale: 1, inputScale: 1 });
  await Promise.resolve();
  expect(device.queue.writeBuffer).toHaveBeenCalledWith(
    expect.anything(),
    chunk,
    expect.anything(),
  );
  expect(device.queue.submit).not.toHaveBeenCalled();
  first.resolve(new TensorBytes(chunk));
  const expanded = await ready;
  expect(vi.mocked(device.queue.writeBuffer).mock.calls.map(([, offset]) => offset)).toEqual([
    chunk,
    0,
  ]);
  expect(device.queue.submit).toHaveBeenCalledOnce();
  expect(weights.allocatedBytes).toBe(expanded.size);
  weights.dispose();
});

it('releases staging on read failure and ignores later reads of the failed tensor', async () => {
  const { device } = fixture();
  const weights = new KleinWeights(device, vi.fn());
  const chunk = 16 * 2 ** 20;
  const bytes = new TensorSlice(chunk + 4);
  const pending = pendingRead();
  const part = new TensorSlice(chunk);
  vi.spyOn(part, 'arrayBuffer').mockReturnValue(pending.promise);
  const truncated = new TensorSlice(4);
  vi.spyOn(truncated, 'arrayBuffer').mockResolvedValue(new ArrayBuffer(0));
  vi.spyOn(bytes, 'slice').mockReturnValueOnce(part).mockReturnValueOnce(truncated);
  await expect(weights.expand({ dtype: 'BF16', bytes, scale: 1, inputScale: 1 })).rejects.toThrow(
    /Truncated/,
  );
  pending.resolve(new TensorBytes(chunk));
  await pending.promise;
  expect(device.queue.writeBuffer).not.toHaveBeenCalled();
  expect(weights.allocatedBytes).toBe(0);
  weights.dispose();
});

it('reuses block weights, refreshes only changed timesteps and releases every allocation', async () => {
  const { device, destroy, compile } = fixture();
  const read = vi.fn(
    async (_name: string, shape: number[], fp8 = false): Promise<checkpoint.Weight> => ({
      dtype: fp8 ? 'F8_E4M3' : 'BF16',
      bytes: new TensorSlice(shape.reduce((n, v) => n * v, fp8 ? 1 : 2)),
      scale: 1,
      inputScale: 1,
    }),
  );
  vi.spyOn(checkpoint, 'openKlein').mockResolvedValue(read);
  const denoiser = await createKleinDenoiser(device, new Blob());
  const { run, allocatedBytes, geometry } = denoiser;
  expect(read).toHaveBeenCalled();
  read.mockClear();
  const resizing = denoiser.reconfigure(1, geometry);
  await expect(denoiser.reconfigure(2, geometry)).rejects.toThrow(/busy/);
  await resizing;
  expect(denoiser.referenceCount).toBe(1);
  expect(read).not.toHaveBeenCalled();
  await expect(run(new Float32Array(), new Float32Array())).rejects.toThrow(/disposed/);

  await denoiser.reconfigure(0, { width: 512, height: 336 });
  expect(read).toHaveBeenCalledTimes(6);
  await denoiser.reconfigure(0, geometry);
  expect(read).toHaveBeenCalledTimes(12);
  expect(denoiser.allocatedBytes).toBe(allocatedBytes);

  compile.mockRejectedValueOnce(new Error('shader failed'));
  await expect(denoiser.reconfigure(1, geometry)).rejects.toThrow('shader failed');
  expect(destroy).toHaveBeenCalledTimes(vi.mocked(device.createBuffer).mock.calls.length);
  denoiser.dispose();
  expect(destroy).toHaveBeenCalledTimes(vi.mocked(device.createBuffer).mock.calls.length);
});

function zImageTensor(_name: string, type: tensors.Dtype, shape: number[]) {
  const bytes = shape.reduce((count, n) => count * n, type === 'F32' ? 4 : type === 'U8' ? 1 : 2);
  // Small BF16 vectors expand on the CPU. All other tensors only need a size.
  return type === 'BF16' && bytes < 65536
    ? new Blob([new Uint8Array(bytes)])
    : new TensorSlice(bytes);
}

it('stages Z-Image projections within one block and releases siblings on a failed read', async () => {
  const { device, destroy } = fixture(true);
  const gate = pendingRead();
  const reads = new Set<string>();
  const slice = (name: string, type: tensors.Dtype, shape: number[]) => {
    reads.add(name);
    const tensor = zImageTensor(name, type, shape);
    if (name === 'context_refiner.0.feed_forward.w1.weight.scales')
      vi.spyOn(tensor, 'arrayBuffer').mockReturnValue(gate.promise);
    return tensor;
  };
  vi.spyOn(tensors, 'openTensors').mockResolvedValue({ slice, dtype: vi.fn() });
  const preparing = createZImageDenoiser(device, new Blob(), 128);
  await vi.waitFor(() =>
    expect(reads.has('context_refiner.0.feed_forward.w2.weight.scales')).toBe(true),
  );
  expect(reads.has('context_refiner.0.feed_forward.w3.weight.scales')).toBe(true);
  expect([...reads].some((name) => name.startsWith('context_refiner.1.'))).toBe(false);
  gate.resolve(new ArrayBuffer(0));
  await expect(preparing).rejects.toThrow('Truncated weight');
  expect(destroy).toHaveBeenCalledTimes(vi.mocked(device.createBuffer).mock.calls.length);
});

it('rebinds Z-Image weights across caption and grid changes without restaging projections', async () => {
  const { device, destroy, compile } = fixture(true);
  const slice = vi.fn(zImageTensor);
  vi.spyOn(tensors, 'openTensors').mockResolvedValue({ slice, dtype: vi.fn() });
  const denoiser = await createZImageDenoiser(device, new Blob(), 128);
  const { allocatedBytes, condition } = denoiser;
  expect(slice).toHaveBeenCalled();
  slice.mockClear();
  vi.mocked(device.queue.onSubmittedWorkDone).mockClear();
  const size = { width: 512, height: 512 };
  const resize = denoiser.reconfigure(256, size);
  await expect(denoiser.reconfigure(128, size)).rejects.toThrow(/busy/);
  await resize;
  await expect(condition(new Float32Array(2560))).rejects.toThrow(/disposed/);
  expect(denoiser.allocatedBytes).toBeGreaterThan(allocatedBytes);
  await denoiser.reconfigure(128, size);
  expect(denoiser.allocatedBytes).toBe(allocatedBytes);
  expect(slice).not.toHaveBeenCalled();
  const rectangle = { width: 640, height: 432 };
  await denoiser.reconfigure(25, rectangle);
  expect(denoiser.captionCapacity).toBe(64);
  await expect(denoiser.condition(new Float32Array(65 * 2560))).rejects.toThrow(/caption/);
  await expect(
    denoiser.run(new Float32Array(96 * 3840), new Float32Array(1080 * 64)),
  ).rejects.toThrow(/context/);
  expect(slice).toHaveBeenCalledExactlyOnceWith('x_pad_token', 'BF16', [1, 3840]);
  await denoiser.reconfigure(128, size);
  await denoiser.reconfigure(128, rectangle);
  expect(slice).toHaveBeenCalledOnce();
  expect(device.queue.onSubmittedWorkDone).not.toHaveBeenCalled();
  compile.mockRejectedValueOnce(new Error('shader failed'));
  await expect(denoiser.reconfigure(128, size)).rejects.toThrow('shader failed');
  expect(destroy).toHaveBeenCalledTimes(vi.mocked(device.createBuffer).mock.calls.length);
  denoiser.dispose();
  expect(destroy).toHaveBeenCalledTimes(vi.mocked(device.createBuffer).mock.calls.length);
});
