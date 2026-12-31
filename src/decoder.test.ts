import { afterEach, describe, expect, it, vi } from 'vitest';
import { ComputeContext } from './device';
import {
  DecoderStack,
  projectionNames,
  validateDecoderShape,
  type DecoderLayerWeights,
} from './decoder';

const shape = {
  hidden: 32,
  heads: 1,
  kvHeads: 1,
  dim: 32,
  intermediate: 32,
  epsilon: 1e-6,
  capacity: 4,
  layers: 3,
};
const weights = (): DecoderLayerWeights => ({
  projections: Object.fromEntries(
    projectionNames.map((name) => [
      name,
      { format: 'fp32', weights: new ArrayBuffer(32 * 32 * 4) },
    ]),
  ) as DecoderLayerWeights['projections'],
  norms: {
    input: new ArrayBuffer(128),
    post: new ArrayBuffer(128),
    q: new ArrayBuffer(128),
    k: new ArrayBuffer(128),
  },
});

function fixture() {
  vi.stubGlobal('GPUBufferUsage', { STORAGE: 128, COPY_DST: 8, COPY_SRC: 4 });
  const destroy = vi.fn();
  const pass = {
    setPipeline: vi.fn(),
    setBindGroup: vi.fn(),
    dispatchWorkgroups: vi.fn(),
    end: vi.fn(),
  };
  const submit = vi.fn();
  const onSubmittedWorkDone = vi.fn(async () => {});
  const popErrorScope = vi.fn(async (): Promise<GPUError | null> => null);
  const createBuffer = vi.fn(({ size, usage }: GPUBufferDescriptor) => ({ size, usage, destroy }));
  const device = {
    limits: {
      maxBufferSize: 2 ** 24,
      maxStorageBufferBindingSize: 2 ** 24,
      maxComputeInvocationsPerWorkgroup: 256,
      maxComputeWorkgroupSizeX: 256,
      maxComputeWorkgroupsPerDimension: 65535,
      maxComputeWorkgroupStorageSize: 16384,
    },
    lost: new Promise(() => {}),
    createBuffer,
    queue: { writeBuffer: vi.fn(), submit, onSubmittedWorkDone },
    createComputePipelineAsync: vi.fn(async () => ({ getBindGroupLayout: () => ({}) })),
    createShaderModule: vi.fn(() => ({})),
    createBindGroup: vi.fn(() => ({})),
    createCommandEncoder: vi.fn(() => ({ beginComputePass: () => pass, finish: () => ({}) })),
    pushErrorScope: vi.fn(),
    popErrorScope,
  } as unknown as GPUDevice;
  const context = new ComputeContext(device);
  const step = (rows: number) => {
    const b = () => context.allocate(rows * 32 * 4, GPUBufferUsage.STORAGE);
    return { rows, hidden: b(), cos: b(), sin: b(), output: b() };
  };
  return { context, step, pass, submit, onSubmittedWorkDone, popErrorScope, createBuffer, destroy };
}
afterEach(() => vi.unstubAllGlobals());

describe('decoder stack', () => {
  it('validates shape and capacity before loading', async () => {
    const { context } = fixture();
    const load = vi.fn(async () => weights());
    expect(() => validateDecoderShape({ ...shape, hidden: 31 })).toThrow();
    await expect(DecoderStack.create(context, { ...shape, capacity: 4000 }, load)).rejects.toThrow(
      'shared memory',
    );
    expect(load).not.toHaveBeenCalled();
    context.dispose();
  });
  it('serializes layers in one submission, reuses scratch and resets the cache', async () => {
    const { context, step, submit, pass, createBuffer } = fixture();
    const stack = await DecoderStack.create(context, shape, async () => weights());
    const input = step(1);
    const before = createBuffer.mock.calls.length;
    await stack.run(input);
    expect(stack.committedLength).toBe(1);
    expect(submit).toHaveBeenCalledTimes(1);
    expect(pass.dispatchWorkgroups).toHaveBeenCalledTimes(54);
    expect(createBuffer.mock.calls.length - before).toBe(12);
    expect(stack.scratchBytes).toBe(12 * 32 * 4);
    await stack.run(input);
    expect(createBuffer.mock.calls.length - before).toBe(12);
    expect(stack.committedLength).toBe(2);
    stack.reset();
    expect(stack.committedLength).toBe(0);
    await stack.run(input);
    expect(createBuffer.mock.calls.length - before).toBe(12);
    stack.dispose();
    expect(context.owns(input.hidden)).toBe(true);
    await expect(stack.run(input)).rejects.toThrow('disposed');
    context.dispose();
  });
  it('rejects overlapping operations and requires reset after GPU error', async () => {
    const { context, step, popErrorScope } = fixture();
    const stack = await DecoderStack.create(context, shape, async () => weights());
    const input = step(1);
    popErrorScope.mockResolvedValueOnce({ message: 'GPU fault' } as GPUError);
    const pending = stack.run(input);
    expect(() => stack.reset()).toThrow('busy');
    await expect(stack.run(input)).rejects.toThrow('busy');
    await expect(pending).rejects.toThrow('GPU fault');
    expect(stack.committedLength).toBe(0);
    await expect(stack.run(input)).rejects.toThrow('Reset required');
    stack.reset();
    await stack.run(input);
    expect(stack.committedLength).toBe(1);
    await expect(stack.run(step(4))).rejects.toThrow('range');
    stack.dispose();
    context.dispose();
  });
  it('uses a single subgroup workspace across layers and keeps decode portable', async () => {
    const { context, step, pass } = fixture();
    Object.assign(context.device, {
      features: new Set(['chromium-experimental-subgroup-matrix', 'shader-f16']),
      adapterInfo: {
        subgroupMinSize: 32,
        subgroupMaxSize: 32,
        subgroupMatrixConfigs: [
          { M: 16, N: 16, K: 16, componentType: 'f16', resultComponentType: 'f32' },
        ],
      },
    });
    const stack = await DecoderStack.create(context, shape, async () => {
      const w = weights();
      return {
        ...w,
        projections: Object.fromEntries(
          projectionNames.map((name) => [
            name,
            { format: 'fp16', weights: new ArrayBuffer(32 * 32 * 2) },
          ]),
        ) as DecoderLayerWeights['projections'],
      };
    });
    const input = step(2);
    await stack.run(input);
    const baseline = pass.dispatchWorkgroups.mock.calls.length;
    stack.reset();
    const bytes = context.allocatedBytes;
    pass.dispatchWorkgroups.mockClear();
    await stack.run({ ...input, prefillBackend: 'compensated-subgroup' });
    expect(pass.dispatchWorkgroups).toHaveBeenCalledTimes(baseline + shape.layers * 7 * 2);
    expect(context.allocatedBytes - bytes).toBe(16 * 32 * 8);
    await expect(stack.run({ ...step(2), prefillBackend: 'compensated-subgroup' })).rejects.toThrow(
      'empty KV cache',
    );
    pass.dispatchWorkgroups.mockClear();
    await stack.run(step(1));
    expect(stack.committedLength).toBe(3);
    expect(pass.dispatchWorkgroups).toHaveBeenCalledTimes(baseline);
    stack.dispose();
    context.dispose();
    expect(context.allocatedBytes).toBe(0);
  });
  it('releases partial allocations on a failed weight source', async () => {
    const { context, createBuffer, destroy } = fixture();
    await expect(
      DecoderStack.create(context, shape, async (i) => {
        if (i === 1) throw new Error('source unavailable');
        return weights();
      }),
    ).rejects.toThrow('source unavailable');
    expect(createBuffer.mock.calls.length).toBeGreaterThan(0);
    expect(destroy).toHaveBeenCalledTimes(createBuffer.mock.calls.length);
    context.dispose();
  });
});
