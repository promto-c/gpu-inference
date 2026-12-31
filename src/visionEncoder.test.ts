import { afterEach, describe, expect, it, vi } from 'vitest';
import { ComputeContext } from './device';
import {
  VisionBlock,
  allocateVisionScratch,
  visionScratchSizes,
  type VisionBlockWeights,
} from './visionBlock';
import { VisionEncoder, type VisionEncoderWeights } from './visionEncoder';

function fixture() {
  vi.stubGlobal('GPUBufferUsage', { STORAGE: 128, COPY_SRC: 4, COPY_DST: 8, MAP_READ: 1 });
  const destroy = vi.fn();
  const device = {
    limits: {
      maxBufferSize: 1024 * 1024,
      maxStorageBufferBindingSize: 1024 * 1024,
      maxComputeWorkgroupsPerDimension: 65535,
      maxComputeInvocationsPerWorkgroup: 256,
      maxComputeWorkgroupSizeX: 256,
      maxComputeWorkgroupStorageSize: 16384,
    },
    lost: new Promise(() => {}),
    createBuffer: vi.fn(({ size, usage }: GPUBufferDescriptor) => ({ size, usage, destroy })),
    createComputePipelineAsync: vi.fn(async () => ({ getBindGroupLayout: () => ({}) })),
    createShaderModule: vi.fn(),
    createBindGroup: vi.fn(),
    queue: { writeBuffer: vi.fn(), onSubmittedWorkDone: vi.fn(async (): Promise<void> => {}) },
    destroy: vi.fn(),
  } as unknown as GPUDevice;
  return { device, destroy };
}
afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});
const shape = { rows: 4, heads: 1, dim: 32, intermediate: 64, epsilon: 1e-6 };
const affine = (k: number, n: number) => ({
  weight: new ArrayBuffer(k * n * 4),
  bias: new ArrayBuffer(n * 4),
});
const weights: VisionBlockWeights = {
  norm1: affine(1, 32),
  norm2: affine(1, 32),
  qkv: affine(32, 96),
  output: affine(32, 32),
  up: affine(32, 64),
  down: affine(64, 32),
};

describe('shared vision workspace', () => {
  it('allows two blocks to share scratch without transferring ownership', async () => {
    const { device } = fixture();
    const ctx = new ComputeContext(device);
    const scratch = allocateVisionScratch(ctx, shape);
    expect(Object.values(scratch).reduce((sum, b) => sum + b.size, 0)).toBe(
      Object.values(visionScratchSizes(shape)).reduce((sum, n) => sum + n * 4, 0),
    );
    const cos = ctx.upload(new ArrayBuffer(4 * 32 * 4)),
      sin = ctx.upload(new ArrayBuffer(4 * 32 * 4));
    const first = await VisionBlock.create(ctx, shape, weights, cos, sin, scratch);
    const second = await VisionBlock.create(ctx, shape, weights, cos, sin, scratch);
    const a = ctx.allocate(4 * 32 * 4, GPUBufferUsage.STORAGE),
      b = ctx.allocate(4 * 32 * 4, GPUBufferUsage.STORAGE);
    expect(() => first.prepare(a, scratch.norm1)).toThrow('alias');
    const steps = first.prepareSteps(a, b);
    expect(steps.map((step) => step.name)).toEqual([
      'norm',
      'qkv',
      'rotary',
      'attention',
      'attention-projection',
      'residual',
      'norm',
      'mlp-up',
      'mlp-down',
      'residual',
    ]);
    first.prepare(a, b);
    second.prepare(b, a);
    first.dispose();
    expect(() => steps[0].encode({} as GPUComputePassEncoder)).toThrow('disposed');
    expect(Object.values(scratch).every((v) => ctx.owns(v))).toBe(true);
    second.dispose();
    expect(ctx.owns(cos)).toBe(true);
    expect(ctx.owns(sin)).toBe(true);
    expect(Object.values(scratch).every((v) => ctx.owns(v))).toBe(true);
    ctx.dispose();
    expect(device.destroy).not.toHaveBeenCalled();
  });
  it('rejects invalid scratch aliases', async () => {
    const { device } = fixture(),
      ctx = new ComputeContext(device);
    const scratch = allocateVisionScratch(ctx, shape);
    const cos = ctx.upload(new ArrayBuffer(4 * 32 * 4)),
      sin = ctx.upload(new ArrayBuffer(4 * 32 * 4));
    await expect(
      VisionBlock.create(ctx, shape, weights, cos, sin, { ...scratch, q: scratch.k }),
    ).rejects.toThrow('Invalid shared vision scratch');
    expect(Object.values(scratch).every((v) => ctx.owns(v))).toBe(true);
    ctx.dispose();
  });
  it('keeps maps resident and rejects stale, busy and wrong-device copies', async () => {
    const { device } = fixture();
    const copyBufferToBuffer = vi.fn();
    Object.assign(device, {
      createCommandEncoder: vi.fn(() => ({
        beginComputePass: () => ({
          setPipeline: vi.fn(),
          setBindGroup: vi.fn(),
          dispatchWorkgroups: vi.fn(),
          end: vi.fn(),
        }),
        copyBufferToBuffer,
        finish: () => ({}),
      })),
    });
    Object.assign(device.queue, { submit: vi.fn() });
    const reads = vi
      .spyOn(ComputeContext.prototype, 'read')
      .mockImplementation(async (b) => new ArrayBuffer(b.size));
    const spec = {
      grid: [2, 2] as const,
      patchWidth: 32,
      heads: 1,
      dim: 32,
      intermediate: 64,
      depth: 2,
      featureLayers: [0, 1],
      outputWidth: 32,
      epsilon: 1e-6,
    };
    const encoder = await VisionEncoder.open(device, spec, {
      patch: async () => affine(32, 32),
      positions: async () => ({
        learned: new ArrayBuffer(512),
        cos: new ArrayBuffer(512),
        sin: new ArrayBuffer(512),
      }),
      block: async () => weights,
      merger: async (i) => ({
        norm: affine(1, i === 1 ? 32 : 128),
        up: affine(128, 128),
        down: affine(128, 32),
      }),
    });
    const ctx = new ComputeContext(device);
    const targets = Array.from({ length: 2 }, () =>
      ctx.allocate(512, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST),
    );
    const patches = new Float32Array(128);
    const first = await encoder.encodeResident(patches);
    expect(reads).toHaveBeenCalledTimes(2);
    expect(first.maps.bytes).toBe(1024);
    const foreign = new ComputeContext(fixture().device);
    await expect(first.maps.copyTo(foreign, targets)).rejects.toThrow('destination');
    await expect(first.maps.copyTo(ctx, [targets[0], targets[0]])).rejects.toThrow('destination');
    let complete!: () => void;
    vi.mocked(device.queue.onSubmittedWorkDone).mockImplementationOnce(
      () =>
        new Promise<undefined>((resolve) => {
          complete = () => resolve(undefined);
        }),
    );
    const copy = first.maps.copyTo(ctx, targets);
    await expect(encoder.encodeResident(patches)).rejects.toThrow('busy');
    expect(() => encoder.dispose()).toThrow('active');
    complete();
    await copy;
    expect(copyBufferToBuffer).toHaveBeenCalledTimes(2);
    expect(reads).toHaveBeenCalledTimes(2);
    expect((await first.maps.read()).length).toBe(2);
    expect(reads).toHaveBeenCalledTimes(4);
    const second = await encoder.encodeAllResident(patches);
    expect(reads).toHaveBeenCalledTimes(4);
    expect(second.tokens).toMatchObject({ rows: 1, width: 32, count: 2, bytes: 256 });
    const tokenTargets = Array.from({ length: 2 }, () =>
      ctx.allocate(384, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST),
    );
    await expect(second.tokens.copyAligned(ctx, tokenTargets, 3, 3)).rejects.toThrow('alignment');
    await expect(second.tokens.copyAligned(ctx, targets, 1, 3)).rejects.toThrow('destination');
    await second.tokens.copyAligned(ctx, tokenTargets, 1, 3);
    expect(copyBufferToBuffer.mock.calls.slice(2).map((c) => c.slice(2))).toEqual(
      tokenTargets.map((b) => [b, 128, 128]),
    );
    expect(reads).toHaveBeenCalledTimes(4);
    expect((await second.tokens.read()).length).toBe(2);
    await expect(first.maps.copyTo(ctx, targets)).rejects.toThrow('Stale');
    encoder.dispose();
    await expect(second.maps.read()).rejects.toThrow('disposed');
    await expect(second.tokens.read()).rejects.toThrow('disposed');
    expect(targets.every((b) => ctx.owns(b))).toBe(true);
    ctx.dispose();
    foreign.dispose();
  });
  it('rejects odd grids, unsorted capture layers and cancellation before reading weights', async () => {
    const { device } = fixture();
    const source = { positions: vi.fn() } as unknown as VisionEncoderWeights;
    const spec = {
      grid: [2, 2] as const,
      patchWidth: 32,
      heads: 1,
      dim: 32,
      intermediate: 64,
      depth: 2,
      featureLayers: [0, 1],
      outputWidth: 32,
      epsilon: 1e-6,
    };
    await expect(VisionEncoder.open(device, { ...spec, grid: [3, 2] }, source)).rejects.toThrow(
      'geometry',
    );
    await expect(
      VisionEncoder.open(device, { ...spec, featureLayers: [1, 1] }, source),
    ).rejects.toThrow('geometry');
    const controller = new AbortController();
    controller.abort();
    await expect(
      VisionEncoder.open(device, spec, source, { signal: controller.signal }),
    ).rejects.toMatchObject({ name: 'AbortError' });
    expect(source.positions).not.toHaveBeenCalled();
    expect(device.destroy).not.toHaveBeenCalled();
  });
});
