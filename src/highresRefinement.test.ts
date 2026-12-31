import { afterEach, describe, expect, it, vi } from 'vitest';
import { ComputeContext } from './device';
import {
  HighresRefinement,
  preparePlanarResize,
  type HighresRefinementWeights,
} from './highresRefinement';
import type { RefinementStageWeights } from './refinementStage';

function fixture() {
  vi.stubGlobal('GPUBufferUsage', { STORAGE: 128, COPY_DST: 8 });
  const destroy = vi.fn(),
    dispatchWorkgroups = vi.fn();
  const device = {
    limits: {
      maxBufferSize: 268435456,
      maxStorageBufferBindingSize: 268435456,
      maxComputeWorkgroupsPerDimension: 65535,
      maxComputeInvocationsPerWorkgroup: 256,
      maxComputeWorkgroupSizeX: 256,
      maxComputeWorkgroupSizeY: 256,
      maxComputeWorkgroupStorageSize: 16384,
      maxStorageBuffersPerShaderStage: 8,
    },
    lost: new Promise(() => {}),
    createBuffer: vi.fn(({ size, usage }: GPUBufferDescriptor) => ({ size, usage, destroy })),
    createShaderModule: vi.fn(),
    createComputePipelineAsync: vi.fn(async () => ({ getBindGroupLayout: () => ({}) })),
    createBindGroup: vi.fn(),
    queue: { writeBuffer: vi.fn() },
    destroy: vi.fn(),
  } as unknown as GPUDevice;
  const ctx = new ComputeContext(device);
  const buffer = (n: number) => ctx.allocate(n * 4, GPUBufferUsage.STORAGE);
  const pass = {
    dispatchWorkgroups,
    setPipeline: vi.fn(),
    setBindGroup: vi.fn(),
  } as unknown as GPUComputePassEncoder;
  return { ctx, device, destroy, buffer, pass, dispatchWorkgroups };
}
afterEach(() => vi.unstubAllGlobals());
const data = (n: number) => new ArrayBuffer(n * 4);
const branch = (c: number) => ({ conv: data(c * 48 * 9), scale: data(48), bias: data(48) });
const norm = () => ({ scale: data(48), bias: data(48) });
const block = () => ({
  norm1: norm(),
  norm2: norm(),
  conv1: data(48 * 48 * 9),
  conv2: data(48 * 48 * 9),
});
const stage = (n: number): RefinementStageWeights => ({
  fuse: data(n * 48 * 48),
  blocks: [block(), block()],
  output: data(48),
  outputBias: data(1),
});
const weights: HighresRefinementWeights = {
  semantic: branch(64),
  rgb: [branch(3), branch(3), branch(3)],
  coarse: [branch(1), branch(1)],
  previous: [branch(1), branch(1)],
  up: [data(48 * 48 * 16), data(48 * 48 * 16)],
  query: Array.from({ length: 3 }, () => ({ weight: data(192 * 96), bias: data(96) })),
  stages: [stage(3), stage(5), stage(4)],
};

describe('connected high-resolution refinement', () => {
  it('binds half-pixel resize with explicit channel dispatch and validates buffers', async () => {
    const { ctx, buffer, pass, dispatchWorkgroups } = fixture();
    const bind = await preparePlanarResize(ctx, 3, 7, 11);
    const x = buffer(3 * 7 * 7),
      y = buffer(3 * 11 * 11);
    expect(() => bind([x, x])).toThrow();
    bind([x, y])(pass);
    expect(dispatchWorkgroups).toHaveBeenCalledWith(1, 3);
    await expect(preparePlanarResize(ctx, 3, 0, 11)).rejects.toThrow();
    ctx.dispose();
  });
  it('encodes all stages and releases only owned resources', async () => {
    const { ctx, buffer, pass, dispatchWorkgroups, device } = fixture();
    const tower = await HighresRefinement.create(ctx, weights);
    // Six full-size activation slots, one 512px semantic slot and small weights/scratch.
    expect(ctx.allocatedBytes).toBeLessThan(1_300_000_000);
    const b = {
      semantic: buffer(64 * 512 * 512),
      rgb: buffer(3 * 1024 * 1024),
      coarse: buffer(512 * 512),
      query: buffer(192),
      logits: [buffer(256 * 256), buffer(512 * 512), buffer(1024 * 1024)] as const,
    };
    expect(() => tower.prepare({ ...b, logits: [b.coarse, b.coarse, b.logits[2]] })).toThrow(
      'alias',
    );
    const encode = tower.prepare(b);
    encode(pass);
    expect(dispatchWorkgroups).toHaveBeenCalledTimes(115);
    tower.dispose();
    tower.dispose();
    expect(() => encode(pass)).toThrow('disposed');
    expect([b.semantic, b.rgb, b.coarse, b.query, ...b.logits].every((v) => ctx.owns(v))).toBe(
      true,
    );
    ctx.dispose();
    expect(device.destroy).not.toHaveBeenCalled();
  });
  it('rolls back allocations when a late stage has invalid weights', async () => {
    const { ctx, destroy } = fixture();
    await expect(
      HighresRefinement.create(ctx, {
        ...weights,
        stages: [stage(3), stage(5), { ...stage(4), output: data(1) }],
      }),
    ).rejects.toThrow();
    const n = destroy.mock.calls.length;
    expect(n).toBeGreaterThan(0);
    ctx.dispose();
    expect(destroy).toHaveBeenCalledTimes(n);
  });
});
