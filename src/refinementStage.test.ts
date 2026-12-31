import { afterEach, describe, expect, it, vi } from 'vitest';
import { ComputeContext } from './device';
import { groupNormWorkspaceSizes } from './groupNorm';
import { RefinementStage, type RefinementStageWeights } from './refinementStage';

function fixture() {
  vi.stubGlobal('GPUBufferUsage', { STORAGE: 128, COPY_DST: 8 });
  const destroy = vi.fn();
  const device = {
    limits: {
      maxBufferSize: 1048576,
      maxStorageBufferBindingSize: 1048576,
      maxComputeWorkgroupsPerDimension: 65535,
      maxComputeInvocationsPerWorkgroup: 256,
      maxComputeWorkgroupSizeX: 256,
      maxComputeWorkgroupSizeY: 256,
      maxComputeWorkgroupStorageSize: 16384,
      maxStorageBuffersPerShaderStage: 8,
    },
    lost: new Promise(() => {}),
    createBuffer: ({ size, usage }: GPUBufferDescriptor) => ({ size, usage, destroy }),
    createShaderModule: vi.fn(),
    createComputePipelineAsync: vi.fn(async () => ({ getBindGroupLayout: () => ({}) })),
    createBindGroup: vi.fn(),
    queue: { writeBuffer: vi.fn() },
    destroy: vi.fn(),
  } as unknown as GPUDevice;
  const ctx = new ComputeContext(device);
  const dispatchWorkgroups = vi.fn();
  const pass = {
    dispatchWorkgroups,
    setPipeline: vi.fn(),
    setBindGroup: vi.fn(),
  } as unknown as GPUComputePassEncoder;
  const buffer = (n: number) => ctx.allocate(n * 4, GPUBufferUsage.STORAGE);
  return { ctx, buffer, pass, dispatchWorkgroups, destroy, device };
}
afterEach(() => vi.unstubAllGlobals());
const shape = { height: 3, width: 5, channels: 4, groups: 2, epsilon: 1e-5, branches: 3 };
const data = (n: number) => new ArrayBuffer(n * 4);
const norm = () => ({ scale: data(4), bias: data(4) });
const block = () => ({
  norm1: norm(),
  norm2: norm(),
  conv1: data(4 * 4 * 9),
  conv2: data(4 * 4 * 9),
});
const weights: RefinementStageWeights = {
  fuse: data(3 * 4 * 4),
  blocks: [block(), block()],
  output: data(4),
  outputBias: data(1),
};

describe('refinement stage', () => {
  it('composes two residual blocks with shared scratch and borrows external buffers', async () => {
    const { ctx, buffer, pass, dispatchWorkgroups, device } = fixture();
    const stage = await RefinementStage.create(ctx, shape, weights);
    const buffers = {
      branches: [buffer(60), buffer(60), buffer(60)],
      scale: buffer(4),
      bias: buffer(4),
      baseLogits: buffer(15),
      features: buffer(60),
      logits: buffer(15),
    };
    expect(() => stage.prepare({ ...buffers, features: buffers.branches[0] })).toThrow('alias');
    expect(() => stage.prepare({ ...buffers, branches: buffers.branches.slice(0, 2) })).toThrow(
      'branch count',
    );
    const encode = stage.prepare(buffers);
    encode(pass);
    encode(pass);
    // fuse, conditioning, two (norm x3, convolution, norm x3, convolution, residual), head, logit add.
    expect(dispatchWorkgroups).toHaveBeenCalledTimes(44);
    stage.dispose();
    stage.dispose();
    expect(() => encode(pass)).toThrow('disposed');
    expect(
      [
        ...buffers.branches,
        buffers.features,
        buffers.logits,
        buffers.baseLogits,
        buffers.scale,
        buffers.bias,
      ].every((b) => ctx.owns(b)),
    ).toBe(true);
    ctx.dispose();
    expect(device.destroy).not.toHaveBeenCalled();
  });
  it('consumes only explicitly selected branches after fusion and borrows scratch', async () => {
    const { ctx, buffer, pass, device } = fixture();
    const sizes = groupNormWorkspaceSizes(shape);
    const scratch = {
      fused: buffer(60),
      partial: buffer(sizes.partial / 4),
      stats: buffer(sizes.stats / 4),
      consumeBranches: [0, 2] as const,
    };
    const externalBytes = ctx.allocatedBytes;
    await expect(
      RefinementStage.create(ctx, shape, weights, { ...scratch, consumeBranches: [0, 0] }),
    ).rejects.toThrow('scratch');
    await expect(
      RefinementStage.create(ctx, shape, weights, { ...scratch, consumeBranches: [0, 3] }),
    ).rejects.toThrow('scratch');
    const stage = await RefinementStage.create(ctx, shape, weights, scratch);
    const b = {
      branches: [buffer(60), buffer(60), buffer(60)],
      scale: buffer(4),
      bias: buffer(4),
      baseLogits: buffer(15),
      features: buffer(60),
      logits: buffer(15),
    };
    expect(() => stage.prepare({ ...b, features: scratch.fused })).toThrow('alias');
    const encode = stage.prepare(b);
    const groups = vi
      .mocked(device.createBindGroup)
      .mock.calls.map(([d]) => d.entries as GPUBindGroupEntry[]);
    // Fused projection must read all branches into a separate output before
    // affine writes to the first consumable branch.
    expect(groups[0].slice(0, 3).map((e) => (e.resource as GPUBufferBinding).buffer)).toEqual(
      b.branches,
    );
    expect((groups[1][3].resource as GPUBufferBinding).buffer).toBe(b.branches[0]);
    encode(pass);
    stage.dispose();
    expect(
      [scratch.fused, scratch.partial, scratch.stats, ...b.branches].every((v) => ctx.owns(v)),
    ).toBe(true);
    [...b.branches, b.scale, b.bias, b.baseLogits, b.features, b.logits].forEach((v) =>
      ctx.release(v),
    );
    expect(ctx.allocatedBytes).toBe(externalBytes);
    ctx.dispose();
  });
  it('releases partial allocations on invalid weights', async () => {
    const { ctx, destroy, device } = fixture();
    await expect(
      RefinementStage.create(ctx, shape, {
        ...weights,
        blocks: [block(), { ...block(), conv2: data(1) }],
      }),
    ).rejects.toThrow('weights');
    expect(destroy).toHaveBeenCalled();
    const released = destroy.mock.calls.length;
    ctx.dispose();
    expect(destroy).toHaveBeenCalledTimes(released);
    expect(device.destroy).not.toHaveBeenCalled();
  });
});
