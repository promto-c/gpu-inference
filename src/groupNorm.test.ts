import { afterEach, describe, expect, it, vi } from 'vitest';
import { ComputeContext } from './device';
import { groupNormWorkspaceSizes, prepareGroupNorm } from './groupNorm';

function fixture() {
  vi.stubGlobal('GPUBufferUsage', { STORAGE: 128 });
  const compile = vi.fn(async () => ({ getBindGroupLayout: () => ({}) }));
  const device = {
    limits: {
      maxBufferSize: 1048576,
      maxStorageBufferBindingSize: 1048576,
      maxComputeWorkgroupsPerDimension: 65535,
      maxComputeInvocationsPerWorkgroup: 256,
      maxComputeWorkgroupSizeX: 256,
      maxComputeWorkgroupStorageSize: 16384,
    },
    lost: new Promise(() => {}),
    createBuffer: ({ size, usage }: GPUBufferDescriptor) => ({ size, usage, destroy: vi.fn() }),
    createShaderModule: vi.fn(),
    createComputePipelineAsync: compile,
    createBindGroup: vi.fn(),
  } as unknown as GPUDevice;
  const ctx = new ComputeContext(device);
  const dispatchWorkgroups = vi.fn();
  const pass = {
    dispatchWorkgroups,
    setPipeline: vi.fn(),
    setBindGroup: vi.fn(),
  } as unknown as GPUComputePassEncoder;
  const buffer = (n: number) => ctx.allocate(n, GPUBufferUsage.STORAGE);
  return { ctx, buffer, pass, dispatchWorkgroups, compile };
}
afterEach(() => vi.unstubAllGlobals());

describe('group normalization', () => {
  const shape = { height: 33, width: 65, channels: 6, groups: 3, epsilon: 1e-5 };
  it('uses bounded statistics storage, including a partial final tile', () => {
    expect(groupNormWorkspaceSizes(shape)).toEqual({ partial: 48, stats: 24 });
    expect(
      groupNormWorkspaceSizes({
        height: 1024,
        width: 1024,
        channels: 48,
        groups: 24,
        epsilon: 1e-5,
      }),
    ).toEqual({ partial: 98304, stats: 192 });
  });
  it('encodes three ordered passes and rejects cross-pass aliases and released buffers', async () => {
    const { ctx, buffer, pass, dispatchWorkgroups } = fixture();
    const bind = await prepareGroupNorm(ctx, shape, 'gelu-erf');
    const bytes = 33 * 65 * 6 * 4;
    const x = buffer(bytes),
      y = buffer(bytes),
      scale = buffer(24),
      bias = buffer(24);
    const workspace = { partial: buffer(48), stats: buffer(24) };
    expect(() => bind(x, scale, bias, x, workspace)).toThrow('alias');
    expect(() => bind(x, scale, bias, y, { ...workspace, stats: scale })).toThrow('alias');
    const encode = bind(x, scale, bias, y, workspace);
    encode(pass);
    expect(dispatchWorkgroups.mock.calls).toEqual([
      [2, 3],
      [3, 1],
      [17, 6],
    ]);
    ctx.release(workspace.partial);
    expect(() => encode(pass)).toThrow();
    ctx.dispose();
  });
  it('rejects invalid shape and activation before compilation', async () => {
    const { ctx, compile } = fixture();
    for (const bad of [
      { ...shape, groups: 4 },
      { ...shape, epsilon: 0 },
      { ...shape, width: Infinity },
    ])
      await expect(prepareGroupNorm(ctx, bad)).rejects.toThrow('geometry');
    expect(compile).not.toHaveBeenCalled();
    ctx.dispose();
  });
});
