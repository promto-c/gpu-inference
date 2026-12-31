import { afterEach, describe, expect, it, vi } from 'vitest';
import { ComputeContext } from './device';
import { prepareFixedOperation } from './fixedOperation';
import { StorageView } from './storageView';
import { AlphaActivationWorkspace } from './alphaActivationWorkspace';

function fixture() {
  vi.stubGlobal('GPUBufferUsage', { STORAGE: 128 });
  const device = {
    limits: {
      maxBufferSize: 268435456,
      maxStorageBufferBindingSize: 268435456,
      maxComputeWorkgroupsPerDimension: 65535,
      maxComputeInvocationsPerWorkgroup: 256,
      maxComputeWorkgroupSizeX: 256,
      maxComputeWorkgroupStorageSize: 16384,
    },
    lost: new Promise(() => {}),
    createBuffer: vi.fn(({ size, usage }: GPUBufferDescriptor) => ({
      size,
      usage,
      destroy: vi.fn(),
    })),
    createShaderModule: vi.fn(),
    createComputePipelineAsync: vi.fn(async () => ({ getBindGroupLayout: () => ({}) })),
    createBindGroup: vi.fn(),
  } as unknown as GPUDevice;
  return { ctx: new ComputeContext(device), device };
}
afterEach(() => vi.unstubAllGlobals());
describe('bounded activation views', () => {
  it('binds only the exact prefix and rejects underlying aliases and released storage', async () => {
    const { ctx, device } = fixture();
    const a = ctx.allocate(64, GPUBufferUsage.STORAGE),
      b = ctx.allocate(64, GPUBufferUsage.STORAGE);
    const bind = await prepareFixedOperation(ctx, 'fixture', [4, 8], [1, 1]);
    const av = new StorageView(a, 16),
      bv = new StorageView(b, 32);
    expect(() => new StorageView(a, 68)).toThrow('size');
    expect(() => new StorageView(a, 3)).toThrow('size');
    expect(() => bind([a, bv])).toThrow('shape');
    expect(() => bind([av, new StorageView(a, 32)])).toThrow('alias');
    const encode = bind([av, bv]);
    expect(vi.mocked(device.createBindGroup).mock.calls[0][0].entries).toEqual([
      { binding: 0, resource: { buffer: a, size: 16 } },
      { binding: 1, resource: { buffer: b, size: 32 } },
    ]);
    ctx.release(a);
    expect(() => encode({} as GPUComputePassEncoder)).toThrow('ownership');
    ctx.dispose();
  });
  it('owns seven reusable slots with bounded views and idempotent release', () => {
    const { ctx } = fixture();
    const workspace = AlphaActivationWorkspace.create(ctx);
    const other = new ComputeContext(ctx.device);
    expect(() => workspace.assertContext(other)).toThrow('ownership');
    other.dispose();
    expect(ctx.allocatedBytes).toBe(48 * 4 * (6 * 1024 ** 2 + 512 ** 2));
    const small = workspace.view(0, 48 * 256 ** 2),
      large = workspace.view(0, 48 * 1024 ** 2);
    expect(small.buffer).toBe(large.buffer);
    expect(small.size).toBe(48 * 256 ** 2 * 4);
    expect(() => workspace.view(6, 48 * 1024 ** 2)).toThrow('size');
    workspace.dispose();
    workspace.dispose();
    expect(ctx.allocatedBytes).toBe(0);
    expect(() => workspace.view(0, 1)).toThrow('slot');
    ctx.dispose();
  });
  it('rolls back partial workspace allocations', () => {
    const { ctx, device } = fixture();
    vi.mocked(device.createBuffer)
      .mockImplementationOnce(
        ({ size, usage }) => ({ size, usage, destroy: vi.fn() }) as unknown as GPUBuffer,
      )
      .mockImplementationOnce(() => {
        throw new Error('Allocation failed');
      });
    expect(() => AlphaActivationWorkspace.create(ctx)).toThrow('Allocation failed');
    expect(ctx.allocatedBytes).toBe(0);
    ctx.dispose();
  });
});
