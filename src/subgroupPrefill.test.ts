import { afterEach, describe, expect, it, vi } from 'vitest';
import { ComputeContext } from './device';
import { SUBGROUP_MATRIX_FEATURE, supportsSubgroupMatrix } from './subgroupMatrix';
import { SubgroupPrefillWorkspace } from './subgroupPrefill';

const features = new Set([SUBGROUP_MATRIX_FEATURE, 'shader-f16']);
const info = {
  subgroupMinSize: 32,
  subgroupMaxSize: 32,
  subgroupMatrixConfigs: [
    { M: 16, N: 16, K: 16, componentType: 'f16', resultComponentType: 'f32' },
  ],
} as unknown as GPUAdapterInfo;
function fixture() {
  vi.stubGlobal('GPUBufferUsage', { STORAGE: 128, COPY_DST: 8 });
  const device = {
    features,
    adapterInfo: info,
    limits: {
      maxBufferSize: 2 ** 24,
      maxStorageBufferBindingSize: 2 ** 24,
      maxComputeWorkgroupsPerDimension: 65535,
    },
    lost: new Promise(() => {}),
    createBuffer: vi.fn(({ size, usage }: GPUBufferDescriptor) => ({
      size,
      usage,
      destroy: vi.fn(),
    })),
    createShaderModule: vi.fn(),
    createComputePipelineAsync: vi.fn(async () => ({ getBindGroupLayout: () => ({}) })),
    createBindGroup: vi.fn(() => ({})),
  } as unknown as GPUDevice;
  const ctx = new ComputeContext(device);
  const alloc = (bytes: number) => ctx.allocate(bytes, GPUBufferUsage.STORAGE);
  const dispatchWorkgroups = vi.fn();
  const pass = {
    setPipeline: vi.fn(),
    setBindGroup: vi.fn(),
    dispatchWorkgroups,
  } as unknown as GPUComputePassEncoder;
  return { ctx, device, alloc, pass, dispatchWorkgroups };
}
afterEach(() => vi.unstubAllGlobals());
describe('compensated subgroup prefill', () => {
  it('requires explicit half matrix support and fixed subgroup width', () => {
    expect(supportsSubgroupMatrix(features, info)).toBe(false);
    expect(supportsSubgroupMatrix(new Set([...features, 'subgroups']), info)).toBe(true);
    expect(
      supportsSubgroupMatrix(features, info, { accumulator: 'f16', requireSubgroups: false }),
    ).toBe(false);
    const halfOnly = {
      ...info,
      subgroupMatrixConfigs: [
        { M: 16, N: 16, K: 16, componentType: 'f16', resultComponentType: 'f16' },
      ],
    };
    expect(
      supportsSubgroupMatrix(features, halfOnly, { accumulator: 'f16', requireSubgroups: false }),
    ).toBe(true);
    expect(supportsSubgroupMatrix(features, halfOnly, { requireSubgroups: false })).toBe(false);
    expect(supportsSubgroupMatrix(features, info, { requireSubgroups: false })).toBe(true);
    expect(supportsSubgroupMatrix(new Set(['shader-f16']), info, { requireSubgroups: false })).toBe(
      false,
    );
    expect(
      supportsSubgroupMatrix(
        features,
        { ...info, subgroupMinSize: 16 },
        { requireSubgroups: false },
      ),
    ).toBe(false);
    expect(
      supportsSubgroupMatrix(
        features,
        {
          ...info,
          subgroupMatrixConfigs: [],
        } as GPUAdapterInfo,
        { requireSubgroups: false },
      ),
    ).toBe(false);
  });
  it('binds bounded reusable packing and tail storage and borrows exact boundaries', async () => {
    const { ctx, device, alloc, pass, dispatchWorkgroups } = fixture();
    const workspace = SubgroupPrefillWorkspace.create(ctx, 33, 64);
    expect(workspace.allocatedBytes).toBe(48 * 64 * 8);
    const shape = { inputSize: 32, outputSize: 64 };
    const w = alloc(32 * 64 * 2),
      x = alloc(17 * 32 * 4),
      y = alloc(17 * 64 * 4);
    const encode = await workspace.prepare(shape, 17, w, x, y);
    const matrix = vi
      .mocked(device.createShaderModule)
      .mock.calls.map(([descriptor]) => descriptor.code)
      .find((code) => code.includes('subgroupMatrixMultiplyAccumulate'));
    expect(matrix).toContain('subgroupMatrixLoad<L, row_major>');
    expect(matrix).toContain('subgroupMatrixLoad<R, col_major>');
    expect(matrix).toContain('subgroupMatrixStore<row_major>');
    expect(matrix).not.toMatch(/subgroupMatrixLoad<\w+>\(|subgroupMatrixStore\(/);
    await expect(workspace.prepare(shape, 17, w, x, x)).rejects.toThrow('buffers');
    encode(pass);
    expect(dispatchWorkgroups.mock.calls).toEqual([[8], [4, 2], [9]]);
    const bindings = vi.mocked(device.createBindGroup).mock.calls[0][0].entries;
    expect(Array.from(bindings)[1].resource).toMatchObject({ size: 32 * 32 * 4 });
    const aligned = await workspace.prepare(shape, 16, w, alloc(16 * 32 * 4), alloc(16 * 64 * 4));
    aligned(pass);
    expect(dispatchWorkgroups.mock.calls.slice(3)).toEqual([[4], [4, 1]]);
    const bytes = ctx.allocatedBytes;
    workspace.dispose();
    workspace.dispose();
    expect(ctx.allocatedBytes).toBe(bytes - 48 * 64 * 8);
    expect(() => encode(pass)).toThrow('lifetime');
    expect([w, x, y].every((v) => ctx.owns(v))).toBe(true);
    ctx.dispose();
  });
  it('rolls back partial allocation failure', () => {
    const { ctx, device } = fixture();
    vi.mocked(device.createBuffer)
      .mockImplementationOnce(
        ({ size, usage }) => ({ size, usage, destroy: vi.fn() }) as unknown as GPUBuffer,
      )
      .mockImplementationOnce(() => {
        throw new Error('allocation failed');
      });
    expect(() => SubgroupPrefillWorkspace.create(ctx, 33, 64)).toThrow('allocation failed');
    expect(ctx.allocatedBytes).toBe(0);
    ctx.dispose();
  });
});
