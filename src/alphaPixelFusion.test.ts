import { afterEach, describe, expect, it, vi } from 'vitest';
import { ComputeContext } from './device';
import { AlphaActivationWorkspace } from './alphaActivationWorkspace';
import {
  AlphaPixelFusion,
  preparePixelFusionResize,
  type AlphaPixelFusionWeights,
} from './alphaPixelFusion';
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
const affine = (k: number, n: number) => ({ weight: data(k * n), bias: data(n) });
const cn = (k: number, n: number) => ({ conv: data(k * n * 9), norm: affine(1, n) });
const weights: AlphaPixelFusionWeights = {
  lateral: Array.from({ length: 4 }, () => data(192 * 192)),
  fpn: Array.from({ length: 3 }, () => cn(192, 192)),
  shuffle: [affine(192 * 9, 768), affine(192 * 9, 256)],
  cnn: [cn(3, 128), cn(128, 64)],
  fpnProjection: data(64 * 64),
  cnnProjection: data(64 * 64),
  smoothNorm: affine(1, 64),
  smoothConv: data(64 * 64 * 9),
  residualShuffle: affine(64 * 9, 256),
  maskUp: affine(192, 192),
  maskDown: affine(192, 65),
};
describe('alpha pixel fusion', () => {
  it('binds exact rectangular-to-square pooling and interpolation', async () => {
    const { ctx, buffer, pass, dispatchWorkgroups } = fixture();
    const bind = await preparePixelFusionResize(ctx);
    const x = buffer(64 * 168 * 312),
      y = buffer(64 * 256 * 256);
    expect(() => bind([y, x])).toThrow();
    bind([x, y])(pass);
    expect(dispatchWorkgroups).toHaveBeenCalledWith(512, 64);
    ctx.dispose();
  });
  it.each([
    [56, 56],
    [74, 42],
    [36, 86],
  ] as const)('binds and dispatches the rectangular fusion for %i x %i', async (h, w) => {
    const { ctx, buffer, pass, dispatchWorkgroups } = fixture();
    const resize = await preparePixelFusionResize(ctx, [h, w]);
    resize([buffer(64 * h * w * 16), buffer(64 * 256 * 256)])(pass);
    expect(dispatchWorkgroups).toHaveBeenLastCalledWith(512, 64);
    const fusion = await AlphaPixelFusion.create(ctx, weights, undefined, [h, w]);
    const b = {
      memory: Array.from({ length: 4 }, () => buffer(192 * h * w)),
      rgb: buffer(3 * 1024 * 1024),
      query: buffer(192),
      features: buffer(64 * 512 * 512),
      logits: buffer(512 * 512),
    };
    dispatchWorkgroups.mockClear();
    fusion.prepare(b)(pass);
    expect(dispatchWorkgroups).toHaveBeenCalledTimes(43);
    fusion.dispose();
    ctx.dispose();
  });
  it('encodes the entire fusion and predictor with borrowed boundaries', async () => {
    const { ctx, buffer, pass, dispatchWorkgroups, device } = fixture();
    const fusion = await AlphaPixelFusion.create(ctx, weights);
    const b = {
      memory: Array.from({ length: 4 }, () => buffer(192 * 42 * 78)),
      rgb: buffer(3 * 1024 * 1024),
      query: buffer(192),
      features: buffer(64 * 512 * 512),
      logits: buffer(512 * 512),
    };
    expect(() => fusion.prepare({ ...b, logits: b.features })).toThrow('alias');
    const encode = fusion.prepare(b);
    encode(pass);
    expect(dispatchWorkgroups).toHaveBeenCalledTimes(43);
    fusion.dispose();
    fusion.dispose();
    expect(() => encode(pass)).toThrow('disposed');
    expect([...b.memory, b.rgb, b.query, b.features, b.logits].every((x) => ctx.owns(x))).toBe(
      true,
    );
    ctx.dispose();
    expect(device.destroy).not.toHaveBeenCalled();
  });
  it('borrows shared slots without allocating private feature maps', async () => {
    const { ctx, buffer, pass, dispatchWorkgroups } = fixture();
    const workspace = AlphaActivationWorkspace.create(ctx);
    const workspaceBytes = ctx.allocatedBytes;
    const fusion = await AlphaPixelFusion.create(ctx, weights, workspace);
    expect(ctx.allocatedBytes - workspaceBytes).toBeLessThan(20_000_000);
    const b = {
      memory: Array.from({ length: 4 }, () => buffer(192 * 42 * 78)),
      rgb: buffer(3 * 1024 * 1024),
      query: buffer(192),
      features: buffer(64 * 512 * 512),
      logits: buffer(512 * 512),
    };
    const boundaryBytes = [...b.memory, b.rgb, b.query, b.features, b.logits].reduce(
      (n, v) => n + v.size,
      0,
    );
    const encode = fusion.prepare(b);
    encode(pass);
    encode(pass);
    expect(dispatchWorkgroups).toHaveBeenCalledTimes(86);
    expect(() =>
      fusion.prepare({ ...b, features: workspace.view(0, 64 * 512 * 512).buffer }),
    ).toThrow('alias');
    fusion.dispose();
    expect(ctx.allocatedBytes).toBe(workspaceBytes + boundaryBytes);
    workspace.dispose();
    expect(ctx.allocatedBytes).toBe(boundaryBytes);
    ctx.dispose();
  });
  it('rolls back resources on a late invalid weight', async () => {
    const { ctx, destroy } = fixture();
    await expect(
      AlphaPixelFusion.create(ctx, { ...weights, maskDown: affine(1, 65) }),
    ).rejects.toThrow();
    const n = destroy.mock.calls.length;
    expect(n).toBeGreaterThan(0);
    ctx.dispose();
    expect(destroy).toHaveBeenCalledTimes(n);
  });
});
