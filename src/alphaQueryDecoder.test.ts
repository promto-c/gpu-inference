import { afterEach, describe, expect, it, vi } from 'vitest';
import { ComputeContext } from './device';
import {
  AlphaQueryDecoder,
  prepareDeformableQuery,
  type AlphaQueryWeights,
} from './alphaQueryDecoder';

function fixture(bindings = 8) {
  vi.stubGlobal('GPUBufferUsage', { STORAGE: 128, COPY_DST: 8 });
  const destroy = vi.fn(),
    dispatchWorkgroups = vi.fn(),
    compile = vi.fn(async () => ({ getBindGroupLayout: () => ({}) }));
  const device = {
    limits: {
      maxBufferSize: 4194304,
      maxStorageBufferBindingSize: 4194304,
      maxComputeWorkgroupsPerDimension: 65535,
      maxComputeInvocationsPerWorkgroup: 256,
      maxComputeWorkgroupSizeX: 256,
      maxComputeWorkgroupSizeY: 256,
      maxComputeWorkgroupStorageSize: 16384,
      maxStorageBuffersPerShaderStage: bindings,
    },
    lost: new Promise(() => {}),
    createBuffer: vi.fn(({ size, usage }: GPUBufferDescriptor) => ({ size, usage, destroy })),
    createShaderModule: vi.fn(),
    createComputePipelineAsync: compile,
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
  return { ctx, device, destroy, buffer, pass, dispatchWorkgroups, compile };
}
afterEach(() => vi.unstubAllGlobals());
const affine = (k: number, n: number) => ({
  weight: new ArrayBuffer(k * n * 4),
  bias: new ArrayBuffer(n * 4),
});
const layer = () => ({
  selfValue: affine(192, 192),
  selfOutput: affine(192, 192),
  value: affine(192, 192),
  offsets: affine(192, 256),
  attention: affine(192, 128),
  output: affine(192, 192),
  norm1: affine(1, 192),
  norm2: affine(1, 192),
  norm3: affine(1, 192),
  up: affine(192, 768),
  down: affine(768, 192),
});
const weights: AlphaQueryWeights = {
  content: affine(2048, 192),
  contentNorm: affine(1, 192),
  positionUp: affine(256, 192),
  positionDown: affine(192, 192),
  positionNorm: affine(1, 192),
  layers: Array.from({ length: 6 }, layer),
};

describe('alpha query decoder', () => {
  it('validates four planar levels and eight storage bindings', async () => {
    const { ctx, buffer, pass, dispatchWorkgroups } = fixture();
    const bind = await prepareDeformableQuery(ctx, 3, 5, 8, 24, 4);
    const values = Array.from({ length: 4 }, () => buffer(15 * 192));
    const offsets = buffer(256),
      attention = buffer(128),
      box = buffer(4),
      out = buffer(192);
    expect(() => bind([...values, offsets, attention, box, values[0]])).toThrow('alias');
    bind([...values, offsets, attention, box, out])(pass);
    expect(dispatchWorkgroups).toHaveBeenCalledWith(2, 1);
    ctx.dispose();
    const small = fixture(7);
    await expect(prepareDeformableQuery(small.ctx, 3, 5, 8, 24, 4)).rejects.toThrow(
      'binding limits',
    );
    expect(small.compile).not.toHaveBeenCalled();
    small.ctx.dispose();
  });
  it('encodes six layers with shared scratch and optional layer taps', async () => {
    const { ctx, buffer, pass, dispatchWorkgroups, device } = fixture();
    const decoder = await AlphaQueryDecoder.create(ctx, 3, 5, weights);
    const b = {
      memory: Array.from({ length: 4 }, () => buffer(15 * 192)),
      content: buffer(2048),
      fourier: buffer(256),
      box: buffer(4),
      query: buffer(192),
      layerOutputs: Array.from({ length: 6 }, () => buffer(192)),
    };
    expect(() => decoder.prepare({ ...b, query: b.layerOutputs[0] })).toThrow('alias');
    expect(() => decoder.prepare({ ...b, layerOutputs: [] })).toThrow('count');
    const encode = decoder.prepare(b);
    encode(pass);
    expect(dispatchWorkgroups).toHaveBeenCalledTimes(126);
    decoder.dispose();
    decoder.dispose();
    expect(() => encode(pass)).toThrow('disposed');
    expect(
      [...b.memory, b.content, b.fourier, b.box, b.query, ...b.layerOutputs].every((v) =>
        ctx.owns(v),
      ),
    ).toBe(true);
    ctx.dispose();
    expect(device.destroy).not.toHaveBeenCalled();
  });
  it('rolls back partially loaded weights', async () => {
    const { ctx, destroy } = fixture();
    await expect(
      AlphaQueryDecoder.create(ctx, 3, 5, {
        ...weights,
        layers: [...weights.layers.slice(0, 5), { ...layer(), down: affine(1, 192) }],
      }),
    ).rejects.toThrow();
    const released = destroy.mock.calls.length;
    expect(released).toBeGreaterThan(0);
    ctx.dispose();
    expect(destroy).toHaveBeenCalledTimes(released);
  });
});
