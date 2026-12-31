import { afterEach, describe, expect, it, vi } from 'vitest';
import { ComputeContext } from './device';
import {
  AlphaMemoryEncoder,
  prepareSpatialTokenMix,
  type AlphaMemoryWeights,
} from './alphaMemoryEncoder';

function fixture() {
  vi.stubGlobal('GPUBufferUsage', { STORAGE: 128, COPY_DST: 8 });
  const destroy = vi.fn(),
    dispatchWorkgroups = vi.fn();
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
const shape = { height: 3, width: 5, inputChannels: 64, channels: 32, intermediate: 64, groups: 8 };
const data = (n: number) => new ArrayBuffer(n * 4);
const affine = (k: number, n: number) => ({ weight: data(k * n), bias: data(n) });
const weights: AlphaMemoryWeights = {
  inputs: Array.from({ length: 4 }, () => ({
    projection: data(64 * 32),
    norm: affine(1, 32),
    position: data(15 * 32),
  })),
  layers: Array.from({ length: 3 }, () => ({
    depthwise: data(32 * 9),
    pointwise: data(32 * 32),
    norm1: affine(1, 32),
    norm2: affine(1, 32),
    up: affine(32, 64),
    down: affine(64, 32),
  })),
};

describe('alpha visual memory encoder', () => {
  it('binds spatial mixing with rectangular geometry and rejects aliases', async () => {
    const { ctx, buffer, pass, dispatchWorkgroups } = fixture();
    const bind = await prepareSpatialTokenMix(ctx, 3, 5, 32);
    const x = buffer(480),
      pos = buffer(480),
      w = buffer(288),
      y = buffer(480);
    expect(() => bind([x, pos, w, x])).toThrow('alias');
    bind([x, pos, w, y])(pass);
    expect(dispatchWorkgroups).toHaveBeenCalledWith(4, 1);
    ctx.dispose();
  });
  it('shares scratch and learned layers across all four levels without taking external ownership', async () => {
    const { ctx, buffer, pass, dispatchWorkgroups, device } = fixture();
    const encoder = await AlphaMemoryEncoder.create(ctx, shape, weights);
    const inputs = Array.from({ length: 4 }, () => buffer(15 * 64));
    const outputs = Array.from({ length: 4 }, () => buffer(15 * 32));
    expect(() => encoder.prepare(inputs, [outputs[0], outputs[0], outputs[2], outputs[3]])).toThrow(
      'alias',
    );
    const encode = encoder.prepare(inputs, outputs);
    encode(pass);
    expect(dispatchWorkgroups).toHaveBeenCalledTimes(120);
    encoder.dispose();
    encoder.dispose();
    expect(() => encode(pass)).toThrow('disposed');
    expect([...inputs, ...outputs].every((b) => ctx.owns(b))).toBe(true);
    ctx.dispose();
    expect(device.destroy).not.toHaveBeenCalled();
  });
  it('releases partially created resources when a late layer is invalid', async () => {
    const { ctx, destroy } = fixture();
    await expect(
      AlphaMemoryEncoder.create(ctx, shape, {
        ...weights,
        layers: [
          weights.layers[0],
          weights.layers[1],
          { ...weights.layers[2], depthwise: data(1) },
        ],
      }),
    ).rejects.toThrow('weights');
    const released = destroy.mock.calls.length;
    expect(released).toBeGreaterThan(0);
    ctx.dispose();
    expect(destroy).toHaveBeenCalledTimes(released);
  });
});
