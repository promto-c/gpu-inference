import { afterEach, describe, expect, it, vi } from 'vitest';
import { ComputeContext } from './device';
import { SpatialProjection, spatialProjectionShader } from './spatialProjection';

function fixture() {
  vi.stubGlobal('GPUBufferUsage', { STORAGE: 128, COPY_SRC: 4, COPY_DST: 8 });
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
    createComputePipelineAsync: vi.fn(async () => ({ getBindGroupLayout: () => ({}) })),
    createShaderModule: vi.fn(),
    createBindGroup: vi.fn(),
    queue: { writeBuffer: vi.fn() },
    destroy: vi.fn(),
  } as unknown as GPUDevice;
  const ctx = new ComputeContext(device);
  const pass = {
    setPipeline: vi.fn(),
    setBindGroup: vi.fn(),
    dispatchWorkgroups,
  } as unknown as GPUComputePassEncoder;
  return { device, ctx, destroy, pass, dispatchWorkgroups };
}
afterEach(() => vi.unstubAllGlobals());

describe('spatial projection', () => {
  const shape = { height: 3, width: 11, inputChannels: [3, 5], outputChannels: 17 };
  it('handles partial pixel, input-channel and output-channel tiles with direct planar indexing', () => {
    const code = spatialProjectionShader(shape, true);
    expect(code).toContain('if(channel<3u)');
    expect(code).toContain('x1[(channel-3u)*P+pixel]');
    expect(code).toContain('if(p<P && c<K)');
    expect(code).toContain('if(pixel<P && channel<N)');
    expect(code).toContain('+bias[channel]');
  });
  it('borrows activations and owns only weight and bias buffers', async () => {
    const { ctx, device, pass, dispatchWorkgroups, destroy } = fixture();
    const projection = await SpatialProjection.create(
      ctx,
      shape,
      new ArrayBuffer(8 * 17 * 4),
      new ArrayBuffer(17 * 4),
    );
    const inputs = [3, 5].map((c) => ctx.allocate(33 * c * 4, GPUBufferUsage.STORAGE));
    const output = ctx.allocate(33 * 17 * 4, GPUBufferUsage.STORAGE);
    const encode = projection.prepare(inputs, output);
    encode(pass);
    expect(dispatchWorkgroups).toHaveBeenCalledWith(2, 2);
    expect(() => projection.prepare([inputs[0], inputs[0]], output)).toThrow('alias');
    projection.dispose();
    projection.dispose();
    expect(destroy).toHaveBeenCalledTimes(2);
    expect(inputs.every((b) => ctx.owns(b))).toBe(true);
    expect(ctx.owns(output)).toBe(true);
    expect(() => encode(pass)).toThrow('disposed');
    ctx.dispose();
    expect(device.destroy).not.toHaveBeenCalled();
  });
  it('rejects malformed shapes, weights and adapter limits before allocating', async () => {
    const { ctx, device } = fixture();
    await expect(
      SpatialProjection.create(ctx, { ...shape, inputChannels: [] }, new ArrayBuffer(4)),
    ).rejects.toThrow('geometry');
    await expect(SpatialProjection.create(ctx, shape, new ArrayBuffer(4))).rejects.toThrow(
      'weights',
    );
    await expect(
      SpatialProjection.create(ctx, shape, new Float32Array(8 * 17).fill(NaN).buffer),
    ).rejects.toThrow('weights');
    await expect(
      SpatialProjection.create(
        ctx,
        { ...shape, height: 1024, width: 1024 },
        new ArrayBuffer(8 * 17 * 4),
      ),
    ).rejects.toThrow('limits');
    expect(device.createBuffer).not.toHaveBeenCalled();
    ctx.dispose();
  });
});
