import { afterEach, describe, expect, it, vi } from 'vitest';
import { ComputeContext } from './device';
import {
  prepareSpatialConvolution,
  spatialConvolutionLayout,
  spatialConvolutionShader,
} from './spatialConvolution';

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
  const buffer = (n: number) => ctx.allocate(n * 4, GPUBufferUsage.STORAGE);
  return { ctx, buffer, pass, dispatchWorkgroups, compile };
}
afterEach(() => vi.unstubAllGlobals());

describe('spatial convolution', () => {
  const shape = {
    height: 7,
    width: 11,
    inputChannels: 3,
    outputChannels: 17,
    kind: 'conv3x3' as const,
  };
  it('preserves OIHW and IOHW element counts and doubles the transposed geometry', () => {
    expect(spatialConvolutionLayout(shape)).toEqual({
      input: 231,
      output: 1309,
      weights: 459,
      height: 7,
      width: 11,
    });
    const transposed = { ...shape, kind: 'transpose4x4s2' as const };
    expect(spatialConvolutionLayout(transposed)).toEqual({
      input: 231,
      output: 5236,
      weights: 816,
      height: 14,
      width: 22,
    });
    expect(spatialConvolutionShader(transposed, true)).toContain(
      'weight[((input*N+channel)*4u+ky)*4u+kx]',
    );
    expect(spatialConvolutionShader(shape, false)).not.toContain('bias[channel]');
  });
  it('binds only caller-owned buffers and dispatches four independent transposed phases', async () => {
    const { ctx, buffer, pass, dispatchWorkgroups } = fixture();
    const transposed = { ...shape, kind: 'transpose4x4s2' as const };
    const { input, output, weights } = spatialConvolutionLayout(transposed);
    const bind = await prepareSpatialConvolution(ctx, transposed, true);
    const x = buffer(input),
      w = buffer(weights),
      y = buffer(output),
      bias = buffer(17);
    expect(() => bind([x, w, x, bias])).toThrow();
    expect(() => bind([x, w, y, buffer(16)])).toThrow();
    const encode = bind([x, w, y, bias]);
    encode(pass);
    expect(dispatchWorkgroups).toHaveBeenCalledWith(2, 8);
    ctx.release(w);
    expect(() => encode(pass)).toThrow();
    ctx.dispose();
  });
  it('handles odd stride-two geometry and CRD shuffle weights and bias', async () => {
    const { ctx, buffer, pass, dispatchWorkgroups } = fixture();
    const stride = { ...shape, kind: 'conv3x3s2' as const };
    expect(spatialConvolutionLayout(stride)).toEqual({
      input: 231,
      output: 408,
      weights: 459,
      height: 4,
      width: 6,
    });
    const layout = spatialConvolutionLayout(stride);
    (await prepareSpatialConvolution(ctx, stride))([
      buffer(layout.input),
      buffer(layout.weights),
      buffer(layout.output),
    ])(pass);
    expect(dispatchWorkgroups).toHaveBeenLastCalledWith(1, 2);
    const shuffle = { ...shape, kind: 'shuffle3x3gelu' as const };
    const sh = spatialConvolutionLayout(shuffle);
    expect(sh).toEqual({ input: 231, output: 5236, weights: 1836, height: 14, width: 22 });
    const bind = await prepareSpatialConvolution(ctx, shuffle, true);
    const x = buffer(sh.input),
      w = buffer(sh.weights),
      y = buffer(sh.output);
    expect(() => bind([x, w, y, buffer(17)])).toThrow();
    bind([x, w, y, buffer(68)])(pass);
    expect(dispatchWorkgroups).toHaveBeenLastCalledWith(2, 5);
    expect(spatialConvolutionShader(shuffle, true)).toContain('erfApprox(v*');
    ctx.dispose();
  });
  it('rejects invalid dimensions or unsupported geometry before compiling', async () => {
    const { ctx, compile } = fixture();
    await expect(prepareSpatialConvolution(ctx, { ...shape, width: 0 })).rejects.toThrow();
    await expect(prepareSpatialConvolution(ctx, { ...shape, height: 1e10 })).rejects.toThrow();
    await expect(
      prepareSpatialConvolution(ctx, { ...shape, width: 1024, height: 1024 }),
    ).rejects.toThrow('limits');
    expect(compile).not.toHaveBeenCalled();
    ctx.dispose();
  });
});
