import { afterEach, describe, expect, it, vi } from 'vitest';
import { ComputeContext } from './device';
import {
  prepareRmsNorm,
  prepareRope,
  prepareSwiGlu,
  prepareAdd,
  prepareKvAppend,
  prepareCausalAttention,
  prepareLayerNorm,
  prepareVisionQkv,
  prepareVisionAttention,
} from './transformerOps';

function fixture() {
  vi.stubGlobal('GPUBufferUsage', { STORAGE: 128 });
  const createComputePipelineAsync = vi.fn(async () => ({ getBindGroupLayout: () => ({}) }));
  const createBindGroup = vi.fn(() => ({}));
  const device = {
    limits: {
      maxBufferSize: 2 ** 24,
      maxStorageBufferBindingSize: 2 ** 24,
      maxComputeInvocationsPerWorkgroup: 256,
      maxComputeWorkgroupSizeX: 256,
      maxComputeWorkgroupsPerDimension: 65535,
      maxComputeWorkgroupStorageSize: 16384,
    },
    lost: new Promise(() => {}),
    createBuffer: ({ size, usage }: GPUBufferDescriptor) => ({ size, usage, destroy: vi.fn() }),
    createComputePipelineAsync,
    createBindGroup,
    createShaderModule: ({ code }: { code: string }) => ({ code }),
  } as unknown as GPUDevice;
  const context = new ComputeContext(device);
  const buffer = (n: number) => context.allocate(n * 4, GPUBufferUsage.STORAGE);
  const pass = { setPipeline: vi.fn(), setBindGroup: vi.fn(), dispatchWorkgroups: vi.fn() };
  return {
    context,
    buffer,
    pass,
    encoder: pass as unknown as GPUComputePassEncoder,
    createComputePipelineAsync,
    createBindGroup,
  };
}
afterEach(() => vi.unstubAllGlobals());

describe('transformer operation contract', () => {
  it('rejects invalid dimensions, epsilon and RoPE shape', async () => {
    const { context, createComputePipelineAsync } = fixture();
    for (const epsilon of [0, -1, NaN, Infinity, 1e-100, 1e100])
      await expect(prepareRmsNorm(context, 1, 128, epsilon)).rejects.toThrow();
    await expect(prepareRope(context, 1, 16, 127)).rejects.toThrow();
    await expect(prepareSwiGlu(context, 0)).rejects.toThrow();
    expect(createComputePipelineAsync).not.toHaveBeenCalled();
    context.dispose();
  });
  it('binds once, validates ownership and rejects aliases and released buffers', async () => {
    const { context, buffer, encoder, pass, createBindGroup } = fixture();
    const bind = await prepareAdd(context, 32);
    const a = buffer(32),
      b = buffer(32),
      y = buffer(32);
    expect(() => bind([a, a, y])).toThrow();
    expect(() => bind([a, b, buffer(31)])).toThrow();
    const encode = bind([a, b, y]);
    encode(encoder);
    encode(encoder);
    expect(createBindGroup).toHaveBeenCalledTimes(1);
    expect(pass.dispatchWorkgroups).toHaveBeenCalledWith(1, 1);
    context.release(a);
    expect(() => encode(encoder)).toThrow();
    context.dispose();
  });
  it('validates cache ranges, grouped heads and shared memory', async () => {
    const { context } = fixture();
    const shape = { rows: 3, past: 7, capacity: 16, heads: 4, kvHeads: 2, dim: 128 };
    await expect(prepareKvAppend(context, { ...shape, past: -1 })).rejects.toThrow();
    await expect(prepareKvAppend(context, { ...shape, past: 14 })).rejects.toThrow();
    await expect(prepareCausalAttention(context, { ...shape, kvHeads: 3 })).rejects.toThrow();
    await expect(
      prepareCausalAttention(context, {
        ...shape,
        rows: 4000,
        past: 0,
        capacity: 4000,
        heads: 1,
        kvHeads: 1,
        dim: 2,
      }),
    ).rejects.toThrow('device limits');
    context.dispose();
  });
  it('dispatches a causal query per token/head and bounds the cache append', async () => {
    const { context, buffer, encoder, pass } = fixture();
    const shape = { rows: 3, past: 7, capacity: 16, heads: 4, kvHeads: 2, dim: 128 };
    const k = buffer(3 * 2 * 128),
      v = buffer(3 * 2 * 128),
      keys = buffer(16 * 2 * 128),
      values = buffer(16 * 2 * 128);
    const append = await prepareKvAppend(context, shape);
    append([k, v, keys, values])(encoder);
    expect(pass.dispatchWorkgroups).toHaveBeenLastCalledWith(6, 1);
    const attention = await prepareCausalAttention(context, shape);
    attention([buffer(3 * 4 * 128), keys, values, buffer(3 * 4 * 128)])(encoder);
    expect(pass.dispatchWorkgroups).toHaveBeenLastCalledWith(3, 4);
    context.dispose();
  });
});

describe('vision operation contract', () => {
  it('validates normalized dimensions, epsilon and rotary geometry', async () => {
    const { context, createComputePipelineAsync } = fixture();
    await expect(prepareLayerNorm(context, 3, 64, 0)).rejects.toThrow();
    await expect(prepareLayerNorm(context, 3, 64, Infinity)).rejects.toThrow();
    await expect(prepareVisionQkv(context, { rows: 3, heads: 2, dim: 31 })).rejects.toThrow();
    await expect(prepareVisionAttention(context, { rows: 3, heads: 2, dim: 31 })).rejects.toThrow();
    await expect(prepareVisionAttention(context, { rows: 3, heads: 2, dim: 128 })).rejects.toThrow(
      'device limits',
    );
    expect(createComputePipelineAsync).not.toHaveBeenCalled();
    context.dispose();
  });

  it('binds distinct QKV buffers and dispatches partial query/key tiles without a score matrix', async () => {
    const { context, buffer, encoder, pass } = fixture();
    const shape = { rows: 33, heads: 2, dim: 64 };
    const n = shape.rows * shape.heads * shape.dim;
    const q = buffer(n),
      k = buffer(n),
      v = buffer(n),
      y = buffer(n);
    const split = await prepareVisionQkv(context, shape);
    split([buffer(3 * n), buffer(33 * 64), buffer(33 * 64), q, k, v])(encoder);
    expect(pass.dispatchWorkgroups).toHaveBeenLastCalledWith(33, 1);
    const attention = await prepareVisionAttention(context, shape);
    expect(() => attention([q, k, v, q])).toThrow();
    attention([q, k, v, y])(encoder);
    const padded = await prepareVisionAttention(context, shape, 'padded');
    expect(() => padded([q, k, v, q])).toThrow();
    padded([q, k, v, y])(encoder);
    expect(pass.dispatchWorkgroups).toHaveBeenLastCalledWith(5, 2);
    const norm = await prepareLayerNorm(context, 33, 128, 1e-6);
    norm([q, buffer(128), buffer(128), y])(encoder);
    expect(pass.dispatchWorkgroups).toHaveBeenLastCalledWith(33, 1);
    context.dispose();
  });
});

describe('wide vision attention dispatch', () => {
  it('selects a 16-query tile for qualified 64-wide workloads and falls back for small shared memory', async () => {
    const { context, buffer, encoder, pass } = fixture();
    const shape = { rows: 256, heads: 2, dim: 64 };
    const buffers = Array.from({ length: 4 }, () => buffer(256 * 2 * 64));
    (await prepareVisionAttention(context, shape, 'padded'))(buffers)(encoder);
    expect(pass.dispatchWorkgroups).toHaveBeenLastCalledWith(16, 2);
    (await prepareVisionAttention(context, shape, 'compact'))(buffers)(encoder);
    expect(pass.dispatchWorkgroups).toHaveBeenLastCalledWith(32, 2);
    Object.assign(context.device.limits, { maxComputeWorkgroupStorageSize: 12000 });
    (await prepareVisionAttention(context, shape, 'padded'))(buffers)(encoder);
    expect(pass.dispatchWorkgroups).toHaveBeenLastCalledWith(32, 2);
    context.dispose();
  });
});

describe('tiled causal prefill dispatch', () => {
  it('uses the tiled schedule only for qualified initial prefill and sufficient shared memory', async () => {
    const { context, buffer, encoder, pass } = fixture();
    const shape = { rows: 257, past: 0, capacity: 300, heads: 16, kvHeads: 8, dim: 128 };
    const run = async (rows: number, past: number) => {
      const s = { ...shape, rows, past };
      (await prepareCausalAttention(context, s))([
        buffer(rows * 2048),
        buffer(300 * 1024),
        buffer(300 * 1024),
        buffer(rows * 2048),
      ])(encoder);
    };
    await run(257, 0);
    expect(pass.dispatchWorkgroups).toHaveBeenLastCalledWith(17, 16);
    await run(33, 0);
    expect(pass.dispatchWorkgroups).toHaveBeenLastCalledWith(33, 16);
    await run(257, 1);
    expect(pass.dispatchWorkgroups).toHaveBeenLastCalledWith(257, 16);
    Object.assign(context.device.limits, { maxComputeWorkgroupStorageSize: 8192 });
    await run(257, 0);
    expect(pass.dispatchWorkgroups).toHaveBeenLastCalledWith(257, 16);
    context.dispose();
  });
});
