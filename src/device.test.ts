import { afterEach, describe, expect, it, vi } from 'vitest';
import { ComputeContext } from './device';

const fixture = () => {
  vi.stubGlobal('GPUBufferUsage', { STORAGE: 128, COPY_DST: 8, COPY_SRC: 4 });
  const destroy = vi.fn();
  const createBuffer = vi.fn(({ size, usage }: GPUBufferDescriptor) => ({ size, usage, destroy }));
  const writeBuffer = vi.fn();
  const createComputePipelineAsync = vi.fn(async () => ({}));
  const createShaderModule = vi.fn(() => ({}));
  let lose!: () => void;
  const lost = new Promise<void>((resolve) => {
    lose = resolve;
  });
  const deviceDestroy = vi.fn();
  const device = {
    limits: { maxBufferSize: 1024, maxStorageBufferBindingSize: 512 },
    lost,
    createBuffer,
    queue: { writeBuffer },
    createComputePipelineAsync,
    createShaderModule,
    destroy: deviceDestroy,
  } as unknown as GPUDevice;
  return {
    context: new ComputeContext(device),
    destroy,
    createBuffer,
    writeBuffer,
    createComputePipelineAsync,
    lose,
    deviceDestroy,
  };
};

afterEach(() => vi.unstubAllGlobals());

describe('compute context resource ownership', () => {
  it('rejects invalid sizes and binding limits before allocating', () => {
    const { context, createBuffer } = fixture();
    for (const bytes of [0, -4, 3, 516, 1028])
      expect(() => context.allocate(bytes, GPUBufferUsage.STORAGE)).toThrow();
    expect(createBuffer).not.toHaveBeenCalled();
  });
  it('releases owned buffers once without destroying borrowed devices', () => {
    const { context, destroy, deviceDestroy } = fixture();
    const a = context.allocate(4, GPUBufferUsage.STORAGE);
    const b = context.allocate(4, GPUBufferUsage.STORAGE);
    expect(context.owns(a)).toBe(true);
    context.release(a);
    context.release(a);
    expect(context.owns(a)).toBe(false);
    context.dispose();
    context.dispose();
    expect(context.owns(b)).toBe(false);
    expect(destroy).toHaveBeenCalledTimes(2);
    expect(deviceDestroy).not.toHaveBeenCalled();
    expect(() => context.allocate(4, GPUBufferUsage.STORAGE)).toThrow();
  });
  it('deduplicates async compilation and retries failed pipelines', async () => {
    const { context, createComputePipelineAsync } = fixture();
    createComputePipelineAsync.mockRejectedValueOnce(new Error('compile'));
    await expect(context.pipeline('test')).rejects.toThrow('compile');
    const [a, b] = await Promise.all([context.pipeline('test'), context.pipeline('test')]);
    expect(a).toBe(b);
    expect(createComputePipelineAsync).toHaveBeenCalledTimes(2);
    context.dispose();
  });
  it('cleans up resources on device loss and upload failure', async () => {
    const { context, destroy, writeBuffer, lose } = fixture();
    writeBuffer.mockImplementationOnce(() => {
      throw new Error('upload');
    });
    expect(() => context.upload(new ArrayBuffer(4))).toThrow('upload');
    expect(destroy).toHaveBeenCalledTimes(1);
    context.allocate(4, GPUBufferUsage.STORAGE);
    lose();
    await Promise.resolve();
    expect(destroy).toHaveBeenCalledTimes(2);
    expect(() => context.assertActive()).toThrow();
  });
});

describe('projection batch preparation', () => {
  it('compiles prefill once without uploading another copy of the weights', async () => {
    const { context, createComputePipelineAsync, writeBuffer } = fixture();
    const { Projection } = await import('./gemv');
    // The mock device's tiny allocation limits still fit a 32x1 projection.
    Object.assign(context.device.limits, {
      maxComputeWorkgroupsPerDimension: 65535,
      maxComputeInvocationsPerWorkgroup: 256,
    });
    const projection = await Projection.create(
      context,
      { inputSize: 32, outputSize: 1 },
      'fp32',
      new ArrayBuffer(128),
    );
    await Promise.all([projection.prepare(3), projection.prepare(3)]);
    await projection.prepare(3);
    expect(createComputePipelineAsync).toHaveBeenCalledTimes(2);
    expect(writeBuffer).toHaveBeenCalledTimes(1);
    await expect(projection.prepare(0)).rejects.toThrow('Invalid projection batch size');
    await expect(projection.prepare(100)).rejects.toThrow('Invalid projection batch size');
    projection.dispose();
    await expect(projection.prepare(3)).rejects.toThrow('Projection disposed');
    context.dispose();
  });
});

describe('projection epilogue ownership', () => {
  it('validates bias before allocating and releases its buffer exactly once', async () => {
    const { context, createBuffer, writeBuffer, destroy } = fixture();
    const { Projection } = await import('./gemv');
    Object.assign(context.device.limits, {
      maxComputeWorkgroupsPerDimension: 65535,
      maxComputeInvocationsPerWorkgroup: 256,
    });
    const shape = { inputSize: 32, outputSize: 1 };
    const weights = new ArrayBuffer(128);
    for (const bias of [new ArrayBuffer(8), new Float32Array([NaN]).buffer]) {
      await expect(
        Projection.create(context, shape, 'fp32', weights, undefined, { bias }),
      ).rejects.toThrow('Invalid projection bias');
    }
    expect(createBuffer).not.toHaveBeenCalled();
    const projection = await Projection.create(context, shape, 'fp32', weights, undefined, {
      bias: new Float32Array([0.5]).buffer,
      activation: 'gelu-tanh',
    });
    await projection.prepare(3);
    expect(writeBuffer).toHaveBeenCalledTimes(2);
    projection.dispose();
    projection.dispose();
    context.dispose();
    expect(destroy).toHaveBeenCalledTimes(2);
  });
});
