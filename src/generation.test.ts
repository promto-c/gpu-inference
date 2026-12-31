import { afterEach, describe, expect, it, vi } from 'vitest';
import { ComputeContext } from './device';
import { GreedyGenerator, decodeHalf, type GenerationInput } from './generation';
import type { DecoderStep } from './decoder';

function fixture() {
  vi.stubGlobal('GPUBufferUsage', { STORAGE: 128, COPY_DST: 8, COPY_SRC: 4 });
  const destroy = vi.fn();
  const device = {
    limits: { maxBufferSize: 4096, maxStorageBufferBindingSize: 4096 },
    lost: new Promise(() => {}),
    createBuffer: ({ size, usage }: GPUBufferDescriptor) => ({ size, usage, destroy }),
    queue: { writeBuffer: vi.fn() },
  } as unknown as GPUDevice;
  const ctx = new ComputeContext(device);
  const read = vi.spyOn(ctx, 'read').mockResolvedValue(new Float32Array([2, 3, 4, 5]).buffer);
  const stack = {
    shape: {
      hidden: 4,
      dim: 2,
      capacity: 8,
      layers: 1,
      heads: 2,
      kvHeads: 1,
      intermediate: 32,
      epsilon: 1e-6,
    },
    reset: vi.fn(),
    run: vi.fn(async (_step: DecoderStep) => {}),
  };
  const head = {
    shape: { hidden: 4, size: 8, epsilon: 1e-6, halfLogits: true },
    select: vi
      .fn<() => Promise<number>>()
      .mockResolvedValueOnce(3)
      .mockResolvedValueOnce(7)
      .mockResolvedValue(6),
  };
  const embed = vi.fn(async () => new Float32Array([1, 2, 3, 4]));
  const generator = new GreedyGenerator(ctx, stack, head, embed);
  const input: GenerationInput = {
    promptIds: [1, 2],
    hidden: new Float32Array(8),
    cos: new Float32Array(4),
    sin: new Float32Array(4),
    decodeCos: new Float32Array(6),
    decodeSin: new Float32Array(6),
    maxNewTokens: 3,
    captureToken: 7,
    eos: [6],
  };
  return { generator, ctx, stack, head, embed, input, read, destroy };
}
afterEach(() => vi.unstubAllGlobals());

describe('resident generation', () => {
  it('consumes the selected OBJ before reading its state, stops on real EOS and releases query buffers', async () => {
    const { generator, stack, head, embed, input, read, destroy } = fixture();
    const result = await generator.generate(input);
    expect(result.tokens).toEqual([3, 7]);
    expect(result.eos).toBe(6);
    expect(result.objects).toEqual([new Float32Array([2, 3, 4, 5])]);
    expect(stack.run.mock.calls.map(([step]) => step.rows)).toEqual([2, 1, 1]);
    expect(embed.mock.calls).toHaveLength(2);
    expect(head.select).toHaveBeenCalledTimes(3);
    expect(result.selectionMs).toHaveLength(3);
    expect(result.decodeMs).toHaveLength(2);
    expect(result.embeddingMs).toHaveLength(2);
    expect(result.decodeStackMs).toHaveLength(2);
    expect(result.captureMs).toHaveLength(1);
    expect(
      [
        result.validationMs,
        result.setupMs,
        result.prefillMs,
        result.totalMs,
        ...result.selectionMs,
        ...result.decodeMs,
        ...result.embeddingMs,
        ...result.decodeStackMs,
        ...result.captureMs,
      ].every((v) => Number.isFinite(v) && v >= 0),
    ).toBe(true);
    expect(read).toHaveBeenCalledTimes(1);
    expect(read.mock.invocationCallOrder[0]).toBeGreaterThan(stack.run.mock.invocationCallOrder[2]);
    expect(destroy).toHaveBeenCalledTimes(8);
  });

  it('aligns resident tokens into query-owned buffers and releases them on failure', async () => {
    const { generator, ctx, stack, input } = fixture();
    const copyAligned = vi.fn(async () => {});
    const tokens = { rows: 1, width: 4, count: 2, bytes: 32, copyAligned, read: vi.fn() };
    const residentVision = { tokens, startRow: 1 };
    const compact = { ...input, hidden: new Float32Array([1, 2, 3, 4]) };
    await expect(
      generator.generate({ ...compact, residentVision, deepstack: new Map() }),
    ).rejects.toThrow('Invalid');
    await expect(
      generator.generate({ ...compact, residentVision: { tokens, startRow: 2 } }),
    ).rejects.toThrow('Invalid');
    await expect(generator.generate({ ...input, residentVision })).rejects.toThrow('Invalid');
    expect(copyAligned).not.toHaveBeenCalled();
    copyAligned.mockRejectedValueOnce(new Error('stale'));
    await expect(generator.generate({ ...compact, residentVision })).rejects.toThrow('stale');
    expect(ctx.allocatedBytes).toBe(0);
    expect(stack.run).not.toHaveBeenCalled();
    await expect(generator.generate({ ...compact, residentVision })).resolves.toMatchObject({
      eos: 6,
    });
    const prefill = stack.run.mock.calls[0][0];
    expect(copyAligned).toHaveBeenLastCalledWith(
      ctx,
      [prefill.deepstack!.get(0), prefill.hidden],
      1,
      2,
    );
    expect(copyAligned.mock.invocationCallOrder[1]).toBeLessThan(
      stack.run.mock.invocationCallOrder[0],
    );
    expect(tokens.read).not.toHaveBeenCalled();
    expect(ctx.allocatedBytes).toBe(0);
  });

  it('uploads compact text prefix and suffix around the resident window', async () => {
    const { generator, ctx, stack, input } = fixture();
    const copyAligned = vi.fn(async () => {});
    const tokens = { rows: 1, width: 4, count: 2, bytes: 32, copyAligned, read: vi.fn() };
    await generator.generate({
      ...input,
      promptIds: [1, 2, 3],
      hidden: new Float32Array([1, 2, 3, 4, 5, 6, 7, 8]),
      cos: new Float32Array(6),
      sin: new Float32Array(6),
      residentVision: { tokens, startRow: 1 },
    });
    const prefill = stack.run.mock.calls[0][0];
    const writes = vi
      .mocked(ctx.device.queue.writeBuffer)
      .mock.calls.filter((c) => c[0] === prefill.hidden);
    expect(writes).toEqual([
      [prefill.hidden, 0, new Float32Array([1, 2, 3, 4])],
      [prefill.hidden, 32, new Float32Array([5, 6, 7, 8])],
    ]);
    expect(copyAligned).toHaveBeenCalledWith(
      ctx,
      [prefill.deepstack!.get(0), prefill.hidden],
      1,
      3,
    );
    expect(ctx.allocatedBytes).toBe(0);
  });

  it('still consumes the capture token at the token limit', async () => {
    const { generator, head, input, stack, read } = fixture();
    head.select.mockReset().mockResolvedValue(7);
    const result = await generator.generate({
      ...input,
      maxNewTokens: 1,
      decodeCos: new Float32Array(2),
      decodeSin: new Float32Array(2),
    });
    expect(result.eos).toBeNull();
    expect(stack.run).toHaveBeenCalledTimes(2);
    expect(read).toHaveBeenCalledTimes(1);
  });

  it('rejects concurrent work and cleans up after cancellation', async () => {
    const { generator, input, stack, destroy } = fixture();
    const controller = new AbortController();
    let complete!: () => void;
    stack.run.mockImplementationOnce(
      () =>
        new Promise<void>((resolve) => {
          complete = resolve;
        }),
    );
    const first = generator.generate({ ...input, signal: controller.signal });
    await expect(generator.generate(input)).rejects.toThrow('busy');
    controller.abort();
    complete();
    await expect(first).rejects.toMatchObject({ name: 'AbortError' });
    expect(destroy).toHaveBeenCalledTimes(8);
    await expect(generator.generate(input)).resolves.toMatchObject({ eos: 6 });
    expect(stack.reset).toHaveBeenCalledTimes(2);
  });

  it('rejects invalid capacity and malformed input before allocating', async () => {
    const { generator, input, stack, destroy } = fixture();
    await expect(generator.generate({ ...input, maxNewTokens: 8 })).rejects.toThrow('Invalid');
    await expect(generator.generate({ ...input, hidden: new Float32Array([NaN]) })).rejects.toThrow(
      'Invalid',
    );
    expect(stack.reset).not.toHaveBeenCalled();
    expect(destroy).not.toHaveBeenCalled();
  });
  it('decodes half values including subnormal and nonfinite', () => {
    expect(decodeHalf(0x3c00)).toBe(1);
    expect(decodeHalf(0xc000)).toBe(-2);
    expect(decodeHalf(1)).toBe(2 ** -24);
    expect(decodeHalf(0x7c00)).toBe(Infinity);
    expect(decodeHalf(0x7e00)).toBeNaN();
  });
});
