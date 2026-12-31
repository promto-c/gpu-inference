import { afterEach, describe, expect, it, vi } from 'vitest';
import { ComputeContext } from './device';
import { AlphaDecoder, type AlphaDecoderWeights } from './alphaDecoder';
import { AlphaMemoryEncoder } from './alphaMemoryEncoder';
import { AlphaQueryDecoder } from './alphaQueryDecoder';
import { AlphaPixelFusion } from './alphaPixelFusion';
import { HighresRefinement } from './highresRefinement';

function fixture() {
  vi.stubGlobal('GPUBufferUsage', { STORAGE: 128 });
  const device = {
    limits: { maxBufferSize: 268435456, maxStorageBufferBindingSize: 268435456 },
    lost: new Promise(() => {}),
    createBuffer: vi.fn(({ size, usage }: GPUBufferDescriptor) => ({
      size,
      usage,
      destroy: vi.fn(),
    })),
    destroy: vi.fn(),
  } as unknown as GPUDevice;
  const ctx = new ComputeContext(device);
  const order: string[] = [];
  const component = (name: string) => ({
    prepare: vi.fn((..._args: unknown[]) => () => {
      order.push(name);
    }),
    dispose: vi.fn(() => {
      order.push('dispose:' + name);
    }),
  });
  const memory = component('memory'),
    query = component('query'),
    pixel = component('pixel'),
    refinement = component('refinement');
  vi.spyOn(AlphaMemoryEncoder, 'create').mockResolvedValue(memory as unknown as AlphaMemoryEncoder);
  vi.spyOn(AlphaQueryDecoder, 'create').mockResolvedValue(query as unknown as AlphaQueryDecoder);
  vi.spyOn(AlphaPixelFusion, 'create').mockResolvedValue(pixel as unknown as AlphaPixelFusion);
  const refinementCreate = vi
    .spyOn(HighresRefinement, 'create')
    .mockResolvedValue(refinement as unknown as HighresRefinement);
  const buffer = (n: number) => ctx.allocate(n * 4, GPUBufferUsage.STORAGE);
  const weights = {} as AlphaDecoderWeights;
  const boundary = () => ({
    vit: Array.from({ length: 4 }, () => buffer(1024 * 42 * 78)),
    rgb: buffer(3 * 1024 * 1024),
    content: buffer(2048),
    box: buffer(4),
    fourier: buffer(256),
    logits: buffer(1024 * 1024),
  });
  return {
    ctx,
    device,
    order,
    memory,
    query,
    pixel,
    refinement,
    refinementCreate,
    weights,
    boundary,
  };
}

afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

describe('connected alpha decoder', () => {
  it('connects actual resident buffers through every component and preserves caller ownership', async () => {
    const f = fixture();
    const b = f.boundary(),
      externalBytes = f.ctx.allocatedBytes;
    const decoder = await AlphaDecoder.create(f.ctx, f.weights);
    expect(f.ctx.allocatedBytes).toBeGreaterThan(externalBytes);
    expect(() => decoder.prepare({ ...b, logits: b.rgb })).toThrow('alias');
    expect(() => decoder.prepare({ ...b, vit: b.vit.slice(0, 3) })).toThrow('count');
    const encode = decoder.prepare(b);
    const [vit, maps] = f.memory.prepare.mock.calls[0];
    const [query] = f.query.prepare.mock.calls[0] as [Record<string, unknown>];
    const [pixel] = f.pixel.prepare.mock.calls[0] as [Record<string, unknown>];
    const [refine] = f.refinement.prepare.mock.calls[0] as [Record<string, unknown>];
    expect(vit).toBe(b.vit);
    expect(query).toMatchObject({
      memory: maps,
      box: b.box,
      fourier: b.fourier,
      content: b.content,
    });
    expect(pixel).toMatchObject({ memory: maps, query: query.query, rgb: b.rgb });
    expect(refine).toMatchObject({
      semantic: pixel.features,
      coarse: pixel.logits,
      query: query.query,
      rgb: b.rgb,
    });
    expect((refine.logits as GPUBuffer[])[2]).toBe(b.logits);
    encode({} as GPUComputePassEncoder);
    expect(f.order).toEqual(['memory', 'query', 'pixel', 'refinement']);
    decoder.dispose();
    decoder.dispose();
    expect(f.order.slice(4)).toEqual([
      'dispose:refinement',
      'dispose:pixel',
      'dispose:query',
      'dispose:memory',
    ]);
    expect(() => encode({} as GPUComputePassEncoder)).toThrow('disposed');
    expect(f.ctx.allocatedBytes).toBe(externalBytes);
    f.ctx.dispose();
    expect(f.ctx.allocatedBytes).toBe(0);
    expect(f.device.destroy).not.toHaveBeenCalled();
  });

  it('rolls back previously created components when the final component fails', async () => {
    const f = fixture();
    f.refinementCreate.mockRejectedValueOnce(new Error('Invalid refinement weights'));
    await expect(AlphaDecoder.create(f.ctx, f.weights)).rejects.toThrow(
      'Invalid refinement weights',
    );
    expect(f.order).toEqual(['dispose:pixel', 'dispose:query', 'dispose:memory']);
    expect(f.ctx.allocatedBytes).toBe(0);
    f.ctx.dispose();
  });

  it('rolls back partially allocated connecting buffers', async () => {
    const f = fixture();
    const create = vi.mocked(f.device.createBuffer);
    for (let i = 0; i < 8; i++)
      create.mockImplementationOnce(
        ({ size, usage }) => ({ size, usage, destroy: vi.fn() }) as unknown as GPUBuffer,
      );
    create.mockImplementationOnce(() => {
      throw new Error('Allocation failed');
    });
    await expect(AlphaDecoder.create(f.ctx, f.weights)).rejects.toThrow('Allocation failed');
    expect(f.order).toEqual([
      'dispose:refinement',
      'dispose:pixel',
      'dispose:query',
      'dispose:memory',
    ]);
    expect(f.ctx.allocatedBytes).toBe(0);
    f.ctx.dispose();
  });
});
