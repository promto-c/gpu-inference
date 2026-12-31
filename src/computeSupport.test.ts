import { describe, expect, it, vi } from 'vitest';
import {
  createSyncPipelineCache,
  OwnedBuffers,
  timestampMilliseconds,
  readMappedBufferCopy,
} from './computeSupport';

describe('shared GPU infrastructure', () => {
  it('compiles the exact WGSL once per cache and device, preserving label and layout', () => {
    const createShaderModule = vi.fn(() => ({}));
    const createComputePipeline = vi.fn(() => ({}));
    const device = { createShaderModule, createComputePipeline } as unknown as GPUDevice;
    const cache = createSyncPipelineCache(device);
    const first = cache.get('shader', 'label');
    expect(cache.get('shader', 'second')).toBe(first);
    expect(createShaderModule).toHaveBeenCalledExactlyOnceWith({ code: 'shader', label: 'label' });
    expect(createComputePipeline).toHaveBeenCalledExactlyOnceWith({
      label: 'label',
      layout: 'auto',
      compute: { module: {}, entryPoint: 'main' },
    });
    expect(createSyncPipelineCache(device).get('shader')).not.toBe(first);
    cache.clear();
    expect(cache.get('shader')).not.toBe(first);
  });

  it('owns and destroys only tracked buffers, once, with exact accounting', () => {
    const a = { size: 16, destroy: vi.fn() },
      b = { size: 32, destroy: vi.fn() };
    const notOwned = { size: 64, destroy: vi.fn() };
    const owner = new OwnedBuffers<typeof a>();
    owner.add(a);
    owner.add(a);
    owner.add(b);
    expect([owner.bytes, owner.largestBytes]).toEqual([48, 32]);
    owner.release(notOwned);
    owner.release(a);
    owner.release(a);
    expect(owner.bytes).toBe(32);
    owner.clear();
    owner.clear();
    expect(a.destroy).toHaveBeenCalledTimes(1);
    expect(b.destroy).toHaveBeenCalledTimes(1);
    expect(notOwned.destroy).not.toHaveBeenCalled();
    expect(owner.bytes).toBe(0);
  });

  it('subtracts full 64-bit timestamps before conversion', () => {
    const start = 2n ** 60n;
    expect(timestampMilliseconds(new BigUint64Array([start, start + 1234567n]), 0, 1)).toBe(
      1.234567,
    );
  });

  it('copies mapped bytes, unmaps once, and never destroys the staging buffer', async () => {
    vi.stubGlobal('GPUMapMode', { READ: 1 });
    try {
      const range = new Uint8Array([1, 2, 3, 4]);
      const mapAsync = vi.fn(async () => {});
      const unmap = vi.fn();
      const destroy = vi.fn();
      const result = await readMappedBufferCopy({
        mapAsync,
        unmap,
        destroy,
        getMappedRange: () => range.buffer,
      } as unknown as GPUBuffer);
      range[0] = 0;
      expect([...new Uint8Array(result)]).toEqual([1, 2, 3, 4]);
      expect(mapAsync).toHaveBeenCalledExactlyOnceWith(1);
      expect(unmap).toHaveBeenCalledTimes(1);
      expect(destroy).not.toHaveBeenCalled();
      mapAsync.mockClear();
      unmap.mockClear();
      const getMappedRange = vi.fn(() => range.buffer);
      await readMappedBufferCopy(
        { mapAsync, unmap, destroy, getMappedRange } as unknown as GPUBuffer,
        { offset: 8, size: 4 },
      );
      expect(mapAsync).toHaveBeenCalledExactlyOnceWith(1, 8, 4);
      expect(getMappedRange).toHaveBeenCalledExactlyOnceWith(8, 4);
      expect(unmap).toHaveBeenCalledTimes(1);
    } finally {
      vi.unstubAllGlobals();
    }
  });
});
