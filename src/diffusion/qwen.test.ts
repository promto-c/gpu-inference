import { describe, expect, it, vi } from 'vitest';
import { gather, keyRows, validateWeights } from './qwen';
import { gemm } from './kernels';
import { causalSoftmax, dequantQ4, rms, rotate } from './qwenKernels';

// Shape validation only reads metadata. Avoid constructing a multi-GB fixture.
class TensorSlice extends Blob {
  constructor(private readonly byteCount: number) {
    super();
  }
  override get size() {
    return this.byteCount;
  }
}
function bundle() {
  const projection = (rows: number, cols: number) => {
    const blocks = (rows * cols) / 128;
    return {
      weights: new TensorSlice(blocks * 64),
      scales: new TensorSlice(blocks * 2),
      zeros: new TensorSlice(blocks / 2),
    };
  };
  const layers = Array.from({ length: 27 }, () => ({
    input: new TensorSlice(5120),
    post: new TensorSlice(5120),
    query: new TensorSlice(256),
    key: new TensorSlice(256),
    projections: [
      projection(4096, 2560),
      projection(1024, 2560),
      projection(1024, 2560),
      projection(2560, 4096),
      projection(9728, 2560),
      projection(9728, 2560),
      projection(2560, 9728),
    ],
  }));
  return { embedding: new TensorSlice(151936 * 5120), frequencies: new TensorSlice(256), layers };
}

describe('Klein Qwen3 Q4', () => {
  it('checks the layer count, normalization and per-block Q4 layout before upload', () => {
    const weights = bundle();
    expect(() => validateWeights(weights)).not.toThrow();
    for (const field of ['weights', 'scales', 'zeros'] as const) {
      const projection = weights.layers[26].projections[6];
      const original = projection[field];
      projection[field] = new TensorSlice(original.size - 1);
      expect(() => validateWeights(weights)).toThrow(/projection/);
      projection[field] = original;
    }
    weights.layers[26].query = new TensorSlice(5120);
    expect(() => validateWeights(weights)).toThrow(/layer/);
    weights.layers.pop();
    expect(() => validateWeights(weights)).toThrow(/encoder/);
  });

  it('requires the eight additional layers only for Z-Image', () => {
    const weights = bundle();
    expect(() => validateWeights(weights, 35)).toThrow(/encoder/);
    weights.layers.push(...weights.layers.slice(0, 8));
    expect(() => validateWeights(weights, 35)).not.toThrow();
    expect(() => validateWeights(weights, 27)).toThrow(/encoder/);
    weights.layers[34].projections[3].scales = new TensorSlice(10);
    expect(() => validateWeights(weights, 35)).toThrow(/projection/);
  });

  it('reads each unique half-precision embedding once including repeated padding', async () => {
    const embedding = new Blob([new Uint16Array(2560).fill(7), new Uint16Array(2560).fill(42)]);
    const slice = vi.spyOn(embedding, 'slice');
    const ids = new Uint32Array(512).fill(1);
    ids[1] = 0;
    const rows = await gather(embedding, ids);
    expect(slice).toHaveBeenCalledTimes(2);
    expect(rows.length).toBe(512 * 2560);
    expect([rows[0], rows[2560], rows[5119], rows.at(-1)]).toEqual([42, 7, 7, 42]);
    await expect(gather(embedding, ids.slice(1))).rejects.toThrow(/token/);
    ids[0] = 151936;
    await expect(gather(embedding, ids)).rejects.toThrow(/token/);
    ids[0] = 2;
    await expect(gather(embedding, ids)).rejects.toThrow(/Truncated/);
  });

  it('writes the layout consumed by each projection kernel', () => {
    for (const k of [2560, 4096, 9728]) {
      expect(dequantQ4(k, false)).toContain('let dst=i*8u/4u;');
      expect(dequantQ4(k, true)).toContain(`let dst=tile(i*8u,${k}u)/4u;`);
    }
    expect(rms(false)).toContain('norm[base+c]');
    expect(rms(true)).toContain('norm[tile(base+c,2560u)]');
  });

  it('shares each key or value head across four query heads only in the grouped kernels', () => {
    for (const [n, k] of [
      [512, 128],
      [128, 512],
    ]) {
      const portable = gemm(512, n, k, false, false, 4);
      expect(portable.x * portable.y * 32 ** 2).toBe(512 * n);
      expect(portable.code).toContain('bi=(g.z/4u)*65536u');
      const shader = gemm(512, n, k, true, false, 4);
      expect(shader.x * shader.y * 64 * 64).toBe(512 * n);
      expect(shader.code).toContain('bi=(g.z/4u)*65536u');
      expect(gemm(512, n, k, true, false).code).toContain('bi=(g.z/1u)*65536u');
    }
  });
  it('compacts only masked keys and values while retaining every padded query', () => {
    for (const n of [0, -1, 513, 10.5, NaN]) expect(() => keyRows(n)).toThrow(/prompt length/);
    for (const n of [1, 19, 128, 129, 512, 1]) {
      const keys = keyRows(n);
      expect(keys).toBe(n <= 128 ? 128 : 512);
      expect(rotate(8, keys)).toContain(`(g.y*${keys}u+g.x)*128u`);
      expect(rotate(32)).toContain('(g.y*512u+g.x)*128u');
      const softmax = causalSoftmax(keys);
      expect(softmax).toContain('g.x%512u+1u');
      expect(softmax).toContain(`let base=g.x*${keys}u;`);
      expect(softmax).toContain(`var v:array<f32,${keys / 128}>`);
      const scores = gemm(512, keys, 128, true, false, 4);
      const values = gemm(512, 128, keys, true, false, 4);
      expect(scores.x * scores.y * 64 ** 2).toBe(512 * keys);
      expect(values.x * values.y * 64 ** 2).toBe(512 * 128);
      expect(values.code).toContain(`bi=(g.z/4u)*${keys * 128}u`);
    }
  });
});
