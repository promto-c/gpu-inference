import { describe, expect, it } from 'vitest';
import { vaeBindingBytes, vaeLayout, vaeWorkspace } from './vae';
import { readKleinVae, readVaeFloats } from './vaeWeights';
import {
  convolution,
  normalizationShuffles,
  prepareImage,
  packFilter,
  portableConvolution,
  rowStride,
} from './vaeKernels';

// Shape-only fixtures avoid allocating the 199 MB decoder.
class TensorSlice extends Blob {
  constructor(private readonly byteCount: number) {
    super();
  }
  override get size() {
    return this.byteCount;
  }
}
function weights(bytes = 4) {
  const tensor = (length: number) => new TensorSlice(bytes * length);
  const pair = (out: number, input: number, size = 3) => ({
    weight: tensor(out * input * size * size),
    bias: tensor(out),
  });
  const repeat = (n: number, c: number) => Array.from({ length: n }, () => pair(c, c));
  const convolutions = [
    pair(32, 32, 1),
    pair(512, 32),
    ...repeat(18, 512),
    pair(256, 512),
    pair(256, 256),
    pair(256, 512, 1),
    ...repeat(5, 256),
    pair(128, 256),
    pair(128, 128),
    pair(128, 256, 1),
    ...repeat(4, 128),
    pair(3, 128),
  ];
  const norms = [
    ...Array<number>(18).fill(512),
    ...Array<number>(6).fill(256),
    ...Array<number>(6).fill(128),
  ].map((c) => pair(c, 1, 1));
  return {
    dtype: 'F32' as const,
    mean: new TensorSlice(4 * 128),
    scale: new TensorSlice(4 * 128),
    convolutions,
    norms,
    attention: Array.from({ length: 4 }, () => pair(512, 512, 1)),
  };
}

describe('Klein VAE', () => {
  it('expands small BF16 tensors without interpreting them as IEEE half floats', async () => {
    const blob = new Blob([new Uint16Array([0x3f80, 0xc020, 0x3f81])]);
    expect(await readVaeFloats(blob, 'BF16')).toEqual(new Float32Array([1, -2.5, 1.0078125]));
  });

  it('validates BF16 filter sizes separately from the FP32 latent constants', () => {
    const compact = weights(2);
    const layout = vaeLayout({ ...compact, dtype: 'BF16' });
    expect(layout.dtype).toBe('BF16');
    expect(packFilter(512, 512, 1, 512, layout.dtype)).toContain('let src=(o*512u+c)*1u+tap;');
    expect(() => vaeLayout(compact)).toThrow(/projection/);
    expect(() => vaeLayout({ ...weights(), dtype: 'BF16' })).toThrow(/projection/);
    expect(() => vaeLayout({ ...compact, dtype: 'BF16', mean: new TensorSlice(256) })).toThrow(
      /constants/,
    );
  });

  it('detects BFL tensors from the header and rejects mixed precision or malformed attention', async () => {
    function model(varianceType: string, variance = 0, complete = false) {
      const json = new TextEncoder().encode(
        JSON.stringify({
          'bn.running_mean': { dtype: 'BF16', shape: [128], data_offsets: [0, 256] },
          'bn.running_var': { dtype: varianceType, shape: [128], data_offsets: [256, 512] },
          'encoder.mid_block.attentions.0.to_q.weight': {
            dtype: 'BF16',
            shape: [512, 512, 1, 1],
            data_offsets: [512, 524800],
          },
        }),
      );
      return new Blob([
        new BigUint64Array([BigInt(json.length)]),
        json,
        new Uint16Array(128),
        new Uint16Array(128).fill(variance),
        ...(complete ? [new Uint16Array(512 * 512)] : []),
      ]);
    }
    await expect(readKleinVae(model('F32'))).rejects.toThrow(/bn.running_var/);
    await expect(readKleinVae(model('BF16', 0x7fc0, true))).rejects.toThrow(/normalization/);
    await expect(readKleinVae(model('BF16'))).rejects.toThrow(/attentions.0.to_q.weight/);
  });

  it('batches full-resolution attention and budgets for padded row strides', () => {
    const large = { width: 1024, height: 1024 };
    expect(vaeWorkspace(large, false)).toMatchObject({ tokens: 16384, batch: 2048 });
    expect(vaeBindingBytes(large)).toBe(2 ** 30);
    expect(vaeBindingBytes({ width: 528, height: 400 })).toBe(576 * 400 * 256 * 4);
    expect(vaeBindingBytes({ width: 512, height: 512 }, true)).toBeLessThanOrEqual(256 * 2 ** 20);
  });

  it('partitions full-resolution decoder channels without reducing the pixel or attention grids', () => {
    const size = { width: 2048, height: 1088 };
    const workspace = vaeWorkspace(size, false);
    expect(workspace.tokens).toBe(34816);
    expect(workspace.batch).toBe(2048);
    expect(workspace.state).toEqual(Array(4).fill(size.width * size.height * 64));
    expect(workspace.work).toEqual(Array(2).fill(size.width * size.height * 64));
    expect(workspace.packed).toHaveLength(4);
    expect(vaeBindingBytes(size)).toBe(544 * 2 ** 20);
    expect(vaeBindingBytes({ width: 1088, height: 2048 })).toBe(576 * 2 ** 20);
    expect(vaeBindingBytes({ width: 2048, height: 2048 })).toBe(2 ** 30);
    expect(vaeBindingBytes({ width: 2064, height: 2048 })).toBeGreaterThan(2 ** 30);
  });

  it('keeps each VAE contiguous when it fits and partitions smaller device bindings', () => {
    const size = { width: 1024, height: 1024 };
    expect(vaeWorkspace(size, false, 2 ** 30).state).toHaveLength(1);
    expect(vaeBindingBytes(size, false, 2 ** 28)).toBe(2 ** 28);
    expect(vaeWorkspace(size, true).state).toHaveLength(1);
    expect(vaeBindingBytes(size, true, 2 ** 28)).toBe(2 ** 28);
  });

  it('gathers all nine encoder taps in channel groups on both paths', () => {
    const size = { width: 2048, height: 1088 };
    const workspace = vaeWorkspace(size, true);
    expect(workspace.bindingBytes).toBe(544 * 2 ** 20);
    expect(workspace.tokens).toBe(34816);
    expect(workspace.downParts).toEqual([4, 2, 1]);
    expect(vaeBindingBytes({ width: 2048, height: 2048 }, true)).toBe(2 ** 30);
    for (const [level, parts] of workspace.downParts.entries()) {
      const width = size.width / 2 ** (level + 1);
      const height = size.height / 2 ** (level + 1);
      const channels = 128 * 2 ** level;
      const prep = prepareImage(width, channels / parts, 'down', height);
      expect(prep.count * 4 * parts).toBe(9 * rowStride(width) * height * channels);
      for (let i = 0; i < parts; i++)
        expect(workspace.packed[i]).toBeGreaterThanOrEqual(prep.count * 4);
      const fast = convolution(width, channels, channels, 3, 'normalize', height, parts);
      const portable = portableConvolution(
        width,
        height,
        channels,
        channels,
        3,
        'normalize',
        parts,
      );
      for (const { code } of [fast, portable])
        expect(code.match(/@binding\(/g)).toHaveLength(parts + 4);
    }
  });

  it('covers every output channel with up to eight bindings on both convolution paths', () => {
    const size = { width: 1584, height: 1184 };
    const { channelsPerBuffer } = vaeWorkspace(size, false);
    for (const [level, inputs, outputs] of [
      [1, 512, 512],
      [1, 512, 256],
      [0, 256, 256],
      [0, 256, 128],
      [0, 128, 128],
    ]) {
      const width = size.width / 2 ** level;
      const height = size.height / 2 ** level;
      const limit = channelsPerBuffer[level];
      const parts = Math.ceil(outputs / limit);
      const fast = convolution(width, inputs, outputs, 3, 'normalize', height, 0, limit);
      const portable = portableConvolution(
        width,
        height,
        inputs,
        outputs,
        3,
        'normalize',
        0,
        limit,
      );
      expect(fast.x * 4 * parts).toBe(outputs);
      expect(portable.x * 16 * parts).toBe(outputs);
      const bindings = Math.ceil(inputs / limit) + 4;
      expect(bindings).toBeLessThanOrEqual(8);
      for (const { code } of [fast, portable]) {
        expect(code.match(/@binding\(/g)).toHaveLength(bindings);
      }
      const normalized = prepareImage(
        width,
        outputs,
        'silu',
        height,
        outputs / parts,
        ((parts - 1) * outputs) / parts,
      );
      expect(normalized.count * parts * 4).toBe((rowStride(width) + 2) * (height + 2) * outputs);
    }
  });
  it('rejects missing or invalid VAE normalization before reading the large weights', async () => {
    const json = new TextEncoder().encode(
      JSON.stringify({
        'bn.running_mean': { dtype: 'F32', shape: [128], data_offsets: [0, 512] },
        'bn.running_var': { dtype: 'F32', shape: [128], data_offsets: [512, 1024] },
      }),
    );
    const prefix = new BigUint64Array([BigInt(json.length)]);
    await expect(readKleinVae(new Blob([prefix, json]))).rejects.toThrow(/bounds/);
    await expect(
      readKleinVae(new Blob([prefix, json, new Float32Array(256).fill(-1)])),
    ).rejects.toThrow(/normalization/);
    await expect(readKleinVae(new Blob([prefix, json, new Float32Array(256)]))).rejects.toThrow(
      /encoder/,
    );
  });

  it('checks and assigns the 36 convolutions, 30 normalizations and attention projections', () => {
    const w = weights();
    const { stages, projections, output } = vaeLayout(w);
    expect(stages.map((s) => s.blocks.length)).toEqual([2, 3, 3, 3, 3]);
    expect(stages.map((s) => s.upsample?.inputs)).toEqual([undefined, 512, 512, 256, undefined]);
    expect(stages[0].blocks[0].attention?.weight).toBe(w.norms[2].weight);
    expect(stages[3].blocks[0].shortcut?.weight).toBe(w.convolutions[22].weight);
    expect(stages[4].blocks[0].shortcut?.weight).toBe(w.convolutions[30].weight);
    expect(projections.map((p) => p.weight)).toEqual(w.attention.map((p) => p.weight));
    expect(output.weight).toBe(w.convolutions[35].weight);
    w.convolutions[35].weight = new TensorSlice(8);
    expect(() => vaeLayout(w)).toThrow(/projection/);
    expect(() => vaeLayout({ ...weights(), attention: [] })).toThrow(/constants/);
    expect(() => vaeLayout({ ...weights(), norms: [] })).toThrow(/norm/);
  });

  it('exchanges sums only between lanes in the same normalization group', () => {
    for (const channels of [128, 256, 512]) {
      const vectors = channels / 128;
      const group = (lane: number) => Math.floor((lane % 4) / vectors);
      const lanes = Array.from({ length: 32 }, (_, i) => i);
      let members = lanes.map((i) => [i]);
      for (const { bit, minVectors } of normalizationShuffles) {
        if (vectors >= minVectors) members = lanes.map((i) => members[i].concat(members[i ^ bit]));
      }
      for (const lane of lanes)
        expect(members[lane].sort((a, b) => a - b)).toEqual(
          lanes.filter((i) => group(i) === group(lane)),
        );
    }
  });

  it('covers 64-pixel rows, padded inputs and all channel blocks at each scale', () => {
    for (const side of [64, 128, 256, 512]) {
      for (const out of [128, 256, 512]) {
        const { x, y, z } = convolution(side, out, out, 3, 'residual');
        expect(x * y * z * 64 * 64).toBe(side * side * out);
        expect(x / 32).toBe(out / 128);
        expect(y * 64).toBe(side);
        expect(prepareImage(side, out, 'silu').count * 4).toBe((side + 2) ** 2 * out);
      }
    }
    const rgb = convolution(512, 128, 3, 3, 'plain');
    expect(rgb.x * rgb.y * rgb.z * 64).toBe(512 ** 2);
    expect(convolution(32, 128, 128, 3, 'normalize').y).toBe(1);
    expect(() => convolution(64, 128, 64, 3, 'normalize')).toThrow(/width/);
  });
});

it('decodes Z-Image with 16 latent channels and no post-quantization convolution', () => {
  const w = weights(2);
  const decoder = {
    ...w,
    dtype: 'BF16' as const,
    latentChannels: 16 as const,
    convolutions: [
      { weight: new TensorSlice(512 * 16 * 3 * 3 * 2), bias: new TensorSlice(512 * 2) },
      ...w.convolutions.slice(2),
    ],
  };
  const layout = vaeLayout(decoder);
  expect(layout.post).toBeUndefined();
  expect(layout.input.inputs).toBe(16);
  expect(layout.normalization).toBeUndefined();
  expect(() => vaeLayout(decoder, true)).toThrow(/decoding/);
  expect(() => vaeLayout({ ...decoder, convolutions: w.convolutions })).toThrow(/projection/);
});
