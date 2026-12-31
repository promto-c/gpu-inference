import { describe, expect, it } from 'vitest';
import { streamingAttention } from '../diffusion/attention';
import { attentionSoftmax, gemm } from '../diffusion/kernels';
import {
  H,
  HEAD,
  HEADS,
  IMAGE,
  SEQ,
  KLEIN_MAX_REFERENCES,
  kleinGeometry,
  TEXT,
  openKlein,
  schedule,
  rotaryTable,
} from './checkpoint';
import { blockLayout, validateReference } from './denoiser';
import {
  gatedProjection,
  halfQkvProjection,
  prepareAttention,
  residualProjection,
} from './kernels';
import { e4m3Table } from './plan';

function checkpoint(scale = 0.25, offsets = [8, 12]) {
  const json = new TextEncoder().encode(
    JSON.stringify({
      'test.weight': { dtype: 'F8_E4M3', shape: [2, 2], data_offsets: offsets },
      'test.input_scale': { dtype: 'F32', shape: [], data_offsets: [0, 4] },
      'test.weight_scale': { dtype: 'F32', shape: [], data_offsets: [4, 8] },
      'norm.scale': { dtype: 'BF16', shape: [2], data_offsets: [12, 16] },
    }),
  );
  return new Blob([
    new BigUint64Array([BigInt(json.length)]),
    json,
    new Float32Array([2, scale]),
    new Uint8Array([0, 1, 56, 126]),
    new Uint16Array([0x3f80, 0xbf80]),
  ]);
}

describe('Klein FP8', () => {
  it('reads both independent scales and raw matrix bytes, and preserves BF16 norm bytes', async () => {
    const read = await openKlein(checkpoint());
    const matrix = await read('test', [2, 2], true);
    expect([matrix.scale, matrix.inputScale]).toEqual([0.25, 2]);
    expect([...new Uint8Array(await matrix.bytes.arrayBuffer())]).toEqual([0, 1, 56, 126]);
    const norm = await read('norm', [2]);
    expect([...new Uint16Array(await norm.bytes.arrayBuffer())]).toEqual([0x3f80, 0xbf80]);
  });
  it('rejects bad lengths, offsets, shapes, types and scales', async () => {
    await expect(openKlein(new Blob([new Uint8Array(9)]))).rejects.toThrow(/header/);
    const read = await openKlein(checkpoint());
    await expect(read('test', [1, 4], true)).rejects.toThrow(/tensor/);
    await expect(read('test', [2, 2])).rejects.toThrow(/tensor/);
    for (const offsets of [
      [-1, 3],
      [8, 11],
      [16, 20],
    ]) {
      await expect(openKlein(checkpoint(1, offsets))).rejects.toThrow(/bounds/);
    }
    for (const scale of [NaN, Infinity, 0, -1]) {
      const bad = await openKlein(checkpoint(scale));
      await expect(bad('test', [2, 2], true)).rejects.toThrow(/scale/);
    }
  });
  it('decodes E4M3FN subnormals, maximum finite value, signed zero and NaNs', () => {
    const lut = e4m3Table(0.5);
    expect([lut[0], lut[1], lut[8], lut[56], lut[126], lut[128], lut[254]]).toEqual([
      0,
      1 / 1024,
      1 / 128,
      0.5,
      224,
      -0,
      -224,
    ]);
    expect(lut[127]).toBeNaN();
    expect(lut[255]).toBeNaN();
  });
  it('agrees with the four ComfyUI Flux2Scheduler steps and text-first axes', () => {
    const actual = schedule();
    [1, 0.9580852985, 0.8839818835, 0.7174965739, 0].forEach((v, i) =>
      expect(actual[i]).toBeCloseTo(v, 6),
    );
    const rope = rotaryTable();
    expect(rope[HEAD + 97]).toBeCloseTo(Math.sin(1));
    expect(rope[(TEXT + 34) * HEAD + 33]).toBeCloseTo(Math.sin(1));
    expect(rope[(TEXT + 34) * HEAD + 65]).toBeCloseTo(Math.sin(2));
    expect(rope[(TEXT + 34) * HEAD + 97]).toBe(0);
  });
  it('keeps real tokens contiguous across non-square targets and references and masks the tail', () => {
    const size = { width: 528, height: 400, reference: { width: 512, height: 384 } };
    const grid = kleinGeometry(size);
    expect(grid).toMatchObject({
      tokens: 825,
      reference: { width: 512, height: 384 },
      referenceTokens: 768,
    });
    const { valid, sequence, finalRows } = blockLayout(true, true, true, 2, size);
    expect([valid, sequence, finalRows]).toEqual([2873, 2944, 832]);
    const rope = rotaryTable(sequence, grid);
    const start = TEXT + grid.tokens;
    expect(rope[(TEXT + 33) * HEAD + 33]).toBeCloseTo(Math.sin(1));
    expect(rope[(start + 32) * HEAD + 33]).toBeCloseTo(Math.sin(1));
    expect(rope[start * HEAD + 1]).toBeCloseTo(Math.sin(10));
    expect(rope[(start + 768) * HEAD + 1]).toBeCloseTo(Math.sin(20));
    expect(streamingAttention(sequence, valid, 4 * H)).toContain('>=2873u');
    expect(attentionSoftmax(sequence, HEAD, valid)).toContain('i<2873u');
    validateReference(2, new Float32Array(2 * 768 * 128), grid.referenceTokens);
  });
  it.each([
    [1776, 880, 6105, 12800],
    [2048, 1088, 8704, 17920],
  ])(
    'keeps the complete %i × %i reference through replanning and portable attention',
    (width, height, tokens, sequence) => {
      const size = { width, height };
      const geometry = kleinGeometry(size);
      expect(geometry).toEqual({ ...size, tokens, reference: size, referenceTokens: tokens });
      const layout = blockLayout(false, false, false, 1, geometry);
      expect(layout).toMatchObject({ valid: TEXT + 2 * tokens, sequence, headBatch: 1 });
      expect(layout.queryRows).toBeLessThan(sequence);
      expect(layout.queryRows % 64).toBe(0);
      expect(layout.scoreElements).toBe(layout.queryRows * sequence);
      expect(layout.scoreElements * 4).toBeLessThanOrEqual(256 * 2 ** 20);
      expect(layout.bindingBytes).toBeLessThanOrEqual(2 ** 30);
      expect(blockLayout(true, true, true, 1, size).sequence).toBe(sequence);
    },
  );
  it('switches the FLUX.2 schedule above 4300 target tokens and matches the 2048 × 1088 replay', () => {
    expect(schedule(4300)[2]).toBeCloseTo(0.90957677, 6);
    expect(schedule(4301)[2]).toBeCloseTo(0.7657913, 6);
    const { tokens } = kleinGeometry({ width: 2048, height: 1088 });
    const actual = schedule(tokens);
    [1, 0.95384985, 0.87324864, 0.69664675, 0].forEach((v, i) =>
      expect(actual[i]).toBeCloseTo(v, 6),
    );
  });
  it('uses the ComfyUI schedule for the target alone and sizes the largest attention batch', () => {
    const size = { width: 1024, height: 1024 };
    const layout = blockLayout(false, false, false, 4, size);
    expect(layout).toMatchObject({ sequence: 20992, headBatch: 1, bindingBytes: 738 * 2 ** 20 });
    expect(blockLayout(true, true, true, 4, size).bindingBytes).toBe(492 * 2 ** 20);
    [1, 0.96738404, 0.90814388, 0.76719993, 0].forEach((v, i) =>
      expect(schedule(layout.geometry.tokens)[i]).toBeCloseTo(v, 6),
    );
    expect(kleinGeometry({ width: 2560, height: 1440 }).tokens).toBe(14400);
    for (const width of [0, 15, 17, 512.5, Infinity, NaN]) {
      expect(() => kleinGeometry({ width, height: 512 })).toThrow(/multiples/);
      expect(() => kleinGeometry({ width: 512, height: width })).toThrow(/multiples/);
      expect(() => kleinGeometry({ ...size, reference: { width, height: 512 } })).toThrow(
        /multiples/,
      );
    }
  });
  it('covers Klein projections and attention without partial output tiles', () => {
    for (const [m, n, k] of [
      [1536, 27648, 3072],
      [1408, 9216, 3072],
      [832, 128, 3072],
      [512, 3072, 7680],
      [1024, 128, 3072],
      [1536, 1536, 128],
    ]) {
      for (const subgroup of [true, false]) {
        const shader = gemm(m, n, k, subgroup);
        expect(shader.x * shader.y * (subgroup ? 64 : 32) ** 2).toBe(m * n);
      }
    }
    expect(() => gemm(63, 64, 64, true)).toThrow();
  });
  it('keeps the target grid and advances the first rotary axis by ten per reference', () => {
    const rope = rotaryTable(SEQ + 4 * IMAGE);
    expect(rope.length).toBe(5632 * HEAD);
    expect(rope.subarray(0, SEQ * HEAD)).toEqual(rotaryTable());
    for (const index of [1, 2, 3, 4]) {
      for (const i of [0, 31, 32, 517, IMAGE - 1]) {
        const target = (TEXT + i) * HEAD;
        const source = target + index * IMAGE * HEAD;
        expect(rope[source]).toBeCloseTo(Math.cos(10 * index));
        expect(rope[source + 1]).toBeCloseTo(Math.sin(10 * index));
        expect(rope.slice(source + 32, source + HEAD)).toEqual(
          rope.slice(target + 32, target + HEAD),
        );
      }
    }
  });
  it.each([
    [1, 2560, 8, 200],
    [2, 3584, 4, 196],
    [3, 4608, 3, 243],
    [4, 5632, 2, 242],
  ])(
    'sizes attention, projections and target output for %i references',
    (count, sequence, batch, mib) => {
      const fast = blockLayout(true, true, true, count);
      expect(fast.sequence).toBe(sequence);
      expect(fast.imageRows).toBe((count + 1) * IMAGE);
      expect(fast.deltaElements).toBe(IMAGE * 128);
      expect(fast.bindingBytes).toBe(162 * 2 ** 20);
      const full = blockLayout(true, true, false, count);
      expect(full.bindingBytes).toBe(Math.max(162 * 2 ** 20, full.wideElements * 4));
      expect(sequence % HEAD).toBe(0);
      expect(streamingAttention(sequence, sequence, 4 * H)).toContain(
        `let head=g.y*${sequence * HEAD}u`,
      );
      expect(prepareAttention('img', true, true, sequence)).toContain(`h*${sequence}u+t`);
      const portable = blockLayout(false, false, false, count);
      expect(portable.headBatch).toBe(batch);
      expect(HEADS % batch).toBe(0);
      expect(portable.bindingBytes).toBe(mib * 2 ** 20);
      expect(portable.wideElements * 4).toBeLessThanOrEqual(portable.bindingBytes);
      expect(portable.wideElements).toBeGreaterThanOrEqual(sequence * 3 * H);
      expect(portable.wideElements).toBeGreaterThanOrEqual(portable.mlpRows * 6 * H);
      for (const rows of [sequence, fast.imageRows]) {
        expect(rows % 64).toBe(0);
        expect((rows % portable.mlpRows) % 64).toBe(0);
        const shader = gatedProjection(rows, rows === sequence, true);
        expect(shader.x).toBeLessThanOrEqual(65535);
        expect(shader.x * shader.y * 64 * 32).toBe(rows * 3 * H);
      }
      expect(prepareAttention('single', false, false, sequence)).toContain(`v[j+${sequence}u]`);
    },
  );
  it('rejects invalid reference counts and missing, mismatched or nonfinite references', () => {
    for (const count of [-1, 0.5, KLEIN_MAX_REFERENCES + 1, NaN, Infinity])
      expect(() => blockLayout(true, true, true, count)).toThrow(/references/);
    const reference = new Float32Array(128 * IMAGE);
    validateReference(0);
    validateReference(1, reference);
    expect(() => validateReference(0, reference)).toThrow(/text-only/);
    expect(() => validateReference(1)).toThrow(/reference/);
    expect(() => validateReference(1, reference.subarray(1))).toThrow(/reference/);
    expect(() => validateReference(2, reference)).toThrow(/reference/);
    const four = new Float32Array(4 * reference.length);
    validateReference(4, four);
    four[four.length - 1] = NaN;
    expect(() => validateReference(4, four)).toThrow(/finite/);
  });
  it('reserves full attention scores unless matrix operations and shuffles are both available', () => {
    for (const matrices of [true, false]) {
      for (const subgroups of [true, false]) {
        const layout = blockLayout(matrices, subgroups);
        expect(layout.half).toBe(false);
        expect(blockLayout(matrices, subgroups, true).half).toBe(matrices && subgroups);
        expect(layout.streaming).toBe(matrices && subgroups);
        if (layout.streaming) {
          expect(layout.bindingBytes).toBe(162 * 2 ** 20);
          expect(layout.wideElements).toBe(SEQ * 3 * H);
          expect(layout.deltaElements).toBe(IMAGE * 128);
        } else {
          expect(layout.bindingBytes).toBe(HEADS * SEQ ** 2 * 4);
          expect(layout.wideElements).toBe(SEQ * 6 * H);
          expect(layout.deltaElements).toBe(SEQ * H);
        }
        expect(layout.wideElements * 4).toBeLessThanOrEqual(layout.bindingBytes);
      }
    }
  });
  it('uses half accumulators only in selected block projections and keeps residuals in FP32', () => {
    for (const rows of [TEXT, IMAGE, SEQ]) {
      const qkv = halfQkvProjection(rows);
      expect(qkv.x * qkv.y * 64 ** 2).toBe(rows * 3 * H);
      expect(qkv.code).toContain('y:array<f16>');
      expect(qkv.code).toContain('subgroup_matrix_result<f16,16,16>');
      const gate = gatedProjection(rows, rows === SEQ, true);
      const residual = residualProjection(rows, H, false, true);
      for (const { code } of [gate, residual]) {
        expect(code).toContain('subgroup_matrix_result<f16,16,16>');
        expect(code).toContain('tmp:array<f16');
      }
      expect(residual.code).toContain('y:array<f32>');
      expect(gatedProjection(rows, false).code).toContain('tmp:array<f32');
      expect(gemm(rows, 3 * H, H, true).code).toContain('subgroup_matrix_result<f32,16,16>');
    }
    expect(prepareAttention('txt', true, true)).toContain('src:array<f16>');
    expect(prepareAttention('txt', true)).toContain('src:array<f32>');
    expect(streamingAttention(SEQ, SEQ, 4 * H)).toContain('subgroup_matrix_result<f32,16,16>');
  });
  it('shares FP16 projection shaders across grids and covers every 16-column tile in order', () => {
    for (const projection of [
      halfQkvProjection,
      (rows: number) => gatedProjection(rows, true, true),
      (rows: number) => residualProjection(rows, 4 * H, false, true),
    ]) {
      const { code, x } = projection(64);
      expect(code).toContain(`grid.x/${x}u`);
      expect(code).toContain('base+=64u');
      expect([...code.matchAll(/let p=base\+(\d+)u/g)].map((m) => Number(m[1]))).toEqual([
        0, 16, 32, 48,
      ]);
      for (const rows of [TEXT, SEQ, 1408, 8704]) {
        const grid = projection(rows);
        expect(grid.code).toBe(code);
        expect((grid.x / x) * grid.y * 64).toBe(rows);
      }
    }
  });
  it('pairs every gate with its up projection and preserves the single-block attention prefix', () => {
    for (const rows of [TEXT, IMAGE, SEQ]) {
      const single = rows === SEQ;
      const gate = gatedProjection(rows, single);
      expect(gate.x * gate.y * 64 * 32).toBe(rows * 3 * H);
      expect(gate.code).toContain(`(c+${single ? H : 0}u)*16u`);
      expect(gate.code).toContain(`(c+${3 * H}u)*${H}u`);
      const residual = residualProjection(rows, (single ? 4 : 3) * H, !single);
      expect(residual.x * residual.y * 64 ** 2).toBe(rows * H);
      expect(residual.code).toContain(`modulator[${(single ? 2 : 5) * H}u+`);
    }
  });
  it('packs every head for streaming and transposes V only for the separate attention product', () => {
    expect(SEQ % HEAD).toBe(0);
    for (const stream of ['txt', 'img', 'single'] as const) {
      const portable = prepareAttention(stream, false);
      expect(portable).toContain(`v[j+${SEQ}u]`);
      expect(portable).toContain(`((h*${SEQ}u+t)*128u+c)/2u`);
      expect(prepareAttention(stream, true)).toContain('v[j+1u]');
    }
    for (const single of [false, true]) {
      const code = streamingAttention(SEQ, SEQ, (single ? 4 : 1) * H);
      expect(code).toContain(`let start=g.x*${16 * H * (single ? 4 : 1)}u`);
      // Eight key tiles and eight output tiles, each with eight terms.
      expect(code.match(/subgroupMatrixMultiplyAccumulate/g)).toHaveLength(2 * (HEAD / 16) ** 2);
    }
  });
});
