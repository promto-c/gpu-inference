import { describe, expect, it } from 'vitest';
import { fusedQ4, fusedQ4Gate } from '../diffusion/q4';
import { causalSoftmax } from '../diffusion/qwenKernels';
import { portableStreamingAttention, streamingAttention } from '../diffusion/attention';
import { gemm } from '../diffusion/kernels';
import { captionGeometry, sequenceLayout, zImageDenoiserBindingBytes } from './denoiser';
import { rotary, H } from './kernels';
import { zImageGeometry } from './geometry';

describe('Z-Image and Qwen Q4F16', () => {
  it('tiles real projection sizes and indexes the scale at the weight group boundary', () => {
    for (const [m, n, k, g] of [
      [64, 9728, 2560, 128],
      [512, 2560, 9728, 128],
      [1152, 11520, 3840, 32],
      [1024, 3840, 10240, 32],
    ] as const) {
      const shader = fusedQ4(m, n, k, g);
      expect(shader.x * shader.y * 64 * 64).toBe(m * n);
      expect(shader.code).toContain(`p/${g}u*16u`);
      expect(shader.code).toContain('subgroup_matrix_result<f32,16,16>');
    }
    expect(() => fusedQ4(32, 3840, 3840, 32)).toThrow(/Unaligned/);
    expect(() => fusedQ4(64, 3840, 3800, 32)).toThrow(/shape/);
    expect(() => fusedQ4(64, 48, 3840, 128)).toThrow(/shape/);
  });
  it('generates portable tiled projections and attention without matrix or subgroup features', () => {
    for (const group of [32, 64, 128] as const) {
      const linear = fusedQ4(128, 3840, 10240, group, false);
      const gate = fusedQ4Gate(128, 10240, 3840, group, false);
      expect(linear.x * linear.y * 32 * 32).toBe(128 * 3840);
      expect(gate.x * gate.y * 32 * 32).toBe(128 * 10240);
      for (const shader of [linear, gate]) {
        expect(shader.code).not.toMatch(
          /subgroupMatrix|enable subgroups|chromium_experimental_subgroup_matrix/,
        );
        expect(shader.code).toContain('var sums:array<vec4f,4>');
        expect(shader.code).toContain('var<workgroup> bx:array<f16,512>');
      }
      expect(gate.code).toContain('/256.0');
    }
    const product = gemm(128, 3840, 2560, false, true, 1, true);
    expect(product.code).toContain('tile((g.y*32u+r)*2560u+t,2560u)');
    const attention = portableStreamingAttention(1152, 'buffer', H);
    expect(attention).not.toContain('subgroup');
    expect(attention).toContain('key<keyCount[0]');
    expect(attention).toContain('prob:array<f16,128>');
    expect(attention).toContain('sum=sum*factor+part');
  });
  it('stages two consecutive tiles for short projections and one for long sequences', () => {
    for (const projection of [fusedQ4, fusedQ4Gate]) {
      const short = projection(1152, 10240, H, 32).code;
      expect(short).toContain('tmp:array<f16,2048>');
      expect(short).toContain('base+=32u');
      expect(short.indexOf('let p=base+16u')).toBeGreaterThan(short.indexOf('let p=base+0u'));
      expect(short.match(/subgroupMatrixMultiplyAccumulate/g)).toHaveLength(32);
      const large = projection(4224, 10240, H, 32).code;
      expect(large).toContain('tmp:array<f16,1024>');
      expect(large).toContain('p+=16u');
      expect(large.match(/subgroupMatrixMultiplyAccumulate/g)).toHaveLength(16);
      expect(large.indexOf('let a0=')).toBeLessThan(large.indexOf('workgroupBarrier'));
    }
  });
  it('covers both gate and up projections while accumulating FP32 and returning tiled half activations', () => {
    for (const rows of [128, 1024, 1152, 1536]) {
      const gate = fusedQ4Gate(rows, 10240, H, 32);
      const linear = fusedQ4(rows, 10240, H, 32);
      expect(gate.x * gate.y * 64 * 32).toBe(rows * 10240);
      expect(gate.x * gate.y).toBe(2 * linear.x * linear.y);
      expect(gate.code).toContain('subgroup_matrix_result<f32,16,16>');
      expect(gate.code).toContain('var<storage,read> codesUp:array<u32>');
      expect(gate.code).toContain('var<storage,read_write> out:array<f16>');
      expect(gate.code).toContain('/256.0');
      expect(linear.code).not.toContain('codesUp');
    }
    expect(() => fusedQ4Gate(32, 10240, H, 32)).toThrow(/Unaligned/);
    expect(() => fusedQ4Gate(128, 10232, H, 32)).toThrow(/shape/);
  });
  it('attends to learned padding and masks only the extra GPU rows', () => {
    expect(captionGeometry(1)).toEqual({ caption: 32, padded: 128 });
    expect(captionGeometry(32)).toEqual({ caption: 32, padded: 128 });
    expect(captionGeometry(33)).toEqual({ caption: 64, padded: 128 });
    expect(captionGeometry(129)).toEqual({ caption: 160, padded: 256 });
    expect(captionGeometry(512)).toEqual({ caption: 512, padded: 512 });
    for (const n of [0, -1, 512.5, 513, NaN]) expect(() => captionGeometry(n)).toThrow(/caption/);
    const attention = streamingAttention(1152, 1056, H);
    expect(attention).toContain('>=1056u');
    expect(attention).toContain('let start=g.x*61440u');
    expect(streamingAttention(1152, 'buffer', H)).toContain('>=keyCount[0]');
    expect(causalSoftmax(64, 64)).toContain('g.x%64u+1u');
    expect(causalSoftmax(192, 192)).toContain('array<f32,3>');
  });
  it('packs learned caption rows into unused image tile space without dropping model padding', () => {
    expect(sequenceLayout(1088, 25)).toMatchObject({
      rows: 1152,
      padded: 128,
      captionCapacity: 64,
    });
    expect(sequenceLayout(1088, 65)).toMatchObject({
      rows: 1280,
      padded: 128,
      captionCapacity: 128,
    });
    expect(sequenceLayout(6112, 32)).toMatchObject({
      rows: 6144,
      padded: 128,
      captionCapacity: 32,
    });
    for (let image = 32; image <= 256; image += 32) {
      for (let tokens = 1; tokens <= 512; tokens++) {
        const { rows, captionCapacity, padded } = sequenceLayout(image, tokens);
        if (
          rows % 128 ||
          rows < Math.max(padded, image + captionCapacity) ||
          captionCapacity < tokens ||
          captionCapacity > padded
        )
          throw new Error('Invalid joint storage');
      }
    }
  });
  it('preserves real, learned and GPU-only image padding for rectangular geometry', () => {
    const g = zImageGeometry({ width: 640, height: 432 });
    expect(Object.isFrozen(g)).toBe(true);
    expect(g).toMatchObject({
      columns: 40,
      rows: 27,
      tokens: 1080,
      modelTokens: 1088,
      paddedTokens: 1152,
    });
    const table = rotary(32, 128, g);
    expect(table).toHaveLength((1152 + 128) * 128);
    const phase = (i: number, p: number) => table[i * 128 + 2 * p + 1];
    expect(phase(0, 0)).toBeCloseTo(Math.sin(33));
    expect(phase(40, 16)).toBeCloseTo(Math.sin(1));
    expect(phase(1, 40)).toBeCloseTo(Math.sin(1));
    for (let i = 1080; i < 1088; i++)
      for (let j = 0; j < 64; j++) {
        expect(table[i * 128 + j * 2]).toBe(1);
        expect(phase(i, j)).toBe(0);
      }
    expect(phase(1088, 0)).toBeCloseTo(Math.sin(1));
    expect(phase(1088 + 31, 0)).toBeCloseTo(Math.sin(32));
    expect(table.subarray((1088 + 32) * 128).every((v) => v === 0)).toBe(true);
    expect(streamingAttention(1152, 1088, H)).toContain('>=1088u');
    expect(streamingAttention(1280, 'buffer', H)).toContain('>=keyCount[0]');
    expect(zImageDenoiserBindingBytes({ width: 1024, height: 1024 })).toBeGreaterThan(
      zImageDenoiserBindingBytes(),
    );
    for (const invalid of [
      { width: 641, height: 432 },
      { width: 0, height: 512 },
      { width: 8208, height: 512 },
    ])
      expect(() => zImageGeometry(invalid)).toThrow(/multiples of 16/);
  });
  it('orders temporal, vertical and horizontal phases and starts images after text', () => {
    const IMAGE = zImageGeometry().tokens;
    const table = rotary(32, 128);
    const phase = (i: number, p: number) => table[i * 128 + 2 * p + 1];
    expect(table).toHaveLength((IMAGE + 128) * 128);
    expect(phase(0, 0)).toBeCloseTo(Math.sin(33));
    expect(phase(32, 16)).toBeCloseTo(Math.sin(1));
    expect(phase(1, 40)).toBeCloseTo(Math.sin(1));
    expect(phase(IMAGE, 0)).toBeCloseTo(Math.sin(1));
    expect(phase(IMAGE + 31, 0)).toBeCloseTo(Math.sin(32));
    expect(phase(IMAGE + 32, 0)).toBe(0);
  });
});
