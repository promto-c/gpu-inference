import { describe, expect, it } from 'vitest';
import { gemvShader, projectionLayout } from './gemv';
import { gemmShader } from './gemm';

describe('projection layout', () => {
  it('uses explicit row-major output storage and FP32 Q8 scales', () => {
    expect(projectionLayout({ inputSize: 2048, outputSize: 6144 }, 'fp32').weightBytes).toBe(
      50331648,
    );
    expect(projectionLayout({ inputSize: 2048, outputSize: 6144 }, 'fp16').weightBytes).toBe(
      25165824,
    );
    expect(projectionLayout({ inputSize: 2048, outputSize: 6144 }, 'q8')).toEqual({
      weightBytes: 12582912,
      scaleBytes: 1572864,
    });
  });
  it('rejects invalid shapes and nonaligned blocks', () => {
    expect(() => projectionLayout({ inputSize: 31, outputSize: 1 }, 'q8')).toThrow();
    expect(() => projectionLayout({ inputSize: 32, outputSize: 0 }, 'fp32')).toThrow();
    expect(() => projectionLayout({ inputSize: 32, outputSize: 1.1 }, 'fp16')).toThrow();
  });
  it('uses FP32 accumulation for all storage formats', () => {
    for (const f of ['fp32', 'fp16', 'q8', 'q4'] as const) {
      const code = gemvShader({ inputSize: 32, outputSize: 1 }, f);
      expect(code).toContain('partial:array<f32,128>');
      expect(code).not.toContain('enable f16');
    }
  });
});

describe('prefill and packed Q4', () => {
  it('uses signed low-nibble-first Q4 with a FP32 scale per block', () => {
    expect(projectionLayout({ inputSize: 2048, outputSize: 6144 }, 'q4')).toEqual({
      weightBytes: 6291456,
      scaleBytes: 1572864,
    });
    const code = gemvShader({ inputSize: 32, outputSize: 35 }, 'q4');
    expect(code).toContain('j<8u');
    expect(code).toContain('>> 28');
  });
  it('pads both shared tiles without changing FP32 accumulation or tail handling', () => {
    const shape = { inputSize: 64, outputSize: 35 };
    for (const format of ['fp32', 'fp16'] as const) {
      const compact = gemmShader(shape, format, 17, 'gelu-tanh', 'compact');
      const padded = gemmShader(shape, format, 17, 'gelu-tanh', 'padded');
      expect(compact).toContain('array<f32,1024>');
      expect(padded).toContain('array<f32,1056>');
      expect(padded).toContain('a[r*33u+c]');
      expect(padded).toContain('b[r*33u+c]');
      expect(padded).toContain('fma(av,bv,acc[r*4u+c])');
      expect(padded).toContain('token<M && channel<N');
      expect(padded).not.toContain('enable f16');
    }
  });
  it('generates FP32 accumulation and guards partial output tiles', () => {
    for (const format of ['fp32', 'fp16', 'q8', 'q4'] as const) {
      const code = gemmShader({ inputSize: 64, outputSize: 35 }, format, 17);
      expect(code).toContain('var acc:array<f32,16>');
      expect(code).toContain('token<M && channel<N');
      expect(code).toContain('const M:u32=17u');
      expect(code).not.toContain('enable f16');
    }
  });
});

describe('optional projection epilogue', () => {
  it('preserves the original unbiased shader and uses the correct bias binding', () => {
    const shape = { inputSize: 64, outputSize: 35 };
    expect(gemmShader(shape, 'fp32', 17)).not.toContain('finishProjection');
    expect(gemvShader(shape, 'fp32')).not.toContain('finishProjection');
    for (const format of ['fp32', 'fp16', 'q8', 'q4'] as const) {
      const binding = format === 'q8' || format === 'q4' ? 4 : 3;
      for (const code of [
        gemvShader(shape, format, 'identity'),
        gemmShader(shape, format, 17, 'gelu-tanh'),
      ]) {
        expect(code).toContain('@binding(' + binding + ') var<storage,read> bias');
        expect(code).toContain('finishProjection(');
      }
      expect(gemmShader(shape, format, 17, 'gelu-tanh')).toContain('tanh(');
    }
  });
});

describe('packed FP16 GEMM tile loading', () => {
  it('unpacks each word once and retains FP32 FMA ordering and tail guards', () => {
    const shape = { inputSize: 64, outputSize: 35 };
    const code = gemmShader(shape, 'fp16', 17, 'gelu-tanh', 'padded', 4);
    expect(code).toContain('i=lane*4u');
    expect(code).toContain('i+=256u');
    expect(code.match(/unpack2x16float/g)).toHaveLength(2);
    expect(code).toContain('b[r*33u+c+3u]=pair1.y');
    expect(code).toContain('if(token<M)');
    expect(code).toContain('if(channel<N)');
    expect(code).toContain('fma(av,bv,acc[r*4u+c])');
    expect(code).not.toContain('enable f16');
    expect(() => gemmShader(shape, 'fp32', 17, undefined, 'padded', 4)).toThrow('FP16');
  });
});
