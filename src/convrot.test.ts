import { describe, expect, it } from 'vitest';
import { convRotShader, prepareConvRot } from './convrot';
import { gemvShader, projectionLayout } from './gemv';
import { gemmShader } from './gemm';
import type { ComputeContext } from './device';

describe('ConvRot and rowwise INT8 projection', () => {
  it('stores only one scale per output row', () => {
    const shape = { inputSize: 2048, outputSize: 6144 };
    expect(projectionLayout(shape, 'q8-row')).toEqual({
      weightBytes: 12582912,
      scaleBytes: 24576,
    });
    expect(gemvShader(shape, 'q8-row')).toContain('partial[0]*scales[row]');
    expect(gemmShader(shape, 'q8-row', 17)).toContain('acc[r*4u+c]*scales[channel]');
    expect(gemmShader(shape, 'q8-row', 17, 'identity')).toContain(
      '@binding(4) var<storage,read> bias',
    );
  });
  it('uses the normalized regular group-256 transform', () => {
    const shader = convRotShader();
    expect(shader).toContain('stride*=4u');
    expect(shader).toContain('3u-i/stride%4u');
    expect(shader).toContain('*0.0625');
  });
  it('rejects aliased or unaligned activation scratch before compiling', async () => {
    const ctx = { assertActive() {}, owns: () => true } as unknown as ComputeContext;
    const a = { size: 1024 } as GPUBuffer;
    await expect(prepareConvRot(ctx, a, a)).rejects.toThrow('Invalid ConvRot');
  });
});
