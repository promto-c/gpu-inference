import { describe, expect, it } from 'vitest';
import { inputMajorFp16RegisterShader, selectMatrixKernel } from './matrixKernels';

const features = new Set(['shader-f16', 'subgroups', 'chromium-experimental-subgroup-matrix']);
const info = {
  subgroupMinSize: 32,
  subgroupMaxSize: 32,
  subgroupMatrixConfigs: [
    { M: 16, N: 16, K: 16, componentType: 'f16', resultComponentType: 'f32' },
  ],
};

describe('native matrix kernel selection', () => {
  it('keeps the qualified matrix tier and explicitly allows portable tests', () => {
    expect(selectMatrixKernel(features, info)).toEqual({
      tier: 'subgroup-matrix',
      requiredFeatures: [...features],
    });
    expect(selectMatrixKernel(features, info, false)).toEqual({
      tier: 'portable-f16',
      requiredFeatures: ['shader-f16'],
    });
  });
  it('does not require a fixed subgroup size for the portable tier', () => {
    for (const widths of [
      [64, 64],
      [64, 128],
      [16, 32],
      [128, 128],
    ]) {
      expect(
        selectMatrixKernel(features, {
          ...info,
          subgroupMinSize: widths[0],
          subgroupMaxSize: widths[1],
        }),
      ).toEqual({ tier: 'portable-f16', requiredFeatures: ['shader-f16'] });
    }
    expect(selectMatrixKernel(new Set(['shader-f16', 'subgroups']), info).tier).toBe(
      'portable-f16',
    );
    expect(selectMatrixKernel(new Set(), info)).toEqual({
      tier: 'portable-f32',
      requiredFeatures: [],
    });
  });
});
describe('input-major packed half projection', () => {
  it('keeps FP32 activation precision independent of native FP16 storage', () => {
    const precise = inputMajorFp16RegisterShader({ nativeHalf: true });
    const rounded = inputMajorFp16RegisterShader({ nativeHalf: true, halfActivations: true });
    const packed = inputMajorFp16RegisterShader({ nativeHalf: false });
    expect(precise).toContain('ta:array<f32,512>');
    expect(precise).toContain('tb:array<f16,512>');
    expect(rounded).toContain('ta:array<f16,512>');
    expect(packed).toContain('unpack2x16float');
    for (const shader of [precise, rounded, packed]) {
      expect(shader).toContain('sums:array<f32,16>');
      expect(shader).toContain('weight(kb*p.n+c)');
      expect(shader).not.toContain('subgroup');
    }
  });
});
