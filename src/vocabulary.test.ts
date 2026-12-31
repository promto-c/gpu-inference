import { describe, expect, it } from 'vitest';
import { vocabularyShardSize, packVocabularyHistory } from './vocabulary';

const shape = { hidden: 2048, size: 152680, epsilon: 1e-6, halfLogits: true };
const limits = {
  maxStorageBufferBindingSize: 128 * 1024 * 1024,
  maxBufferSize: 256 * 1024 * 1024,
  maxComputeWorkgroupsPerDimension: 65535,
};

describe('vocabulary sharding', () => {
  it('bounds the head by storage bindings and dispatch limits', () => {
    expect(vocabularyShardSize(shape, limits)).toBe(16384);
    expect(vocabularyShardSize(shape, { ...limits, maxStorageBufferBindingSize: 4096 })).toBe(1);
    expect(vocabularyShardSize(shape, { ...limits, maxComputeWorkgroupsPerDimension: 128 })).toBe(
      128,
    );
    expect(vocabularyShardSize({ ...shape, size: 7 }, limits)).toBe(7);
  });
  it('rejects incompatible shapes and insufficient binding limits', () => {
    expect(() => vocabularyShardSize({ ...shape, hidden: 33 }, limits)).toThrow();
    expect(() => vocabularyShardSize({ ...shape, size: 0 }, limits)).toThrow();
    expect(() => vocabularyShardSize(shape, { ...limits, maxBufferSize: 2048 })).toThrow();
  });
});

describe('packed vocabulary history', () => {
  it('packs boundary bits without leaking state between requests', () => {
    expect(Array.from(packVocabularyHistory(65, new Set([0, 31, 32, 64])))).toEqual([
      0x80000001, 1, 1,
    ]);
    expect(Array.from(packVocabularyHistory(65, new Set()))).toEqual([0, 0, 0]);
    expect(packVocabularyHistory(152680, new Set()).byteLength).toBe(19088);
  });
  it('rejects invalid IDs before GPU submission', () => {
    for (const id of [-1, 65, NaN, 1.5])
      expect(() => packVocabularyHistory(65, new Set([id]))).toThrow('Invalid previous token ID.');
  });
});
