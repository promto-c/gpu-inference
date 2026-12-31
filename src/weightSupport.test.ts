import { describe, expect, it } from 'vitest';
import { packOihwHalf, sha256Hex } from './weightSupport';

describe('shared checkpoint weight layout', () => {
  it.each([
    [256, 256, 9, 256, false],
    [64, 68, 9, 80, false],
    [384, 3, 256, 768, true],
  ] as const)(
    'preserves original OIHW bits and zero padding for %i x %i x %i (inner %i, flattened %s)',
    (outputs, inputs, taps, inner, flattened) => {
      const raw = Uint16Array.from({ length: outputs * inputs * taps }, (_, i) => (i * 13) & 65535);
      const expected = new Uint16Array((flattened ? 1 : taps) * outputs * inner);
      for (let i = 0; i < raw.length; i++) {
        const tap = i % taps,
          ch = Math.floor(i / taps) % inputs,
          o = Math.floor(i / (inputs * taps));
        expected[flattened ? o * inner + tap * inputs + ch : (tap * outputs + o) * inner + ch] =
          raw[i];
      }
      const actual = packOihwHalf(raw, outputs, inputs, taps, inner, flattened);
      expect(actual.length).toBe(expected.length);
      expect(actual.every((value, i) => value === expected[i])).toBe(true);
    },
  );
  it('rejects out-of-bounds layout instead of silently truncating', () => {
    expect(() => packOihwHalf(new Uint16Array(9), 1, 1, 9, 1, true)).toThrow();
  });
  it('matches the SHA-256 digest without detaching the input', async () => {
    const bytes = new TextEncoder().encode('abc').buffer;
    expect(await sha256Hex(bytes)).toBe(
      'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad',
    );
    expect(bytes.byteLength).toBe(3);
  });
});
