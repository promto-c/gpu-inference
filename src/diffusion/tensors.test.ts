import { describe, expect, it } from 'vitest';
import { openTensors } from './tensors';

function file(header: string, payload: number) {
  const data = new TextEncoder().encode(header);
  const prefix = new ArrayBuffer(8);
  new DataView(prefix).setBigUint64(0, BigInt(data.length), true);
  return new Blob([prefix, data, new Uint8Array(payload)]);
}

const tensor = (start: number, end: number, shape = [(end - start) / 4], dtype = 'F32') => ({
  dtype,
  shape,
  data_offsets: [start, end],
});

describe('SafeTensors header validation', () => {
  it('accepts unordered entries, scalar and empty tensors, metadata and unused I64', async () => {
    const data = file(
      JSON.stringify({
        c: tensor(4, 12, [1], 'I64'),
        empty: tensor(4, 4, [0, 2]),
        a: tensor(0, 4, []),
        __metadata__: { format: 'pt' },
      }),
      12,
    );
    const reader = await openTensors(data);
    expect(reader.dtype('c')).toBe('I64');
    expect(reader.slice('a', 'F32', []).size).toBe(4);
    expect(reader.slice('empty', 'F32', [0, 2]).size).toBe(0);
    expect(() => reader.slice('a', 'F32', [1])).toThrow(/Unexpected tensor/);
    expect(reader.dtype('__metadata__')).toBeUndefined();
  });

  it.each([
    ['overlap', { a: tensor(0, 4), b: tensor(0, 4) }, 4],
    ['hole', { a: tensor(0, 4), b: tensor(8, 12) }, 12],
    ['unindexed tail', { a: tensor(0, 4) }, 8],
    ['out-of-file', { a: tensor(0, 8) }, 4],
    ['negative shape', { a: tensor(0, 4, [-1, -1]) }, 4],
    ['unsafe size', { a: tensor(0, 4, [2 ** 52, 2 ** 52]) }, 4],
    ['wrong length', { a: tensor(0, 4, [2]) }, 4],
    ['wrong metadata', { a: tensor(0, 4), __metadata__: { format: 1 } }, 4],
  ])('rejects %s before reading payload', async (_name, header, bytes) => {
    await expect(openTensors(file(JSON.stringify(header), bytes))).rejects.toThrow(/Invalid/);
  });

  it('rejects escaped duplicate tensor keys and duplicate nested keys', async () => {
    const entry = JSON.stringify(tensor(0, 4));
    await expect(
      openTensors(file('{"a":' + entry + ',"\\u0061":' + entry + '}', 4)),
    ).rejects.toThrow(/Duplicate/);
    await expect(
      openTensors(file('{"a":{"dtype":"F32","shape":[1],"shape":[1],"data_offsets":[0,4]}}', 4)),
    ).rejects.toThrow(/Duplicate/);
  });
});
