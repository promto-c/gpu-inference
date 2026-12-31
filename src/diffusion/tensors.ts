export type Dtype = 'F8_E4M3' | 'BF16' | 'F32' | 'F16' | 'U8';

/** A source can lend verified ranges to a synchronous consumer in file
 * order. Views need only stay valid for the duration of the callback. */
export type TensorBytes =
  | Blob
  | {
      size: number;
      arrayBuffer(): Promise<ArrayBuffer>;
      prefetch?(): void;
      readChunks(consume: (bytes: Uint8Array<ArrayBuffer>) => void): Promise<void>;
    };
export interface TensorSource<T extends TensorBytes = TensorBytes> {
  readonly size: number;
  slice(start: number, end: number): T;
}

function record(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

// The reader can validate metadata for unused tensors of standard storage
// types as well. The public slice API admits only the inference dtypes above.
const storageBits: Readonly<Record<string, number>> = Object.freeze({
  BOOL: 8,
  U8: 8,
  I8: 8,
  F8_E4M3: 8,
  F8_E5M2: 8,
  F8_E8M0: 8,
  F8_E4M3FNUZ: 8,
  F8_E5M2FNUZ: 8,
  U16: 16,
  I16: 16,
  BF16: 16,
  F16: 16,
  U32: 32,
  I32: 32,
  F32: 32,
  U64: 64,
  I64: 64,
  F64: 64,
  C64: 64,
  C128: 128,
  F4: 4,
  F6_E2M3: 6,
  F6_E3M2: 6,
});

interface TensorEntry {
  dtype: string;
  shape: number[];
  start: number;
  end: number;
}

// JSON.parse already verifies grammar; walk its tokens to reject duplicate
// object keys instead of allowing the later value to silently replace one.
function rejectDuplicateKeys(text: string): void {
  const stack: (Set<string> | null)[] = [];
  for (const match of text.matchAll(/"(?:[^"\\]|\\[\s\S])*"|[{}]|\[|\]/g)) {
    const token = match[0];
    if (token === '{') stack.push(new Set());
    else if (token === '[') stack.push(null);
    else if (token === '}' || token === ']') stack.pop();
    else {
      const keys = stack.at(-1);
      if (!keys) continue;
      let end = match.index + token.length;
      while (end < text.length && /\s/.test(text[end])) end++;
      if (text[end] !== ':') continue;
      const key = JSON.parse(token) as string;
      if (keys.has(key)) throw new Error('Duplicate safetensors header key ' + key);
      keys.add(key);
    }
  }
}

function checkedEntries(header: Record<string, unknown>, payloadBytes: number) {
  const entries = new Map<string, TensorEntry>();
  for (const [name, raw] of Object.entries(header)) {
    if (name === '__metadata__') {
      if (!record(raw) || !Object.values(raw).every((v) => typeof v === 'string'))
        throw new Error('Invalid safetensors metadata');
      continue;
    }
    if (
      !record(raw) ||
      typeof raw.dtype !== 'string' ||
      !Object.hasOwn(storageBits, raw.dtype) ||
      !Array.isArray(raw.shape) ||
      !raw.shape.every((n) => Number.isSafeInteger(n) && n >= 0) ||
      !Array.isArray(raw.data_offsets) ||
      raw.data_offsets.length !== 2
    )
      throw new Error('Invalid tensor header ' + name);
    const [start, end] = raw.data_offsets;
    const elements = raw.shape.includes(0) ? 0 : raw.shape.reduce((a, b) => a * b, 1);
    const bits = elements * storageBits[raw.dtype];
    if (
      !Number.isSafeInteger(elements) ||
      !Number.isSafeInteger(bits) ||
      bits % 8 ||
      !Number.isSafeInteger(start) ||
      !Number.isSafeInteger(end) ||
      start < 0 ||
      end - start !== bits / 8 ||
      end > payloadBytes
    )
      throw new Error('Invalid tensor bounds ' + name);
    entries.set(name, { dtype: raw.dtype, shape: raw.shape, start, end });
  }
  // Metadata is bounded by the header limit. No weight payload is read here.
  const sorted = [...entries.values()].sort((a, b) => a.start - b.start || a.end - b.end);
  let cursor = 0;
  for (const entry of sorted) {
    if (entry.start !== cursor) throw new Error('Invalid tensor bounds: overlapping ranges or gap');
    cursor = entry.end;
  }
  if (cursor !== payloadBytes) throw new Error('Invalid tensor bounds: unindexed payload');
  return entries;
}

/** Read only the validated header and requested tensors. Never materialize a whole checkpoint. */
export async function openTensors<T extends TensorBytes>(file: TensorSource<T>) {
  if (!Number.isSafeInteger(file.size) || file.size < 9)
    throw new Error('Missing safetensors header');
  const prefix = await file.slice(0, 8).arrayBuffer();
  if (prefix.byteLength !== 8) throw new Error('Invalid safetensors header length');
  const length = Number(new DataView(prefix).getBigUint64(0, true));
  if (length < 2 || length > 1024 * 1024 || length + 8 > file.size)
    throw new Error('Invalid safetensors header length');
  const bytes = await file.slice(8, 8 + length).arrayBuffer();
  if (bytes.byteLength !== length) throw new Error('Invalid safetensors header length');
  const text = new TextDecoder('utf-8', { fatal: true }).decode(bytes);
  if (!text.startsWith('{')) throw new Error('Invalid safetensors header');
  const header: unknown = JSON.parse(text);
  if (!record(header)) throw new Error('Invalid safetensors header');
  rejectDuplicateKeys(text);
  const entries = checkedEntries(header, file.size - length - 8);
  const dtype = (name: string) => entries.get(name)?.dtype;
  const slice = (name: string, dtype: Dtype, shape: number[]) => {
    const entry = entries.get(name);
    if (
      !entry ||
      entry.dtype !== dtype ||
      shape.length !== entry.shape.length ||
      !shape.every((n, i) => n === entry.shape[i])
    )
      throw new Error('Unexpected tensor ' + name);
    const result = file.slice(8 + length + entry.start, 8 + length + entry.end);
    if (result.size !== entry.end - entry.start) throw new Error('Invalid tensor bounds ' + name);
    return result;
  };
  return { slice, dtype };
}
