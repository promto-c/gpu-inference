import { afterEach, describe, expect, it, vi } from 'vitest';
import { DecoderStack } from './decoder';
import { VocabularyHead } from './vocabulary';
import {
  LanguageModel,
  LANGUAGE_FP16_FORMAT,
  LANGUAGE_Q8_FORMAT,
  LANGUAGE_MIXED_FORMAT,
  type LanguageLayerPrecision,
  type LanguageFormat,
  languageFileLayout,
  languageLayerLayout,
  readLanguageManifest,
  verifiedBytes,
} from './languageModel';

const shape = {
  hidden: 32,
  heads: 1,
  kvHeads: 1,
  dim: 32,
  intermediate: 64,
  layers: 1,
  epsilon: 1e-6,
};
const digest = async (blob: Blob) =>
  Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', await blob.arrayBuffer())), (b) =>
    b.toString(16).padStart(2, '0'),
  ).join('');
const mixedPrecision: LanguageLayerPrecision = {
  q: 'fp16',
  k: 'q8',
  v: 'fp16',
  o: 'q8',
  gate: 'fp16',
  up: 'q8',
  down: 'q8',
};
async function fixture(format: LanguageFormat = LANGUAGE_FP16_FORMAT) {
  const precision = format === LANGUAGE_MIXED_FORMAT ? [mixedPrecision] : undefined;
  const files = new Map<string, Blob>();
  const receipts: Record<string, { bytes: number; sha256: string }> = {};
  for (const [name, bytes] of languageFileLayout(shape, 4, format, precision)) {
    const raw = new Uint16Array(bytes / 2);
    if (name.startsWith('embed')) raw.fill(0x3c00);
    const blob = new Blob([raw]);
    files.set(name, blob);
    receipts[name] = { bytes, sha256: await digest(blob) };
  }
  const manifest = {
    format,
    checkpoint: 'test/model',
    revision: 'a'.repeat(40),
    shape,
    vocabSize: 4,
    halfLogits: true,
    files: receipts,
    sourceSha256: Array(format === LANGUAGE_FP16_FORMAT ? 4 : 1).fill('b'.repeat(64)),
    layerPrecision: precision,
  };
  const setManifest = async () => {
    const blob = new Blob([JSON.stringify(manifest)]);
    files.set('manifest.json', blob);
    return digest(blob);
  };
  const pin = await setManifest();
  const read = vi.fn(async (name: string) => {
    const f = files.get(name);
    if (!f) throw new Error('missing');
    return f;
  });
  return { files, manifest, pin, read, setManifest };
}

function mockDevice(format: LanguageFormat = LANGUAGE_FP16_FORMAT) {
  const device = {
    limits: { maxComputeWorkgroupStorageSize: 16384 },
    lost: new Promise(() => {}),
    queue: { onSubmittedWorkDone: vi.fn(async () => {}) },
    pushErrorScope: vi.fn(),
    popErrorScope: vi.fn(async () => null),
    destroy: vi.fn(),
  } as unknown as GPUDevice;
  const stack = {
    shape: { ...shape, capacity: 16 },
    dispose: vi.fn(),
    reset: vi.fn(),
    run: vi.fn(),
  };
  const head = {
    shape: { hidden: 32, size: 4, epsilon: 1e-6, halfLogits: true },
    dispose: vi.fn(),
    select: vi.fn(),
  };
  const decoder = vi
    .spyOn(DecoderStack, 'create')
    .mockImplementation(async (_ctx, _shape, load) => {
      const weights = await load(0);
      const down = weights.projections.down;
      expect(down.format).toBe(format === LANGUAGE_FP16_FORMAT ? 'fp16' : 'q8');
      if (format === LANGUAGE_MIXED_FORMAT) {
        expect(weights.projections.q.format).toBe('fp16');
        expect(weights.projections.q.scales).toBeUndefined();
        expect(weights.projections.k.format).toBe('q8');
        expect(weights.projections.k.scales?.byteLength).toBe(32 * 4);
      }
      expect(down.weights.byteLength).toBe(64 * 32 * (down.format === 'q8' ? 1 : 2));
      expect(down.scales?.byteLength).toBe(down.format === 'q8' ? 64 * 4 : undefined);
      return stack as unknown as DecoderStack;
    });
  const vocab = vi
    .spyOn(VocabularyHead, 'create')
    .mockImplementation(async (_ctx, _shape, norm, load) => {
      expect(norm.byteLength).toBe(32 * 4);
      expect((await load(0, 4)).byteLength).toBe(4 * 32 * 2);
      return head as unknown as VocabularyHead;
    });
  return { device, stack, head, decoder, vocab };
}

afterEach(() => vi.restoreAllMocks());

describe('packed language package', () => {
  it('defines exact ordered and nonoverlapping layer layout', () => {
    const layout = languageLayerLayout(shape);
    const regions = [...Object.values(layout.norms), ...Object.values(layout.projections)];
    let offset = 0;
    for (const region of regions) {
      expect(region.offset).toBe(offset);
      offset += region.bytes;
    }
    expect(offset).toBe(layout.bytes);
    expect(languageFileLayout(shape, 16385).get('head-01.bin')).toBe(64);
    expect(() => languageFileLayout({ ...shape, hidden: 8192 }, 4)).toThrow();
  });

  it('loads Q8 layer weights and scale regions without changing embedding or head layout', async () => {
    const layout = languageLayerLayout(shape, LANGUAGE_Q8_FORMAT);
    const regions = [
      ...Object.values(layout.norms),
      ...Object.values(layout.projections),
      ...Object.values(layout.scales!),
    ];
    let offset = 0;
    for (const region of regions) {
      expect(region.offset).toBe(offset);
      offset += region.bytes;
    }
    expect(offset).toBe(layout.bytes);
    const { read, pin } = await fixture(LANGUAGE_Q8_FORMAT);
    const { device } = mockDevice(LANGUAGE_Q8_FORMAT);
    const model = await LanguageModel.open(device, read, pin, 16);
    expect(model.manifest.format).toBe(LANGUAGE_Q8_FORMAT);
    expect(await model.embed([0])).toEqual(new Float32Array(32).fill(1));
    model.dispose();
  });

  it('loads mixed per-projection weights and only the selected Q8 scales', async () => {
    const layout = languageLayerLayout(shape, LANGUAGE_MIXED_FORMAT, mixedPrecision);
    let offset = 0;
    for (const region of [
      ...Object.values(layout.norms),
      ...Object.values(layout.projections),
      ...Object.values(layout.scales),
    ]) {
      expect(region.offset).toBe(offset);
      offset += region.bytes;
    }
    expect(offset).toBe(layout.bytes);
    expect(Object.keys(layout.scales)).toEqual(['k', 'o', 'up', 'down']);
    const { read, pin } = await fixture(LANGUAGE_MIXED_FORMAT);
    const { device } = mockDevice(LANGUAGE_MIXED_FORMAT);
    const model = await LanguageModel.open(device, read, pin, 16);
    expect(model.manifest.layerPrecision).toEqual([mixedPrecision]);
    expect(Object.isFrozen(model.manifest.layerPrecision![0])).toBe(true);
    model.dispose();
  });

  it('rejects incomplete, unknown and unexpected precision inventories', async () => {
    const { read, manifest, setManifest } = await fixture(LANGUAGE_MIXED_FORMAT);
    for (const precision of [
      undefined,
      [],
      [{ ...mixedPrecision, q: 'q4' }],
      [{ ...mixedPrecision, extra: 'q8' }],
    ]) {
      manifest.layerPrecision = precision as LanguageLayerPrecision[] | undefined;
      await expect(readLanguageManifest(read, await setManifest())).rejects.toThrow('precision');
    }
    expect(() => languageFileLayout(shape, 4, LANGUAGE_FP16_FORMAT, [mixedPrecision])).toThrow(
      'precision',
    );
  });

  it('rejects a Q8 manifest carrying an FP16 file layout', async () => {
    const { read, manifest, setManifest } = await fixture(LANGUAGE_Q8_FORMAT);
    manifest.files['layer-00.bin'].bytes = languageLayerLayout(shape).bytes;
    await expect(readLanguageManifest(read, await setManifest())).rejects.toThrow('receipt');
  });

  it('requires a pinned manifest before accepting any file inventory', async () => {
    const { read, pin, manifest, setManifest } = await fixture();
    await expect(readLanguageManifest(read, '0'.repeat(64))).rejects.toThrow('checksum');
    expect((await readLanguageManifest(read, pin)).shape).toEqual(shape);
    manifest.files['../secret.bin'] = { bytes: 4, sha256: '0'.repeat(64) };
    const changed = await setManifest();
    await expect(readLanguageManifest(read, changed)).rejects.toThrow('inventory');
    expect(read.mock.calls.every(([name]) => name === 'manifest.json')).toBe(true);
  });

  it('loads one verified model and reads repeated embeddings without reopening files', async () => {
    const { read, pin, files } = await fixture();
    const { device, stack, head } = mockDevice();
    const model = await LanguageModel.open(device, read, pin, 16);
    expect(read).toHaveBeenCalledTimes(files.size);
    expect(model.capacity).toBe(16);
    expect(model.fingerprint).toBe(pin);
    expect(await model.embed([3, 0, 3])).toEqual(new Float32Array(96).fill(1));
    expect(read).toHaveBeenCalledTimes(files.size);
    await expect(model.embed([4])).rejects.toThrow('token');
    const pending = model.embed([1]);
    expect(() => model.dispose()).toThrow('active');
    await pending;
    model.dispose();
    model.dispose();
    expect(head.dispose).toHaveBeenCalledTimes(1);
    expect(stack.dispose).toHaveBeenCalledTimes(1);
    expect(device.destroy).not.toHaveBeenCalled();
    await expect(model.embed([0])).rejects.toThrow('closed');
  });

  it('rejects a corrupted shard and balances device error scopes', async () => {
    const { read, pin, files } = await fixture();
    const { device, vocab } = mockDevice();
    const bytes = files.get('layer-00.bin')!.size;
    files.set('layer-00.bin', new Blob([new Uint8Array(bytes).fill(255)]));
    await expect(LanguageModel.open(device, read, pin, 16)).rejects.toThrow('checksum');
    expect(vocab).not.toHaveBeenCalled();
    expect(device.pushErrorScope).toHaveBeenCalledTimes(2);
    expect(device.popErrorScope).toHaveBeenCalledTimes(2);
    expect(device.destroy).not.toHaveBeenCalled();
  });

  it('cancels a load before reading any weights', async () => {
    const { read, pin } = await fixture();
    const { device, decoder } = mockDevice();
    const controller = new AbortController();
    controller.abort();
    await expect(
      LanguageModel.open(device, read, pin, 16, { signal: controller.signal }),
    ).rejects.toMatchObject({ name: 'AbortError' });
    expect(read).not.toHaveBeenCalled();
    expect(decoder).not.toHaveBeenCalled();
  });
});

describe('generated checkpoint weight ownership', () => {
  it('transfers ArrayBuffer ownership and verifies exact bytes', async () => {
    const source = new Uint8Array([1, 2, 3, 4]).buffer;
    const sha256 = await digest(new Blob([source]));
    const pending = verifiedBytes(source, { bytes: 4, sha256 });
    expect(source.byteLength).toBe(0);
    expect(Array.from(new Uint8Array(await pending))).toEqual([1, 2, 3, 4]);
  });
  it('rejects a corrupt generated buffer', async () => {
    await expect(
      verifiedBytes(new Uint8Array([1, 2, 3, 4]).buffer, { bytes: 4, sha256: 'a'.repeat(64) }),
    ).rejects.toThrow('checksum');
  });
});
