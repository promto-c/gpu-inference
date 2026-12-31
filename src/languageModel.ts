import { sha256Hex } from './weightSupport';
import { ComputeContext } from './device';
import {
  DecoderStack,
  projectionNames,
  validateDecoderShape,
  type DecoderShape,
  type DecoderLayerWeights,
  type ProjectionName,
} from './decoder';
import { projectionLayout } from './gemv';
import { GreedyGenerator, decodeHalf, type GenerationInput } from './generation';
import { VocabularyHead } from './vocabulary';

export const LANGUAGE_FP16_FORMAT = 'bb-language-fp16-v1';
export const LANGUAGE_Q8_FORMAT = 'bb-language-q8-block32-v1';
export const LANGUAGE_MIXED_FORMAT = 'bb-language-mixed-block32-v1';
export type LanguageFormat =
  typeof LANGUAGE_FP16_FORMAT | typeof LANGUAGE_Q8_FORMAT | typeof LANGUAGE_MIXED_FORMAT;
export type LanguageProjectionFormat = 'fp16' | 'q8';
export type LanguageLayerPrecision = Readonly<Record<ProjectionName, LanguageProjectionFormat>>;
export const VOCAB_SHARD_ROWS = 16384;
const MAX_FILE_BYTES = 128 * 1024 ** 2;
const MAX_PACKAGE_BYTES = 8 * 1024 ** 3;
const SHA = /^[a-f0-9]{64}$/;
const norms = ['input', 'post', 'q', 'k'] as const;

type WeightShape = Omit<DecoderShape, 'capacity'>;
interface Receipt {
  readonly bytes: number;
  readonly sha256: string;
}
export interface LanguageManifest {
  readonly format: LanguageFormat;
  readonly checkpoint: string;
  readonly revision: string;
  readonly shape: WeightShape;
  readonly vocabSize: number;
  readonly halfLogits: true;
  readonly files: Readonly<Record<string, Receipt>>;
  readonly sourceSha256: readonly string[];
  readonly layerPrecision?: readonly LanguageLayerPrecision[];
}
// A generated ArrayBuffer transfers ownership at verification; Blob inputs
// remain immutable and can be retained for embedding lookups.
export type CheckpointFile = Blob | ArrayBuffer;
export type CheckpointReader = (name: string) => Promise<CheckpointFile>;
export function checkpointFileSize(file: CheckpointFile): number {
  return file instanceof ArrayBuffer ? file.byteLength : file.size;
}

function filename(role: string, index: number) {
  return role + '-' + String(index).padStart(2, '0') + '.bin';
}

export function languageLayerLayout(
  shape: WeightShape,
  format: LanguageFormat = LANGUAGE_FP16_FORMAT,
  precision?: LanguageLayerPrecision,
) {
  if (
    format !== LANGUAGE_FP16_FORMAT &&
    format !== LANGUAGE_Q8_FORMAT &&
    format !== LANGUAGE_MIXED_FORMAT
  )
    throw new Error('Unsupported language format.');
  if (format === LANGUAGE_MIXED_FORMAT) {
    if (
      !precision ||
      Object.keys(precision).length !== projectionNames.length ||
      projectionNames.some(
        (name) =>
          !Object.hasOwn(precision, name) ||
          (precision[name] !== 'fp16' && precision[name] !== 'q8'),
      )
    )
      throw new Error('Invalid language layer precision.');
  } else if (precision !== undefined) {
    throw new Error('Unexpected language layer precision.');
  }
  const formats = Object.fromEntries(
    projectionNames.map((name) => [
      name,
      precision?.[name] ?? (format === LANGUAGE_Q8_FORMAT ? 'q8' : 'fp16'),
    ]),
  ) as Record<ProjectionName, LanguageProjectionFormat>;
  const { hidden: h, kvHeads, dim, intermediate: m } = shape;
  const k = kvHeads * dim;
  const sizes: Record<ProjectionName, readonly [number, number]> = {
    q: [h, h],
    k: [h, k],
    v: [h, k],
    o: [h, h],
    gate: [h, m],
    up: [h, m],
    down: [m, h],
  };
  let offset = 0;
  const take = (bytes: number) => {
    const slice = { offset, bytes };
    offset += bytes;
    return slice;
  };
  const normalization = Object.fromEntries(
    norms.map((name) => [name, take((name === 'q' || name === 'k' ? dim : h) * 4)]),
  ) as Record<(typeof norms)[number], { offset: number; bytes: number }>;
  const projections = Object.fromEntries(
    projectionNames.map((name) => {
      const [inputSize, outputSize] = sizes[name];
      return [name, take(projectionLayout({ inputSize, outputSize }, formats[name]).weightBytes)];
    }),
  ) as Record<ProjectionName, { offset: number; bytes: number }>;
  const scales: Partial<Record<ProjectionName, { offset: number; bytes: number }>> = {};
  for (const name of projectionNames) {
    if (formats[name] !== 'q8') continue;
    const [inputSize, outputSize] = sizes[name];
    scales[name] = take(projectionLayout({ inputSize, outputSize }, 'q8').scaleBytes);
  }
  return { norms: normalization, projections, scales, formats, bytes: offset };
}

export function languageFileLayout(
  shape: WeightShape,
  vocabSize: number,
  format: LanguageFormat = LANGUAGE_FP16_FORMAT,
  precision?: readonly LanguageLayerPrecision[],
): ReadonlyMap<string, number> {
  validateDecoderShape({ ...shape, capacity: 1 });
  if (
    shape.layers > 64 ||
    shape.hidden > 8192 ||
    shape.intermediate > 32768 ||
    !Number.isSafeInteger(vocabSize) ||
    vocabSize < 1 ||
    vocabSize > 262144
  )
    throw new Error('Language model dimensions exceed v1 limits.');
  if (
    format === LANGUAGE_MIXED_FORMAT
      ? !Array.isArray(precision) || precision.length !== shape.layers
      : precision !== undefined
  )
    throw new Error('Invalid language precision inventory.');
  const files = new Map<string, number>();
  for (let i = 0; i < shape.layers; i++)
    files.set(filename('layer', i), languageLayerLayout(shape, format, precision?.[i]).bytes);
  for (let i = 0; i < Math.ceil(vocabSize / VOCAB_SHARD_ROWS); i++) {
    const bytes = Math.min(VOCAB_SHARD_ROWS, vocabSize - i * VOCAB_SHARD_ROWS) * shape.hidden * 2;
    files.set(filename('embed', i), bytes);
    files.set(filename('head', i), bytes);
  }
  files.set('norm.bin', shape.hidden * 4);
  if (
    [...files.values()].some((n) => n < 4 || n > MAX_FILE_BYTES || n % 4) ||
    [...files.values()].reduce((a, b) => a + b, 0) > MAX_PACKAGE_BYTES
  )
    throw new Error('Language model exceeds v1 byte limits.');
  return files;
}

export async function verifiedBytes(blob: CheckpointFile, receipt: Receipt): Promise<ArrayBuffer> {
  if (
    checkpointFileSize(blob) !== receipt.bytes ||
    typeof receipt.sha256 !== 'string' ||
    !SHA.test(receipt.sha256)
  )
    throw new Error('Checkpoint file size or checksum is invalid.');
  const bytes =
    blob instanceof ArrayBuffer
      ? structuredClone(blob, { transfer: [blob] })
      : await blob.arrayBuffer();
  const hash = await sha256Hex(bytes);
  if (hash !== receipt.sha256) throw new Error('Checkpoint checksum mismatch.');
  return bytes;
}

/** The expected manifest digest is a caller-supplied trust pin, not a signature. */
export async function readLanguageManifest(
  read: CheckpointReader,
  expectedSha256: string,
): Promise<LanguageManifest> {
  const blob = await read('manifest.json');
  if (checkpointFileSize(blob) < 1 || checkpointFileSize(blob) > 65536)
    throw new Error('Invalid language manifest size.');
  const bytes = await verifiedBytes(blob, {
    bytes: checkpointFileSize(blob),
    sha256: expectedSha256,
  });
  const m = JSON.parse(new TextDecoder('utf-8', { fatal: true }).decode(bytes)) as LanguageManifest;
  if (
    (m?.format !== LANGUAGE_FP16_FORMAT &&
      m?.format !== LANGUAGE_Q8_FORMAT &&
      m?.format !== LANGUAGE_MIXED_FORMAT) ||
    m.halfLogits !== true ||
    typeof m.checkpoint !== 'string' ||
    !m.checkpoint.length ||
    m.checkpoint.length > 128 ||
    typeof m.revision !== 'string' ||
    !/^[a-f0-9]{40}$/.test(m.revision) ||
    !m.shape ||
    typeof m.shape.epsilon !== 'number' ||
    !m.files ||
    typeof m.files !== 'object' ||
    Array.isArray(m.files) ||
    !Array.isArray(m.sourceSha256) ||
    m.sourceSha256.length !== (m.format === LANGUAGE_FP16_FORMAT ? m.shape.layers * 2 + 2 : 1) ||
    !m.sourceSha256.every((v) => typeof v === 'string' && SHA.test(v))
  )
    throw new Error('Unsupported language model manifest.');
  const shapeKeys = ['hidden', 'heads', 'kvHeads', 'dim', 'intermediate', 'epsilon', 'layers'];
  if (
    Object.keys(m.shape).length !== shapeKeys.length ||
    shapeKeys.some((k) => !Object.hasOwn(m.shape, k))
  )
    throw new Error('Invalid language weight shape.');
  const expected = languageFileLayout(m.shape, m.vocabSize, m.format, m.layerPrecision);
  if (Object.keys(m.files).length !== expected.size)
    throw new Error('Invalid checkpoint file inventory.');
  for (const [name, bytes] of expected) {
    const file = m.files[name];
    if (
      !Object.hasOwn(m.files, name) ||
      file?.bytes !== bytes ||
      typeof file.sha256 !== 'string' ||
      !SHA.test(file.sha256)
    )
      throw new Error('Invalid checkpoint file receipt: ' + name);
  }
  return Object.freeze({
    ...m,
    shape: Object.freeze({ ...m.shape }),
    files: Object.freeze(
      Object.fromEntries(Object.entries(m.files).map(([k, v]) => [k, Object.freeze({ ...v })])),
    ),
    sourceSha256: Object.freeze([...m.sourceSha256]),
    ...(m.layerPrecision
      ? {
          layerPrecision: Object.freeze(
            m.layerPrecision.map((layer) => Object.freeze({ ...layer })),
          ),
        }
      : {}),
  });
}

async function readEmbeddingRows(
  embeddings: readonly Blob[],
  manifest: LanguageManifest,
  ids: readonly number[],
) {
  const h = manifest.shape.hidden;

  const result = new Float32Array(ids.length * h);
  const rows = new Map<number, Float32Array>();
  for (let i = 0; i < ids.length; i++) {
    const id = ids[i];
    if (!Number.isSafeInteger(id) || id < 0 || id >= manifest.vocabSize)
      throw new Error('Invalid language embedding token.');
    let row = rows.get(id);
    if (!row) {
      const offset = (id % VOCAB_SHARD_ROWS) * h * 2;
      const bytes = await embeddings[Math.floor(id / VOCAB_SHARD_ROWS)]
        .slice(offset, offset + h * 2)
        .arrayBuffer();
      if (bytes.byteLength !== h * 2) throw new Error('Truncated embedding row.');
      row = Float32Array.from(new Uint16Array(bytes), decodeHalf);
      if (!row.every(Number.isFinite)) throw new Error('Nonfinite embedding row.');
      rows.set(id, row);
    }
    result.set(row, i * h);
  }
  return result;
}
/** Owns one resident language model and its context, never the borrowed device.
 * A new capacity is chosen at load time. Weights are never prompt-specific. */
export class LanguageModel {
  private busy = false;
  private readers = 0;
  private closed = false;
  private constructor(
    readonly manifest: LanguageManifest,
    readonly fingerprint: string,
    private readonly ctx: ComputeContext,
    private readonly stack: DecoderStack,
    private readonly head: VocabularyHead,
    private readonly generator: GreedyGenerator,
    private readonly embeddings: Blob[],
  ) {}

  /** Logical live GPU buffer bytes in this model's own context. */
  get allocatedBytes(): number {
    return this.ctx.allocatedBytes;
  }

  static async open(
    device: GPUDevice,
    read: CheckpointReader,
    manifestSha256: string,
    capacity: number,
    options: {
      signal?: AbortSignal;
      onFile?: (name: string) => void;
      validate?: (manifest: LanguageManifest) => void;
    } = {},
  ): Promise<LanguageModel> {
    const abort = () => {
      if (options.signal?.aborted) throw new DOMException('Model load cancelled.', 'AbortError');
    };
    abort();
    const manifest = await readLanguageManifest(read, manifestSha256);
    options.validate?.(manifest);
    abort();
    const shape = { ...manifest.shape, capacity };
    validateDecoderShape(shape);
    if ((capacity + 128) * 4 > device.limits.maxComputeWorkgroupStorageSize)
      throw new Error('Language context capacity exceeds device limits.');
    const ctx = new ComputeContext(device);
    const checked = async (name: string) => {
      abort();
      const blob = await read(name);
      const bytes = await verifiedBytes(blob, manifest.files[name]);
      abort();
      ctx.assertActive();
      options.onFile?.(name);
      return { blob, bytes };
    };
    const embeddings: Blob[] = [];
    const h = shape.hidden;
    const shardCount = Math.ceil(manifest.vocabSize / VOCAB_SHARD_ROWS);
    let stack: DecoderStack | undefined, head: VocabularyHead | undefined;
    let lastHead: { index: number; bytes: ArrayBuffer } | undefined;
    const loadHead = async (offset: number, count: number) => {
      const out = new Uint8Array(count * h * 2);
      let written = 0;
      while (count) {
        const index = Math.floor(offset / VOCAB_SHARD_ROWS);
        if (lastHead?.index !== index)
          lastHead = { index, bytes: (await checked(filename('head', index))).bytes };
        const start = offset % VOCAB_SHARD_ROWS;
        const n = Math.min(count, VOCAB_SHARD_ROWS - start);
        out.set(new Uint8Array(lastHead.bytes, start * h * 2, n * h * 2), written * h * 2);
        offset += n;
        count -= n;
        written += n;
      }
      return out.buffer;
    };
    device.pushErrorScope('validation');
    device.pushErrorScope('out-of-memory');
    let scopesOpen = true;
    try {
      stack = await DecoderStack.create(ctx, shape, async (index) => {
        const layout = languageLayerLayout(
          shape,
          manifest.format,
          manifest.layerPrecision?.[index],
        );
        const { bytes } = await checked(filename('layer', index));
        const slice = (v: { offset: number; bytes: number }) =>
          bytes.slice(v.offset, v.offset + v.bytes);
        return {
          norms: Object.fromEntries(
            norms.map((name) => [name, slice(layout.norms[name])]),
          ) as DecoderLayerWeights['norms'],
          projections: Object.fromEntries(
            projectionNames.map((name) => [
              name,
              {
                format: layout.formats[name],
                weights: slice(layout.projections[name]),
                ...(layout.scales[name] ? { scales: slice(layout.scales[name]!) } : {}),
              },
            ]),
          ) as DecoderLayerWeights['projections'],
        };
      });
      head = await VocabularyHead.create(
        ctx,
        { hidden: h, size: manifest.vocabSize, epsilon: shape.epsilon, halfLogits: true },
        (await checked('norm.bin')).bytes,
        loadHead,
      );
      lastHead = undefined;
      for (let i = 0; i < shardCount; i++) {
        const { blob, bytes } = await checked(filename('embed', i));
        embeddings.push(blob instanceof ArrayBuffer ? new Blob([bytes]) : blob);
      }
      await device.queue.onSubmittedWorkDone();
      abort();
      ctx.assertActive();
      const oom = await device.popErrorScope();
      const invalid = await device.popErrorScope();
      scopesOpen = false;
      if (oom || invalid) throw new Error((oom || invalid)?.message);
      const generator = new GreedyGenerator(ctx, stack, head, async (id) =>
        readEmbeddingRows(embeddings, manifest, [id]),
      );
      return new LanguageModel(manifest, manifestSha256, ctx, stack, head, generator, embeddings);
    } catch (error) {
      // The context owns every buffer even if model creation stopped mid-layer.
      ctx.dispose();
      throw error;
    } finally {
      if (scopesOpen) {
        try {
          await device.popErrorScope();
        } finally {
          await device.popErrorScope();
        }
      }
    }
  }

  get capacity() {
    return this.stack.shape.capacity;
  }

  async embed(ids: readonly number[]): Promise<Float32Array> {
    this.assertActive();
    if (ids.length > this.capacity) throw new Error('Language embedding request exceeds capacity.');
    this.readers++;
    try {
      const result = await readEmbeddingRows(this.embeddings, this.manifest, ids);
      this.assertActive();
      return result;
    } finally {
      this.readers--;
    }
  }

  async generate(input: GenerationInput) {
    this.assertActive();
    if (this.busy) throw new Error('Language model is busy.');
    this.busy = true;
    try {
      return await this.generator.generate(input);
    } finally {
      this.busy = false;
    }
  }

  private assertActive() {
    if (this.closed) throw new Error('Language model is closed.');
    this.ctx.assertActive();
  }

  dispose() {
    if (this.closed) return;
    if (this.busy || this.readers) throw new Error('Cannot dispose an active language model.');
    this.closed = true;
    try {
      try {
        this.head.dispose();
      } finally {
        this.stack.dispose();
      }
    } finally {
      this.embeddings.length = 0;
      this.ctx.dispose();
    }
  }
}
