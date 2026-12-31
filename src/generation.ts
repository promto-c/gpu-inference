import type { ResidentVisionTokens } from './visionEncoder';
import type { PrefillBackend } from './subgroupPrefill';
import { ComputeContext } from './device';
import { DecoderStack } from './decoder';
import { VocabularyHead } from './vocabulary';

export interface GenerationInput {
  readonly prefillBackend?: PrefillBackend;
  readonly promptIds: readonly number[];
  /** Full prompt embeddings, or compact text-only embeddings (prefix then
   * suffix, excluding the visual window) when residentVision is supplied. */
  readonly hidden: Float32Array;
  readonly cos: Float32Array;
  readonly sin: Float32Array;
  readonly residentVision?: { readonly tokens: ResidentVisionTokens; readonly startRow: number };
  readonly deepstack?: ReadonlyMap<number, Float32Array>;
  readonly decodeCos: Float32Array;
  readonly decodeSin: Float32Array;
  readonly maxNewTokens: number;
  readonly eos: readonly number[];
  readonly captureToken: number;
  readonly repetitionPenalty?: number;
  readonly signal?: AbortSignal;
  readonly onToken?: (id: number, count: number) => void;
}

export function decodeHalf(v: number): number {
  const sign = v & 0x8000 ? -1 : 1;
  const exp = (v >> 10) & 31;
  const frac = v & 1023;
  if (exp === 31) return frac ? NaN : sign * Infinity;
  return sign * (exp === 0 ? frac * 2 ** -24 : (1 + frac / 1024) * 2 ** (exp - 15));
}

/** Single-sequence generation. Borrows the context, decoder and vocabulary;
 * owns only per-query buffers. The caller owns model loading and disposal. */
export class GreedyGenerator {
  private busy = false;

  constructor(
    private readonly ctx: ComputeContext,
    private readonly stack: Pick<DecoderStack, 'shape' | 'reset' | 'run'>,
    private readonly head: Pick<VocabularyHead, 'shape' | 'select'>,
    private readonly embed: (id: number) => Promise<Float32Array>,
  ) {
    if (stack.shape.hidden !== head.shape.hidden) throw new Error('Incompatible vocabulary.');
  }

  async generate(input: GenerationInput) {
    if (this.busy) throw new Error('Generator is busy.');
    this.ctx.assertActive();
    const entered = performance.now();
    const { hidden: h, dim: d, capacity, layers } = this.stack.shape;
    const rows = input.promptIds.length;
    const max = input.maxNewTokens;
    const penalty = input.repetitionPenalty ?? 1.05;
    const validId = (id: number) =>
      Number.isSafeInteger(id) && id >= 0 && id < this.head.shape.size;
    const valid = (value: Float32Array, count: number) =>
      value.length === count && value.every(Number.isFinite);
    const resident = input.residentVision;
    if (
      (resident &&
        (input.deepstack !== undefined ||
          resident.tokens.width !== h ||
          !Number.isSafeInteger(resident.tokens.rows) ||
          resident.tokens.rows < 1 ||
          !Number.isSafeInteger(resident.startRow) ||
          resident.startRow < 0 ||
          resident.startRow + resident.tokens.rows > rows ||
          !Number.isSafeInteger(resident.tokens.count) ||
          resident.tokens.count < 2 ||
          resident.tokens.count > layers + 1 ||
          resident.tokens.bytes !== resident.tokens.rows * h * 4 * resident.tokens.count)) ||
      !rows ||
      !Number.isSafeInteger(max) ||
      max < 1 ||
      rows + max > capacity ||
      !input.promptIds.every(validId) ||
      !input.eos.length ||
      !input.eos.every(validId) ||
      !validId(input.captureToken) ||
      input.eos.includes(input.captureToken) ||
      !Number.isFinite(penalty) ||
      penalty < 1 ||
      penalty > 2 ||
      !valid(input.hidden, (rows - (resident?.tokens.rows ?? 0)) * h) ||
      !valid(input.cos, rows * d) ||
      !valid(input.sin, rows * d) ||
      !valid(input.decodeCos, max * d) ||
      !valid(input.decodeSin, max * d) ||
      [...(input.deepstack ?? [])].some(
        ([index, v]) =>
          !Number.isSafeInteger(index) || index < 0 || index >= layers || !valid(v, rows * h),
      )
    )
      throw new Error('Invalid generation inputs or token budget.');
    const abort = () => {
      if (input.signal?.aborted) throw new DOMException('Generation cancelled.', 'AbortError');
    };
    const validationMs = performance.now() - entered;
    this.busy = true;
    const owned: GPUBuffer[] = [];
    const upload = (v: Float32Array) => {
      const b = this.ctx.upload(new Float32Array(v).buffer);
      owned.push(b);
      return b;
    };
    const alloc = (size: number, usage: GPUBufferUsageFlags) => {
      const b = this.ctx.allocate(size * 4, usage | GPUBufferUsage.STORAGE);
      owned.push(b);
      return b;
    };
    try {
      abort();
      this.stack.reset();
      const prefillHidden = resident
          ? alloc(rows * h, GPUBufferUsage.COPY_DST)
          : upload(input.hidden),
        pc = upload(input.cos),
        ps = upload(input.sin);
      const deepstack = new Map<number, GPUBuffer>();
      for (const [i, v] of input.deepstack ?? []) deepstack.set(i, upload(v));
      if (resident) {
        // Only text rows cross the host boundary. The visual window is
        // filled by the resident copy, not by placeholder embeddings.
        const prefix = resident.startRow * h;
        const text = new Float32Array(input.hidden);
        const queue = this.ctx.device.queue;
        if (prefix) queue.writeBuffer(prefillHidden, 0, text.subarray(0, prefix));
        if (prefix < text.length)
          queue.writeBuffer(
            prefillHidden,
            (prefix + resident.tokens.rows * h) * 4,
            text.subarray(prefix),
          );
        // Fresh WebGPU buffers are zero-initialized. Copy compact visual
        // rows into the exact prompt window, leaving text rows zero.
        for (let i = 0; i < resident.tokens.count - 1; i++)
          deepstack.set(i, alloc(rows * h, GPUBufferUsage.COPY_DST));
        await resident.tokens.copyAligned(
          this.ctx,
          [...deepstack.values(), prefillHidden],
          resident.startRow,
          rows,
        );
        abort();
      }
      const prefillOutput = alloc(rows * h, GPUBufferUsage.COPY_SRC);
      const tokenInput = alloc(h, GPUBufferUsage.COPY_DST);
      const tokenOutput = alloc(h, GPUBufferUsage.COPY_SRC);
      const cos = alloc(d, GPUBufferUsage.COPY_DST),
        sin = alloc(d, GPUBufferUsage.COPY_DST);
      const start = performance.now();
      await this.stack.run({
        rows,
        prefillBackend: input.prefillBackend,
        hidden: prefillHidden,
        cos: pc,
        sin: ps,
        output: prefillOutput,
        deepstack,
      });
      abort();
      const prefillMs = performance.now() - start;
      const setupMs = start - entered - validationMs;
      const previous = new Set(input.promptIds);
      const tokens: number[] = [],
        objects: Float32Array[] = [];
      const selectionMs: number[] = [],
        decodeMs: number[] = [],
        embeddingMs: number[] = [],
        decodeStackMs: number[] = [],
        captureMs: number[] = [];
      let eos: number | null = null,
        output = prefillOutput;
      for (let i = 0; i < max; i++) {
        abort();
        const selectStart = performance.now();
        const id = await this.head.select(output, previous, penalty);
        abort();
        selectionMs.push(performance.now() - selectStart);
        if (input.eos.includes(id)) {
          eos = id;
          break;
        }
        tokens.push(id);
        previous.add(id);
        input.onToken?.(id, tokens.length);
        abort();
        if (i === max - 1 && id !== input.captureToken) break;
        const decodeStart = performance.now();
        const row = await this.embed(id);
        embeddingMs.push(performance.now() - decodeStart);
        abort();
        if (!valid(row, h)) throw new Error('Invalid generated embedding.');
        this.ctx.device.queue.writeBuffer(tokenInput, 0, new Float32Array(row));
        this.ctx.device.queue.writeBuffer(
          cos,
          0,
          new Float32Array(input.decodeCos.subarray(i * d, (i + 1) * d)),
        );
        this.ctx.device.queue.writeBuffer(
          sin,
          0,
          new Float32Array(input.decodeSin.subarray(i * d, (i + 1) * d)),
        );
        const stackStart = performance.now();
        await this.stack.run({ rows: 1, hidden: tokenInput, cos, sin, output: tokenOutput });
        decodeStackMs.push(performance.now() - stackStart);
        abort();
        output = tokenOutput;
        if (id === input.captureToken) {
          const captureStart = performance.now();
          const state = new Float32Array(await this.ctx.read(output));
          captureMs.push(performance.now() - captureStart);
          abort();
          if (!valid(state, h)) throw new Error('Invalid captured hidden state.');
          objects.push(state);
        }
        decodeMs.push(performance.now() - decodeStart);
      }
      return {
        tokens,
        eos,
        objects,
        validationMs,
        setupMs,
        prefillMs,
        embeddingMs,
        decodeStackMs,
        captureMs,
        selectionMs,
        decodeMs,
        totalMs: performance.now() - start,
      };
    } finally {
      for (const b of owned) this.ctx.release(b);
      this.busy = false;
    }
  }
}
