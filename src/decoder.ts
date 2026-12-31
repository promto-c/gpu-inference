import type { BoundOperation } from './fixedOperation';
import { SubgroupPrefillWorkspace, type PrefillBackend } from './subgroupPrefill';
import { ComputeContext } from './device';
import { Projection, type WeightFormat } from './gemv';
import {
  prepareRmsNorm,
  prepareRope,
  prepareSwiGlu,
  prepareAdd,
  prepareKvAppend,
  prepareCausalAttention,
} from './transformerOps';

export interface DecoderShape {
  readonly hidden: number;
  readonly heads: number;
  readonly kvHeads: number;
  readonly dim: number;
  readonly intermediate: number;
  readonly epsilon: number;
  readonly capacity: number;
  readonly layers: number;
}
export const projectionNames = ['q', 'k', 'v', 'o', 'gate', 'up', 'down'] as const;
export type ProjectionName = (typeof projectionNames)[number];
export interface PackedProjection {
  readonly format: WeightFormat;
  readonly weights: ArrayBuffer;
  readonly scales?: ArrayBuffer;
}
export interface DecoderLayerWeights {
  readonly projections: Record<ProjectionName, PackedProjection>;
  readonly norms: Record<'input' | 'post' | 'q' | 'k', ArrayBuffer>;
}
export interface DecoderStep {
  readonly prefillBackend?: PrefillBackend;
  readonly rows: number;
  readonly hidden: GPUBuffer;
  readonly cos: GPUBuffer;
  readonly sin: GPUBuffer;
  readonly output: GPUBuffer;
  readonly deepstack?: ReadonlyMap<number, GPUBuffer>;
}
interface Layer {
  projections: Map<ProjectionName, Projection>;
  norms: Map<string, GPUBuffer>;
  keys: GPUBuffer;
  values: GPUBuffer;
}
interface Scratch {
  rows: number;
  all: GPUBuffer[];
  ping: GPUBuffer;
  pong: GPUBuffer;
  norm: GPUBuffer;
  q: GPUBuffer;
  k: GPUBuffer;
  v: GPUBuffer;
  qn: GPUBuffer;
  kn: GPUBuffer;
  res: GPUBuffer;
  gate: GPUBuffer;
  up: GPUBuffer;
  sw: GPUBuffer;
}

export function validateDecoderShape(shape: DecoderShape): void {
  const { hidden, heads, kvHeads, dim, intermediate, epsilon, capacity, layers } = shape;
  if (
    [hidden, heads, kvHeads, dim, intermediate, capacity, layers].some(
      (v) => !Number.isSafeInteger(v) || v < 1,
    ) ||
    hidden !== heads * dim ||
    heads % kvHeads ||
    dim % 2 ||
    hidden % 32 ||
    intermediate % 32 ||
    !Number.isFinite(Math.fround(epsilon)) ||
    Math.fround(epsilon) <= 0
  )
    throw new Error('Invalid decoder shape.');
}

/** Single-sequence, causal decoder. Owns weights, KV cache and reusable scratch;
 * borrows context and caller step buffers. Calls are serialized by contract.
 * A failed submitted step invalidates the sequence until reset. */
export class DecoderStack {
  private readonly layers: Layer[] = [];
  private scratch: Scratch | undefined;
  private subgroup: SubgroupPrefillWorkspace | undefined;
  private length = 0;
  private busy = false;
  private disposed = false;
  private invalid = false;

  private constructor(
    private readonly ctx: ComputeContext,
    readonly shape: DecoderShape,
  ) {}

  static async create(
    ctx: ComputeContext,
    shape: DecoderShape,
    load: (index: number) => Promise<DecoderLayerWeights>,
  ): Promise<DecoderStack> {
    shape = Object.freeze({ ...shape });
    validateDecoderShape(shape);
    if ((shape.capacity + 128) * 4 > ctx.device.limits.maxComputeWorkgroupStorageSize)
      throw new Error('Decoder capacity exceeds causal attention shared memory limit.');
    const stack = new DecoderStack(ctx, shape);
    const h = shape.hidden,
      k = shape.kvHeads * shape.dim,
      m = shape.intermediate;
    const dimensions: Record<ProjectionName, readonly [number, number]> = {
      q: [h, h],
      k: [h, k],
      v: [h, k],
      o: [h, h],
      gate: [h, m],
      up: [h, m],
      down: [m, h],
    };
    try {
      for (let i = 0; i < shape.layers; i++) {
        const weights = await load(i);
        const projections = new Map<ProjectionName, Projection>();
        const norms = new Map<string, GPUBuffer>();
        const buffers: GPUBuffer[] = [];
        try {
          for (const name of projectionNames) {
            const [inputSize, outputSize] = dimensions[name];
            const w = weights.projections[name];
            projections.set(
              name,
              await Projection.create(
                ctx,
                { inputSize, outputSize },
                w.format,
                w.weights,
                w.scales,
              ),
            );
          }
          for (const name of ['input', 'post', 'q', 'k'] as const) {
            const bytes = weights.norms[name];
            if (bytes.byteLength !== (name === 'q' || name === 'k' ? shape.dim : h) * 4)
              throw new Error('Invalid decoder norm size.');
            const buffer = ctx.upload(bytes);
            buffers.push(buffer);
            norms.set(name, buffer);
          }
          const alloc = () => {
            const b = stack.allocate(shape.capacity * k);
            buffers.push(b);
            return b;
          };
          const keys = alloc(),
            values = alloc();
          stack.layers.push({ projections, norms, keys, values });
        } catch (error) {
          for (const p of projections.values()) p.dispose();
          for (const b of buffers) ctx.release(b);
          throw error;
        }
      }
      return stack;
    } catch (error) {
      stack.dispose();
      throw error;
    }
  }

  get committedLength(): number {
    return this.length;
  }
  get scratchBytes(): number {
    return this.scratch?.all.reduce((s, b) => s + b.size, 0) ?? 0;
  }

  private assertIdle(): void {
    this.ctx.assertActive();
    if (this.disposed || this.busy) throw new Error('Decoder disposed or busy.');
  }
  private allocate(elements: number): GPUBuffer {
    return this.ctx.allocate(elements * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
  }
  private getScratch(rows: number): Scratch {
    if (this.scratch?.rows === rows) return this.scratch;
    this.releaseScratch();
    const all: GPUBuffer[] = [];
    const a = (n: number) => {
      const b = this.allocate(rows * n);
      all.push(b);
      return b;
    };
    const h = this.shape.hidden,
      k = this.shape.kvHeads * this.shape.dim,
      m = this.shape.intermediate;
    try {
      const scratch = {
        rows,
        all,
        ping: a(h),
        pong: a(h),
        norm: a(h),
        q: a(h),
        k: a(k),
        v: a(k),
        qn: a(h),
        kn: a(k),
        res: a(h),
        gate: a(m),
        up: a(m),
        sw: a(m),
      };
      this.scratch = scratch;
      return scratch;
    } catch (error) {
      for (const b of all) this.ctx.release(b);
      throw error;
    }
  }
  private releaseScratch(): void {
    for (const b of this.scratch?.all ?? []) this.ctx.release(b);
    this.scratch = undefined;
  }

  /** Reset logical cache length, not weights or allocation. Stale slots are
   * never read by the causal kernel. Must not race an active step. */
  reset(): void {
    this.assertIdle();
    this.length = 0;
    this.invalid = false;
  }

  async run(step: DecoderStep): Promise<void> {
    this.assertIdle();
    if (this.invalid) throw new Error('Reset required after failed decoder step.');
    const { rows, hidden, cos, sin, output } = step;
    const { hidden: h, heads, kvHeads, dim, intermediate: m, epsilon, capacity } = this.shape;
    const past = this.length;
    if (!Number.isSafeInteger(rows) || rows < 1 || past + rows > capacity)
      throw new Error('Invalid decoder step range.');
    const deepstack = new Map(step.deepstack);
    const check = (b: GPUBuffer, n: number) => {
      if (!this.ctx.owns(b) || b.size !== n * 4 || !(b.usage & GPUBufferUsage.STORAGE))
        throw new Error('Invalid decoder step buffer.');
    };
    check(hidden, rows * h);
    check(output, rows * h);
    check(cos, rows * dim);
    check(sin, rows * dim);
    if (new Set([hidden, output, cos, sin]).size !== 4)
      throw new Error('Aliased decoder step buffers.');
    for (const [i, b] of deepstack) {
      if (
        !Number.isSafeInteger(i) ||
        i < 0 ||
        i >= this.layers.length ||
        [hidden, output, cos, sin].includes(b)
      )
        throw new Error('Invalid DeepStack binding.');
      check(b, rows * h);
    }
    this.busy = true;
    let submitted = false;
    try {
      const s = this.getScratch(rows);
      const shape = { rows, past, capacity, heads, kvHeads, dim };
      const [norm, qnorm, knorm, qrope, krope, append, attention, add, swiglu] = await Promise.all([
        prepareRmsNorm(this.ctx, rows, h, epsilon),
        prepareRmsNorm(this.ctx, rows * heads, dim, epsilon),
        prepareRmsNorm(this.ctx, rows * kvHeads, dim, epsilon),
        prepareRope(this.ctx, rows, heads, dim),
        prepareRope(this.ctx, rows, kvHeads, dim),
        prepareKvAppend(this.ctx, shape),
        prepareCausalAttention(this.ctx, shape),
        prepareAdd(this.ctx, rows * h),
        prepareSwiGlu(this.ctx, rows * m),
      ]);
      const ops: BoundOperation[] = [];
      let input = hidden;
      for (const [i, layer] of this.layers.entries()) {
        const dest = i === this.layers.length - 1 ? output : i % 2 === 0 ? s.ping : s.pong;
        const project = async (name: ProjectionName, x: GPUBuffer, y: GPUBuffer) => {
          const p = layer.projections.get(name)!;
          if (step.prefillBackend === 'compensated-subgroup' && rows > 1) {
            if (past !== 0) throw new Error('Subgroup prefill requires an empty KV cache.');
            this.subgroup ??= SubgroupPrefillWorkspace.create(
              this.ctx,
              this.shape.capacity,
              Math.max(h, m),
            );
            ops.push(await p.prepareSubgroup(this.subgroup, x, y, rows));
          } else {
            await p.prepare(rows);
            ops.push((pass) => p.encode(pass, x, y, rows));
          }
        };
        ops.push(norm([input, layer.norms.get('input')!, s.norm]));
        await project('q', s.norm, s.q);
        await project('k', s.norm, s.k);
        await project('v', s.norm, s.v);
        ops.push(
          qnorm([s.q, layer.norms.get('q')!, s.qn]),
          knorm([s.k, layer.norms.get('k')!, s.kn]),
          qrope([s.qn, cos, sin, s.q]),
          krope([s.kn, cos, sin, s.k]),
          append([s.k, s.v, layer.keys, layer.values]),
          attention([s.q, layer.keys, layer.values, s.qn]),
        );
        await project('o', s.qn, s.q);
        ops.push(add([input, s.q, s.res]), norm([s.res, layer.norms.get('post')!, s.norm]));
        await project('gate', s.norm, s.gate);
        await project('up', s.norm, s.up);
        ops.push(swiglu([s.gate, s.up, s.sw]));
        await project('down', s.sw, s.q);
        const deep = deepstack.get(i);
        if (deep) ops.push(add([s.res, s.q, s.norm]), add([s.norm, deep, dest]));
        else ops.push(add([s.res, s.q, dest]));
        input = dest;
      }
      // All layer dependencies are ordered in one submission; no host tensor reads.
      const device = this.ctx.device;
      // Scope only synchronous encoding/submission, so no scope is left open
      // while other users of the borrowed device may issue commands.
      device.pushErrorScope('validation');
      device.pushErrorScope('out-of-memory');
      device.pushErrorScope('internal');
      let errors: Promise<(GPUError | null)[]>;
      try {
        const encoder = device.createCommandEncoder();
        const pass = encoder.beginComputePass();
        for (const op of ops) op(pass);
        pass.end();
        submitted = true;
        device.queue.submit([encoder.finish()]);
      } finally {
        errors = Promise.all([
          device.popErrorScope(),
          device.popErrorScope(),
          device.popErrorScope(),
        ]);
      }
      const gpuError = (await errors).find(Boolean);
      await device.queue.onSubmittedWorkDone();
      this.ctx.assertActive();
      if (gpuError) throw new Error(gpuError.message);
      this.length = past + rows;
    } catch (error) {
      if (submitted) this.invalid = true;
      throw error;
    } finally {
      this.busy = false;
    }
  }

  /** Explicit diagnostic readback, never invoked in run(). */
  async readCache(index: number): Promise<{ key: Float32Array; value: Float32Array }> {
    this.assertIdle();
    if (this.invalid || !Number.isInteger(index) || index < 0 || index >= this.layers.length)
      throw new Error('Invalid cache diagnostic.');
    this.busy = true;
    try {
      const layer = this.layers[index],
        n = this.length * this.shape.kvHeads * this.shape.dim;
      const key = new Float32Array(await this.ctx.read(layer.keys)).slice(0, n);
      const value = new Float32Array(await this.ctx.read(layer.values)).slice(0, n);
      return { key, value };
    } finally {
      this.busy = false;
    }
  }

  dispose(): void {
    if (this.disposed) return;
    if (this.busy) throw new Error('Cannot dispose a busy decoder.');
    this.disposed = true;
    this.subgroup?.dispose();
    this.releaseScratch();
    for (const layer of this.layers) {
      for (const p of layer.projections.values()) p.dispose();
      for (const b of layer.norms.values()) this.ctx.release(b);
      this.ctx.release(layer.keys);
      this.ctx.release(layer.values);
    }
    this.layers.length = 0;
  }
}
