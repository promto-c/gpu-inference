import type { BoundOperation } from './fixedOperation';
import type { AffineWeights } from './affineWeights';
import { ComputeContext } from './device';
import { Projection } from './gemv';
import {
  prepareAdd,
  prepareLayerNorm,
  prepareVisionQkv,
  prepareVisionAttention,
  type VisionAttentionShape,
} from './transformerOps';

export interface VisionStep {
  readonly name: string;
  readonly encode: BoundOperation;
}

export interface VisionBlockShape extends VisionAttentionShape {
  readonly intermediate: number;
  readonly epsilon: number;
}
export interface VisionBlockWeights {
  readonly norm1: AffineWeights;
  readonly norm2: AffineWeights;
  readonly qkv: AffineWeights;
  readonly output: AffineWeights;
  readonly up: AffineWeights;
  readonly down: AffineWeights;
}

export function visionScratchSizes(shape: VisionBlockShape): Readonly<Record<string, number>> {
  const count = shape.rows * shape.heads * shape.dim;
  return {
    norm1: count,
    qkv: 3 * count,
    q: count,
    k: count,
    v: count,
    attention: count,
    projected: count,
    residual: count,
    norm2: count,
    mlp: shape.rows * shape.intermediate,
    down: count,
  };
}

/** The caller owns the returned workspace and serializes all blocks using it. */
export function allocateVisionScratch(ctx: ComputeContext, shape: VisionBlockShape) {
  const buffers: Record<string, GPUBuffer> = {};
  try {
    for (const [key, n] of Object.entries(visionScratchSizes(shape)))
      buffers[key] = ctx.allocate(n * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
    return Object.freeze(buffers);
  } catch (error) {
    Object.values(buffers).forEach((b) => ctx.release(b));
    throw error;
  }
}

/** FP32 pre-norm, full noncausal attention and fused GELU MLP.
 * Fixed geometry, borrowed context/rotary positions, owned weights and scratch.
 * Caller serializes submissions and waits before disposal. */
export class VisionBlock {
  private disposed = false;
  private constructor(
    private readonly ctx: ComputeContext,
    readonly shape: VisionBlockShape,
    private readonly owned: GPUBuffer[],
    private readonly projections: Projection[],
    private readonly scratch: Readonly<Record<string, GPUBuffer>>,
    private readonly bind: (input: GPUBuffer, output: GPUBuffer) => readonly VisionStep[],
  ) {}

  static async create(
    ctx: ComputeContext,
    shape: VisionBlockShape,
    weights: VisionBlockWeights,
    cosines: GPUBuffer,
    sines: GPUBuffer,
    sharedScratch?: Readonly<Record<string, GPUBuffer>>,
    projectionFormat: 'fp32' | 'fp16' = 'fp32',
  ): Promise<VisionBlock> {
    shape = Object.freeze({ ...shape });
    const { rows, heads, dim, intermediate, epsilon } = shape;
    const hidden = heads * dim,
      count = rows * hidden;
    if (
      !Number.isSafeInteger(intermediate) ||
      intermediate <= 0 ||
      intermediate % 32 ||
      hidden % 32
    )
      throw new Error('Invalid vision block width.');
    const owned: GPUBuffer[] = [];
    const projections: Projection[] = [];
    const norm = (w: AffineWeights) => {
      if (
        [w.weight, w.bias].some(
          (v) => v.byteLength !== hidden * 4 || !new Float32Array(v).every(Number.isFinite),
        )
      )
        throw new Error('Invalid vision normalization weights.');
      return [w.weight, w.bias].map((data) => {
        const b = ctx.upload(data);
        owned.push(b);
        return b;
      });
    };
    const project = async (w: AffineWeights, k: number, n: number, gelu = false) => {
      const p = await Projection.create(
        ctx,
        { inputSize: k, outputSize: n },
        projectionFormat,
        w.weight,
        undefined,
        { bias: w.bias, activation: gelu ? 'gelu-tanh' : 'identity' },
      );
      projections.push(p);
      await p.prepare(rows);
      return p;
    };
    try {
      const ln = await prepareLayerNorm(ctx, rows, hidden, epsilon);
      const split = await prepareVisionQkv(ctx, shape);
      // The released 64-wide head geometry benefits from padded K/V rows.
      // Keep other geometries on the qualified compact kernel.
      const attention = await prepareVisionAttention(ctx, shape, dim === 64 ? 'padded' : 'compact');
      const add = await prepareAdd(ctx, count);
      const n1 = norm(weights.norm1),
        n2 = norm(weights.norm2);
      const qkv = await project(weights.qkv, hidden, 3 * hidden);
      const proj = await project(weights.output, hidden, hidden);
      const up = await project(weights.up, hidden, intermediate, true);
      const down = await project(weights.down, intermediate, hidden);
      const scratch = sharedScratch ?? allocateVisionScratch(ctx, shape);
      if (!sharedScratch) owned.push(...Object.values(scratch));
      const expected = visionScratchSizes(shape);
      if (
        Object.keys(scratch).length !== Object.keys(expected).length ||
        new Set(Object.values(scratch)).size !== Object.keys(expected).length ||
        Object.entries(expected).some(
          ([name, n]) =>
            !ctx.owns(scratch[name]) ||
            scratch[name].size !== n * 4 ||
            !(scratch[name].usage & GPUBufferUsage.STORAGE),
        ) ||
        Object.values(scratch).some((b) => b === cosines || b === sines)
      )
        throw new Error('Invalid shared vision scratch.');
      const splitOp = split([scratch.qkv, cosines, sines, scratch.q, scratch.k, scratch.v]);
      const attend = attention([scratch.q, scratch.k, scratch.v, scratch.attention]);
      const norm2 = ln([scratch.residual, ...n2, scratch.norm2]);
      const bind = (input: GPUBuffer, output: GPUBuffer): readonly VisionStep[] => {
        if (
          input === output ||
          Object.values(scratch).includes(input) ||
          Object.values(scratch).includes(output) ||
          owned.includes(input) ||
          owned.includes(output) ||
          input === cosines ||
          input === sines ||
          output === cosines ||
          output === sines
        )
          throw new Error('Vision block input/output alias.');
        const norm1 = ln([input, ...n1, scratch.norm1]);
        const residual = add([input, scratch.projected, scratch.residual]);
        const finish = add([scratch.residual, scratch.down, output]);
        return [
          { name: 'norm', encode: norm1 },
          { name: 'qkv', encode: (pass) => qkv.encode(pass, scratch.norm1, scratch.qkv, rows) },
          { name: 'rotary', encode: splitOp },
          { name: 'attention', encode: attend },
          {
            name: 'attention-projection',
            encode: (pass) => proj.encode(pass, scratch.attention, scratch.projected, rows),
          },
          { name: 'residual', encode: residual },
          { name: 'norm', encode: norm2 },
          { name: 'mlp-up', encode: (pass) => up.encode(pass, scratch.norm2, scratch.mlp, rows) },
          {
            name: 'mlp-down',
            encode: (pass) => down.encode(pass, scratch.mlp, scratch.down, rows),
          },
          { name: 'residual', encode: finish },
        ];
      };
      return new VisionBlock(ctx, shape, owned, projections, scratch, bind);
    } catch (error) {
      projections.forEach((p) => p.dispose());
      owned.forEach((b) => ctx.release(b));
      throw error;
    }
  }

  prepare(input: GPUBuffer, output: GPUBuffer): BoundOperation {
    this.assertActive();
    const steps = this.prepareSteps(input, output);
    return (pass) => {
      this.assertActive();
      for (const step of steps) step.encode(pass);
    };
  }

  /** The exact block dispatch sequence, exposed for timestamp diagnostics. */
  prepareSteps(input: GPUBuffer, output: GPUBuffer): readonly VisionStep[] {
    this.assertActive();
    return this.bind(input, output).map((step) => ({
      name: step.name,
      encode: (pass) => {
        this.assertActive();
        step.encode(pass);
      },
    }));
  }

  /** Diagnostics only; reads intermediate tensors after a completed submission. */
  async readIntermediate(name: string): Promise<Float32Array> {
    this.assertActive();
    if (!Object.hasOwn(this.scratch, name)) throw new Error('Unknown vision intermediate.');
    return new Float32Array(await this.ctx.read(this.scratch[name]));
  }

  private assertActive() {
    this.ctx.assertActive();
    if (this.disposed) throw new Error('Vision block disposed.');
  }

  dispose() {
    if (this.disposed) return;
    this.disposed = true;
    this.projections.forEach((p) => p.dispose());
    this.owned.forEach((b) => this.ctx.release(b));
  }
}
