import type { ComputeContext } from './device';
import { prepareFixedOperation, positive, type BoundOperation } from './fixedOperation';
import { prepareGroupNorm, groupNormWorkspaceSizes } from './groupNorm';
import { prepareSpatialConvolution } from './spatialConvolution';
import { SpatialProjection } from './spatialProjection';
import { distinctStorage, matchesStorage, storageBuffer, type StorageBinding } from './storageView';

export interface RefinementStageShape {
  readonly height: number;
  readonly width: number;
  readonly channels: number;
  readonly groups: number;
  readonly epsilon: number;
  readonly branches: number;
}

interface NormWeights {
  readonly scale: ArrayBuffer;
  readonly bias: ArrayBuffer;
}
export interface RefinementBlockWeights {
  readonly norm1: NormWeights;
  readonly conv1: ArrayBuffer;
  readonly norm2: NormWeights;
  readonly conv2: ArrayBuffer;
}
export interface RefinementStageWeights {
  readonly fuse: ArrayBuffer;
  readonly blocks: readonly [RefinementBlockWeights, RefinementBlockWeights];
  readonly output: ArrayBuffer;
  readonly outputBias: ArrayBuffer;
}

export interface RefinementStageBuffers {
  readonly branches: readonly StorageBinding[];
  readonly scale: GPUBuffer;
  readonly bias: GPUBuffer;
  readonly baseLogits: GPUBuffer;
  readonly features: StorageBinding;
  readonly logits: GPUBuffer;
}

/** Optional caller-owned scratch for a tower that regenerates its branches
 * before every invocation. The two named branch inputs are consumed
 * after fusion; they must not be needed by any later operation. */
export interface RefinementStageScratch {
  readonly fused: StorageBinding;
  readonly partial: GPUBuffer;
  readonly stats: GPUBuffer;
  readonly consumeBranches: readonly [number, number];
}

/** Spatial dispatch avoids exceeding the one-dimensional workgroup limit
 * for 48-channel 1024-square feature maps. */
async function preparePlanarPointwise(
  ctx: ComputeContext,
  pixels: number,
  channels: number,
  kind: 'add' | 'affine',
) {
  const affine = kind === 'affine';
  return prepareFixedOperation(
    ctx,
    `
@group(0) @binding(0) var<storage,read> x:array<f32>;
@group(0) @binding(1) var<storage,read> a:array<f32>;
${affine ? '@group(0) @binding(2) var<storage,read> b:array<f32>;' : ''}
@group(0) @binding(${affine ? 3 : 2}) var<storage,read_write> y:array<f32>;
@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) id:vec3<u32>){
 if(id.x>=${pixels}u){return;}
 let i=id.y*${pixels}u+id.x;
 y[i]=${affine ? 'x[i]*a[id.y]+b[id.y]' : 'x[i]+a[i]'};
}`,
    affine
      ? [pixels * channels, channels, channels, pixels * channels]
      : [pixels * channels, pixels * channels, pixels * channels],
    [Math.ceil(pixels / 128), channels],
  );
}

/** One query-conditioned refinement stage: fused branches, two pre-norm
 * residual blocks, learned logit residual and base logit addition.
 * Owns weights and default scratch, or borrows explicit tower scratch; caller owns
 * all inputs/outputs and serializes submissions. */
export class RefinementStage {
  private closed = false;
  private constructor(
    private readonly ctx: ComputeContext,
    readonly shape: RefinementStageShape,
    private readonly owned: GPUBuffer[],
    private readonly projections: SpatialProjection[],
    private readonly bind: (buffers: RefinementStageBuffers) => BoundOperation,
  ) {}

  static async create(
    ctx: ComputeContext,
    shape: RefinementStageShape,
    weights: RefinementStageWeights,
    scratch?: RefinementStageScratch,
  ) {
    shape = Object.freeze({ ...shape });
    const { height, width, channels, branches } = shape;
    positive(height, width, channels, branches);
    if (branches > 5 || weights.blocks.length !== 2)
      throw new Error('Invalid refinement stage geometry.');
    const pixels = height * width,
      count = pixels * channels;
    positive(count);
    const sizes = groupNormWorkspaceSizes(shape);
    if (scratch) {
      scratch = { ...scratch, consumeBranches: [...scratch.consumeBranches] };
      const indices = scratch.consumeBranches;
      const buffers = [scratch.fused, scratch.partial, scratch.stats];
      if (
        indices.length !== 2 ||
        new Set(indices).size !== 2 ||
        indices.some((i) => !Number.isInteger(i) || i < 0 || i >= branches) ||
        !distinctStorage(buffers) ||
        buffers.some((b, i) => !matchesStorage(ctx, b, [count * 4, sizes.partial, sizes.stats][i]))
      )
        throw new Error('Invalid refinement borrowed scratch.');
    }
    const owned: GPUBuffer[] = [],
      projections: SpatialProjection[] = [];
    const alloc = (bytes: number) => {
      const b = ctx.allocate(bytes, GPUBufferUsage.STORAGE);
      owned.push(b);
      return b;
    };
    const upload = (data: ArrayBuffer, elements: number) => {
      if (data.byteLength !== elements * 4 || !new Float32Array(data).every(Number.isFinite))
        throw new Error('Invalid refinement weights.');
      const b = ctx.upload(data);
      owned.push(b);
      return b;
    };
    try {
      const norm = await prepareGroupNorm(ctx, shape, 'gelu-erf');
      const conv = await prepareSpatialConvolution(ctx, {
        height,
        width,
        inputChannels: channels,
        outputChannels: channels,
        kind: 'conv3x3',
      });
      const add = await preparePlanarPointwise(ctx, pixels, channels, 'add');
      const affine = await preparePlanarPointwise(ctx, pixels, channels, 'affine');
      const addLogits = await preparePlanarPointwise(ctx, pixels, 1, 'add');
      const fuse = await SpatialProjection.create(
        ctx,
        { height, width, inputChannels: Array(branches).fill(channels), outputChannels: channels },
        weights.fuse,
      );
      projections.push(fuse);
      const project = await SpatialProjection.create(
        ctx,
        { height, width, inputChannels: [channels], outputChannels: 1 },
        weights.output,
        weights.outputBias,
      );
      projections.push(project);
      const a = scratch?.fused ?? alloc(count * 4),
        privateB = scratch ? undefined : alloc(count * 4),
        privateC = scratch ? undefined : alloc(count * 4),
        delta = alloc(pixels * 4);
      const workspace = scratch
        ? { partial: scratch.partial, stats: scratch.stats }
        : { partial: alloc(sizes.partial), stats: alloc(sizes.stats) };
      const blocks = weights.blocks.map((w) => ({
        scale1: upload(w.norm1.scale, channels),
        bias1: upload(w.norm1.bias, channels),
        conv1: upload(w.conv1, channels * channels * 9),
        scale2: upload(w.norm2.scale, channels),
        bias2: upload(w.norm2.bias, channels),
        conv2: upload(w.conv2, channels * channels * 9),
      }));
      const bind = (buffers: RefinementStageBuffers): BoundOperation => {
        const external = [
          ...buffers.branches,
          buffers.scale,
          buffers.bias,
          buffers.baseLogits,
          buffers.features,
          buffers.logits,
        ];
        if (
          buffers.branches.length !== branches ||
          !distinctStorage(external) ||
          external.some(
            (v) =>
              owned.includes(storageBuffer(v)) ||
              [a, workspace.partial, workspace.stats].some(
                (b) => storageBuffer(b) === storageBuffer(v),
              ),
          )
        )
          throw new Error('Refinement buffer alias or branch count.');
        // The fused projection reads every branch before the two selected
        // branch buffers become residual scratch. Standalone stages never
        // modify their inputs.
        const b = scratch ? buffers.branches[scratch.consumeBranches[0]] : privateB!;
        const c = scratch ? buffers.branches[scratch.consumeBranches[1]] : privateC!;
        const ops: BoundOperation[] = [
          fuse.prepare(buffers.branches, a),
          affine([a, buffers.scale, buffers.bias, b]),
        ];
        for (const [i, w] of blocks.entries()) {
          const input = i === 0 ? b : a;
          const temp = i === 0 ? a : b;
          const output = i === 0 ? a : buffers.features;
          ops.push(
            norm(input, w.scale1, w.bias1, temp, workspace),
            conv([temp, w.conv1, c]),
            norm(c, w.scale2, w.bias2, temp, workspace),
            conv([temp, w.conv2, c]),
            add([input, c, output]),
          );
        }
        ops.push(
          project.prepare([buffers.features], delta),
          addLogits([buffers.baseLogits, delta, buffers.logits]),
        );
        return (pass) => {
          for (const op of ops) op(pass);
        };
      };
      return new RefinementStage(ctx, shape, owned, projections, bind);
    } catch (error) {
      projections.forEach((p) => p.dispose());
      owned.forEach((b) => ctx.release(b));
      throw error;
    }
  }

  prepare(buffers: RefinementStageBuffers): BoundOperation {
    this.ctx.assertActive();
    if (this.closed) throw new Error('Refinement stage disposed.');
    const op = this.bind(buffers);
    return (pass) => {
      if (this.closed) throw new Error('Refinement stage disposed.');
      op(pass);
    };
  }

  dispose() {
    if (this.closed) return;
    this.closed = true;
    this.projections.forEach((p) => p.dispose());
    this.owned.forEach((b) => this.ctx.release(b));
  }
}
