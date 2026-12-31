import type { ComputeContext } from './device';
import { prepareFixedOperation, positive, type BoundOperation } from './fixedOperation';
import { prepareSpatialConvolution } from './spatialConvolution';
import { prepareGroupNorm, groupNormWorkspaceSizes } from './groupNorm';
import { Projection } from './gemv';
import { AlphaActivationWorkspace } from './alphaActivationWorkspace';
import type { StorageBinding } from './storageView';
import {
  RefinementStage,
  type RefinementStageWeights,
  type RefinementStageScratch,
} from './refinementStage';

export interface RefinementBranchWeights {
  readonly conv: ArrayBuffer;
  readonly scale: ArrayBuffer;
  readonly bias: ArrayBuffer;
}
export interface HighresRefinementWeights {
  readonly semantic: RefinementBranchWeights;
  readonly rgb: readonly [
    RefinementBranchWeights,
    RefinementBranchWeights,
    RefinementBranchWeights,
  ];
  readonly coarse: readonly [RefinementBranchWeights, RefinementBranchWeights];
  readonly previous: readonly [RefinementBranchWeights, RefinementBranchWeights];
  readonly up: readonly [ArrayBuffer, ArrayBuffer];
  readonly query: readonly { weight: ArrayBuffer; bias: ArrayBuffer }[];
  readonly stages: readonly RefinementStageWeights[];
}
export interface HighresRefinementBuffers {
  readonly semantic: GPUBuffer;
  readonly rgb: GPUBuffer;
  readonly coarse: GPUBuffer;
  readonly query: GPUBuffer;
  readonly logits: readonly [GPUBuffer, GPUBuffer, GPUBuffer];
}

/** ONNX half-pixel bilinear interpolation with edge replication. */
export async function preparePlanarResize(
  ctx: ComputeContext,
  channels: number,
  from: number,
  to: number,
) {
  positive(channels, from, to);
  return prepareFixedOperation(
    ctx,
    `
@group(0) @binding(0) var<storage,read> x:array<f32>;
@group(0) @binding(1) var<storage,read_write> y:array<f32>;
@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) id:vec3<u32>){
 if(id.x>=${to * to}u){return;}
 let p=vec2<f32>(f32(id.x%${to}u),f32(id.x/${to}u));
 let src=clamp((p+vec2<f32>(0.5))*${from}.0/${to}.0-vec2<f32>(0.5),vec2<f32>(0.0),vec2<f32>(${from - 1}.0));
 let lo=vec2<u32>(floor(src));let hi=min(lo+vec2<u32>(1u),vec2<u32>(${from - 1}u));
 let f=fract(src);let b=id.y*${from * from}u;
 let a=mix(x[b+lo.y*${from}u+lo.x],x[b+lo.y*${from}u+hi.x],f.x);
 let c=mix(x[b+hi.y*${from}u+lo.x],x[b+hi.y*${from}u+hi.x],f.x);
 y[id.y*${to * to}u+id.x]=mix(a,c,f.y);
}`,
    [channels * from * from, channels * to * to],
    [Math.ceil((to * to) / 128), channels],
  );
}

/** WeVisOne's batch-one 1024px high-resolution refinement tower.
 * Input boundary: 64x512x512 pixel-fusion features, RGB, coarse 512px
 * logits and 192-dimensional mask query. No ONNX inside the tower.
 * Caller serializes submissions and owns the boundary buffers. */
export class HighresRefinement {
  private closed = false;
  private constructor(
    private readonly ctx: ComputeContext,
    private readonly owned: GPUBuffer[],
    private readonly stages: RefinementStage[],
    private readonly projections: Projection[],
    private readonly localWorkspace: AlphaActivationWorkspace | undefined,
    private readonly bind: (buffers: HighresRefinementBuffers) => BoundOperation,
  ) {}

  static async create(
    ctx: ComputeContext,
    weights: HighresRefinementWeights,
    shared?: AlphaActivationWorkspace,
  ) {
    if (
      weights.stages.length !== 3 ||
      weights.query.length !== 3 ||
      weights.rgb.length !== 3 ||
      weights.up.length !== 2 ||
      weights.coarse.length !== 2 ||
      weights.previous.length !== 2
    )
      throw new Error('Invalid high-resolution refinement weights.');
    const owned: GPUBuffer[] = [],
      stages: RefinementStage[] = [],
      projections: Projection[] = [];
    const alloc = (n: number) => {
      const b = ctx.allocate(n * 4, GPUBufferUsage.STORAGE);
      owned.push(b);
      return b;
    };
    const upload = (data: ArrayBuffer, n: number) => {
      if (data.byteLength !== n * 4 || !new Float32Array(data).every(Number.isFinite))
        throw new Error('Invalid high-resolution weights.');
      const b = ctx.upload(data);
      owned.push(b);
      return b;
    };
    let localWorkspace: AlphaActivationWorkspace | undefined;
    try {
      const activation = shared ?? (localWorkspace = AlphaActivationWorkspace.create(ctx));
      activation.assertContext(ctx);
      // Slot lifetimes (A-F full size, G persistent 512px semantic):
      // s4: A scratch, B semantic, C RGB, D coarse, E output.
      // s2: A upsample, B scratch, C previous, D RGB, E coarse, F output, G semantic.
      // s1: A upsample, B semantic, C previous, D RGB, E scratch, F output.
      // E is read by u2 before reuse, F is read by u1 before reuse.
      // Each resolution regenerates all of its branch outputs before fusion.
      // Share a convolution temporary and statistics across serial branches
      // and the residual stage. Never consume semantic.out at 512px: it is
      // still needed for the final 1024px semantic resize.
      const scratchBySide = new Map<number, RefinementStageScratch>();
      for (const side of [256, 512, 1024]) {
        const sizes = groupNormWorkspaceSizes({
          height: side,
          width: side,
          channels: 48,
          groups: 24,
          epsilon: 1e-5,
        });
        scratchBySide.set(side, {
          fused: activation.view(side === 256 ? 0 : side === 512 ? 1 : 4, side * side * 48),
          partial: alloc(sizes.partial / 4),
          stats: alloc(sizes.stats / 4),
          consumeBranches: side === 512 ? [0, 2] : [0, 1],
        });
      }
      const branch = async (
        side: number,
        inputChannels: number,
        w: RefinementBranchWeights,
        slot: number,
      ) => {
        const shape = { height: side, width: side, channels: 48, groups: 24, epsilon: 1e-5 };
        const conv = await prepareSpatialConvolution(ctx, {
          height: side,
          width: side,
          inputChannels,
          outputChannels: 48,
          kind: 'conv3x3',
        });
        const norm = await prepareGroupNorm(ctx, shape, 'gelu-erf');
        const weight = upload(w.conv, inputChannels * 48 * 9),
          scale = upload(w.scale, 48),
          bias = upload(w.bias, 48);
        const scratch = scratchBySide.get(side)!;
        const tmp = scratch.fused,
          out = activation.view(slot, side * side * 48);
        const workspace = { partial: scratch.partial, stats: scratch.stats };
        return {
          out,
          bind: (input: GPUBuffer) => {
            const a = conv([input, weight, tmp]),
              b = norm(tmp, scale, bias, out, workspace);
            return (pass: GPUComputePassEncoder) => {
              a(pass);
              b(pass);
            };
          },
        };
      };
      const semantic = await branch(512, 64, weights.semantic, 6);
      const semSmall = activation.view(1, 256 * 256 * 48),
        semLarge = activation.view(1, 1024 * 1024 * 48);
      const rs4 = (await preparePlanarResize(ctx, 48, 512, 256))([semantic.out, semSmall]);
      const rs1 = (await preparePlanarResize(ctx, 48, 512, 1024))([semantic.out, semLarge]);
      const rgb4 = alloc(3 * 256 * 256),
        rgb2 = alloc(3 * 512 * 512);
      const resizeRgb4 = await preparePlanarResize(ctx, 3, 1024, 256),
        resizeRgb2 = await preparePlanarResize(ctx, 3, 1024, 512);
      const coarse4 = alloc(256 * 256);
      const resizeCoarse = await preparePlanarResize(ctx, 1, 512, 256);
      const prev2 = alloc(512 * 512),
        prev1 = alloc(1024 * 1024);
      const resizePrev2 = await preparePlanarResize(ctx, 1, 256, 512),
        resizePrev1 = await preparePlanarResize(ctx, 1, 512, 1024);
      const sig2 = alloc(512 * 512),
        sig1 = alloc(1024 * 1024);
      const sigmoid = async (side: number) =>
        prepareFixedOperation(
          ctx,
          `
@group(0) @binding(0) var<storage,read> x:array<f32>;
@group(0) @binding(1) var<storage,read_write> y:array<f32>;
@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) id:vec3<u32>){if(id.x<${side * side}u){y[id.x]=1.0/(1.0+exp(-x[id.x]));}}
`,
          [side * side, side * side],
          [Math.ceil((side * side) / 128), 1],
        );
      const s2 = (await sigmoid(512))([prev2, sig2]),
        s1 = (await sigmoid(1024))([prev1, sig1]);
      const rgb: Awaited<ReturnType<typeof branch>>[] = [],
        coarse: Awaited<ReturnType<typeof branch>>[] = [],
        previous: Awaited<ReturnType<typeof branch>>[] = [];
      for (const [i, side] of [256, 512, 1024].entries())
        rgb.push(await branch(side, 3, weights.rgb[i], [2, 3, 3][i]));
      for (const [i, side] of [256, 512].entries())
        coarse.push(await branch(side, 1, weights.coarse[i], [3, 4][i]));
      for (const [i, side] of [512, 1024].entries())
        previous.push(await branch(side, 1, weights.previous[i], 2));
      const features = [256, 512, 1024].map((side, i) =>
        activation.view([4, 5, 5][i], side * side * 48),
      );
      const up2 = activation.view(0, 512 * 512 * 48),
        up1 = activation.view(0, 1024 * 1024 * 48);
      const up = (side: number) =>
        prepareSpatialConvolution(ctx, {
          height: side,
          width: side,
          inputChannels: 48,
          outputChannels: 48,
          kind: 'transpose4x4s2',
        });
      const u2 = (await up(256))([features[0], upload(weights.up[0], 48 * 48 * 16), up2]);
      const u1 = (await up(512))([features[1], upload(weights.up[1], 48 * 48 * 16), up1]);
      const cond = await prepareFixedOperation(
        ctx,
        `
@group(0) @binding(0) var<storage,read> x:array<f32>;
@group(0) @binding(1) var<storage,read_write> scale:array<f32>;
@group(0) @binding(2) var<storage,read_write> bias:array<f32>;
@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) id:vec3<u32>){
 if(id.x<48u){scale[id.x]=1.0+0.1*tanh(x[id.x]);bias[id.x]=0.1*x[id.x+48u];}
}`,
        [96, 48, 48],
        [1, 1],
      );
      const queryOut = alloc(96),
        scale = alloc(48),
        bias = alloc(48);
      for (let i = 0; i < 3; i++) {
        const side = [256, 512, 1024][i];
        const p = await Projection.create(
          ctx,
          { inputSize: 192, outputSize: 96 },
          'fp32',
          weights.query[i].weight,
          undefined,
          { bias: weights.query[i].bias },
        );
        projections.push(p);
        await p.prepare(1);
        stages.push(
          await RefinementStage.create(
            ctx,
            {
              height: side,
              width: side,
              channels: 48,
              groups: 24,
              epsilon: 1e-5,
              branches: [3, 5, 4][i],
            },
            weights.stages[i],
            scratchBySide.get(side)!,
          ),
        );
      }
      const bind = (b: HighresRefinementBuffers) => {
        const external = [b.semantic, b.rgb, b.coarse, b.query, ...b.logits];
        if (
          new Set(external).size !== 7 ||
          external.some((v) => owned.includes(v) || activation.owns(v))
        )
          throw new Error('High-resolution buffer alias.');
        const ops: BoundOperation[] = [
          semantic.bind(b.semantic),
          rs4,
          resizeRgb4([b.rgb, rgb4]),
          rgb[0].bind(rgb4),
          resizeCoarse([b.coarse, coarse4]),
          coarse[0].bind(coarse4),
        ];
        const condition = (i: number): BoundOperation => {
          const c = cond([queryOut, scale, bias]);
          return (pass) => {
            projections[i].encode(pass, b.query, queryOut);
            c(pass);
          };
        };
        const stage = (i: number, branches: StorageBinding[], baseLogits: GPUBuffer) =>
          stages[i].prepare({
            branches,
            scale,
            bias,
            baseLogits,
            features: features[i],
            logits: b.logits[i],
          });
        ops.push(
          condition(0),
          stage(0, [semSmall, rgb[0].out, coarse[0].out], coarse4),
          u2,
          resizePrev2([b.logits[0], prev2]),
          s2,
          previous[0].bind(sig2),
          resizeRgb2([b.rgb, rgb2]),
          rgb[1].bind(rgb2),
          coarse[1].bind(b.coarse),
          condition(1),
          stage(1, [up2, semantic.out, rgb[1].out, coarse[1].out, previous[0].out], b.coarse),
          u1,
          rs1,
          resizePrev1([b.logits[1], prev1]),
          s1,
          previous[1].bind(sig1),
          rgb[2].bind(b.rgb),
          condition(2),
          stage(2, [up1, semLarge, rgb[2].out, previous[1].out], prev1),
        );
        return (pass: GPUComputePassEncoder) => {
          for (const op of ops) op(pass);
        };
      };
      return new HighresRefinement(ctx, owned, stages, projections, localWorkspace, bind);
    } catch (error) {
      stages.forEach((s) => s.dispose());
      projections.forEach((p) => p.dispose());
      owned.forEach((b) => ctx.release(b));
      localWorkspace?.dispose();
      throw error;
    }
  }
  prepare(b: HighresRefinementBuffers) {
    this.ctx.assertActive();
    if (this.closed) throw new Error('High-resolution refinement disposed.');
    const op = this.bind(b);
    return (pass: GPUComputePassEncoder) => {
      if (this.closed) throw new Error('High-resolution refinement disposed.');
      op(pass);
    };
  }
  dispose() {
    if (this.closed) return;
    this.closed = true;
    this.stages.forEach((s) => s.dispose());
    this.projections.forEach((p) => p.dispose());
    this.owned.forEach((b) => this.ctx.release(b));
    this.localWorkspace?.dispose();
  }
}
