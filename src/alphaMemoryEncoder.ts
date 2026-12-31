import type { AffineWeights } from './affineWeights';
import type { ComputeContext } from './device';
import { prepareFixedOperation, positive, type BoundOperation } from './fixedOperation';
import { SpatialProjection } from './spatialProjection';
import { Projection } from './gemv';
import { prepareGroupNorm, groupNormWorkspaceSizes } from './groupNorm';
import { prepareAdd, prepareLayerNorm } from './transformerOps';
import { erfApproxWgsl } from './activations';

export interface AlphaMemoryLayerWeights {
  readonly depthwise: ArrayBuffer;
  readonly pointwise: ArrayBuffer;
  readonly norm1: AffineWeights;
  readonly norm2: AffineWeights;
  readonly up: AffineWeights;
  readonly down: AffineWeights;
}
export interface AlphaMemoryWeights {
  readonly inputs: readonly {
    readonly projection: ArrayBuffer;
    readonly norm: AffineWeights;
    readonly position: ArrayBuffer;
  }[];
  readonly layers: readonly AlphaMemoryLayerWeights[];
}
export interface AlphaMemoryShape {
  readonly height: number;
  readonly width: number;
  readonly inputChannels: number;
  readonly channels: number;
  readonly intermediate: number;
  readonly groups: number;
}

/** Fused token-major spatial depthwise convolution and erf-GELU.
 * Position is added at each valid input tap, not at padded taps. */
export async function prepareSpatialTokenMix(
  ctx: ComputeContext,
  height: number,
  width: number,
  channels: number,
) {
  positive(height, width, channels);
  const n = height * width * channels;
  return prepareFixedOperation(
    ctx,
    `
@group(0) @binding(0) var<storage,read> x:array<f32>;
@group(0) @binding(1) var<storage,read> pos:array<f32>;
@group(0) @binding(2) var<storage,read> weight:array<f32>;
@group(0) @binding(3) var<storage,read_write> y:array<f32>;
${erfApproxWgsl}
@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) id:vec3<u32>){
 let i=id.x;if(i>=${n}u){return;}
 let c=i%${channels}u;let t=i/${channels}u;
 let px=i32(t%${width}u);let py=i32(t/${width}u);
 var v=0.0;
 for(var ky=0u;ky<3u;ky++){
   for(var kx=0u;kx<3u;kx++){
     let sy=py+i32(ky)-1;let sx=px+i32(kx)-1;
     if(sy>=0&&sx>=0&&sy<${height}&&sx<${width}){
       let j=(u32(sy)*${width}u+u32(sx))*${channels}u+c;
       v=fma(x[j]+pos[j],weight[c*9u+ky*3u+kx],v);
     }
   }
 }
 y[i]=0.5*v*(1.0+erfApprox(v*0.7071067811865476));
}`,
    [n, n, channels * 9, n],
    [Math.ceil(n / 128), 1],
  );
}

async function prepareLayout(
  ctx: ComputeContext,
  rows: number,
  channels: number,
  toTokens: boolean,
) {
  const n = rows * channels;
  return prepareFixedOperation(
    ctx,
    `
@group(0) @binding(0) var<storage,read> x:array<f32>;
@group(0) @binding(1) var<storage,read_write> y:array<f32>;
@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) id:vec3<u32>){
 let i=id.x;if(i>=${n}u){return;}
 let j=(i%${channels}u)*${rows}u+i/${channels}u;
 ${toTokens ? 'y[i]=x[j];' : 'y[j]=x[i];'}
}`,
    [n, n],
    [Math.ceil(n / 128), 1],
  );
}

/** Three shared spatial encoder layers applied independently to four ViT maps.
 * Owns resident weights and a single level's scratch. Caller owns NCHW
 * boundary maps and outputs and serializes all submissions. */
export class AlphaMemoryEncoder {
  private closed = false;
  private constructor(
    private readonly ctx: ComputeContext,
    private readonly owned: GPUBuffer[],
    private readonly projections: Projection[],
    private readonly spatial: SpatialProjection[],
    private readonly bind: (
      inputs: readonly GPUBuffer[],
      outputs: readonly GPUBuffer[],
    ) => BoundOperation,
  ) {}

  static async create(ctx: ComputeContext, shape: AlphaMemoryShape, weights: AlphaMemoryWeights) {
    shape = Object.freeze({ ...shape });
    const { height, width, inputChannels, channels, intermediate, groups } = shape;
    positive(height, width, inputChannels, channels, intermediate, groups);
    if (channels % groups || weights.inputs.length !== 4 || weights.layers.length !== 3)
      throw new Error('Invalid alpha memory encoder geometry.');
    const rows = height * width,
      count = rows * channels;
    const owned: GPUBuffer[] = [],
      projections: Projection[] = [],
      spatial: SpatialProjection[] = [];
    const alloc = (n: number) => {
      const b = ctx.allocate(n * 4, GPUBufferUsage.STORAGE);
      owned.push(b);
      return b;
    };
    const upload = (data: ArrayBuffer, n: number) => {
      if (data.byteLength !== n * 4 || !new Float32Array(data).every(Number.isFinite))
        throw new Error('Invalid alpha memory weights.');
      const b = ctx.upload(data);
      owned.push(b);
      return b;
    };
    const project = async (
      k: number,
      n: number,
      w: ArrayBuffer,
      bias?: ArrayBuffer,
      gelu = false,
    ) => {
      const p = await Projection.create(
        ctx,
        { inputSize: k, outputSize: n },
        'fp32',
        w,
        undefined,
        bias ? { bias, activation: gelu ? 'gelu-erf' : 'identity' } : undefined,
      );
      projections.push(p);
      await p.prepare(rows);
      return p;
    };
    try {
      const shape = { height, width, channels, groups, epsilon: 1e-5 };
      const norm = await prepareGroupNorm(ctx, shape);
      const mix = await prepareSpatialTokenMix(ctx, height, width, channels);
      const ln = await prepareLayerNorm(ctx, rows, channels, 1e-5);
      const add = await prepareAdd(ctx, count);
      const toTokens = await prepareLayout(ctx, rows, channels, true),
        toPlanar = await prepareLayout(ctx, rows, channels, false);
      const a = alloc(count),
        b = alloc(count),
        c = alloc(count),
        d = alloc(count),
        e = alloc(count),
        mlp = alloc(rows * intermediate);
      const sizes = groupNormWorkspaceSizes(shape),
        workspace = { partial: alloc(sizes.partial / 4), stats: alloc(sizes.stats / 4) };
      const levels: { p: SpatialProjection; scale: GPUBuffer; bias: GPUBuffer; pos: GPUBuffer }[] =
        [];
      for (const w of weights.inputs) {
        const p = await SpatialProjection.create(
          ctx,
          { height, width, inputChannels: [inputChannels], outputChannels: channels },
          w.projection,
        );
        spatial.push(p);
        levels.push({
          p,
          scale: upload(w.norm.weight, channels),
          bias: upload(w.norm.bias, channels),
          pos: upload(w.position, count),
        });
      }
      const layers: {
        depth: GPUBuffer;
        point: Projection;
        n1: GPUBuffer[];
        n2: GPUBuffer[];
        up: Projection;
        down: Projection;
      }[] = [];
      for (const w of weights.layers) {
        layers.push({
          depth: upload(w.depthwise, channels * 9),
          point: await project(channels, channels, w.pointwise),
          n1: [upload(w.norm1.weight, channels), upload(w.norm1.bias, channels)],
          n2: [upload(w.norm2.weight, channels), upload(w.norm2.bias, channels)],
          up: await project(channels, intermediate, w.up.weight, w.up.bias, true),
          down: await project(intermediate, channels, w.down.weight, w.down.bias),
        });
      }
      const bind = (
        inputs: readonly GPUBuffer[],
        outputs: readonly GPUBuffer[],
      ): BoundOperation => {
        const all = [...inputs, ...outputs];
        if (
          inputs.length !== 4 ||
          outputs.length !== 4 ||
          new Set(all).size !== 8 ||
          all.some((v) => owned.includes(v))
        )
          throw new Error('Alpha memory boundary alias or count.');
        const ops: BoundOperation[] = [];
        for (const [i, l] of levels.entries()) {
          ops.push(
            l.p.prepare([inputs[i]], a),
            norm(a, l.scale, l.bias, b, workspace),
            toTokens([b, a]),
          );
          for (const layer of layers) {
            ops.push(
              mix([a, l.pos, layer.depth, b]),
              (pass) => layer.point.encode(pass, b, c, rows),
              add([a, c, d]),
              ln([d, ...layer.n1, e]),
              (pass) => layer.up.encode(pass, e, mlp, rows),
              (pass) => layer.down.encode(pass, mlp, c, rows),
              add([e, c, d]),
              ln([d, ...layer.n2, a]),
            );
          }
          ops.push(toPlanar([a, outputs[i]]));
        }
        return (pass) => {
          for (const op of ops) op(pass);
        };
      };
      return new AlphaMemoryEncoder(ctx, owned, projections, spatial, bind);
    } catch (error) {
      projections.forEach((p) => p.dispose());
      spatial.forEach((p) => p.dispose());
      owned.forEach((b) => ctx.release(b));
      throw error;
    }
  }
  prepare(inputs: readonly GPUBuffer[], outputs: readonly GPUBuffer[]) {
    this.ctx.assertActive();
    if (this.closed) throw new Error('Alpha memory encoder disposed.');
    const op = this.bind(inputs, outputs);
    return (pass: GPUComputePassEncoder) => {
      if (this.closed) throw new Error('Alpha memory encoder disposed.');
      op(pass);
    };
  }
  dispose() {
    if (this.closed) return;
    this.closed = true;
    this.projections.forEach((p) => p.dispose());
    this.spatial.forEach((p) => p.dispose());
    this.owned.forEach((b) => this.ctx.release(b));
  }
}
