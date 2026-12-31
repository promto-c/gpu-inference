import type { AffineWeights } from './affineWeights';
import type { ComputeContext } from './device';
import { prepareFixedOperation, positive, type BoundOperation } from './fixedOperation';
import { Projection } from './gemv';
import { SpatialProjection } from './spatialProjection';
import { prepareAdd, prepareLayerNorm } from './transformerOps';

export interface AlphaQueryLayerWeights {
  readonly selfValue: AffineWeights;
  readonly selfOutput: AffineWeights;
  readonly value: AffineWeights;
  readonly offsets: AffineWeights;
  readonly attention: AffineWeights;
  readonly output: AffineWeights;
  readonly norm1: AffineWeights;
  readonly norm2: AffineWeights;
  readonly norm3: AffineWeights;
  readonly up: AffineWeights;
  readonly down: AffineWeights;
}
export interface AlphaQueryWeights {
  readonly content: AffineWeights;
  readonly contentNorm: AffineWeights;
  readonly positionUp: AffineWeights;
  readonly positionDown: AffineWeights;
  readonly positionNorm: AffineWeights;
  readonly layers: readonly AlphaQueryLayerWeights[];
}

/** Batch-one, one-query, four same-resolution levels. Fuses stable
 * attention softmax, box-relative offsets, zero-padded bilinear sampling
 * and weighted reduction. Values are planar NCHW, with contiguous heads. */
export async function prepareDeformableQuery(
  ctx: ComputeContext,
  height: number,
  width: number,
  heads: number,
  dim: number,
  points: number,
) {
  positive(height, width, heads, dim, points);
  const channels = heads * dim,
    pixels = height * width,
    samples = points * 4;
  if (ctx.device.limits.maxStorageBuffersPerShaderStage < 8)
    throw new Error('Deformable query exceeds device binding limits.');
  return prepareFixedOperation(
    ctx,
    `
const H:u32=${height}u;const W:u32=${width}u;const P:u32=H*W;
${Array.from({ length: 4 }, (_, i) => `@group(0) @binding(${i}) var<storage,read> v${i}:array<f32>;`).join('\n')}
@group(0) @binding(4) var<storage,read> offsets:array<f32>;
@group(0) @binding(5) var<storage,read> attention:array<f32>;
@group(0) @binding(6) var<storage,read> box:array<f32>;
@group(0) @binding(7) var<storage,read_write> y:array<f32>;
fn tap(level:u32,c:u32,x:i32,z:i32)->f32{
 if(x<0||z<0||x>=i32(W)||z>=i32(H)){return 0.0;}
 let i=c*P+u32(z)*W+u32(x);
 switch(level){case 0u:{return v0[i];}case 1u:{return v1[i];}case 2u:{return v2[i];}default:{return v3[i];}}
}
@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) id:vec3<u32>){
 let c=id.x;if(c>=${channels}u){return;}
 let base=(c/${dim}u)*${samples}u;
 let lo=clamp(vec2<f32>(box[0],box[1]),vec2<f32>(0.0),vec2<f32>(1.0));
 let hi=clamp(vec2<f32>(box[2],box[3]),vec2<f32>(0.0),vec2<f32>(1.0));
 let center=(lo+hi)*0.5;let extent=max(hi-lo,vec2<f32>(0.0001));
 var m=attention[base];
 for(var i=1u;i<${samples}u;i++){m=max(m,attention[base+i]);}
 var sum=0.0;var total=0.0;
 for(var i=0u;i<${samples}u;i++){
   let j=base+i;let weight=exp(attention[j]-m);sum+=weight;
   let location=center+vec2<f32>(offsets[2u*j],offsets[2u*j+1u])/${points}.0*extent*0.5;
   let grid=location*2.0-1.0;
   let p=((grid+1.0)*vec2<f32>(f32(W),f32(H))-1.0)*0.5;
   if(p.x<=-1.0||p.y<=-1.0||p.x>=f32(W)||p.y>=f32(H)){continue;}
   let ij=vec2<i32>(floor(p));let f=fract(p);let level=i/${points}u;
   let a=mix(tap(level,c,ij.x,ij.y),tap(level,c,ij.x+1,ij.y),f.x);
   let b=mix(tap(level,c,ij.x,ij.y+1),tap(level,c,ij.x+1,ij.y+1),f.x);
   total+=mix(a,b,f.y)*weight;
 }
 y[c]=total/sum;
}`,
    [...Array(4).fill(channels * pixels), heads * samples * 2, heads * samples, 4, channels],
    [Math.ceil(channels / 128), 1],
  );
}

export interface AlphaQueryBuffers {
  readonly memory: readonly GPUBuffer[];
  readonly content: GPUBuffer;
  readonly fourier: GPUBuffer;
  readonly box: GPUBuffer;
  readonly query: GPUBuffer;
  /** Optional intermediate output per layer for qualification. */
  readonly layerOutputs?: readonly GPUBuffer[];
}

/** Exact single-object decoder. Self-attention has one key, so its
 * softmax is identically one for finite scores: only V and output
 * projections are necessary. This is not a multi-query implementation. */
export class AlphaQueryDecoder {
  private closed = false;
  private constructor(
    private readonly ctx: ComputeContext,
    private readonly owned: GPUBuffer[],
    private readonly projections: Projection[],
    private readonly spatial: SpatialProjection[],
    private readonly bind: (b: AlphaQueryBuffers) => BoundOperation,
  ) {}

  static async create(
    ctx: ComputeContext,
    height: number,
    width: number,
    weights: AlphaQueryWeights,
  ) {
    positive(height, width);
    if (weights.layers.length !== 6) throw new Error('Expected six alpha query layers.');
    const owned: GPUBuffer[] = [],
      projections: Projection[] = [],
      spatial: SpatialProjection[] = [];
    const alloc = (n: number) => {
      const b = ctx.allocate(n * 4, GPUBufferUsage.STORAGE);
      owned.push(b);
      return b;
    };
    const upload = (v: ArrayBuffer, n: number) => {
      if (v.byteLength !== n * 4 || !new Float32Array(v).every(Number.isFinite))
        throw new Error('Invalid query weights.');
      const b = ctx.upload(v);
      owned.push(b);
      return b;
    };
    const project = async (k: number, n: number, w: AffineWeights, gelu = false) => {
      if (!new Float32Array(w.weight).every(Number.isFinite))
        throw new Error('Invalid query weights.');
      const p = await Projection.create(
        ctx,
        { inputSize: k, outputSize: n },
        'fp32',
        w.weight,
        undefined,
        { bias: w.bias, activation: gelu ? 'gelu-erf' : 'identity' },
      );
      projections.push(p);
      return p;
    };
    const norm = (w: AffineWeights) => [upload(w.weight, 192), upload(w.bias, 192)];
    try {
      const ln = await prepareLayerNorm(ctx, 1, 192, 1e-5),
        add = await prepareAdd(ctx, 192);
      const copy = await prepareFixedOperation(
        ctx,
        `
@group(0) @binding(0) var<storage,read> x:array<f32>;
@group(0) @binding(1) var<storage,read_write> y:array<f32>;
@compute @workgroup_size(128) fn main(@builtin(global_invocation_id) id:vec3<u32>){if(id.x<192u){y[id.x]=x[id.x];}}
`,
        [192, 192],
        [2, 1],
      );
      const sample = await prepareDeformableQuery(ctx, height, width, 8, 24, 4);
      const a = alloc(192),
        b = alloc(192),
        c = alloc(192),
        d = alloc(192),
        pos = alloc(192),
        mlp = alloc(768);
      const offsets = alloc(256),
        attention = alloc(128);
      const values = Array.from({ length: 4 }, () => alloc(height * width * 192));
      const content = await project(2048, 192, weights.content),
        cn = norm(weights.contentNorm);
      const pu = await project(256, 192, weights.positionUp, true),
        pd = await project(192, 192, weights.positionDown),
        pn = norm(weights.positionNorm);
      type Layer = {
        sv: Projection;
        so: Projection;
        v: SpatialProjection;
        off: Projection;
        att: Projection;
        out: Projection;
        n1: GPUBuffer[];
        n2: GPUBuffer[];
        n3: GPUBuffer[];
        up: Projection;
        down: Projection;
      };
      const layers: Layer[] = [];
      for (const w of weights.layers) {
        const v = await SpatialProjection.create(
          ctx,
          { height, width, inputChannels: [192], outputChannels: 192 },
          w.value.weight,
          w.value.bias,
        );
        spatial.push(v);
        layers.push({
          v,
          sv: await project(192, 192, w.selfValue),
          so: await project(192, 192, w.selfOutput),
          off: await project(192, 256, w.offsets),
          att: await project(192, 128, w.attention),
          out: await project(192, 192, w.output),
          n1: norm(w.norm1),
          n2: norm(w.norm2),
          n3: norm(w.norm3),
          up: await project(192, 768, w.up, true),
          down: await project(768, 192, w.down),
        });
      }
      const bind = (buffers: AlphaQueryBuffers) => {
        const all = [
          ...buffers.memory,
          buffers.content,
          buffers.fourier,
          buffers.box,
          buffers.query,
          ...(buffers.layerOutputs ?? []),
        ];
        if (
          buffers.memory.length !== 4 ||
          (buffers.layerOutputs && buffers.layerOutputs.length !== 6) ||
          new Set(all).size !== all.length ||
          all.some((v) => owned.includes(v))
        )
          throw new Error('Alpha query boundary alias or count.');
        const ops: BoundOperation[] = [
          (pass) => content.encode(pass, buffers.content, b),
          ln([b, ...cn, a]),
          (pass) => pu.encode(pass, buffers.fourier, b),
          (pass) => pd.encode(pass, b, c),
          ln([c, ...pn, pos]),
        ];
        for (const [i, l] of layers.entries()) {
          ops.push(
            (pass) => l.sv.encode(pass, a, b),
            (pass) => l.so.encode(pass, b, c),
            add([a, c, d]),
            ln([d, ...l.n1, a]),
            add([a, pos, b]),
            (pass) => l.off.encode(pass, b, offsets),
            (pass) => l.att.encode(pass, b, attention),
          );
          for (let j = 0; j < 4; j++) ops.push(l.v.prepare([buffers.memory[j]], values[j]));
          ops.push(
            sample([...values, offsets, attention, buffers.box, c]),
            (pass) => l.out.encode(pass, c, b),
            add([a, b, d]),
            ln([d, ...l.n2, a]),
            (pass) => l.up.encode(pass, a, mlp),
            (pass) => l.down.encode(pass, mlp, b),
            add([a, b, d]),
            ln([d, ...l.n3, a]),
          );
          if (buffers.layerOutputs) ops.push(copy([a, buffers.layerOutputs[i]]));
        }
        ops.push(copy([a, buffers.query]));
        return (pass: GPUComputePassEncoder) => {
          for (const op of ops) op(pass);
        };
      };
      return new AlphaQueryDecoder(ctx, owned, projections, spatial, bind);
    } catch (error) {
      projections.forEach((p) => p.dispose());
      spatial.forEach((p) => p.dispose());
      owned.forEach((b) => ctx.release(b));
      throw error;
    }
  }
  prepare(buffers: AlphaQueryBuffers) {
    this.ctx.assertActive();
    if (this.closed) throw new Error('Alpha query decoder disposed.');
    const op = this.bind(buffers);
    return (pass: GPUComputePassEncoder) => {
      if (this.closed) throw new Error('Alpha query decoder disposed.');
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
