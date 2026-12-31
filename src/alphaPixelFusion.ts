import type { AffineWeights } from './affineWeights';
import type { ComputeContext } from './device';
import { prepareFixedOperation, type BoundOperation } from './fixedOperation';
import {
  prepareSpatialConvolution,
  spatialConvolutionLayout,
  type SpatialConvolutionShape,
} from './spatialConvolution';
import { SpatialProjection } from './spatialProjection';
import { prepareGroupNorm, groupNormWorkspaceSizes } from './groupNorm';
import { preparePlanarResize } from './highresRefinement';
import { Projection } from './gemv';
import type { AlphaActivationWorkspace } from './alphaActivationWorkspace';
import type { StorageBinding } from './storageView';

interface ConvNorm {
  readonly conv: ArrayBuffer;
  readonly norm: AffineWeights;
}
export interface AlphaPixelFusionWeights {
  readonly lateral: readonly ArrayBuffer[];
  readonly fpn: readonly ConvNorm[];
  readonly shuffle: readonly AffineWeights[];
  readonly cnn: readonly ConvNorm[];
  readonly fpnProjection: ArrayBuffer;
  readonly cnnProjection: ArrayBuffer;
  readonly smoothNorm: AffineWeights;
  readonly smoothConv: ArrayBuffer;
  readonly residualShuffle: AffineWeights;
  readonly maskUp: AffineWeights;
  readonly maskDown: AffineWeights;
}
export interface AlphaPixelFusionBuffers {
  readonly memory: readonly GPUBuffer[];
  readonly rgb: GPUBuffer;
  readonly query: GPUBuffer;
  readonly features: GPUBuffer;
  readonly logits: GPUBuffer;
}

/** Fixed released 42x78 grid. Exact adaptive pooling along width followed
 * by half-pixel interpolation along height. Pool bins overlap as in
 * PyTorch adaptive_avg_pool2d. No dense pooling matrix is needed. */
export async function preparePixelFusionResize(
  ctx: ComputeContext,
  grid: readonly [number, number] = [42, 78],
) {
  const [rows, cols] = grid;
  if (rows !== 42 || cols !== 78) {
    // The official decoder first adaptive-pools each oversized axis,
    // then interpolates the remaining axes with align_corners=false.
    const h = rows * 4,
      w = cols * 4,
      ph = Math.min(h, 256),
      pw = Math.min(w, 256);
    return prepareFixedOperation(
      ctx,
      `
@group(0) @binding(0) var<storage,read> x:array<f32>;
@group(0) @binding(1) var<storage,read_write> y:array<f32>;
fn pooled(c:u32,row:u32,col:u32)->f32{
 let r0=row*${h}u/${ph}u;let r1=((row+1u)*${h}u+${ph - 1}u)/${ph}u;
 let c0=col*${w}u/${pw}u;let c1=((col+1u)*${w}u+${pw - 1}u)/${pw}u;
 var sum=0.0;
 for(var r=r0;r<r1;r++){for(var k=c0;k<c1;k++){sum+=x[(c*${h}u+r)*${w}u+k];}}
 return sum/f32((r1-r0)*(c1-c0));
}
@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) id:vec3<u32>){
 let col=id.x%256u;let row=id.x/256u;let c=id.y;
 let py=clamp((f32(row)+0.5)*${ph}.0/256.0-0.5,0.0,${ph - 1}.0);
 let px=clamp((f32(col)+0.5)*${pw}.0/256.0-0.5,0.0,${pw - 1}.0);
 let y0=u32(floor(py));let y1=min(y0+1u,${ph - 1}u);
 let x0=u32(floor(px));let x1=min(x0+1u,${pw - 1}u);
 y[c*65536u+id.x]=mix(mix(pooled(c,y0,x0),pooled(c,y0,x1),fract(px)),
                       mix(pooled(c,y1,x0),pooled(c,y1,x1),fract(px)),fract(py));
}`,
      [64 * h * w, 64 * 256 * 256],
      [512, 64],
    );
  }
  return prepareFixedOperation(
    ctx,
    `
@group(0) @binding(0) var<storage,read> x:array<f32>;
@group(0) @binding(1) var<storage,read_write> y:array<f32>;
fn pooled(c:u32,row:u32,col:u32)->f32{
 let first=col*312u/256u;let end=((col+1u)*312u+255u)/256u;
 var v=0.0;
 for(var k=first;k<end;k++){v+=x[(c*168u+row)*312u+k]/f32(end-first);}
 return v;
}
@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) id:vec3<u32>){
 let col=id.x%256u;let row=id.x/256u;let c=id.y;
 let p=clamp((f32(row)+0.5)*168.0/256.0-0.5,0.0,167.0);
 let lo=u32(floor(p));let hi=min(lo+1u,167u);
 y[c*65536u+id.x]=mix(pooled(c,lo,col),pooled(c,hi,col),fract(p));
}`,
    [64 * 168 * 312, 64 * 256 * 256],
    [512, 64],
  );
}

async function planarAdd(ctx: ComputeContext, pixels: number, channels: number) {
  return prepareFixedOperation(
    ctx,
    `
@group(0) @binding(0) var<storage,read> a:array<f32>;
@group(0) @binding(1) var<storage,read> b:array<f32>;
@group(0) @binding(2) var<storage,read_write> y:array<f32>;
@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) id:vec3<u32>){
 if(id.x<${pixels}u){let i=id.y*${pixels}u+id.x;y[i]=a[i]+b[i];}
}`,
    [pixels * channels, pixels * channels, pixels * channels],
    [Math.ceil(pixels / 128), channels],
  );
}

/** Released single-query 1024px alpha pixel fusion, for the 42x78 ViT
 * grid. Owns resident weights and scratch; borrows all boundary buffers.
 * Caller serializes submissions and waits before disposal. */
export class AlphaPixelFusion {
  private closed = false;
  private constructor(
    private readonly ctx: ComputeContext,
    private readonly owned: GPUBuffer[],
    private readonly spatial: SpatialProjection[],
    private readonly linear: Projection[],
    private readonly bind: (b: AlphaPixelFusionBuffers) => BoundOperation,
  ) {}
  static async create(
    ctx: ComputeContext,
    w: AlphaPixelFusionWeights,
    shared?: AlphaActivationWorkspace,
    grid: readonly [number, number] = [42, 78],
  ) {
    const [height, width] = grid;
    if (
      w.lateral.length !== 4 ||
      w.fpn.length !== 3 ||
      w.shuffle.length !== 2 ||
      w.cnn.length !== 2
    )
      throw new Error('Invalid pixel fusion weight count.');
    shared?.assertContext(ctx);
    const owned: GPUBuffer[] = [],
      spatial: SpatialProjection[] = [],
      linear: Projection[] = [];
    const alloc = (n: number) => {
      const b = ctx.allocate(n * 4, GPUBufferUsage.STORAGE);
      owned.push(b);
      return b;
    };
    const activation = (slot: number, n: number) => (shared ? shared.view(slot, n) : alloc(n));
    const upload = (data: ArrayBuffer, n: number) => {
      if (data.byteLength !== n * 4 || !new Float32Array(data).every(Number.isFinite))
        throw new Error('Invalid pixel fusion weights.');
      const b = ctx.upload(data);
      owned.push(b);
      return b;
    };
    const project = async (height: number, width: number, c: number, weight: ArrayBuffer) => {
      const p = await SpatialProjection.create(
        ctx,
        { height, width, inputChannels: [c], outputChannels: c },
        weight,
      );
      spatial.push(p);
      return p;
    };
    const conv = async (
      shape: SpatialConvolutionShape,
      weight: ArrayBuffer,
      bias?: ArrayBuffer,
    ) => {
      const layout = spatialConvolutionLayout(shape);
      const k = upload(weight, layout.weights);
      const b = bias
        ? upload(bias, shape.outputChannels * (shape.kind.startsWith('shuffle') ? 4 : 1))
        : undefined;
      const bind = await prepareSpatialConvolution(ctx, shape, Boolean(b));
      return (x: StorageBinding, y: StorageBinding) => bind([x, k, y, ...(b ? [b] : [])]);
    };
    const norm = async (
      height: number,
      width: number,
      channels: number,
      weights: AffineWeights,
    ) => {
      const shape = { height, width, channels, groups: 32, epsilon: 1e-5 };
      const bind = await prepareGroupNorm(ctx, shape, 'gelu-erf');
      const sizes = groupNormWorkspaceSizes(shape);
      const scale = upload(weights.weight, channels),
        bias = upload(weights.bias, channels);
      const workspace = { partial: alloc(sizes.partial / 4), stats: alloc(sizes.stats / 4) };
      return (x: StorageBinding, y: StorageBinding) => bind(x, scale, bias, y, workspace);
    };
    const proj = async (k: number, n: number, weights: AffineWeights, gelu = false) => {
      if (!new Float32Array(weights.weight).every(Number.isFinite))
        throw new Error('Invalid pixel fusion weights.');
      const p = await Projection.create(
        ctx,
        { inputSize: k, outputSize: n },
        'fp32',
        weights.weight,
        undefined,
        { bias: weights.bias, activation: gelu ? 'gelu-erf' : 'identity' },
      );
      linear.push(p);
      return p;
    };
    try {
      const lateral: SpatialProjection[] = [];
      for (const weight of w.lateral) lateral.push(await project(height, width, 192, weight));
      const n = height * width * 192;
      // The shared path reuses slots only after each value's final read.
      // A/B/C/D: FPN ping-pong; B/C: successive shuffle outputs;
      // A/B: square smoothing; C/D/E: semantic sum; A/B: CNN stem.
      // D and C are then reused by the CNN head. E survives to final fusion.
      const a = activation(0, n),
        b = activation(1, n),
        c = activation(2, n),
        d = activation(3, n);
      const add = await planarAdd(ctx, height * width, 192);
      const fpn: ((x: StorageBinding, y: StorageBinding) => BoundOperation)[] = [];
      for (const weights of w.fpn) {
        const cv = await conv(
          { height, width, inputChannels: 192, outputChannels: 192, kind: 'conv3x3' },
          weights.conv,
        );
        const gn = await norm(height, width, 192, weights.norm);
        fpn.push((x, y) => {
          const p = cv(x, d),
            q = gn(d, y);
          return (pass) => {
            p(pass);
            q(pass);
          };
        });
      }
      const sh0 = activation(1, height * width * 4 * 192),
        sh1 = activation(2, height * width * 16 * 64);
      const shuffle0 = await conv(
        { height, width, inputChannels: 192, outputChannels: 192, kind: 'shuffle3x3gelu' },
        w.shuffle[0].weight,
        w.shuffle[0].bias,
      );
      const shuffle1 = await conv(
        {
          height: height * 2,
          width: width * 2,
          inputChannels: 192,
          outputChannels: 64,
          kind: 'shuffle3x3gelu',
        },
        w.shuffle[1].weight,
        w.shuffle[1].bias,
      );
      const fpnSmall = activation(0, 256 * 256 * 64),
        projected = activation(1, 256 * 256 * 64);
      const resized = (await preparePixelFusionResize(ctx, grid))([sh1, fpnSmall]);
      const fp = await project(256, 256, 64, w.fpnProjection);
      const smoothNorm = await norm(256, 256, 64, w.smoothNorm);
      const smooth = await conv(
        { height: 256, width: 256, inputChannels: 64, outputChannels: 64, kind: 'conv3x3' },
        w.smoothConv,
      );
      const bilinear = activation(2, 512 * 512 * 64),
        residual = activation(3, 512 * 512 * 64),
        fused = activation(4, 512 * 512 * 64);
      const resize = await preparePlanarResize(ctx, 64, 256, 512);
      const residualConv = await conv(
        { height: 256, width: 256, inputChannels: 64, outputChannels: 64, kind: 'shuffle3x3' },
        w.residualShuffle.weight,
        w.residualShuffle.bias,
      );
      const addLarge = await planarAdd(ctx, 512 * 512, 64);
      const rgb0 = activation(0, 512 * 512 * 128),
        rgb1 = activation(1, 512 * 512 * 128);
      // Semantic residual is dead after fusion; reuse it for the CNN convolution.
      const rgbSmall = residual;
      const cnn0 = await conv(
        { height: 1024, width: 1024, inputChannels: 3, outputChannels: 128, kind: 'conv3x3s2' },
        w.cnn[0].conv,
      );
      const cn0 = await norm(512, 512, 128, w.cnn[0].norm);
      const cnn1 = await conv(
        { height: 512, width: 512, inputChannels: 128, outputChannels: 64, kind: 'conv3x3' },
        w.cnn[1].conv,
      );
      const cn1 = await norm(512, 512, 64, w.cnn[1].norm);
      const cp = await project(512, 512, 64, w.cnnProjection);
      const maskUp = await proj(192, 192, w.maskUp, true),
        maskDown = await proj(192, 65, w.maskDown);
      const hidden = alloc(192),
        kernel = alloc(65);
      const predict = await prepareFixedOperation(
        ctx,
        `
@group(0) @binding(0) var<storage,read> x:array<f32>;
@group(0) @binding(1) var<storage,read> k:array<f32>;
@group(0) @binding(2) var<storage,read_write> y:array<f32>;
@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) id:vec3<u32>){
 var v=0.0;for(var c=0u;c<64u;c++){v=fma(x[c*262144u+id.x],k[c],v);}
 y[id.x]=v+k[64];
}`,
        [64 * 512 * 512, 65, 512 * 512],
        [2048, 1],
      );
      const bind = (v: AlphaPixelFusionBuffers) => {
        const all = [...v.memory, v.rgb, v.query, v.features, v.logits];
        if (
          v.memory.length !== 4 ||
          new Set(all).size !== 8 ||
          all.some((b) => owned.includes(b) || shared?.owns(b))
        )
          throw new Error('Pixel fusion boundary alias or count.');
        const ops: BoundOperation[] = [lateral[3].prepare([v.memory[3]], a)];
        for (let i = 0; i < 3; i++)
          ops.push(lateral[2 - i].prepare([v.memory[2 - i]], b), add([a, b, c]), fpn[i](c, a));
        ops.push(
          shuffle0(a, sh0),
          shuffle1(sh0, sh1),
          resized,
          fp.prepare([fpnSmall], projected),
          smoothNorm(projected, fpnSmall),
          smooth(fpnSmall, projected),
          resize([projected, bilinear]),
          residualConv(projected, residual),
          addLarge([bilinear, residual, fused]),
          cnn0(v.rgb, rgb0),
          cn0(rgb0, rgb1),
          cnn1(rgb1, rgbSmall),
          cn1(rgbSmall, bilinear),
          cp.prepare([bilinear], residual),
          addLarge([fused, residual, v.features]),
          (pass) => maskUp.encode(pass, v.query, hidden),
          (pass) => maskDown.encode(pass, hidden, kernel),
          predict([v.features, kernel, v.logits]),
        );
        return (pass: GPUComputePassEncoder) => {
          for (const op of ops) op(pass);
        };
      };
      return new AlphaPixelFusion(ctx, owned, spatial, linear, bind);
    } catch (error) {
      spatial.forEach((p) => p.dispose());
      linear.forEach((p) => p.dispose());
      owned.forEach((b) => ctx.release(b));
      throw error;
    }
  }
  prepare(b: AlphaPixelFusionBuffers) {
    this.ctx.assertActive();
    if (this.closed) throw new Error('Pixel fusion disposed.');
    const op = this.bind(b);
    return (pass: GPUComputePassEncoder) => {
      if (this.closed) throw new Error('Pixel fusion disposed.');
      op(pass);
    };
  }
  dispose() {
    if (this.closed) return;
    this.closed = true;
    this.spatial.forEach((p) => p.dispose());
    this.linear.forEach((p) => p.dispose());
    this.owned.forEach((b) => this.ctx.release(b));
  }
}
