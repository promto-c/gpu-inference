import type { ComputeContext } from './device';
import type { BoundOperation } from './fixedOperation';
import {
  distinctStorage,
  matchesStorage,
  storageResource,
  type StorageBinding,
} from './storageView';

export interface SpatialProjectionShape {
  readonly height: number;
  readonly width: number;
  readonly inputChannels: readonly number[];
  readonly outputChannels: number;
}

function geometry(shape: SpatialProjectionShape) {
  const { height, width, inputChannels, outputChannels } = shape;
  if (
    inputChannels.length < 1 ||
    inputChannels.length > 5 ||
    [height, width, outputChannels, ...inputChannels].some((v) => !Number.isSafeInteger(v) || v < 1)
  )
    throw new Error('Invalid spatial projection geometry.');
  const pixels = height * width,
    k = inputChannels.reduce((a, b) => a + b, 0);
  if (
    !Number.isSafeInteger(pixels) ||
    !Number.isSafeInteger(k) ||
    [pixels * outputChannels, ...inputChannels.map((c) => pixels * c), k * outputChannels].some(
      (v) => !Number.isSafeInteger(v) || v > 0x3fffffff,
    )
  )
    throw new Error('Spatial projection exceeds index range.');
  return { pixels, k };
}

/** FP32 output-major weights; inputs/output are planar NCHW (batch one).
 * Concatenation and NCHW/NHWC conversions are logical, never allocated.
 * Each workgroup computes 32 pixels x 16 output channels. */
export function spatialProjectionShader(shape: SpatialProjectionShape, biased: boolean) {
  const { pixels, k } = geometry(shape);
  const { inputChannels, outputChannels: n } = shape;
  const count = inputChannels.length;
  let offset = 0;
  const readers = inputChannels
    .map((channels, i) => {
      const start = offset;
      offset += channels;
      return `if(channel<${offset}u){return x${i}[(channel-${start}u)*P+pixel];}`;
    })
    .join('\n');
  return `
const P:u32=${pixels}u;
const K:u32=${k}u;
const N:u32=${n}u;
${inputChannels.map((_, i) => `@group(0) @binding(${i}) var<storage,read> x${i}:array<f32>;`).join('\n')}
@group(0) @binding(${count}) var<storage,read> weights:array<f32>;
@group(0) @binding(${count + 1}) var<storage,read_write> y:array<f32>;
${biased ? `@group(0) @binding(${count + 2}) var<storage,read> bias:array<f32>;` : ''}
var<workgroup> a:array<f32,512>;
var<workgroup> b:array<f32,256>;
fn feature(pixel:u32,channel:u32)->f32{
 ${readers}
 return 0.0;
}
@compute @workgroup_size(8,8)
fn main(@builtin(workgroup_id) group:vec3<u32>,@builtin(local_invocation_id) local:vec3<u32>,
 @builtin(local_invocation_index) lane:u32){
 var acc:array<f32,8>;
 for(var base=0u;base<K;base+=16u){
   for(var i=lane;i<512u;i+=64u){
     let c=base+i/32u;let p=group.x*32u+i%32u;
     a[i]=0.0;
     if(p<P && c<K){a[i]=feature(p,c);}
   }
   for(var i=lane;i<256u;i+=64u){
     let c=group.y*16u+i/16u;let inner=base+i%16u;
     b[i]=0.0;
     if(c<N && inner<K){b[i]=weights[c*K+inner];}
   }
   workgroupBarrier();
   for(var inner=0u;inner<16u;inner++){
     for(var c=0u;c<2u;c++){
       let bv=b[(local.y*2u+c)*16u+inner];
       for(var p=0u;p<4u;p++){
         let av=a[inner*32u+local.x+p*8u];
         acc[c*4u+p]=fma(av,bv,acc[c*4u+p]);
       }
     }
   }
   workgroupBarrier();
 }
 for(var c=0u;c<2u;c++){
   let channel=group.y*16u+local.y*2u+c;
   for(var p=0u;p<4u;p++){
     let pixel=group.x*32u+local.x+p*8u;
     if(pixel<P && channel<N){y[channel*P+pixel]=acc[c*4u+p]${biased ? '+bias[channel]' : ''};}
   }
 }
}`;
}

/** Owns only weights and optional bias; caller owns all activation buffers. */
export class SpatialProjection {
  private closed = false;
  private constructor(
    private readonly ctx: ComputeContext,
    readonly shape: SpatialProjectionShape,
    private readonly weight: GPUBuffer,
    private readonly bias: GPUBuffer | undefined,
    private readonly pipeline: GPUComputePipeline,
  ) {}

  static async create(
    ctx: ComputeContext,
    shape: SpatialProjectionShape,
    weight: ArrayBuffer,
    bias?: ArrayBuffer,
  ) {
    shape = Object.freeze({ ...shape, inputChannels: Object.freeze([...shape.inputChannels]) });
    const { pixels, k } = geometry(shape);
    const n = shape.outputChannels,
      limits = ctx.device.limits;
    const sizes = [
      ...shape.inputChannels.map((c) => pixels * c * 4),
      pixels * n * 4,
      k * n * 4,
      n * 4,
    ];
    if (
      sizes.some((s) => s > limits.maxBufferSize || s > limits.maxStorageBufferBindingSize) ||
      Math.ceil(pixels / 32) > limits.maxComputeWorkgroupsPerDimension ||
      Math.ceil(n / 16) > limits.maxComputeWorkgroupsPerDimension ||
      limits.maxStorageBuffersPerShaderStage < shape.inputChannels.length + 2 + Number(!!bias) ||
      limits.maxComputeInvocationsPerWorkgroup < 64 ||
      limits.maxComputeWorkgroupSizeX < 8 ||
      limits.maxComputeWorkgroupSizeY < 8 ||
      limits.maxComputeWorkgroupStorageSize < 3072
    )
      throw new Error('Spatial projection exceeds device limits.');
    if (
      weight.byteLength !== k * n * 4 ||
      !new Float32Array(weight).every(Number.isFinite) ||
      (bias && (bias.byteLength !== n * 4 || !new Float32Array(bias).every(Number.isFinite)))
    )
      throw new Error('Invalid spatial projection weights.');
    const pipeline = await ctx.pipeline(spatialProjectionShader(shape, !!bias));
    const w = ctx.upload(weight);
    try {
      return new SpatialProjection(ctx, shape, w, bias ? ctx.upload(bias) : undefined, pipeline);
    } catch (error) {
      ctx.release(w);
      throw error;
    }
  }

  prepare(inputs: readonly StorageBinding[], output: StorageBinding): BoundOperation {
    inputs = [...inputs];
    const { pixels } = geometry(this.shape);
    const buffers = [...inputs, this.weight, output, ...(this.bias ? [this.bias] : [])];
    const check = () => {
      this.ctx.assertActive();
      if (this.closed) throw new Error('Spatial projection disposed.');
      if (
        inputs.length !== this.shape.inputChannels.length ||
        !distinctStorage(buffers) ||
        inputs.some(
          (b, i) => !matchesStorage(this.ctx, b, pixels * this.shape.inputChannels[i] * 4),
        ) ||
        !matchesStorage(this.ctx, output, pixels * this.shape.outputChannels * 4) ||
        !this.ctx.owns(this.weight) ||
        (this.bias && !this.ctx.owns(this.bias))
      )
        throw new Error('Invalid spatial projection buffer shape, alias or ownership.');
    };
    check();
    const group = this.ctx.device.createBindGroup({
      layout: this.pipeline.getBindGroupLayout(0),
      entries: buffers.map((buffer, binding) => ({ binding, resource: storageResource(buffer) })),
    });
    return (pass) => {
      check();
      pass.setPipeline(this.pipeline);
      pass.setBindGroup(0, group);
      pass.dispatchWorkgroups(Math.ceil(pixels / 32), Math.ceil(this.shape.outputChannels / 16));
    };
  }

  dispose() {
    if (this.closed) return;
    this.closed = true;
    this.ctx.release(this.weight);
    if (this.bias) this.ctx.release(this.bias);
  }
}
