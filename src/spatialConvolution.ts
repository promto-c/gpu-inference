import type { ComputeContext } from './device';
import { positive, prepareFixedOperation } from './fixedOperation';
import { erfApproxWgsl } from './activations';

/** Batch-one planar FP32. Only the convolution geometries used by
 * WeVisOne alpha decoding are admitted. Weights retain ONNX layout. */
export interface SpatialConvolutionShape {
  readonly height: number;
  readonly width: number;
  readonly inputChannels: number;
  readonly outputChannels: number;
  readonly kind: 'conv3x3' | 'conv3x3s2' | 'transpose4x4s2' | 'shuffle3x3' | 'shuffle3x3gelu';
}

export function spatialConvolutionLayout(shape: SpatialConvolutionShape) {
  const { height, width, inputChannels, outputChannels, kind } = shape;
  positive(height, width, inputChannels, outputChannels);
  if (!['conv3x3', 'conv3x3s2', 'transpose4x4s2', 'shuffle3x3', 'shuffle3x3gelu'].includes(kind))
    throw new Error('Unsupported spatial convolution geometry.');
  const shuffle = kind === 'shuffle3x3' || kind === 'shuffle3x3gelu';
  const transpose = kind === 'transpose4x4s2';
  const stride = kind === 'conv3x3s2' ? 2 : 1;
  const h = transpose || shuffle ? height * 2 : Math.ceil(height / stride);
  const w = transpose || shuffle ? width * 2 : Math.ceil(width / stride);
  const input = height * width * inputChannels;
  const output = h * w * outputChannels;
  const weights = inputChannels * outputChannels * (transpose ? 16 : shuffle ? 36 : 9);
  positive(input, output, weights);
  return { input, output, weights, height: h, width: w };
}

/** Implicit im2col in workgroup memory, never a global expanded tensor.
 * Transpose uses four disjoint output phases, each with four contributing
 * taps per input channel, avoiding atomics and zero-insertion. */
export function spatialConvolutionShader(shape: SpatialConvolutionShape, biased: boolean) {
  const layout = spatialConvolutionLayout(shape);
  const { height: h, width: w, inputChannels: c, outputChannels: out, kind } = shape;
  const transpose = kind === 'transpose4x4s2';
  const shuffle = kind === 'shuffle3x3' || kind === 'shuffle3x3gelu';
  const stride = kind === 'conv3x3s2' ? 2 : 1;
  const n = out * (shuffle ? 4 : 1);
  const oh = transpose || shuffle ? h : layout.height,
    ow = transpose || shuffle ? w : layout.width;
  const gelu = kind === 'shuffle3x3gelu';
  const k = c * (transpose ? 4 : 9);
  const feature = transpose
    ? `
 let tap=inner%4u;let channel=inner/4u;
 let py=phase/2u;let px=phase%2u;
 let iy=i32(pixel/W)+i32(py)-i32(tap/2u);
 let ix=i32(pixel%W)+i32(px)-i32(tap%2u);
 `
    : `
 let tap=inner%9u;let channel=inner/9u;
 let iy=i32(pixel/OW)*STRIDE+i32(tap/3u)-1;
 let ix=i32(pixel%OW)*STRIDE+i32(tap%3u)-1;
 `;
  return `
const H:u32=${h}u;const W:u32=${w}u;const P:u32=H*W;
const OW:u32=${ow}u;const OP:u32=${oh * ow}u;const STRIDE:i32=${stride};
const K:u32=${k}u;const N:u32=${n}u;
const NT:u32=${Math.ceil(n / 16)}u;
@group(0) @binding(0) var<storage,read> x:array<f32>;
@group(0) @binding(1) var<storage,read> weight:array<f32>;
@group(0) @binding(2) var<storage,read_write> y:array<f32>;
${biased ? '@group(0) @binding(3) var<storage,read> bias:array<f32>;' : ''}
${gelu ? erfApproxWgsl : ''}
var<workgroup> a:array<f32,1024>;
var<workgroup> b:array<f32,256>;
fn feature(pixel:u32,inner:u32,phase:u32)->f32{
 ${feature}
 if(iy<0||ix<0||iy>=i32(H)||ix>=i32(W)){return 0.0;}
 return x[channel*P+u32(iy)*W+u32(ix)];
}
fn coefficient(channel:u32,inner:u32,phase:u32)->f32{
 ${
   transpose
     ? `
 let tap=inner%4u;let input=inner/4u;
 let ky=(1u-phase/2u)+2u*(tap/2u);
 let kx=(1u-phase%2u)+2u*(tap%2u);
 return weight[((input*N+channel)*4u+ky)*4u+kx];`
     : 'return weight[channel*K+inner];'
 }
}
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) group:vec3<u32>,@builtin(local_invocation_index) lane:u32){
 let phase=group.y/NT;let ct=group.y%NT;
 let lx=lane%16u;let ly=lane/16u;
 var acc:array<f32,8>;
 for(var base=0u;base<K;base+=16u){
   for(var i=lane;i<1024u;i+=128u){
     let inner=base+i/64u;let pixel=group.x*64u+i%64u;
     a[i]=0.0;
     if(pixel<OP&&inner<K){a[i]=feature(pixel,inner,phase);}
   }
   for(var i=lane;i<256u;i+=128u){
     let channel=ct*16u+i/16u;let inner=base+i%16u;
     b[i]=0.0;
     if(channel<N&&inner<K){b[i]=coefficient(channel,inner,phase);}
   }
   workgroupBarrier();
   for(var inner=0u;inner<16u;inner++){
     for(var c=0u;c<2u;c++){
       let bv=b[(ly*2u+c)*16u+inner];
       for(var p=0u;p<4u;p++){
         acc[c*4u+p]=fma(a[inner*64u+lx+p*16u],bv,acc[c*4u+p]);
       }
     }
   }
   workgroupBarrier();
 }
 for(var c=0u;c<2u;c++){
   let channel=ct*16u+ly*2u+c;
   for(var p=0u;p<4u;p++){
     let pixel=group.x*64u+lx+p*16u;
     if(pixel<OP&&channel<N){
       let dst=${transpose ? 'channel*P*4u+(2u*(pixel/W)+phase/2u)*2u*W+2u*(pixel%W)+phase%2u' : shuffle ? '(channel/4u)*P*4u+(2u*(pixel/W)+(channel%4u)/2u)*2u*W+2u*(pixel%W)+channel%2u' : 'channel*OP+pixel'};
       let v=acc[c*4u+p]${biased ? '+bias[channel]' : ''};
       y[dst]=${gelu ? '0.5*v*(1.0+erfApprox(v*0.7071067811865476))' : 'v'};
     }
   }
 }
}`;
}

export async function prepareSpatialConvolution(
  ctx: ComputeContext,
  shape: SpatialConvolutionShape,
  biased = false,
) {
  const layout = spatialConvolutionLayout(shape);
  const phases = shape.kind === 'transpose4x4s2' ? 4 : 1;
  const shuffle = shape.kind === 'shuffle3x3' || shape.kind === 'shuffle3x3gelu';
  const channels = shape.outputChannels * (shuffle ? 4 : 1);
  const pixels =
    shape.kind === 'conv3x3s2' ? layout.height * layout.width : shape.height * shape.width;
  return prepareFixedOperation(
    ctx,
    spatialConvolutionShader(shape, biased),
    [layout.input, layout.weights, layout.output, ...(biased ? [channels] : [])],
    [Math.ceil(pixels / 64), Math.ceil(channels / 16) * phases],
    5120,
  );
}
