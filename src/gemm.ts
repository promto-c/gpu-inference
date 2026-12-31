import type { ProjectionShape, WeightFormat } from './gemv';
import { projectionEpilogue, type ProjectionActivation } from './projectionEpilogue';

export const GEMM_TILE = 32;

/** Portable register-tiled GEMM. Decode compressed weights in shared tiles,
 * then reuse each tile across 32 tokens. All accumulators are FP32. */
export function gemmShader(
  shape: ProjectionShape,
  format: WeightFormat,
  rows: number,
  activation?: ProjectionActivation,
  layout: 'compact' | 'padded' = 'compact',
  packedLoadWidth: 1 | 2 | 4 | 8 = 1,
): string {
  if (packedLoadWidth !== 1 && (format !== 'fp16' || ![2, 4, 8].includes(packedLoadWidth)))
    throw new Error('Packed tile loading requires FP16 weights.');
  const stride = layout === 'padded' ? 33 : 32;
  const epilogue = projectionEpilogue(format, activation);
  const { inputSize: k, outputSize: n } = shape;
  const decode =
    format === 'fp32'
      ? 'return weights[i];'
      : format === 'fp16'
        ? 'let w=unpack2x16float(weights[i/2u]);return w[i%2u];'
        : format === 'q8-row'
          ? 'let w=bitcast<i32>(weights[i/4u] << (24u-(i%4u)*8u)) >> 24;return f32(w);'
          : format === 'q8'
            ? 'let w=bitcast<i32>(weights[i/4u] << (24u-(i%4u)*8u)) >> 24;return f32(w)*scales[i/32u];'
            : 'let w=bitcast<i32>(weights[i/8u] << (28u-(i%8u)*4u)) >> 28;return f32(w)*scales[i/32u];';
  // Read a packed word once and populate both halves in the padded tile.
  // Keep the existing FP32 FMA sequence and independent tail guards.
  const tileLoad =
    packedLoadWidth === 1
      ? `for(var i=lane;i<1024u;i+=64u){
      let r=i/32u;
      let c=i%32u;
      let token=group.y*32u+r;
      let channel=group.x*32u+r;
      a[r*${stride}u+c]=0.0;
      b[r*${stride}u+c]=0.0;
      if(token<M){a[r*${stride}u+c]=x[token*K+base+c];}
      if(channel<N){b[r*${stride}u+c]=weight(channel*K+base+c);}
    }`
      : `for(var i=lane*${packedLoadWidth}u;i<1024u;i+=${64 * packedLoadWidth}u){
      let r=i/32u;
      let c=i%32u;
      let token=group.y*32u+r;
      let channel=group.x*32u+r;
      ${Array.from(
        { length: packedLoadWidth },
        (_, i) =>
          `a[r*${stride}u+c+${i}u]=0.0; if(token<M){a[r*${stride}u+c+${i}u]=x[token*K+base+c+${i}u];}`,
      ).join('\n')}
      if(channel<N){
        ${Array.from(
          { length: packedLoadWidth / 2 },
          (_, i) =>
            `let pair${i}=unpack2x16float(weights[(channel*K+base+c)/2u+${i}u]);
          b[r*${stride}u+c+${2 * i}u]=pair${i}.x; b[r*${stride}u+c+${2 * i + 1}u]=pair${i}.y;`,
        ).join('\n')}
      }else{
        ${Array.from({ length: packedLoadWidth }, (_, i) => `b[r*${stride}u+c+${i}u]=0.0;`).join(
          '\n',
        )}
      }
    }`;
  return `
const K:u32=${k}u;
const N:u32=${n}u;
const M:u32=${rows}u;
@group(0) @binding(0) var<storage,read> weights:array<${format === 'fp32' ? 'f32' : 'u32'}>;
@group(0) @binding(1) var<storage,read> x:array<f32>;
@group(0) @binding(2) var<storage,read_write> y:array<f32>;
${format === 'q8' || format === 'q4' || format === 'q8-row' ? '@group(0) @binding(3) var<storage,read> scales:array<f32>;' : ''}
${epilogue.declaration}
var<workgroup> a:array<f32,${32 * stride}>;
var<workgroup> b:array<f32,${32 * stride}>;
${packedLoadWidth === 1 ? `fn weight(i:u32)->f32{${decode}}` : ''}
@compute @workgroup_size(8,8)
fn main(@builtin(workgroup_id) group:vec3<u32>,
        @builtin(local_invocation_id) local:vec3<u32>,
        @builtin(local_invocation_index) lane:u32){
  var acc:array<f32,16>;
  for(var base=0u;base<K;base+=32u){
    ${tileLoad}
    workgroupBarrier();
    for(var inner=0u;inner<32u;inner++){
      for(var r=0u;r<4u;r++){
        let av=a[(local.y*4u+r)*${stride}u+inner];
        for(var c=0u;c<4u;c++){
          let bv=b[(local.x*4u+c)*${stride}u+inner];
          acc[r*4u+c]=fma(av,bv,acc[r*4u+c]);
        }
      }
    }
    workgroupBarrier();
  }
  for(var r=0u;r<4u;r++){
    let token=group.y*32u+local.y*4u+r;
    for(var c=0u;c<4u;c++){
      let channel=group.x*32u+local.x*4u+c;
      if(token<M && channel<N){y[token*N+channel]=${epilogue.expression(format === 'q8-row' ? 'acc[r*4u+c]*scales[channel]' : 'acc[r*4u+c]', 'channel')};}
    }
  }
}`;
}
