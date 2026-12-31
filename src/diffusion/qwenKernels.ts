import { reduce, tileFn, tileIndex } from './kernels';
export const TEXT = 512;

// Qwen Q4 uses unsigned low-nibble-first data, with a separate
// packed zero point and half scale per 128 consecutive columns.
export function dequantQ4(k: number, packed: boolean) {
  return `
 let block=i/16u;
 let z=f16((x2[block/8u]>>((block%8u)*4u))&15u);
 let scale=x1[block];
 let bits=vec4u(x0[i]);
 let lo=(bits>>vec4u(0,4,8,12))&vec4u(15);
 let hi=(bits>>vec4u(16,20,24,28))&vec4u(15);
 let dst=${tileIndex('i*8u', k, packed)}/4u;
 x3[dst]=(vec4h(lo)-vec4h(z))*scale;
 x3[dst+1u]=(vec4h(hi)-vec4h(z))*scale;`;
}

export function rms(packed: boolean) {
  return `enable f16;
@group(0) @binding(0) var<storage,read> state:array<f16>;
@group(0) @binding(1) var<storage,read> scale:array<f16>;
@group(0) @binding(2) var<storage,read_write> norm:array<f16>;
${tileFn}
${reduce(128, 'sum')}
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_index) l:u32){
 let base=g.x*2560u;
 var ss=0.0;
 for(var c=l;c<2560u;c+=128u){
  let v=f32(state[base+c]);ss+=v*v;
 }
 let inv=inverseSqrt(sumAll(l,ss)/2560.0+1e-6);
 for(var c=l;c<2560u;c+=128u){
  norm[${tileIndex('base+c', 2560, packed)}]=f16(f32(state[base+c])*inv)*scale[c];
 }
}`;
}

// Qwen pairs the first and second half of each head for RoPE. Apply
// the split attention scale to both Q and K.
export function rotate(heads: 8 | 32, rows = TEXT) {
  return `enable f16;
@group(0) @binding(0) var<storage,read> src:array<f32>;
@group(0) @binding(1) var<storage,read> scale:array<f16>;
@group(0) @binding(2) var<storage,read> rope:array<vec2h>;
@group(0) @binding(3) var<storage,read_write> dst:array<f16>;
${reduce(64, 'sum')}
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_index) l:u32){
 let base=(g.x*${heads}u+g.y)*128u+l;
 let pair=vec2f(vec2h(vec2f(src[base],src[base+64u])));
 let inv=inverseSqrt(sumAll(l,dot(pair,pair))/128.0+1e-6);
 let v=vec2h(pair*inv)*vec2h(scale[l],scale[l+64u]);
 let rot=rope[g.x*64u+l];
 let res=(v*rot.x+vec2h(-v.y,v.x)*rot.y)*0.29736328125h;
 let i=(g.y*${rows}u+g.x)*128u+l;
 dst[i]=res.x;dst[i+64u]=res.y;
}`;
}

// Padded query rows still contribute to the Klein conditioning. Mask
// only the keys beyond the prompt and the causal diagonal.
export function causalSoftmax(keys: number, rows = TEXT) {
  const lanes = keys % 128 === 0 ? 128 : 64;
  const groups = keys / lanes;
  return `enable f16;
@group(0) @binding(0) var<storage,read> scores:array<f32>;
@group(0) @binding(1) var<storage,read> lengthTokens:array<u32>;
@group(0) @binding(2) var<storage,read_write> dst:array<f16>;
${reduce(lanes, 'max')}
${reduce(lanes, 'sum').replaceAll('scratch', 'sums')}
@compute @workgroup_size(${lanes})
fn main(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_index) l:u32){
 let limit=min(lengthTokens[0],g.x%${rows}u+1u);
 let base=g.x*${keys}u;
 var peak=-65504.0;
 var v:array<f32,${groups}>;
 for(var j=0u;j<${groups}u;j++){
   let c=l+j*${lanes}u;
   v[j]=select(-65504.0,f32(f16(scores[base+c])),c<limit);
   peak=max(peak,v[j]);
 }
 let high=maxAll(l,peak);
 var sum=0.0;
 for(var j=0u;j<${groups}u;j++){v[j]=exp(v[j]-high);sum+=v[j];}
 let inv=1.0/sumAll(l,sum);
 for(var j=0u;j<${groups}u;j++){dst[base+l+j*${lanes}u]=f16(v[j]*inv);}
}`;
}
