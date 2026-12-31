import { H, HEAD, SEQ, TEXT } from './checkpoint';

import { reduce, subgroupProduct, tileFn, tileIndex } from '../diffusion/kernels';
export function halfQkvProjection(rows: number) {
  return subgroupProduct(rows, 3 * H, H, true, { kind: 'qkv', half: true });
}

export function gatedProjection(rows: number, single: boolean, half = false) {
  return subgroupProduct(rows, 6 * H, H, true, { kind: 'gate', offset: single ? H : 0, half });
}

export function residualProjection(rows: number, k: number, second: boolean, half = false) {
  return subgroupProduct(rows, H, k, true, {
    kind: 'residual',
    offset: (second ? 5 : 2) * H,
    half,
  });
}

export function modulate(second: boolean, packed: boolean) {
  return `enable f16;
@group(0) @binding(0) var<storage,read> state:array<f32>;
@group(0) @binding(1) var<storage,read> modulator:array<f32>;
@group(0) @binding(2) var<storage,read_write> dst:array<f16>;

${tileFn}
${reduce(128, 'sum')}
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_index) l:u32){
 let base=g.x*${H}u;
 var s=0.0;
 for(var c=l;c<${H}u;c+=128u){s+=state[base+c];}
 let mean=sumAll(l,s)/${H}.0;
 var ss=0.0;
 for(var c=l;c<${H}u;c+=128u){let v=state[base+c]-mean;ss+=v*v;}
 let inv=inverseSqrt(sumAll(l,ss)/${H}.0+1e-6);
 for(var c=l;c<${H}u;c+=128u){
   let m=${second ? 3 * H : 0}u+c;
   dst[${tileIndex('base+c', H, packed)}]=f16((state[base+c]-mean)*inv*(1.0+modulator[m+${H}u])+modulator[m]);
 }
}`;
}

// Q and K use per-head RMSNorm and four-axis RoPE. Streaming attention
// consumes tiled Q, K and V. The separate P @ V kernel needs a transposed V.
export function prepareAttention(
  stream: 'txt' | 'img' | 'single',
  streaming: boolean,
  halfInput = false,
  sequence = SEQ,
) {
  return `enable f16;
@group(0) @binding(0) var<storage,read> src:array<${halfInput ? 'f16' : 'f32'}>;
@group(0) @binding(1) var<storage,read> qs:array<f16>;
@group(0) @binding(2) var<storage,read> ks:array<f16>;
@group(0) @binding(3) var<storage,read> rope:array<vec2f>;
@group(0) @binding(4) var<storage,read_write> q:array<vec2h>;
@group(0) @binding(5) var<storage,read_write> k:array<vec2h>;
@group(0) @binding(6) var<storage,read_write> v:array<f16>;
${tileFn}
${reduce(64, 'sum')}
fn norm(pos:u32,l:u32,rot:vec2f,scale:vec2f)->vec2h{
 let pair=vec2f(f32(src[pos]),f32(src[pos+1u]));
 let unit=pair*inverseSqrt(sumAll(l,dot(pair,pair))/128.0+1.1920929e-7)*scale;
 return vec2h(unit*rot.x+vec2f(-unit.y,unit.x)*rot.y);
}
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_index) l:u32){
 let t=g.x+${stream === 'img' ? TEXT : 0}u;
 let h=g.y; let c=l*2u;
 let base=g.x*${3 * H}u+h*128u+c;
 let rot=rope[t*64u+l];
 let dst=(${tileIndex(`(h*${sequence}u+t)*128u+c`, HEAD, streaming)})/2u;
 q[dst]=norm(base,l,rot,vec2f(vec2h(qs[c],qs[c+1u])));
 k[dst]=norm(base+${H}u,l,rot,vec2f(vec2h(ks[c],ks[c+1u])));
 ${streaming ? `let j=dst*2u;` : `let j=(h*128u+c)*${sequence}u+t;`}
 v[j]=f16(src[base+${2 * H}u]);
 v[j+${streaming ? 1 : sequence}u]=f16(src[base+${2 * H + 1}u]);
}`;
}
