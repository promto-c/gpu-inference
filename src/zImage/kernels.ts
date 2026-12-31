import { tileFn, reduce } from '../diffusion/kernels';
import { zImageGeometry } from './geometry';
import type { ImageSize } from '../diffusion/geometry';

export const H = 3840,
  F = 10240,
  HEADS = 30;

// Adjacent complex pairs. Real image positions start after the caption;
// model image padding uses (0,0,0), only GPU excess is zeroed.
export function rotary(caption: number, padded: number, size?: ImageSize) {
  const g = zImageGeometry(size);
  const out = new Float32Array((g.paddedTokens + padded) * 128);
  for (let i = 0; i < g.modelTokens + caption; i++) {
    let offset = i * 128;
    const axis = (pos: number, pairs: number) => {
      for (let j = 0; j < pairs; j++) {
        const theta = pos * 256 ** (-j / pairs);
        out[offset++] = Math.cos(theta);
        out[offset++] = Math.sin(theta);
      }
    };
    const image = i < g.tokens,
      learnedPad = i >= g.tokens && i < g.modelTokens;
    axis(image ? caption + 1 : learnedPad ? 0 : i - g.modelTokens + 1, 16);
    axis(image ? Math.floor(i / g.columns) : 0, 24);
    axis(image ? i % g.columns : 0, 24);
  }
  return out;
}

function shader(types: string[], body: string, threads = 128, firstOutput = types.length - 1) {
  return `enable f16;
 ${tileFn}
 ${reduce(threads, 'sum')}
 ${types.map((type, i) => `@group(0) @binding(${i}) var<storage,${i >= firstOutput ? 'read_write' : 'read'}> v${i}:array<${type}>;`).join('\n')}
 @compute @workgroup_size(${threads})
 fn main(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_index) lane:u32){
 ${body}
 }`;
}

export function normalize(post: boolean, layer: number | undefined, ff: boolean, width = H) {
  const modulated = layer !== undefined;
  const inputs = modulated ? ['f32', 'f32', 'f32', 'u32'] : ['f32', 'f32'];
  const target = 'v' + inputs.length;
  // FF activations were divided by 256 before conversion to FP16. Match
  // that factor in the RMS epsilon before adding the FP32 residual.
  const eps = post && ff ? '1.52587890625e-10' : '1e-5';
  return shader(
    [...inputs, post ? 'f32' : 'f16'],
    `
 let r=g.x*${width}u;
 var s=0.0;
 for(var i=lane;i<${width}u;i+=128u){let a=v0[r+i];s+=a*a;}
 let z=inverseSqrt(sumAll(lane,s)/${width}.0+${eps});
 ${modulated ? `let b=((v3[0]*32u+${layer}u)*4u+${(ff ? 2 : 0) + (post ? 1 : 0)}u)*3840u;` : ''}
 for(var i=lane;i<${width}u;i+=128u){
   let val=v0[r+i]*z*v1[i]${modulated ? '*v2[b+i]' : ''};
   ${post ? `${target}[r+i]+=val;` : `${target}[tile(r+i,${width}u)]=f16(val);`}
 }`,
  );
}

export function qkv(rows: number) {
  return shader(
    ['f32', 'f32', 'f32', 'vec2f', 'vec2h', 'vec2h', 'vec2h'],
    `
 let row=g.x; let head=g.y;
 let idx=row*11520u+head*128u+lane*2u;
 let q=vec2f(v0[idx],v0[idx+1u]);let k=vec2f(v0[idx+3840u],v0[idx+3841u]);
 let value=vec2f(v0[idx+7680u],v0[idx+7681u]);
 let qi=inverseSqrt(sumAll(lane,dot(q,q))/128.0+1e-5);
 let ki=inverseSqrt(sumAll(lane,dot(k,k))/128.0+1e-5);
 let a=q*qi*vec2f(v1[2u*lane],v1[2u*lane+1u]);
 let b=k*ki*vec2f(v2[2u*lane],v2[2u*lane+1u]);
 let r=v3[row*64u+lane];
 let dst=tile((head*${rows}u+row)*128u+lane*2u,128u)/2u;
 v4[dst]=vec2h(a*r.x+vec2f(-a.y,a.x)*r.y);
 v5[dst]=vec2h(b*r.x+vec2f(-b.y,b.x)*r.y);
 v6[dst]=vec2h(value);
`,
    64,
    4,
  );
}

export function finalNorm() {
  return shader(
    ['f32', 'f32', 'u32', 'f16'],
    `
 let r=g.x*3840u;
 var s=0.0;
 for(var i=lane;i<3840u;i+=128u){s+=v0[r+i];}
 let mean=sumAll(lane,s)/3840.0;
 var sq=0.0;
 for(var i=lane;i<3840u;i+=128u){let t=v0[r+i]-mean;sq+=t*t;}
 let inv=inverseSqrt(sumAll(lane,sq)/3840.0+1e-6);
 for(var i=lane;i<3840u;i+=128u){v3[tile(r+i,3840u)]=f16((v0[r+i]-mean)*inv*v1[v2[0]*3840u+i]);}`,
  );
}

export const eulerUpdate = `
 let s=1.0-f32(x2[0])*0.125;let t=s-0.125;
 let dt=3.0*s/(1.0+2.0*s)-3.0*t/(1.0+2.0*t);
 x3[i]+=dt*(x0[i]+x1[i%64u]);`;
