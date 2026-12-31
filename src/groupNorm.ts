import type { ComputeContext } from './device';
import { prepareFixedOperation, type BoundOperation } from './fixedOperation';
import { erfApproxWgsl } from './activations';
import { distinctStorage, type StorageBinding } from './storageView';

export interface GroupNormShape {
  readonly height: number;
  readonly width: number;
  readonly channels: number;
  readonly groups: number;
  readonly epsilon: number;
}
export type GroupNormActivation = 'identity' | 'gelu-erf';
const TILE = 4096;

function geometry(shape: GroupNormShape) {
  const { height, width, channels, groups, epsilon } = shape;
  if (
    [height, width, channels, groups].some((v) => !Number.isSafeInteger(v) || v < 1) ||
    channels % groups ||
    !Number.isFinite(Math.fround(epsilon)) ||
    Math.fround(epsilon) <= 0
  )
    throw new Error('Invalid group normalization geometry.');
  const pixels = height * width,
    count = pixels * channels,
    groupSize = count / groups;
  if (!Number.isSafeInteger(count) || count > 0x3fffffff)
    throw new Error('Invalid group normalization size.');
  return { pixels, count, groupSize, tiles: Math.ceil(groupSize / TILE) };
}

/** Two small statistics buffers shared by serial operations of equal geometry.
 * Caller owns buffers, scale/bias and activations. No full-size normalized tensor. */
export function groupNormWorkspaceSizes(shape: GroupNormShape) {
  const { tiles } = geometry(shape);
  return { partial: shape.groups * tiles * 2 * 4, stats: shape.groups * 2 * 4 };
}

const reduce = `
for(var s=64u;s>0u;s/=2u){if(lane<s){sums[lane]+=sums[lane+s];}workgroupBarrier();}
`;
const read = (n: number, name: string) =>
  `@group(0) @binding(${n}) var<storage,read> ${name}:array<f32>;`;
const write = (n: number, name: string) =>
  `@group(0) @binding(${n}) var<storage,read_write> ${name}:array<f32>;`;

/** Parallel centered variance per chunk, then weighted combination via
 * total variance. All statistics and affine/activation arithmetic are FP32. */
export async function prepareGroupNorm(
  ctx: ComputeContext,
  shape: GroupNormShape,
  activation: GroupNormActivation = 'identity',
) {
  const { pixels, count, groupSize, tiles } = geometry(shape);
  const { groups, channels, epsilon } = shape;
  if (!['identity', 'gelu-erf'].includes(activation))
    throw new Error('Invalid group normalization activation.');
  const partial = await prepareFixedOperation(
    ctx,
    `
${read(0, 'x')} ${write(1, 'partial')}
var<workgroup> sums:array<f32,128>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) g:vec3<u32>,@builtin(local_invocation_index) lane:u32){
 let start=g.x*${TILE}u;let n=min(${TILE}u,${groupSize}u-start);
 let base=g.y*${groupSize}u+start;
 var sum=0.0;
 for(var i=lane;i<n;i+=128u){sum+=x[base+i];}
 sums[lane]=sum;workgroupBarrier();
 ${reduce}
 let mean=sums[0]/f32(n);workgroupBarrier();
 var variance=0.0;
 for(var i=lane;i<n;i+=128u){let d=x[base+i]-mean;variance=fma(d,d,variance);}
 sums[lane]=variance;workgroupBarrier();
 ${reduce}
 if(lane==0u){let dst=(g.y*${tiles}u+g.x)*2u;partial[dst]=mean;partial[dst+1u]=sums[0];}
}`,
    [count, groups * tiles * 2],
    [tiles, groups],
    512,
  );
  const combine = await prepareFixedOperation(
    ctx,
    `
${read(0, 'partial')} ${write(1, 'stats')}
var<workgroup> sums:array<f32,128>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) g:vec3<u32>,@builtin(local_invocation_index) lane:u32){
 let base=g.x*${tiles}u*2u;
 var sum=0.0;
 for(var i=lane;i<${tiles}u;i+=128u){
   let n=min(${TILE}u,${groupSize}u-i*${TILE}u);
   sum+=partial[base+2u*i]*f32(n);
 }
 sums[lane]=sum;workgroupBarrier();
 ${reduce}
 let mean=sums[0]/${groupSize}.0;workgroupBarrier();
 var m2=0.0;
 for(var i=lane;i<${tiles}u;i+=128u){
   let n=min(${TILE}u,${groupSize}u-i*${TILE}u);
   let d=partial[base+2u*i]-mean;
   m2+=partial[base+2u*i+1u]+d*d*f32(n);
 }
 sums[lane]=m2;workgroupBarrier();
 ${reduce}
 if(lane==0u){stats[2u*g.x]=mean;stats[2u*g.x+1u]=inverseSqrt(sums[0]/${groupSize}.0+${epsilon});}
}`,
    [groups * tiles * 2, groups * 2],
    [groups, 1],
    512,
  );
  const expr = activation === 'gelu-erf' ? '0.5*v*(1.0+erfApprox(v*0.7071067811865476))' : 'v';
  const apply = await prepareFixedOperation(
    ctx,
    `
${read(0, 'x')} ${read(1, 'stats')} ${read(2, 'scale')} ${read(3, 'bias')} ${write(4, 'y')}
${activation === 'gelu-erf' ? erfApproxWgsl : ''}
@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) id:vec3<u32>){
 let p=id.x;let c=id.y;if(p>=${pixels}u){return;}
 let g=c/${channels / groups}u;
 let i=c*${pixels}u+p;
 let v=(x[i]-stats[2u*g])*stats[2u*g+1u]*scale[c]+bias[c];
 y[i]=${expr};
}`,
    [count, groups * 2, channels, channels, count],
    [Math.ceil(pixels / 128), channels],
  );
  return (
    input: StorageBinding,
    scale: GPUBuffer,
    bias: GPUBuffer,
    output: StorageBinding,
    workspace: { partial: GPUBuffer; stats: GPUBuffer },
  ): BoundOperation => {
    if (!distinctStorage([input, scale, bias, output, workspace.partial, workspace.stats]))
      throw new Error('Group normalization buffer alias.');
    const a = partial([input, workspace.partial]),
      b = combine([workspace.partial, workspace.stats]),
      c = apply([input, workspace.stats, scale, bias, output]);
    return (pass) => {
      a(pass);
      b(pass);
      c(pass);
    };
  };
}
