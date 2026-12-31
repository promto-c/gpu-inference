import { SUBGROUP_MATRIX_FEATURE, supportsSubgroupMatrix, type MatrixInfo } from './subgroupMatrix';

export type MatrixKernelTier = 'subgroup-matrix' | 'portable-f16' | 'portable-f32';

/** Select a kernel tier from exposed features, not a vendor or assumed subgroup width.
 * Portable kernels use workgroup-local coordination and never require subgroup matrices.
 * The caller still owns model precision, device creation, and hardware policy.
 */
export function selectMatrixKernel(
  features: ReadonlySet<string>,
  info: MatrixInfo,
  allowMatrix = true,
): { tier: MatrixKernelTier; requiredFeatures: GPUFeatureName[] } {
  if (allowMatrix && supportsSubgroupMatrix(features, info)) {
    return {
      tier: 'subgroup-matrix',
      requiredFeatures: ['shader-f16', 'subgroups', SUBGROUP_MATRIX_FEATURE as GPUFeatureName],
    };
  }
  return features.has('shader-f16')
    ? { tier: 'portable-f16', requiredFeatures: ['shader-f16'] }
    : { tier: 'portable-f32', requiredFeatures: [] };
}

/** Register-tiled GEMM for input-major packed FP16 weights [K,N].
 * 32×32 output tile, 8×8 workgroup, sixteen FP32 accumulators per invocation.
 * Native half storage reduces the weight tile size; activation rounding is
 * an independent model policy. Packed-u32 decoding requires no FP16 feature.
 */
export function inputMajorFp16RegisterShader(options: {
  nativeHalf: boolean;
  halfActivations?: boolean;
}): string {
  const nativeHalf = options.nativeHalf;
  const halfActivations = nativeHalf && options.halfActivations === true;
  const aType = halfActivations ? 'f16' : 'f32';
  const bType = nativeHalf ? 'f16' : 'f32';
  const aZero = halfActivations ? '0.0h' : '0.0';
  const bZero = nativeHalf ? '0.0h' : '0.0';
  const activation = halfActivations ? 'f16(a[r*p.k+k])' : 'a[r*p.k+k]';
  const weight = nativeHalf
    ? 'let j=p.offset/2u+i;return f32(packed[j]);'
    : 'let j=p.offset/2u+i;return unpack2x16float(packed[j/2u])[j%2u];';
  const loadWeight = nativeHalf ? 'f16(weight(kb*p.n+c))' : 'weight(kb*p.n+c)';
  const product = nativeHalf ? 'f32(av)*f32(tb[j*32u+l.x+c*8u])' : 'av*tb[j*32u+l.x+c*8u]';
  return `${nativeHalf ? 'enable f16;' : ''}
// 32x32 output tile, 8x8 threads, 4x4 FP32 accumulators per thread.
struct Params { m:u32,n:u32,k:u32,offset:u32,block_size:u32 }
@group(0) @binding(0) var<storage,read> a:array<f32>;
@group(0) @binding(1) var<storage,read> packed:array<${nativeHalf ? 'f16' : 'u32'}>;
@group(0) @binding(2) var<storage,read_write> output:array<f32>;
@group(0) @binding(3) var<uniform> p:Params;
var<workgroup> ta:array<${aType},512>;
var<workgroup> tb:array<${bType},512>;
fn weight(i:u32)->f32{${weight}}
@compute @workgroup_size(8,8)
fn main(@builtin(workgroup_id) g:vec3<u32>,@builtin(local_invocation_id) l:vec3<u32>){
 let tid=l.y*8u+l.x;
 var sums:array<f32,16>;
 for(var base=0u;base<p.k;base+=16u){
  for(var i=tid;i<512u;i+=64u){
   let r=g.y*32u+i/16u;let k=base+i%16u;
   ta[i]=${aZero};if(r<p.m&&k<p.k){ta[i]=${activation};}
   let c=g.x*32u+i%32u;let kb=base+i/32u;
   tb[i]=${bZero};if(c<p.n&&kb<p.k){tb[i]=${loadWeight};}
  }
  workgroupBarrier();
  for(var j=0u;j<16u;j++){
   for(var r=0u;r<4u;r++){
    let av=ta[(l.y+r*8u)*16u+j];
    for(var c=0u;c<4u;c++){sums[r*4u+c]+=${product};}
   }
  }
  workgroupBarrier();
 }
 for(var r=0u;r<4u;r++){for(var c=0u;c<4u;c++){
  let y=g.y*32u+l.y+r*8u;let x=g.x*32u+l.x+c*8u;
  if(y<p.m&&x<p.n){output[y*p.n+x]=sums[r*4u+c];}
 }}
}`;
}
