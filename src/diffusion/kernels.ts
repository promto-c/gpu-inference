// Each little-endian word contains two BF16 values. Expand the selected half
// into the high bits of an FP32 value before converting to the compute type.
export function unpackBf16(index: string) {
  return `bitcast<f32>((x0[${index}/2u]<<((1u-${index}%2u)*16u))&0xffff0000u)`;
}

const matrixBindings = (halfOutput = false) => `
@group(0) @binding(0) var<storage,read> a:array<f16>;
@group(0) @binding(1) var<storage,read> b:array<f16>;
@group(0) @binding(2) var<storage,read_write> y:array<${halfOutput ? 'f16' : 'f32'}>;`;

// Store each 16 × 16 projection tile contiguously, with tiles in row-major order.
export function tileIndex(index: string, k: number, packed: boolean) {
  if (!packed) return index;
  return `tile(${index},${k}u)`;
}
export const tileFn = `
fn tile(index:u32,k:u32)->u32{
  let col=index%k; let row=index/k;
  return (row/16u)*16u*k+(col/16u)*256u+row%16u*16u+col%16u;
}`;

export function gemm(
  m: number,
  n: number,
  k: number,
  subgroup: boolean,
  packed = true,
  headsPerKv = 1,
  portablePacked = false,
) {
  if ([m, n, k].some((x) => !Number.isSafeInteger(x) || x <= 0 || x % 64))
    throw new Error('Unaligned GEMM');
  const indexing = `
 let ai=g.z*${m * k}u; let bi=(g.z/${headsPerKv}u)*${n * k}u; let yi=g.z*${m * n}u;`;
  if (!subgroup)
    return {
      x: n / 32,
      y: m / 32,
      code: `
enable f16;
${portablePacked ? tileFn : ''}
${matrixBindings()}
var<workgroup> ax:array<vec4f,128>;
var<workgroup> bx:array<vec4f,128>;
@compute @workgroup_size(8,8)
fn main(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_id) l:vec3u,@builtin(local_invocation_index) lane:u32){
 ${indexing}
 var sums:array<vec4f,4>;
 for(var p=0u;p<${k}u;p+=16u){
   for(var i=lane;i<128u;i+=64u){
     let r=i/4u;let t=p+i%4u*4u;
     let u=ai+${tileIndex(`(g.y*32u+r)*${k}u+t`, k, portablePacked)};
     let v=bi+${tileIndex(`(g.x*32u+r)*${k}u+t`, k, portablePacked)};
     ax[i]=vec4f(vec4h(a[u],a[u+1u],a[u+2u],a[u+3u]));
     bx[i]=vec4f(vec4h(b[v],b[v+1u],b[v+2u],b[v+3u]));
   }
   workgroupBarrier();
   for(var t=0u;t<4u;t++){
     let v=l.x*16u+t;
     for(var i=0u;i<4u;i++){
       let x=ax[l.y*16u+i*4u+t];
       sums[i]+=vec4f(dot(x,bx[v]),dot(x,bx[v+4u]),dot(x,bx[v+8u]),dot(x,bx[v+12u]));
     }
   }
   workgroupBarrier();
 }
 for(var i=0u;i<4u;i++){
   let dst=yi+(g.y*32u+l.y*4u+i)*${n}u+g.x*32u+l.x*4u;
   for(var j=0u;j<4u;j++){y[dst+j]=sums[i][j];}
 }
}`,
    };
  return subgroupProduct(m, n, k, packed, undefined, indexing);
}

type ProjectionOutput =
  | { kind: 'gate' | 'residual'; offset: number; half: boolean }
  | { kind: 'qkv'; half: true };

// Scatter a 16 × 64 slice of accumulators directly into the FP32 state.
function storeResidual(residual: number, width: number) {
  const stores: string[] = [];
  for (let i = 0; i < 4; i++) {
    for (let j = 0; j < 4; j++)
      stores.push(`subgroupMatrixStore<row_major>(&tmp,${j * 16}u,acc${i}${j},64u);`);
    stores.push(`workgroupBarrier();
        for(var i=lane;i<1024u;i+=32u){
          let dst=(r+${i * 16}u+i/64u)*${width}u+c+i%64u;
          y[dst]+=f32(tmp[i])*modulator[${residual}u+c+i%64u];
        }
        workgroupBarrier();`);
  }
  return stores.join('\n');
}

// Two pairs of column tiles hold gate and up values. Round only after
// SiLU and multiplication, and leave the attention prefix intact.
function storeGate(gateOffset: number, columns: number) {
  const stores: string[] = [];
  const width = columns / 2 + gateOffset;
  for (let j = 0; j < 2; j++) {
    for (let i = 0; i < 4; i++) {
      stores.push(`subgroupMatrixStore<row_major>(&tmp,${i * 256}u,acc${i}${j},16u);
          subgroupMatrixStore<row_major>(&tmp,${1024 + i * 256}u,acc${i}${j + 2},16u);`);
    }
    stores.push(`workgroupBarrier();
        for(var i=lane;i<1024u;i+=32u){
          let gate=f32(tmp[i]);
          let dst=(r+i/256u*16u)*${width}u+(c+${gateOffset + j * 16}u)*16u+i%256u;
          y[dst]=f16(gate/(1.0+exp(-gate))*f32(tmp[i+1024u]));
        }
        workgroupBarrier();`);
  }
  return stores.join('\n');
}

export function subgroupProduct(
  m: number,
  n: number,
  k: number,
  packed: boolean,
  output?: ProjectionOutput,
  indexing = 'let ai=0u;let bi=0u;let yi=0u;',
) {
  const gated = output?.kind === 'gate';
  const residual = output?.kind === 'residual';
  const accumulator = output?.half ? 'f16' : 'f32';
  const lines: string[] = [],
    loads: string[] = [],
    mac: string[] = [],
    stores: string[] = [];
  // One 32-lane subgroup accumulates a 64 × 64 output. Neighboring
  // workgroups reuse a column of B across the sequence of row tiles of A.
  // Attention heads use z for batching and keep their original row layouts.
  const tile = 4;
  // Split the longest packed columns into two row groups for cache locality.
  const packedRows = m > 4608 && m % 128 === 0 ? m / 2 : m;
  const group = packed ? packedRows / 64 : m % 512 === 0 ? 8 : 1;
  const stride = packed ? 16 : k,
    offset = packed ? 'p*16u' : 'p';
  for (let i = 0; i < tile; i++)
    loads.push(
      `let a${i}=subgroupMatrixLoad<L,row_major>(&a,ai+(r+${16 * i}u)*${k}u+${offset},${stride}u);`,
    );
  for (let j = 0; j < tile; j++) {
    const col = gated ? (j % 2) * 16 + (Math.floor(j / 2) * n) / 2 : 16 * j;
    loads.push(
      `let b${j}=subgroupMatrixLoad<R,col_major>(&b,bi+(c+${col}u)*${k}u+${offset},${stride}u);`,
    );
    for (let i = 0; i < tile; i++) {
      const acc = 'acc' + i + j;
      lines.push(`var ${acc}=C();`);
      mac.push(`${acc}=subgroupMatrixMultiplyAccumulate(a${i},b${j},${acc});`);
      if (!gated && !residual)
        stores.push(
          `subgroupMatrixStore<row_major>(&y,yi+(r+${16 * i}u)*${n}u+c+${16 * j}u,${acc},${n}u);`,
        );
    }
  }
  if (output?.kind === 'residual') stores.push(storeResidual(output.offset, n));
  if (output?.kind === 'gate') stores.push(storeGate(output.offset, n));
  // Each Klein block projection spans whole 64-column groups. Expose four
  // consecutive tile loads to the compiler while preserving the MAC order.
  const product = `${loads.join('\n')}\n ${mac.join('\n')}`;
  const loop = output?.half
    ? `for(var base=0u;base<${k}u;base+=64u){
        ${Array.from({ length: 4 }, (_, i) => `{ let p=base+${i * 16}u; ${product} }`).join('\n')}
      }`
    : `for(var p=0u;p<${k}u;p+=16u){
 ${product}
 }`;
  // The dispatch already carries the row count. Share the larger half
  // pipelines across text, image and joint streams and across resizes.
  const rowsPerGroup = output?.half ? `(grid.x/${n / 64}u)` : `${group}u`;
  return {
    x: (n / 64) * group,
    y: m / 64 / group,
    code: `
enable f16;
enable chromium_experimental_subgroup_matrix;
${matrixBindings(gated || output?.kind === 'qkv')}
${residual ? '@group(0) @binding(3) var<storage,read> modulator:array<f32>;' : ''}
${gated || residual ? `var<workgroup> tmp:array<${accumulator},${gated ? 2048 : 1024}>;` : ''}
alias L=subgroup_matrix_left<f16,16,16>;
alias R=subgroup_matrix_right<f16,16,16>;
alias C=subgroup_matrix_result<${accumulator},16,16>;
@compute @workgroup_size(32)
fn main(@builtin(workgroup_id) g:vec3u${output?.half ? ',@builtin(num_workgroups) grid:vec3u' : ''}${gated || residual ? ',@builtin(local_invocation_index) lane:u32' : ''}){
 ${indexing}
 let r=(g.x%${rowsPerGroup}+g.y*${rowsPerGroup})*64u; let c=(g.x/${rowsPerGroup})*${gated ? 32 : 64}u;
 ${lines.join('\n')}
 ${loop}
 ${stores.join('\n')}
}`,
  };
}

// All linear kernels stride so the largest weight also fits WebGPU's dispatch limit.
export function pointwise(types: string[], count: number, body: string) {
  return `enable f16;
${tileFn}
${types.map((type, i) => `@group(0) @binding(${i}) var<storage,${i === types.length - 1 ? 'read_write' : 'read'}> x${i}:array<${type}>;`).join('\n')}
@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) id:vec3u,@builtin(num_workgroups) g:vec3u){
 for(var i=id.x;i<${count}u;i+=g.x*128u){${body}}
}`;
}

export function reduce(size: number, op: 'sum' | 'max') {
  return `var<workgroup> scratch:array<f32,${size}>;
fn ${op}All(l:u32,value:f32)->f32{
 workgroupBarrier();
 scratch[l]=value;
 workgroupBarrier();
 for(var d=${size / 2}u;d>0u;d/=2u){
   if(l<d){scratch[l]=${op === 'max' ? 'max(scratch[l],scratch[l+d])' : 'scratch[l]+scratch[l+d]'};}
   workgroupBarrier();
 }
 return scratch[0];
}`;
}

export function attentionSoftmax(length: number, headSize: number, valid = length) {
  return `enable f16;
@group(0) @binding(0) var<storage,read> src:array<f32>;
@group(0) @binding(1) var<storage,read_write> dst:array<f16>;
${reduce(128, 'sum')}
${reduce(128, 'max').replaceAll('scratch', 'maxScratch')}
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_index) l:u32){
 let base=g.x*${length}u;
 var high=-3.4e38;
 for(var i=l;i<${valid}u;i+=128u){high=max(high,src[base+i]);}
 let peak=maxAll(l,high);
 var values:array<f32,${length / 128}>;
 var total=0.0;
 for(var i=l;i<${valid}u;i+=128u){
  let w=exp((src[base+i]-peak)*${1 / Math.sqrt(headSize)});
  values[i/128u]=w;total+=w;
 }
 let inv=1.0/sumAll(l,total);
 for(var i=l;i<${length}u;i+=128u){dst[base+i]=f16(values[i/128u]*inv);}
}`;
}
