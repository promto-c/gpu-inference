import type { Commands, KernelPlan } from './plan';
import { tileFn } from './kernels';

export type Q4GroupSize = 32 | 64 | 128;

function checkShape(n: number, k: number, group: Q4GroupSize) {
  if (
    ![32, 64, 128].includes(group) ||
    ![n, k].every((x) => Number.isSafeInteger(x) && x > 0) ||
    n % 64 ||
    k % group
  )
    throw new Error('Invalid Q4 projection shape');
}

// Each pair of lanes reads one 16-column row. Transpose groups of 16 rows
// once at upload so the subgroup reads contiguous words along the output axis.
export async function packQ4(
  plan: KernelPlan,
  n: number,
  k: number,
  group: Q4GroupSize,
  sources: GPUBuffer[],
) {
  checkShape(n, k, group);
  if (!plan.device.features.has('shader-f16')) throw new Error('Q4 tiles require FP16 shaders');
  const blocks = (n * k) / group;
  const sizes = [(n * k) / 2, blocks * 2, blocks / 2];
  if (sources.length !== 3 || sources.some((s, i) => s.size !== sizes[i]))
    throw new Error('Invalid Q4 projection buffers');
  const codes = plan.buffer((n * k) / 8);
  const scales = plan.buffer(blocks, 2);
  const zeros = plan.buffer(blocks / 8);
  const init: Commands = [];
  await plan.point(
    init,
    ['u32', 'u32'],
    (n * k) / 8,
    `
 let row=i/${k / 8}u;
 let word=i%${k / 8}u;
 x1[(row/16u)*${2 * k}u+word*16u+row%16u]=x0[i];`,
    [sources[0], codes],
  );
  await plan.point(
    init,
    ['f16', 'f16'],
    blocks,
    `
 let row=i/${k / group}u;
 let col=i%${k / group}u;
 x1[(row/16u)*${(16 * k) / group}u+col*16u+row%16u]=x0[i];`,
    [sources[1], scales],
  );
  await plan.point(
    init,
    ['u32', 'u32'],
    blocks / 8,
    `
 let row=i/2u/${k / group}u*16u+i%2u*8u;
 let col=i/2u%${k / group}u;
 var z=0u;
 for(var j=0u;j<8u;j++){
    let idx=(row+j)*${k / group}u+col;
    z|=((x0[idx/8u]>>((idx%8u)*4u))&15u)<<(4u*j);
 }
 x1[i]=z;`,
    [sources[2], zeros],
  );
  plan.submit(init);
  for (const b of sources) plan.release(b);
  return { codes, scales, zeros };
}

// A subgroup multiplies 64 x 64 output tiles. Each packed word yields four
// pairs of FP16 values. 0x6400 is 1024 in FP16, where the spacing is one.
// OR in each nibble and subtract the biased zero point to get the exact
// signed difference. One or two 16 × 64 tiles occupy workgroup memory.
export function fusedQ4(m: number, n: number, k: number, group: Q4GroupSize, subgroup = true) {
  return subgroup ? q4Projection(m, n, k, group, false) : portableQ4(m, n, k, group, false);
}

/** Z-Image gate/up pair: two Q4 projections sharing the FP16 input and
 * preserving FP32 accumulation. Apply SwiGLU and the existing /256 scale
 * before directly storing into the 16x16 tiled FP16 activation workspace.
 * Bindings 1–3 and 4–6 contain independent gate/up packed Q4 weights.
 * Binding 7 must not alias the input. */
export function fusedQ4Gate(m: number, n: number, k: number, group: Q4GroupSize, subgroup = true) {
  return subgroup ? q4Projection(m, n, k, group, true) : portableQ4(m, n, k, group, true);
}

function q4Projection(m: number, n: number, k: number, group: Q4GroupSize, gated: boolean) {
  checkShape(n, k, group);
  if (!Number.isSafeInteger(m) || m <= 0 || m % 64) throw new Error('Unaligned Q4 input');
  const rows = 4;
  const cols = 4;
  const repeat = (count: number, fn: (i: number) => string) =>
    Array.from({ length: count }, (_, i) => fn(i)).join('\n');
  const each = (fn: (i: number, j: number) => string) =>
    repeat(rows, (i) => repeat(cols, (j) => fn(i, j)));
  const block = rows * 16;
  const columns = gated ? 32 : cols * 16;
  // For short sequences, stage two adjacent 16-column tiles per barrier.
  const tiles = m < 2048 ? 2 : 1;
  const steps = (body: (offset: number) => string) =>
    repeat(tiles, (i) => `{let p=base+${i * 16}u; ${body(i * cols * 256)} }`);
  const unpack = (offset: number) => `
   ${repeat(
     cols,
     (j) => `{
     let bits=${gated && j >= 2 ? 'codesUp' : 'codes'}[(c+${(gated ? j % 2 : j) * 16}u)*${k / 8}u+p*2u+lane];
     let idx=(c+${(gated ? j % 2 : j) * 16}u)*${k / group}u+p/${group}u*16u+lane%16u;
     let z=(${gated && j >= 2 ? 'zerosUp' : 'zeros'}[idx/8u]>>((idx%8u)*4u))&15u;
     let param=vec2h(bitcast<vec2h>(0x6400u|z).x,${gated && j >= 2 ? 'scalesUp' : 'scales'}[idx]);
     let dst=${offset + j * 256}u+lane%16u+lane/16u*128u;
     ${repeat(
       4,
       (
         t,
       ) => `let v${t}=(bitcast<vec2h>(((bits>>${t * 4}u)&0x000f000fu)|0x64006400u)-vec2h(param.x))*param.y;
     tmp[dst+${t * 16}u]=v${t}.x;
     tmp[dst+${(t + 4) * 16}u]=v${t}.y;`,
     )}
   }`,
   )}
`;
  const loadInput = repeat(
    rows,
    (i) => `let a${i}=subgroupMatrixLoad<L,row_major>(&a,(r+${i * 16}u)*${k}u+p*16u,16u);`,
  );
  const loadWeight = (offset: number) =>
    repeat(
      cols,
      (j) => `let b${j}=subgroupMatrixLoad<R,row_major>(&tmp,${offset + j * 256}u,16u);`,
    );
  const multiply = each(
    (i, j) => `s${i}${j}=subgroupMatrixMultiplyAccumulate(a${i},b${j},s${i}${j});`,
  );
  // With one tile, overlap input loads with unpacking and release scratch
  // immediately after the weight load. Preserve the accumulation order in both loops.
  const product =
    tiles === 1
      ? `for(var p=0u;p<${k}u;p+=16u){
    ${unpack(0)}
    ${loadInput}
    workgroupBarrier();
    ${loadWeight(0)}
    workgroupBarrier();
    ${multiply}
  }`
      : `for(var base=0u;base<${k}u;base+=32u){
    ${steps(unpack)}
    workgroupBarrier();
    ${steps((offset) => `${loadInput} ${loadWeight(offset)} ${multiply}`)}
    workgroupBarrier();
  }`;
  const code = `enable f16;
enable chromium_experimental_subgroup_matrix;
alias L=subgroup_matrix_left<f16,16,16>;
alias R=subgroup_matrix_right<f16,16,16>;
alias C=subgroup_matrix_result<f32,16,16>;
@group(0) @binding(0) var<storage,read> a:array<f16>;
@group(0) @binding(1) var<storage,read> codes:array<u32>;
@group(0) @binding(2) var<storage,read> scales:array<f16>;
@group(0) @binding(3) var<storage,read> zeros:array<u32>;
${
  gated
    ? `@group(0) @binding(4) var<storage,read> codesUp:array<u32>;
@group(0) @binding(5) var<storage,read> scalesUp:array<f16>;
@group(0) @binding(6) var<storage,read> zerosUp:array<u32>;
@group(0) @binding(7) var<storage,read_write> out:array<f16>;
var<workgroup> accum:array<f32,2048>;`
    : '@group(0) @binding(4) var<storage,read_write> out:array<f32>;'
}
var<workgroup> tmp:array<f16,${tiles * cols * 256}>;
@compute @workgroup_size(32)
fn main(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_index) lane:u32){
 let r=g.x*${block}u;
 let c=g.y*${columns}u;
 ${each((i, j) => `var s${i}${j}=C();`)}
 ${product}
 ${
   gated
     ? repeat(
         2,
         (j) => `
  ${repeat(
    rows,
    (i) => `subgroupMatrixStore<row_major>(&accum,${i * 256}u,s${i}${j},16u);
  subgroupMatrixStore<row_major>(&accum,${1024 + i * 256}u,s${i}${j + 2},16u);`,
  )}
  workgroupBarrier();
  for(var i=lane;i<1024u;i+=32u){
   let t=accum[i];
   let dst=(r+i/256u*16u)*${n}u+(c+${j * 16}u)*16u+i%256u;
   out[dst]=f16(t/(1.0+exp(-t))*accum[i+1024u]/256.0);
  }
  workgroupBarrier();
 `,
       )
     : each(
         (i, j) =>
           `subgroupMatrixStore<row_major>(&out,(r+${i * 16}u)*${n}u+c+${j * 16}u,s${i}${j},${n}u);`,
       )
 }
}`;
  return { code, x: m / block, y: n / columns };
}

/** Portable register-tiled projection; borrows the very same packed Q4 buffers.
 * 32x32 output tiles, 64 threads, 16 FP32 accumulators per invocation.
 * Quantized weights are expanded to half only in workgroup memory.
 */
function portableQ4(m: number, n: number, k: number, group: Q4GroupSize, gated: boolean) {
  checkShape(n, k, group);
  if (!Number.isSafeInteger(m) || m <= 0 || m % 64) throw new Error('Unaligned Q4 input');
  const unpack = (suffix = '') => `
fn weight${suffix}(r:u32,col:u32)->f16{
 let idx=(r/16u)*${(16 * k) / group}u+col/${group}u*16u+r%16u;
 let code=(codes${suffix}[(r/16u)*${2 * k}u+col/8u*16u+r%16u]>>((col%8u)*4u))&15u;
 let z=(zeros${suffix}[idx/8u]>>((idx%8u)*4u))&15u;
 return f16(i32(code)-i32(z))*scales${suffix}[idx];
}`;
  return {
    x: m / 32,
    y: n / 32,
    code: `enable f16;
${tileFn}
@group(0) @binding(0) var<storage,read> a:array<f16>;
@group(0) @binding(1) var<storage,read> codes:array<u32>;
@group(0) @binding(2) var<storage,read> scales:array<f16>;
@group(0) @binding(3) var<storage,read> zeros:array<u32>;
${
  gated
    ? `@group(0) @binding(4) var<storage,read> codesUp:array<u32>;
@group(0) @binding(5) var<storage,read> scalesUp:array<f16>;
@group(0) @binding(6) var<storage,read> zerosUp:array<u32>;
@group(0) @binding(7) var<storage,read_write> out:array<f16>;
var<workgroup> wu:array<f16,512>;
${unpack('Up')}`
    : '@group(0) @binding(4) var<storage,read_write> out:array<f32>;'
}
${unpack()}
var<workgroup> ax:array<f16,512>;
var<workgroup> bx:array<f16,512>;
@compute @workgroup_size(8,8)
fn main(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_id) l:vec3u,@builtin(local_invocation_index) lane:u32){
 let row=g.x*32u; let col=g.y*32u;
 var sums:array<vec4f,4>;
 ${gated ? 'var up:array<vec4f,4>;' : ''}
 for(var p=0u;p<${k}u;p+=16u){
  for(var i=lane;i<512u;i+=64u){
   ax[i]=a[tile((row+i/16u)*${k}u+p+i%16u,${k}u)];
   bx[i]=weight(col+i%32u,p+i/32u);
   ${gated ? 'wu[i]=weightUp(col+i%32u,p+i/32u);' : ''}
  }
  workgroupBarrier();
  for(var j=0u;j<16u;j++){
   let t=j*32u+l.x*4u;
   let w=vec4f(f32(bx[t]),f32(bx[t+1u]),f32(bx[t+2u]),f32(bx[t+3u]));
   ${gated ? 'let u=vec4f(f32(wu[t]),f32(wu[t+1u]),f32(wu[t+2u]),f32(wu[t+3u]));' : ''}
   for(var r=0u;r<4u;r++){
    let v=f32(ax[(l.y*4u+r)*16u+j]);
    sums[r]+=v*w;
    ${gated ? 'up[r]+=v*u;' : ''}
   }
  }
  workgroupBarrier();
 }
 for(var r=0u;r<4u;r++){
  let dst=(row+l.y*4u+r)*${n}u+col+l.x*4u;
  for(var c=0u;c<4u;c++){
   ${gated ? `let t=sums[r][c];out[tile(dst+c,${n}u)]=f16(t/(1.0+exp(-t))*up[r][c]/256.0);` : 'out[dst+c]=sums[r][c];'}
  }
 }
}`,
  };
}
