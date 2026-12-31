const HEAD = 128;

const tileSize = 16;
const tileArea = tileSize ** 2;
const stripe = tileSize * HEAD;
const blocks = HEAD / tileSize;
const perLane = HEAD / 2;
function emitTiles(code: (i: number) => string) {
  return Array.from({ length: blocks }, (_, i) => code(i)).join('\n');
}

// One 32-lane subgroup handles 16 queries over a whole head. Stream
// HEAD keys per iteration, reusing 8 KiB of scratch for QKᵀ and P×V.
// Column-major stores assign lanes 0 and 16 to the same query row,
// each processing half the columns. Softmax runs in base 2.
export function streamingAttention(
  sequence: number,
  valid: number | 'buffer',
  outputWidth: number,
) {
  // Static masks benefit from constant indices for private scores and sums.
  // Keep the dynamic mask compact to limit compilation time on resizes.
  // Both forms preserve scalar reduction order within each 128-key stripe.
  function laneValues(body: string) {
    if (valid === 'buffer') return `for(var i=0u;i<${perLane}u;i++){${body}}`;
    return Array.from({ length: perLane }, (_, i) => `{let i=${i}u; ${body} }`).join('\n');
  }
  const keyCount = valid === 'buffer' ? 'keyCount[0]' : `${valid}u`;
  return `enable f16;
enable subgroups;
enable chromium_experimental_subgroup_matrix;
alias L=subgroup_matrix_left<f16,16,16>;
alias R=subgroup_matrix_right<f16,16,16>;
alias C=subgroup_matrix_result<f32,16,16>;
@group(0) @binding(0) var<storage,read> q:array<f16>;
@group(0) @binding(1) var<storage,read> k:array<f16>;
@group(0) @binding(2) var<storage,read> v:array<f16>;
@group(0) @binding(3) var<storage,read_write> out:array<f16>;
${valid === 'buffer' ? '@group(0) @binding(4) var<storage,read> keyCount:array<u32>;' : ''}
var<workgroup> scratch:array<f32,${stripe}>;
var<workgroup> prob:array<f16,${stripe}>;
@compute @workgroup_size(32)
fn main(@builtin(workgroup_id) g:vec3u,@builtin(subgroup_invocation_id) lane:u32){
 let head=g.y*${sequence * HEAD}u;
 let query=head+g.x*${stripe}u;
 var peak=-3.4e38;
 var denom=0.0;
 var sums:array<f32,${perLane}>;
 ${emitTiles((i) => `let q${i}=subgroupMatrixLoad<L,row_major>(&q,query+${i * tileArea}u,16u);`)}
 for(var base=head;base<head+${sequence * HEAD}u;base+=${HEAD * HEAD}u){
   ${emitTiles(
     (j) => `{
     var acc=C();
     ${emitTiles((i) => `acc=subgroupMatrixMultiplyAccumulate(q${i},subgroupMatrixLoad<R,col_major>(&k,base+${j * stripe + i * tileArea}u,16u),acc);`)}
     subgroupMatrixStore<col_major>(&scratch,${j * tileArea}u,acc,16u);
   }`,
   )}
   workgroupBarrier();
   var high=peak;
   var scores:array<f32,${perLane}>;
   ${laneValues(`
     var x=scratch[lane+32u*i]*${Math.LOG2E / Math.sqrt(HEAD)};
     ${valid === sequence ? '' : `if((base-head)/128u+(lane+32u*i)/16u>=${keyCount}){x=-3.4e38;}`}
     scores[i]=x;high=max(high,x);`)}
   high=max(high,subgroupShuffleXor(high,16u));
   // Rescale both accumulated quantities when a later block raises the peak.
   let factor=exp2(peak-high);
   peak=high;
   var sum=0.0;
   ${laneValues(`
     let w=exp2(scores[i]-peak);
     sum+=w;
     prob[lane+32u*i]=f16(w);`)}
   denom=denom*factor+(sum+subgroupShuffleXor(sum,16u));
   workgroupBarrier();
   ${emitTiles((i) => `let p${i}=subgroupMatrixLoad<L,col_major>(&prob,${i * tileArea}u,16u);`)}
   ${emitTiles(
     (j) => `{
     var acc=C();
     ${emitTiles((i) => `acc=subgroupMatrixMultiplyAccumulate(p${i},subgroupMatrixLoad<R,row_major>(&v,base+${i * stripe + j * tileArea}u,16u),acc);`)}
     subgroupMatrixStore<col_major>(&scratch,${j * tileArea}u,acc,16u);
   }`,
   )}
   workgroupBarrier();
   ${laneValues(`
     sums[i]=sums[i]*factor+scratch[lane+32u*i];`)}
   workgroupBarrier();
 }
 let start=g.x*${tileSize * outputWidth}u+g.y*${stripe}u;
 for(var i=0u;i<${perLane}u;i++){
   let c=2u*i+lane/16u;
   out[start+c/16u*256u+lane%16u*16u+c%16u]=f16(sums[i]/denom);
 }
}`;
}

/** One query per workgroup, online softmax across 128-key stripes. Uses only
 * FP16 storage and FP32 math, with the same tiled Q/K/V and half probabilities.
 * No subgroup width assumptions or quadratic score allocation. */
export function portableStreamingAttention(
  sequence: number,
  valid: number | 'buffer',
  outputWidth: number,
) {
  const keyCount = valid === 'buffer' ? 'keyCount[0]' : `${valid}u`;
  return `enable f16;
@group(0) @binding(0) var<storage,read> q:array<f16>;
@group(0) @binding(1) var<storage,read> k:array<f16>;
@group(0) @binding(2) var<storage,read> v:array<f16>;
@group(0) @binding(3) var<storage,read_write> out:array<f16>;
${valid === 'buffer' ? '@group(0) @binding(4) var<storage,read> keyCount:array<u32>;' : ''}
var<workgroup> query:array<f32,128>;
var<workgroup> scratch:array<f32,128>;
var<workgroup> prob:array<f16,128>;
fn tile(r:u32,c:u32,width:u32)->u32{return r/16u*16u*width+c/16u*256u+r%16u*16u+c%16u;}
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_index) lane:u32){
 let h=g.y*${sequence * HEAD}u;
 query[lane]=f32(q[h+tile(g.x,lane,128u)]);
 workgroupBarrier();
 var peak=-3.4e38;var denom=0.0;var sum=0.0;
 for(var base=0u;base<${sequence}u;base+=128u){
  let key=base+lane;var score=-3.4e38;
  if(key<${keyCount}){
   var acc=0.0;
   for(var c=0u;c<128u;c++){acc+=query[c]*f32(k[h+tile(key,c,128u)]);}
   score=acc*${Math.LOG2E / Math.sqrt(HEAD)};
  }
  scratch[lane]=score;
  workgroupBarrier();
  for(var d=64u;d>0u;d/=2u){if(lane<d){scratch[lane]=max(scratch[lane],scratch[lane+d]);}workgroupBarrier();}
  let high=max(peak,scratch[0]);let factor=exp2(peak-high);peak=high;
  workgroupBarrier();
  let w=exp2(score-peak);prob[lane]=f16(w);scratch[lane]=w;
  workgroupBarrier();
  for(var d=64u;d>0u;d/=2u){if(lane<d){scratch[lane]+=scratch[lane+d];}workgroupBarrier();}
  denom=denom*factor+scratch[0];
  var part=0.0;
  for(var i=0u;i<128u;i++){part+=f32(prob[i])*f32(v[h+tile(base+i,lane,128u)]);}
  sum=sum*factor+part;
  workgroupBarrier();
 }
 out[tile(g.x,g.y*128u+lane,${outputWidth}u)]=f16(sum/denom);
}`;
}
