import { ComputeContext } from './device';

import { positive, prepareFixedOperation } from './fixedOperation';

const read = (binding: number, name: string) =>
  `@group(0) @binding(${binding}) var<storage,read> ${name}:array<f32>;`;
const write = (binding: number, name: string) =>
  `@group(0) @binding(${binding}) var<storage,read_write> ${name}:array<f32>;`;

/** FP32 reduction including the square. Shared weights across all rows. */
export async function prepareRmsNorm(
  ctx: ComputeContext,
  rows: number,
  width: number,
  epsilon: number,
) {
  positive(rows, width);
  if (!Number.isFinite(Math.fround(epsilon)) || epsilon <= 0 || Math.fround(epsilon) <= 0)
    throw new Error('Invalid RMSNorm epsilon.');
  return prepareFixedOperation(
    ctx,
    `
${read(0, 'x')} ${read(1, 'weights')} ${write(2, 'y')}
var<workgroup> sums:array<f32,128>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) g:vec3<u32>,@builtin(local_invocation_index) lane:u32){
  let base=g.x*${width}u;
  var sum=0.0;
  for(var i=lane;i<${width}u;i+=128u){let v=x[base+i];sum+=v*v;}
  sums[lane]=sum;
  workgroupBarrier();
  for(var s=64u;s>0u;s/=2u){if(lane<s){sums[lane]+=sums[lane+s];}workgroupBarrier();}
  let inv=inverseSqrt(sums[0]/${width}.0+${epsilon});
  for(var i=lane;i<${width}u;i+=128u){y[base+i]=x[base+i]*inv*weights[i];}
}`,
    [rows * width, width, rows * width],
    [rows, 1],
    512,
  );
}

/** Rotate-half convention, with caller-provided multimodal cos/sin [token,dim].
 * Input/output are token-major [token,head,dim]. */
export async function prepareRope(ctx: ComputeContext, rows: number, heads: number, dim: number) {
  positive(rows, heads, dim);
  if (dim % 2) throw new Error('RoPE head dimension must be even.');
  const count = rows * heads * dim;
  return prepareFixedOperation(
    ctx,
    `
${read(0, 'x')} ${read(1, 'cosines')} ${read(2, 'sines')} ${write(3, 'y')}
@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) id:vec3<u32>){
  let i=id.x;if(i>=${count}u){return;}
  let d=i%${dim}u;let token=i/(${heads}u*${dim}u);
  var rotated:f32;
  if(d<${dim / 2}u){rotated=-x[i+${dim / 2}u];}else{rotated=x[i-${dim / 2}u];}
  let p=token*${dim}u+d;
  y[i]=x[i]*cosines[p]+rotated*sines[p];
}`,
    [count, rows * dim, rows * dim, count],
    [Math.ceil(count / 128), 1],
  );
}

export async function prepareSwiGlu(ctx: ComputeContext, count: number) {
  positive(count);
  return prepareFixedOperation(
    ctx,
    `
${read(0, 'gate')} ${read(1, 'up')} ${write(2, 'y')}
@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) id:vec3<u32>){
  let i=id.x;if(i>=${count}u){return;}
  let g=gate[i];
  y[i]=(g/(1.0+exp(-g)))*up[i];
}`,
    [count, count, count],
    [Math.ceil(count / 128), 1],
  );
}

export async function prepareAdd(ctx: ComputeContext, count: number) {
  positive(count);
  return prepareFixedOperation(
    ctx,
    `
${read(0, 'a')} ${read(1, 'b')} ${write(2, 'y')}
@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) id:vec3<u32>){
  let i=id.x;if(i<${count}u){y[i]=a[i]+b[i];}
}`,
    [count, count, count],
    [Math.ceil(count / 128), 1],
  );
}

export interface CausalAttentionShape {
  readonly rows: number;
  readonly past: number;
  readonly capacity: number;
  readonly heads: number;
  readonly kvHeads: number;
  readonly dim: number;
}

function attentionShape(shape: CausalAttentionShape) {
  const { rows, past, capacity, heads, kvHeads, dim } = shape;
  positive(rows, capacity, heads, kvHeads, dim);
  if (!Number.isSafeInteger(past) || past < 0 || past + rows > capacity || heads % kvHeads)
    throw new Error('Invalid causal cache range or head grouping.');
  return { rows, past, capacity, heads, kvHeads, dim, kvWidth: kvHeads * dim };
}

/** Append only the current token block, in-place into caller-owned KV buffers.
 * Caller controls logical length and submission ordering; no hidden cache state. */
export async function prepareKvAppend(ctx: ComputeContext, shape: CausalAttentionShape) {
  const { rows, past, capacity, kvWidth } = attentionShape(shape);
  const count = rows * kvWidth;
  return prepareFixedOperation(
    ctx,
    `
${read(0, 'key')} ${read(1, 'value')} ${write(2, 'keys')} ${write(3, 'values')}
@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) id:vec3<u32>){
  let i=id.x;if(i<${count}u){let dst=${past * kvWidth}u+i;keys[dst]=key[i];values[dst]=value[i];}
}`,
    [count, count, capacity * kvWidth, capacity * kvWidth],
    [Math.ceil(count / 128), 1],
  );
}

/** Tiled causal prefill. Stable online FP32 softmax; no persistent scratch.
 * Use the existing token-major cache and mask each query independently. */
async function prepareTiledCausalPrefill(ctx: ComputeContext, shape: CausalAttentionShape) {
  const { rows, past, capacity, heads, kvHeads, dim, kvWidth } = attentionShape(shape);
  const queries = 16,
    tileSize = 8,
    lanes = 8,
    stride = dim + 1;
  const shared = (queries * dim + tileSize * stride + queries * (tileSize + 3)) * 4;
  return prepareFixedOperation(
    ctx,
    `
@group(0) @binding(0) var<storage,read> q:array<f32>;
@group(0) @binding(1) var<storage,read> keys:array<f32>;
@group(0) @binding(2) var<storage,read> values:array<f32>;
@group(0) @binding(3) var<storage,read_write> y:array<f32>;
var<workgroup> query:array<f32,${queries * dim}>;
var<workgroup> tile:array<f32,${tileSize * stride}>;
var<workgroup> scores:array<f32,${queries * tileSize}>;
var<workgroup> tops:array<f32,${queries}>;
var<workgroup> sums:array<f32,${queries}>;
var<workgroup> factors:array<f32,${queries}>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) g:vec3<u32>,@builtin(local_invocation_index) lane:u32){
  let r=lane/${lanes}u;let c=lane%${lanes}u;
  let token=g.x*${queries}u+r;let head=g.y;let kv=head/${heads / kvHeads}u;
  let stop=${past}u+min(token+1u,${rows}u);
  let groupStop=${past}u+min((g.x+1u)*${queries}u,${rows}u);
  for(var i=lane;i<${queries * dim}u;i+=128u){
    let t=g.x*${queries}u+i/${dim}u;
    query[i]=0.0;
    if(t<${rows}u){query[i]=q[(t*${heads}u+head)*${dim}u+i%${dim}u];}
  }
  if(c==0u){tops[r]=-3.402823e38;sums[r]=0.0;}
  var accum:array<f32,${dim / lanes}>;
  workgroupBarrier();
  for(var start=0u;start<groupStop;start+=${tileSize}u){
    for(var i=lane;i<${tileSize * dim}u;i+=128u){
      let t=start+i/${dim}u;
      let dst=i/${dim}u*${stride}u+i%${dim}u;
      tile[dst]=0.0;
      if(t<groupStop){tile[dst]=keys[t*${kvWidth}u+kv*${dim}u+i%${dim}u];}
    }
    workgroupBarrier();
    for(var j=c;j<${tileSize}u;j+=${lanes}u){
      var dot=0.0;
      for(var d=0u;d<${dim}u;d++){dot=fma(query[r*${dim}u+d],tile[j*${stride}u+d],dot);}
      scores[r*${tileSize}u+j]=select(-3.402823e38,dot*inverseSqrt(${dim}.0),start+j<stop);
    }
    workgroupBarrier();
    if(c==0u){
      var top=tops[r];
      for(var j=0u;j<${tileSize}u;j++){top=max(top,scores[r*${tileSize}u+j]);}
      let factor=exp(tops[r]-top);var total=sums[r]*factor;
      for(var j=0u;j<${tileSize}u;j++){
        let p=select(0.0,exp(scores[r*${tileSize}u+j]-top),start+j<stop);
        scores[r*${tileSize}u+j]=p;total+=p;
      }
      tops[r]=top;sums[r]=total;factors[r]=factor;
    }
    for(var i=lane;i<${tileSize * dim}u;i+=128u){
      let t=start+i/${dim}u;let dst=i/${dim}u*${stride}u+i%${dim}u;
      tile[dst]=0.0;
      if(t<groupStop){tile[dst]=values[t*${kvWidth}u+kv*${dim}u+i%${dim}u];}
    }
    workgroupBarrier();
    for(var d=0u;d<${dim / lanes}u;d++){
      var acc=accum[d]*factors[r];
      for(var j=0u;j<${tileSize}u;j++){acc=fma(scores[r*${tileSize}u+j],tile[j*${stride}u+c+d*${lanes}u],acc);}
      accum[d]=acc;
    }
    workgroupBarrier();
  }
  if(token<${rows}u){
    for(var d=0u;d<${dim / lanes}u;d++){y[(token*${heads}u+head)*${dim}u+c+d*${lanes}u]=accum[d]/sums[r];}
  }
}`,
    [rows * heads * dim, capacity * kvWidth, capacity * kvWidth, rows * heads * dim],
    [Math.ceil(rows / queries), heads],
    shared,
  );
}

/** Correctness-first causal grouped-query attention. No global score matrix.
 * A workgroup owns one token/head and uses shared logits, stable FP32 softmax.
 * Only the committed cache prefix plus the current causal token is read. */
export async function prepareCausalAttention(ctx: ComputeContext, shape: CausalAttentionShape) {
  const { rows, past, capacity, heads, kvHeads, dim, kvWidth } = attentionShape(shape);
  const count = rows * heads * dim;
  // Only initial prefill benefits from the tiled schedule. Preserve the
  // existing exact reduction for decode and incremental append.
  const tiledBytes = (16 * dim + 8 * (dim + 1) + 16 * 11) * 4;
  if (
    past === 0 &&
    rows >= 256 &&
    dim === 128 &&
    heads === 16 &&
    kvHeads === 8 &&
    tiledBytes <= ctx.device.limits.maxComputeWorkgroupStorageSize
  )
    return prepareTiledCausalPrefill(ctx, shape);
  // Avoid allocating scratch for unused future cache slots.
  const length = past + rows;
  return prepareFixedOperation(
    ctx,
    `
${read(0, 'q')} ${read(1, 'keys')} ${read(2, 'values')} ${write(3, 'y')}
var<workgroup> logits:array<f32,${length}>;
var<workgroup> partial:array<f32,128>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) g:vec3<u32>,@builtin(local_invocation_index) lane:u32){
  let token=g.x;let head=g.y;
  let kv=head/${heads / kvHeads}u;
  let stop=${past}u+token+1u;
  let qb=(token*${heads}u+head)*${dim}u;
  var maximum=-3.402823e38;
  for(var t=lane;t<stop;t+=128u){
    let kb=t*${kvWidth}u+kv*${dim}u;
    var score=0.0;
    for(var d=0u;d<${dim}u;d++){score=fma(q[qb+d],keys[kb+d],score);}
    score*=inverseSqrt(${dim}.0);
    logits[t]=score;maximum=max(maximum,score);
  }
  partial[lane]=maximum;
  workgroupBarrier();
  for(var s=64u;s>0u;s/=2u){if(lane<s){partial[lane]=max(partial[lane],partial[lane+s]);}workgroupBarrier();}
  let top=partial[0];
  workgroupBarrier();
  var sum=0.0;
  for(var t=lane;t<stop;t+=128u){let p=exp(logits[t]-top);logits[t]=p;sum+=p;}
  partial[lane]=sum;
  workgroupBarrier();
  for(var s=64u;s>0u;s/=2u){if(lane<s){partial[lane]+=partial[lane+s];}workgroupBarrier();}
  let inv=1.0/partial[0];
  for(var d=lane;d<${dim}u;d+=128u){
    var v=0.0;
    for(var t=0u;t<stop;t++){v=fma(logits[t]*inv,values[t*${kvWidth}u+kv*${dim}u+d],v);}
    y[qb+d]=v;
  }
}`,
    [count, capacity * kvWidth, capacity * kvWidth, count],
    [rows, heads],
    (length + 128) * 4,
  );
}

/** Centered FP32 LayerNorm, with independent learned scale and bias. */
export async function prepareLayerNorm(
  ctx: ComputeContext,
  rows: number,
  width: number,
  epsilon: number,
) {
  positive(rows, width);
  if (!Number.isFinite(Math.fround(epsilon)) || Math.fround(epsilon) <= 0)
    throw new Error('Invalid LayerNorm epsilon.');
  return prepareFixedOperation(
    ctx,
    `
${read(0, 'x')} ${read(1, 'scale')} ${read(2, 'bias')} ${write(3, 'y')}
var<workgroup> partial:array<f32,128>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) g:vec3<u32>,@builtin(local_invocation_index) lane:u32){
  let base=g.x*${width}u;
  var sum=0.0;
  for(var i=lane;i<${width}u;i+=128u){sum+=x[base+i];}
  partial[lane]=sum;workgroupBarrier();
  for(var s=64u;s>0u;s/=2u){if(lane<s){partial[lane]+=partial[lane+s];}workgroupBarrier();}
  let mean=partial[0]/${width}.0;workgroupBarrier();
  var variance=0.0;
  for(var i=lane;i<${width}u;i+=128u){let v=x[base+i]-mean;variance+=v*v;}
  partial[lane]=variance;workgroupBarrier();
  for(var s=64u;s>0u;s/=2u){if(lane<s){partial[lane]+=partial[lane+s];}workgroupBarrier();}
  let inv=inverseSqrt(partial[0]/${width}.0+${epsilon});
  for(var i=lane;i<${width}u;i+=128u){y[base+i]=(x[base+i]-mean)*inv*scale[i]+bias[i];}
}`,
    [rows * width, width, width, rows * width],
    [rows, 1],
    512,
  );
}

export interface VisionAttentionShape {
  readonly rows: number;
  readonly heads: number;
  readonly dim: number;
}

/** Split token-major packed QKV, apply rotary positions to Q/K and write
 * head-major [head,token,dim] tensors for tiled vision attention. */
export async function prepareVisionQkv(ctx: ComputeContext, shape: VisionAttentionShape) {
  const { rows, heads, dim } = shape;
  positive(rows, heads, dim);
  if (dim % 2) throw new Error('Vision head dimension must be even.');
  const count = rows * heads * dim;
  return prepareFixedOperation(
    ctx,
    `
${read(0, 'qkv')} ${read(1, 'cosines')} ${read(2, 'sines')}
${write(3, 'q')} ${write(4, 'k')} ${write(5, 'v')}
@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) id:vec3<u32>){
  let i=id.x;if(i>=${count}u){return;}
  let d=i%${dim}u;let t=i/(${heads * dim}u);let h=(i/${dim}u)%${heads}u;
  let b=t*${3 * heads * dim}u+h*${dim}u;
  let other=(d+${dim / 2}u)%${dim}u;
  let sign=select(1.0,-1.0,d<${dim / 2}u);
  let p=t*${dim}u+d;let dst=(h*${rows}u+t)*${dim}u+d;
  q[dst]=qkv[b+d]*cosines[p]+sign*qkv[b+other]*sines[p];
  k[dst]=qkv[b+${heads * dim}u+d]*cosines[p]+sign*qkv[b+${heads * dim}u+other]*sines[p];
  v[dst]=qkv[b+${2 * heads * dim}u+d];
}`,
    [3 * count, rows * dim, rows * dim, count, count, count],
    [Math.ceil(count / 128), 1],
  );
}

/** Noncausal scaled dot-product attention with online stable softmax.
 * Eight or sixteen queries share a 32-key tile. No quadratic global score allocation.
 * Head-major Q/K/V, token-major output. */
export async function prepareVisionAttention(
  ctx: ComputeContext,
  shape: VisionAttentionShape,
  layout: 'compact' | 'padded' = 'compact',
) {
  const { rows, heads, dim } = shape;
  positive(rows, heads, dim);
  if (dim % 16 || dim > 128) throw new Error('Unsupported vision attention head dimension.');
  const count = rows * heads * dim;
  if (layout !== 'compact' && layout !== 'padded')
    throw new Error('Invalid vision attention layout.');
  const stride = dim + (layout === 'padded' ? 1 : 0);
  // The wider schedule is qualified for 64-wide padded heads and medium/large
  // sequences. Fall back on devices with a smaller shared-memory budget.
  const wideBytes = (16 * dim + 32 * stride + 16 * 35) * 4;
  const queryRows =
    layout === 'padded' &&
    dim === 64 &&
    rows >= 256 &&
    wideBytes <= ctx.device.limits.maxComputeWorkgroupStorageSize
      ? 16
      : 8;
  const lanes = 128 / queryRows;
  const dots =
    queryRows === 16
      ? `var dot0=0.0;var dot1=0.0;var dot2=0.0;var dot3=0.0;
      for(var d=0u;d<${dim}u;d++){
        let query=queries[r*${dim}u+d];
        dot0=fma(query,tile[c*${stride}u+d],dot0);
        dot1=fma(query,tile[(c+8u)*${stride}u+d],dot1);
        dot2=fma(query,tile[(c+16u)*${stride}u+d],dot2);
        dot3=fma(query,tile[(c+24u)*${stride}u+d],dot3);
      }
      ${Array.from({ length: 4 }, (_, i) => `scores[r*32u+c+${i * 8}u]=select(-3.402823e38,dot${i}*inverseSqrt(${dim}.0),start+c+${i * 8}u<${rows}u);`).join('\n')}`
      : `for(var pair=0u;pair<2u;pair++){
      let j=c+pair*16u;
      var dot=0.0;
      for(var d=0u;d<${dim}u;d++){dot=fma(queries[r*${dim}u+d],tile[j*${stride}u+d],dot);}
      scores[r*32u+j]=select(-3.402823e38,dot*inverseSqrt(${dim}.0),start+j<${rows}u);
    }`;
  return prepareFixedOperation(
    ctx,
    `
${read(0, 'q')} ${read(1, 'k')} ${read(2, 'v')} ${write(3, 'y')}
var<workgroup> queries:array<f32,${queryRows * dim}>;
var<workgroup> tile:array<f32,${32 * stride}>;
var<workgroup> scores:array<f32,${queryRows * 32}>;
var<workgroup> tops:array<f32,${queryRows}>;
var<workgroup> sums:array<f32,${queryRows}>;
var<workgroup> factors:array<f32,${queryRows}>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) g:vec3<u32>,@builtin(local_invocation_index) lane:u32){
  let r=lane/${lanes}u;let c=lane%${lanes}u;let token=g.x*${queryRows}u+r;
  let head=g.y;let base=head*${rows * dim}u;
  for(var i=lane;i<${queryRows * dim}u;i+=128u){
    let t=g.x*${queryRows}u+i/${dim}u;
    queries[i]=0.0;
    if(t<${rows}u){queries[i]=q[base+t*${dim}u+i%${dim}u];}
  }
  if(c==0u){tops[r]=-3.402823e38;sums[r]=0.0;}
  var accum:array<f32,${dim / lanes}>;
  workgroupBarrier();
  for(var start=0u;start<${rows}u;start+=32u){
    for(var i=lane;i<${32 * dim}u;i+=128u){
      let t=start+i/${dim}u;
      tile[${layout === 'padded' ? `i/${dim}u*${stride}u+i%${dim}u` : 'i'}]=0.0;
      if(t<${rows}u){tile[${layout === 'padded' ? `i/${dim}u*${stride}u+i%${dim}u` : 'i'}]=k[base+t*${dim}u+i%${dim}u];}
    }
    workgroupBarrier();
    ${dots}
    workgroupBarrier();
    if(c==0u){
      var top=tops[r];
      for(var j=0u;j<32u;j++){top=max(top,scores[r*32u+j]);}
      let factor=exp(tops[r]-top);
      var total=sums[r]*factor;
      for(var j=0u;j<32u;j++){
        let p=select(0.0,exp(scores[r*32u+j]-top),start+j<${rows}u);
        scores[r*32u+j]=p;total+=p;
      }
      tops[r]=top;sums[r]=total;factors[r]=factor;
    }
    for(var i=lane;i<${32 * dim}u;i+=128u){
      let t=start+i/${dim}u;
      tile[${layout === 'padded' ? `i/${dim}u*${stride}u+i%${dim}u` : 'i'}]=0.0;
      if(t<${rows}u){tile[${layout === 'padded' ? `i/${dim}u*${stride}u+i%${dim}u` : 'i'}]=v[base+t*${dim}u+i%${dim}u];}
    }
    workgroupBarrier();
    for(var d=0u;d<${dim / lanes}u;d++){
      var value=accum[d]*factors[r];
      for(var j=0u;j<32u;j++){value=fma(scores[r*32u+j],tile[j*${stride}u+c+d*${lanes}u],value);}
      accum[d]=value;
    }
    workgroupBarrier();
  }
  if(token<${rows}u){
    for(var d=0u;d<${dim / lanes}u;d++){
      y[(token*${heads}u+head)*${dim}u+c+d*${lanes}u]=accum[d]/sums[r];
    }
  }
}`,
    [count, count, count, count],
    [Math.ceil(rows / queryRows), heads],
    (queryRows * dim + 32 * stride + queryRows * 35) * 4,
  );
}

/** Convert merge-window token order [H/2,W/2,2,2,C] into NCHW. */
export async function prepareVisionFeatureMap(
  ctx: ComputeContext,
  height: number,
  width: number,
  channels: number,
) {
  positive(height, width, channels);
  if (height % 2 || width % 2) throw new Error('Vision feature grid must be even.');
  const count = height * width * channels;
  return prepareFixedOperation(
    ctx,
    `
${read(0, 'x')} ${write(1, 'y')}
@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) id:vec3<u32>){
  let i=id.x;if(i>=${count}u){return;}
  let c=i%${channels}u;let t=i/${channels}u;
  let row=(t/4u/${width / 2}u)*2u+(t%4u)/2u;
  let col=(t/4u%${width / 2}u)*2u+t%2u;
  y[(c*${height}u+row)*${width}u+col]=x[i];
}`,
    [count, count],
    [Math.ceil(count / 128), 1],
  );
}
