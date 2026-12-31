import { reduce, unpackBf16 } from './kernels';

export const rowStride = (width: number) => Math.ceil(width / 64) * 64;

export type ConvOutput = 'plain' | 'normalize' | 'residual';

// Each lane processes four channels. Exchange sums across pixels with
// masks 16, 8 and 4. A 256-channel layer also pairs adjacent lanes within
// each 8-channel group. A 512-channel layer merges all four lanes.
export const normalizationShuffles = [
  { bit: 16, minVectors: 1 },
  { bit: 8, minVectors: 1 },
  { bit: 4, minVectors: 1 },
  { bit: 1, minVectors: 2 },
  { bit: 2, minVectors: 4 },
] as const;
const groupSum = normalizationShuffles
  .map(({ bit, minVectors }) => {
    const step = `total+=subgroupShuffleXor(total,${bit}u);`;
    return minVectors === 1 ? step : `if(vectors>=${minVectors}u){${step}}`;
  })
  .join('\n');

// Reuse 4 KiB of workgroup memory for each 64 x 16 slice. The barriers
// separate cooperative matrix stores from scalar reads.
function storeNormalized(column: number, residual: boolean, width: number, outputParts: number) {
  return `
 workgroupBarrier();
 {
   let block=sliceC*4u+${column}u;
   let base=(block*area+first)*4u+lane;
   let b=bias[block*4u+lane%4u];
   var total=vec2f(0);
   for(var v=0u;v<8u;v++){
     let i=v*32u;
     let index=(i+lane)*4u;
     let x=vec4f(tmp[index],tmp[index+1u],tmp[index+2u],tmp[index+3u])+b${residual ? '+out[base+i]' : ''};
     out[base+i]=x;
     if ((first+(lane+i)/4u)%width<${width}u) {total+=vec2f(dot(x,vec4f(1)),dot(x,x));}
   }
   let vectors=grid.x*${outputParts}u/32u;
   ${groupSum}
   if(lane<4u && lane%vectors==0u){
     partials[((block*4u+lane)/vectors)*(area/64u)+first/64u]=total;
   }
 }
 workgroupBarrier();`;
}

// A large VAE binds up to four consecutive groups of 16-channel blocks.
// Keep the tap loop outside these loops so every product is accumulated in
// the same order as a contiguous image. Filter indices still span all inputs.
function convolutionInputs(parts: number, type: 'f16' | 'vec4h') {
  const images = Array.from({ length: parts }, (_, i) => `image${i}`);
  return {
    declarations: images
      .map((name, i) => `@group(0) @binding(${i}) var<storage,read> ${name}:array<${type}>;`)
      .join('\n'),
    loops: (body: (image: string, filterBlock: string) => string) =>
      images
        .map(
          (image, i) => `
   for(var c=0u;c<inputs/${16 * parts}u;c++){
     ${body(image, i ? `(c+${i}u*(inputs/${16 * parts}u))` : 'c')}
   }`,
        )
        .join('\n'),
  };
}

// Activations use [channel block, y, x, 16]. Each tap can load a contiguous
// 16-pixel by 16-channel matrix, even for a one-pixel horizontal shift.
// The preceding normalization writes a one-pixel zero border for 3x3 kernels.
export function convolution(
  side: number,
  inputs: number,
  outputs: number,
  size: 1 | 3,
  mode: ConvOutput,
  height = side,
  downParts = 0,
  channelsPerBuffer = 512,
) {
  const fuse = mode !== 'plain';
  if (fuse && ![128, 256, 512].includes(outputs))
    throw new Error('Invalid VAE normalization width');
  if (side < 1 || inputs % 16 || (outputs !== 3 && outputs % 64))
    throw new Error('Unaligned VAE convolution');

  const columns = outputs === 3 ? 1 : 4;
  const parts = downParts || Math.ceil(inputs / channelsPerBuffer);
  const outputParts = Math.ceil(outputs / channelsPerBuffer);
  const images = convolutionInputs(parts, 'f16');

  const init: string[] = [],
    loads: string[] = [],
    mac: string[] = [],
    stores: string[] = [];
  for (let j = 0; j < columns; j++) {
    loads.push(`let b${j}=subgroupMatrixLoad<R,col_major>(&weights,b+${j * 16}u*k,16u);`);
    for (let r = 0; r < 4; r++) {
      const name = 'acc' + r + j;
      init.push(`var ${name}=C();`);
      mac.push(`${name}=subgroupMatrixMultiplyAccumulate(a${r},b${j},${name});`);
      if (fuse) stores.push(`subgroupMatrixStore<row_major>(&tmp,${r * 256}u,${name},16u);`);
      else
        stores.push(
          `subgroupMatrixStore<row_major>(&out,dst+${j * 16}u*area+${r * 256}u,${name},16u);`,
        );
    }
    if (fuse) stores.push(storeNormalized(j, mode === 'residual', side, outputParts));
  }
  return {
    // Group 16 adjacent spatial tiles for cache reuse. Recover width
    // and output channels from the grid to share pipelines across stages.
    x: 16 * (outputs === 3 ? 1 : outputs / outputParts / 64),
    y: rowStride(side) / 64,
    z: Math.ceil(height / 16),
    code: `enable f16;
enable chromium_experimental_subgroup_matrix;
enable subgroups;
${images.declarations}
@group(0) @binding(${parts}) var<storage,read> weights:array<f16>;
@group(0) @binding(${parts + 1}) var<storage,read_write> out:array<${fuse ? 'vec4f' : 'f32'}>;
${
  fuse
    ? `var<workgroup> tmp:array<f32,1024>;
@group(0) @binding(${parts + 2}) var<storage,read> bias:array<vec4f>;
@group(0) @binding(${parts + 3}) var<storage,read_write> partials:array<vec2f>;`
    : ''
}
alias L=subgroup_matrix_left<f16,16,16>;
alias R=subgroup_matrix_right<f16,16,16>;
alias C=subgroup_matrix_result<f32,16,16>;
@compute @workgroup_size(32)
fn main(@builtin(workgroup_id) g:vec3u,@builtin(num_workgroups) grid:vec3u,@builtin(subgroup_invocation_id) lane:u32){
 let width=grid.y*64u;
 let area=width*${height}u;
 let pitch=width+${size - 1}u;
 let k=arrayLength(&weights)/${outputs === 3 ? '16u' : '(grid.x*4u)'};
 let inputs=k/${size * size}u;
 let sliceC=g.x/16u;
 let first=(g.x%16u+(g.y+g.z*grid.y)*16u)*64u;
 if(first>=area){return;}
 let pos=(first/width*pitch+first%width)*16u;
 let dst=sliceC*64u*area+first*16u;
 ${init.join('\n')}
 for(var tap=0u;tap<${size * size}u;tap++){
   let offset=pos+(tap/${size}u*pitch+tap%${size}u)*16u;
   ${images.loops(
     (image, filterBlock) => `
     let a=${downParts ? `(tap*(inputs/${parts}u)+c*16u)*area+first*16u` : `offset+c*pitch*${height + size - 1}u*16u`};
     let b=sliceC*64u*k+tap*inputs*16u+${filterBlock}*256u;
     ${Array.from({ length: 4 }, (_, r) => `let a${r}=subgroupMatrixLoad<L,row_major>(&${image},a+${r * 256}u,16u);`).join('\n')}
     ${loads.join('\n')}
     ${mac.join('\n')}`,
   )}
 }
 ${stores.join('\n')}
}`,
  };
}

// Rearrange OIHW convolution filters or input-major attention projections
// once during load. Pad the RGB projection to one matrix column.
export function packFilter(
  inputs: number,
  outputs: number,
  size: number,
  channels: number,
  dtype: 'BF16' | 'F32',
) {
  const taps = size * size;
  return `
 let o=i/${inputs * taps * 16}u*16u+i/16u%16u;
 let c=i/256u%${inputs / 16}u*16u+i%16u;
 let tap=i/${inputs * 16}u%${taps}u;
 if(o<${outputs}u && c<${channels}u){
   let src=(o*${channels}u+c)*${taps}u+tap;
   x1[i]=f16(${dtype === 'BF16' ? unpackBf16('src') : 'x0[src]'});
 }else{x1[i]=0.0h;}`;
}

export function combineMoments(side: number, channels: number, height = side) {
  const vectors = channels / 128;
  const chunks = (rowStride(side) * height) / 64;
  return `
@group(0) @binding(0) var<storage,read> partials:array<vec2f>;
@group(0) @binding(1) var<storage,read_write> stats:array<vec2f>;
${reduce(128, 'sum')}
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_index) lane:u32){
 var total=vec2f(0);
 for(var j=lane;j<${chunks}u;j+=128u){total+=partials[g.x*${chunks}u+j];}
 let mean=sumAll(lane,total.x)/${side * height * vectors * 4}.0;
 let square=sumAll(lane,total.y)/${side * height * vectors * 4}.0;
 if(lane==0u){stats[g.x]=vec2f(mean,inverseSqrt(max(0.0,square-mean*mean)+1e-6));}
}`;
}

// Generate a vectorized conversion into the next convolution's input.
// Upsampling directly reads each source pixel at floor(x/2), floor(y/2).
export function prepareImage(
  width: number,
  channels: number,
  operation: 'silu' | 'attention' | 'resize' | 'down',
  height = width,
  partChannels = channels,
  firstChannel = 0,
) {
  const border = operation === 'attention' || operation === 'down' ? 0 : 1;
  const pitch = rowStride(width) + 2 * border;
  const area = pitch * (height + border * 2);
  const resize = operation === 'resize';
  const down = operation === 'down';
  const ratio = resize ? 0.5 : down ? 2 : 1;
  const stride = rowStride(width * ratio);
  const dest = resize || down ? 1 : 4;
  return {
    count: ((area * partChannels) / 4) * (down ? 9 : 1),
    body: `
 let block=i/${area * 4}u%${partChannels / 16}u;
 let pixel=i/4u%${area}u;
 let x=pixel%${pitch}u-${border}u;
 let y=pixel/${pitch}u-${border}u;
 ${
   down
     ? `let tap=i/${(area * channels) / 4}u;
 let sx=x*2u+tap%3u;let sy=y*2u+tap/3u;`
     : `let sx=x/${resize ? 2 : 1}u;let sy=y/${resize ? 2 : 1}u;`
 }
 if(x>=${width}u||y>=${height}u||sx>=${width * ratio}u||sy>=${height * ratio}u){x${dest}[i]=vec4h(0);continue;}
 let src=(block*${stride * height * ratio}u+sy*${stride}u+sx)*4u+i%4u;
 ${
   resize || down
     ? 'x1[i]=vec4h(x0[src]);'
     : `
 let c=block*4u+i%4u+${firstChannel / 4}u;
 let stats=x1[c/${channels / 128}u];
 let value=(x0[src]-stats.x)*stats.y*x2[c]+x3[c];
 x4[i]=vec4h(${operation === 'attention' ? 'value' : 'value/(vec4f(1)+exp(-value))'});`
 }
 `,
  };
}

export function unpackLatent(width: number, height: number) {
  const pitch = rowStride(width) + 2;
  const area = pitch * (height + 2);
  return `
 let p=i/16u%${area}u;
 let x=p%${pitch}u-1u; let y=p/${pitch}u-1u;
 if(x>=${width}u||y>=${height}u){x5[i]=0.0h;continue;}
 let base=(y/2u*${width / 2}u+x/2u)*128u+y%2u*2u+x%2u;
 let o=i/${area * 16}u*16u+i%16u;
 var acc=x4[o];
 for(var c=0u;c<32u;c++){
   let j=c*4u+base%4u;
   acc+=(x0[base+c*4u]*x1[j]+x2[j])*x3[o*32u+c];
 }
 x5[i]=f16(acc);`;
}

// The encoder's final 1x1 returns the posterior mean and log variance.
// Use only the mean, then pack each 2x2 patch and apply inference BN.
export function packLatent(width: number, height: number) {
  const stride = rowStride(width);
  return `
 let pixel=i/128u;
 let c=i%128u;
 let x=pixel%${width / 2}u*2u+c%2u;
 let y=pixel/${width / 2}u*2u+c/2u%2u;
 var value=x3[c/4u];
 for(var j=0u;j<64u;j++){
   let v=x0[((j/16u*${height}u+y)*${stride}u+x)*16u+j%16u]+x1[j];
   value+=v*x2[c/4u*64u+j];
 }
 x6[i]=(value-x4[c])/x5[c];`;
}

// Portable path keeps the same block layout and group statistics without
// requiring the experimental subgroup matrix extension.
export function portableConvolution(
  width: number,
  height: number,
  inputs: number,
  outputs: number,
  size: number,
  mode: ConvOutput,
  downParts = 0,
  channelsPerBuffer = 512,
) {
  const stride = rowStride(width),
    area = stride * height,
    pitch = stride + size - 1;
  const fuse = mode !== 'plain',
    vectors = fuse ? outputs / 128 : 1;
  const parts = downParts || Math.ceil(inputs / channelsPerBuffer);
  const images = convolutionInputs(parts, 'vec4h');
  return {
    x: Math.max(Math.min(channelsPerBuffer, outputs) / 16, 1),
    y: stride / 64,
    z: height,
    code: `enable f16;
${images.declarations}
@group(0) @binding(${parts}) var<storage,read> weights:array<vec4h>;
@group(0) @binding(${parts + 1}) var<storage,read_write> dst:array<vec4f>;
${
  fuse
    ? `@group(0) @binding(${parts + 2}) var<storage,read> bias:array<vec4f>;
@group(0) @binding(${parts + 3}) var<storage,read_write> partials:array<vec2f>;
var<workgroup> totals:array<vec2f,64>;`
    : ''
}
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_index) l:u32){
 let x=g.y*64u+l;
 let p=g.z*${stride}u+x;
 let base=(g.x*${area}u+p)*4u;
 let inputs=${inputs}u;
 var products:array<vec4f,4>;
 for(var tap=0u;tap<${size * size}u;tap++){
  ${images.loops(
    (image, filterBlock) => `
    let a=${downParts ? `((tap*${inputs / (16 * parts)}u+c)*${area}u+p)*4u` : `(c*${pitch * (height + size - 1)}u+(g.z+tap/${size}u)*${pitch}u+x+tap%${size}u)*4u`};
    let b=((g.x*${size * size}u+tap)*${inputs / 16}u+${filterBlock})*64u;
    for(var i=0u;i<4u;i++){
      let pixels=vec4f(${image}[a+i]);
      for(var j=0u;j<16u;j++){
        products[j/4u][j%4u]+=dot(pixels,vec4f(weights[b+4u*j+i]));
      }
    }`,
  )}
 }
 for(var i=0u;i<4u;i++){
  dst[base+i]=products[i]${fuse ? '+bias[g.x*4u+i]' : ''}${mode === 'residual' ? '+dst[base+i]' : ''};
 }
 ${
   fuse
     ? `for(var j=0u;j<4u;j+=${vectors}u){
   var total=vec2f(0);
   if(x<${width}u){
    for(var i=0u;i<${vectors}u;i++){
     let v=dst[base+j+i];
     total+=vec2f(dot(v,vec4f(1)),dot(v,v));
    }
   }
   workgroupBarrier();totals[l]=total;
   for(var d=32u;d>0u;d/=2u){
    workgroupBarrier();
    if(l<d){totals[l]+=totals[l+d];}
   }
   if(l==0u){partials[(g.x*4u+j)/${vectors}u*${area / 64}u+p/64u]=totals[0];}
 }`
     : ''
 }
}`,
  };
}
