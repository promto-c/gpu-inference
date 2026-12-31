import { ComputeContext } from './device';

/** Normalized regular H4 tensor product used by group-256 ConvRot.
 * Unlike the Sylvester sign convention, H4 = J - 2*reverse(I).
 * Each workgroup rotates one independent 256-element activation group. */
export function convRotShader(): string {
  return `
@group(0) @binding(0) var<storage,read> x:array<f32>;
@group(0) @binding(1) var<storage,read_write> y:array<f32>;
var<workgroup> tile:array<f32,256>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) group:vec3<u32>, @builtin(local_invocation_index) lane:u32) {
  let base = group.x*256u;
  tile[lane]=x[base+lane];
  tile[lane+128u]=x[base+lane+128u];
  workgroupBarrier();
  for(var stride=1u;stride<256u;stride*=4u){
    let i=lane;
    let j=lane+128u;
    let a=i-(i/stride%4u)*stride;
    let b=j-(j/stride%4u)*stride;
    let v0=tile[a]+tile[a+stride]+tile[a+2u*stride]+tile[a+3u*stride]-2.0*tile[a+(3u-i/stride%4u)*stride];
    let v1=tile[b]+tile[b+stride]+tile[b+2u*stride]+tile[b+3u*stride]-2.0*tile[b+(3u-j/stride%4u)*stride];
    workgroupBarrier();
    tile[i]=v0;
    tile[j]=v1;
    workgroupBarrier();
  }
  y[base+lane]=tile[lane]*0.0625;
  y[base+lane+128u]=tile[lane+128u]*0.0625;
}`;
}

/** Prepare an activation transform with caller-owned scratch. No weight expansion. */
export async function prepareConvRot(
  ctx: ComputeContext,
  input: GPUBuffer,
  output: GPUBuffer,
): Promise<(pass: GPUComputePassEncoder) => void> {
  ctx.assertActive();
  const groups = input.size / (256 * 4);
  if (
    input === output ||
    !ctx.owns(input) ||
    !ctx.owns(output) ||
    !(input.usage & GPUBufferUsage.STORAGE) ||
    !(output.usage & GPUBufferUsage.STORAGE) ||
    input.size !== output.size ||
    !Number.isSafeInteger(groups) ||
    groups < 1 ||
    groups > ctx.device.limits.maxComputeWorkgroupsPerDimension ||
    ctx.device.limits.maxComputeInvocationsPerWorkgroup < 128 ||
    ctx.device.limits.maxComputeWorkgroupStorageSize < 1024
  )
    throw new Error('Invalid ConvRot activation buffers or device limits.');
  const pipeline = await ctx.pipeline(convRotShader());
  const bind = ctx.device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [input, output].map((buffer, binding) => ({ binding, resource: { buffer } })),
  });
  return (pass) => {
    ctx.assertActive();
    if (!ctx.owns(input) || !ctx.owns(output)) throw new Error('ConvRot buffer released.');
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bind);
    pass.dispatchWorkgroups(groups);
  };
}
