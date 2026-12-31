import { supportsSubgroupMatrix } from './subgroupMatrix';
import type { ComputeContext } from './device';
import type { BoundOperation } from './fixedOperation';
import type { ProjectionShape } from './gemv';

export type PrefillBackend = 'portable' | 'compensated-subgroup';
/** Explicit experimental prefill, with one reusable packing and tail
 * workspace across serial projections and layers. Original half weights
 * are borrowed directly. FP32 activations are approximated by two halves;
 * this is not a general FP32-equivalent operation. No implicit fallback. */
export class SubgroupPrefillWorkspace {
  private closed = false;
  private constructor(
    private readonly ctx: ComputeContext,
    private readonly packed: GPUBuffer,
    private readonly tail: GPUBuffer,
  ) {}
  static create(ctx: ComputeContext, capacity: number, width: number) {
    if (
      !supportsSubgroupMatrix(ctx.device.features, ctx.device.adapterInfo, {
        requireSubgroups: false,
      })
    )
      throw new Error('Compensated subgroup prefill is unsupported on this device.');
    if (
      !Number.isSafeInteger(capacity) ||
      capacity < 2 ||
      !Number.isSafeInteger(width) ||
      width < 16 ||
      width % 16
    )
      throw new Error('Invalid subgroup workspace geometry.');
    const bytes = Math.ceil(capacity / 16) * 16 * width * 4;
    const packed = ctx.allocate(bytes, GPUBufferUsage.STORAGE);
    try {
      return new SubgroupPrefillWorkspace(ctx, packed, ctx.allocate(bytes, GPUBufferUsage.STORAGE));
    } catch (error) {
      ctx.release(packed);
      throw error;
    }
  }
  get allocatedBytes() {
    return this.closed ? 0 : this.packed.size + this.tail.size;
  }
  async prepare(
    shape: ProjectionShape,
    rows: number,
    weight: GPUBuffer,
    input: GPUBuffer,
    output: GPUBuffer,
  ): Promise<BoundOperation> {
    const { inputSize: k, outputSize: n } = shape,
      padded = Math.ceil(rows / 16) * 16;
    const { ctx, packed, tail } = this;
    const aBytes = padded * k * 4,
      yBytes = padded * n * 4,
      limits = ctx.device.limits;
    const check = () => {
      ctx.assertActive();
      if (
        this.closed ||
        ![k, n, rows].every((v) => Number.isSafeInteger(v) && v > 0) ||
        rows < 2 ||
        k % 16 ||
        n % 16 ||
        aBytes > packed.size ||
        yBytes > tail.size ||
        n / 16 > limits.maxComputeWorkgroupsPerDimension ||
        padded / 16 > limits.maxComputeWorkgroupsPerDimension ||
        new Set([weight, input, output, packed, tail]).size !== 5 ||
        [weight, input, output, packed, tail].some(
          (b) => !ctx.owns(b) || !(b.usage & GPUBufferUsage.STORAGE),
        ) ||
        weight.size !== k * n * 2 ||
        input.size !== rows * k * 4 ||
        output.size !== rows * n * 4
      )
        throw new Error('Invalid subgroup prefill buffers or lifetime.');
    };
    check();
    const count = padded * k,
      actual = rows * n;
    const groups = (elements: number) =>
      Math.min(Math.ceil(elements / 128), limits.maxComputeWorkgroupsPerDimension);
    const packCode = `
enable f16;
@group(0) @binding(0) var<storage,read> x:array<f32>;
@group(0) @binding(1) var<storage,read_write> a:array<f16>;
@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) id:vec3<u32>,@builtin(num_workgroups) g:vec3<u32>){
 for(var i=id.x;i<${count}u;i+=g.x*128u){
   var v=0.0;if(i<${rows * k}u){v=x[i];}
   let hi=f16(v);a[i]=hi;a[${count}u+i]=f16(v-f32(hi));
 }
}`;
    const matrixCode = `
enable chromium_experimental_subgroup_matrix;
enable f16;
@group(0) @binding(0) var<storage,read> a:array<f16>;
@group(0) @binding(1) var<storage,read> b:array<f16>;
@group(0) @binding(2) var<storage,read_write> y:array<f32>;
alias L=subgroup_matrix_left<f16,16,16>;
alias R=subgroup_matrix_right<f16,16,16>;
alias C=subgroup_matrix_result<f32,16,16>;
@compute @workgroup_size(32)
fn main(@builtin(workgroup_id) g:vec3<u32>){
 var acc=C();
 for(var i=0u;i<${k}u;i+=16u){
  let offset=g.y*16u*${k}u+i;
  let hi=subgroupMatrixLoad<L, row_major>(&a,offset,${k}u);
  let lo=subgroupMatrixLoad<L, row_major>(&a,${count}u+offset,${k}u);
  let w=subgroupMatrixLoad<R, col_major>(&b,g.x*16u*${k}u+i,${k}u);
  acc=subgroupMatrixMultiplyAccumulate(hi,w,acc);
  acc=subgroupMatrixMultiplyAccumulate(lo,w,acc);
 }
 subgroupMatrixStore<row_major>(&y,g.y*16u*${n}u+g.x*16u,acc,${n}u);
}`;
    const copyCode = `
@group(0) @binding(0) var<storage,read> src:array<f32>;
@group(0) @binding(1) var<storage,read_write> dst:array<f32>;
@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) id:vec3<u32>,@builtin(num_workgroups) g:vec3<u32>){
 for(var i=id.x;i<${actual}u;i+=g.x*128u){dst[i]=src[i];}
}`;
    const hasTail = rows !== padded;
    const [pack, matrix, copy] = await Promise.all([
      ctx.pipeline(packCode),
      ctx.pipeline(matrixCode),
      hasTail ? ctx.pipeline(copyCode) : undefined,
    ]);
    check();
    const bind = (
      pipeline: GPUComputePipeline,
      buffers: readonly { buffer: GPUBuffer; size: number }[],
    ) =>
      ctx.device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: buffers.map((resource, binding) => ({ binding, resource })),
      });
    const view = (buffer: GPUBuffer, size = buffer.size) => ({ buffer, size });
    const pg = bind(pack, [view(input), view(packed, aBytes)]);
    const mg = bind(matrix, [
      view(packed, aBytes),
      view(weight),
      view(hasTail ? tail : output, yBytes),
    ]);
    const cg = copy ? bind(copy, [view(tail, yBytes), view(output)]) : undefined;
    return (pass) => {
      check();
      pass.setPipeline(pack);
      pass.setBindGroup(0, pg);
      pass.dispatchWorkgroups(groups(count));
      pass.setPipeline(matrix);
      pass.setBindGroup(0, mg);
      pass.dispatchWorkgroups(n / 16, padded / 16);
      if (copy && cg) {
        pass.setPipeline(copy);
        pass.setBindGroup(0, cg);
        pass.dispatchWorkgroups(groups(actual));
      }
    };
  }
  dispose() {
    if (this.closed) return;
    this.closed = true;
    this.ctx.release(this.packed);
    this.ctx.release(this.tail);
  }
}
