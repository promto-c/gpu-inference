import type { SubgroupPrefillWorkspace } from './subgroupPrefill';
import { ComputeContext } from './device';
import { GEMM_TILE, gemmShader } from './gemm';
import {
  projectionEpilogue,
  type ProjectionActivation,
  type ProjectionEpilogue,
} from './projectionEpilogue';

export type WeightFormat = 'fp32' | 'fp16' | 'q8' | 'q4' | 'q8-row';
export interface ProjectionShape {
  readonly inputSize: number;
  readonly outputSize: number;
}

/** Output-major [N,K] matrices, packed half pairs or signed bytes (little-endian).
 * Q8 and Q4 use one FP32 scale per contiguous 32 weights per output row.
 * Q8-row uses one FP32 scale per output row; caller supplies rotated inputs
 * when the checkpoint uses ConvRot. Q4 uses signed two's-complement nibbles,
 * low nibble first. */
export function projectionLayout(shape: ProjectionShape, format: WeightFormat) {
  const { inputSize: k, outputSize: n } = shape;
  if (
    !Number.isSafeInteger(k) ||
    !Number.isSafeInteger(n) ||
    k <= 0 ||
    n <= 0 ||
    k % 32 !== 0 ||
    !Number.isSafeInteger(k * n * 4) ||
    !['fp32', 'fp16', 'q8', 'q4', 'q8-row'].includes(format)
  ) {
    throw new Error('Invalid projection layout: K must be a positive multiple of 32.');
  }
  return {
    weightBytes: k * n * { fp32: 4, fp16: 2, q8: 1, q4: 0.5, 'q8-row': 1 }[format],
    scaleBytes:
      format === 'q8-row' ? n * 4 : format === 'q8' || format === 'q4' ? ((k * n) / 32) * 4 : 0,
  };
}

export function gemvShader(
  shape: ProjectionShape,
  format: WeightFormat,
  activation?: ProjectionActivation,
): string {
  const epilogue = projectionEpilogue(format, activation);
  projectionLayout(shape, format);
  const { inputSize: k, outputSize: n } = shape;
  const packed = format !== 'fp32';
  const stride = format === 'fp32' ? 1 : format === 'fp16' ? 2 : format === 'q4' ? 8 : 4;
  const inner =
    format === 'fp32'
      ? 'sum += weights[row*K+i] * x[i];'
      : format === 'fp16'
        ? `let w = unpack2x16float(weights[(row*K+i)/2u]);
      sum += w.x*x[i] + w.y*x[i+1u];`
        : `let packed = weights[(row*K+i)/${stride}u];
      let scale = ${format === 'q8-row' ? '1.0' : 'scales[(row*K+i)/32u]'};
      for(var j=0u;j<${stride}u;j++){let w = f32(bitcast<i32>(packed << (${format === 'q4' ? 28 : 24}u-j*${format === 'q4' ? 4 : 8}u)) >> ${format === 'q4' ? 28 : 24});
        sum += (w*scale)*x[i+j];}`;
  return `
const K:u32=${k}u;
const N:u32=${n}u;
@group(0) @binding(0) var<storage,read> weights:array<${packed ? 'u32' : 'f32'}>;
@group(0) @binding(1) var<storage,read> x:array<f32>;
@group(0) @binding(2) var<storage,read_write> y:array<f32>;
${format === 'q8' || format === 'q4' || format === 'q8-row' ? '@group(0) @binding(3) var<storage,read> scales:array<f32>;' : ''}
${epilogue.declaration}
var<workgroup> partial:array<f32,128>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) group:vec3<u32>, @builtin(local_invocation_index) lane:u32) {
  let row=group.x;
  var sum=0.0;
  for(var i=lane*${stride}u;i<K;i+=128u*${stride}u){${inner}}
  partial[lane]=sum;
  workgroupBarrier();
  for(var step=64u;step>0u;step/=2u){
    if(lane<step){partial[lane]+=partial[lane+step];}
    workgroupBarrier();
  }
  if(lane==0u){y[row]=${epilogue.expression(format === 'q8-row' ? 'partial[0]*scales[row]' : 'partial[0]', 'row')};}
}`;
}

/** Persistent projection weights and pipeline; callers own input/output buffers. */
export class Projection {
  private disposed = false;
  private readonly batches = new Map<
    number,
    { pipeline: GPUComputePipeline; groups: WeakMap<GPUBuffer, WeakMap<GPUBuffer, GPUBindGroup>> }
  >();

  private constructor(
    private readonly context: ComputeContext,
    readonly shape: ProjectionShape,
    readonly format: WeightFormat,
    private readonly weights: GPUBuffer,
    private readonly scales: GPUBuffer | null,
    pipeline: GPUComputePipeline,
    private readonly bias: GPUBuffer | null,
    private readonly activation?: ProjectionActivation,
  ) {
    this.batches.set(1, { pipeline, groups: new WeakMap() });
  }

  static async create(
    context: ComputeContext,
    shape: ProjectionShape,
    format: WeightFormat,
    weights: ArrayBuffer,
    scales?: ArrayBuffer,
    epilogue?: ProjectionEpilogue,
  ): Promise<Projection> {
    shape = Object.freeze({ ...shape });
    const layout = projectionLayout(shape, format);
    if (
      weights.byteLength !== layout.weightBytes ||
      (scales?.byteLength ?? 0) !== layout.scaleBytes ||
      (layout.scaleBytes === 0 && scales !== undefined) ||
      shape.outputSize > context.device.limits.maxComputeWorkgroupsPerDimension ||
      context.device.limits.maxComputeInvocationsPerWorkgroup < 128
    ) {
      throw new Error('Projection buffers or device limits do not match layout.');
    }
    const activation = epilogue ? (epilogue.activation ?? 'identity') : undefined;
    if (
      epilogue &&
      (epilogue.bias.byteLength !== shape.outputSize * 4 ||
        !new Float32Array(epilogue.bias).every(Number.isFinite))
    ) {
      throw new Error('Invalid projection bias.');
    }
    const pipeline = await context.pipeline(gemvShader(shape, format, activation));
    const weightBuffer = context.upload(weights);
    let scaleBuffer: GPUBuffer | null = null;
    let biasBuffer: GPUBuffer | null = null;
    try {
      if (scales) scaleBuffer = context.upload(scales);
      if (epilogue) biasBuffer = context.upload(epilogue.bias);
      return new Projection(
        context,
        shape,
        format,
        weightBuffer,
        scaleBuffer,
        pipeline,
        biasBuffer,
        activation,
      );
    } catch (error) {
      context.release(weightBuffer);
      if (scaleBuffer) context.release(scaleBuffer);
      if (biasBuffer) context.release(biasBuffer);
      throw error;
    }
  }

  /** Compile the fixed prefill shape without uploading another copy of the weights. */
  async prepare(rows: number): Promise<void> {
    this.context.assertActive();
    if (this.disposed) throw new Error('Projection disposed.');
    if (
      !Number.isSafeInteger(rows) ||
      rows < 1 ||
      Math.ceil(rows / GEMM_TILE) > this.context.device.limits.maxComputeWorkgroupsPerDimension ||
      rows * Math.max(this.shape.inputSize, this.shape.outputSize) * 4 >
        this.context.device.limits.maxStorageBufferBindingSize
    ) {
      throw new Error('Invalid projection batch size.');
    }
    if (this.batches.has(rows)) return;
    const pipeline = await this.context.pipeline(
      gemmShader(
        this.shape,
        this.format,
        rows,
        this.activation,
        this.format === 'fp32' || this.format === 'fp16' ? 'padded' : 'compact',
        // Packed FP16 tiles decode each word once for both vision and language.
        this.format === 'fp16' ? 4 : 1,
      ),
    );
    if (this.disposed) throw new Error('Projection disposed during preparation.');
    if (!this.batches.has(rows)) this.batches.set(rows, { pipeline, groups: new WeakMap() });
  }

  /** Explicit experimental path; ordinary GEMM/GEMV stays unchanged. */
  prepareSubgroup(
    workspace: SubgroupPrefillWorkspace,
    input: GPUBuffer,
    output: GPUBuffer,
    rows: number,
  ) {
    if (this.disposed || this.format !== 'fp16' || this.bias || this.scales)
      throw new Error('Subgroup prefill requires a live unbiased FP16 projection.');
    return workspace.prepare(this.shape, rows, this.weights, input, output);
  }

  encode(pass: GPUComputePassEncoder, input: GPUBuffer, output: GPUBuffer, rows = 1): void {
    this.context.assertActive();
    if (
      this.disposed ||
      input === output ||
      !this.context.owns(input) ||
      !this.context.owns(output) ||
      !(input.usage & GPUBufferUsage.STORAGE) ||
      !(output.usage & GPUBufferUsage.STORAGE) ||
      input.size !== rows * this.shape.inputSize * 4 ||
      output.size !== rows * this.shape.outputSize * 4
    ) {
      throw new Error('Invalid projection buffers or lifetime.');
    }
    const batch = this.batches.get(rows);
    if (!batch) throw new Error('Projection batch has not been prepared.');
    let byOutput = batch.groups.get(input);
    if (!byOutput) {
      byOutput = new WeakMap();
      batch.groups.set(input, byOutput);
    }
    let group = byOutput.get(output);
    if (!group) {
      const entries = [
        this.weights,
        input,
        output,
        ...(this.scales ? [this.scales] : []),
        ...(this.bias ? [this.bias] : []),
      ].map((buffer, binding) => ({ binding, resource: { buffer } }));
      group = this.context.device.createBindGroup({
        layout: batch.pipeline.getBindGroupLayout(0),
        entries,
      });
      byOutput.set(output, group);
    }
    pass.setPipeline(batch.pipeline);
    pass.setBindGroup(0, group);
    if (rows === 1) pass.dispatchWorkgroups(this.shape.outputSize);
    else
      pass.dispatchWorkgroups(
        Math.ceil(this.shape.outputSize / GEMM_TILE),
        Math.ceil(rows / GEMM_TILE),
      );
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.batches.clear();
    this.context.release(this.weights);
    if (this.scales) this.context.release(this.scales);
    if (this.bias) this.context.release(this.bias);
  }
}
