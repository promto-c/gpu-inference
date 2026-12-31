import type { ComputeContext } from './device';
import {
  distinctStorage,
  matchesStorage,
  storageResource,
  type StorageBinding,
} from './storageView';

/** A fixed-shape operation; bind once, then encode without readback or allocation.
 * The caller owns all buffers and must submit commands before releasing them. */
export type BoundOperation = (pass: GPUComputePassEncoder) => void;
export type PreparedOperation = (buffers: readonly StorageBinding[]) => BoundOperation;

export function positive(...values: number[]): void {
  if (values.some((v) => !Number.isSafeInteger(v) || v < 1 || v > 0x3fffffff))
    throw new Error('Invalid compute operation dimensions.');
}

export async function prepareFixedOperation(
  ctx: ComputeContext,
  code: string,
  elements: readonly number[],
  dispatch: readonly [number, number],
  sharedBytes = 0,
): Promise<PreparedOperation> {
  positive(...elements, ...dispatch);
  const limits = ctx.device.limits;
  if (
    elements.some(
      (v) => v * 4 > limits.maxStorageBufferBindingSize || v * 4 > limits.maxBufferSize,
    ) ||
    dispatch.some((v) => v > limits.maxComputeWorkgroupsPerDimension) ||
    limits.maxComputeInvocationsPerWorkgroup < 128 ||
    limits.maxComputeWorkgroupSizeX < 128 ||
    sharedBytes > limits.maxComputeWorkgroupStorageSize
  )
    throw new Error('Compute operation exceeds device limits.');
  const pipeline = await ctx.pipeline(code);
  const check = (buffers: readonly StorageBinding[]) => {
    ctx.assertActive();
    if (
      buffers.length !== elements.length ||
      !distinctStorage(buffers) ||
      buffers.some((b, i) => !matchesStorage(ctx, b, elements[i] * 4))
    )
      throw new Error('Invalid compute buffer shape, alias or ownership.');
  };
  return (buffers) => {
    buffers = [...buffers];
    check(buffers);
    const group = ctx.device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: buffers.map((buffer, binding) => ({ binding, resource: storageResource(buffer) })),
    });
    return (pass) => {
      check(buffers);
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, group);
      pass.dispatchWorkgroups(...dispatch);
    };
  };
}
