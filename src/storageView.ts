import type { ComputeContext } from './device';

/** Explicit bounded prefix view. A plain GPUBuffer still requires an exact
 * size match. No offset alignment or overlapping suballocation is implied. */
export class StorageView {
  constructor(
    readonly buffer: GPUBuffer,
    readonly size: number,
  ) {
    if (!Number.isSafeInteger(size) || size <= 0 || size % 4 || size > buffer.size)
      throw new Error('Invalid storage view size.');
    Object.freeze(this);
  }
}

export type StorageBinding = GPUBuffer | StorageView;

export function storageBuffer(value: StorageBinding): GPUBuffer {
  return value instanceof StorageView ? value.buffer : value;
}

export function distinctStorage(values: readonly StorageBinding[]): boolean {
  return new Set(values.map(storageBuffer)).size === values.length;
}

export function matchesStorage(ctx: ComputeContext, value: StorageBinding, bytes: number): boolean {
  const buffer = storageBuffer(value);
  return (
    ctx.owns(buffer) &&
    !!(buffer.usage & GPUBufferUsage.STORAGE) &&
    value.size === bytes &&
    bytes <= buffer.size
  );
}

export function storageResource(value: StorageBinding): GPUBufferBinding {
  return { buffer: storageBuffer(value), size: value.size };
}
