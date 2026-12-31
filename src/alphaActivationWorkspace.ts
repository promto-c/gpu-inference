import type { ComputeContext } from './device';
import { StorageView } from './storageView';

/** Fixed 42x78 / 1024px alpha schedule. Slots A-F have the maximum
 * 48-channel 1024-square size. The 512px semantic branch is live across
 * scales and uses its own smaller slot. All pixel-fusion activations
 * are dead before refinement starts. No dynamic allocation per run.
 * Borrowers must serialize execution in the same context, and finish all
 * submissions before the workspace owner disposes it. */
export class AlphaActivationWorkspace {
  private closed = false;
  private constructor(
    private readonly ctx: ComputeContext,
    private readonly slots: GPUBuffer[],
  ) {}

  static create(ctx: ComputeContext): AlphaActivationWorkspace {
    const slots: GPUBuffer[] = [];
    try {
      for (let i = 0; i < 7; i++) {
        const side = i === 6 ? 512 : 1024;
        slots.push(ctx.allocate(48 * side * side * 4, GPUBufferUsage.STORAGE));
      }
      return new AlphaActivationWorkspace(ctx, slots);
    } catch (error) {
      slots.forEach((b) => ctx.release(b));
      throw error;
    }
  }

  assertContext(ctx: ComputeContext): void {
    if (this.closed || ctx !== this.ctx)
      throw new Error('Invalid alpha activation workspace ownership.');
    ctx.assertActive();
  }

  view(slot: number, elements: number): StorageView {
    if (this.closed || !Number.isInteger(slot) || slot < 0 || slot >= this.slots.length)
      throw new Error('Invalid alpha activation slot.');
    this.ctx.assertActive();
    return new StorageView(this.slots[slot], elements * 4);
  }

  owns(buffer: GPUBuffer): boolean {
    return this.slots.includes(buffer);
  }

  dispose(): void {
    if (this.closed) return;
    this.closed = true;
    this.slots.forEach((b) => this.ctx.release(b));
  }
}
