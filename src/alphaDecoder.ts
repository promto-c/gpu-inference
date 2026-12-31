import type { ComputeContext } from './device';
import type { BoundOperation } from './fixedOperation';
import { AlphaMemoryEncoder, type AlphaMemoryWeights } from './alphaMemoryEncoder';
import { AlphaQueryDecoder, type AlphaQueryWeights } from './alphaQueryDecoder';
import { AlphaPixelFusion, type AlphaPixelFusionWeights } from './alphaPixelFusion';
import { HighresRefinement, type HighresRefinementWeights } from './highresRefinement';
import { AlphaActivationWorkspace } from './alphaActivationWorkspace';

export interface AlphaDecoderWeights {
  readonly memory: AlphaMemoryWeights;
  readonly query: AlphaQueryWeights;
  readonly pixel: AlphaPixelFusionWeights;
  readonly refinement: HighresRefinementWeights;
}

export interface AlphaDecoderBuffers {
  readonly vit: readonly GPUBuffer[];
  readonly rgb: GPUBuffer;
  readonly content: GPUBuffer;
  readonly box: GPUBuffer;
  /** Explicit qualified FP32 Fourier encoding, not a learned weight. */
  readonly fourier: GPUBuffer;
  readonly logits: GPUBuffer;
}

/** Released single-object alpha decoder, bounded rectangular vision grid and 1024px
 * canvas. All learned computation is resident; the caller supplies the
 * precision-sensitive Fourier encoding. Caller owns the boundary buffers,
 * serializes submissions and waits for completion before disposal. */
export class AlphaDecoder {
  private closed = false;
  private constructor(
    private readonly ctx: ComputeContext,
    private readonly owned: GPUBuffer[],
    private readonly components: { dispose(): void }[],
    private readonly bind: (b: AlphaDecoderBuffers) => BoundOperation,
  ) {}

  static async create(
    ctx: ComputeContext,
    weights: AlphaDecoderWeights,
    grid: readonly [number, number] = [42, 78],
  ) {
    const [height, width] = grid;
    if (
      !Number.isSafeInteger(height) ||
      !Number.isSafeInteger(width) ||
      height < 4 ||
      width < 4 ||
      height % 2 ||
      width % 2 ||
      height > 128 ||
      width > 128 ||
      height * width > 3276
    )
      throw new Error('Invalid native alpha grid.');
    const owned: GPUBuffer[] = [],
      components: { dispose(): void }[] = [];
    const alloc = (n: number) => {
      const b = ctx.allocate(n * 4, GPUBufferUsage.STORAGE);
      owned.push(b);
      return b;
    };
    try {
      const memory = await AlphaMemoryEncoder.create(
        ctx,
        {
          height,
          width,
          inputChannels: 1024,
          channels: 192,
          intermediate: 768,
          groups: 32,
        },
        weights.memory,
      );
      components.push(memory);
      const query = await AlphaQueryDecoder.create(ctx, height, width, weights.query);
      components.push(query);
      const workspace = AlphaActivationWorkspace.create(ctx);
      components.push(workspace);
      const pixel = await AlphaPixelFusion.create(ctx, weights.pixel, workspace, grid);
      components.push(pixel);
      const refinement = await HighresRefinement.create(ctx, weights.refinement, workspace);
      components.push(refinement);
      const maps = Array.from({ length: 4 }, () => alloc(192 * height * width));
      const q = alloc(192),
        feature = alloc(64 * 512 * 512),
        coarse = alloc(512 * 512);
      const s4 = alloc(256 * 256),
        s2 = alloc(512 * 512);
      const bind = (b: AlphaDecoderBuffers): BoundOperation => {
        const all = [...b.vit, b.rgb, b.content, b.box, b.fourier, b.logits];
        if (
          b.vit.length !== 4 ||
          new Set(all).size !== 9 ||
          all.some((v) => owned.includes(v) || workspace.owns(v))
        )
          throw new Error('Alpha decoder boundary alias or count.');
        const ops = [
          memory.prepare(b.vit, maps),
          query.prepare({
            memory: maps,
            content: b.content,
            box: b.box,
            fourier: b.fourier,
            query: q,
          }),
          pixel.prepare({ memory: maps, rgb: b.rgb, query: q, features: feature, logits: coarse }),
          refinement.prepare({
            semantic: feature,
            rgb: b.rgb,
            query: q,
            coarse,
            logits: [s4, s2, b.logits],
          }),
        ];
        return (pass) => {
          for (const op of ops) op(pass);
        };
      };
      return new AlphaDecoder(ctx, owned, components, bind);
    } catch (error) {
      for (const component of components.reverse()) component.dispose();
      owned.forEach((b) => ctx.release(b));
      throw error;
    }
  }

  prepare(b: AlphaDecoderBuffers): BoundOperation {
    this.ctx.assertActive();
    if (this.closed) throw new Error('Alpha decoder disposed.');
    const op = this.bind(b);
    return (pass) => {
      if (this.closed) throw new Error('Alpha decoder disposed.');
      op(pass);
    };
  }

  dispose() {
    if (this.closed) return;
    this.closed = true;
    for (const component of this.components.reverse()) component.dispose();
    this.owned.forEach((b) => this.ctx.release(b));
  }
}
