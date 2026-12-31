import type { AffineWeights } from './affineWeights';
import { ComputeContext } from './device';
import { Projection } from './gemv';
import {
  VisionBlock,
  allocateVisionScratch,
  type VisionBlockWeights,
  type VisionStep,
} from './visionBlock';
import { prepareAdd, prepareLayerNorm, prepareVisionFeatureMap } from './transformerOps';

export interface VisionMergerWeights {
  readonly norm: AffineWeights;
  readonly up: AffineWeights;
  readonly down: AffineWeights;
}
export interface VisionEncoderShape {
  readonly grid: readonly [number, number];
  readonly patchWidth: number;
  readonly heads: number;
  readonly dim: number;
  readonly intermediate: number;
  readonly depth: number;
  readonly featureLayers: readonly number[];
  readonly outputWidth: number;
  readonly epsilon: number;
}
export interface VisionEncoderWeights {
  patch(): Promise<AffineWeights>;
  positions(): Promise<{ learned: ArrayBuffer; cos: ArrayBuffer; sin: ArrayBuffer }>;
  block(index: number): Promise<VisionBlockWeights>;
  merger(index: number): Promise<VisionMergerWeights>;
}
export interface VisionEncoderOutput {
  readonly vit: readonly Float32Array[];
  readonly mergedTokens: Float32Array;
  readonly deepstack: readonly Float32Array[];
}

/** Borrowed, generation-scoped feature maps. The source encoder retains
 * ownership; starting another accepted encode invalidates this handle,
 * even if that encode later fails. The caller must retain the destination
 * context and buffers until copyTo resolves. */
export interface ResidentVisionMaps {
  readonly bytes: number;
  copyTo(context: ComputeContext, targets: readonly GPUBuffer[]): Promise<void>;
  read(): Promise<readonly Float32Array[]>;
}

/** Compact merged tokens and DeepStack rows in layer order, merged last. */
export interface ResidentVisionTokens {
  readonly rows: number;
  readonly width: number;
  readonly count: number;
  readonly bytes: number;
  copyAligned(
    context: ComputeContext,
    targets: readonly GPUBuffer[],
    startRow: number,
    totalRows: number,
  ): Promise<void>;
  read(): Promise<readonly Float32Array[]>;
}

function validateShape(shape: VisionEncoderShape) {
  const {
    grid: [h, w],
    patchWidth,
    heads,
    dim,
    intermediate,
    depth,
    featureLayers,
    outputWidth,
    epsilon,
  } = shape;
  const hidden = heads * dim;
  if (
    [h, w, patchWidth, heads, dim, intermediate, depth, outputWidth].some(
      (n) => !Number.isSafeInteger(n) || n < 1,
    ) ||
    h % 2 ||
    w % 2 ||
    hidden % 32 ||
    patchWidth % 32 ||
    intermediate % 32 ||
    outputWidth % 32 ||
    !Number.isFinite(Math.fround(epsilon)) ||
    Math.fround(epsilon) <= 0 ||
    depth > 64 ||
    featureLayers.length < 1 ||
    featureLayers.at(-1) !== depth - 1 ||
    featureLayers.some(
      (n, i) =>
        !Number.isSafeInteger(n) || n < 0 || n >= depth || (i > 0 && n <= featureLayers[i - 1]),
    )
  )
    throw new Error('Invalid vision encoder geometry.');
}

/** Full fixed-grid vision encoder. Owns context, resident weights, and one
 * shared block/merger workspace. Borrows the device, serializes inference. */
export class VisionEncoder {
  private busy = false;
  private closed = false;
  private epoch = 0;
  private constructor(
    readonly shape: VisionEncoderShape,
    private readonly ctx: ComputeContext,
    private readonly input: GPUBuffer,
    private readonly maps: readonly GPUBuffer[],
    private readonly merged: readonly GPUBuffer[],
    private readonly ops: readonly VisionStep[],
    private readonly blocks: readonly VisionBlock[],
    private readonly projections: readonly Projection[],
  ) {}

  /** Logical live GPU buffer bytes in this model's own context. */
  get allocatedBytes(): number {
    return this.ctx.allocatedBytes;
  }

  static async open(
    device: GPUDevice,
    shape: VisionEncoderShape,
    weights: VisionEncoderWeights,
    options: {
      signal?: AbortSignal;
      onBlock?: (index: number) => void;
      projectionFormat?: 'fp32' | 'fp16';
    } = {},
  ): Promise<VisionEncoder> {
    validateShape(shape);
    shape = Object.freeze({
      ...shape,
      grid: Object.freeze([...shape.grid]) as readonly [number, number],
      featureLayers: Object.freeze([...shape.featureLayers]),
    });
    const [height, width] = shape.grid,
      rows = height * width,
      hidden = shape.heads * shape.dim,
      count = rows * hidden;
    const blockShape = {
      rows,
      heads: shape.heads,
      dim: shape.dim,
      intermediate: shape.intermediate,
      epsilon: shape.epsilon,
    };
    const ctx = new ComputeContext(device);
    const blocks: VisionBlock[] = [],
      projections: Projection[] = [],
      ops: VisionStep[] = [];
    const maps: GPUBuffer[] = [],
      merged: GPUBuffer[] = [];
    const check = () => {
      ctx.assertActive();
      if (options.signal?.aborted) throw new DOMException('Vision load cancelled.', 'AbortError');
    };
    const alloc = (n: number, usage = 0) => ctx.allocate(n * 4, GPUBufferUsage.STORAGE | usage);
    const upload = (bytes: ArrayBuffer, n: number) => {
      if (bytes.byteLength !== n * 4 || !new Float32Array(bytes).every(Number.isFinite))
        throw new Error('Invalid vision weights.');
      return ctx.upload(bytes);
    };
    const project = async (
      w: AffineWeights,
      k: number,
      n: number,
      batch: number,
      activation: 'identity' | 'gelu-erf' = 'identity',
    ) => {
      check();
      const p = await Projection.create(
        ctx,
        { inputSize: k, outputSize: n },
        options.projectionFormat ?? 'fp32',
        w.weight,
        undefined,
        { bias: w.bias, activation },
      );
      projections.push(p);
      await p.prepare(batch);
      return p;
    };
    try {
      check();
      const { learned, cos, sin } = await weights.positions();
      const positions = upload(learned, count),
        cosines = upload(cos, rows * shape.dim),
        sines = upload(sin, rows * shape.dim);
      const scratch = allocateVisionScratch(ctx, blockShape);
      const input = alloc(rows * shape.patchWidth, GPUBufferUsage.COPY_DST);
      const a = alloc(count),
        b = alloc(count);
      const patch = await project(await weights.patch(), shape.patchWidth, hidden, rows);
      const add = await prepareAdd(ctx, count);
      const positionAdd = add([b, positions, a]);
      ops.push(
        { name: 'patch', encode: (pass) => patch.encode(pass, input, b, rows) },
        { name: 'position', encode: positionAdd },
      );
      const map = await prepareVisionFeatureMap(ctx, height, width, hidden);
      const perTokenNorm = await prepareLayerNorm(ctx, rows, hidden, shape.epsilon);
      const perWindowNorm = await prepareLayerNorm(ctx, rows / 4, 4 * hidden, shape.epsilon);
      let current = a,
        next = b;
      for (let i = 0; i < shape.depth; i++) {
        check();
        const block = await VisionBlock.create(
          ctx,
          blockShape,
          await weights.block(i),
          cosines,
          sines,
          scratch,
          options.projectionFormat,
        );
        blocks.push(block);
        ops.push(...block.prepareSteps(current, next));
        [current, next] = [next, current];
        const featureIndex = shape.featureLayers.indexOf(i);
        if (featureIndex >= 0) {
          const output = alloc(count, GPUBufferUsage.COPY_SRC);
          maps.push(output);
          ops.push({ name: 'feature-map', encode: map([current, output]) });
          const final = i === shape.depth - 1;
          const w = await weights.merger(featureIndex);
          const normWidth = final ? hidden : 4 * hidden;
          const scale = upload(w.norm.weight, normWidth),
            bias = upload(w.norm.bias, normWidth);
          const normalize = (final ? perTokenNorm : perWindowNorm)([
            current,
            scale,
            bias,
            scratch.norm1,
          ]);
          const up = await project(w.up, 4 * hidden, 4 * hidden, rows / 4, 'gelu-erf');
          const down = await project(w.down, 4 * hidden, shape.outputWidth, rows / 4);
          const out = alloc((rows / 4) * shape.outputWidth, GPUBufferUsage.COPY_SRC);
          merged.push(out);
          ops.push(
            { name: 'merger-norm', encode: normalize },
            {
              name: 'merger-up',
              encode: (pass) => up.encode(pass, scratch.norm1, scratch.projected, rows / 4),
            },
            {
              name: 'merger-down',
              encode: (pass) => down.encode(pass, scratch.projected, out, rows / 4),
            },
          );
        }
        options.onBlock?.(i);
      }
      await device.queue.onSubmittedWorkDone();
      check();
      return new VisionEncoder(shape, ctx, input, maps, merged, ops, blocks, projections);
    } catch (error) {
      blocks.forEach((b) => b.dispose());
      projections.forEach((p) => p.dispose());
      ctx.dispose();
      throw error;
    }
  }

  async encode(patches: Float32Array, signal?: AbortSignal): Promise<VisionEncoderOutput> {
    return (await this.run(patches, signal, false, true, true)).output;
  }

  /** Normal single-pass execution with CPU-side timing breakdown. */
  measure(patches: Float32Array, signal?: AbortSignal) {
    return this.run(patches, signal, false, true, true);
  }

  /** Diagnostic only. Timestamped passes change the command layout, so
   * compare against separate normal single-pass wall measurements. */
  async profile(patches: Float32Array, signal?: AbortSignal) {
    if (!this.ctx.device.features.has('timestamp-query'))
      throw new Error('Vision profiling requires timestamp-query.');
    return this.run(patches, signal, true, true, true);
  }

  /** Read only the language tokens; leave the four alpha maps resident. */
  async encodeResident(patches: Float32Array, signal?: AbortSignal) {
    const next = this.epoch + 1;
    const { output, timing } = await this.run(patches, signal, false, false, true);
    const { mergedTokens, deepstack } = output;
    return { mergedTokens, deepstack, maps: this.residentMaps(next), timing };
  }

  /** Leave all eight outputs resident. No CPU feature readback. */
  async encodeAllResident(patches: Float32Array, signal?: AbortSignal) {
    const next = this.epoch + 1;
    const { timing } = await this.run(patches, signal, false, false, false);
    const rows = (this.shape.grid[0] * this.shape.grid[1]) / 4,
      width = this.shape.outputWidth;
    const handle = this.residentBuffers(next, this.merged);
    const tokens: ResidentVisionTokens = Object.freeze({
      rows,
      width,
      count: this.merged.length,
      bytes: handle.bytes,
      copyAligned: (
        context: ComputeContext,
        targets: readonly GPUBuffer[],
        startRow: number,
        totalRows: number,
      ) => {
        if (
          !Number.isSafeInteger(startRow) ||
          !Number.isSafeInteger(totalRows) ||
          startRow < 0 ||
          totalRows < startRow + rows
        )
          return Promise.reject(new Error('Invalid resident token alignment.'));
        return handle.copy(context, targets, startRow * width * 4, totalRows * width * 4);
      },
      read: handle.read,
    });
    return { maps: this.residentMaps(next), tokens, timing };
  }

  private residentMaps(epoch: number): ResidentVisionMaps {
    const handle = this.residentBuffers(epoch, this.maps);
    return Object.freeze({
      bytes: handle.bytes,
      copyTo: (target: ComputeContext, targets: readonly GPUBuffer[]) =>
        handle.copy(target, targets, 0, this.maps[0].size),
      read: handle.read,
    });
  }

  private residentBuffers(epoch: number, sources: readonly GPUBuffer[]) {
    const check = () => {
      this.ctx.assertActive();
      if (this.closed || this.busy || this.epoch !== epoch)
        throw new Error('Stale or busy vision feature maps.');
    };
    const withMaps = async <T>(fn: () => Promise<T>) => {
      check();
      this.busy = true;
      try {
        return await fn();
      } finally {
        this.busy = false;
      }
    };
    return Object.freeze({
      bytes: sources.reduce((n, b) => n + b.size, 0),
      copy: (
        target: ComputeContext,
        targets: readonly GPUBuffer[],
        offset: number,
        bytes: number,
      ) =>
        withMaps(async () => {
          target.assertActive();
          if (
            target.device !== this.ctx.device ||
            targets.length !== sources.length ||
            new Set(targets).size !== targets.length ||
            targets.some(
              (b, i) =>
                !target.owns(b) ||
                sources.includes(b) ||
                b.size !== bytes ||
                offset + sources[i].size > bytes ||
                !(b.usage & GPUBufferUsage.COPY_DST),
            )
          )
            throw new Error('Invalid resident vision copy destination.');
          const device = this.ctx.device;
          const command = device.createCommandEncoder();
          sources.forEach((b, i) => command.copyBufferToBuffer(b, 0, targets[i], offset, b.size));
          device.queue.submit([command.finish()]);
          await device.queue.onSubmittedWorkDone();
          this.ctx.assertActive();
          target.assertActive();
        }),
      read: () =>
        withMaps(async () => {
          const maps = [];
          for (const b of sources) {
            const v = new Float32Array(await this.ctx.read(b));
            if (!v.every(Number.isFinite)) throw new Error('Nonfinite vision output.');
            maps.push(v);
          }
          return maps;
        }),
    });
  }

  private async run(
    patches: Float32Array,
    signal: AbortSignal | undefined,
    profile: boolean,
    readMaps: boolean,
    readTokens: boolean,
  ) {
    if (this.closed || this.busy) throw new Error('Vision encoder is closed or busy.');
    if (patches.byteLength !== this.input.size || !patches.every(Number.isFinite))
      throw new Error('Invalid vision patches.');
    const check = () => {
      this.ctx.assertActive();
      if (signal?.aborted) throw new DOMException('Vision encode cancelled.', 'AbortError');
    };
    this.busy = true;
    this.epoch++;
    try {
      check();
      const device = this.ctx.device;
      const start = performance.now();
      device.queue.writeBuffer(this.input, 0, new Float32Array(patches));
      const uploadMs = performance.now() - start;
      const count = this.ops.length * 2;
      const query = profile ? device.createQuerySet({ type: 'timestamp', count }) : undefined;
      let resolve: GPUBuffer | undefined, staging: GPUBuffer | undefined;
      const gpuMs: Record<string, number> = {};
      let submitMs = 0,
        completeMs = 0;
      try {
        if (query) {
          resolve = this.ctx.allocate(
            count * 8,
            GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
          );
          staging = this.ctx.allocate(count * 8, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ);
        }
        const t = performance.now();
        const command = device.createCommandEncoder();
        if (query) {
          for (const [i, op] of this.ops.entries()) {
            const pass = command.beginComputePass({
              timestampWrites: {
                querySet: query,
                beginningOfPassWriteIndex: i * 2,
                endOfPassWriteIndex: i * 2 + 1,
              },
            });
            op.encode(pass);
            pass.end();
          }
          command.resolveQuerySet(query, 0, count, resolve!, 0);
          command.copyBufferToBuffer(resolve!, 0, staging!, 0, count * 8);
        } else {
          const pass = command.beginComputePass();
          for (const op of this.ops) op.encode(pass);
          pass.end();
        }
        device.queue.submit([command.finish()]);
        submitMs = performance.now() - t;
        // Drain the queue before releasing any diagnostic resources.
        await device.queue.onSubmittedWorkDone();
        completeMs = performance.now() - t;
        check();
        if (staging) {
          await staging.mapAsync(GPUMapMode.READ);
          const ns = new BigUint64Array(staging.getMappedRange());
          for (const [i, op] of this.ops.entries()) {
            const delta = ns[2 * i + 1] - ns[2 * i];
            if (delta < 0n) throw new Error('Invalid vision GPU timestamps.');
            gpuMs[op.name] = (gpuMs[op.name] ?? 0) + Number(delta) / 1e6;
          }
          staging.unmap();
        }
      } finally {
        if (staging) {
          if (staging.mapState === 'mapped') staging.unmap();
          this.ctx.release(staging);
        }
        if (resolve) this.ctx.release(resolve);
        query?.destroy();
      }
      const readStart = performance.now();
      const read = async (b: GPUBuffer) => {
        const v = new Float32Array(await this.ctx.read(b));
        check();
        if (!v.every(Number.isFinite)) throw new Error('Nonfinite vision output.');
        return v;
      };
      const vit = [];
      if (readMaps) for (const b of this.maps) vit.push(await read(b));
      const merged = [];
      if (readTokens) for (const b of this.merged) merged.push(await read(b));
      const output = {
        vit,
        mergedTokens: merged[merged.length - 1],
        deepstack: merged.slice(0, -1),
      };
      return {
        output,
        timing: {
          uploadMs,
          submitMs,
          completeMs,
          readMs: performance.now() - readStart,
          totalMs: performance.now() - start,
          gpuMs,
          dispatchCount: this.ops.length,
        },
      };
    } finally {
      this.busy = false;
    }
  }

  dispose() {
    if (this.closed) return;
    if (this.busy) throw new Error('Cannot dispose an active vision encoder.');
    this.closed = true;
    this.blocks.forEach((b) => b.dispose());
    this.projections.forEach((p) => p.dispose());
    this.ctx.dispose();
  }
}
