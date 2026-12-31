import { openTensors, type TensorSource } from '../diffusion/tensors';
import { KernelPlan, type Commands, type DenoisingProgress } from '../diffusion/plan';
import { portableStreamingAttention, streamingAttention } from '../diffusion/attention';
import { fusedQ4, fusedQ4Gate } from '../diffusion/q4';
import { ZImageWeights } from './weights';
import { H, F, HEADS, normalize, qkv, finalNorm, eulerUpdate, rotary } from './kernels';
import { zImageGeometry } from './geometry';
import type { ImageSize } from '../diffusion/geometry';

export function captionGeometry(tokens: number) {
  if (!Number.isInteger(tokens) || tokens < 1 || tokens > 512)
    throw new Error('Expected 1–512 Z-Image caption tokens');
  // Learned padding is attended to. Only mask the extra WebGPU tile rows.
  const caption = Math.ceil(tokens / 32) * 32;
  return { caption, padded: Math.ceil(caption / 128) * 128 };
}

// Join the learned image and text rows first. The last 128-row image tile
// may already have enough space for the caption after the noise refiners.
export function sequenceLayout(modelImage: number, tokens: number) {
  const { caption, padded } = captionGeometry(tokens);
  const rows = Math.ceil((modelImage + caption) / 128) * 128;
  return {
    rows,
    padded,
    captionCapacity: Math.min(padded, rows - modelImage),
    bindingBytes: Math.max(rows * F * 2, rows * 3 * H * 4, (3 * H * H) / 2, 8 * 32 * 4 * H * 4),
  };
}

export function zImageDenoiserBindingBytes(size?: ImageSize, tokens = 512) {
  return sequenceLayout(zImageGeometry(size).modelTokens, tokens).bindingBytes;
}

async function prepare(
  plan: KernelPlan,
  weights: ZImageWeights,
  tokens: number,
  progress: (message: string) => void,
  size?: ImageSize,
) {
  const g = zImageGeometry(size);
  const image = g.tokens,
    modelImage = g.modelTokens,
    imageRows = g.paddedTokens;
  const {
    rows: sequence,
    padded,
    captionCapacity,
    bindingBytes: bytes,
  } = sequenceLayout(modelImage, tokens);
  if (
    bytes >
      Math.min(plan.device.limits.maxStorageBufferBindingSize, plan.device.limits.maxBufferSize) ||
    sequence > plan.device.limits.maxComputeWorkgroupsPerDimension
  )
    throw Error('Z-Image geometry exceeds GPU limits');
  const cold = weights.allocatedBytes === 0;
  const half = (n: number) => plan.buffer(n, 2);
  const mod = await weights.constants('euler8.modulation', [8, 32, 4, H]);
  const fin = await weights.constants('euler8.final', [8, H]);
  const step = plan.buffer(1);
  const xt = plan.buffer(image * 64);
  const noise = half(imageRows * 64);
  const rope = rotary(padded, padded, g);
  const keyCount = plan.buffer(1);
  let imageCaption = padded;
  const imageRope = plan.upload(rope.buffer);
  const textRope = plan.upload(rope.slice(modelImage * 128, (modelImage + padded) * 128).buffer);
  const input = plan.buffer(padded * 2560);
  const length = plan.buffer(1);
  const context = plan.buffer(padded * H);
  const state = plan.buffer(sequence * H);
  const active = half(sequence * F);
  const a = plan.buffer(sequence * 3 * H),
    gateActive = half(sequence * F);
  const q = half(sequence * H),
    k = half(sequence * H),
    v = half(sequence * H);
  const condition = plan.deferredCommands(),
    denoise = plan.deferredCommands();
  const denoiseLayerEnds: number[] = [];

  // All three groups share the same buffers. Caption refiners run only
  // when preparing a prompt and use no timestep modulation.
  async function block(
    ops: Commands,
    prefix: string,
    rows: number,
    layer?: number,
    imageOnly = false,
    next?: string,
  ) {
    const vectorWeight = (key: string, size = H) => weights.vector(prefix + key + '.weight', size);
    type Projection = Awaited<ReturnType<ZImageWeights['packed']>>;
    const linear = async (tiles: Projection, n: number, cols: number, y: GPUBuffer, x = active) => {
      const s = fusedQ4(rows, n, cols, 32, plan.subgroup);
      await plan.bind(ops, s.code, [x, tiles.codes, tiles.scales, tiles.zeros, y], s.x, s.y);
    };
    const norm = async (scale: GPUBuffer, ff: boolean, post: boolean) => {
      const controls = layer === undefined ? [] : [mod, step];
      await plan.bind(
        ops,
        normalize(post, layer, ff),
        [post ? a : state, scale, ...controls, post ? state : active],
        rows,
      );
    };
    // Stage independent tensors together, one sublayer at a time. Commands
    // still bind in inference order, and each block drains before the next.
    const [attentionIn, attentionOut, queryScale, keyScale, beforeAttention, afterAttention] =
      await Promise.all([
        weights.packed(prefix + 'attention.qkv', 3 * H, H),
        weights.packed(prefix + 'attention.out', H, H),
        vectorWeight('attention.q_norm', 128),
        vectorWeight('attention.k_norm', 128),
        vectorWeight('attention_norm1'),
        vectorWeight('attention_norm2'),
      ]);
    await norm(beforeAttention, false, false);
    await linear(attentionIn, 3 * H, H, a);
    await plan.bind(
      ops,
      qkv(rows),
      [a, queryScale, keyScale, layer === undefined ? textRope : imageRope, q, k, v],
      rows,
      HEADS,
    );
    await plan.bind(
      ops,
      (plan.subgroup ? streamingAttention : portableStreamingAttention)(
        rows,
        imageOnly ? modelImage : 'buffer',
        H,
      ),
      imageOnly ? [q, k, v, active] : [q, k, v, active, keyCount],
      plan.subgroup ? rows / 16 : rows,
      HEADS,
    );
    await linear(attentionOut, H, H, a);
    await norm(afterAttention, false, true);
    // The Q4 scales live far from their codes in the file. Ask the reader
    // for the next layer while the current feed-forward projections load.
    if (cold && next) {
      weights.prefetch(next + 'attention.qkv', 3 * H, H);
      weights.prefetch(next + 'attention.out', H, H);
      weights.prefetch(next + 'feed_forward.w1', F, H);
      weights.prefetch(next + 'feed_forward.w2', H, F);
      weights.prefetch(next + 'feed_forward.w3', F, H);
    }
    const [gate, up, down, beforeFfn, afterFfn] = await Promise.all([
      weights.packed(prefix + 'feed_forward.w1', F, H),
      weights.packed(prefix + 'feed_forward.w3', F, H),
      weights.packed(prefix + 'feed_forward.w2', H, F),
      vectorWeight('ffn_norm1'),
      vectorWeight('ffn_norm2'),
    ]);
    await norm(beforeFfn, true, false);
    const fused = fusedQ4Gate(rows, F, H, 32, plan.subgroup);
    await plan.bind(
      ops,
      fused.code,
      [active, gate.codes, gate.scales, gate.zeros, up.codes, up.scales, up.zeros, gateActive],
      fused.x,
      fused.y,
    );
    await linear(down, H, F, a, gateActive);
    await norm(afterFfn, true, true);
    // Bound staging memory while uploading the next group of projections.
    if (cold) await plan.device.queue.onSubmittedWorkDone();
    plan.assertActive();
    if (!plan.subgroup && ops === denoise) denoiseLayerEnds.push(ops.length);
  }

  await plan.bind(
    condition,
    normalize(false, undefined, false, 2560),
    [input, await weights.vector('cap_embedder.0.weight', 2560), active],
    padded,
  );
  await plan.product(
    condition,
    padded,
    H,
    2560,
    active,
    await weights.matrix('cap_embedder.1', H, 2560),
    a,
    1,
    1,
    true,
  );
  await plan.point(
    condition,
    ['f32', 'f32', 'f32', 'u32', 'f32'],
    padded * H,
    'x4[i]=select(x2[i%3840u],x0[i]+x1[i%3840u],i/3840u<x3[0]);',
    [
      a,
      await weights.vector('cap_embedder.1.bias', H),
      await weights.vector('cap_pad_token', H, [1, H]),
      length,
      state,
    ],
  );
  for (let i = 0; i < 2; i++) await block(condition, `context_refiner.${i}.`, padded);
  await plan.point(condition, ['f32', 'f32'], padded * H, 'x1[i]=x0[i];', [state, context]);

  await plan.point(
    denoise,
    ['f32', 'f16'],
    imageRows * 64,
    imageRows === image
      ? 'x1[tile(i,64u)]=f16(x0[i]);'
      : `if(i<${image * 64}u){x1[tile(i,64u)]=f16(x0[i]);}else{x1[tile(i,64u)]=0.0h;}`,
    [xt, noise],
  );
  await plan.product(
    denoise,
    imageRows,
    H,
    64,
    noise,
    await weights.matrix('x_embedder', H, 64),
    a,
    1,
    1,
    true,
  );
  if (imageRows === image) {
    await plan.point(denoise, ['f32', 'f32', 'f32'], image * H, 'x2[i]=x0[i]+x1[i%3840u];', [
      a,
      await weights.vector('x_embedder.bias', H),
      state,
    ]);
  } else {
    await plan.point(
      denoise,
      ['f32', 'f32', 'f32', 'f32'],
      imageRows * H,
      `let row=i/${H}u;
        if(row<${image}u){x3[i]=x0[i]+x1[i%${H}u];}
        else if(row<${modelImage}u){x3[i]=x2[i%${H}u];}
        else{x3[i]=0.0;}`,
      [
        a,
        await weights.vector('x_embedder.bias', H),
        await weights.vector('x_pad_token', H, [1, H]),
        state,
      ],
    );
  }
  for (let i = 0; i < 2; i++) await block(denoise, `noise_refiner.${i}.`, imageRows, i, true);
  await plan.point(
    denoise,
    ['f32', 'u32', 'f32'],
    (sequence - modelImage) * H,
    imageRows === modelImage
      ? `x2[i+${modelImage * H}u]=select(0.0,x0[i],i/3840u+${modelImage}u<x1[0]);`
      : `let row=i/${H}u;
        if(row+${modelImage}u<x1[0]){x2[i+${modelImage * H}u]=x0[i];}
        else{x2[i+${modelImage * H}u]=0.0;}`,
    [context, keyCount, state],
  );
  for (let i = 0; i < 30; i++) {
    progress(`Z-Image layer ${i + 1} of 30`);
    await block(
      denoise,
      `layers.${i}.`,
      sequence,
      i + 2,
      false,
      i + 1 < 30 ? `layers.${i + 1}.` : undefined,
    );
  }
  await plan.bind(denoise, finalNorm(), [state, fin, step, active], imageRows);
  await plan.product(
    denoise,
    imageRows,
    64,
    H,
    active,
    await weights.matrix('final_layer.linear', 64, H),
    a,
    1,
    1,
    true,
  );
  await plan.point(denoise, ['f32', 'f32', 'u32', 'f32'], image * 64, eulerUpdate, [
    a,
    await weights.vector('final_layer.linear.bias', 64),
    step,
    xt,
  ]);
  await plan.finishBindings();
  const conditionEnds = plan.subgroup ? [] : condition.map((_, i) => i + 1);
  const denoiseEnds = plan.subgroup ? [] : denoise.map((_, i) => i + 1);

  let busy = false;
  const { queue } = plan.device;
  async function execute(output: GPUBuffer, submit: () => void | Promise<void>) {
    plan.assertActive();
    if (busy) throw new Error('Z-Image session is busy');
    busy = true;
    try {
      const pending = submit();
      if (pending) await pending;
      const values = new Float32Array(await plan.read(output));
      plan.assertActive();
      if (!values.every(Number.isFinite)) throw new Error('Nonfinite Z-Image activations');
      return values;
    } finally {
      busy = false;
    }
  }
  return {
    get busy() {
      return busy;
    },
    captionCapacity,
    allocatedBytes: plan.allocatedBytes + weights.allocatedBytes,
    async condition(embeddings: Float32Array) {
      const count = embeddings.length / 2560;
      const { caption } = captionGeometry(count);
      if (caption > captionCapacity || !embeddings.every(Number.isFinite))
        throw new Error('Invalid Z-Image caption');
      const features = await execute(context, () => {
        queue.writeBuffer(keyCount, 0, new Uint32Array([caption]));
        queue.writeBuffer(length, 0, new Uint32Array([count]));
        queue.writeBuffer(input, 0, embeddings.slice());
        if (plan.subgroup) plan.submit(condition);
        else return plan.submitBatches(condition, conditionEnds);
      });
      return features.subarray(0, caption * H);
    },
    async run(
      features: Float32Array,
      initialNoise: Float32Array,
      check = () => {},
      progress?: DenoisingProgress,
    ) {
      const caption = features.length / H;
      if (
        !caption ||
        caption % 32 ||
        caption > captionCapacity ||
        initialNoise.length !== image * 64 ||
        !features.every(Number.isFinite) ||
        !initialNoise.every(Number.isFinite)
      )
        throw new Error('Invalid Z-Image context or noise');
      return execute(xt, () => {
        if (imageCaption !== caption) {
          queue.writeBuffer(imageRope, 0, rotary(caption, padded, g));
          imageCaption = caption;
        }
        queue.writeBuffer(keyCount, 0, new Uint32Array([modelImage + caption]));
        queue.writeBuffer(context, 0, features.slice());
        queue.writeBuffer(xt, 0, initialNoise.slice());
        const submitStep = (i: number) => {
          queue.writeBuffer(step, 0, new Uint32Array([i]));
          plan.submit(
            denoise,
            progress
              ? () => {
                  if (busy) progress(i + 1, 1, 8, 1);
                }
              : undefined,
          );
        };
        if (plan.subgroup) {
          for (let i = 0; i < 8; i++) submitStep(i);
          return;
        }
        // Portable generation may run for minutes on a mobile GPU. Do not
        // queue all eight steps ahead of an abort or a lost device.
        return (async () => {
          for (let i = 0; i < 8; i++) {
            check();
            plan.assertActive();
            queue.writeBuffer(step, 0, new Uint32Array([i]));
            let completedLayers = 0;
            await plan.submitBatches(denoise, denoiseEnds, check, (batch) => {
              if (denoiseEnds[batch] === denoiseLayerEnds[completedLayers]) {
                completedLayers++;
                progress?.(i + 1, completedLayers, 8, denoiseLayerEnds.length);
              }
            });
          }
        })();
      });
    },
    dispose() {
      plan.dispose();
    },
  };
}

/** Eight Euler steps at the requested geometry (default 512 × 512). Borrows the device. */
export async function createZImageDenoiser(
  device: GPUDevice,
  checkpoint: TensorSource,
  tokens: number,
  progress: (message: string) => void = () => {},
  size?: ImageSize,
) {
  const weights = new ZImageWeights(device, (await openTensors(checkpoint)).slice);
  let preparing: KernelPlan | undefined;
  async function build(
    count: number,
    size: ImageSize | undefined,
    report: (message: string) => void,
  ) {
    const plan = new KernelPlan(device);
    preparing = plan;
    try {
      if (!device.features.has('shader-f16'))
        throw new Error('Z-Image Q4F16 requires FP16 shaders');
      return await prepare(plan, weights, count, report, size);
    } catch (error) {
      plan.dispose();
      weights.dispose();
      throw error;
    } finally {
      preparing = undefined;
    }
  }
  let active = await build(tokens, size, progress);
  return {
    get captionCapacity() {
      return active.captionCapacity;
    },
    get allocatedBytes() {
      return active.allocatedBytes;
    },
    get condition() {
      return active.condition;
    },
    get run() {
      return active.run;
    },
    async reconfigure(
      tokens: number,
      size: ImageSize,
      report: (message: string) => void = () => {},
    ) {
      weights.assertActive();
      if (preparing || active.busy) throw new Error('Z-Image session is busy');
      active.dispose();
      active = await build(tokens, size, report);
    },
    dispose() {
      preparing?.dispose();
      active.dispose();
      weights.dispose();
    },
  };
}
