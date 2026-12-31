import type { TensorSource } from '../diffusion/tensors';
import { supportsSubgroupMatrix } from '../subgroupMatrix';
import type { DenoisingProgress } from '../diffusion/plan';
import { streamingAttention } from '../diffusion/attention';
import { attentionSoftmax, tileIndex } from '../diffusion/kernels';
import {
  KLEIN_MAX_REFERENCES,
  H,
  HEAD,
  HEADS,
  IMAGE,
  kleinGeometry,
  type KleinDimensions,
  TEXT,
  openKlein,
  rotaryTable,
  schedule,
} from './checkpoint';
import {
  residualProjection,
  gatedProjection,
  halfQkvProjection,
  modulate,
  prepareAttention,
} from './kernels';
import { KernelPlan, region, type Commands, type Region } from '../diffusion/plan';
import { KleinWeights } from './plan';

const fp16 = (k: number, packed: boolean) => `x1[${tileIndex('i', k, packed)}]=f16(x0[i]);`;
const width = 128;

const mods = [
  'double_stream_modulation_txt.lin',
  'double_stream_modulation_img.lin',
  'single_stream_modulation.lin',
  'final_layer.adaLN_modulation.1',
];
const modWidths = [6 * H, 6 * H, 3 * H, 2 * H];

// Only the target token count determines the four timesteps. Retain the
// projected vectors for one schedule and discard the much larger MLP weights.
async function modulation(plan: KleinWeights, tokens: number) {
  const sigmas = schedule(tokens);
  const time = plan.upload(
    Float32Array.from({ length: 4 * 256 }, (_, i) => {
      const angle = sigmas[i >> 8] * 1000 * 10000 ** (-(i % 128) / 128);
      return i % 256 < 128 ? Math.cos(angle) : Math.sin(angle);
    }).buffer,
  );
  const temporary = [time];
  const project = async (
    input: GPUBuffer,
    name: string,
    n: number,
    k: number,
    activate = false,
  ) => {
    const weight = await plan.expand(await plan.tensor(name, [n, k]));
    const output = plan.buffer(4 * n);
    const commands: Commands = [];
    await plan.bind(
      commands,
      `enable f16;
@group(0) @binding(0) var<storage,read> x:array<f32>;
@group(0) @binding(1) var<storage,read> w:array<f16>;
@group(0) @binding(2) var<storage,read_write> y:array<f32>;
var<workgroup> sums:array<vec4f,128>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_index) l:u32){
 var sum=vec4f(0);
 for(var i=l;i<${k}u;i+=128u){
   sum+=f32(w[g.x*${k}u+i])*vec4f(x[i],x[i+${k}u],x[i+${2 * k}u],x[i+${3 * k}u]);
 }
 sums[l]=sum;workgroupBarrier();
 for(var d=64u;d>0u;d/=2u){
  if(l<d){sums[l]+=sums[l+d];}workgroupBarrier();
 }
 if(l==0u){
  for(var t=0u;t<4u;t++){let v=sums[0][t];y[t*${n}u+g.x]=${activate ? 'v/(1.0+exp(-v))' : 'v'};}
 }
}`,
      [input, weight, output],
      n,
    );
    plan.submit(commands);
    plan.release(weight);
    return output;
  };
  const inner = await project(time, 'time_in.in_layer', H, 256, true);
  const vector = await project(inner, 'time_in.out_layer', H, H, true);
  temporary.push(inner, vector);
  const values: GPUBuffer[] = [];
  for (const [i, name] of mods.entries()) values.push(await project(vector, name, modWidths[i], H));
  for (const buffer of temporary) plan.release(buffer);
  return {
    tokens,
    sigmas,
    step: (step: number) =>
      values.map((b, i) => region(b, step * modWidths[i] * 4, modWidths[i] * 4)),
    release: () => values.forEach((buffer) => plan.release(buffer)),
  };
}

type StepModulation = Awaited<ReturnType<typeof modulation>>;

// Batch portable attention by heads, then by 64-row GEMM tiles when a single
// score matrix exceeds 256 MiB. Every query still sees all keys and values.
export function blockLayout(
  matrices: boolean,
  subgroups: boolean,
  allowHalf = false,
  referenceCount = 0,
  size?: KleinDimensions,
) {
  if (
    !Number.isInteger(referenceCount) ||
    referenceCount < 0 ||
    referenceCount > KLEIN_MAX_REFERENCES
  )
    throw new Error(`Expected 0 to ${KLEIN_MAX_REFERENCES} Klein references`);
  const streaming = matrices && subgroups;
  const half = streaming && allowHalf;
  const geometry = kleinGeometry(size);
  const valid = TEXT + geometry.tokens + referenceCount * geometry.referenceTokens;
  // Keep real tokens contiguous, then mask the tail in both attention paths.
  const sequence = Math.ceil(valid / 128) * 128;
  const finalRows = Math.ceil(geometry.tokens / 64) * 64;
  const budget = 256 * 2 ** 20;
  const scoreBytes = sequence ** 2 * 4;
  let headBatch = HEADS;
  while (headBatch > 1 && (HEADS % headBatch || headBatch * scoreBytes > budget)) headBatch--;
  const queryRows = Math.min(sequence, 64 * Math.floor(budget / (64 * sequence * 4)));
  const scoreElements = headBatch * queryRows * sequence;
  // Keep the unfused gate + up projection within the largest attention
  // binding. Two row batches can share the existing QKV scratch.
  const mlpRows = sequence * 6 * H > scoreElements ? sequence / 2 : sequence;
  const wideElements = streaming ? sequence * 3 * H : mlpRows * 6 * H;
  return {
    streaming,
    half,
    sequence,
    valid,
    geometry,
    finalRows,
    headBatch,
    queryRows,
    scoreElements,
    imageRows: sequence - TEXT,
    bindingBytes: Math.max(
      9 * H * H * 2,
      sequence * 4 * H * 2, // Combined attention and gated projection
      wideElements * (half ? 2 : 4),
      streaming ? 0 : scoreElements * 4,
    ),
    wideElements,
    mlpRows,
    deltaElements: streaming ? finalRows * width : sequence * H,
  };
}

export function validateReference(count: number, reference?: Float32Array, tokens = IMAGE) {
  if (!count) {
    if (reference !== undefined) throw new Error('Unexpected reference in text-only mode');
    return;
  }
  if (reference?.length !== count * tokens * width || !reference.every(Number.isFinite))
    throw new Error(`Expected finite [${count},${tokens},128] reference latents`);
}

function prepareAttentionPass(
  plan: KernelPlan,
  ops: Commands,
  layout: ReturnType<typeof blockLayout>,
  q: GPUBuffer,
  k: GPUBuffer,
  v: GPUBuffer,
  combined: GPUBuffer,
) {
  const { streaming, sequence, headBatch, queryRows, scoreElements } = layout;
  if (streaming)
    return (single: boolean) =>
      plan.bind(
        ops,
        streamingAttention(sequence, layout.valid, (single ? 4 : 1) * H),
        [q, k, v, combined],
        sequence / 16,
        HEADS,
      );
  const scores = plan.buffer(scoreElements);
  const probabilities = plan.buffer(scoreElements, 2);
  const attended = plan.buffer(sequence * H);
  const softmax = attentionSoftmax(sequence, HEAD, layout.valid);
  return async (single: boolean) => {
    for (let first = 0; first < HEADS; first += headBatch) {
      const heads = (buffer: GPUBuffer, start = 0, rows = sequence, bytes = 2) =>
        region(buffer, (first * sequence + start) * HEAD * bytes, headBatch * rows * HEAD * bytes);
      for (let start = 0; start < sequence; start += queryRows) {
        const rows = Math.min(queryRows, sequence - start);
        await plan.product(
          ops,
          rows,
          sequence,
          HEAD,
          heads(q, start, rows),
          heads(k),
          scores,
          headBatch,
        );
        await plan.bind(ops, softmax, [scores, probabilities], rows * headBatch);
        await plan.product(
          ops,
          rows,
          HEAD,
          sequence,
          probabilities,
          heads(v),
          heads(attended, start, rows, 4),
          headBatch,
        );
      }
    }
    await plan.point(
      ops,
      ['f32', 'f16'],
      sequence * H,
      `
      let row=i/${H}u;
      let c=i%${H}u;
      x1[${tileIndex(`row*${single ? 4 * H : H}u+c`, single ? 4 * H : H, plan.subgroup)}]=f16(x0[(c/128u*${sequence}u+row)*128u+c%128u]);`,
      [attended, combined],
    );
  };
}

async function prepareBlocks(
  plan: KernelPlan,
  model: KleinWeights,
  layout: ReturnType<typeof blockLayout>,
  state: GPUBuffer,
  modulationBuffers: GPUBuffer[],
  progress: (s: string) => void,
) {
  const ops = plan.deferredCommands();
  const { streaming, half, sequence } = layout;
  const norm = plan.buffer(sequence * H, 2);
  const wide = plan.buffer(layout.wideElements, half ? 2 : 4);
  const combined = plan.buffer(sequence * 4 * H, 2);
  const delta = plan.buffer(layout.deltaElements);
  const rope = plan.upload(rotaryTable(sequence, layout.geometry).buffer);
  const [q, k, v] = Array.from({ length: 3 }, () => plan.buffer(sequence * H, 2));
  const attention = prepareAttentionPass(plan, ops, layout, q, k, v, combined);
  const projectQkv = (rows: number, weights: Region) => {
    if (!half) return plan.product(ops, rows, 3 * H, H, norm, weights, wide);
    const shader = halfQkvProjection(rows);
    return plan.bind(ops, shader.code, [norm, weights, wide], shader.x, shader.y);
  };
  const qkv = async (name: string, stream: 'txt' | 'img' | 'single', rows: number) => {
    const qs = await model.weight(name + '.norm.query_norm', HEAD);
    const ks = await model.weight(name + '.norm.key_norm', HEAD);
    await plan.bind(
      ops,
      prepareAttention(stream, streaming, half, sequence),
      [wide, qs, ks, rope, q, k, v],
      rows,
      HEADS,
    );
  };
  const mlp = async (rows: number, single: boolean, weights: Region) => {
    if (streaming) {
      const shader = gatedProjection(rows, single, half);
      return plan.bind(ops, shader.code, [norm, weights, combined], shader.x, shader.y);
    }
    const stride = (single ? 4 : 3) * H;
    for (let start = 0; start < rows; start += layout.mlpRows) {
      const count = Math.min(layout.mlpRows, rows - start);
      const src = region(norm, start * H * 2, count * H * 2);
      const dst = region(combined, start * stride * 2, count * stride * 2);
      await plan.product(ops, count, 6 * H, H, src, weights, wide);
      await plan.point(
        ops,
        ['f32', 'f16'],
        count * 3 * H,
        `
   let t=i/${3 * H}u;
   let c=i%${3 * H}u;
   let a=t*${6 * H}u+c;
   let x=x0[a];
   x1[${tileIndex(`t*${stride}u+c+${single ? H : 0}u`, stride, plan.subgroup)}]=f16(x/(1.0+exp(-x))*x0[a+${3 * H}u]);`,
        [wide, dst],
      );
    }
  };
  const projectResidual = async (
    name: string,
    rows: number,
    k: number,
    x: Region,
    dst: Region,
    mod: Region,
    second = false,
  ) => {
    const weights = await model.weight(name, H, k, true);
    if (streaming) {
      const shader = residualProjection(rows, k, second, half);
      return plan.bind(ops, shader.code, [x, weights, dst, mod], shader.x, shader.y);
    }
    await plan.product(ops, rows, H, k, x, weights, delta);
    return plan.point(
      ops,
      ['f32', 'f32', 'f32'],
      rows * H,
      `x2[i]+=x0[i]*x1[${(second ? 5 : 2) * H}u+i%${H}u];`,
      [delta, mod, dst],
    );
  };
  const streams = [
    { key: 'txt', rows: TEXT, offset: 0, mod: modulationBuffers[0] },
    { key: 'img', rows: layout.imageRows, offset: TEXT, mod: modulationBuffers[1] },
  ] as const;
  const stateView = (offset: number, rows: number) => region(state, offset * H * 4, rows * H * 4);
  for (let i = 0; i < 5; i++) {
    progress(`Double block ${i + 1} of 5`);
    for (const { key, rows, offset, mod } of streams) {
      const name = `double_blocks.${i}.${key}_attn`;
      await plan.bind(
        ops,
        modulate(false, plan.subgroup),
        [stateView(offset, rows), mod, norm],
        rows,
      );
      await projectQkv(rows, await model.weight(name + '.qkv', 3 * H, H, true));
      await qkv(name, key, rows);
    }
    await attention(false);
    // Both streams must consume the attention result before combined is reused for MLP.
    for (const { key, rows, offset, mod } of streams) {
      await projectResidual(
        `double_blocks.${i}.${key}_attn.proj`,
        rows,
        H,
        region(combined, offset * H * 2, rows * H * 2),
        stateView(offset, rows),
        mod,
      );
    }
    for (const { key, rows, offset, mod } of streams) {
      const name = `double_blocks.${i}.${key}_mlp`;
      await plan.bind(
        ops,
        modulate(true, plan.subgroup),
        [stateView(offset, rows), mod, norm],
        rows,
      );
      await mlp(rows, false, await model.weight(name + '.0', 6 * H, H, true));
      await projectResidual(name + '.2', rows, 3 * H, combined, stateView(offset, rows), mod, true);
    }
  }
  for (let i = 0; i < 20; i++) {
    progress(`Single block ${i + 1} of 20`);
    const name = 'single_blocks.' + i;
    await plan.bind(
      ops,
      modulate(false, plan.subgroup),
      [state, modulationBuffers[2], norm],
      sequence,
    );
    const weight = await model.weight(name + '.linear1', 9 * H, H, true);
    // The checkpoint concatenates QKV, gate and up on tile boundaries.
    // Split views avoid copying weights and keep QKV scratch reusable.
    const qkvBytes = 3 * H * H * 2;
    await projectQkv(sequence, region(weight, 0, qkvBytes));
    await qkv(name, 'single', sequence);
    await attention(true);
    await mlp(sequence, true, region(weight, qkvBytes, 2 * qkvBytes));
    await projectResidual(
      name + '.linear2',
      sequence,
      4 * H,
      combined,
      state,
      modulationBuffers[2],
    );
  }
  await plan.bind(
    ops,
    modulate(false, plan.subgroup),
    [stateView(TEXT, layout.finalRows), modulationBuffers[3], norm],
    layout.finalRows,
  );
  await plan.product(
    ops,
    layout.finalRows,
    width,
    H,
    norm,
    await model.weight('final_layer.linear', width, H),
    delta,
  );
  return { ops, delta };
}

export interface KleinOptions {
  size?: KleinDimensions;
  /** Number of ordered reference images, from zero (default) to four. */
  referenceCount?: number;
  /** Prefer FP16 accumulation in the block projections when supported. Defaults to FP32. */
  fp16Accumulation?: boolean;
  progress?: (stage: string) => void;
}

async function build(
  plan: KernelPlan,
  model: KleinWeights,
  options: KleinOptions,
  previous?: StepModulation,
) {
  const { features, adapterInfo } = plan.device;
  const referenceCount = options.referenceCount ?? 0;
  const layout = blockLayout(
    plan.subgroup,
    features.has('subgroups'),
    options.fp16Accumulation &&
      supportsSubgroupMatrix(features, adapterInfo, {
        accumulator: 'f16',
        requireSubgroups: false,
      }),
    referenceCount,
    options.size,
  );
  const { limits } = plan.device;
  if (
    limits.maxStorageBufferBindingSize < layout.bindingBytes ||
    limits.maxBufferSize < layout.bindingBytes
  )
    throw new Error(`Klein requires ${layout.bindingBytes / 2 ** 20} MiB storage bindings`);
  const progress = options.progress ?? (() => {});
  const { tokens, referenceTokens } = layout.geometry;
  const latentSize = tokens * width;
  if (previous && previous.tokens !== tokens) previous.release();
  const stepModulation = previous?.tokens === tokens ? previous : await modulation(model, tokens);
  const { sigmas } = stepModulation;
  const mods = modWidths.map((n) => plan.buffer(n));
  const state = plan.buffer(layout.sequence * H);
  const imageElements = layout.imageRows * width;
  const latent = plan.buffer(latentSize);
  const sourceElements = referenceCount * referenceTokens * width;
  const source = sourceElements ? plan.buffer(sourceElements) : undefined;
  const packed = plan.buffer(imageElements, 2);
  const prompt = plan.buffer(TEXT * 7680);
  const promptHalf = plan.buffer(TEXT * 7680, 2);
  const text = plan.buffer(TEXT * H);
  const encode = plan.deferredCommands();
  await plan.point(encode, ['f32', 'f16'], TEXT * 7680, fp16(7680, plan.subgroup), [
    prompt,
    promptHalf,
  ]);
  await plan.product(
    encode,
    TEXT,
    H,
    7680,
    promptHalf,
    await model.weight('txt_in', H, 7680),
    text,
  );
  // Keep the clean references in order after the target.
  // Only the target prefix changes between Euler steps.
  if (source)
    await plan.point(
      encode,
      ['f32', 'f16'],
      sourceElements,
      `x1[${tileIndex(`i+${latentSize}u`, width, plan.subgroup)}]=f16(x0[i]);`,
      [source, packed],
    );
  const imageWeight = await model.weight('img_in', H, width);
  const blocks = await prepareBlocks(plan, model, layout, state, mods, progress);
  await plan.finishBindings();
  const steps: Commands[] = [];
  for (let i = 0; i < 4; i++) {
    const ops: Commands = [];
    const modulation = stepModulation.step(i);
    for (const [j, src] of modulation.entries())
      await plan.point(ops, ['f32', 'f32'], modWidths[j], 'x1[i]=x0[i];', [src, mods[j]]);
    await plan.point(ops, ['f32', 'f32'], TEXT * H, 'x1[i]=x0[i];', [text, state]);
    await plan.point(ops, ['f32', 'f16'], latentSize, fp16(width, plan.subgroup), [latent, packed]);
    await plan.product(
      ops,
      layout.imageRows,
      H,
      width,
      packed,
      imageWeight,
      region(state, TEXT * H * 4, layout.imageRows * H * 4),
    );
    ops.push(...blocks.ops);
    await plan.point(
      ops,
      ['f32', 'f32'],
      latentSize,
      `x1[i]+=x0[i]*(${sigmas[i + 1] - sigmas[i]});`,
      [blocks.delta, latent],
    );
    steps.push(ops);
  }
  let busy = false;
  return {
    stepModulation,
    referenceCount,
    geometry: layout.geometry,
    backend: plan.subgroup ? 'subgroup-matrix' : 'tiled-f16',
    projectionAccumulator: layout.half ? 'f16' : 'f32',
    allocatedBytes: plan.allocatedBytes + model.allocatedBytes,
    get busy() {
      return busy;
    },
    async run(
      embedding: Float32Array,
      noise: Float32Array,
      reference?: Float32Array,
      progress?: DenoisingProgress,
    ) {
      plan.assertActive();
      if (busy) throw new Error('Klein session is busy');
      if (embedding.length !== TEXT * 7680 || noise.length !== latentSize)
        throw new Error('Invalid Klein input dimensions');
      validateReference(referenceCount, reference, referenceTokens);
      busy = true;
      try {
        const queue = plan.device.queue;
        queue.writeBuffer(prompt, 0, embedding.buffer, embedding.byteOffset, embedding.byteLength);
        queue.writeBuffer(latent, 0, noise.buffer, noise.byteOffset, noise.byteLength);
        if (source && reference)
          queue.writeBuffer(
            source,
            0,
            reference.buffer,
            reference.byteOffset,
            reference.byteLength,
          );
        plan.submit(encode);
        for (const [index, ops] of steps.entries())
          plan.submit(
            ops,
            progress
              ? () => {
                  if (busy) progress(index + 1, 1, steps.length, 1);
                }
              : undefined,
          );
        const out = new Float32Array(await plan.read(latent));
        plan.assertActive();
        if (!out.every(Number.isFinite)) throw new Error('Nonfinite Klein output');
        return out;
      } finally {
        busy = false;
      }
    },
    dispose() {
      plan.dispose();
    },
  };
}

/**
 * FLUX.2 Klein denoiser with one active image geometry. Pass [512,7680] Qwen activations and
 * [targetTokens,128] noise to run(). Returns packed target latents.
 * Edits take ordered, normalized [referenceCount,referenceTokens,128] VAE latents as the third argument.
 * Run and reconfigure serially. Reconfiguration invalidates the previous run function.
 * Dispose after use. The device is borrowed.
 */
export async function createKleinDenoiser(
  device: GPUDevice,
  file: TensorSource,
  options: KleinOptions = {},
) {
  if (!device.features.has('shader-f16')) throw new Error('Klein requires shader-f16');
  const model = new KleinWeights(device, await openKlein(file));
  let preparing: KernelPlan | undefined;
  const prepare = async (configuration: KleinOptions, previous?: StepModulation) => {
    const plan = new KernelPlan(device);
    preparing = plan;
    try {
      return await build(plan, model, configuration, previous);
    } catch (error) {
      plan.dispose();
      model.dispose();
      throw error;
    } finally {
      preparing = undefined;
    }
  };
  let active = await prepare(options);
  return {
    backend: active.backend,
    projectionAccumulator: active.projectionAccumulator,
    get referenceCount() {
      return active.referenceCount;
    },
    get geometry() {
      return active.geometry;
    },
    get allocatedBytes() {
      return active.allocatedBytes;
    },
    get run() {
      return active.run;
    },
    async reconfigure(referenceCount: number, size: KleinDimensions) {
      model.assertActive();
      if (preparing || active.busy) throw new Error('Klein session is busy');
      // Free old activations before allocating the new grid. The next plan
      // binds the same expanded tensors, even when the reference count changes.
      active.dispose();
      active = await prepare({ ...options, referenceCount, size }, active.stepModulation);
    },
    dispose() {
      preparing?.dispose();
      active.dispose();
      model.dispose();
    },
  };
}
