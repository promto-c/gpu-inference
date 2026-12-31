import { checkImageSize, defaultImageSize, type ImageSize } from './geometry';
import { zImageGeometry } from '../zImage/geometry';
import { readVaeFloats, readZImageVae } from './vaeWeights';
import { KernelPlan, region, type Commands } from './plan';
import { attentionSoftmax, gemm } from './kernels';
import {
  type ConvOutput,
  convolution,
  combineMoments,
  packFilter,
  prepareImage,
  unpackLatent,
  packLatent,
  rowStride,
  portableConvolution,
} from './vaeKernels';

interface Affine {
  weight: Blob;
  bias: Blob;
}
export interface KleinVaeWeights {
  /** Storage precision of affine weights and biases. Mean and scale are always FP32. */
  dtype: 'F32' | 'BF16';
  scale: Blob;
  mean: Blob;
  convolutions: readonly Affine[];
  norms: readonly Affine[];
  attention: readonly Affine[];
}

export type ZImageVaeWeights = Omit<KleinVaeWeights, 'scale' | 'mean'> & { latentChannels: 16 };
type VaeWeights = KleinVaeWeights | ZImageVaeWeights;

interface Filter extends Affine {
  inputs: number;
  outputs: number;
  size: 1 | 3;
}

// Check every tensor before allocating any device memory.
export function vaeLayout(weights: VaeWeights, encoder = false) {
  const { dtype } = weights;
  const bytes = dtype === 'BF16' ? 2 : 4;
  let convIndex = 0,
    normIndex = 0;
  const filter = (p: Affine | undefined, inputs: number, outputs: number, size: 1 | 3): Filter => {
    if (
      !p ||
      p.weight.size !== bytes * inputs * outputs * size * size ||
      p.bias.size !== bytes * outputs
    )
      throw new Error('Invalid VAE projection or norm');
    return { ...p, inputs, outputs, size };
  };
  const normalization =
    'latentChannels' in weights ? undefined : { mean: weights.mean, scale: weights.scale };
  if (!normalization && encoder) throw new Error('Z-Image VAE only supports decoding');
  if (
    (normalization && (normalization.mean.size !== 512 || normalization.scale.size !== 512)) ||
    weights.attention.length !== 4
  )
    throw new Error('Invalid VAE constants');
  const conv = (inputs: number, outputs: number, size: 1 | 3 = 3) =>
    filter(weights.convolutions[convIndex++], inputs, outputs, size);
  const norm = (channels: number) => filter(weights.norms[normIndex++], 1, channels, 1);
  const post = encoder || !normalization ? undefined : conv(32, 32, 1);
  const input = encoder ? conv(3, 128) : conv(normalization ? 32 : 16, 512);
  const projections = Array.from(weights.attention, (p) => filter(p, 512, 512, 1));
  let channels = input.outputs;
  // The mid block has attention between its two residual blocks.
  // Each of the four up blocks has three residual blocks.
  const stages = (encoder ? [128, 256, 512, 512, 512] : [512, 512, 512, 256, 128]).map(
    (out, stage) => {
      const mid = stage === (encoder ? 4 : 0);
      const blocks = Array.from({ length: encoder || mid ? 2 : 3 }, (_, index) => {
        const first = conv(channels, out);
        const second = conv(out, out);
        const shortcut = channels !== out ? conv(channels, out, 1) : undefined;
        const before = norm(channels);
        const after = norm(out);
        const attention = mid && index === 0 ? norm(out) : undefined;
        channels = out;
        return { first, second, shortcut, before, after, attention };
      });
      return {
        blocks,
        downsample: encoder && stage < 3 ? conv(out, out) : undefined,
        upsample: !encoder && stage > 0 && stage < 4 ? conv(out, out) : undefined,
      };
    },
  );
  const finalNorm = norm(channels);
  const output = conv(channels, encoder ? 64 : 3);
  const quant = encoder ? conv(64, 64, 1) : undefined;
  if (convIndex !== weights.convolutions.length || normIndex !== weights.norms.length)
    throw new Error('Unexpected VAE layer count');
  return {
    dtype,
    normalization,
    post,
    quant,
    input,
    projections,
    stages,
    finalNorm,
    output,
  };
}

// A channel-major image has a padded row pitch for 64-pixel matrix tiles.
// Padded pixels are excluded from normalization and attention.
export function vaeWorkspace(size: ImageSize, encoder: boolean, bindingLimit = 2 ** 30) {
  checkImageSize(size);
  const { width, height } = size;
  // When the full state exceeds the budget, divide the largest two scales along channel
  // boundaries. A 2048² image fits 64 full-resolution FP32 channels
  // per GiB, or 256 at half resolution. The other scales stay contiguous.
  // Convolution needs at most four inputs plus weights, output, bias and sums.
  const stateBytes = rowStride(width) * height * (encoder ? 128 : 256) * 4;
  // Each stride-two convolution gathers nine FP16 taps per output pixel.
  // Pack smaller input groups independently of the destination channels.
  const downBytes = encoder ? rowStride(width / 2) * (height / 2) * 128 * 9 * 2 : 0;
  const split = Math.max(stateBytes, downBytes) > Math.min(bindingLimit, 2 ** 30);
  const channelsPerBuffer = split ? [64, 256, 512, 512] : [512, 512, 512, 512];
  const downParts = split ? [4, 2, 1] : [1, 1, 1];
  const state: number[] = [],
    work: number[] = [],
    packed: number[] = [];
  const reserve = (buffers: number[], elements: number, parts = 1) => {
    for (let part = 0; part < parts; part++)
      buffers[part] = Math.max(buffers[part] ?? 0, elements / parts);
  };
  for (let i = 0; i < 4; i++) {
    const w = width / 2 ** i,
      h = height / 2 ** i,
      pitch = rowStride(w);
    const channels = [128, 256, 512, 512][i];
    const peak = encoder ? channels : Math.min(512, channels * 2);
    const parts = Math.ceil(peak / channelsPerBuffer[i]);
    reserve(state, pitch * h * peak, parts);
    reserve(work, pitch * h * channels, Math.ceil(channels / channelsPerBuffer[i]));
    reserve(packed, (pitch + 2) * (h + 2) * peak, parts);
    if (encoder && i < 3) reserve(packed, rowStride(w / 2) * (h / 2) * channels * 9, downParts[i]);
  }
  const tokens = Math.ceil((width * height) / 64 / 128) * 128;
  const batch = Math.min(tokens, 2048);
  reserve(work, batch * tokens);
  reserve(packed, batch * tokens);
  const bindingBytes = Math.max(
    Math.max(...state) * 4,
    Math.max(...work) * 4,
    Math.max(...packed) * 2,
  );
  return { state, work, packed, channelsPerBuffer, downParts, tokens, batch, bindingBytes };
}

async function prepare(
  plan: KernelPlan,
  weights: ReturnType<typeof vaeLayout>,
  size: ImageSize,
  workspace: ReturnType<typeof vaeWorkspace>,
) {
  const encoder = !!weights.quant;
  const ops = plan.deferredCommands();
  const pixels = size.width * size.height;
  const { normalization } = weights;
  const latent = plan.buffer(pixels / (normalization ? 2 : 4));
  const state = workspace.state.map((n) => plan.buffer(n));
  const work = workspace.work.map((n) => plan.buffer(n));
  const packed = workspace.packed.map((n) => plan.buffer(n, 2));
  const partials = plan.buffer(rowStride(size.width) * size.height);
  const stats = plan.buffer(32 * 2);
  const rgb = plan.buffer(pixels * 3);
  const uploadRaw = async (blob: Blob) => plan.upload(await blob.arrayBuffer());
  const upload = async (blob: Blob) =>
    plan.upload((await readVaeFloats(blob, weights.dtype)).buffer);
  let width = encoder ? size.width : size.width / 8;
  let height = encoder ? size.height : size.height / 8;
  let level = encoder ? 0 : 3;
  const channelsPerBuffer = () => workspace.channelsPerBuffer[level];
  const matrices = plan.subgroup && plan.device.features.has('subgroups');

  async function conv(
    params: Filter,
    dst: GPUBuffer[],
    mode: ConvOutput,
    shortcutBias?: Blob,
    downParts = 0,
  ) {
    const { outputs, size } = params;
    const inputs = Math.max(16, params.inputs);
    const raw = await uploadRaw(params.weight);
    const count = inputs * Math.max(outputs, 16) * size * size;
    const filter = plan.buffer(count, 2);
    const setup: Commands = [];
    await plan.point(
      setup,
      [weights.dtype === 'BF16' ? 'u32' : 'f32', 'f16'],
      count,
      packFilter(inputs, outputs, size, params.inputs, weights.dtype),
      [raw, filter],
    );
    plan.submit(setup);
    plan.release(raw);
    const limit = channelsPerBuffer();
    const shader = matrices
      ? convolution(width, inputs, outputs, size, mode, height, downParts, limit)
      : portableConvolution(width, height, inputs, outputs, size, mode, downParts, limit);
    let biasBuffer: GPUBuffer | undefined;
    if (mode !== 'plain') {
      const bias = await readVaeFloats(params.bias, weights.dtype);
      if (shortcutBias) {
        const extra = await readVaeFloats(shortcutBias, weights.dtype);
        for (let i = 0; i < outputs; i++) bias[i] += extra[i];
      }
      biasBuffer = plan.upload(bias.buffer);
    }
    const sources = packed.slice(0, downParts || Math.ceil(inputs / limit));
    const parts = Math.ceil(outputs / limit);
    // Each output dispatch sees every input channel. Restrict its filter,
    // bias and normalization sums to the matching range of output groups.
    for (let i = 0; i < parts; i++) {
      const slice = (buffer: GPUBuffer, bytes = buffer.size) =>
        parts === 1 ? buffer : region(buffer, (bytes / parts) * i, bytes / parts);
      const buffers = [...sources, slice(filter), dst[i]];
      if (biasBuffer)
        buffers.push(slice(biasBuffer), slice(partials, rowStride(width) * height * 4));
      await plan.bind(ops, shader.code, buffers, shader.x, shader.y, shader.z);
    }
  }
  async function normalize(src: GPUBuffer[], params: Filter, attention = false) {
    const channels = params.outputs;
    await plan.bind(ops, combineMoments(width, channels, height), [partials, stats], 32);
    const weight = await upload(params.weight);
    const bias = await upload(params.bias);
    const partChannels = Math.min(channels, channelsPerBuffer());
    for (let i = 0; i < channels / partChannels; i++) {
      const { count, body } = prepareImage(
        width,
        channels,
        attention ? 'attention' : 'silu',
        height,
        partChannels,
        i * partChannels,
      );
      await plan.point(ops, ['vec4f', 'vec2f', 'vec4f', 'vec4f', 'vec4h'], count, body, [
        src[i],
        stats,
        weight,
        bias,
        packed[i],
      ]);
    }
  }

  async function attention(norm: Filter) {
    await normalize(state, norm, true);
    const { tokens, batch } = workspace;
    const count = tokens * 512;
    const stride = rowStride(width);
    const area = stride * height;
    const q = plan.buffer(count, 2),
      k = plan.buffer(count, 2),
      v = plan.buffer(count, 2);
    for (const [index, dst] of [q, k, v].entries()) {
      const projection = weights.projections[index];
      await conv(projection, work, 'plain');
      const bias = await upload(projection.bias);
      await plan.point(
        ops,
        ['f32', 'f32', 'f16'],
        count,
        `
        let c=i%512u;let p=i/512u;
        let dst=${index === 2 ? `c*${tokens}u+p` : 'i'};
        if(p>=${width * height}u){x2[dst]=0.0h;continue;}
        let pixel=p/${width}u*${stride}u+p%${width}u;
        let src=(c/16u*${area}u+pixel)*16u+c%16u;
        x2[dst]=f16(x0[src]+x1[c]);`,
        [work[0], bias, dst],
      );
    }
    // Recycle convolution scratch in query batches. Every row attends to
    // every real key, including across batch boundaries.
    const result = plan.buffer(count);
    const softmax = attentionSoftmax(tokens, 512, width * height);
    for (let start = 0; start < tokens; start += batch) {
      const rows = Math.min(batch, tokens - start);
      const scores = gemm(rows, tokens, 512, matrices, false);
      await plan.bind(
        ops,
        scores.code,
        [region(q, start * 512 * 2, rows * 512 * 2), k, work[0]],
        scores.x,
        scores.y,
      );
      await plan.bind(ops, softmax, [work[0], packed[0]], rows);
      const apply = gemm(rows, 512, tokens, matrices, false);
      await plan.bind(
        ops,
        apply.code,
        [packed[0], v, region(result, start * 512 * 4, rows * 512 * 4)],
        apply.x,
        apply.y,
      );
    }
    await plan.point(
      ops,
      ['f32', 'f16'],
      area * 512,
      `
      let c=i/${area * 16}u*16u+i%16u;
      let p=i/16u%${area}u;
      let x=p%${stride}u;
      if(x>=${width}u){x1[i]=0.0h;continue;}
      x1[i]=f16(x0[(p/${stride}u*${width}u+x)*512u+c]);`,
      [result, packed[0]],
    );
    await conv(weights.projections[3], state, 'residual');
  }

  const post = weights.post;
  const pitch = rowStride(width) + 2;
  if (post && normalization) {
    await plan.point(
      ops,
      ['f32', 'f32', 'f32', 'f32', 'f32', 'f16'],
      pitch * (height + 2) * 32,
      unpackLatent(width, height),
      [
        latent,
        await uploadRaw(normalization.scale),
        await uploadRaw(normalization.mean),
        await upload(post.weight),
        await upload(post.bias),
        packed[0],
      ],
    );
  } else if (!encoder) {
    // Z-Image packs 2x2 patches in (row, column, channel) order. Its
    // decoder uses a scalar shift and scale, without a post-quant conv.
    await plan.point(
      ops,
      ['f32', 'f16'],
      pitch * (height + 2) * 16,
      `
      let p=i/16u;
      let x=p%${pitch}u-1u;let y=p/${pitch}u-1u;
      if(x>=${width}u||y>=${height}u){x1[i]=0.0h;continue;}
      let patchBase=(y/2u*${width / 2}u+x/2u)*64u;
      let offset=(y%2u*2u+x%2u)*16u+i%16u;
      x1[i]=f16(x0[patchBase+offset]/0.3611+0.1159);`,
      [latent, packed[0]],
    );
  } else {
    await plan.point(
      ops,
      ['f32', 'f16'],
      pitch * (height + 2) * 16,
      `
      let p=i/16u;let c=i%16u;
      let x=p%${pitch}u-1u;let y=p/${pitch}u-1u;
      var value=0.0;
      if(x<${width}u && y<${height}u && c<3u){value=x0[c*${pixels}u+y*${width}u+x];}
      x1[i]=f16(value);`,
      [rgb, packed[0]],
    );
  }
  await conv(weights.input, state, 'normalize');
  for (const { blocks, upsample, downsample } of weights.stages) {
    for (const block of blocks) {
      await normalize(state, block.before);
      await conv(block.first, work, 'normalize');
      if (block.shortcut) {
        const channels = Math.min(block.shortcut.inputs, channelsPerBuffer());
        for (let i = 0; i < block.shortcut.inputs / channels; i++) {
          await plan.point(
            ops,
            ['vec4f', 'vec4h'],
            (rowStride(width) * height * channels) / 4,
            'x1[i]=vec4h(x0[i]);',
            [state[i], packed[i]],
          );
        }
        await conv(block.shortcut, state, 'plain');
      }
      await normalize(work, block.after);
      await conv(block.second, state, 'residual', block.shortcut?.bias);
      if (block.attention) await attention(block.attention);
    }
    const resize = upsample ?? downsample;
    if (resize) {
      const sourceBytes = rowStride(width) * height * 4;
      const sourceLimit = channelsPerBuffer();
      const downParts = downsample ? workspace.downParts[level] : 0;
      level += upsample ? -1 : 1;
      width *= upsample ? 2 : 0.5;
      height *= upsample ? 2 : 0.5;
      const channels = downParts
        ? resize.inputs / downParts
        : Math.min(resize.inputs, channelsPerBuffer());
      const prep = prepareImage(width, channels, upsample ? 'resize' : 'down', height);
      for (let i = 0; i < resize.inputs / channels; i++) {
        const first = i * channels;
        const src = region(
          state[Math.floor(first / sourceLimit)],
          (first % sourceLimit) * sourceBytes,
          channels * sourceBytes,
        );
        await plan.point(ops, ['vec4f', 'vec4h'], prep.count, prep.body, [src, packed[i]]);
      }
      await conv(resize, state, 'normalize', undefined, downParts);
    }
  }
  await normalize(state, weights.finalNorm);
  await conv(weights.output, work, 'plain');
  const bias = await upload(weights.output.bias);
  const quant = weights.quant;
  if (quant && normalization) {
    await plan.point(
      ops,
      ['f32', 'f32', 'f32', 'f32', 'f32', 'f32', 'f32'],
      pixels / 2,
      packLatent(width, height),
      [
        work[0],
        bias,
        await upload(quant.weight),
        await upload(quant.bias),
        await uploadRaw(normalization.mean),
        await uploadRaw(normalization.scale),
        latent,
      ],
    );
  } else {
    await plan.point(
      ops,
      ['f32', 'f32', 'f32'],
      pixels * 3,
      `
    let p=i/3u;
    let pixel=p/${width}u*${rowStride(width)}u+p%${width}u;
    x2[i]=(x0[pixel*16u+i%3u]+x1[i%3u])*0.5+0.5;`,
      [work[0], bias, rgb],
    );
  }
  await plan.finishBindings();
  const portableEnds = matrices ? [] : ops.map((_, index) => index + 1);
  const src = encoder ? rgb : latent;
  const dst = encoder ? latent : rgb;
  let busy = false;
  return {
    allocatedBytes: plan.allocatedBytes,
    async run(input: Float32Array) {
      plan.assertActive();
      if (busy) throw new Error('VAE is busy');
      if (input.byteLength !== src.size) throw new Error('Invalid VAE input size');
      busy = true;
      try {
        plan.device.queue.writeBuffer(src, 0, input.buffer, input.byteOffset, input.byteLength);
        // Bound submissions on portable drivers; a large VAE submit can
        // complete without an error but return corrupt pixels on mobile.
        if (matrices) plan.submit(ops);
        else await plan.submitBatches(ops, portableEnds);
        const values = new Float32Array(await plan.read(dst));
        plan.assertActive();
        for (let i = 0; i < values.length; i++) {
          if (!Number.isFinite(values[i])) throw new Error('Nonfinite VAE result');
          if (!encoder) values[i] = Math.max(0, Math.min(1, values[i]));
        }
        return values;
      } finally {
        busy = false;
      }
    },
    dispose: () => plan.dispose(),
  };
}

/** Peak workspace binding after partitioning. Compare with the available
 * limit, since even the smallest supported parts may exceed it. */
export function vaeBindingBytes(size: ImageSize, encoder = false, bindingLimit?: number) {
  return vaeWorkspace(size, encoder, bindingLimit).bindingBytes;
}

async function createVae(
  device: GPUDevice,
  weights: VaeWeights,
  encoder: boolean,
  size?: ImageSize,
) {
  const geometry = size ?? defaultImageSize;
  checkImageSize(geometry);
  const layout = vaeLayout(weights, encoder);
  const plan = new KernelPlan(device);
  try {
    const limit = Math.min(device.limits.maxStorageBufferBindingSize, device.limits.maxBufferSize);
    const workspace = vaeWorkspace(geometry, encoder, limit);
    if (limit < workspace.bindingBytes)
      throw new Error(
        `VAE needs ${Math.ceil(workspace.bindingBytes / 2 ** 20)} MiB storage bindings for this size`,
      );
    return await prepare(plan, layout, geometry, workspace);
  } catch (e) {
    plan.dispose();
    throw e;
  }
}
export function createKleinVaeDecoder(
  device: GPUDevice,
  weights: KleinVaeWeights,
  size?: ImageSize,
) {
  return createVae(device, weights, false, size);
}
export function createKleinVaeEncoder(
  device: GPUDevice,
  weights: KleinVaeWeights,
  size?: ImageSize,
) {
  return createVae(device, weights, true, size);
}

export async function createZImageVaeDecoder(device: GPUDevice, file: Blob, size?: ImageSize) {
  const geometry = zImageGeometry(size);
  return createVae(device, await readZImageVae(file), false, geometry);
}
