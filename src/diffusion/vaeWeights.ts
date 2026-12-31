import { openTensors } from './tensors';
import type { KleinVaeWeights, ZImageVaeWeights } from './vae';

// Only expand small parameters on the CPU. Large filters stay in their original
// precision until the GPU packs them into the convolution layout.
export async function readVaeFloats(blob: Blob, dtype: 'BF16' | 'F32') {
  const bytes = await blob.arrayBuffer();
  if (dtype === 'F32') return new Float32Array(bytes);
  const bits = Uint32Array.from(new Uint16Array(bytes), (value) => value << 16);
  return new Float32Array(bits.buffer);
}

/** Read BFL Diffusers BF16 or Comfy FP32 weights by header, independent of file name. */
export async function readKleinVae(file: Blob) {
  const tensors = await openTensors(file);
  const dtype = tensors.dtype('bn.running_mean');
  if (dtype !== 'BF16' && dtype !== 'F32')
    throw new Error('Unexpected Klein VAE normalization dtype');
  const read = (name: string, shape: number[]) => tensors.slice(name, dtype, shape);
  const statistic = (name: string) => readVaeFloats(read('bn.running_' + name, [128]), dtype);
  const [mean, variance] = await Promise.all([statistic('mean'), statistic('var')]);
  const scale = variance.map((v) => Math.sqrt(v + 1e-4));
  if (!mean.every(Number.isFinite) || !variance.every((v) => Number.isFinite(v) && v >= 0))
    throw new Error('Invalid FLUX.2 VAE normalization');
  const constants = { mean: new Blob([mean]), scale: new Blob([scale]) };

  const collect = (encoder: boolean): KleinVaeWeights => ({
    ...constants,
    dtype,
    ...collectFilters(read, dtype === 'BF16', encoder ? 'encoder' : 'decoder'),
  });
  return { encoder: collect(true), decoder: collect(false) };
}

export async function readZImageVae(file: Blob): Promise<ZImageVaeWeights> {
  const { slice } = await openTensors(file);
  const filters = collectFilters((name, shape) => slice(name, 'BF16', shape), true, 'z-image');
  return { dtype: 'BF16', latentChannels: 16, ...filters };
}

function collectFilters(
  read: (name: string, shape: number[]) => Blob,
  diffusers: boolean,
  kind: 'encoder' | 'decoder' | 'z-image',
) {
  const encoder = kind === 'encoder';
  const prefix = encoder ? 'encoder.' : 'decoder.';
  const pair = (name: string, shape: number[], root = prefix) => ({
    weight: read(root + name + '.weight', shape),
    bias: read(root + name + '.bias', [shape[0]]),
  });
  const conv = (name: string, out: number, input: number, k = 3) => pair(name, [out, input, k, k]);
  const convolutions: ReturnType<typeof pair>[] = [];
  const norms: ReturnType<typeof pair>[] = [];
  const attention = diffusers
    ? ['to_q', 'to_k', 'to_v', 'to_out.0'].map((name) =>
        pair('mid_block.attentions.0.' + name, [512, 512]),
      )
    : ['q', 'k', 'v', 'proj_out'].map((name) => conv('mid.attn_1.' + name, 512, 512, 1));
  const block = (base: string, input: number, out: number) => {
    norms.push(pair(base + '.norm1', [input]), pair(base + '.norm2', [out]));
    convolutions.push(conv(base + '.conv1', out, input), conv(base + '.conv2', out, out));
    if (input !== out)
      convolutions.push(
        conv(base + (diffusers ? '.conv_shortcut' : '.nin_shortcut'), out, input, 1),
      );
  };
  const mid = () => {
    block(diffusers ? 'mid_block.resnets.0' : 'mid.block_1', 512, 512);
    norms.push(pair(diffusers ? 'mid_block.attentions.0.group_norm' : 'mid.attn_1.norm', [512]));
    block(diffusers ? 'mid_block.resnets.1' : 'mid.block_2', 512, 512);
  };
  const channels = [128, 256, 512, 512];
  const normOut = diffusers ? 'conv_norm_out' : 'norm_out';
  const quantRoot = diffusers ? '' : prefix;
  if (encoder) {
    convolutions.push(conv('conv_in', 128, 3));
    for (let i = 0; i < 4; i++) {
      const out = channels[i];
      const stage = diffusers ? 'down_blocks.' + i : 'down.' + i;
      const blocks = stage + (diffusers ? '.resnets.' : '.block.');
      block(blocks + '0', channels[Math.max(0, i - 1)], out);
      block(blocks + '1', out, out);
      if (i < 3)
        convolutions.push(
          conv(stage + (diffusers ? '.downsamplers.0.conv' : '.downsample.conv'), out, out),
        );
    }
    mid();
    norms.push(pair(normOut, [512]));
    convolutions.push(conv('conv_out', 64, 512), pair('quant_conv', [64, 64, 1, 1], quantRoot));
  } else {
    if (kind === 'z-image') convolutions.push(conv('conv_in', 512, 16));
    else
      convolutions.push(
        pair('post_quant_conv', [32, 32, 1, 1], quantRoot),
        conv('conv_in', 512, 32),
      );
    mid();
    // Diffusers numbers upsampling stages in execution order, Comfy by scale.
    for (let i = 3; i >= 0; i--) {
      const out = channels[i];
      const stage = diffusers ? 'up_blocks.' + (3 - i) : 'up.' + i;
      const blocks = stage + (diffusers ? '.resnets.' : '.block.');
      for (let j = 0; j < 3; j++)
        block(blocks + j, j === 0 ? channels[Math.min(3, i + 1)] : out, out);
      if (i > 0)
        convolutions.push(
          conv(stage + (diffusers ? '.upsamplers.0.conv' : '.upsample.conv'), out, out),
        );
    }
    norms.push(pair(normOut, [128]));
    convolutions.push(conv('conv_out', 3, 128));
  }
  return { attention, convolutions, norms };
}
