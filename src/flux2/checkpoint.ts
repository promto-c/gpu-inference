import { checkImageSize, defaultImageSize, type ImageSize } from '../diffusion/geometry';
import { openTensors, type Dtype, type TensorBytes, type TensorSource } from '../diffusion/tensors';

/** FLUX.2 Klein 4B geometry, batch one. */
export const H = 3072,
  TEXT = 512,
  IMAGE = 1024,
  SEQ = TEXT + IMAGE,
  KLEIN_MAX_REFERENCES = 4,
  HEAD = 128,
  HEADS = H / HEAD;

export interface KleinDimensions extends ImageSize {
  /** All ordered references use the target grid unless explicitly sized. */
  reference?: ImageSize;
}
export function kleinGeometry({
  width,
  height,
  reference = { width, height },
}: KleinDimensions = defaultImageSize) {
  checkImageSize({ width, height });
  checkImageSize(reference);
  return {
    width,
    height,
    tokens: (width * height) / 256,
    reference: { width: reference.width, height: reference.height },
    referenceTokens: (reference.width * reference.height) / 256,
  };
}

export function schedule(tokens = IMAGE) {
  const m10 = 8.73809524e-5 * tokens + 1.89833333;
  const m200 = 0.00016927 * tokens + 0.45666666;
  // FLUX.2's empirical schedule uses the 200-step fit directly for large
  // target grids, regardless of the step count or appended reference tokens.
  const shift = Math.exp(tokens > 4300 ? m200 : m10 + ((4 - 10) * (m200 - m10)) / 190);
  return Float32Array.from([1, 0.75, 0.5, 0.25, 0], (t) => (shift * t) / (shift * t + 1 - t));
}

export function rotaryTable(sequence = SEQ, geometry = kleinGeometry()) {
  const { tokens, referenceTokens, width, reference } = geometry;
  const table = new Float32Array(sequence * HEAD);
  for (let t = 0; t < sequence; t++) {
    // Target and reference tokens each start at their own spatial origin.
    // FLUX.2 encode_image_refs advances the first axis by ten per reference.
    // https://github.com/black-forest-labs/flux2/blob/main/src/flux2/sampling.py
    const row = t - TEXT;
    const ref = row >= tokens;
    const p = ref ? (row - tokens) % referenceTokens : row;
    const columns = (ref ? reference.width : width) / 16;
    const index = ref ? 1 + Math.floor((row - tokens) / referenceTokens) : 0;
    const axes = row < 0 ? [0, 0, 0, t] : [10 * index, Math.floor(p / columns), p % columns, 0];
    for (let i = 0; i < HEAD; i += 2) {
      const angle = axes[Math.floor(i / 32)] * 2000 ** (-(i % 32) / 32);
      table[t * HEAD + i] = Math.cos(angle);
      table[t * HEAD + i + 1] = Math.sin(angle);
    }
  }
  return table;
}

export interface Weight {
  bytes: TensorBytes;
  dtype: Dtype;
  scale: number;
  inputScale: number;
}

export async function openKlein(file: TensorSource) {
  const { slice } = await openTensors(file);
  async function scalar(name: string) {
    const v = new DataView(await slice(name, 'F32', []).arrayBuffer()).getFloat32(0, true);
    if (!Number.isFinite(v) || v <= 0) throw new Error('Invalid FP8 scale ' + name);
    return v;
  }
  return async (name: string, shape: number[], fp8 = false): Promise<Weight> => {
    const dtype = fp8 ? 'F8_E4M3' : 'BF16';
    const bytes = slice(name + (shape.length === 1 ? '.scale' : '.weight'), dtype, shape);
    const [scale, inputScale] = await Promise.all([
      fp8 ? scalar(name + '.weight_scale') : 1,
      fp8 ? scalar(name + '.input_scale') : 1,
    ]);
    return { dtype, bytes, scale, inputScale };
  };
}
