import { KernelPlan, type Commands } from './plan';
import { TEXT, causalSoftmax, dequantQ4, rms, rotate } from './qwenKernels';
import { tileIndex } from './kernels';
import { packQ4, fusedQ4 } from './q4';

interface Q4Matrix {
  weights: Blob;
  scales: Blob;
  zeros: Blob;
}
interface QwenLayer {
  input: Blob;
  post: Blob;
  query: Blob;
  key: Blob;
  projections: readonly Q4Matrix[];
}
export interface QwenWeights {
  embedding: Blob;
  frequencies: Blob;
  layers: readonly QwenLayer[];
}
const width = 2560,
  intermediate = 9728,
  vocab = 151936;
const shortKeys = 128;
type KeyRows = typeof shortKeys | typeof TEXT;

export function keyRows(valid: number): KeyRows {
  if (!Number.isInteger(valid) || valid < 1 || valid > TEXT)
    throw new Error('Invalid Qwen prompt length');
  return valid <= shortKeys ? shortKeys : TEXT;
}
const shapes = [
  [4096, width],
  [1024, width],
  [1024, width],
  [width, 4096],
  [intermediate, width],
  [intermediate, width],
  [width, intermediate],
];

export function validateWeights(weights: QwenWeights, layers: 27 | 35 = 27) {
  if (
    weights.layers.length !== layers ||
    weights.embedding.size !== vocab * width * 2 ||
    weights.frequencies.size !== 64 * 4
  )
    throw new Error('Invalid Qwen3 4B encoder');
  for (const layer of weights.layers) {
    if (
      layer.input.size !== width * 2 ||
      layer.post.size !== width * 2 ||
      layer.query.size !== 256 ||
      layer.key.size !== 256 ||
      layer.projections.length !== 7
    )
      throw new Error('Invalid Qwen layer');
    for (const [i, matrix] of layer.projections.entries()) {
      const [n, k] = shapes[i];
      if (
        matrix.weights.size !== (n * k) / 2 ||
        matrix.scales.size !== (n * k) / 64 ||
        matrix.zeros.size !== (n * k) / 256
      )
        throw new Error('Invalid Qwen Q4 projection');
    }
  }
}

export async function gather(embedding: Blob, ids: Uint32Array, rows = TEXT) {
  if (ids.length !== rows || ids.some((id) => id >= vocab))
    throw new Error('Invalid Qwen token IDs');
  const embeddings = new Map<number, Uint16Array>();
  await Promise.all(
    [...new Set(ids)].map(async (id) => {
      const offset = id * width * 2;
      const row = await embedding.slice(offset, offset + width * 2).arrayBuffer();
      if (row.byteLength !== width * 2) throw new Error('Truncated Qwen embedding row');
      embeddings.set(id, new Uint16Array(row));
    }),
  );
  const out = new Uint16Array(rows * width);
  ids.forEach((id, i) => out.set(embeddings.get(id)!, i * width));
  return out;
}

async function prepare(
  plan: KernelPlan,
  weights: QwenWeights,
  progress: (value: string) => void,
  rows: number,
) {
  const klein = weights.layers.length === 27;
  const ops = plan.deferredCommands();
  const splitPortable = !klein && !plan.subgroup;
  const layerEnds: number[] = [];
  // Single-matrix products consume 16×16 tiles on the subgroup path and
  // row-major inputs on portable WebGPU. Batched attention stays row-major.
  const packedInputs = plan.subgroup;
  const normalize = rms(packedInputs);
  // Klein keeps 512 queries even when it can trim keys and values.
  // Z-Image only reads valid tokens and binds one aligned width.
  let keys: KeyRows = TEXT;
  const byLength = async (bind: (commands: Commands, rows: number) => Promise<void>) => {
    if (!klein) return bind(ops, rows);
    const short = plan.deferredCommands(),
      full = plan.deferredCommands();
    await bind(short, shortKeys);
    await bind(full, TEXT);
    ops.push((pass) => {
      for (const op of keys === shortKeys ? short : full) op(pass);
    });
  };
  const half = (size: number) => plan.buffer(size, 2);
  const state = half(rows * width),
    norm = half(rows * width),
    count = plan.buffer(1);
  const q = half(rows * 4096),
    k = half(rows * 1024),
    v = half(rows * 1024);
  const scores = plan.buffer(32 * rows * rows),
    prob = half(32 * rows * rows);
  const attn = half(rows * 4096),
    hidden = half(rows * intermediate);
  const a = plan.buffer(rows * intermediate),
    b = plan.buffer(rows * intermediate);
  const out = plan.buffer(rows * (klein ? 3 : 1) * width);
  const rope = half(rows * 128);
  const setup: Commands = [];
  const upload = async (blob: Blob) => plan.upload(await blob.arrayBuffer());
  const freq = await upload(weights.frequencies);
  await plan.point(
    setup,
    ['f32', 'vec2h'],
    rows * 64,
    'let theta=f32(i/64u)*x0[i%64u];x1[i]=vec2h(vec2f(cos(theta),sin(theta)));',
    [freq, rope],
  );
  plan.submit(setup);
  plan.release(freq);

  // Portable WebGPU needs a single full projection in scratch. Subgroup
  // products unpack into a small workgroup tile as they multiply.
  const scratch = plan.subgroup ? undefined : half(intermediate * width);
  for (const [index, layer] of weights.layers.entries()) {
    progress(`Qwen layer ${index + 1} of ${weights.layers.length}`);
    // Read one layer of independent projection ranges concurrently (~50 MiB).
    // Upload and release each CPU array in the existing dispatch order.
    const prefetched = await Promise.all(
      layer.projections.map((m) =>
        Promise.all([m.weights, m.scales, m.zeros].map((blob) => blob.arrayBuffer())),
      ),
    );
    const linear = async (i: number, input: GPUBuffer, output: GPUBuffer) => {
      const [n, cols] = shapes[i];
      const packed = prefetched[i].map((raw) => plan.upload(raw));
      prefetched[i] = [];
      const tiles = scratch ? undefined : await packQ4(plan, n, cols, 128, packed);
      const project = async (commands: Commands, count: number) => {
        if (tiles) {
          const shader = fusedQ4(count, n, cols, 128);
          await plan.bind(
            commands,
            shader.code,
            [input, tiles.codes, tiles.scales, tiles.zeros, output],
            shader.x,
            shader.y,
          );
        } else if (scratch) {
          await plan.point(
            commands,
            ['u32', 'f16', 'u32', 'vec4h'],
            (n * cols) / 8,
            dequantQ4(cols, false),
            [...packed, scratch],
          );
          await plan.product(commands, count, n, cols, input, scratch, output);
        }
      };
      if (i === 1 || i === 2) await byLength(project);
      else await project(ops, rows);
    };
    const residual = () =>
      plan.point(ops, ['f32', 'f16'], rows * width, 'x1[i]+=f16(x0[i]);', [a, state]);
    await plan.bind(ops, normalize, [state, await upload(layer.input), norm], rows);
    await linear(0, norm, a);
    await plan.bind(ops, rotate(32, rows), [a, await upload(layer.query), rope, q], rows, 32);
    await linear(1, norm, a);
    const keyScale = await upload(layer.key);
    await byLength((commands, rows) =>
      plan.bind(commands, rotate(8, rows), [a, keyScale, rope, k], rows, 8),
    );
    await linear(2, norm, a);
    await byLength(async (commands, kv) => {
      await plan.point(
        commands,
        ['f32', 'f16'],
        kv * 1024,
        `x1[(i%1024u)*${kv}u+i/1024u]=f16(x0[i]);`,
        [a, v],
      );
      await plan.product(commands, rows, kv, 128, q, k, scores, 32, 4);
      await plan.bind(commands, causalSoftmax(kv, rows), [scores, count, prob], 32 * rows);
      await plan.product(commands, rows, 128, kv, prob, v, a, 32, 4);
    });
    await plan.point(
      ops,
      ['f32', 'f16'],
      rows * 4096,
      `
      let src=(i%4096u/128u*${rows}u+i/4096u)*128u+i%128u;
      x1[${tileIndex('i', 4096, packedInputs)}]=f16(x0[src]);`,
      [a, attn],
    );
    await linear(3, attn, a);
    await residual();
    await plan.bind(ops, normalize, [state, await upload(layer.post), norm], rows);
    await linear(4, norm, a);
    await linear(5, norm, b);
    await plan.point(
      ops,
      ['f32', 'f32', 'f16'],
      rows * intermediate,
      `
      let gate=f16(x0[i]);
      x2[${tileIndex('i', intermediate, packedInputs)}]=gate*f16(1.0/(1.0+exp(-f32(gate))))*f16(x1[i]);`,
      [a, b, hidden],
    );
    await linear(6, hidden, a);
    await residual();
    if (klein && (index + 1) % 9 === 0) {
      const offset = Math.floor(index / 9) * width;
      await plan.point(
        ops,
        ['f16', 'f32'],
        rows * width,
        `x1[i/2560u*7680u+${offset}u+i%2560u]=f32(x0[i]);`,
        [state, out],
      );
    }
    if (splitPortable) layerEnds.push(ops.length);
  }
  if (!klein)
    await plan.point(ops, ['f16', 'f32'], rows * width, 'x1[i]=f32(x0[i]);', [state, out]);
  if (splitPortable) layerEnds.push(ops.length);
  await plan.finishBindings();
  let busy = false;
  return {
    allocatedBytes: plan.allocatedBytes,
    async run(ids: Uint32Array, valid: number) {
      plan.assertActive();
      if (busy) throw new Error('Qwen session is busy');
      keys = keyRows(valid);
      if (valid > rows) throw new Error('Invalid Qwen prompt length');
      busy = true;
      try {
        const tokens = await gather(weights.embedding, ids.slice(), rows);
        plan.assertActive();
        plan.device.queue.writeBuffer(state, 0, tokens);
        plan.device.queue.writeBuffer(count, 0, new Uint32Array([valid]));
        if (splitPortable) {
          // Mobile drivers can lose the device on one long 35-layer submit.
          // Bound each submission to a layer without altering operations or math.
          await plan.submitBatches(ops, layerEnds, (index) =>
            progress(`Running Qwen batch ${index + 1}`),
          );
        } else plan.submit(ops);
        const values = new Float32Array(await plan.read(out));
        plan.assertActive();
        for (let i = 0; i < values.length; i++)
          if (!Number.isFinite(values[i])) throw new Error('Nonfinite Qwen activations');
        return klein ? values : values.subarray(0, valid * width);
      } finally {
        busy = false;
      }
    },
    dispose() {
      plan.dispose();
    },
  };
}

/** Qwen3 4B Q4 text-only prefill for Klein. Borrows the device and local file slices. */
export async function createKleinTextEncoder(
  device: GPUDevice,
  weights: QwenWeights,
  progress: (value: string) => void = () => {},
) {
  validateWeights(weights);
  const plan = new KernelPlan(device);
  try {
    return await prepare(plan, weights, progress, TEXT);
  } catch (error) {
    plan.dispose();
    throw error;
  }
}

/** Z-Image consumes valid tokens after layer 35. Padding is internal to this plan. */
export async function createZImageTextEncoder(
  device: GPUDevice,
  weights: QwenWeights,
  maxTokens: number,
  progress: (value: string) => void = () => {},
) {
  validateWeights(weights, 35);
  keyRows(maxTokens);
  const rows = 64 * Math.ceil(maxTokens / 64);
  const plan = new KernelPlan(device);
  try {
    const encoder = await prepare(plan, weights, progress, rows);
    return {
      ...encoder,
      async run(ids: Uint32Array) {
        if (!ids.length || ids.length > maxTokens) throw new Error('Invalid Qwen prompt length');
        const padded = new Uint32Array(rows).fill(151643);
        padded.set(ids);
        return encoder.run(padded, ids.length);
      },
    };
  } catch (error) {
    plan.dispose();
    throw error;
  }
}
