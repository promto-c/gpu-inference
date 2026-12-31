import { KernelPlan, type Commands } from '../diffusion/plan';
import { tileIndex, unpackBf16 } from '../diffusion/kernels';
import { openKlein, type Weight } from './checkpoint';
export function e4m3Table(scale: number) {
  return Float32Array.from({ length: 256 }, (_, v) => {
    const exponent = (v >> 3) & 15,
      mantissa = v & 7;
    if ((v & 127) === 127) return NaN;
    return (
      (v & 128 ? -1 : 1) *
      scale *
      (exponent ? (1 + mantissa / 8) * 2 ** (exponent - 7) : mantissa / 512)
    );
  });
}

/** One checkpoint and device. Expanded projection and norm tensors survive
 * changes of image geometry. Modulation weights stay temporary. */
export class KleinWeights extends KernelPlan {
  private readonly resident = new Map<string, GPUBuffer>();

  constructor(
    device: GPUDevice,
    readonly tensor: Awaited<ReturnType<typeof openKlein>>,
  ) {
    super(device);
  }
  // Expand each matrix once. This trades resident memory for zero decoding
  // inside the repeated GEMM tiles. Release the staging buffers immediately.
  async expand(weight: Weight, k?: number) {
    const fp8 = weight.dtype === 'F8_E4M3';
    const count = weight.bytes.size / (fp8 ? 1 : 2);
    const raw = await this.uploadWeight(weight.bytes);
    const table = fp8 ? this.upload(e4m3Table(weight.scale).buffer) : undefined;
    const dst = this.buffer(count, 2);
    const index = tileIndex('i', k ?? 0, this.subgroup && !!k);
    const ops: Commands = [];
    if (table) {
      await this.point(
        ops,
        ['u32', 'f32', 'f16'],
        count,
        `x2[${index}]=f16(x1[(x0[i/4u]>>((i%4u)*8u))&255u]);`,
        [raw, table, dst],
      );
    } else {
      await this.point(ops, ['u32', 'f16'], count, `x1[${index}]=f16(${unpackBf16('i')});`, [
        raw,
        dst,
      ]);
    }
    this.submit(ops);
    this.release(raw);
    if (table) this.release(table);
    return dst;
  }
  async weight(name: string, n: number, k?: number, fp8 = false) {
    this.assertActive();
    const key = `${name}:${n}:${k}:${fp8}`;
    const existing = this.resident.get(key);
    if (existing) return existing;
    const buffer = await this.expand(await this.tensor(name, k ? [n, k] : [n], fp8), k);
    this.resident.set(key, buffer);
    return buffer;
  }
  override dispose() {
    this.resident.clear();
    super.dispose();
  }
}
