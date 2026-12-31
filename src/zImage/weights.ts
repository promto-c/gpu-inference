import { KernelPlan, type Commands } from '../diffusion/plan';
import { packQ4 } from '../diffusion/q4';
import { unpackBf16 } from '../diffusion/kernels';
import type { openTensors } from '../diffusion/tensors';

/** One checkpoint on one device. Cache only the final tensors used by inference. */
export class ZImageWeights extends KernelPlan {
  private readonly tensors = new Map<string, GPUBuffer>();
  private readonly projections = new Map<string, Awaited<ReturnType<typeof packQ4>>>();

  constructor(
    device: GPUDevice,
    private readonly slice: Awaited<ReturnType<typeof openTensors>>['slice'],
  ) {
    super(device);
  }

  async constants(name: string, shape: number[]) {
    const cached = this.tensors.get(name);
    if (cached) return cached;
    const buffer = await this.uploadWeight(this.slice(name, 'F32', shape));
    this.tensors.set(name, buffer);
    return buffer;
  }
  async vector(name: string, n: number, shape = [n]) {
    const cached = this.tensors.get(name);
    if (cached) return cached;
    const raw = new Uint16Array(await this.slice(name, 'BF16', shape).arrayBuffer());
    const buffer = this.upload(Uint32Array.from(raw, (v) => v << 16).buffer);
    this.tensors.set(name, buffer);
    return buffer;
  }
  async matrix(name: string, n: number, k: number) {
    const cached = this.tensors.get(name);
    if (cached) return cached;
    const raw = await this.uploadWeight(this.slice(name + '.weight', 'BF16', [n, k]));
    const dst = this.buffer(n * k, 2);
    const init: Commands = [];
    await this.point(init, ['u32', 'f16'], n * k, `x1[tile(i,${k}u)]=f16(${unpackBf16('i')});`, [
      raw,
      dst,
    ]);
    this.submit(init);
    this.release(raw);
    this.tensors.set(name, dst);
    return dst;
  }
  private canPrefetch = false;
  private parts(name: string, n: number, cols: number) {
    const key = name + '.weight.';
    return [
      this.slice(key + 'weights', 'U8', [n, cols / 32, 16]),
      this.slice(key + 'scales', 'F16', [n, cols / 32]),
      this.slice(key + 'zeros', 'U8', [n, cols / 64]),
    ];
  }
  prefetch(name: string, n: number, cols: number) {
    if (!this.canPrefetch) return;
    for (const bytes of this.parts(name, n, cols)) {
      if ('prefetch' in bytes) bytes.prefetch?.();
    }
  }
  async packed(name: string, n: number, cols: number) {
    const cached = this.projections.get(name);
    if (cached) return cached;
    const ranges = this.parts(name, n, cols);
    this.canPrefetch = 'prefetch' in ranges[0];
    const parts = await Promise.all(ranges.map((bytes) => this.uploadWeight(bytes)));
    const packed = await packQ4(this, n, cols, 32, parts);
    this.projections.set(name, packed);
    return packed;
  }
  override dispose() {
    this.projections.clear();
    this.tensors.clear();
    super.dispose();
  }
}
