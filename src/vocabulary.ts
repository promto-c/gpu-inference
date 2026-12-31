import type { BoundOperation } from './fixedOperation';
import { ComputeContext } from './device';
import { Projection } from './gemv';
import { prepareRmsNorm } from './transformerOps';

export interface VocabularyShape {
  readonly hidden: number;
  readonly size: number;
  readonly epsilon: number;
  /** Preserve the original head's half input/output rounding boundaries. */
  readonly halfLogits: boolean;
}
interface Shard {
  offset: number;
  count: number;
  projection: Projection;
  logits: GPUBuffer;
  select: BoundOperation;
}

/** Consecutive vocabulary shards sized for the device's storage binding limit. */
export function vocabularyShardSize(
  shape: VocabularyShape,
  limits: Pick<
    GPUSupportedLimits,
    'maxStorageBufferBindingSize' | 'maxBufferSize' | 'maxComputeWorkgroupsPerDimension'
  >,
): number {
  if (
    !Number.isSafeInteger(shape.hidden) ||
    shape.hidden < 32 ||
    shape.hidden % 32 ||
    !Number.isSafeInteger(shape.size) ||
    shape.size < 1 ||
    shape.size > 0x7fffffff
  )
    throw new Error('Invalid vocabulary shape.');
  const count = Math.min(
    shape.size,
    16384,
    limits.maxComputeWorkgroupsPerDimension,
    Math.floor(
      Math.min(limits.maxStorageBufferBindingSize, limits.maxBufferSize) / (shape.hidden * 2),
    ),
  );
  if (count < 1) throw new Error('Vocabulary exceeds device limits.');
  return count;
}

const reduce = `
var<workgroup> scores:array<f32,128>;
var<workgroup> ids:array<u32,128>;
var<workgroup> faults:array<u32,128>;
fn better(a:f32,ai:u32,b:f32,bi:u32)->bool{return a>b || (a==b && ai<bi);}
fn reduceBest(lane:u32,score:f32,id:u32,fault:u32){
  scores[lane]=score;ids[lane]=id;faults[lane]=fault;workgroupBarrier();
  for(var s=64u;s>0u;s/=2u){
    if(lane<s){
      if(better(scores[lane+s],ids[lane+s],scores[lane],ids[lane])){
        scores[lane]=scores[lane+s];ids[lane]=ids[lane+s];
      }
      faults[lane]|=faults[lane+s];
    }
    workgroupBarrier();
  }
}
`;

/** Fresh per-request bitset: no stale history survives across prompts. */
export function packVocabularyHistory(size: number, previous: ReadonlySet<number>): Uint32Array {
  const seen = new Uint32Array(Math.ceil(size / 32));
  for (const id of previous) {
    if (!Number.isSafeInteger(id) || id < 0 || id >= size)
      throw new Error('Invalid previous token ID.');
    seen[id >>> 5] |= 1 << (id & 31);
  }
  return seen;
}

/** FP16 weight storage, FP32 dot product and normalization. Greedy selection
 * reads only a token ID back to the CPU, never the full vocabulary logits.
 * Callers supply the set of prompt/generated token IDs for repetition penalty. */
export class VocabularyHead {
  private readonly shards: Shard[] = [];
  private readonly owned: GPUBuffer[] = [];
  private busy = false;
  private disposed = false;
  private constructor(
    private readonly ctx: ComputeContext,
    readonly shape: VocabularyShape,
    private readonly last: GPUBuffer,
    private readonly input: GPUBuffer,
    private readonly history: GPUBuffer,
    private readonly settings: GPUBuffer,
    private readonly result: GPUBuffer,
    private readonly norm: BoundOperation,
    private readonly round: BoundOperation | null,
    private readonly finish: BoundOperation,
    private readonly staging: GPUBuffer,
  ) {}

  static async create(
    ctx: ComputeContext,
    shape: VocabularyShape,
    normWeights: ArrayBuffer,
    load: (offset: number, count: number) => Promise<ArrayBuffer>,
  ): Promise<VocabularyHead> {
    shape = Object.freeze({ ...shape });
    const count = vocabularyShardSize(shape, ctx.device.limits);
    if (normWeights.byteLength !== shape.hidden * 4) throw new Error('Invalid final norm weights.');
    const owned: GPUBuffer[] = [];
    const allocate = (n: number, usage: GPUBufferUsageFlags = GPUBufferUsage.STORAGE) => {
      const b = ctx.allocate(n * 4, usage);
      owned.push(b);
      return b;
    };
    const bind = async (code: string, buffers: GPUBuffer[]): Promise<BoundOperation> => {
      const pipeline = await ctx.pipeline(code);
      const group = ctx.device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: buffers.map((buffer, binding) => ({ binding, resource: { buffer } })),
      });
      return (pass) => {
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, group);
        pass.dispatchWorkgroups(1);
      };
    };
    let head: VocabularyHead | undefined;
    try {
      const last = allocate(shape.hidden, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
      const normalized = allocate(shape.hidden);
      const input = shape.halfLogits ? allocate(shape.hidden) : normalized;
      const history = allocate(
        Math.ceil(shape.size / 32),
        GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      );
      const settings = allocate(1, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
      const chunks = Math.ceil(shape.size / count);
      const candidates = allocate(chunks * 3);
      const result = allocate(1, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
      const staging = allocate(1, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
      const weights = ctx.upload(normWeights);
      owned.push(weights);
      const norm = (await prepareRmsNorm(ctx, 1, shape.hidden, shape.epsilon))([
        last,
        weights,
        normalized,
      ]);
      const round = shape.halfLogits
        ? await bind(
            `
@group(0) @binding(0) var<storage,read> src:array<f32>;
@group(0) @binding(1) var<storage,read_write> dst:array<f32>;
@compute @workgroup_size(128) fn main(@builtin(local_invocation_index) lane:u32){
  for(var i=lane;i<${shape.hidden}u;i+=128u){dst[i]=unpack2x16float(pack2x16float(vec2<f32>(src[i],0.0))).x;}
}`,
            [normalized, input],
          )
        : null;
      const finish = await bind(
        `
@group(0) @binding(0) var<storage,read> candidates:array<u32>;
@group(0) @binding(1) var<storage,read_write> result:array<u32>;
${reduce}
@compute @workgroup_size(128) fn main(@builtin(local_invocation_index) lane:u32){
  var score=-3.402823e38;var id=0xffffffffu;var fault=0u;
  for(var i=lane;i<${chunks}u;i+=128u){
    let s=bitcast<f32>(candidates[i*3u]);let t=candidates[i*3u+1u];
    if(better(s,t,score,id)){score=s;id=t;}fault|=candidates[i*3u+2u];
  }
  reduceBest(lane,score,id,fault);
  if(lane==0u){result[0]=select(ids[0],0xffffffffu,faults[0]!=0u);}
}`,
        [candidates, result],
      );
      head = new VocabularyHead(
        ctx,
        shape,
        last,
        input,
        history,
        settings,
        result,
        norm,
        round,
        finish,
        staging,
      );
      for (let offset = 0; offset < shape.size; offset += count) {
        const n = Math.min(count, shape.size - offset);
        const p = await Projection.create(
          ctx,
          { inputSize: shape.hidden, outputSize: n },
          'fp16',
          await load(offset, n),
        );
        try {
          const logits = allocate(n);

          const select = await bind(
            `
@group(0) @binding(0) var<storage,read> logits:array<f32>;
@group(0) @binding(1) var<storage,read> seen:array<u32>;
@group(0) @binding(2) var<storage,read> settings:array<f32>;
@group(0) @binding(3) var<storage,read_write> candidates:array<u32>;
${reduce}
@compute @workgroup_size(128) fn main(@builtin(local_invocation_index) lane:u32){
  var score=-3.402823e38;var id=0xffffffffu;var fault=0u;
  for(var i=lane;i<${n}u;i+=128u){
    let token=i+${offset}u;
    var v=logits[i];
    ${shape.halfLogits ? 'v=unpack2x16float(pack2x16float(vec2<f32>(v,0.0))).x;' : ''}
    if((bitcast<u32>(v)&0x7f800000u)==0x7f800000u){fault=1u;continue;}
    if((seen[token/32u]&(1u<<(token%32u)))!=0u){v=select(v/settings[0],v*settings[0],v<0.0);}
    if(better(v,token,score,id)){score=v;id=token;}
  }
  reduceBest(lane,score,id,fault);
  if(lane==0u){
    let index=${offset / count}u*3u;
    candidates[index]=bitcast<u32>(scores[0]);candidates[index+1u]=ids[0];candidates[index+2u]=faults[0];
  }
}`,
            [logits, history, settings, candidates],
          );
          head.shards.push({ offset, count: n, projection: p, logits, select });
        } catch (error) {
          p.dispose();
          throw error;
        }
      }
      head.owned.push(...owned);
      return head;
    } catch (error) {
      if (head) head.dispose();
      for (const b of owned) ctx.release(b);
      throw error;
    }
  }

  async select(hidden: GPUBuffer, previous: ReadonlySet<number>, penalty = 1.05): Promise<number> {
    this.ctx.assertActive();
    if (this.disposed || this.busy) throw new Error('Vocabulary head disposed or busy.');
    if (
      !this.ctx.owns(hidden) ||
      !(hidden.usage & GPUBufferUsage.COPY_SRC) ||
      hidden.size < this.shape.hidden * 4 ||
      hidden.size % (this.shape.hidden * 4) ||
      !Number.isFinite(penalty) ||
      penalty < 1 ||
      penalty > 2
    )
      throw new Error('Invalid vocabulary input.');
    const seen = packVocabularyHistory(this.shape.size, previous);
    this.busy = true;
    try {
      const device = this.ctx.device;
      device.queue.writeBuffer(this.history, 0, seen);
      device.queue.writeBuffer(this.settings, 0, new Float32Array([penalty]));
      device.pushErrorScope('validation');
      device.pushErrorScope('out-of-memory');
      device.pushErrorScope('internal');
      let errors: Promise<(GPUError | null)[]>;
      try {
        const encoder = device.createCommandEncoder();
        encoder.copyBufferToBuffer(
          hidden,
          hidden.size - this.shape.hidden * 4,
          this.last,
          0,
          this.shape.hidden * 4,
        );
        const pass = encoder.beginComputePass();
        this.norm(pass);
        this.round?.(pass);
        for (const s of this.shards) {
          s.projection.encode(pass, this.input, s.logits);
          s.select(pass);
        }
        this.finish(pass);
        pass.end();
        encoder.copyBufferToBuffer(this.result, 0, this.staging, 0, 4);
        device.queue.submit([encoder.finish()]);
      } finally {
        errors = Promise.all([
          device.popErrorScope(),
          device.popErrorScope(),
          device.popErrorScope(),
        ]);
      }
      const error = (await errors).find(Boolean);
      if (error) throw new Error(error.message);
      let id: number;
      try {
        await this.staging.mapAsync(GPUMapMode.READ);
        this.ctx.assertActive();
        id = new Uint32Array(this.staging.getMappedRange())[0];
      } finally {
        if (this.staging.mapState === 'mapped') this.staging.unmap();
      }
      if (id >= this.shape.size) throw new Error('Nonfinite vocabulary logits.');
      return id;
    } finally {
      this.busy = false;
    }
  }

  dispose(): void {
    if (this.disposed) return;
    if (this.busy) throw new Error('Vocabulary head busy.');
    this.disposed = true;
    for (const shard of this.shards) shard.projection.dispose();
    for (const b of this.owned) this.ctx.release(b);
    this.shards.length = 0;
    this.owned.length = 0;
  }
}
