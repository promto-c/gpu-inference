import { ComputeContext, Projection } from '@bb-studio/gpu-inference';

/** Deterministic 32-to-1 FP32 projection; expected result is 64. */
export async function runProjection(): Promise<number> {
  const adapter = await navigator.gpu?.requestAdapter();
  if (!adapter) throw new Error('WebGPU unavailable');
  const device = await adapter.requestDevice();
  const context = new ComputeContext(device);
  try {
    const weights = new Float32Array(32).fill(1);
    const projection = await Projection.create(
      context,
      { inputSize: 32, outputSize: 1 },
      'fp32',
      weights.buffer,
    );
    try {
      const input = context.upload(new Float32Array(32).fill(2).buffer);
      const output = context.allocate(4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
      const commands = device.createCommandEncoder();
      const pass = commands.beginComputePass();
      projection.encode(pass, input, output);
      pass.end();
      device.queue.submit([commands.finish()]);
      return new Float32Array(await context.read(output))[0];
    } finally {
      projection.dispose();
    }
  } finally {
    context.dispose();
    device.destroy();
  }
}
