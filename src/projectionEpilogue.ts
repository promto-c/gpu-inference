import { erfApproxWgsl } from './activations';
import type { WeightFormat } from './gemv';

export type ProjectionActivation = 'identity' | 'gelu-tanh' | 'gelu-erf';
export interface ProjectionEpilogue {
  readonly bias: ArrayBuffer;
  readonly activation?: ProjectionActivation;
}

/** Shared WGSL epilogue for output-major linear projections. */
export function projectionEpilogue(format: WeightFormat, activation?: ProjectionActivation) {
  if (activation === undefined)
    return { declaration: '', expression: (v: string, _channel: string) => v };
  if (activation !== 'identity' && activation !== 'gelu-tanh' && activation !== 'gelu-erf')
    throw new Error('Invalid projection activation.');
  const binding = format === 'q8' || format === 'q4' || format === 'q8-row' ? 4 : 3;
  // The merger uses erf-GELU, not the vision blocks' tanh approximation.
  const erf = activation === 'gelu-erf' ? erfApproxWgsl : '';
  const body =
    activation === 'identity'
      ? 'return v;'
      : activation === 'gelu-erf'
        ? 'return 0.5*v*(1.0+erfApprox(v*0.7071067811865476));'
        : 'return 0.5*v*(1.0+tanh(0.7978845608028654*(v+0.044715*v*v*v)));';
  const declaration = `@group(0) @binding(${binding}) var<storage,read> bias:array<f32>;
${erf}
fn finishProjection(x:f32,channel:u32)->f32 {
  let v=x+bias[channel];
  ${body}
}`;
  return {
    declaration,
    expression: (v: string, channel: string) => `finishProjection(${v},${channel})`,
  };
}
