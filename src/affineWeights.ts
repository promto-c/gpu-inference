/** Packed affine weights and bias; the consuming operation defines their layout and precision. */
export interface AffineWeights {
  readonly weight: ArrayBuffer;
  readonly bias: ArrayBuffer;
}
