import type { ImageSize } from '../diffusion/geometry';

export function zImageGeometry({ width, height }: ImageSize = { width: 512, height: 512 }) {
  if (
    ![width, height].every(
      (v) => Number.isSafeInteger(v) && v >= 16 && v % 16 === 0 && v / 16 <= 512,
    )
  )
    throw new Error(
      'Z-Image dimensions must be multiples of 16, with at most 512 patches per axis',
    );
  const columns = width / 16,
    rows = height / 16,
    tokens = rows * columns;
  // Model pads to 32 with a learned pad token. WebGPU rounds storage to
  // 128 rows for complete streaming attention key tiles.
  const modelTokens = Math.ceil(tokens / 32) * 32,
    paddedTokens = Math.ceil(modelTokens / 128) * 128;
  return Object.freeze({ width, height, columns, rows, tokens, modelTokens, paddedTokens });
}
