export interface ImageSize {
  width: number;
  height: number;
}
export const defaultImageSize: ImageSize = { width: 512, height: 512 };

export function checkImageSize({ width, height }: ImageSize) {
  if (![width, height].every((n) => Number.isInteger(n) && n >= 16 && n % 16 === 0))
    throw new Error('Width and height must be positive multiples of 16');
}
