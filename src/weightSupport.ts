/** Hex SHA-256 for immutable checkpoint bytes; never transfer/detach the caller's buffer. */
export async function sha256Hex(bytes: ArrayBuffer): Promise<string> {
  return Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', bytes)), (v) =>
    v.toString(16).padStart(2, '0'),
  ).join('');
}

/** Repack OIHW half bits to tap-major OI or padded row-major O(tap,I). */
export function packOihwHalf(
  raw: Uint16Array,
  outputs: number,
  inputs: number,
  taps: number,
  inner: number = inputs,
  flattenTaps = false,
): Uint16Array<ArrayBuffer> {
  if (
    ![outputs, inputs, taps, inner].every((n) => Number.isSafeInteger(n) && n > 0) ||
    raw.length !== outputs * inputs * taps ||
    inner < inputs * (flattenTaps ? taps : 1)
  )
    throw new Error('Invalid OIHW weight layout.');
  const packed = new Uint16Array((flattenTaps ? 1 : taps) * outputs * inner);
  for (let tap = 0; tap < taps; tap++)
    for (let o = 0; o < outputs; o++) {
      const dst = flattenTaps ? o * inner + tap * inputs : (tap * outputs + o) * inner;
      const src = o * inputs * taps + tap;
      for (let i = 0; i < inputs; i++) packed[dst + i] = raw[src + i * taps];
    }
  return packed;
}
