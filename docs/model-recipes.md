# Model recipes

Use model-specific subpaths with compatible checkpoints. The caller owns the
GPUDevice, tokenization, preprocessing and source files. These execution plans
borrow the device. Run requests serially and dispose each session when finished.

## FLUX.2 Klein

```ts
import {
  createKleinDenoiser,
  createKleinTextEncoder,
  kleinGeometry,
  KLEIN_MAX_REFERENCES,
  readKleinVae,
  createKleinVaeEncoder,
  createKleinVaeDecoder,
} from '@bb-studio/gpu-inference/models/flux2';
```

- Use `createKleinDenoiser(device, checkpoint, options)` with a compatible Klein
  checkpoint and `options.size = { width, height }` in pixels (positive multiples
  of 16, default 512 × 512). Check WebGPU `shader-f16` and device limits.
- `referenceCount` is 0 through `KLEIN_MAX_REFERENCES`. To use a different
  reference grid, set `size.reference`; encode inputs at those dimensions.
- `kleinGeometry(size)` returns target and reference token counts.
- `run(embedding, noise, references)` takes FP32 noise `[tokens,128]`;
  optionally supply FP32 reference rows in prompt order
  `[referenceCount,referenceTokens,128]`.
- FP32 accumulation is the default; `fp16Accumulation` explicitly prefers
  FP16 where supported. Inspect `projectionAccumulator` to see the selection.
- Call `await denoiser.reconfigure(referenceCount, size)` between requests if
  geometry changes. Keep the checkpoint available and use the new run function.
  A failed rebuild closes the denoiser.

### Text encoder

`createKleinTextEncoder(device, weights)` accepts compatible Qwen3 Q4 tensor
slices (`QwenWeights` from `/models/diffusion`). With `shader-f16`,
`run(paddedUint32Ids, validLength)` accepts 512 padded IDs and a valid prefix
of 1–512 tokens, returning FP32 `[512,7680]` conditioning.

### VAE

`readKleinVae(file)` reads the compatible BF16 or F32 SafeTensors VAE layout.
Pass the returned weight views to `createKleinVaeEncoder(device, encoder, size)`
and `createKleinVaeDecoder(device, decoder, size)`.

The encoder takes planar FP32 RGB `[3,H,W]` in [-1,1] and returns normalized
packed latent rows `[H×W/256,128]`. The decoder takes packed rows and returns
interleaved FP32 RGB `[H,W,3]` in [0,1]. Check `vaeBindingBytes(size, isEncoder,
bindingLimit)` from `/models/diffusion`. The binding limit is the smaller of
the device's max storage binding and max buffer size, not total GPU memory.

## Z-Image Turbo

```ts
import {
  createZImageDenoiser,
  createZImageTextEncoder,
  createZImageVaeDecoder,
  zImageGeometry,
  zImageDenoiserBindingBytes,
} from '@bb-studio/gpu-inference/models/z-image';
import { vaeBindingBytes, type QwenWeights } from '@bb-studio/gpu-inference/models/diffusion';
```

- Use the compatible Q4F16 checkpoint on hardware with `shader-f16`.
  `createZImageTextEncoder(device, weights, maxTokens)` requires the Qwen
  weights for all 35 layers. Run with unpadded valid token IDs.
- Caption length is 1–512. Image size defaults to 512 × 512; use positive
  multiples of 16 and check the model rotary axes and device limits.
- Use `createZImageDenoiser(device, checkpoint, tokens, progress, size)` and
  `zImageGeometry(size)` for image token count. The progress callback and size
  are optional.
- Call `condition(embedding)`, then `run(context, noise)` with
  `geometry.tokens * 64` FP32 noise values. Check `captionCapacity` and call
  `await denoiser.reconfigure(tokens, size)` between runs as needed.
  Keep the checkpoint available, and reacquire the run functions after resize.
- Use `zImageDenoiserBindingBytes(size, tokens)` and
  `vaeBindingBytes(size, false, bindingLimit)` to check binding requirements.
  `createZImageVaeDecoder(device, file, size)` decodes packed latents to RGB.

## Language, vision and alpha plans

| Path               | Entry point           | Required inputs                                        |
| ------------------ | --------------------- | ------------------------------------------------------ |
| `/models/language` | `LanguageModel.open`  | device, file reader, pinned manifest SHA-256, capacity |
| `/models/vision`   | `VisionEncoder.open`  | device, encoder shape, asynchronous weight views       |
| `/models/alpha`    | `AlphaDecoder.create` | ComputeContext, decoder weights, grid                  |

Use the [API catalog](../API-CATALOG.md) for the matching TypeScript contracts.
The language manifest describes file layout and precision; vision and alpha
plans require their supported shape and weight layouts. These plans do not
perform tokenizer, image decoding or application-level post-processing.
