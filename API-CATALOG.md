# API catalog

Generated from built package exports. Each public name has one import path.
Use [API contracts](docs/api.md) for ownership and precision.

## `@bb-studio/gpu-inference`

| Runtime API                 | Level       | Purpose                                                                                       |
| --------------------------- | ----------- | --------------------------------------------------------------------------------------------- |
| `ComputeContext`            | recommended | Borrow a GPUDevice; allocate, upload, submit/read, cache pipelines and dispose owned storage. |
| `HighresRefinement`         | advanced    | Execute the qualified high-resolution refinement branches.                                    |
| `Projection`                | recommended | Prepare and encode packed linear projections with explicit caller-owned inputs and outputs.   |
| `RefinementStage`           | advanced    | Execute a fixed-shape spatial refinement stage.                                               |
| `SpatialProjection`         | advanced    | Encode channel projection over spatial features.                                              |
| `StorageView`               | recommended | Represent aligned, non-owning ranges of GPU storage buffers.                                  |
| `VisionBlock`               | advanced    | Reusable fixed-shape vision transformer block.                                                |
| `allocateVisionScratch`     | advanced    | Allocate scratch buffers for a vision block.                                                  |
| `checkpointFileSize`        | advanced    | Return the byte size of a Blob or ArrayBuffer checkpoint file.                                |
| `convRotShader`             | advanced    | Generate ConvRot rotation WGSL.                                                               |
| `groupNormWorkspaceSizes`   | advanced    | Calculate scratch storage for group normalization.                                            |
| `openTensors`               | recommended | Open a supported SafeTensors source without whole-file copying.                               |
| `prepareAdd`                | advanced    | Prepare elementwise residual addition.                                                        |
| `prepareCausalAttention`    | advanced    | Prepare fixed-shape causal attention.                                                         |
| `prepareConvRot`            | advanced    | Prepare rotation with caller-owned activation and scratch buffers.                            |
| `prepareGroupNorm`          | advanced    | Prepare storage-bound group normalization.                                                    |
| `prepareKvAppend`           | advanced    | Prepare key/value cache append.                                                               |
| `prepareLayerNorm`          | advanced    | Prepare layer normalization.                                                                  |
| `preparePlanarResize`       | advanced    | Prepare planar image-feature resizing.                                                        |
| `prepareRmsNorm`            | advanced    | Prepare RMS normalization.                                                                    |
| `prepareRope`               | advanced    | Prepare rotary positional encoding.                                                           |
| `prepareSpatialConvolution` | advanced    | Prepare a fixed-shape spatial convolution.                                                    |
| `prepareSwiGlu`             | advanced    | Prepare SwiGLU activation and gating.                                                         |
| `prepareVisionAttention`    | advanced    | Prepare vision attention.                                                                     |
| `prepareVisionFeatureMap`   | advanced    | Prepare vision token to spatial feature-map conversion.                                       |
| `prepareVisionQkv`          | advanced    | Prepare vision query/key/value layout conversion.                                             |
| `projectionLayout`          | recommended | Calculate exact packed projection weight and scale byte counts.                               |
| `spatialConvolutionLayout`  | advanced    | Describe packed spatial convolution weights and outputs.                                      |
| `verifiedBytes`             | advanced    | Verify checkpoint length and SHA-256 before use.                                              |
| `visionScratchSizes`        | advanced    | Calculate vision block scratch storage requirements.                                          |

Types: `AffineWeights`, `BoundOperation`, `CausalAttentionShape`, `CheckpointFile`, `CheckpointReader`, `GroupNormActivation`, `GroupNormShape`, `HighresRefinementBuffers`, `HighresRefinementWeights`, `PrefillBackend`, `PreparedOperation`, `ProjectionActivation`, `ProjectionEpilogue`, `ProjectionShape`, `RefinementBlockWeights`, `RefinementBranchWeights`, `RefinementStageBuffers`, `RefinementStageScratch`, `RefinementStageShape`, `RefinementStageWeights`, `SpatialConvolutionShape`, `SpatialProjectionShape`, `StorageBinding`, `TensorSource`, `VisionAttentionShape`, `VisionBlockShape`, `VisionBlockWeights`, `WeightFormat`

## `@bb-studio/gpu-inference/subgroup-matrix`

| Runtime API               | Level       | Purpose                                                                    |
| ------------------------- | ----------- | -------------------------------------------------------------------------- |
| `SUBGROUP_MATRIX_FEATURE` | advanced    | Browser feature name for experimental subgroup matrices.                   |
| `preamble`                | advanced    | Generate subgroup matrix WGSL declarations and helpers.                    |
| `product`                 | advanced    | Generate a subgroup matrix multiply-accumulate expression.                 |
| `repeat`                  | advanced    | Generate repeated subgroup matrix code with fixed bounds.                  |
| `supportsSubgroupMatrix`  | recommended | Check exact matrix accumulator and subgroup features required by a kernel. |

Types: `MatrixInfo`, `MatrixRequirements`

## `@bb-studio/gpu-inference/compute-support`

| Runtime API                | Level    | Purpose                                                    |
| -------------------------- | -------- | ---------------------------------------------------------- |
| `OwnedBuffers`             | advanced | Track and dispose session-owned GPU allocations.           |
| `createAsyncPipelineCache` | advanced | Cache pending and compiled asynchronous compute pipelines. |
| `createSyncPipelineCache`  | advanced | Cache synchronous compute pipelines per device.            |
| `readMappedBufferCopy`     | advanced | Copy a completed GPU readback into independent CPU bytes.  |
| `timestampMilliseconds`    | advanced | Convert timestamp-query integer deltas to milliseconds.    |

Types:

## `@bb-studio/gpu-inference/weight-support`

| Runtime API    | Level       | Purpose                                                                 |
| -------------- | ----------- | ----------------------------------------------------------------------- |
| `packOihwHalf` | advanced    | Repack half-precision convolution weights in supported storage layouts. |
| `sha256Hex`    | recommended | Compute SHA-256 of immutable checkpoint bytes.                          |

Types:

## `@bb-studio/gpu-inference/matrix-kernels`

| Runtime API                    | Level       | Purpose                                                                            |
| ------------------------------ | ----------- | ---------------------------------------------------------------------------------- |
| `inputMajorFp16RegisterShader` | advanced    | Generate the input-major packed FP16 register GEMM kernel.                         |
| `selectMatrixKernel`           | recommended | Select matrix, portable FP16 or portable FP32 tier from reported GPU capabilities. |

Types: `MatrixKernelTier`

## `@bb-studio/gpu-inference/models/flux2`

| Runtime API              | Level       | Purpose                                                                |
| ------------------------ | ----------- | ---------------------------------------------------------------------- |
| `KLEIN_MAX_REFERENCES`   | advanced    | Maximum number of input references in the supported FLUX.2 Klein plan. |
| `createKleinDenoiser`    | recommended | Create the FLUX.2 Klein denoising session.                             |
| `createKleinTextEncoder` | recommended | Create the compatible FLUX.2 Klein text encoder.                       |
| `createKleinVaeDecoder`  | recommended | Create the FLUX.2 Klein VAE decoder.                                   |
| `createKleinVaeEncoder`  | recommended | Create the FLUX.2 Klein VAE encoder.                                   |
| `kleinGeometry`          | recommended | Resolve FLUX.2 Klein image, latent and token geometry.                 |
| `readKleinVae`           | advanced    | Read validated FLUX.2 Klein VAE checkpoint layout.                     |

Types: `KleinDimensions`, `KleinOptions`, `KleinVaeWeights`

## `@bb-studio/gpu-inference/models/z-image`

| Runtime API                  | Level       | Purpose                                               |
| ---------------------------- | ----------- | ----------------------------------------------------- |
| `createZImageDenoiser`       | recommended | Create the Z-Image denoising session.                 |
| `createZImageTextEncoder`    | recommended | Create the compatible Z-Image text encoder.           |
| `createZImageVaeDecoder`     | recommended | Create the Z-Image VAE decoder.                       |
| `zImageDenoiserBindingBytes` | advanced    | Estimate the largest Z-Image denoiser buffer binding. |
| `zImageGeometry`             | recommended | Resolve Z-Image latent and token geometry.            |

Types:

## `@bb-studio/gpu-inference/models/diffusion`

| Runtime API        | Level       | Purpose                                                           |
| ------------------ | ----------- | ----------------------------------------------------------------- |
| `defaultImageSize` | recommended | Use the default image dimensions for the shared diffusion models. |
| `vaeBindingBytes`  | advanced    | Estimate diffusion VAE buffer binding requirements.               |

Types: `DenoisingProgress`, `ImageSize`, `QwenWeights`

## `@bb-studio/gpu-inference/models/language`

| Runtime API             | Level       | Purpose                                                    |
| ----------------------- | ----------- | ---------------------------------------------------------- |
| `DecoderStack`          | advanced    | Execute the supported autoregressive decoder stack.        |
| `GreedyGenerator`       | recommended | Generate tokens using the supported language decoder.      |
| `LANGUAGE_FP16_FORMAT`  | advanced    | Manifest identifier for packed FP16 language weights.      |
| `LANGUAGE_MIXED_FORMAT` | advanced    | Manifest identifier for mixed language weight storage.     |
| `LANGUAGE_Q8_FORMAT`    | advanced    | Manifest identifier for packed block-Q8 language weights.  |
| `LanguageModel`         | recommended | Load and run a compatible packed language checkpoint.      |
| `VOCAB_SHARD_ROWS`      | advanced    | Rows per vocabulary shard in the supported layout.         |
| `VocabularyHead`        | advanced    | Evaluate vocabulary logits with packed classifier weights. |
| `languageFileLayout`    | advanced    | Calculate the expected language checkpoint file inventory. |
| `languageLayerLayout`   | advanced    | Calculate the packed per-layer language weights.           |
| `readLanguageManifest`  | advanced    | Read and validate a language checkpoint manifest.          |
| `vocabularyShardSize`   | advanced    | Calculate packed vocabulary shard byte size.               |

Types: `DecoderLayerWeights`, `DecoderShape`, `DecoderStep`, `GenerationInput`, `LanguageFormat`, `LanguageLayerPrecision`, `LanguageManifest`, `LanguageProjectionFormat`, `PackedProjection`, `ProjectionName`, `VocabularyShape`

## `@bb-studio/gpu-inference/models/vision`

| Runtime API     | Level       | Purpose                                       |
| --------------- | ----------- | --------------------------------------------- |
| `VisionEncoder` | recommended | Prepare and run the supported vision encoder. |

Types: `ResidentVisionMaps`, `ResidentVisionTokens`, `VisionEncoderOutput`, `VisionEncoderShape`, `VisionEncoderWeights`, `VisionMergerWeights`

## `@bb-studio/gpu-inference/models/alpha`

| Runtime API                | Level       | Purpose                                                          |
| -------------------------- | ----------- | ---------------------------------------------------------------- |
| `AlphaActivationWorkspace` | advanced    | Manage the qualified alpha network activation scratch workspace. |
| `AlphaDecoder`             | recommended | Execute the supported alpha decoder.                             |
| `AlphaMemoryEncoder`       | advanced    | Execute the alpha memory feature encoder.                        |
| `AlphaPixelFusion`         | advanced    | Execute the alpha pixel-fusion stage.                            |
| `AlphaQueryDecoder`        | advanced    | Execute the alpha query-decoder stage.                           |
| `prepareDeformableQuery`   | advanced    | Prepare the alpha deformable-query operation.                    |
| `preparePixelFusionResize` | advanced    | Prepare the alpha pixel-fusion resize operation.                 |
| `prepareSpatialTokenMix`   | advanced    | Prepare the alpha spatial-token mixing operation.                |

Types: `AlphaDecoderBuffers`, `AlphaDecoderWeights`, `AlphaMemoryLayerWeights`, `AlphaMemoryShape`, `AlphaMemoryWeights`, `AlphaPixelFusionBuffers`, `AlphaPixelFusionWeights`, `AlphaQueryBuffers`, `AlphaQueryLayerWeights`, `AlphaQueryWeights`
