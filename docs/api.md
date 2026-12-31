# API and storage

The [API catalog](../API-CATALOG.md) and [package exports](../package.json) are the source of truth for public names.

## Lightweight shared entry points

| Import suffix      | Purpose                                                        |
| ------------------ | -------------------------------------------------------------- |
| `/subgroup-matrix` | FP16 subgroup-matrix WGSL and capability checks                |
| `/compute-support` | Pipeline caches, buffer ownership, mapped readback, timestamps |
| `/weight-support`  | Checkpoint SHA-256 and exact half-weight OIHW packing          |
| `/matrix-kernels`  | Capability-based selection and portable register GEMM          |

All use the `@bb-studio/gpu-inference` prefix. They do not select a device,
download checkpoints or silently fall back to another runtime.

## Diffusion checkpoint sources

`createKleinDenoiser` and `createZImageDenoiser` accept a Blob or a
`TensorSource` with a byte size and an end-exclusive `slice(start, end)`.
Each slice supplies a byte size and `arrayBuffer()` for headers and small
CPU reads. A non-Blob slice supplies `readChunks(consume)`, which must
provide the entire tensor in order using nonempty, four-byte-aligned
pieces for GPU uploads. The callback borrows a view synchronously and
must leave it unchanged. Optional `prefetch()` hints can be ignored.
The source owns validation, caching and cancellation. Keep the source available across resizes and verify checkpoint bytes before inference.

## Core compute lifecycle

- The caller owns the GPUDevice and chooses required features and limits.
- `ComputeContext` owns allocations and compiled pipelines; `dispose()` is idempotent and
  does not destroy the caller's device. Device loss disposes the context.
- `allocate(bytes, usage)` validates alignment and device limits; `upload(ArrayBuffer)`
  creates storage; `read(buffer)` requires an owned COPY_SRC buffer and returns a CPU copy.
- `Projection.create` owns packed immutable weight and optional scale/bias buffers.
  `prepare(rows)` compiles a shape; `encode(pass,input,output,rows)` records work without
  submitting or reading back; `dispose()` releases the projection.
- Keep intermediate outputs GPU-resident. Submit before disposal, serialize shared scratch,
  and await completion before reuse or release when required by the plan.

The SafeTensors reader validates every header entry and the complete payload
range before returning tensor slices. This is structural validation, not a
checksum or verification of model provenance. Use trusted checkpoints and pin
their hashes when the application controls model distribution.

## Projection data contract

See `projectionLayout(shape, format)` for exact byte counts.
Inputs/outputs are FP32 and matrices are output-major [N,K]. K must be a positive multiple of 32.

| Weight format | Physical representation                           | Scale               |
| ------------- | ------------------------------------------------- | ------------------- |
| fp32          | FP32                                              | None                |
| fp16          | Little-endian packed IEEE half pairs              | None                |
| q8            | Signed packed 8-bit weights                       | FP32 per 32 weights |
| q4            | Signed two’s-complement nibbles, low nibble first | FP32 per 32 weights |
| q8-row        | Signed packed 8-bit weights                       | FP32 per output row |

Quantization is weight-only, not native integer activation arithmetic. Dequantization is
fused with projection; accumulation is FP32 for these Projection formats.
For `q8-row` ConvRot checkpoints, the caller must provide the matching rotated input.
Do not infer packing or precision from a filename.

See [Quick start](quick-start.md) for a runnable example, [API catalog](../API-CATALOG.md) for other operators, and [Model recipes](model-recipes.md) for model contracts.

### Subgroup matrix capability

Import `supportsSubgroupMatrix` and `SUBGROUP_MATRIX_FEATURE` from
`@bb-studio/gpu-inference/subgroup-matrix`. The capability check defaults to FP32
accumulation and requires the separate `subgroups` feature. For a matrix-only
kernel that does not use subgroup operations, set `requireSubgroups: false`.
Set `accumulator: 'f16'` only when the kernel uses FP16 matrix results. The check
does not request a device or enable features.
