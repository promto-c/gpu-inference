# GPU inference

[![npm version](https://img.shields.io/npm/v/@bb-studio/gpu-inference)](https://www.npmjs.com/package/@bb-studio/gpu-inference)
[![CI](https://github.com/promto-c/gpu-inference/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/promto-c/gpu-inference/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](https://github.com/promto-c/gpu-inference/blob/main/LICENSE)

Native WebGPU compute primitives and specialized inference plans for browser
applications. Written in TypeScript and WGSL, with no runtime npm dependencies
or bundled model weights. The caller supplies and owns the GPUDevice.

This is not a general-purpose graph engine. Model adapters preserve their
specific checkpoint layouts, precision policies and execution scheduling.

## Install and run

Install from npm after the public release:

```sh
npm install @bb-studio/gpu-inference
```

For a local package review:

```sh
npm install ./bb-studio-gpu-inference-0.1.0.tgz
```

The library uses ESM and WebGPU in a secure browser context (HTTPS or localhost).
See the [quick start](docs/quick-start.md) for a working FP32 projection,
TypeScript setup and a standalone browser example.

## Choose your API

| Entry point suffix | Use                                                   |
| ------------------ | ----------------------------------------------------- |
| root               | ComputeContext, Projection, reusable tensor operators |
| /compute-support   | Pipeline cache, ownership, readback and timing        |
| /subgroup-matrix   | Subgroup-matrix WGSL and capability checks            |
| /matrix-kernels    | Capability-selected matrix kernel helpers             |
| /weight-support    | Checkpoint hashing and half-weight layout             |
| /models/flux2      | FLUX.2 Klein denoiser, text encoder and VAE           |
| /models/z-image    | Z-Image denoiser, text encoder and VAE                |
| /models/diffusion  | Shared diffusion binding and conditioning contracts   |
| /models/language   | Language decoder, vocabulary and generation           |
| /models/vision     | Vision encoder                                        |
| /models/alpha      | Alpha prediction and activation stages                |

Use one canonical import path for each symbol. Import only the model or
operator category you need; the root does not re-export model adapters.

## Reference

- [API catalog](API-CATALOG.md) ([machine-readable JSON](API-CATALOG.json))
- [API and storage contracts](docs/api.md)
- [Model recipes](docs/model-recipes.md)
- [Agent guidance](AGENTS.md)

Target modern ESM/ES2022 browsers with hardware WebGPU. No legacy browser
polyfills, WebGL fallback, or CPU inference fallback are included. Portable
WebGPU kernels remain useful on current hardware without optional subgroup
matrices. WebGPU features, buffer limits and numerical policies must be checked
for the target device. Models and their licenses are separate from this software package.

## Development

The library is licensed under [Apache-2.0](LICENSE). See [NOTICE](NOTICE)
for attribution and model-reference provenance.

Build and validate from the repository root (Node 24+ and pnpm):

```sh
pnpm install --frozen-lockfile
pnpm typecheck
pnpm test
pnpm build
pnpm test:package
```

After changing the public exports, run `pnpm exec tsup --config tsup.config.ts`
and regenerate the catalog with `pnpm api:catalog`; commit both generated catalog files. The package
check builds a local archive and verifies its imports, documentation links and
TypeScript examples. It does not publish.

To verify the hardware example, follow the [standalone browser example](docs/quick-start.md).
