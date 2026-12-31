# Quick start

Use an ESM-capable browser application in a secure context (HTTPS or localhost).
For a local npm tarball, install the candidate with `npm install ./bb-studio-gpu-inference-0.1.0.tgz`.

## TypeScript compatibility

- TypeScript 7.1 or later (recommended): the built-in DOM declarations support
  the package and example without additional WebGPU types.
- TypeScript 6.0: add `@webgpu/types` as a development dependency for runtime
  constants and set `skipLibCheck: true` to avoid duplicate DOM declarations.
- TypeScript 5.8: install `@webgpu/types` as a development dependency and add
  `"types": ["@webgpu/types"]` to tsconfig (preserve other existing types), with
  DOM and ES2022 libraries.
- Use `moduleResolution: "Bundler"` or `"NodeNext"` to resolve package exports.
  The package is ESM-only. JavaScript callers do not need TypeScript types.

TypeScript 5.8, 6.0 and 7.1 are checked using a packed external-consumer fixture.

## Standalone browser example

Serve the installed package directory with a local HTTP server (for example
`python3 -m http.server 8080 --bind 127.0.0.1`) and open
`http://localhost:8080/examples/projection.html`. Click Run projection.
A working WebGPU device should report `PASS: 64`.

The equivalent npm TypeScript example is [projection.ts](../examples/projection.ts).

## Using the API in an app

The [TypeScript projection example](../examples/projection.ts) shows device,
context and projection creation, command encoding, submission, readback and
disposal. Reuse the same device and resident weights across requests; read
back only at a CPU boundary.

Use [API contracts](api.md) for buffer ownership and [API catalog](../API-CATALOG.md)
to choose a kernel or model adapter.
