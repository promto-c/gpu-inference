# GPU Inference API guidance

1. Start with [Quick start](docs/quick-start.md) and the working example.
2. Search [API-CATALOG.json](API-CATALOG.json) for the canonical import path,
   recommended/advanced level, declaration and applicable contract.
3. Read [API contracts](docs/api.md) for storage and ownership, and
   [Model recipes](docs/model-recipes.md) for model inputs and outputs.
4. Prefer a matching public API to duplicating a kernel. Do not infer checkpoint
   compatibility, dtype or shape from a model name.

Borrow the caller's GPUDevice and dispose only owned resources. Check device
features and limits, serialize shared scratch, keep GPU intermediates resident,
and preserve the declared precision and numerical policy.

For source changes, verify that the generated catalog matches distribution
exports and run the affected consumer tests. Compare identical inputs and
device conditions before claiming a runtime improvement.

Run `pnpm typecheck`, `pnpm test`, `pnpm build` and `pnpm test:package` from
this repository. Use the browser projection example for real hardware checks.
