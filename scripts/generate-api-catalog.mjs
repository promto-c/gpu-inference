/** Generate and verify the shipped catalog from actual JS and declaration exports. */
import assert from 'node:assert/strict';
import { readFile, writeFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import ts from 'typescript';
import prettier from 'prettier';

const root = new URL('../', import.meta.url);
const pkg = JSON.parse(await readFile(new URL('package.json', root), 'utf8'));
const entries = Object.entries(pkg.exports);
const descriptions = {
  ComputeContext:
    'Borrow a GPUDevice; allocate, upload, submit/read, cache pipelines and dispose owned storage.',
  Projection:
    'Prepare and encode packed linear projections with explicit caller-owned inputs and outputs.',
  projectionLayout: 'Calculate exact packed projection weight and scale byte counts.',
  StorageView: 'Represent aligned, non-owning ranges of GPU storage buffers.',
  VisionBlock: 'Reusable fixed-shape vision transformer block.',
  allocateVisionScratch: 'Allocate scratch buffers for a vision block.',
  visionScratchSizes: 'Calculate vision block scratch storage requirements.',
  SpatialProjection: 'Encode channel projection over spatial features.',
  spatialConvolutionLayout: 'Describe packed spatial convolution weights and outputs.',
  prepareSpatialConvolution: 'Prepare a fixed-shape spatial convolution.',
  prepareGroupNorm: 'Prepare storage-bound group normalization.',
  groupNormWorkspaceSizes: 'Calculate scratch storage for group normalization.',
  RefinementStage: 'Execute a fixed-shape spatial refinement stage.',
  HighresRefinement: 'Execute the qualified high-resolution refinement branches.',
  preparePlanarResize: 'Prepare planar image-feature resizing.',
  prepareRmsNorm: 'Prepare RMS normalization.',
  prepareRope: 'Prepare rotary positional encoding.',
  prepareSwiGlu: 'Prepare SwiGLU activation and gating.',
  prepareAdd: 'Prepare elementwise residual addition.',
  prepareKvAppend: 'Prepare key/value cache append.',
  prepareCausalAttention: 'Prepare fixed-shape causal attention.',
  prepareLayerNorm: 'Prepare layer normalization.',
  prepareVisionQkv: 'Prepare vision query/key/value layout conversion.',
  prepareVisionAttention: 'Prepare vision attention.',
  prepareVisionFeatureMap: 'Prepare vision token to spatial feature-map conversion.',
  openTensors: 'Open a supported SafeTensors source without whole-file copying.',
  checkpointFileSize: 'Return the byte size of a Blob or ArrayBuffer checkpoint file.',
  verifiedBytes: 'Verify checkpoint length and SHA-256 before use.',
  SUBGROUP_MATRIX_FEATURE: 'Browser feature name for experimental subgroup matrices.',
  convRotShader: 'Generate ConvRot rotation WGSL.',
  prepareConvRot: 'Prepare rotation with caller-owned activation and scratch buffers.',
  preamble: 'Generate subgroup matrix WGSL declarations and helpers.',
  product: 'Generate a subgroup matrix multiply-accumulate expression.',
  repeat: 'Generate repeated subgroup matrix code with fixed bounds.',
  supportsSubgroupMatrix:
    'Check exact matrix accumulator and subgroup features required by a kernel.',
  OwnedBuffers: 'Track and dispose session-owned GPU allocations.',
  createAsyncPipelineCache: 'Cache pending and compiled asynchronous compute pipelines.',
  createSyncPipelineCache: 'Cache synchronous compute pipelines per device.',
  readMappedBufferCopy: 'Copy a completed GPU readback into independent CPU bytes.',
  timestampMilliseconds: 'Convert timestamp-query integer deltas to milliseconds.',
  packOihwHalf: 'Repack half-precision convolution weights in supported storage layouts.',
  sha256Hex: 'Compute SHA-256 of immutable checkpoint bytes.',
  inputMajorFp16RegisterShader: 'Generate the input-major packed FP16 register GEMM kernel.',
  selectMatrixKernel:
    'Select matrix, portable FP16 or portable FP32 tier from reported GPU capabilities.',
  KLEIN_MAX_REFERENCES: 'Maximum number of input references in the supported FLUX.2 Klein plan.',
  createKleinDenoiser: 'Create the FLUX.2 Klein denoising session.',
  createKleinTextEncoder: 'Create the compatible FLUX.2 Klein text encoder.',
  createKleinVaeDecoder: 'Create the FLUX.2 Klein VAE decoder.',
  createKleinVaeEncoder: 'Create the FLUX.2 Klein VAE encoder.',
  defaultImageSize: 'Use the default image dimensions for the shared diffusion models.',
  kleinGeometry: 'Resolve FLUX.2 Klein image, latent and token geometry.',
  readKleinVae: 'Read validated FLUX.2 Klein VAE checkpoint layout.',
  createZImageDenoiser: 'Create the Z-Image denoising session.',
  createZImageTextEncoder: 'Create the compatible Z-Image text encoder.',
  createZImageVaeDecoder: 'Create the Z-Image VAE decoder.',
  zImageDenoiserBindingBytes: 'Estimate the largest Z-Image denoiser buffer binding.',
  zImageGeometry: 'Resolve Z-Image latent and token geometry.',
  vaeBindingBytes: 'Estimate diffusion VAE buffer binding requirements.',
  DecoderStack: 'Execute the supported autoregressive decoder stack.',
  GreedyGenerator: 'Generate tokens using the supported language decoder.',
  LanguageModel: 'Load and run a compatible packed language checkpoint.',
  VocabularyHead: 'Evaluate vocabulary logits with packed classifier weights.',
  LANGUAGE_FP16_FORMAT: 'Manifest identifier for packed FP16 language weights.',
  LANGUAGE_Q8_FORMAT: 'Manifest identifier for packed block-Q8 language weights.',
  LANGUAGE_MIXED_FORMAT: 'Manifest identifier for mixed language weight storage.',
  VOCAB_SHARD_ROWS: 'Rows per vocabulary shard in the supported layout.',
  languageFileLayout: 'Calculate the expected language checkpoint file inventory.',
  languageLayerLayout: 'Calculate the packed per-layer language weights.',
  readLanguageManifest: 'Read and validate a language checkpoint manifest.',
  vocabularyShardSize: 'Calculate packed vocabulary shard byte size.',
  VisionEncoder: 'Prepare and run the supported vision encoder.',
  AlphaActivationWorkspace: 'Manage the qualified alpha network activation scratch workspace.',
  AlphaDecoder: 'Execute the supported alpha decoder.',
  AlphaMemoryEncoder: 'Execute the alpha memory feature encoder.',
  AlphaPixelFusion: 'Execute the alpha pixel-fusion stage.',
  AlphaQueryDecoder: 'Execute the alpha query-decoder stage.',
  prepareDeformableQuery: 'Prepare the alpha deformable-query operation.',
  preparePixelFusionResize: 'Prepare the alpha pixel-fusion resize operation.',
  prepareSpatialTokenMix: 'Prepare the alpha spatial-token mixing operation.',
};
const recommended = new Set([
  'ComputeContext',
  'Projection',
  'projectionLayout',
  'StorageView',
  'openTensors',
  'sha256Hex',
  'selectMatrixKernel',
  'supportsSubgroupMatrix',
  'createKleinDenoiser',
  'createKleinTextEncoder',
  'createKleinVaeDecoder',
  'createKleinVaeEncoder',
  'kleinGeometry',
  'defaultImageSize',
  'createZImageDenoiser',
  'createZImageTextEncoder',
  'createZImageVaeDecoder',
  'zImageGeometry',
  'LanguageModel',
  'GreedyGenerator',
  'VisionEncoder',
  'AlphaDecoder',
]);
const contracts = {
  ComputeContext: {
    ownership: 'borrows caller GPUDevice; owns allocations; dispose without destroying device',
    example: 'examples/projection.ts',
  },
  Projection: {
    weightFormats: ['fp32', 'fp16', 'q8', 'q4', 'q8-row'],
    weightLayout: 'output-major [N,K]',
    inputOutputDtype: 'fp32',
    ownership: 'caller owns GPUDevice and activation buffers; dispose projection',
    example: 'examples/projection.ts',
  },
  selectMatrixKernel: {
    ownership: 'caller selects requested device features and limits',
    example: 'docs/api.md',
  },
  openTensors: {
    source: 'Blob or TensorSource; fixed supported tensor dtypes and bounds',
    example: 'docs/model-recipes.md',
  },
};
const declarations = entries.map(([, v]) => fileURLToPath(new URL(v.types, root)));
const program = ts.createProgram(declarations, {
  skipLibCheck: true,
  target: ts.ScriptTarget.ES2022,
  module: ts.ModuleKind.NodeNext,
  moduleResolution: ts.ModuleResolutionKind.NodeNext,
});
const checker = program.getTypeChecker();
const seen = new Set(),
  runtime = new Set(),
  entryPoints = [];
for (const [key, value] of entries) {
  const module = await import(new URL(value.import, root));
  const jsNames = Object.keys(module).sort();
  const sf = program.getSourceFile(fileURLToPath(new URL(value.types, root)));
  const symbol = checker.getSymbolAtLocation(sf);
  const declared = checker
    .getExportsOfModule(symbol)
    .map((x) => x.name)
    .sort();
  for (const name of jsNames) assert(declared.includes(name), `Missing declaration for ${name}`);
  const entryPoint = pkg.name + (key === '.' ? '' : key.slice(1));
  const exports = [];
  for (const name of declared) {
    assert(!seen.has(name), `Public API exported twice: ${name}`);
    seen.add(name);
    const isRuntime = jsNames.includes(name);
    if (isRuntime) {
      assert(descriptions[name], `Missing API summary for ${name}`);
      runtime.add(name);
      exports.push({
        name,
        kind: 'runtime',
        level: recommended.has(name) ? 'recommended' : 'advanced',
        summary: descriptions[name],
        ...(contracts[name] ?? {}),
      });
    } else exports.push({ name, kind: 'type' });
  }
  entryPoints.push({ entryPoint, declaration: value.types.slice(2), exports });
}
assert.deepEqual(
  [...runtime].sort(),
  Object.keys(descriptions).sort(),
  'Stale catalog description',
);
const catalog = {
  schema: 'bb-gpu-inference-api-v1',
  package: pkg.name,
  version: pkg.version,
  conventions: {
    recommended: 'Start here',
    advanced: 'Read shape, ownership and precision contracts before use',
    type: 'TypeScript contract, no runtime value',
  },
  entryPoints,
};
const markdown = [
  '# API catalog',
  '',
  'Generated from built package exports. Each public name has one import path.',
  'Use [API contracts](docs/api.md) for ownership and precision.',
  '',
  '',
];
for (const e of entryPoints) {
  markdown.push(
    '## `' + e.entryPoint + '`',
    '',
    '| Runtime API | Level | Purpose |',
    '|---|---|---|',
  );
  for (const x of e.exports.filter((x) => x.kind === 'runtime'))
    markdown.push('| `' + x.name + '` | ' + x.level + ' | ' + x.summary + ' |');
  markdown.push(
    '',
    'Types: ' +
      e.exports
        .filter((x) => x.kind === 'type')
        .map((x) => '`' + x.name + '`')
        .join(', '),
    '',
  );
}
const files = {
  'API-CATALOG.json': JSON.stringify(catalog, null, 2) + '\n',
  'API-CATALOG.md': markdown.join('\n') + '\n',
};
for (const [name, content] of Object.entries(files)) {
  const path = new URL(name, root);
  const formatted = await prettier.format(content, {
    ...(await prettier.resolveConfig(fileURLToPath(path))),
    filepath: fileURLToPath(path),
  });
  if (process.argv.includes('--check'))
    assert.equal(await readFile(path, 'utf8'), formatted, `Regenerate ${name}`);
  else await writeFile(path, formatted);
}
console.log(
  `API catalog: ${entryPoints.length} entry points, ${runtime.size} runtime exports, ${seen.size - runtime.size} type exports; no duplicate names`,
);
