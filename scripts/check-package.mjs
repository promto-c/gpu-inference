/** Pack and test as an external ESM/TypeScript consumer, never publish. */
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { cp, mkdir, mkdtemp, readFile, rm, stat, symlink, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const source = fileURLToPath(new URL('../', import.meta.url));
const workspace = source;
const work = await mkdtemp(join(tmpdir(), 'bb-gpu-package-'));
const keep = process.argv.includes('--keep');
try {
  const pack = JSON.parse(
    execFileSync('npm', ['pack', '--json', '--ignore-scripts', '--pack-destination', work], {
      cwd: source,
      encoding: 'utf8',
    }),
  )[0];
  const pkgDir = join(work, 'node_modules/@bb-studio/gpu-inference');
  await mkdir(pkgDir, { recursive: true });
  execFileSync('tar', ['-xzf', join(work, pack.filename), '-C', pkgDir, '--strip-components=1']);
  const pkg = JSON.parse(await readFile(join(pkgDir, 'package.json'), 'utf8'));
  assert.equal(Object.keys(pkg.dependencies ?? {}).length, 0, 'No runtime dependency expected');
  const catalog = JSON.parse(await readFile(join(pkgDir, 'API-CATALOG.json'), 'utf8'));
  assert.equal(catalog.version, pkg.version);
  const required = [
    'README.md',
    'AGENTS.md',
    'API-CATALOG.json',
    'API-CATALOG.md',
    'NOTICE',
    'LICENSE',
    'docs/quick-start.md',
    'docs/api.md',
    'docs/model-recipes.md',
    'examples/projection.ts',
    'examples/projection.html',
  ];
  for (const name of required)
    assert(
      pack.files.some((f) => f.path === name),
      `Missing packed file: ${name}`,
    );
  assert.equal(pkg.license, 'Apache-2.0', 'Package requires the approved license');
  for (const name of pack.files.map((f) => f.path))
    assert(
      !/\.(?:safetensors|onnx|bin|wasm|map)$|(?:^|\/)node_modules\//i.test(name),
      `Unexpected asset: ${name}`,
    );
  for (const name of pack.files.map((f) => f.path).filter((x) => x.endsWith('.md'))) {
    const md = await readFile(join(pkgDir, name), 'utf8');
    for (const match of md.matchAll(/\[[^\]]+\]\(([^)\s]+)\)/g)) {
      const href = match[1].split('#')[0];
      if (!href || /^[a-z]+:/i.test(href)) continue;
      const target = resolve(dirname(join(pkgDir, name)), href);
      assert(target.startsWith(pkgDir + '/'), `Link escapes package: ${name} ${href}`);
      await stat(target);
    }
  }
  const smoke = `import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
const catalog=JSON.parse(readFileSync('node_modules/@bb-studio/gpu-inference/API-CATALOG.json','utf8'));
const seen=new Set();
for(const entry of catalog.entryPoints){
 const runtime=await import(entry.entryPoint);
 const names=entry.exports.filter(x=>x.kind==='runtime').map(x=>x.name).sort();
 assert.deepEqual(Object.keys(runtime).sort(),names);
 for(const n of names){assert(!seen.has(n));seen.add(n);}
}
console.log('External runtime imports:',catalog.entryPoints.length,'entry points,',seen.size,'unique APIs');
`;
  await writeFile(join(work, 'package.json'), '{"type":"module","private":true}\n');
  await writeFile(join(work, 'smoke.mjs'), smoke);
  execFileSync(process.execPath, ['smoke.mjs'], { cwd: work, stdio: 'inherit' });
  await cp(join(pkgDir, 'examples/projection.ts'), join(work, 'projection.ts'));
  const imports = catalog.entryPoints
    .map((e, i) => `import * as api${i} from '${e.entryPoint}'; void api${i};`)
    .join('\n');
  await writeFile(
    join(work, 'consumer.ts'),
    imports +
      '\n' +
      "import { defaultImageSize, type ImageSize } from '@bb-studio/gpu-inference/models/diffusion'; export const size: ImageSize = defaultImageSize;\n",
  );
  const args = [
    '--strict',
    '--noEmit',
    '--target',
    'ES2022',
    '--lib',
    'ES2022,DOM',
    '--module',
    'NodeNext',
    '--moduleResolution',
    'NodeNext',
    'consumer.ts',
    'projection.ts',
  ];
  const nativeCompiler = join(workspace, 'node_modules/@typescript/native/bin/tsc');
  execFileSync(process.execPath, [nativeCompiler, ...args], {
    cwd: work,
    stdio: 'inherit',
  });
  console.log(
    'TypeScript 7.1: strict declarations and full example without extra WebGPU types PASS',
  );
  await mkdir(join(work, 'node_modules/@webgpu'), { recursive: true });
  await symlink(
    join(source, 'node_modules/@webgpu/types'),
    join(work, 'node_modules/@webgpu/types'),
    'dir',
  );
  const jsCompiler = join(workspace, 'node_modules/@typescript/compat/lib/tsc.js');
  execFileSync(process.execPath, [jsCompiler, '--types', '@webgpu/types', ...args], {
    cwd: work,
    stdio: 'inherit',
  });
  console.log('TypeScript 5.8: explicit WebGPU types and full example PASS');
  const jsCurrentCompiler = join(workspace, 'node_modules/typescript/lib/tsc.js');
  execFileSync(
    process.execPath,
    [jsCurrentCompiler, '--types', '@webgpu/types', '--skipLibCheck', ...args],
    { cwd: work, stdio: 'inherit' },
  );
  console.log('TypeScript 6: full example with explicit WebGPU types and skipLibCheck PASS');
  console.log(
    `Packed ${pack.entryCount} files, ${pack.size} bytes compressed; license ${pkg.license}, private=${pkg.private}`,
  );
  if (keep) console.log('External package directory:', pkgDir);
} finally {
  if (!keep) await rm(work, { recursive: true, force: true });
}
