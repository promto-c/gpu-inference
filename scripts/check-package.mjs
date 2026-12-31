/** Pack and test as an external ESM/TypeScript consumer, never publish. */
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { cp, mkdir, mkdtemp, readFile, rm, stat, symlink, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const source = fileURLToPath(new URL('../', import.meta.url));
const work = await mkdtemp(join(tmpdir(), 'bb-gpu-package-'));
const keep = process.argv.includes('--keep');
try {
  const pack = JSON.parse(
    execFileSync('npm', ['pack', '--json', '--ignore-scripts', '--pack-destination', work], {
      cwd: source,
      encoding: 'utf8',
    }),
  )[0];
  const pkgDir = join(work, 'node_modules', pack.name);
  await mkdir(pkgDir, { recursive: true });
  execFileSync('tar', ['-xzf', join(work, pack.filename), '-C', pkgDir, '--strip-components=1']);
  const catalog = JSON.parse(await readFile(join(pkgDir, 'API-CATALOG.json'), 'utf8'));
  for (const name of ['LICENSE', 'NOTICE']) {
    assert(
      pack.files.some((f) => f.path === name),
      `Missing packed file: ${name}`,
    );
  }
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
const catalog=JSON.parse(readFileSync(${JSON.stringify(join(pkgDir, 'API-CATALOG.json'))},'utf8'));
for(const entry of catalog.entryPoints){
 const runtime=await import(entry.entryPoint);
 const names=entry.exports.filter(x=>x.kind==='runtime').map(x=>x.name).sort();
 assert.deepEqual(Object.keys(runtime).sort(),names);
}
console.log('External runtime imports:',catalog.entryPoints.length,'entry points');
`;
  await writeFile(join(work, 'package.json'), '{"type":"module","private":true}\n');
  await writeFile(join(work, 'smoke.mjs'), smoke);
  execFileSync(process.execPath, ['smoke.mjs'], { cwd: work, stdio: 'inherit' });
  await cp(join(pkgDir, 'examples/projection.ts'), join(work, 'projection.ts'));
  const imports = catalog.entryPoints
    .map((e, i) => `import * as api${i} from '${e.entryPoint}'; void api${i};`)
    .join('\n');
  await writeFile(join(work, 'consumer.ts'), imports + '\n');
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
  const nativeCompiler = join(source, 'node_modules/@typescript/native/bin/tsc');
  execFileSync(process.execPath, [nativeCompiler, ...args], {
    cwd: work,
    stdio: 'inherit',
  });
  console.log(
    'Native TypeScript: strict declarations and full example without extra WebGPU types PASS',
  );
  await mkdir(join(work, 'node_modules/@webgpu'), { recursive: true });
  await symlink(
    join(source, 'node_modules/@webgpu/types'),
    join(work, 'node_modules/@webgpu/types'),
    'dir',
  );
  const jsCompiler = join(source, 'node_modules/@typescript/compat/lib/tsc.js');
  execFileSync(process.execPath, [jsCompiler, '--types', '@webgpu/types', ...args], {
    cwd: work,
    stdio: 'inherit',
  });
  console.log('Compatibility TypeScript: explicit WebGPU types and full example PASS');
  const jsCurrentCompiler = join(source, 'node_modules/typescript/lib/tsc.js');
  execFileSync(
    process.execPath,
    [jsCurrentCompiler, '--types', '@webgpu/types', '--skipLibCheck', ...args],
    { cwd: work, stdio: 'inherit' },
  );
  console.log('Current TypeScript: full example with explicit WebGPU types and skipLibCheck PASS');
  console.log(`Packed ${pack.entryCount} files, ${pack.size} bytes compressed`);
  if (keep) console.log('External package directory:', pkgDir);
} finally {
  if (!keep) await rm(work, { recursive: true, force: true });
}
