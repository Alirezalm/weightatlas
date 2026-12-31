import assert from 'node:assert/strict';
import { execFile } from 'node:child_process';
import { mkdir, mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { after, before, test } from 'node:test';
import { build } from 'esbuild';
import { encodeSafetensors } from '../src/core/demo.ts';

let dir = '';
before(async () => {
  dir = await mkdtemp(join(tmpdir(), 'wa-cli-'));
  // The same bundle as "npm run build:cli", in a folder of its own, so the tests never run an old build.
  await build({
    entryPoints: ['src/node/cli.ts', 'src/node/worker.ts'],
    bundle: true,
    platform: 'node',
    format: 'esm',
    target: 'node22',
    outdir: dir,
    outExtension: { '.js': '.mjs' },
  });
});
after(() => rm(dir, { recursive: true }));

const run = (...args: string[]) =>
  new Promise<{ code: number; out: string; err: string }>(ok => {
    execFile(process.execPath, [join(dir, 'cli.mjs'), ...args], { cwd: dir }, (e, out, err) =>
      ok({ code: e ? Number(e.code) : 0, out, err }),
    );
  });
/** One matrix filled with `value`. */
async function writeModel(folder: string, value: number): Promise<void> {
  await mkdir(join(dir, folder), { recursive: true });
  await writeFile(
    join(dir, folder, 'model.safetensors'),
    encodeSafetensors([{ name: 'model.layers.0.mlp.up_proj.weight', shape: [8, 8], data: new Float32Array(64).fill(value) }]),
  );
}

test('check names both models when their folders have the same name', async () => {
  await writeModel('run1/ckpt', 1);
  await writeModel('run2/ckpt', 2);
  const r = await run('check', 'run1/ckpt', '--baseline', 'run2/ckpt', '--fail-on', 'never');
  assert.equal(r.code, 0, r.err);
  assert.match(r.out, /^run1\/ckpt: 64 parameters/);
  assert.match(r.out, /Compared with run2\/ckpt: 1 of 1 tensors matched/);
});
