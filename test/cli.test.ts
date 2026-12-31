/** Runs the command line as users do: bundled, and through npm. */
import assert from 'node:assert/strict';
import { execFile, spawn } from 'node:child_process';
import { once } from 'node:events';
import { copyFile, mkdir, mkdtemp, readFile, rm, stat, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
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
    outdir: join(dir, 'dist'),
    outExtension: { '.js': '.mjs' },
  });
  await copyFile('package.json', join(dir, 'package.json'));
});
after(() => rm(dir, { recursive: true }));

const start = (file: string, args: string[]) =>
  new Promise<{ code: number; out: string; err: string }>(ok => {
    execFile(file, args, { cwd: dir }, (e, out, err) => ok({ code: e ? Number(e.code) : 0, out, err }));
  });
const run = (...args: string[]) => start(process.execPath, [join(dir, 'dist/cli.mjs'), ...args]);
const NAME = 'model.layers.0.mlp.up_proj.weight';
/** One 8 × 8 matrix filled with `value`. */
async function writeModel(folder: string, value: number): Promise<void> {
  await mkdir(join(dir, folder), { recursive: true });
  await writeFile(
    join(dir, folder, 'model.safetensors'),
    encodeSafetensors([{ name: NAME, shape: [8, 8], data: new Float32Array(64).fill(value) }]),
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

test('check says which values it could not compare', async () => {
  await writeModel('good', 0.5);
  await writeModel('broken', NaN);
  const r = await run('check', 'good', '--baseline', 'broken');
  assert.equal(r.code, 0, r.err);
  assert.match(r.out, /Not compared, because of NaN or infinity: 64 values in 1 tensor\./);
  assert.doesNotMatch(r.out, /0%|exact/);
  const report = await run('check', 'good', '--baseline', 'broken', '--markdown');
  assert.match(report.out, /Not compared, because of NaN or infinity: 64 values in 1 tensor\./);
  assert.doesNotMatch(report.out, /0%|exact/);
});

test('the JSON report can be parsed, printed through npm or saved', async () => {
  await writeModel('good', 0.5);
  await writeModel('broken', NaN);
  const printed = await start('npm', ['start', '--silent', '--', 'check', 'good', '--json', '--fail-on', 'never']);
  assert.equal(printed.code, 0, printed.err);
  assert.equal(JSON.parse(printed.out).tensors[0].stats.rms, 0.5);

  const saved = await run('check', 'broken', '--json', '--output', 'report.json');
  assert.equal(saved.code, 1, 'NaN is a critical finding'); // the report does not hide it from a pipeline
  assert.match(saved.out, /^broken: 64 parameters.*CRITICAL.*Saved the report in report\.json\n$/s);
  const report = JSON.parse(await readFile(join(dir, 'report.json'), 'utf8'));
  assert.equal(report.tensors[0].name, NAME);
  assert.equal(report.tensors[0].stats.nan, 64);

  await run('check', 'good', '--markdown', '--output', 'report.md');
  assert.match(await readFile(join(dir, 'report.md'), 'utf8'), /^# good\n/);
});

test('an output that cannot be written stops before the scan', async () => {
  await writeModel('good', 0.5);
  const weights = join(dir, 'good/model.safetensors'),
    original = await readFile(weights);
  for (const [args, message] of [
    [['--output', 'report.json'], /--output needs --json or --markdown/],
    [['--json', '--output', 'missing/report.json'], /Cannot write to missing\/report\.json/],
    [['--json', '--output', 'good'], /Cannot write to good/],
    [['--json', '--output', 'good/model.safetensors'], /is a model file/],
  ] as const) {
    const r = await run('check', 'good', ...args);
    assert.equal(r.code, 2);
    assert.equal(r.out, '');
    assert.match(r.err, message);
  }
  assert.deepEqual(await readFile(weights), original);
});

test('the link holds the access token, and other users cannot see it', async () => {
  await writeModel('good', 0.5);
  await mkdir(join(dir, 'dist/web'), { recursive: true });
  await writeFile(join(dir, 'dist/web/index.html'), 'app');
  // Stand-ins for the programs that open a browser. They record what every user of the machine can see, and the link file.
  const bin = join(dir, 'bin'),
    seen = join(dir, 'seen');
  await mkdir(bin);
  for (const name of ['open', 'xdg-open'])
    await writeFile(
      join(bin, name),
      `#!/bin/sh\ncp -p "$1" "${seen}.file"\nls -ld "$(dirname "$1")" > "${seen}.folder"\necho "$@" > "${seen}"\n`,
      {
        mode: 0o755,
      },
    );
  const child = spawn(process.execPath, [join(dir, 'dist/cli.mjs'), '--port', '0', 'good'], {
    cwd: dir,
    env: { ...process.env, PATH: `${bin}:${process.env.PATH}` },
  });
  try {
    let out = '';
    child.stdout.on('data', d => {
      out += d;
    });
    for (let i = 0; i < 200 && !out.includes('to stop'); i++) await new Promise(r => setTimeout(r, 25));
    // "localhost" can also mean ::1, where another user could wait for the token.
    const [, link, token] = /running at (http:\/\/127\.0\.0\.1:\d+\/#token=([0-9a-f]{32}))\n/.exec(out) ?? [];
    assert.ok(link, out);
    const files = new URL('/api/files', link);
    assert.equal((await fetch(files)).status, 401);
    assert.equal((await (await fetch(files, { headers: { 'X-Weight-Atlas': token } })).json()).length, 1);

    const opened = async () => readFile(seen, 'utf8').catch(() => '');
    for (let i = 0; i < (process.platform === 'darwin' ? 200 : 20) && !(await opened()); i++) await new Promise(r => setTimeout(r, 25));
    assert.doesNotMatch(await opened(), new RegExp(token));
    if (process.platform !== 'darwin') return assert.equal(await opened(), '');
    assert.match(await opened(), /\.webloc\n$/);
    assert.ok((await readFile(`${seen}.file`, 'utf8')).includes(`<string>${link}</string>`));
    assert.equal((await stat(`${seen}.file`)).mode & 0o777, 0o600);
    assert.match(await readFile(`${seen}.folder`, 'utf8'), /^drwx------/);
    // Nothing is left behind, and the tool still ends as any other program that was stopped.
    child.kill('SIGINT');
    const [code, signal] = await once(child, 'exit');
    assert.deepEqual([code, signal], [null, 'SIGINT']);
    await assert.rejects(stat(dirname((await opened()).trim())), /ENOENT/);
  } finally {
    child.kill();
  }
});
