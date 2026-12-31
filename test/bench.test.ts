/** The benchmark: what its programs print, what follows from that, and where the result is kept. */
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { mkdir, mkdtemp, readdir, rm, writeFile } from 'node:fs/promises';
import type { AddressInfo } from 'node:net';
import { platform, tmpdir } from 'node:os';
import { join } from 'node:path';
import { after, test } from 'node:test';
import { machineAdvice, measuredSetup, parseBench, type Bench, type Gpu, type Machine, type Measured } from '../src/core/hardware.ts';
import { allowedGpus, linuxDisk, loadBench, renewBench, runBench, saveBench, torchBench } from '../src/node/bench.ts';
import { readMachine } from '../src/node/machine.ts';
import { makeServer } from '../src/node/server.ts';

const fixtures = join(import.meta.dirname, 'fixtures');
process.env.PATH = `${fixtures}:${process.env.PATH}`;
const state = await mkdtemp(join(tmpdir(), 'weightatlas-state-'));
process.env.XDG_STATE_HOME = state;
after(() => rm(state, { recursive: true }));

const steady = (best: number): Measured => ({ best, median: best * 0.98, runs: 15 }),
  gpu = (index: number, more: Partial<Gpu> = {}): Gpu => ({
    index,
    name: 'NVIDIA H100',
    vendor: 'nvidia',
    memory: 80e9,
    spec: null,
    ...more,
  }),
  machine = (...gpus: Gpu[]) =>
    ({ gpus, cpu: { numa: [], name: 'CPU', physical: 2 }, memory: {}, os: 'Linux', software: [] }) as unknown as Machine,
  bench = (...gpus: Bench['gpus']): Bench => ({ at: 0, software: 'Linux', gpus, notes: [] });

test('every run is printed, and the best kernel sets the limit', () => {
  // By hand: 4e9 bytes in 0.02 s are 200 GB/s. The kernel "left" reads 5e8 bytes in 0.002 s, 250 GB/s, which is the best.
  const { gpus, disk } = parseBench(`a library prints a warning here
disk 6e9
gpu 0
usable 19069665280
run read 0 4e9 0.02 0.0201 0.0205
run square 1e11 0 0.01 0.01 0.0125
run left 1e9 5e8 0.0021 0.002 0.004
run right 1e9 5e8 0.0025 0.0025 0.0025
run left 1e9 5e8 0.00205 0.0022
run left 2e9 5e8 0.004 nan
run right 2e9 5e8 0.0025 0.005
gpu 1
skip Less than 3 GB of its memory is free.
gpu 2
run read 0 4e9
gpu 3
run read 0 4e9 0.02
skip CUDA out of memory
`);
  assert.equal(disk, 6e9);
  assert.deepEqual(
    gpus.map(g => [g.index, g.problem]),
    [
      [0, undefined],
      [1, 'Less than 3 GB of its memory is free.'],
      [2, 'The benchmark printed no results.'],
      [3, 'CUDA out of memory'],
    ],
  );
  assert.equal(gpus[3].bandwidth, undefined, 'a GPU that failed halfway has no result');
  const [g] = gpus;
  assert.equal(g.usable, 19069665280);
  // The five runs of "left" with 1e9 operations take 2, 2.05, 2.1, 2.2 and 4 ms, in two rounds.
  assert.deepEqual([g.bandwidth!.best, Math.round(g.bandwidth!.median / 1e9), g.bandwidth!.runs], [250e9, 238, 5]);
  assert.deepEqual([g.flops!.best, g.flops!.median, g.flops!.runs], [1e13, 1e13, 3]);
  // For each batch size the better kernel: 1e9 / 2 ms and 2e9 / 2.5 ms, at 2 and 4 operations per byte.
  assert.deepEqual(g.sweep, [
    [2, 5e11],
    [4, 8e11],
  ]);
});

// Only Linux has direct reads. Elsewhere this tests everything but the flag.
const direct = platform() === 'linux' ? [] : [0];

test('the speed of the storage counts what was read, not what was asked for', async () => {
  // The end of this file fills neither a block of the benchmark nor one of the disk.
  const file = join(state, 'a name with spaces $HOME.bin'),
    size = 150e6 + 1;
  await writeFile(file, new Uint8Array(size));
  const t0 = performance.now(),
    speed = (await linuxDisk(file, ...direct))!,
    seconds = (performance.now() - t0) / 1000;
  // The whole call takes longer than the reads in it.
  assert.ok(speed >= size / seconds && speed < 1e12, `${speed} bytes per second, ${seconds} s in total`);
  await writeFile(file, new Uint8Array(50e6));
  assert.equal(await linuxDisk(file, ...direct), undefined, 'too little to measure');
});

test('an error of the storage benchmark does not show the path', async () => {
  await assert.rejects(linuxDisk(join(state, 'missing.bin'), ...direct), {
    message: 'The file cannot be read around the file cache (ENOENT).',
  });
});

test('several GPUs add up what each of them reached', () => {
  const m = machine(gpu(0), gpu(1), gpu(2, { memory: 40e9 }), gpu(3)),
    b = bench(
      { index: 0, bandwidth: steady(3e12), flops: steady(8e14) },
      { index: 1, bandwidth: steady(2e12), flops: steady(9e14) },
      { index: 2, bandwidth: steady(1e12), flops: steady(1e14) },
      { index: 3, problem: 'In use.' },
    );
  const all = measuredSetup(m, b)!;
  assert.deepEqual([all.gpus.map(g => g.index), all.bandwidth, all.flops, all.memory], [[0, 1, 2], 6e12, 18e14, 200e9]);
  // A limit for two of them must hold for any two, so each number is the sum of the two highest.
  const two = measuredSetup(m, b, 2)!;
  assert.deepEqual([two.gpus.map(g => g.index), two.bandwidth, two.flops, two.memory], [[0, 1], 5e12, 17e14, 160e9]);
  assert.deepEqual([measuredSetup(m, null), measuredSetup(m, bench({ index: 0, problem: 'In use.' }))], [null, null]);
  assert.equal(measuredSetup(m, bench({ index: 0, bandwidth: steady(3e12) }))!.flops, null);
  // A result for a GPU that is no longer there does not count.
  assert.equal(measuredSetup(machine(gpu(1)), b)!.bandwidth, 2e12);
});

test('the benchmark tells how much memory a GPU has if the system does not', () => {
  const { gpus } = parseBench('gpu 0\nmemory 16402911232\nrun read 0 4e9 0.05'),
    unknown = machine(gpu(0, { memory: null }));
  assert.equal(measuredSetup(unknown, bench(...gpus))!.memory, 16402911232);
  // What the system says counts, if it says something.
  assert.equal(measuredSetup(machine(gpu(0)), bench(...gpus))!.memory, 80e9);
  // Without either there is no limit, because nobody knows what fits.
  assert.equal(measuredSetup(unknown, bench({ index: 0, bandwidth: steady(8e10) })), null);
});

test('CUDA finds the GPUs that are to be measured', async () => {
  const dir = await mkdtemp(join(state, 'python-')),
    asked = async (...uuids: string[]) =>
      (
        await torchBench(
          uuids.map((uuid, index) => gpu(index, { uuid })),
          dir,
        )
      ).trim();
  process.env.WEIGHTATLAS_PYTHON = join(dir, 'python');
  await writeFile(process.env.WEIGHTATLAS_PYTHON, '#!/bin/sh\necho "$CUDA_VISIBLE_DEVICES"', { mode: 0o755 });
  try {
    assert.equal(await asked('GPU-aaa', 'GPU-bbb'), 'GPU-aaa,GPU-bbb');
    // The UUID of a Jetson as nvidia-smi prints it. With it, CUDA finds no GPU.
    assert.equal(await asked('b1daf7fc-9537-5e5e-a079-0f55914fb847'), '0');
  } finally {
    delete process.env.WEIGHTATLAS_PYTHON;
  }
});

test('a disturbed or outdated benchmark is reported', () => {
  const titles = (b: Bench, m = machine(gpu(0), gpu(1))) => machineAdvice(m, null, b).map(a => a.title),
    ok = { bandwidth: steady(3e12), flops: steady(8e14), busy: { util: 5, memUsed: 1e9, programs: [] } };
  assert.deepEqual(titles(bench({ index: 0, ...ok }, { index: 1, ...ok })), []);
  assert.deepEqual(titles(bench({ index: 0, ...ok, bandwidth: { best: 3e12, median: 1e12, runs: 15 } })), [
    'The benchmark of GPU 0 was disturbed',
  ]);
  assert.deepEqual(titles(bench({ index: 1, ...ok, busy: { util: 88, memUsed: 2e10, programs: ['python3'] } })), [
    'GPU 1 was already 88% busy before the benchmark',
  ]);
  assert.deepEqual(
    titles(bench({ index: 0, ...ok }, { index: 1, busy: { util: 88, memUsed: 7e10, programs: ['vllm'] }, problem: 'It is full.' })),
    ['GPU 1 was not measured'],
  );
  const old = { ...bench({ index: 0, ...ok }), software: 'NVIDIA driver 550.54.15' },
    now = { ...machine(gpu(0)), software: [['NVIDIA driver', '570.10']] } as Machine;
  assert.deepEqual(titles(old, now), ['The benchmark ran with other software']);
});

test('a result is kept for the machine that it was measured on', async () => {
  const b = bench({ index: 0, bandwidth: steady(3e12) }),
    here = machine(gpu(0, { uuid: 'GPU-aaa' }), gpu(1, { uuid: 'GPU-bbb' })),
    // The same model of server with a home folder on the same network drive.
    twin = machine(gpu(0, { uuid: 'GPU-ccc' }), gpu(1, { uuid: 'GPU-ddd' }));
  assert.equal(await loadBench(here), null);
  await saveBench(here, b);
  assert.deepEqual(await loadBench(here), b);
  assert.equal(await loadBench(twin), null);
  const folder = join(state, 'weightatlas'),
    [file] = await readdir(folder);
  assert.ok(!file.includes('aaa'), 'the name of the file does not reveal the machine');
  for (const broken of ['{"version":', '{"version":0,"bench":{}}', 'null']) {
    await writeFile(join(folder, file), broken);
    assert.equal(await loadBench(here), null, broken);
  }
});

test('the server knows the last result of this machine', async () => {
  const b = bench({ index: 0, bandwidth: steady(3e12) });
  await saveBench(await readMachine(), b);
  const server = makeServer('/nowhere', [], 'secret').listen(0, '127.0.0.1');
  await new Promise(r => server.once('listening', r));
  try {
    const url = `http://127.0.0.1:${(server.address() as AddressInfo).port}/api/machine`,
      answer = await fetch(url, { method: 'POST', headers: { 'X-Weight-Atlas': 'secret' }, body: '{}' });
    assert.deepEqual((await answer.json()).bench, b);
  } finally {
    server.close();
  }
});

test('a benchmark that measures nothing does not replace an earlier result', async () => {
  const m = machine(gpu(0, { uuid: 'GPU-eee' })),
    b = bench({ index: 0, bandwidth: steady(3e12) });
  await saveBench(m, b);
  process.env.WEIGHTATLAS_PYTHON = '/nonexistent/python';
  try {
    await assert.rejects(renewBench(m, null, b), /the earlier result stays\. The GPU benchmark needs PyTorch\./);
  } finally {
    delete process.env.WEIGHTATLAS_PYTHON;
  }
  assert.deepEqual(await loadBench(m), b);
});

test('CUDA_VISIBLE_DEVICES decides which GPUs may be measured', () => {
  const list = [0, 1, 2].map(i => gpu(i, { uuid: `GPU-${i}${i}${i}-abc` })),
    index = (allowed?: string) => allowedGpus(list, allowed).map(g => g.index);
  assert.deepEqual(index(), [0, 1, 2]);
  assert.deepEqual([index('2,0'), index(' 1 '), index('GPU-111')], [[2, 0], [1], [1]]);
  // CUDA ignores everything after the first entry that it does not know, and an empty list hides all GPUs.
  assert.deepEqual([index('1,7,0'), index('-1'), index(''), index('NoDevFiles')], [[1], [], [], []]);
});

const noPython = spawnSync('python3', ['--version']).status === 0 ? false : 'needs python3';
test('the benchmark finds PyTorch where the user has it, and runs no code from the current folder', { skip: noPython }, async () => {
  const folder = await mkdtemp(join(tmpdir(), 'wa-')),
    [model, own] = ['model', 'own'].map(x => join(folder, x)),
    before = process.cwd(),
    measure = async () => parseBench(await torchBench([gpu(0), gpu(1), gpu(2)], own)).gpus;
  await mkdir(model);
  await mkdir(own);
  // An empty entry is common, and means the current folder. Downloaded models can contain anything.
  await writeFile(join(model, 'torch.py'), 'raise SystemExit("ran code from the model")');
  process.chdir(model);
  process.env.PYTHONPATH = `:${join(fixtures, 'packages')}`;
  try {
    const gpus = await measure();
    assert.ok(gpus[0].bandwidth && gpus[0].flops && gpus[2].bandwidth);
    assert.match(gpus[1].problem!, /^Less than 3 GB of its memory is free/);
    // The user can set this for all programs. Python then skips every assert.
    process.env.PYTHONOPTIMIZE = '1';
    assert.match((await measure())[1].problem!, /^Less than 3 GB of its memory is free/);
    process.env.FAKE_NO_GPU = '1';
    await assert.rejects(
      measure(),
      /^Error: PyTorch cannot use the GPU: The NVIDIA driver on your system is too old \(found version 12060\)$/,
    );
    delete process.env.FAKE_NO_GPU;
    // The path of the interpreter can start at the current folder.
    await writeFile(join(model, 'python'), `#!/bin/sh\nexec python3 "$@"`, { mode: 0o755 });
    process.env.WEIGHTATLAS_PYTHON = './python';
    assert.ok((await measure())[0].bandwidth);
  } finally {
    process.chdir(before);
    for (const name of ['PYTHONPATH', 'PYTHONOPTIMIZE', 'FAKE_NO_GPU', 'WEIGHTATLAS_PYTHON']) delete process.env[name];
    await rm(folder, { recursive: true });
  }
});

test('every GPU is measured on its own', async () => {
  process.env.WEIGHTATLAS_PYTHON = join(fixtures, 'python-with-torch');
  const m = await readMachine(),
    gpus = m.gpus.filter(g => g.vendor === 'nvidia'),
    // The fake PyTorch reads 4 GB in 0.010 to 0.017 seconds.
    speed = (i: number) => [i, 4e9 / Number(`0.01${i}`)],
    best = (b: Bench) => b.gpus.map(g => [g.index, g.bandwidth?.best]);
  try {
    const all = await runBench({ ...m, gpus }, null);
    assert.deepEqual(best(all), [0, 1, 2, 3, 4, 5, 6, 7].map(speed));
    // Read before the start from the fake nvidia-smi: GPU 3 is 93% busy, and two programs use its memory.
    assert.deepEqual([all.gpus[3].busy!.util, all.gpus[3].busy!.programs], [93, ['python3 (22.0 GB)', 'Xorg (105 MB)']]);
    assert.match(all.software, /NVIDIA driver 550\.54\.15/);
    process.env.CUDA_VISIBLE_DEVICES = '5,1,2';
    const split = gpus.map(g => (g.index === 1 ? { ...g, modes: [['MIG', 'Enabled']] as [string, string][] } : g)),
      some = await runBench({ ...m, gpus: split }, null);
    assert.deepEqual(best(some), [[1, undefined], speed(2), speed(5)]);
    assert.equal(some.gpus[0].problem, 'It is split into instances (MIG), which are not supported.');
  } finally {
    delete process.env.CUDA_VISIBLE_DEVICES;
    delete process.env.WEIGHTATLAS_PYTHON;
  }
});
