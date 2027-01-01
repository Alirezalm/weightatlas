import assert from 'node:assert/strict';
import { test } from 'node:test';
import { demoModels, encodeSafetensors } from '../src/core/demo.ts';
import { groupModels, tellApart } from '../src/core/discover.ts';
import { decode } from '../src/core/dtype.ts';
import { moreOrLess, pct } from '../src/core/format.ts';
import { findFindings } from '../src/core/findings.ts';
import { metricById, metricPosition } from '../src/core/metrics.ts';
import { loadModel, matchTensors, matrixShape, parseName } from '../src/core/model.ts';
import { readRows } from '../src/core/reader.ts';
import { parseHeader } from '../src/core/safetensors.ts';
import { diffMarginals, HistogramBuilder, scanDiff, scanTensor, type Stats } from '../src/core/scan.ts';
import { computeSpectrum, symmetricEigenvalues } from '../src/core/spectrum.ts';
import { computeTile } from '../src/core/tiles.ts';
import { blob, open, openFiles, raw } from './files.ts';

const near = (a: number, b: number, tol = 1e-6) => assert.ok(Math.abs(a - b) <= tol * Math.max(1, Math.abs(b)), `${a} vs ${b}`);
/** Random numbers with a mean of zero and a standard deviation of one. */
const gaussian = (seed: number) => {
  const rand = seeded(seed);
  return () => Math.sqrt(-2 * Math.log(1 - rand())) * Math.cos(2 * Math.PI * rand());
};
/** The nearest BF16 number, as its bits. */
const bf16 = (x: number): number => {
  const [bits] = new Uint32Array(Float32Array.of(x).buffer),
    half = 0x8000 + (bits & 0xffff),
    up = half > 0x10000 || (half === 0x10000 && (bits >>> 16) & 1);
  return (bits >>> 16) + (up ? 1 : 0);
};
/** Random numbers in [0, 1) that are the same in every run. A simpler generator repeats along the rows, which is no noise. */
const seeded = (seed: number) => () => {
  seed = (seed + 0x6d2b79f5) | 0;
  let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
  return ((t ^ (t >>> 14)) >>> 0) / 2 ** 32;
};
const f32 = (shape: number[], data: number[]) => open(encodeSafetensors([{ name: 'x', shape, data: Float32Array.from(data) }]));

test('decodes every small float format', () => {
  const u16 = (...v: number[]) => Uint16Array.from(v).buffer;
  assert.deepEqual([...decode('F16', u16(0x3c00, 0xc000, 0x0001, 0x7c00, 0x7bff))], [1, -2, 2 ** -24, Infinity, 65504]);
  assert.deepEqual([...decode('BF16', u16(0x3f80, 0xc000, 0x7f80))], [1, -2, Infinity]);
  assert.deepEqual([...decode('F8_E4M3', Uint8Array.of(0x38, 0x7e, 0x7f, 0x01).buffer)], [1, 448, NaN, 2 ** -9]);
  assert.deepEqual([...decode('F8_E5M2', Uint8Array.of(0x3c, 0x7c, 0x01).buffer)], [1, Infinity, 2 ** -16]);
  assert.deepEqual([...decode('F8_E8M0', Uint8Array.of(127, 128, 117, 0, 254, 255).buffer)], [1, 2, 2 ** -10, 2 ** -127, 2 ** 127, NaN]);
  assert.deepEqual([...decode('I64', BigInt64Array.of(-5n, 9n).buffer)], [-5, 9]);
});

test('reports broken layouts', () => {
  const t = (a: number, b: number, n = 2) => ({ dtype: 'F32', shape: [n], data_offsets: [a, b] });
  assert.deepEqual(parseHeader({ a: t(0, 8), b: t(8, 16) }, 100, 116).issues, []);
  assert.match(parseHeader({ a: t(0, 8), b: t(8, 16) }, 100, 110).issues[0], /past the end/);
  assert.match(parseHeader({ a: t(0, 8), b: t(4, 12) }, 100, 112).issues[0], /overlaps/);
  assert.match(parseHeader({ a: t(0, 8, 3) }, 100, 108).issues[0], /shape needs 12/);
});

test('percentages', () => {
  assert.deepEqual([0, 1e-6, 0.5, 0.99999, 1, 1.11].map(pct), ['0%', '<0.01%', '50%', '>99.99%', '100%', '111%']);
});

test('unread tensors are reported as critical', async () => {
  const m = await f32([2, 2], [1, 2, 3, 4]);
  assert.equal(findFindings(m, new Map(), new Map([['x', 'disk error']]))[0].severity, 'critical');
});

test('groups shards, loose checkpoints and the Hugging Face cache', async () => {
  const d = blob(new Uint8Array(1)),
    f = (path: string) => ({ path, desc: { ...d, name: path.split('/').at(-1)! } });
  const m = await groupModels([
    f('hub/models--org--big/snapshots/abc/model-00001-of-00002.safetensors'),
    f('hub/models--org--big/snapshots/abc/model-00002-of-00002.safetensors'),
    f('runs/step_10.safetensors'),
    f('runs/step_2.safetensors'),
  ]);
  assert.deepEqual(
    m.map(x => [x.name, x.files.length]),
    [
      ['org/big', 2],
      ['runs / step_2', 1],
      ['runs / step_10', 1],
    ],
  );
});

test('files belong to one model if their numbers or the index say so', async () => {
  const d = blob(new Uint8Array(1)),
    grouped = async (names: string[], listed?: string[]) => {
      const files = names.map(name => ({ path: `org/name/${name}`, desc: { ...d, name } }));
      if (listed) {
        const index = { weight_map: Object.fromEntries(listed.map((file, i) => [`layers.${i}.weight`, file])) },
          name = 'model.safetensors.index.json';
        files.push({ path: `org/name/${name}`, desc: blob(new TextEncoder().encode(JSON.stringify(index)), name) });
      }
      return (await groupModels(files)).map(m => [m.name, m.files.map(f => f.name), m.index?.name]);
    },
    index = 'model.safetensors.index.json';
  // As in DeepSeek V3, Kimi K2, and Qwen3.5.
  for (const names of [
    ['model-00001-of-000163.safetensors', 'model-00002-of-000163.safetensors'],
    ['model-9-of-61.safetensors', 'model-10-of-61.safetensors'],
    ['model.safetensors-00001-of-00002.safetensors', 'model.safetensors-00002-of-00002.safetensors'],
  ])
    assert.deepEqual(await grouped(names, names), [['name', names, index]]);
  // As in Qwen3.8 FP8, Step 3.5 Flash, and GLM-4.6. Their numbers alone do not say enough.
  for (const names of [
    ['layers-0.safetensors', 'layers-1.safetensors', 'mtp.safetensors', 'outside.safetensors'],
    ['model-00001.safetensors', 'model-00002.safetensors'],
    ['model-00001-of-00002.safetensors', 'model-00002-of-00002.safetensors', 'mtp.safetensors'],
  ])
    assert.deepEqual(await grouped(names, names), [['name', names, index]]);
  // The index of MiniMax M2 leaves out some of the numbered files.
  const numbered = ['model-00000-of-00003.safetensors', 'model-00001-of-00003.safetensors', 'model-00002-of-00003.safetensors'];
  assert.deepEqual(await grouped(numbered, numbered.slice(0, 2)), [['name', numbered, index]]);
  // A file that the index does not name is another model. So are all files without an index.
  assert.deepEqual(await grouped(['a.safetensors', 'b.safetensors', 'draft.safetensors'], ['a.safetensors', 'b.safetensors']), [
    ['name', ['a.safetensors', 'b.safetensors'], index],
    ['name / draft', ['draft.safetensors'], undefined],
  ]);
  assert.equal((await grouped(['layers-0.safetensors', 'layers-1.safetensors'])).length, 2);
});

test('without an index, the numbers tell whether files are missing', async () => {
  const x = { dtype: 'F32', shape: [1], data: Float32Array.of(1) },
    issues = async (...names: string[]) => (await openFiles(Object.fromEntries(names.map((n, i) => [n, raw({ [`t${i}`]: x })])))).issues;
  assert.deepEqual(await issues('model-00001-of-000003.safetensors', 'model-00003-of-000003.safetensors'), ['Found 2 of 3 shards']);
  // MiniMax M2 counts from 0 to one less than the total, and gpt-oss from 0 to the total.
  assert.deepEqual(await issues('model-00000-of-00002.safetensors', 'model-00001-of-00002.safetensors'), []);
  const all = ['model-00000-of-00002.safetensors', 'model-00001-of-00002.safetensors', 'model-00002-of-00002.safetensors'];
  assert.deepEqual(await issues(...all), []);
  assert.deepEqual(await issues(all[0], all[2]), ['Found 2 of 3 shards']);
});

test('a config that cannot be read says why, and only broken JSON is called invalid', async () => {
  const weights = blob(raw({ a: { dtype: 'F32', shape: [2], data: Float32Array.of(1, 2) } })),
    issues = async (text: string, size = text.length) => {
      const config = { ...blob(new TextEncoder().encode(text), 'config.json'), size };
      const [entry] = await groupModels([weights, config].map(desc => ({ path: `m/${desc.name}`, desc })));
      return (await loadModel(entry)).issues;
    };
  assert.deepEqual(await issues('{}'), []);
  assert.deepEqual(await issues('{'), ['config.json is not valid JSON']);
  // It was replaced by a shorter one after the folder was listed.
  assert.deepEqual(await issues('{}', 5), ['config.json: wanted 5 bytes at 0, got 2 (file truncated or changed)']);
});

test('the kurtosis tells flat distributions from a Gaussian', async () => {
  const n = 4096,
    kurtosis = async (value: (i: number) => number) => {
      const m = await open(
          raw({ 'a.weight': { dtype: 'F32', shape: [64, 64], data: Float32Array.from({ length: n }, (_, i) => value(i)) } }),
        ),
        t = m.tensors[0];
      return metricById('kurtosis')!.get(t, (await scanTensor(t.ref)).stats, undefined);
    };
  assert.equal(await kurtosis(i => (i % 2 ? 1 : -1)), 1);
  // Evenly spread, as PyTorch initializes linear layers: 1.8 for many values, and this for n of them.
  const flat = await kurtosis(i => (i - (n - 1) / 2) / n);
  near(flat, (3 * (3 * n * n - 7)) / (5 * (n * n - 1)), 1e-6);
  // Such layers stand apart on the color scale, too.
  const at = (x: number) => metricPosition(metricById('kurtosis')!, [1, 100], x);
  assert.ok(at(1) < at(flat) && at(flat) < at(3) && at(3) < at(30), 'in order');
});

test('an index is out of date, but nothing is missing, if every tensor is in another file', async () => {
  const x = { dtype: 'F32', shape: [2], data: Float32Array.of(1, 2) },
    problems = async (weight_map: Record<string, string>) => {
      const m = await openFiles({ 'model.safetensors': raw({ a: x, b: x }), 'model.safetensors.index.json': { weight_map } });
      return [m.issues, m.outdated, findFindings(m, new Map()).map(f => [f.id, f.severity])];
    },
    [first, second] = ['model-00001-of-00002.safetensors', 'model-00002-of-00002.safetensors'];
  assert.deepEqual(await problems({ a: 'model.safetensors', b: 'model.safetensors' }), [[], [], []]);
  // As in mlx-community/gemma-3-4b-it-4bit, which has the index of the original model.
  assert.deepEqual(await problems({ a: first, b: second }), [[], [first, second], [['index', 'info']]]);
  assert.deepEqual((await problems({ a: first, c: second }))[0], [`Missing shard: ${second}`]);
  assert.deepEqual((await problems({ a: 'model.safetensors', c: 'model.safetensors' }))[0], [
    '1 tensor(s) listed in the index are absent from their shard, e.g. c',
  ]);
});

test('models with the same folder name get names that differ', async () => {
  const d = blob(new Uint8Array(1)),
    f = (path: string, chosen = false) => ({ path, chosen, desc: { ...d, name: path.split('/').at(-1)! } }),
    names = async (...files: ReturnType<typeof f>[]) => (await groupModels(files)).map(m => m.name);
  assert.deepEqual(await names(f('models/run1/ckpt/model.safetensors'), f('models/run2/ckpt/model.safetensors')), [
    'run1/ckpt',
    'run2/ckpt',
  ]);
  // No more folders than it takes.
  assert.deepEqual(
    await names(f('a/run1/ckpt/model.safetensors'), f('b/run1/ckpt/model.safetensors'), f('a/run2/ckpt/model.safetensors')),
    ['a/run1/ckpt', 'b/run1/ckpt', 'run2/ckpt'],
  );
  assert.deepEqual(await names(...['run1', 'run2'].flatMap(r => [f(`${r}/ckpt/a.safetensors`), f(`${r}/ckpt/b.safetensors`)])), [
    'run1/ckpt / a',
    'run1/ckpt / b',
    'run2/ckpt / a',
    'run2/ckpt / b',
  ]);
  // Two revisions of one model in the Hugging Face cache.
  const hub = 'hub/models--org--big/snapshots';
  assert.deepEqual(await names(f(`${hub}/0123456789/model.safetensors`), f(`${hub}/abcdef0123/model.safetensors`)), [
    'org/big (0123456)',
    'org/big (abcdef0)',
  ]);
  // A file that was given directly is named after itself, not after its folder.
  assert.deepEqual(await names(f('Downloads/llama.safetensors', true)), ['llama']);
  assert.deepEqual(await names(f('run1/model.safetensors', true), f('run2/model.safetensors', true)), ['run1/model', 'run2/model']);
});

test('a second folder with a known name gets a number when its parents are unknown', async () => {
  const open = () => groupModels([{ path: 'ckpt/model.safetensors', desc: blob(new Uint8Array(1)) }]),
    list = await open();
  for (let i = 0; i < 2; i++) {
    const added = await open();
    tellApart(added, list);
    list.push(...added);
  }
  assert.deepEqual(
    list.map(m => m.name),
    ['ckpt', 'ckpt (2)', 'ckpt (3)'],
  );
  assert.equal(new Set(list.map(m => m.id)).size, 3);
});

test('compares two numbers without calling a small difference none', () => {
  for (const [x, y, text] of [
    [300, 300, 'the same'],
    [102, 100, '2% more'],
    [98, 100, '2% less'],
    [100.4, 100, '0.4% more'],
    [1e6 + 1, 1e6, '<0.01% more'],
    [150, 100, '50% more'],
    [100, 150, '33.3% less'],
    [200, 100, '2× as much'],
    [100, 200, '2× less'],
    [100, 1234, '12.3× less'],
  ] as [number, number, string][])
    assert.equal(moreOrLess(x, y), text, `${x} and ${y}`);
});

test('parses names and shapes', () => {
  assert.deepEqual(parseName('model.layers.12.mlp.experts.3.w1.weight'), {
    layer: 12,
    stack: 'model.layers',
    role: 'mlp.experts.*.w1.weight',
  });
  assert.equal(parseName('lm_head.weight').layer, -1);
  assert.deepEqual(matrixShape([64, 3, 7, 7]), [64, 147]);
  assert.deepEqual(matrixShape([32, 2880, 90]), [92160, 90]);
  assert.deepEqual(matrixShape([]), [1, 1]);
});

test('statistics match a direct calculation', async () => {
  const data = Array.from({ length: 40 * 50 }, (_, i) => Math.sin(i * 1.7) * (i % 13 ? 0.1 : 2));
  const { stats: s, marginals: m } = await scanTensor((await f32([40, 50], data)).tensors[0].ref);
  const v = Array.from(Float32Array.from(data)),
    n = v.length,
    mean = v.reduce((a, b) => a + b) / n;
  const mom = (k: number) => v.reduce((a, b) => a + (b - mean) ** k, 0) / n;
  near(s.mean, mean);
  near(s.std, Math.sqrt(mom(2)));
  near(s.kurtosis, mom(4) / mom(2) ** 2);
  assert.equal(s.min, Math.min(...v));
  assert.equal(s.max, Math.max(...v));
  assert.equal(s.zeros, v.filter(x => x === 0).length);
  assert.equal(
    s.hist.bins.reduce((a, b) => a + b, 0),
    n,
  );
  near(m.rowRms[3], Math.sqrt(v.slice(150, 200).reduce((a, b) => a + b * b, 0) / 50));
  near(m.colRms[7], Math.sqrt(v.filter((_, i) => i % 50 === 7).reduce((a, b) => a + b * b, 0) / 40));
});

test('counts NaN, infinity, dead rows and dead columns', async () => {
  const data = Array.from({ length: 400 }, (_, i) => (Math.floor(i / 20) === 4 || i % 20 === 9 ? 0 : 1 + i));
  data[0] = NaN;
  data[1] = Infinity;
  const { stats: s } = await scanTensor((await f32([20, 20], data)).tensors[0].ref);
  assert.deepEqual([s.nan, s.inf, s.deadRows, s.deadCols], [1, 1, 1, 1]);
  assert.ok(Number.isFinite(s.mean) && Number.isFinite(s.max));
});

test('NaN is not zero: such rows and columns are not dead and have no magnitude', async () => {
  // Line 0 is NaN, line 7 is zero, line 8 is zero except for one NaN. All others are ones, except for a four in place 9.
  const at = (line: number, place: number) =>
    line === 0 || (line === 8 && place === 2) ? NaN : line === 7 || line === 8 ? 0 : place === 9 ? 4 : 1;
  for (const turned of [false, true]) {
    const data = Array.from({ length: 400 }, (_, i) => (turned ? at(i % 20, Math.floor(i / 20)) : at(Math.floor(i / 20), i % 20))),
      m = await f32([20, 20], data),
      { stats: s, marginals } = await scanTensor(m.tensors[0].ref),
      [lines, places] = turned ? [marginals.colRms, marginals.rowRms] : [marginals.rowRms, marginals.colRms];
    assert.deepEqual([s.deadRows, s.deadCols], turned ? [0, 1] : [1, 0]);
    assert.ok(Number.isNaN(lines[0]));
    assert.equal(lines[8], 0);
    near(lines[1], Math.sqrt((19 + 16) / 20));
    // 17 ones and two zeros in the 19 finite lines, and one value less in place 2.
    near(places[0], Math.sqrt(17 / 19));
    near(places[2], Math.sqrt(17 / 18));
    const [ratio, index] = turned ? [s.rowPeak, s.rowPeakIndex] : [s.colPeak, s.colPeakIndex],
      [level, first] = turned ? [s.colPeak, s.colPeakIndex] : [s.rowPeak, s.rowPeakIndex];
    near(ratio, 4);
    assert.equal(index, 9);
    near(level, 1);
    assert.equal(first, 1); // line 0 has no magnitude
    assert.deepEqual(
      findFindings(m, new Map([['x', s]])).map(f => f.id),
      ['nonfinite', 'dead'],
    );
  }
});

test('a tensor with NaN is neither constant nor zero', async () => {
  for (const value of [0, 2]) {
    const m = await f32([2, 2], [value, NaN, NaN, value]),
      { stats } = await scanTensor(m.tensors[0].ref);
    assert.deepEqual(
      findFindings(m, new Map([['x', stats]])).map(f => f.id),
      ['nonfinite'],
    );
  }
});

test('values that cannot be compared are left out, not counted as equal', async () => {
  const ref = async (data: number[]) => (await f32([2, 4], data)).tensors[0].ref,
    ones = await ref([1, 1, 1, 1, 1, 1, 1, 1]),
    holes = await ref([NaN, NaN, NaN, Infinity, 1, 3, NaN, 1]),
    d = await scanDiff(ones, holes);
  assert.deepEqual([d.skipped, d.maxDelta], [5, 2]);
  near(d.changed, 1 / 3);
  near(d.relative, 2 / Math.sqrt(3));
  const m = await diffMarginals(ones, holes);
  assert.ok(Number.isNaN(m.rowRms[0]) && Number.isNaN(m.colRms[2]));
  near(m.rowRms[1], Math.sqrt(4 / 3));
  near(m.colRms[1], 2);
  // Nothing is left to compare here, so nothing is known about the change.
  const none = await scanDiff(ones, await ref(Array(8).fill(NaN)));
  assert.equal(none.skipped, 8);
  assert.deepEqual([none.relative, none.cosine, none.sqnr, none.changed, none.maxDelta], [NaN, NaN, NaN, NaN, NaN]);
});

test('histogram growth keeps exact counts', () => {
  const h = new HistogramBuilder(),
    values = [0.5, -0.5, 0.9, -0.9];
  h.fit(0.9);
  for (const x of values) h.bins[Math.floor((x * 1024) / h.range) + 1024]++;
  h.fit(100);
  assert.equal(h.range, 128);
  for (const x of values) assert.ok(h.bins[Math.floor((x * 1024) / h.range) + 1024] > 0);
  assert.equal(
    h.bins.reduce((a, b) => a + b, 0),
    4,
  );
});

test('dequantizes MLX affine weights at several bit widths', async () => {
  for (const bits of [2, 3, 4, 6, 8]) {
    const cols = 64,
      rows = 2,
      q = Array.from({ length: rows * cols }, (_, i) => (i * 7 + 3) % 2 ** bits);
    let big = 0n;
    q.forEach((x, i) => {
      big |= BigInt(x) << BigInt(i * bits);
    });
    const packed = new Uint32Array((rows * cols * bits) / 32).map((_, i) => Number((big >> BigInt(32 * i)) & 0xffffffffn));
    const m = await open(
      raw({
        'a.weight': { dtype: 'U32', shape: [rows, (cols * bits) / 32], data: packed },
        'a.scales': { dtype: 'F32', shape: [rows, 1], data: Float32Array.of(0.5, 2) },
        'a.biases': { dtype: 'F32', shape: [rows, 1], data: Float32Array.of(-1, 3) },
      }),
      { quantization: { bits, group_size: 64 } },
    );
    assert.equal(m.tensors.length, 1);
    assert.deepEqual([m.tensors[0].dtype, m.tensors[0].shape], [`Q${bits} g64`, [2, 64]]);
    assert.deepEqual(
      [...(await readRows(m.tensors[0].ref, 0, 2))],
      q.map((x, i) => (i < 64 ? x * 0.5 - 1 : x * 2 + 3)),
    );
    assert.deepEqual(
      [...(await readRows(m.tensors[0].ref, 1, 2))],
      q.slice(64).map(x => x * 2 + 3),
    );
  }
});

test('tiles agree with the values they summarise', async () => {
  const rows = 1100,
    cols = 700,
    data = Array.from({ length: rows * cols }, (_, i) => Math.cos(i) * (1 + (i % 5)));
  const ref = (await f32([rows, cols], data)).tensors[0].ref,
    v = Float32Array.from(data);
  const exact = await computeTile(ref, null, { lr: 0, lc: 0, tr: 1, tc: 1 });
  assert.deepEqual([exact.rows, exact.cols], [512, 188]);
  assert.equal(exact.data[(5 * 188 + 9) * 4], v[(512 + 5) * cols + 512 + 9]);
  const t = await computeTile(ref, null, { lr: 2, lc: 1, tr: 0, tc: 0 });
  assert.deepEqual([t.rows, t.cols], [275, 350]);
  const block = [0, 1, 2, 3].flatMap(r => [0, 1].map(c => v[(40 + r) * cols + 20 + c]));
  const cell = (10 * 350 + 10) * 4;
  assert.equal(Math.abs(t.data[cell]), Math.max(...block.map(Math.abs)));
  near(t.data[cell + 1], Math.sqrt(block.reduce((a, b) => a + b * b, 0) / 8));
});

test('eigenvalues and spectrum', async () => {
  const n = 30,
    g = new Float64Array(n * n);
  for (let i = 0; i < n; i++) {
    g[i * n + i] = 2;
    if (i) g[i * n + i - 1] = g[(i - 1) * n + i] = -1;
  }
  const e = symmetricEigenvalues(g.slice(), n).sort();
  e.forEach((x, k) => {
    near(x, 2 - 2 * Math.cos(((k + 1) * Math.PI) / (n + 1)), 1e-9);
  });
  // Dense case: trace and squared Frobenius norm must be preserved.
  const a = new Float64Array(n * n);
  for (let i = 0; i < n; i++) for (let j = 0; j <= i; j++) a[i * n + j] = a[j * n + i] = Math.sin(i * 3 + j * 5 + i * j);
  const w = symmetricEigenvalues(a.slice(), n);
  near(
    w.reduce((s, x) => s + x, 0),
    Array.from({ length: n }, (_, i) => a[i * n + i]).reduce((s, x) => s + x, 0),
    1e-9,
  );
  near(
    w.reduce((s, x) => s + x * x, 0),
    a.reduce((s, x) => s + x * x, 0),
    1e-9,
  );
  // Rank two, in both orientations.
  for (const [r, c] of [
    [90, 40],
    [40, 90],
  ]) {
    const m = await f32(
      [r, c],
      Array.from({ length: r * c }, (_, i) => 3 * Math.sin(Math.floor(i / c)) * Math.cos(i % c) + (Math.floor(i / c) % 2) * ((i % c) % 3)),
    );
    const s = await computeSpectrum(m.tensors[0].ref, null);
    assert.equal(s.values.length, 40);
    assert.ok(s.values[1] > 1 && s.values[2] < 1e-2, `${s.values.slice(0, 4)}`);
  }
});

test('small matrices of pure noise have no direction above noise', async () => {
  const normal = gaussian(1),
    found: number[] = [];
  for (let i = 0; i < 400; i++) {
    const m = await f32([24, 16], Array.from({ length: 24 * 16 }, normal));
    found.push((await computeSpectrum(m.tensors[0].ref, null)).aboveNoise);
  }
  assert.equal(found.filter(n => n > 0).length, 0);
});

test('rounding errors are noise, also when rows and columns differ in size, and an update stands out from them', async () => {
  const [rows, cols] = [160, 96],
    normal = gaussian(2),
    list = (n: number, f: () => number) => Array.from({ length: n }, f),
    /** Rows and columns of trained weights differ like this, and some are far larger than all others. */
    size = [rows, cols].map(n => list(n, () => 0.1 * Math.exp(normal() / 2)));
  size[1][5] *= 30;
  const weights = (r: number, c: number) => size[0][r] * size[1][c] * normal(),
    // Three directions, about twice as strong as the largest one in the errors.
    update = list(3, () => 4e-4).map(k => ({ k, u: list(rows, normal), v: list(cols, normal) }));
  const above = async (wide: boolean, updated: boolean, block?: number) => {
    const [n, m] = wide ? [cols, rows] : [rows, cols],
      original = new Float32Array(n * m),
      saved = new Uint16Array(n * m);
    for (let i = 0; i < n; i++)
      for (let j = 0; j < m; j++) {
        const [r, c] = wide ? [j, i] : [i, j],
          w = (original[i * m + j] = weights(r, c));
        saved[i * m + j] = bf16(w + (updated ? update.reduce((sum, x) => sum + x.k * size[0][r] * size[1][c] * x.u[r] * x.v[c], 0) : 0));
      }
    const a = await open(raw({ x: { dtype: 'F32', shape: [n, m], data: original } })),
      b = await open(raw({ x: { dtype: 'BF16', shape: [n, m], data: saved } }));
    return (await computeSpectrum(a.tensors[0].ref, b.tensors[0].ref, block)).aboveNoise;
  };
  for (const wide of [false, true]) {
    assert.equal(await above(wide, false), 0, 'rounded only');
    assert.equal(await above(wide, true), 3, 'updated and rounded');
    // The same if the matrix does not fit into memory at once.
    assert.equal(await above(wide, true, cols * 50), 3, 'in parts');
  }
});

test('rows and columns without a change do not count as noise', async () => {
  // Two directions in 40 of 200 rows and in 30 of 64 columns, and nothing anywhere else.
  const normal = gaussian(3),
    x = new Float32Array(200 * 64),
    [u, v] = [40, 30].map(n => [0, 1].map(() => Array.from({ length: n }, normal)));
  for (let r = 0; r < 40; r++) for (let c = 0; c < 30; c++) x[r * 5 * 64 + c * 2] = u[0][r] * v[0][c] + u[1][r] * v[1][c] + 0.01 * normal();
  const ref = (await open(raw({ x: { dtype: 'F32', shape: [200, 64], data: x } }))).tensors[0].ref;
  assert.equal((await computeSpectrum(ref, null)).aboveNoise, 2);
  const none = (await open(raw({ x: { dtype: 'F32', shape: [200, 64], data: new Float32Array(200 * 64) } }))).tensors[0].ref;
  assert.equal((await computeSpectrum(none, null)).aboveNoise, 0);
});

test('pure noise has no direction above the noise edge, however long the matrix is', async () => {
  const rows = 1024,
    cols = 12288,
    rand = seeded(3),
    x = Float32Array.from({ length: rows * cols }, () => 2 * rand() - 1),
    s = await computeSpectrum((await open(encodeSafetensors([{ name: 'x', shape: [rows, cols], data: x }]))).tensors[0].ref, null);
  assert.equal(s.aboveNoise, 0);
  // Uniform values in [-1, 1] have a standard deviation of 1/√3. Theory puts the largest singular value at σ(√rows + √cols).
  near(s.values[0], (32 + Math.sqrt(12288)) / Math.sqrt(3), 0.01);
  // Every value counts: the squares of the singular values add up to the squares of the matrix.
  near(
    s.values.reduce((a, v) => a + v * v, 0),
    x.reduce((a, v) => a + v * v, 0),
    1e-9,
  );
});

test('singular values do not depend on orientation or on how the matrix is read', async () => {
  const rows = 70,
    cols = 45,
    rand = seeded(5),
    x = Float32Array.from({ length: rows * cols }, () => rand() - 0.3),
    turned = Float32Array.from({ length: rows * cols }, (_, i) => x[(i % rows) * cols + Math.floor(i / rows)]);
  const ref = async (shape: number[], data: Float32Array) => (await open(encodeSafetensors([{ name: 'x', shape, data }]))).tensors[0].ref;
  const tall = await ref([rows, cols], x),
    wide = await ref([cols, rows], turned),
    expected = (await computeSpectrum(tall, null)).values;
  assert.equal(expected.length, cols);
  for (const [name, m, block] of [
    ['wide', wide, undefined],
    ['wide, in blocks of 7 columns', wide, 7 * cols],
    ['tall, in blocks of 9 rows', tall, 9 * cols],
  ] as const)
    (await computeSpectrum(m, null, block)).values.forEach((v, i) => {
      assert.ok(Math.abs(v - expected[i]) < 1e-9 * expected[0], `${name}, value ${i}: ${v} is not ${expected[i]}`);
    });
});

test('a matrix with NaN or infinity has no singular values', async () => {
  const x = Array.from({ length: 80 }, (_, i) => Math.sin(i));
  x[13] = NaN;
  x[14] = -Infinity;
  await assert.rejects(
    f32([8, 10], x).then(m => computeSpectrum(m.tensors[0].ref, null)),
    /2 values are NaN or infinity/,
  );
});

test('demo: planted problems are found, and the merged adapter shows as rank 4', async () => {
  const [a, b] = await Promise.all((await demoModels()).map(loadModel));
  const stats = new Map<string, Stats>();
  for (const t of a.tensors) stats.set(t.name, (await scanTensor(t.ref)).stats);
  const f = new Map(findFindings(a, stats).map(x => [x.id, x]));
  assert.equal(f.get('nonfinite')?.items[0].tensor, 'model.layers.7.self_attn.v_proj.weight');
  assert.equal(f.get('dead')?.items[0].tensor, 'model.layers.3.mlp.up_proj.weight');
  assert.equal(f.get('outliers')?.items[0].tensor, 'model.layers.5.mlp.down_proj.weight');
  assert.ok(f.get('layers')?.items.some(i => i.tensor === 'model.layers.9.self_attn.o_proj.weight'));
  assert.ok(f.has('duplicates') && f.has('columns'));

  const pair = matchTensors(a, b),
    q = 'model.layers.8.self_attn.q_proj.weight',
    k = 'model.layers.8.self_attn.k_proj.weight';
  assert.equal(pair.size, a.tensors.length);
  assert.equal((await scanDiff(a.byName.get(k)!.ref, pair.get(k)!.ref)).relative, 0);
  assert.ok((await scanDiff(a.byName.get(q)!.ref, pair.get(q)!.ref)).relative > 0.01);
  const s = await computeSpectrum(a.byName.get(q)!.ref, pair.get(q)!.ref);
  assert.ok(s.values[3] > 100 * s.values[4]);
});

test('structure follows the data flow and keeps the residual stream vertical', async () => {
  const { structure, componentOf, flowRank, transposed, magnitudeQuantiles } = await import('../src/core/structure.ts');
  const order = (r: string[]) => [...r].sort((a, b) => flowRank(a) - flowRank(b));
  const llama = [
    'input_layernorm.weight',
    'self_attn.q_proj.weight',
    'self_attn.q_norm.weight',
    'self_attn.k_proj.weight',
    'self_attn.k_norm.weight',
    'self_attn.v_proj.weight',
    'self_attn.o_proj.weight',
    'post_attention_layernorm.weight',
    'mlp.gate_proj.weight',
    'mlp.up_proj.weight',
    'mlp.down_proj.weight',
  ];
  assert.deepEqual(order([...llama].reverse()), llama);
  const gpt2 = ['ln_1.weight', 'attn.c_attn.weight', 'attn.c_proj.weight', 'ln_2.weight', 'mlp.c_fc.weight', 'mlp.c_proj.weight'];
  assert.deepEqual(order([...gpt2].reverse()), gpt2);
  const bert = [
    'attention.self.query.weight',
    'attention.self.key.weight',
    'attention.self.value.weight',
    'attention.output.dense.weight',
    'intermediate.dense.weight',
    'output.dense.weight',
    'output.LayerNorm.weight',
  ];
  assert.deepEqual(order([...bert].reverse()), bert);
  const deepseek = [
    ...['engram.embed.weight', 'engram.wkv.weight', 'engram.k_weight', 'hc_attn_fn', 'attn_norm.weight'],
    ...['attn.wq_a.weight', 'attn.q_norm.weight', 'attn.wkv.weight', 'attn.kv_norm.weight', 'attn.wo_a.weight'],
    ...['hc_ffn_fn', 'ffn_norm.weight', 'ffn.gate.weight', 'ffn.shared_experts.w1.weight', 'ffn.shared_experts.w2.weight'],
  ];
  assert.deepEqual(order([...deepseek].reverse()), deepseek);
  for (const name of ['lm_head.weight', 'head.weight']) assert.equal(componentOf({ name, role: name, layer: -1 }), 'embedding');
  assert.equal(componentOf({ name: '', role: 'attention.output.LayerNorm.weight', layer: 2 }), 'norm');
  assert.equal(componentOf({ name: '', role: 'attention.output.dense.weight', layer: 2 }), 'attention');

  const { demoModels } = await import('../src/core/demo.ts');
  const { loadModel } = await import('../src/core/model.ts');
  const m = await loadModel((await demoModels())[0]),
    s = structure(m);
  assert.equal(s.hidden, 256);
  assert.equal(s.stacks[0].layers, 12);
  assert.deepEqual(
    s.before.map(t => t.name),
    ['model.embed_tokens.weight'],
  );
  assert.deepEqual(
    s.after.map(t => t.name),
    ['lm_head.weight', 'model.norm.weight'],
  );
  const get = (n: string) => m.byName.get(`model.layers.0.${n}.weight`)!;
  assert.equal(transposed(get('mlp.up_proj'), 256), true);
  assert.equal(transposed(get('mlp.down_proj'), 256), false);
  assert.equal(transposed(get('self_attn.q_proj'), 256), true);
  assert.equal(transposed(get('self_attn.o_proj'), 256), false);

  const exponents = new Uint32Array(256);
  exponents[127] = 50;
  exponents[128] = 50; // half in [1,2), half in [2,4)
  const q = magnitudeQuantiles([{ exponents, absMax: 3.5 } as any], [0.5, 1])!;
  assert.equal(q[0], 2);
  assert.equal(q[1], 3.5);
});
