/**
 * FP8 and int8 weights are stored numbers times a scale. The expected values here are worked out by hand, and the rules were
 * checked against the originals of published models: the difference is the rounding error of the format and nothing more.
 */
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { findFindings } from '../src/core/findings.ts';
import { isWeights, METRICS } from '../src/core/metrics.ts';
import type { Model } from '../src/core/model.ts';
import { readRows } from '../src/core/reader.ts';
import { scanDiff, scanTensor, type Stats } from '../src/core/scan.ts';
import { open, raw } from './files.ts';

type Stored = Parameters<typeof raw>[0][string];
const f32 = (shape: number[], ...x: number[]): Stored => ({ dtype: 'F32', shape, data: Float32Array.from(x) }),
  i8 = (shape: number[], ...x: number[]): Stored => ({ dtype: 'I8', shape, data: Int8Array.from(x) }),
  bytes = (dtype: string, shape: number[], ...x: number[]): Stored => ({ dtype, shape, data: Uint8Array.from(x) });
/** 1, 2, -1, 0.5, 3 and 2, 1, 1, 1, -2 and 1, -1, 2, 1.5, 4. */
const FP8 = bytes('F8_E4M3', [3, 5], 0x38, 0x40, 0xb8, 0x30, 0x44, 0x40, 0x38, 0x38, 0x38, 0xc0, 0x38, 0xb8, 0x40, 0x3c, 0x48),
  /** 1, 2, 1, 2 and 2, 1, -1, 0.5 and 1, 1, 2, 2 and -1, 2, 1, 4. */
  SQUARE = bytes('F8_E4M3', [4, 4], 0x38, 0x40, 0x38, 0x40, 0x40, 0x38, 0xb8, 0x30, 0x38, 0x38, 0x40, 0x40, 0xb8, 0x40, 0x38, 0x48),
  INT8 = i8([3, 5], 1, -2, 3, 127, -127, 0, 5, -5, 10, 20, 2, 4, 6, 8, -128),
  BLOCKS = [10, 100, 1000, 0.5, 0.25, 2],
  fp8 = (more = {}) => ({ quantization_config: { quant_method: 'fp8', weight_block_size: [2, 2], ...more } }),
  compressed = (weights: object) => ({
    quantization_config: { quant_method: 'compressed-tensors', config_groups: { group_0: { weights: { num_bits: 8, ...weights } } } },
  });

test('FP8 and int8 weights are the stored numbers times their scale', async () => {
  const inBlocks = [10, 20, -100, 50, 3000, 20, 10, 100, 100, -2000, 0.5, -0.5, 0.5, 0.375, 8],
    inRows = [10, 20, -10, 5, 30, 200, 100, 100, 100, -200, 1000, -1000, 2000, 1500, 4000],
    all = [10, 20, -10, 5, 30, 20, 10, 10, 10, -20, 10, -10, 20, 15, 40],
    channel = compressed({ strategy: 'channel' });
  for (const [what, parts, config, expected] of [
    ['blocks, as in Qwen', { 'a.weight': FP8, 'a.weight_scale_inv': f32([2, 3], ...BLOCKS) }, fp8(), inBlocks],
    ['blocks, as in Mistral Large 4', { 'a.weight': FP8, 'a.qscale_weight': f32([2, 3], ...BLOCKS) }, fp8(), inBlocks],
    [
      'powers of two, as in DeepSeek V4',
      { 'a.weight': FP8, 'a.scale': bytes('F8_E8M0', [2, 3], 128, 129, 130, 126, 125, 127) },
      fp8(),
      [2, 4, -4, 2, 24, 4, 2, 4, 4, -16, 0.5, -0.5, 0.5, 0.375, 4],
    ],
    [
      'blocks of compressed-tensors',
      { 'a.weight': FP8, 'a.weight_scale': f32([2, 3], ...BLOCKS) },
      compressed({ strategy: 'block', block_structure: [2, 2] }),
      inBlocks,
    ],
    // Four blocks and four rows. The number of scales alone would not show the difference.
    [
      'as many blocks as rows',
      { 'a.weight': SQUARE, 'a.weight_scale': f32([2, 2], 10, 100, 1000, 0.5) },
      fp8(),
      [...[10, 20, 100, 200, 20, 10, -100, 50], ...[1000, 1000, 1, 1, -1000, 2000, 0.5, 2]],
    ],
    ['one scale for each row', { 'a.weight': FP8, 'a.weight_scale': f32([3, 1], 10, 100, 1000) }, channel, inRows],
    ['one scale for all, as in NVIDIA files without a quantization config', { 'a.weight': FP8, 'a.weight_scale': f32([], 10) }, {}, all],
    ['one scale for all in a list', { 'a.weight': FP8, 'a.weight_scale': f32([1], 10) }, channel, all],
    [
      'int8',
      { 'a.weight': INT8, 'a.weight_scale': f32([3, 1], 0.5, 2, 10) },
      channel,
      [0.5, -1, 1.5, 63.5, -63.5, 0, 10, -10, 20, 40, 20, 40, 60, 80, -1280],
    ],
    [
      'int8 with zero points',
      { 'a.weight': INT8, 'a.weight_scale': f32([3, 1], 0.5, 2, 10), 'a.weight_zero_point': i8([3, 1], 1, -5, 2) },
      compressed({ strategy: 'channel', symmetric: false }),
      [0, -1.5, 1, 63, -64, 10, 20, 0, 30, 50, 0, 20, 40, 60, -1300],
    ],
    [
      // The number 127 stands for the largest value of the row, which is stored instead of the scale.
      'int8 of bitsandbytes',
      { 'a.weight': INT8, 'a.SCB': f32([3], 127, 254, 63.5), 'a.weight_format': bytes('U8', [], 0) },
      { quantization_config: { quant_method: 'bitsandbytes', load_in_8bit: true } },
      [1, -2, 3, 127, -127, 0, 10, -10, 20, 40, 1, 2, 3, 4, -64],
    ],
  ] as [string, Record<string, Stored>, object, number[]][]) {
    const m = await open(raw(parts), config),
      t = m.byName.get('a.weight')!;
    assert.deepEqual([what, ...(await readRows(t.ref, 0, t.rows))], [what, ...expected]);
    // A part starts and ends anywhere, also in the middle of a block.
    assert.deepEqual([what, ...(await readRows(t.ref, 1, 2))], [what, ...expected.slice(t.cols, 2 * t.cols)]);
    assert.deepEqual([t.kind, t.params, t.dtype], ['quant', expected.length, parts['a.weight'].dtype]);
    // The scale belongs to the weight, so it is not listed on its own. Its bytes still count.
    assert.deepEqual([m.tensors.filter(x => /scale|SCB|zero_point/.test(x.name)), m.params], [[], expected.length]);
    assert.equal(
      m.bytes,
      Object.values(parts).reduce((n, p) => n + p.data.byteLength, 0),
    );
  }
});

test('statistics and comparisons use the scaled weights', async () => {
  const scaled = (...scales: number[]) => open(raw({ 'a.weight': FP8, 'a.weight_scale_inv': f32([2, 3], ...scales) }), fp8()),
    m = await scaled(...BLOCKS),
    original = [10, 20, -100, 50, 3000, 20, 10, 100, 100, -2000, 0.5, -0.5, 0.5, 0.375, 8],
    { stats } = await scanTensor(m.tensors[0].ref);
  assert.deepEqual([stats.min, stats.max], [-2000, 3000]);
  assert.ok(Math.abs(stats.rms - Math.sqrt(original.reduce((n, x) => n + x * x, 0) / 15)) < 1e-9);
  const same = await open(raw({ 'a.weight': f32([3, 5], ...original) }));
  assert.equal((await scanDiff(m.tensors[0].ref, same.tensors[0].ref)).changed, 0);
  // Equal numbers with different scales are different weights, so they must not count as a copy.
  const hash = async (x: Model) => (await scanTensor(x.tensors[0].ref)).stats.hash;
  assert.equal(await hash(await scaled(...BLOCKS)), stats.hash);
  assert.notEqual(await hash(await scaled(10, 100, 1000, 0.5, 0.25, 4)), stats.hash);
  // A broken scale breaks its block and nothing else.
  const broken = (await scanTensor((await scaled(NaN, 100, 1000, 0.5, 0.25, 2)).tensors[0].ref)).stats;
  assert.deepEqual([broken.nan, broken.max], [4, 3000]);
});

test('without a scale that fits there are no values', async () => {
  const blocks = f32([2, 3], ...BLOCKS),
    rows = f32([3, 1], 10, 100, 1000);
  for (const [what, parts, config] of [
    ['the config says there must be a scale', {}, fp8()],
    ['a name that is not known', { 'a.scale_weight': f32([], 10) }, {}],
    ['a name that is only known in FP8 models', { 'a.scale': f32([], 10) }, {}],
    ['the size of the blocks is not stated', { 'a.weight_scale_inv': blocks }, fp8({ weight_block_size: undefined })],
    ['another size is stated', { 'a.weight_scale_inv': blocks }, fp8({ weight_block_size: [4, 2] })],
    ['the scales are stored as bytes', { 'a.weight_scale_inv': bytes('U8', [2, 3], 128, 129, 130, 126, 125, 127) }, fp8()],
    ['two scales', { 'a.weight_scale_inv': rows, 'a.weight_scale': rows }, fp8()],
    ['a second scale for all', { 'a.weight_scale': rows, 'a.weight_global_scale': f32([1], 2) }, {}],
    ['the columns have another order', { 'a.weight_scale': rows, 'a.weight_g_idx': f32([5], 0, 0, 1, 1, 0) }, {}],
    ['zero points that do not fit', { 'a.weight_scale': rows, 'a.weight_zero_point': i8([1], 3) }, {}],
  ] as [string, Record<string, Stored>, object][]) {
    const m = await open(raw({ 'a.weight': FP8, ...parts }), config),
      t = m.byName.get('a.weight')!;
    // One byte is still one weight.
    assert.deepEqual([what, t.kind, t.params, t.dtype], [what, 'opaque', 15, 'F8_E4M3']);
    assert.match(t.undecoded!, /^These numbers need a scale, which is missing or stored in a way that is not supported\./);
  }
  // Files that are only converted to FP8 have no scale. The numbers are the weights.
  const plain = await open(raw({ 'a.weight': FP8, 'a.bias': f32([3], 1, 2, 3) }), {});
  assert.deepEqual([...(await readRows(plain.byName.get('a.weight')!.ref, 0, 1))], [1, 2, -1, 0.5, 3]);
  // DeepSeek V4 stores two 4-bit weights in one I8, so even their number is unknown.
  for (const [name, scale] of [
    ['a.scale', bytes('F8_E8M0', [3, 1], 128, 129, 130)],
    ['a.weight_scale_inv', rows],
  ] as [string, Stored][]) {
    const m = await open(raw({ 'a.weight': INT8, [name]: scale }), fp8());
    assert.deepEqual([m.byName.get('a.weight')!.params, m.byName.get(name)!.params, m.params], [null, 0, null]);
  }
  // Old versions of bitsandbytes could store the numbers in the order of the GPU.
  const old = await open(raw({ 'a.weight': INT8, 'a.SCB': f32([3], 1, 1, 1), 'a.weight_format': bytes('U8', [], 1) }));
  await assert.rejects(readRows(old.byName.get('a.weight')!.ref, 0, 3), /order of an old version of bitsandbytes/);
});

test('scales are checked, but not treated as weights', async () => {
  const packed = (scale: number[]) =>
      open(
        raw({
          'a.weight_packed': { dtype: 'I32', shape: [16, 8], data: new Int32Array(128).map((_, i) => i * 7919) },
          'a.weight_scale': f32([16, 4], ...scale),
          'b.weight': f32([64], ...Array.from({ length: 64 }, (_, i) => Math.sin(i + 1))),
        }),
        compressed({ num_bits: 4, strategy: 'group', group_size: 16 }),
      ),
    findings = async (m: Model) => {
      const stats = new Map<string, Stats>();
      for (const t of m.tensors) if (t.kind !== 'opaque') stats.set(t.name, (await scanTensor(t.ref)).stats);
      return { stats, list: findFindings(m, stats).map(f => [f.id, f.severity, ...f.items.map(i => i.tensor)]) };
    };
  const m = await packed(new Array(64).fill(0.5)),
    good = await findings(m),
    scale = m.byName.get('a.weight_scale')!;
  assert.deepEqual([isWeights(scale), isWeights(m.byName.get('b.weight')!)], [false, true]);
  for (const id of ['rms', 'peak', 'kurtosis', 'q4', 'q8', 'sparsity'])
    assert.ok(Number.isNaN(METRICS.find(x => x.id === id)!.get(scale, good.stats.get(scale.name), undefined)), id);
  // Equal scales are normal. What the tool cannot read must not look like it was checked.
  assert.deepEqual(good.list, [['unchecked', 'info', 'a.weight_packed']]);
  // Without its scale nobody can calculate with the weight.
  assert.deepEqual((await findings(await packed([NaN, ...new Array(63).fill(0.5)]))).list[0], ['nonfinite', 'critical', 'a.weight_scale']);
  assert.deepEqual((await findings(await packed(new Array(64).fill(0)))).list[0], ['zero', 'warning', 'a.weight_scale']);
});
