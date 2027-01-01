/** How many weights quantized checkpoints hold. The reference is always the original model, never a formula. */
import assert from 'node:assert/strict';
import { test } from 'node:test';
import type { Model, Tensor } from '../src/core/model.ts';
import { loadedParams, modelShape } from '../src/core/perf.ts';
import { published, type Published } from './models/load.ts';

const total = (m: Model, skip = /^$/) => m.tensors.filter(t => !skip.test(t.name)).reduce((n, t) => n + t.params!, 0);
/** The name of the weight in the original model. */
const plain = (name: string) => name.replace(/\.(qweight|weight_packed)$/, '.weight');

// The numbers of parameters that Hugging Face states for the original models.
const ORIGINAL = {
  'qwen2.5-0.5b': 494_032_768,
  'qwen3-0.6b': 751_632_384,
  'gemma-3-1b': 999_885_952,
  // The repository is not public. This is the number of meta-llama/Llama-3.1-8B-Instruct.
  'llama-3.1-8b': 8_030_261_248,
  'tinyllama-1.1b': 1_100_048_384,
  'qwen3-30b-a3b': 30_532_122_624,
};

test('a quantized model has as many weights as its original', async () => {
  for (const [name, original, skip] of [
    ['qwen2.5-0.5b', 'qwen2.5-0.5b'],
    ['qwen2.5-0.5b-gptq', 'qwen2.5-0.5b'],
    // This one also stores the output layer, which is a copy of the embedding.
    ['qwen2.5-0.5b-awq', 'qwen2.5-0.5b', /^lm_head/],
    ['qwen3-0.6b', 'qwen3-0.6b'],
    ['qwen3-0.6b-fp8', 'qwen3-0.6b'],
    ['qwen3-0.6b-w4a16', 'qwen3-0.6b'],
    ['gemma-3-1b-mlx-6bit', 'gemma-3-1b', /^lm_head/],
    ['llama-3.1-8b-nvfp4', 'llama-3.1-8b'],
    ['qwen3-30b-a3b', 'qwen3-30b-a3b'],
    ['qwen3-30b-a3b-nvfp4', 'qwen3-30b-a3b'],
    ['tinyllama-bnb-8bit', 'tinyllama-1.1b'],
  ] as [string, keyof typeof ORIGINAL, RegExp?][])
    assert.equal(total(await published(name), skip), ORIGINAL[original], name);

  // Weights saved before their conversion have a scale beside them, but are ordinary numbers.
  const unconverted = (p: Published) => {
    for (const n in p.tensors) p.tensors[n] = p.tensors[n].replace('F8_E4M3', 'BF16');
  };
  assert.equal((await published('qwen3-0.6b-fp8', unconverted)).params, ORIGINAL['qwen3-0.6b']);

  // Hugging Face counts the packed experts of this model by their weights: 1,804,459,584 in BF16 and 19,110,297,600 in U8.
  const oss = await published('gpt-oss-20b');
  assert.equal(oss.params, 20_914_757_184);
  assert.equal(
    oss.tensors.filter(t => /experts\..*_blocks$/.test(t.name)).reduce((n, t) => n + t.params!, 0),
    19_110_297_600,
  );

  // The original has no copy of the embedding, the quantized ones do or do not. Its own count is in the table above.
  const llama = (await published('llama-3.2-1b')).params;
  assert.equal(total(await published('llama-3.2-1b-bnb-4bit')), llama);
  assert.equal(total(await published('llama-3.2-1b-w8a8'), /^lm_head/), llama);
  const copy = (await published('qwen3-0.6b')).byName.get('lm_head.weight')!.params!;
  assert.equal(total(await published('qwen3-0.6b-gptq-int8')), ORIGINAL['qwen3-0.6b'] - copy);
});

test('every packed weight has the shape of the original', async () => {
  for (const [name, original] of [
    ['qwen2.5-0.5b-gptq', 'qwen2.5-0.5b'],
    ['qwen2.5-0.5b-awq', 'qwen2.5-0.5b'],
    ['qwen3-0.6b-gptq-int8', 'qwen3-0.6b'],
    ['qwen3-0.6b-w4a16', 'qwen3-0.6b'],
    ['qwen3-30b-a3b-nvfp4', 'qwen3-30b-a3b'],
    ['muse-spark-open-nvfp4', 'muse-spark-open'],
  ]) {
    const a = await published(original),
      b = await published(name),
      packed = b.tensors.filter(t => /\.(qweight|weight_packed)$/.test(t.name) || t.dtype === 'Q4 packed');
    assert.ok(packed.length > 100, name);
    for (const t of packed) {
      const o = a.byName.get(plain(t.name))!;
      assert.deepEqual([t.name, t.shape, t.rows, t.cols, t.params], [t.name, o.shape, o.rows, o.cols, o.params]);
    }
  }
});

test('without a known packing the number of weights is unknown, and so is the speed', async () => {
  const q = (p: Published) => p.config.quantization_config;
  for (const [name, change, weight] of [
    // Three-valued weights, four in a byte.
    ['bitnet-2b', undefined, 'model.layers.0.self_attn.q_proj.weight'],
    // The shapes of an MLX file fit 6 bits in groups of 64 as well as 3 bits in groups of 128.
    ['gemma-3-1b-mlx-6bit', p => delete p.config.quantization, 'model.embed_tokens.weight'],
    ['qwen3-0.6b-w4a16', p => delete p.config.quantization_config, 'model.layers.0.self_attn.q_proj.weight_packed'],
    ['qwen3-0.6b-w4a16', p => (q(p).config_groups.group_0.weights.num_bits = 8), 'model.layers.0.self_attn.q_proj.weight_packed'],
  ] as [string, ((p: Published) => void)?, string?][]) {
    const m = await published(name, p => {
        if (name.includes('mlx')) delete p.config.quantization_config;
        change?.(p);
      }),
      t = m.byName.get(weight!)!;
    assert.deepEqual([t.params, t.kind, t.dtype, m.params, loadedParams(m, modelShape(m))], [null, 'opaque', 'packed', null, null], name);
    // Its size is known all the same.
    assert.ok(t.bytes > 1e5 && m.bytes > t.bytes, name);
    assert.match(modelShape(m) as string, /^The number of weights in \S+ is unknown, because the way they are packed is not supported\.$/);
  }
});

test('every published FP8 and int8 weight has its scale', async () => {
  for (const [name, type, block] of [
    ['qwen3-0.6b-fp8', 'F8_E4M3', () => [128, 128]],
    ['deepseek-v3', 'F8_E4M3', () => [128, 128]],
    ['deepseek-v4-flash', 'F8_E4M3', () => [128, 128]],
    // One scale for the whole matrix, and one for each row.
    ['llama-3.1-8b-fp8', 'F8_E4M3', t => [t.rows, t.cols]],
    ['llama-3.2-1b-w8a8', 'I8', t => [1, t.cols]],
    ['tinyllama-bnb-8bit', 'I8', t => [1, t.cols]],
  ] as [string, string, (t: Tensor) => number[]][]) {
    const m = await published(name),
      weights = m.tensors.filter(t => t.dtype === type);
    assert.ok(weights.length > 100, name);
    for (const t of weights) {
      const { rows, cols, scales } = t.ref.scale!;
      assert.deepEqual([t.name, t.kind, rows, cols], [t.name, 'quant', ...block(t)]);
      assert.equal(
        scales.shape.reduce((a, b) => a * b, 1),
        Math.ceil(t.rows / rows) * Math.ceil(t.cols / cols),
      );
    }
    // Everything that is left beside them is for activations, the KV cache, or the order of the numbers.
    const left = new Set(m.tensors.map(t => t.name.split('.').at(-1)!).filter(x => /scale|SCB|zero_point|format/.test(x)));
    assert.deepEqual(
      [...left].filter(x => !/^(input_scale|k_scale|v_scale|weight_format|hc_attn_scale|hc_ffn_scale|scale|hc_head_scale)$/.test(x)),
      [],
      name,
    );
  }
});

test('the experts of DeepSeek V4 have two weights in each byte', async () => {
  for (const [name, hidden, size] of [
    ['deepseek-v4-flash', 4096, 2048],
    ['deepseek-v4.1-flash', 5120, 2304],
  ] as [string, number, number][]) {
    const m = await published(name),
      get = (part: string) => m.byName.get(`layers.5.ffn.experts.7.${part}`)!;
    for (const [part, shape] of [
      ['w1', [size, hidden]],
      ['w2', [hidden, size]],
      ['w3', [size, hidden]],
    ] as [string, number[]][]) {
      const t = get(`${part}.weight`);
      assert.deepEqual([t.dtype, t.kind, t.shape, t.params], ['Q4 packed', 'opaque', shape, hidden * size], name);
      assert.equal(get(`${part}.scale`).params, 0);
    }
  }
  // Without the note in the config, nobody knows that these bytes are two numbers each.
  const silent = await published('deepseek-v4-flash', p => delete p.config.expert_dtype);
  assert.equal(silent.byName.get('layers.5.ffn.experts.7.w1.weight')!.params, null);
});

test('the scales of a lookup table belong to one row each', async () => {
  const m = await published('deepseek-v4.1-flash'),
    block = (name: string) => {
      const { rows, cols } = m.byName.get(name)!.ref.scale!;
      return [rows, cols];
    };
  assert.deepEqual(block('layers.1.engram.embed.weight'), [1, 32]);
  assert.deepEqual(block('layers.1.attn.wkv.weight'), [32, 32]);
});

test('scales and other data beside the weights are not weights', async () => {
  for (const [name, beside] of [
    ['qwen2.5-0.5b-gptq', /\.(scales|qzeros|g_idx)$/],
    ['llama-3.2-1b-bnb-4bit', /\.weight\./],
    ['tinyllama-bnb-8bit', /\.(SCB|weight_format)$/],
    ['llama-3.1-8b-nvfp4', /_scale$/],
    ['gpt-oss-20b', /_scales$/],
  ] as [string, RegExp][]) {
    const m = await published(name);
    for (const t of m.tensors) assert.equal(t.params === 0, beside.test(t.name), t.name);
  }
});
