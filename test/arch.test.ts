/**
 * What published models do for every token. The expected numbers are the ones that the authors state, or sums over the
 * tensor names, never the result of the code.
 */
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { tensorCosts } from '../src/core/cost.ts';
import { cacheBytes, loadedParams, modelShape, work, type Shape } from '../src/core/perf.ts';
import { published, SUPPORTED, type Published } from './models/load.ts';

type Change = (p: Published) => void;
const unchanged = new Map<string, Shape>();
async function shapeOf(name: string, change?: Change): Promise<Shape> {
  const had = change ? undefined : unchanged.get(name),
    s = had ?? modelShape(await published(name, change));
  if (typeof s === 'string') throw new Error(`${name}: ${s}`);
  if (!change) unchanged.set(name, s);
  return s;
}
const reason = async (name: string, change?: Change) => modelShape(await published(name, change));

test('every layer looks back as far as the authors state', async () => {
  for (const [name, sliding, window, full] of [
    // Gemma 3 has one layer with full attention after every five others, Gemma 2 and gpt-oss after every other one.
    ['gemma-3-270m', 15, 512, 3],
    ['gemma-3-1b', 22, 512, 4],
    ['gemma-3-1b-mlx-6bit', 22, 512, 4],
    ['gemma-3-4b', 29, 1024, 5],
    ['gemma-3-4b-mlx-4bit', 29, 1024, 5],
    ['gemma-2-2b', 13, 4096, 13],
    ['gpt-oss-20b', 12, 128, 12],
    ['gpt-oss-20b-mlx', 12, 128, 12],
    ['mistral-7b-v0.1', 32, 4096, 0],
    ['mistral-7b-instruct-v0.3', 0, 0, 32],
    ['mixtral-8x7b', 0, 0, 32],
    ['llama-3.2-1b', 0, 0, 16],
    ['llama-7b', 0, 0, 32],
    // These configs state the size of a window, but do not use it.
    ['qwen2.5-0.5b', 0, 0, 24],
    ['qwen2.5-vl-3b', 0, 0, 36],
    ['qwen3-0.6b', 0, 0, 28],
    ['qwen3-30b-a3b', 0, 0, 48],
    ['gpt2', 0, 0, 12],
    // Muse Spark has full attention in the last layer and in every fourth one before it.
    ['muse-spark-open', 46, 2048, 16],
    ['muse-spark-open-nvfp4', 46, 2048, 16],
    ['muse-spark-open-mlx-4bit', 46, 2048, 16],
    ['minimax-m2', 0, 0, 62],
    ['glm-4.6', 0, 0, 92],
    ['deepseek-v3', 0, 0, 61],
    ['kimi-k2.5', 0, 0, 61],
    ['glm-4.7-flash', 0, 0, 47],
    // The first two layers of DeepSeek V4 see only the last tokens. The others also see groups of earlier ones.
    ['deepseek-v4-flash', 2, 128, 41],
    ['deepseek-v4.1-flash', 2, 128, 38],
    // A state depends on all earlier tokens.
    ['qwen3-next-80b', 0, 0, 48],
    ['qwen3.6-35b-a3b', 0, 0, 40],
  ] as [string, number, number, number][]) {
    const { windows } = await shapeOf(name),
      limited = windows.filter(Number.isFinite);
    assert.deepEqual([limited.length, windows.length - limited.length], [sliding, full], name);
    assert.ok(
      limited.every(w => w === window),
      name,
    );
  }
});

test('layer types that a config leaves out are the ones that Transformers writes into others', async () => {
  for (const name of ['gemma-3-270m', 'gpt-oss-20b', 'muse-spark-open']) {
    const text = (p: Published) => p.config.text_config ?? p.config;
    let types: string[] = [];
    const listed = await shapeOf(name, p => {
        types = text(p).layer_types;
      }),
      derived = await shapeOf(name, p => delete text(p).layer_types);
    assert.equal(types.length, listed.layers);
    assert.deepEqual(
      listed.windows.map(w => (Number.isFinite(w) ? 'sliding_attention' : 'full_attention')),
      types,
    );
    assert.deepEqual(derived.windows, listed.windows);
  }
  // Qwen can use the window from a certain layer on.
  const qwen = await shapeOf('qwen2.5-0.5b', p => Object.assign(p.config, { use_sliding_window: true, max_window_layers: 20 }));
  assert.deepEqual(qwen.windows, [...Array(20).fill(Infinity), ...Array(4).fill(32768)]);
  // In GLM-5.3, some layers select the tokens, and the others use this selection.
  let types: string[] = [];
  const glm = await shapeOf('glm-5.3', p => (types = p.config.indexer_types)),
    index = (s: Shape) => s.caches.map(layer => (layer.some(c => c.kind === 'index') ? 'full' : 'shared'));
  assert.deepEqual(index(glm), types);
  assert.deepEqual(index(await shapeOf('glm-5.3', p => delete p.config.indexer_types)), types);
  // In Qwen3.6, every fourth layer has full attention.
  const qwen36 = await shapeOf('qwen3.6-35b-a3b', p => (types = p.config.text_config.layer_types)),
    linear = (s: Shape) => s.caches.map(layer => (layer.some(c => c.kind === 'state') ? 'linear_attention' : 'full_attention'));
  assert.deepEqual(linear(qwen36), types);
  assert.deepEqual(linear(await shapeOf('qwen3.6-35b-a3b', p => delete p.config.text_config.layer_types)), types);
});

test('the cache holds what the matrices for it produce', async () => {
  for (const name of SUPPORTED) {
    const m = await published(name),
      s = await shapeOf(name),
      inLayers = (end: string) => {
        const wanted = new RegExp(`(^|\\.)layers\\.\\d+\\.${end}$`);
        return m.tensors.filter(t => t.layer < s.layers && wanted.test(t.name) && !/^(vision|mtp)/.test(t.name));
      },
      made = (module: string) => inLayers(`self_attn\\.${module}\\.(q?weight|weight_packed)`).reduce((n, t) => n + t.rows, 0),
      // DeepSeek V4 normalizes every entry before it keeps it, so the norm is as long as the entry.
      normed = (module: string) => inLayers(`attn\\.${module}\\.weight`).reduce((n, t) => n + t.params!, 0),
      kept = (kind: 'kv' | 'index') => s.caches.flat().reduce((n, c) => n + (c.kind === kind ? c.numbers : 0), 0),
      // Some files have one matrix for all of them, and bitsandbytes does not keep the shape.
      stated: Record<string, number> = {
        gpt2: 12 * 2 * 768,
        'llama-3.2-1b-bnb-4bit': 16 * 2 * 512,
        'muse-spark-open-mlx-4bit': 62 * 2 * 1024,
      };
    assert.equal(kept('kv'), stated[name] ?? made('([kv]_proj|kv_a_proj_with_mqa)') + normed('(kv_norm|compressor\\.norm)'), name);
    assert.equal(kept('index'), made('indexer\\.wk') + normed('indexer\\.(k_norm|compressor\\.norm)'), name);
  }
});

test('cache and operations of DeepSeek V3 are the ones in the paper of its authors', async () => {
  // "Insights into DeepSeek-V3", arXiv 2505.09343. Table 1: a token needs 70.272 KB of cache with BF16.
  const s = await shapeOf('deepseek-v3');
  assert.equal(cacheBytes(s, 1000, 16) / 1000, 70_272);
  // Table 2: training takes about 250 GFLOP per token with sequences of 4096. The way back takes twice as many as the way
  // there, and every token needs the output layer.
  const sequence = work(s, { precision: 16, cache: 16, prompt: 4096, output: 1, users: 1 }).prefillOps,
    training = 3 * (sequence / 4096 + 2 * s.matrices.head * (1 - 1 / 4096));
  assert.ok(Math.abs(training / 250e9 - 1) < 0.01, `${training}`);
});

test('an index selects the tokens that attention reads', async () => {
  // From the configs: the index has keys of size 128 and selects 2048 tokens.
  for (const [name, layers, indexed] of [
    ['deepseek-v3.2', 61, 61],
    ['glm-5.3', 78, 21],
  ] as [string, number, number][]) {
    const { caches } = await shapeOf(name),
      of = (kind: string) => caches.flat().filter(c => c.kind === kind);
    assert.deepEqual([of('kv').length, of('index').length], [layers, indexed], name);
    assert.ok(
      of('kv').every(c => c.numbers === 576 && c.reads === 2048),
      name,
    );
    // FP8 keys, and an FP32 scale for each of them.
    assert.ok(
      of('index').every(c => c.reads === Infinity && c.bits === 128 * 8 + 32),
      name,
    );
  }
});

test('DeepSeek V4 keeps the last tokens one by one and earlier ones in groups', async () => {
  // By hand from the code of the authors, in bytes. V4 has 448 numbers with 8 bits and 7 scales, and 64 numbers with 16 bits.
  // V4.1 has 512 numbers with 8 bits and 16 scales, and in the compressed entries 512 with 4 bits and 32 scales. The keys of the
  // index are 128 numbers with 4 bits and 4 scales.
  const layers = async (name: string) =>
      (await shapeOf(name)).caches.map(layer =>
        layer.map(c => [c.kind, c.numbers, c.bits! / 8, c.tokens, c.window, c.reads].map(x => (x === Infinity ? 'all' : x)).join(' ')),
      ),
    v4 = await layers('deepseek-v4-flash'),
    recent = 'kv 512 583 1 128 all';
  assert.deepEqual(v4[0], [recent]);
  assert.deepEqual(v4[2], [recent, 'kv 512 583 4 all 512', 'index 128 68 4 all all']);
  assert.deepEqual(v4[3], [recent, 'kv 512 583 128 all all']);
  // In V4.1, layer 2 keeps groups of two tokens for the layers up to 7. Every token of layer 20 serves all layers after it, and
  // their indexes compare only with the best 2048 blocks of 8 tokens.
  const v41 = await layers('deepseek-v4.1-flash'),
    last = 'kv 512 528 1 128 all';
  assert.deepEqual(v41[1], [last]);
  assert.deepEqual(v41[2], [last, 'kv 512 288 2 all 512', 'index 128 68 2 all all']);
  assert.deepEqual(v41[7], [last, 'kv 0 0 2 all 512']);
  assert.deepEqual(v41[20], [last, 'kv 512 288 1 all 512', 'index 128 68 1 all all']);
  assert.deepEqual(v41[24], [last, 'kv 0 0 1 all 512', 'index 0 0 1 all 16384']);
  assert.deepEqual(v41[39], [last, 'kv 0 0 1 all 512']);
});

test('DeepSeek V4 needs as much less than V3.2 as its authors state', async () => {
  // "In the 1M-token context setting, DeepSeek-V4-Pro requires only 27% of single-token inference FLOPs and 10% of KV cache
  // compared with DeepSeek-V3.2."
  const tokens = 1_000_000,
    [v4, v32] = [await shapeOf('deepseek-v4-pro'), await shapeOf('deepseek-v3.2')],
    ops = (s: Shape) => {
      const w = work(s, { precision: 'stored', cache: 'stored', prompt: tokens - 2, output: 2, users: 1 });
      return w.opsPerStep + w.otherOps.step;
    };
  assert.equal(Math.round((100 * ops(v4)) / ops(v32)), 27);
  // They do not state how many bits they count for V3.2. With 16 or 8 for both, the cache is a bit more than a tenth.
  for (const bits of [16, 8] as const) {
    const ratio = cacheBytes(v4, tokens, bits) / cacheBytes(v32, tokens, bits);
    assert.ok(ratio > 0.095 && ratio < 0.12, `${ratio}`);
  }
});

test('linear attention keeps a state that does not grow', async () => {
  // From the code of vLLM: a state of 32 heads × 128 × 128 numbers, and the last 3 inputs of a convolution over 2 × 16 × 128 +
  // 32 × 128 numbers. Keys and values of the other layers: 2 heads of size 256.
  const state = 32 * 128 * 128,
    last = 3 * (2 * 16 * 128 + 32 * 128),
    pair = 2 * 2 * 256;
  for (const [name, linear, full, bytes] of [
    // The config of Qwen3.6 asks for a state with 32 bits. The one of Qwen3-Next does not, so vLLM uses the 16 of the model.
    ['qwen3.6-35b-a3b', 30, 10, 4],
    ['qwen3-next-80b', 36, 12, 2],
  ] as [string, number, number, number][]) {
    const s = await shapeOf(name),
      expected = (tokens: number, state: number, pair: number) => linear * (state + last * 2) + full * tokens * pair;
    for (const tokens of [3, 4096, 100_000]) {
      assert.equal(cacheBytes(s, tokens, 'stored'), expected(tokens, state * bytes, pair * 2), name);
      assert.equal(cacheBytes(s, tokens, 16), expected(tokens, state * 2, pair * 2), name);
      // No engine keeps the state with fewer than 16 bits.
      assert.equal(cacheBytes(s, tokens, 8), expected(tokens, state * 2, pair), name);
    }
  }
  // A step reads the state and three inputs of the convolution, and writes its own input. It does not have to write the state.
  const s = await shapeOf('qwen3.6-35b-a3b'),
    w = work(s, { precision: 'stored', cache: 'stored', prompt: 1000, output: 2, users: 3 });
  assert.equal(w.cachePerStep, 3 * (30 * (state * 4 + (last / 3) * 4 * 2) + 10 * 1001 * pair * 2));
  // Multiplying the state with the key, changing it, and multiplying it with the query.
  assert.deepEqual(w.otherOps, { step: 3 * 30 * 3 * 2 * state, prompt: 1000 * 30 * 3 * 2 * state });
});

test('lookup tables are not a part of what a token reads or what a GPU has to hold', async () => {
  // Stated in the config: two tables with rows of 256 numbers.
  const s = await shapeOf('deepseek-v4.1-flash'),
    m = await published('deepseek-v4.1-flash');
  assert.equal(s.spare.table, (384_006_168 + 384_016_682) * 256);
  const drafts = m.tensors.filter(t => t.name.startsWith('mtp.')).reduce((n, t) => n + t.params!, 0);
  assert.deepEqual([s.spare.draft, loadedParams(m, s)], [drafts, m.params! - s.spare.table - drafts]);
});

test('the active parameters of a mixture of experts are the ones the authors state', async () => {
  for (const [name, stated, withEmbedding] of [
    // "46.7B total parameters but only uses 12.9B parameters per token"
    ['mixtral-8x7b', 12.9, true],
    // "30.5B in total and 3.3B activated"
    ['qwen3-30b-a3b', 3.3, true],
    ['qwen3-30b-a3b-gptq', 3.3, true],
    ['qwen3-30b-a3b-mlx-4bit', 3.3, true],
    // "21B parameters with 3.6B active parameters"
    ['gpt-oss-20b', 3.6, false],
    ['gpt-oss-20b-mlx', 3.6, false],
  ] as [string, number, boolean][]) {
    const s = await shapeOf(name),
      active = s.dense + s.head + (s.experts * s.moe!.used) / s.moe!.total + (withEmbedding ? s.resident.params : 0);
    assert.ok(Math.abs(active / 1e9 - stated) < 0.06, `${name}: ${active}`);
  }
  // Others state whole billions. The active ones are those in the layers, and for some authors also in the output layer.
  for (const [name, total, active, withHead] of [
    // "an 816B total/42B active parameter open weights model"
    ['muse-spark-open', 816, 42, false],
    ['muse-spark-open-nvfp4', 816, 42, false],
    ['muse-spark-open-mlx-4bit', 816, 42, false],
    // "230 billion total parameters with 10 billion active parameters"
    ['minimax-m2', 230, 10, false],
    // "106 billion total parameters and 12 billion active parameters"
    ['glm-4.5-air', 106, 12, false],
    // "671B total parameters with 37B activated for each token"
    ['deepseek-v3', 671, 37, true],
    // "32 billion activated parameters and 1 trillion total parameters"
    ['kimi-k2.5', 1000, 32, true],
    // "744B parameters (40B active)"
    ['glm-5.3', 744, 40, true],
    // "a 30B-A3B MoE model"
    ['glm-4.7-flash', 30, 3, true],
    ['glm-4.7-flash-mlx-4bit', 30, 3, true],
    // "284B parameters (13B activated)" and "1.6T parameters (49B activated)"
    ['deepseek-v4-flash', 284, 13, true],
    ['deepseek-v4-pro', 1600, 49, true],
    // "80B in total and 3B activated" and "35B in total and 3B activated"
    ['qwen3-next-80b', 80, 3, true],
    ['qwen3.6-35b-a3b', 35, 3, true],
  ] as [string, number, number, boolean][]) {
    const s = await shapeOf(name),
      all = (s.dense + s.head + s.experts + s.vocab * s.hidden) / 1e9,
      perToken = (s.dense + (withHead ? s.head : 0) + (s.experts * s.moe!.used) / s.moe!.total) / 1e9;
    // Trillions are rounded more than the others.
    assert.ok(Math.abs(all / total - 1) < (total >= 1000 ? 0.03 : 0.01), `${name}: ${all}`);
    assert.ok(Math.abs(perToken - active) < 1, `${name}: ${perToken}`);
  }
});

test('layers for speculative decoding are not a part of the model', async () => {
  const m = await published('glm-4.6'),
    s = await shapeOf('glm-4.6'),
    drafts = m.tensors.filter(t => t.layer === 92);
  // The original has 92 layers, and one more that guesses the next token.
  assert.equal(s.layers, 92);
  assert.ok(drafts.length > 400 && drafts.every(t => s.roles.get(t.name) === 'draft'));
  assert.equal(
    s.spare.draft,
    drafts.reduce((n, t) => n + t.params!, 0),
  );
  // Files without them are complete, and a second one of them is not known.
  const cut = await shapeOf('glm-4.5-air', p => {
    for (const x in p.tensors) {
      const text = p.tensors[x];
      delete p.tensors[x];
      if (!x.startsWith('model.layers.46.')) p.tensors[x.replace('{0-46}', '{0-45}').replace('{1-46}', '{1-45}')] = text;
    }
  });
  assert.deepEqual([cut.dense, cut.experts], [(await shapeOf('glm-4.5-air')).dense, (await shapeOf('glm-4.5-air')).experts]);
  assert.equal(
    await reason('glm-4.6', p => (p.config.num_nextn_predict_layers = 0)),
    'config.json describes 92 layers, but the files have 93.',
  );
});

test('a token reads neither vision towers nor embeddings, and copies and masks are not loaded', async () => {
  for (const [name, read, idle] of [
    // The sums over `visual.*`, and over the vision tower and its projector. Both models use the embedding as output layer.
    ['qwen2.5-vl-3b', 3_754_622_976 - 668_684_288, 668_684_288],
    ['gemma-3-4b', 4_300_079_472 - 419_816_304, 419_816_304],
    ['gemma-3-4b-mlx-4bit', 4_300_079_472 - 419_816_304, 419_816_304],
    // GPT-2 also looks up the position. Its files contain masks of 12 × 1024 × 1024, which are not weights.
    ['gpt2', 137_022_720 - 12 * 1024 ** 2 - 1024 * 768, 1024 * 768],
    // Separate output layer: the embedding is only looked up.
    ['mistral-7b-v0.1', 7_241_732_096 - 32000 * 4096, 32000 * 4096],
    // Old Llama files contain 64 rotary frequencies for each layer.
    ['llama-7b', 6_738_417_664 - 32 * 64 - 32000 * 4096, 32000 * 4096],
    // The first file has a copy of the embedding, the second one does not.
    ['qwen3-0.6b', 596_049_920, 0],
    ['qwen3-0.6b-gptq-int8', 596_049_920, 0],
    ['gemma-3-1b-mlx-6bit', 999_885_952, 0],
  ] as [string, number, number][]) {
    const s = await shapeOf(name);
    assert.deepEqual([s.dense + s.head, s.resident.params], [read, idle], name);
    assert.equal(loadedParams(await published(name), s), read + idle, name);
  }
  assert.equal((await published('gpt2')).params, 137_022_720 - 12 * 1024 ** 2);
  assert.equal((await published('llama-7b')).params, 6_738_417_664 - 32 * 64);
});

test('the size of the feed-forward layers is the one of their matrices', async () => {
  for (const name of SUPPORTED) {
    const { config } = await published(name),
      s = await shapeOf(name),
      // GPT-2 has another name for it and leaves it out. Its authors state "3072 dimensional inner states".
      stated = name === 'gpt2' ? 3072 : (config!.text_config ?? config).intermediate_size;
    assert.equal(s.intermediate, s.moe ? null : stated, name);
  }
  // It has no single size if one layer differs, whatever the config says.
  const pruned = await shapeOf('llama-3.2-1b', p => {
    for (const x of ['gate_proj', 'up_proj', 'down_proj']) {
      const all = `model.layers.{0-15}.mlp.${x}.weight`,
        text = p.tensors[all];
      assert.ok(text, all);
      delete p.tensors[all];
      p.tensors[`model.layers.{0-14}.mlp.${x}.weight`] = text;
      p.tensors[`model.layers.15.mlp.${x}.weight`] = text.replace('8192', '4096');
    }
  });
  assert.equal(pruned.intermediate, null);
});

test('fields that a config leaves out have the default value of the architecture', async () => {
  // This config states neither the heads nor the size of the vocabulary. The original has them.
  const a = await shapeOf('gemma-3-4b-mlx-4bit'),
    b = await shapeOf('gemma-3-4b');
  for (const s of [a, b]) assert.deepEqual([s.heads, s.kvHeads, s.headDim, s.hidden, s.vocab, s.tied], [8, 4, 256, 2560, 262_208, true]);
  const llama = await shapeOf('llama-7b');
  assert.deepEqual([llama.heads, llama.kvHeads, llama.headDim, llama.tied], [32, 32, 128, false]);
  const gpt2 = await shapeOf('gpt2');
  assert.deepEqual([gpt2.heads, gpt2.kvHeads, gpt2.headDim, gpt2.tied, gpt2.maxContext], [12, 12, 64, true, 1024]);
});

test('scales are read with their weights, and notes about the format are not', async () => {
  const load = { precision: 'stored', cache: 'stored', prompt: 100, output: 10, users: 1 } as const;
  for (const [name, read, not] of [
    ['qwen2.5-0.5b-gptq', /self_attn\.o_proj\.(qweight|scales)$/, /\.g_idx$/],
    ['llama-3.2-1b-bnb-4bit', /self_attn\.o_proj\.weight(\.(absmax|quant_map|nested_absmax))?$/, /\.quant_state\./],
    ['llama-3.1-8b-nvfp4', /self_attn\.o_proj\.weight_(packed|scale|global_scale)$/, /\.input_global_scale$/],
    ['qwen2.5-0.5b-awq', /self_attn\.o_proj\.(qweight|scales|qzeros)$/, /^lm_head/],
  ] as [string, RegExp, RegExp][]) {
    const m = await published(name),
      costs = tensorCosts(m, await shapeOf(name), load);
    for (const t of m.tensors) {
      if (read.test(t.name)) assert.equal(costs.get(t.name)!.read, t.bytes, `${name}, ${t.name}`);
      if (not.test(t.name)) assert.equal(costs.get(t.name)!.read, 0, `${name}, ${t.name}`);
    }
  }
  // Zero points are all the same in a symmetric format, so nobody has to read them.
  const zeros = async (name: string) => {
    const m = await published(name);
    return tensorCosts(m, await shapeOf(name), load).get('model.layers.0.mlp.up_proj.qzeros')!.read;
  };
  assert.equal(await zeros('qwen2.5-0.5b-gptq'), 0);
  assert.ok((await zeros('qwen2.5-0.5b-awq')) > 0);
});

test('a model that does not fit an architecture exactly has no estimate, and the reason is stated', async () => {
  const LLAMA = 'llama-3.2-1b',
    rename = (from: string, to: string | null) => (p: Published) => {
      assert.ok(p.tensors[from], from);
      if (to) p.tensors[to] = p.tensors[from];
      delete p.tensors[from];
    };
  for (const [name, change, expected] of [
    ['qwen3-next-80b', p => (p.config.model_type = 'qwen4_moe'), 'The architecture qwen4_moe is not supported.'],
    [
      'qwen3-next-80b',
      p => (p.config.linear_num_value_heads = 16),
      'model.layers.0.linear_attn.conv1d.weight has 32,768 weights, but config.json describes 24,576.',
    ],
    [
      'qwen3.6-35b-a3b',
      p => (p.config.text_config.mamba_ssm_dtype = 'int8'),
      'config.json asks for a state of the type int8, which is not supported.',
    ],
    ['qwen3.6-35b-a3b', p => (p.config.text_config.layer_types[0] = 'mamba'), 'Layers of the type mamba are not supported.'],
    [
      'glm-4.7-flash',
      p => (p.config.kv_lora_rank = 256),
      'model.layers.0.self_attn.kv_a_proj_with_mqa.weight has 1,179,648 weights, but config.json describes 655,360.',
    ],
    [
      'glm-5.3',
      p => (p.config.indexer_types[2] = 'shared'),
      'model.layers.2.self_attn.indexer.k_norm.bias is not part of the architecture glm_moe_dsa.',
    ],
    ['deepseek-v4-flash', p => delete p.config.compress_ratios, 'config.json does not state compress_ratios.'],
    [
      'deepseek-v4.1-flash',
      p => (p.config.text_config.kv_source_layer_ids = [2, 8, 14]),
      'layers.20.attn.compressor.norm.weight is not part of the architecture deepseek_v41.',
    ],
    [LLAMA, p => (p.config.model_type = 'constructor'), 'The architecture constructor is not supported.'],
    [LLAMA, p => delete p.config.model_type, 'config.json does not state the model type.'],
    ['embeddinggemma-300m', null, 'This model reads text in both directions, so it does not generate it token by token.'],
    ['gpt-oss-20b', p => (p.config.layer_types[3] = 'chunked_attention'), 'Layers of the type chunked_attention are not supported.'],
    ['gpt-oss-20b', p => (p.config.sliding_window = null), 'config.json lists layers with a sliding window, but does not state its size.'],
    ['gpt-oss-20b', p => p.config.layer_types.pop(), 'config.json lists the types of 23 layers, but describes 24.'],
    [LLAMA, p => (p.config.num_hidden_layers = 17), 'config.json describes 17 layers, but the files have 16.'],
    [
      LLAMA,
      p => (p.tensors['model.layers.3.self_attn.extra.weight'] = 'BF16 8 8'),
      'model.layers.3.self_attn.extra.weight is not part of the architecture llama.',
    ],
    [LLAMA, p => (p.tensors['mtp.fc.weight'] = 'BF16 8 8'), 'mtp.fc.weight is not part of the architecture llama.'],
    [
      LLAMA,
      rename('model.layers.{0-15}.mlp.up_proj.weight', 'model.layers.{0-2,4-15}.mlp.up_proj.weight'),
      'The files have no mlp.up_proj for layer 3.',
    ],
    [LLAMA, p => (p.config.tie_word_embeddings = false), 'The files have no lm_head.'],
    // The same matrix under two names.
    [LLAMA, p => (p.tensors['embed_tokens.weight'] = 'BF16 128256 2048'), 'The files have 2 of embed_tokens instead of 1.'],
    [
      LLAMA,
      p => (p.config.num_key_value_heads = 4),
      'model.layers.0.self_attn.k_proj.weight has 1,048,576 weights, but config.json describes 524,288.',
    ],
    [LLAMA, p => (p.config.vocab_size = 1000), 'model.embed_tokens.weight has 262,668,288 weights, but config.json describes 2,048,000.'],
    [
      'mixtral-8x7b',
      rename(
        'model.layers.{0-31}.block_sparse_moe.experts.{0-7}.w2.weight',
        'model.layers.{0-31}.block_sparse_moe.experts.{0-6}.w2.weight',
      ),
      'The files have 7 of block_sparse_moe.experts.*.w2 for layer 0 instead of 8.',
    ],
    ['gpt-oss-20b-mlx', p => (p.config.num_local_experts = 64), 'The files have 32 of mlp.experts.down_proj for layer 0 instead of 64.'],
    ['mixtral-8x7b', p => (p.config.num_experts_per_tok = 9), 'config.json routes each token to 9 of 8 experts.'],
  ] as [string, Change | null, string][])
    assert.equal(await reason(name, change ?? undefined), expected);
  const m = await published(LLAMA);
  assert.equal(
    modelShape({ ...m, config: null, entry: { ...m.entry, config: undefined } }),
    'config.json was not found. Put it next to the weights and open the folder.',
  );
  // The file exists, but it cannot be read.
  assert.equal(modelShape({ ...m, config: null }), 'config.json could not be read.');
  // Missing files explain what is missing. Nobody knows what else is in them, even if everything else fits.
  const cut = await published(LLAMA, rename('model.norm.weight', null));
  assert.equal(modelShape(cut), 'The files have no norm.');
  assert.equal(modelShape({ ...cut, issues: ['Found 1 of 2 shards'] }), 'Some shards of this model are missing, so its size is unknown.');
  assert.equal(
    modelShape({ ...m, issues: ['Missing shard: model-00002-of-00002.safetensors'] }),
    'Some shards of this model are missing, so its size is unknown.',
  );
});

test('only some layers have experts if the config says so', async () => {
  // Built from the published 30B model: its first layer gets a dense MLP instead.
  const s = await shapeOf('qwen3-30b-a3b', p => {
    p.config.mlp_only_layers = [0];
    for (const [names, text] of Object.entries(p.tensors)) {
      if (!/\.mlp\./.test(names)) continue;
      delete p.tensors[names];
      const [, layers] = /layers\.\{?([\d,-]+)\}?\./.exec(names)!;
      if (layers === '0') continue;
      p.tensors[names.replace(/layers\.\{0-/, 'layers.{1-').replace(/layers\.\{0,/, 'layers.{')] = text;
    }
    for (const [part, shape] of [
      ['gate_proj', '6144 2048'],
      ['up_proj', '6144 2048'],
      ['down_proj', '2048 6144'],
    ])
      p.tensors[`model.layers.0.mlp.${part}.weight`] = `BF16 ${shape}`;
  });
  assert.equal(s.experts, (28_991_029_248 / 48) * 47);
});
