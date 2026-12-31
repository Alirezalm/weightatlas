import assert from 'node:assert/strict';
import { test } from 'node:test';
import { contrast, insights, readParts, tensorCosts } from '../src/core/cost.ts';
import { matrixShape, parseName, type Model, type Tensor } from '../src/core/model.ts';
import { cacheBytes, estimate, modelShape, type Load, type Setup, type Shape } from '../src/core/perf.ts';

function model(config: any, list: [string, number[]][]): Model {
  const tensors = list.map(([name, shape]) => {
    const [rows, cols] = matrixShape(shape),
      params = rows * cols;
    return { name, shape, rows, cols, params, bytes: params * 2, dtype: 'BF16', kind: 'float', ...parseName(name) } as unknown as Tensor;
  });
  return { name: 'org/m', config, tensors, issues: [] } as unknown as Model;
}
const base = { num_hidden_layers: 3, num_attention_heads: 4, num_key_value_heads: 2, hidden_size: 64, vocab_size: 500 };
const block = (i: number, mlp: [string, number[]][]): [string, number[]][] => [
  [`model.layers.${i}.input_layernorm.weight`, [64]],
  [`model.layers.${i}.self_attn.q_proj.weight`, [64, 64]],
  [`model.layers.${i}.self_attn.k_proj.weight`, [32, 64]],
  [`model.layers.${i}.self_attn.v_proj.weight`, [32, 64]],
  [`model.layers.${i}.self_attn.o_proj.weight`, [64, 64]],
  ...mlp.map(([n, s]) => [`model.layers.${i}.${n}`, s] as [string, number[]]),
];
const wrap = (mlp: [string, number[]][], head = true): [string, number[]][] => [
  ['model.embed_tokens.weight', [500, 64]],
  ...[0, 1, 2].flatMap(i => block(i, mlp)),
  ['model.norm.weight', [64]],
  ...(head ? [['lm_head.weight', [500, 64]] as [string, number[]]] : []),
];
const DENSE: [string, number[]][] = [
  ['mlp.up_proj.weight', [128, 64]],
  ['mlp.down_proj.weight', [64, 128]],
];
const experts = (n: number): [string, number[]][] => [
  ['block_sparse_moe.gate.weight', [n, 64]],
  ...Array.from({ length: n }, (_, e) => [`block_sparse_moe.experts.${e}.w1.weight`, [128, 64]] as [string, number[]]),
];
const hw: Setup = { bandwidth: 1e9, flops: 1e12, memory: 1e9, usable: 0.9 };

const MODELS: [string, Model][] = [
  ['dense', model({ ...base, tie_word_embeddings: false }, wrap(DENSE))],
  ['tied, one copy', model({ ...base, tie_word_embeddings: true }, wrap(DENSE, false))],
  ['tied, stored twice', model({ ...base, tie_word_embeddings: true }, wrap(DENSE))],
  ['experts', model({ ...base, num_local_experts: 8, num_experts_per_tok: 2 }, wrap(experts(8)))],
  [
    'sliding window',
    model({ ...base, sliding_window: 50, layer_types: ['sliding_attention', 'full_attention', 'sliding_attention'] }, wrap(DENSE)),
  ],
  [
    'joint attention matrix',
    model({ n_layer: 1, n_head: 4, n_embd: 64, vocab_size: 500 }, [
      ['wte.weight', [500, 64]],
      ['h.0.attn.c_attn.weight', [64, 192]],
      ['h.0.attn.c_proj.weight', [64, 64]],
      ['h.0.mlp.c_fc.weight', [64, 256]],
    ]),
  ],
];
test('costs of single tensors add up to the estimate of the whole model', () => {
  for (const [name, m] of MODELS)
    for (const [users, prompt] of [
      [1, 200],
      [7, 200],
      [7, 30], // The reply leaves the sliding window of 50 tokens.
    ])
      for (const precision of ['stored', 4] as const) {
        const s = modelShape(m) as Shape,
          l: Load = { precision, prompt, output: 40, users },
          c = [...tensorCosts(m, s, l).values()],
          e = estimate(s, hw, l);
        const near = (a: number, b: number, what: string) =>
          assert.ok(Math.abs(a - b) <= 1e-9 * b, `${name}, ${users} users, prompt ${prompt}, ${what}: ${a} is not ${b}`);
        near(
          c.reduce((a, x) => a + x.read, 0),
          e.bytesPerStep,
          'read',
        );
        near(
          c.reduce((a, x) => a + x.ops, 0),
          e.stepCompute! * hw.flops!,
          'operations',
        );
        near(
          c.reduce((a, x) => a + x.cache, 0),
          users * cacheBytes(s, prompt + 40),
          'cache',
        );
        near(
          readParts(tensorCosts(m, s, l)).reduce((a, x) => a + x.bytes, 0),
          e.bytesPerStep,
          'parts',
        );
        near(readParts(tensorCosts(m, s, l)).find(x => x.id === 'kv')!.bytes, e.cachePerStep, 'cache per step');
      }
});

test('mixed precision: each tensor reads the bytes it is stored in', () => {
  const m = structuredClone(MODELS[0][1]);
  for (const t of m.tensors) if (/_proj/.test(t.name)) t.bytes = t.params! / 2;
  const s = modelShape(m) as Shape,
    l: Load = { precision: 'stored', prompt: 200, output: 40, users: 3 },
    c = tensorCosts(m, s, l);
  assert.equal(c.get('model.norm.weight')!.read, 128);
  assert.equal(c.get('model.layers.0.self_attn.q_proj.weight')!.read, 2048);
  assert.ok(Math.abs([...c.values()].reduce((a, x) => a + x.read, 0) - estimate(s, hw, l).bytesPerStep) < 1e-6);
});

test('cache belongs to keys and values, and embeddings that are only looked up cost nothing', () => {
  const m = MODELS[0][1],
    c = tensorCosts(m, modelShape(m) as Shape, { precision: 'stored', prompt: 200, output: 40, users: 1 });
  assert.deepEqual(
    [...c].filter(x => x[1].cache > 0).map(x => x[0].split('.').slice(2, 5).join('.')),
    ['0.self_attn.k_proj', '0.self_attn.v_proj', '1.self_attn.k_proj', '1.self_attn.v_proj', '2.self_attn.k_proj', '2.self_attn.v_proj'],
  );
  assert.equal(c.get('model.embed_tokens.weight')!.read, 0);
  assert.equal(c.get('lm_head.weight')!.part, 'head');
});

test('sentences state where the cache overtakes the weights', () => {
  const s = modelShape(MODELS[0][1]) as Shape,
    l: Load = { precision: 'stored', prompt: 200, output: 40, users: 1 },
    big = { ...hw, flops: null, memory: 1e12 };
  const n = Number(/Above concurrency (\d+), KV cache traffic exceeds/.exec(insights(s, big, l).join(' '))![1]);
  const kv = (users: number) => (users * cacheBytes(s, 220)) / estimate(s, big, { ...l, users }).bytesPerStep;
  assert.ok(kv(n) <= 0.5 && kv(n + 1) > 0.5);
  assert.match(insights(s, big, { ...l, users: n + 1 }).join(' '), /more than all weights/);
  assert.match(insights(modelShape(MODELS[3][1]) as Shape, big, l)[0], /2 of 8 experts/);
});

test('contrast names the reason for a smaller cache', () => {
  const s = modelShape(MODELS[0][1]) as Shape,
    wide = { ...s, kvHeads: 4, kvPerLayerToken: s.kvPerLayerToken * 2 },
    l: Load = { precision: 16, prompt: 200, output: 40, users: 1 };
  assert.match(contrast(s, wide, 'A', 'B', hw, l)[0], /^A needs 2× less KV cache per token than B: 2 KV heads instead of 4\./);
  assert.match(contrast(s, s, 'A', 'B', hw, l).join(' '), /about the same KV cache.*same throughput bound/);
  assert.match(contrast(s, wide, 'A', 'B', { ...hw, memory: 10 }, l).at(-1)!, /A and B do not fit/);
});
