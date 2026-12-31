import assert from 'node:assert/strict';
import { test } from 'node:test';
import { contrast, insights, readParts, tensorCosts } from '../src/core/cost.ts';
import { cacheBytes, estimate, modelShape, type Load, type Setup, type Shape } from '../src/core/perf.ts';
import { published, SUPPORTED } from './models/load.ts';

const hw: Setup = { bandwidth: 1e9, flops: 1e12, memory: 1e11, usable: 0.9 };
const shapeOf = async (name: string) => modelShape(await published(name)) as Shape;

test('costs of single tensors add up to the estimate of the whole model', async () => {
  for (const name of SUPPORTED) {
    const m = await published(name),
      s = await shapeOf(name);
    for (const [users, prompt, precision] of [
      [1, 200, 'stored'],
      [7, 200, 4],
      [7, 100, 'stored'], // The reply leaves the window of 128 tokens in gpt-oss.
      [3, 5000, 16],
    ] as [number, number, Load['precision']][]) {
      const l: Load = { precision, prompt, output: 40, users },
        costs = tensorCosts(m, s, l),
        all = [...costs.values()],
        parts = readParts(costs),
        e = estimate(s, hw, l);
      for (const [what, a, b] of [
        ['read', all.reduce((n, x) => n + x.read, 0), e.bytesPerStep],
        ['operations', all.reduce((n, x) => n + x.ops, 0), e.opsPerStep],
        ['cache', all.reduce((n, x) => n + x.cache, 0), users * cacheBytes(s, prompt + 40)],
        ['parts', parts.reduce((n, x) => n + x.bytes, 0), e.bytesPerStep],
        ['cache per step', parts.find(x => x.id === 'kv')!.bytes, e.cachePerStep],
      ] as [string, number, number][])
        assert.ok(Math.abs(a - b) <= 1e-9 * b, `${name}, ${users} users, prompt ${prompt}, ${what}: ${a} is not ${b}`);
    }
  }
});

test('mixed precision: each tensor reads the bytes it is stored in', async () => {
  const name = 'gpt-oss-20b',
    c = tensorCosts(await published(name), await shapeOf(name), { precision: 'stored', prompt: 200, output: 40, users: 1 }),
    layer = 'model.layers.0.';
  assert.equal(c.get('model.norm.weight')!.read, 2880 * 2);
  assert.equal(c.get(`${layer}self_attn.q_proj.weight`)!.read, 4096 * 2880 * 2);
  // One token reads 4 of the 32 experts. Each block of 32 weights has 16 bytes and one byte for its scale.
  assert.equal(c.get(`${layer}mlp.experts.down_proj_blocks`)!.read, 4 * 2880 * 90 * 16);
  assert.equal(c.get(`${layer}mlp.experts.down_proj_scales`)!.read, 4 * 2880 * 90);
});

test('cache belongs to keys and values, and embeddings that are only looked up cost nothing', async () => {
  const name = 'mistral-7b-instruct-v0.3',
    c = tensorCosts(await published(name), await shapeOf(name), { precision: 'stored', prompt: 200, output: 40, users: 1 }),
    owners = [...c].filter(x => x[1].cache > 0).map(x => x[0]);
  assert.deepEqual(
    owners,
    Array.from({ length: 32 }, (_, i) => ['k', 'v'].map(x => `model.layers.${i}.self_attn.${x}_proj.weight`)).flat(),
  );
  assert.equal(c.get('model.embed_tokens.weight')!.read, 0);
  assert.equal(c.get('lm_head.weight')!.part, 'head');
  // Here the embedding is the output layer, and the file has a second copy of it.
  const tied = 'qwen3-0.6b',
    t = tensorCosts(await published(tied), await shapeOf(tied), { precision: 'stored', prompt: 200, output: 40, users: 1 });
  assert.equal(t.get('model.embed_tokens.weight')!.part, 'head');
  assert.equal(t.get('model.embed_tokens.weight')!.read, 151_936 * 1024 * 2);
  assert.equal(t.get('lm_head.weight')!.read, 0);
});

test('sentences state where the cache overtakes the weights', async () => {
  const s = await shapeOf('mistral-7b-instruct-v0.3'),
    l: Load = { precision: 'stored', prompt: 200, output: 40, users: 1 },
    big = { ...hw, flops: null, memory: 1e12 };
  const n = Number(/Above concurrency (\d+), KV cache traffic exceeds/.exec(insights(s, big, l).join(' '))![1]);
  const kv = (users: number) => (users * cacheBytes(s, 220)) / estimate(s, big, { ...l, users }).bytesPerStep;
  assert.ok(kv(n) <= 0.5 && kv(n + 1) > 0.5);
  assert.match(insights(s, big, { ...l, users: n + 1 }).join(' '), /more than all weights/);
  assert.match(insights(await shapeOf('mixtral-8x7b'), big, l)[0], /2 of 8 experts/);
});

test('contrast names the reason for a smaller cache', async () => {
  const s = await shapeOf('mistral-7b-instruct-v0.3'),
    wide = { ...s, kvHeads: 16, kvPerLayerToken: s.kvPerLayerToken * 2 },
    l: Load = { precision: 16, prompt: 200, output: 40, users: 1 };
  assert.match(contrast(s, wide, 'A', 'B', hw, l)[0], /^A needs 2× less KV cache per token than B: 8 KV heads instead of 16\./);
  assert.match(contrast(s, s, 'A', 'B', hw, l).join(' '), /about the same KV cache.*same throughput bound/);
  assert.match(contrast(s, wide, 'A', 'B', { ...hw, memory: 10 }, l).at(-1)!, /A and B do not fit/);
});
