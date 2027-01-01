import assert from 'node:assert/strict';
import { test } from 'node:test';
import { contrast, costFacts, insights, readParts, tensorCosts } from '../src/core/cost.ts';
import { cacheBytes, estimate, modelShape, type Load, type Precision, type Setup, type Shape } from '../src/core/perf.ts';
import { published, SUPPORTED } from './models/load.ts';

const hw: Setup = { bandwidth: 1e9, flops: 1e12, memory: 9e10 };
const shapeOf = async (name: string) => modelShape(await published(name)) as Shape;

test('costs of single tensors add up to the estimate of the whole model', async () => {
  for (const name of SUPPORTED) {
    const m = await published(name),
      s = await shapeOf(name);
    for (const [users, prompt, precision, cache] of [
      [1, 200, 'stored', 'stored'],
      [7, 200, 4, 8],
      [7, 100, 'stored', 'stored'], // The reply leaves the window of 128 tokens in gpt-oss.
      [3, 5000, 16, 4],
    ] as [number, number, Precision, Precision][]) {
      const l: Load = { precision, cache, prompt, output: 40, users },
        costs = tensorCosts(m, s, l),
        all = [...costs.values()],
        parts = readParts(costs),
        e = estimate(s, hw, l);
      for (const [what, a, b] of [
        ['read', all.reduce((n, x) => n + x.read, 0), e.bytesPerStep],
        ['operations', all.reduce((n, x) => n + x.ops, 0), e.opsPerStep + e.otherOps.step],
        ['cache', all.reduce((n, x) => n + x.cache, 0), users * e.cachePerUser],
        ['parts', parts.reduce((n, x) => n + x.bytes, 0), e.bytesPerStep],
        ['cache per step', parts.find(x => x.id === 'kv')!.bytes, e.cachePerStep],
      ] as [string, number, number][])
        assert.ok(Math.abs(a - b) <= 1e-9 * b, `${name}, ${users} users, prompt ${prompt}, ${what}: ${a} is not ${b}`);
    }
  }
});

test('mixed precision: each tensor reads the bytes it is stored in', async () => {
  const name = 'gpt-oss-20b',
    c = tensorCosts(await published(name), await shapeOf(name), {
      precision: 'stored',
      cache: 'stored',
      prompt: 200,
      output: 40,
      users: 1,
    }),
    layer = 'model.layers.0.';
  assert.equal(c.get('model.norm.weight')!.read, 2880 * 2);
  assert.equal(c.get(`${layer}self_attn.q_proj.weight`)!.read, 4096 * 2880 * 2);
  // One token reads 4 of the 32 experts. Each block of 32 weights has 16 bytes and one byte for its scale.
  assert.equal(c.get(`${layer}mlp.experts.down_proj_blocks`)!.read, 4 * 2880 * 90 * 16);
  assert.equal(c.get(`${layer}mlp.experts.down_proj_scales`)!.read, 4 * 2880 * 90);
});

test('cache belongs to keys and values, and embeddings that are only looked up cost nothing', async () => {
  const name = 'mistral-7b-instruct-v0.3',
    c = tensorCosts(await published(name), await shapeOf(name), {
      precision: 'stored',
      cache: 'stored',
      prompt: 200,
      output: 40,
      users: 1,
    }),
    owners = [...c].filter(x => x[1].cache > 0).map(x => x[0]);
  assert.deepEqual(
    owners,
    Array.from({ length: 32 }, (_, i) => ['k', 'v'].map(x => `model.layers.${i}.self_attn.${x}_proj.weight`)).flat(),
  );
  assert.equal(c.get('model.embed_tokens.weight')!.read, 0);
  assert.equal(c.get('lm_head.weight')!.part, 'head');
  // Here the embedding is the output layer, and the file has a second copy of it.
  const tied = 'qwen3-0.6b',
    t = tensorCosts(await published(tied), await shapeOf(tied), {
      precision: 'stored',
      cache: 'stored',
      prompt: 200,
      output: 40,
      users: 1,
    });
  assert.equal(t.get('model.embed_tokens.weight')!.part, 'head');
  assert.equal(t.get('model.embed_tokens.weight')!.read, 151_936 * 1024 * 2);
  assert.equal(t.get('lm_head.weight')!.read, 0);
});

test('sentences state where the cache overtakes the weights', async () => {
  const s = await shapeOf('mistral-7b-instruct-v0.3'),
    l: Load = { precision: 'stored', cache: 'stored', prompt: 200, output: 40, users: 1 },
    big = { ...hw, flops: null, memory: 1e12 };
  const n = Number(/Above concurrency (\d+), KV cache traffic exceeds/.exec(insights(s, big, l).join(' '))![1]);
  const kv = (users: number) => (users * cacheBytes(s, 220, 'stored')) / estimate(s, big, { ...l, users }).bytesPerStep;
  assert.ok(kv(n) <= 0.5 && kv(n + 1) > 0.5);
  assert.match(insights(s, big, { ...l, users: n + 1 }).join(' '), /more than all weights/);
  assert.match(insights(await shapeOf('mixtral-8x7b'), big, l)[0], /2 of 8 experts/);
});

test('contrast names the reason for a smaller cache', async () => {
  const s = await shapeOf('mistral-7b-instruct-v0.3'),
    wide = { ...s, kvHeads: 16, caches: s.caches.map(layer => layer.map(c => ({ ...c, numbers: c.numbers * 2 }))) },
    l: Load = { precision: 16, cache: 'stored', prompt: 200, output: 40, users: 1 };
  assert.match(contrast(s, wide, 'A', 'B', hw, l)[0], /^A needs 2× less KV cache than B for 240 tokens: 8 KV heads instead of 16\./);
  assert.match(contrast(s, s, 'A', 'B', hw, l).join(' '), /the same KV cache.*same throughput bound/);
  assert.match(contrast(s, wide, 'A', 'B', { ...hw, memory: 10 }, l).at(-1)!, /A and B do not fit/);
  // Compressed keys and values have no heads: 576 numbers instead of 2 × 8 × 128.
  assert.equal(
    contrast(await shapeOf('glm-4.7-flash'), s, 'GLM', 'Mistral', null, l)[0],
    'GLM needs 2.4× less KV cache than Mistral for 240 tokens: 576 numbers per token and layer instead of 2,048. The same memory holds that many more requests of this length.',
  );
  assert.match(
    contrast(await shapeOf('glm-4.7-flash'), await shapeOf('deepseek-v3'), 'GLM', 'DeepSeek', null, l)[0],
    /^GLM needs 1\.3× less KV cache than DeepSeek for 240 tokens: 47 layers instead of 61\./,
  );
});

test('linear attention is a reason for a smaller cache of long texts, and a larger one of short texts', async () => {
  const [hybrid, full] = [await shapeOf('qwen3.6-35b-a3b'), await shapeOf('qwen3-30b-a3b')],
    load = (prompt: number): Load => ({ precision: 'stored', cache: 'stored', prompt, output: 240, users: 1 }),
    say = (prompt: number) => contrast(hybrid, full, 'Qwen3.6', 'Qwen3', null, load(prompt))[0],
    // By hand: 30 states with 32 bits and the inputs of their convolutions, and 10 layers with 2 heads of size 256. Qwen3 has 48
    // layers with 4 heads of size 128.
    [a, b] = [(n: number) => 30 * (32 * 128 * 128 * 4 + 3 * 8192 * 2) + 10 * n * 2 * 2 * 256 * 2, (n: number) => 48 * n * 2 * 4 * 128 * 2];
  assert.equal((b(8191) / a(8191)).toFixed(1), '3.5');
  assert.equal((a(299) / b(299)).toFixed(1), '2.4');
  assert.match(say(7952), /^Qwen3\.6 needs 3\.5× less KV cache than Qwen3 for 8,192 tokens: /);
  assert.match(say(7952), /linear attention in 30 layers/);
  assert.match(say(60), /^Qwen3 needs 2\.4× less KV cache than Qwen3\.6 for 300 tokens: /);
  assert.doesNotMatch(say(60), /linear|KV head/);
  // A shorter context does not make a state smaller.
  const many = insights(hybrid, { ...hw, flops: null, memory: 1e13 }, { ...load(60), users: 500 }).join(' ');
  assert.match(many, /KV cache is \d+% of memory traffic, more than all weights\. Weight quantization can remove at most \d+%\.$/);
});

test('a limit that counts compute is not compared with one that cannot', async () => {
  const original = await shapeOf('qwen3-0.6b'),
    fp8 = await shapeOf('qwen3-0.6b-fp8'),
    l: Load = { precision: 'stored', cache: 'stored', prompt: 200, output: 40, users: 1 },
    say = (hw: Setup, l: Load) => contrast(original, fp8, 'A', 'B', hw, l).at(-1)!,
    speed = costFacts(hw, l).find(f => f.label.startsWith('Throughput'))!;
  assert.equal(
    say(hw, l),
    'The throughput bounds cannot be compared. Engines compute B with fewer than 16 bits, and the benchmark measures only 16.',
  );
  assert.deepEqual([speed.comparable!(original, fp8), speed.comparable!(original, original)], [false, true]);
  // With the same precision for both, or when compute is not measured at all, both limits count the same.
  assert.match(say(hw, { ...l, precision: 16 }), /have about the same throughput bound/);
  assert.match(say({ ...hw, flops: null }, l), /the throughput bound of B is .*× that of A/);
});

test('sentences on compute say for which arithmetic they hold', async () => {
  const s = await shapeOf('qwen3-0.6b'),
    say = (more: Partial<Load>, flops = 2e10) =>
      insights(
        s,
        { ...hw, flops, memory: 1e13 },
        { precision: 'stored', cache: 'stored', prompt: 200, output: 40, users: 1, ...more },
      ).join(' ');
  assert.match(say({}), /Decode becomes compute-bound from concurrency \d+\.$/);
  assert.match(say({ precision: 4 }), /Decode becomes compute-bound from concurrency \d+ with 16-bit arithmetic\.$/);
  assert.match(say({}, 1e9), /^Decode is compute-bound here: /);
  assert.match(say({ cache: 8 }, 1e9), /^Decode with 16-bit arithmetic is compute-bound here: /);
});

test('a sliding window makes the cache smaller, but only from its size on', async () => {
  const gemma = await shapeOf('gemma-3-1b'),
    qwen = await shapeOf('qwen3-0.6b'),
    load = (prompt: number): Load => ({ precision: 'stored', cache: 'stored', prompt, output: 192, users: 1 }),
    perToken = (s: Shape, prompt: number) =>
      costFacts(null, load(prompt))
        .find(f => f.label === 'KV cache per token')!
        .get(s);
  // 16-bit keys and values: 1 head of 256 in each layer of Gemma, 8 heads of 128 in each of the 28 layers of Qwen.
  const inGemma = 2 * 256 * 2,
    inQwen = 28 * 2 * 8 * 128 * 2;
  assert.deepEqual([perToken(gemma, 300), perToken(gemma, 8000)], [26 * inGemma, ((22 * 511 + 4 * 8191) * inGemma) / 8191]);
  assert.deepEqual([perToken(qwen, 300), perToken(qwen, 8000)], [inQwen, inQwen]);
  const say = (prompt: number) => contrast(gemma, qwen, 'Gemma', 'Qwen', null, load(prompt))[0];
  assert.equal(
    say(300),
    'Gemma needs 4.3× less KV cache than Qwen for 492 tokens: 1 KV head instead of 8 and 26 layers instead of 28. The same memory holds that many more requests of this length.',
  );
  assert.equal(
    say(8000),
    'Gemma needs 20.8× less KV cache than Qwen for 8,192 tokens: 1 KV head instead of 8, 26 layers instead of 28 and a window of 512 tokens in 22 layers. The same memory holds that many more requests of this length.',
  );
  // The window can be the only reason.
  const full = {
    ...gemma,
    windows: gemma.windows.map(() => Infinity),
    caches: gemma.caches.map(layer => layer.map(c => ({ ...c, window: Infinity }))),
  };
  assert.match(
    contrast(full, gemma, 'A', 'B', null, load(8000))[0],
    /^B needs 4\.8× less KV cache than A for 8,192 tokens: a window of 512 tokens in 22 layers\./,
  );
  assert.equal(contrast(full, gemma, 'A', 'B', null, load(300))[0], 'Both need the same KV cache for 492 tokens, 13.1 MB.');
  // One layer more is not the same, so both sizes are stated.
  const longer = { ...full, layers: 27, windows: [...full.windows, Infinity], caches: [...full.caches, full.caches[0]] };
  assert.equal(
    contrast(longer, gemma, 'A', 'B', null, load(300))[0],
    'Both need about the same KV cache for 492 tokens, 13.6 MB and 13.1 MB.',
  );
});
