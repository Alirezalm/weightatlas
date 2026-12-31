/** A limit must hold for every engine, so simulated engines try to beat the limits here. */
import assert from 'node:assert/strict';
import { test } from 'node:test';
import type { Model } from '../src/core/model.ts';
import { estimate, modelShape, type Load, type Shape } from '../src/core/perf.ts';
import { published, type Published } from './models/load.ts';

/** Bytes that an engine keeps for the keys and values of a token in a layer, and the operations that others need to attend to it. */
interface Engine {
  size: number;
  ops: number;
}
/** With latent attention, an engine can keep the short vector that keys and values are made from, or all keys and values. */
function engines({ config: c }: Model): (Engine | null)[] {
  if (!c!.kv_lora_rank) return [null];
  const heads = c!.num_attention_heads,
    [short, position, key, value] = [c!.kv_lora_rank, c!.qk_rope_head_dim, c!.qk_nope_head_dim, c!.v_head_dim];
  return [
    { size: 2 * (short + position), ops: 2 * heads * (2 * short + position) },
    { size: 2 * (heads * (key + value) + position), ops: 2 * heads * (key + position + value) },
  ];
}

interface Hardware {
  bandwidth: number;
  flops: number;
}
/**
 * Output tokens per second when `users` requests are always in flight on a perfect machine: each pass over the model takes
 * exactly as long as its traffic or its operations need, whichever is more. As in vLLM, every reply gets one token in each
 * pass, and prompts fill what is left. `prompts` is how many prompt tokens a pass takes. "balanced" adds them until compute
 * takes as long as memory, which wastes neither. All requests use the same experts, the luckiest case. Comparing tokens with the
 * keys of an index and changing a state take no time. As in vLLM with ReplaySSM, the engine reads a state in every pass, but
 * collects its changes, and here nothing counts for writing them.
 */
function simulate(m: Model, s: Shape, hw: Hardware, l: Load, prompts: number | 'balanced', engine: Engine | null): number {
  const used = (name: string) => (s.roles.get(name) === 'experts' ? s.moe!.used / s.moe!.total : 1),
    read = m.tensors.filter(t => !['idle', 'table', 'draft', 'unused'].includes(s.roles.get(t.name)!)),
    // Only a token that yields output passes the head.
    ops = (head: boolean) =>
      read
        .filter(t => t.shape.length > 1 && (s.roles.get(t.name) === 'head') === head)
        .reduce((sum, t) => sum + 2 * t.params! * used(t.name), 0),
    weights = read.reduce((sum, t) => sum + t.bytes * used(t.name), 0),
    [opsPerToken, opsPerOutput] = [ops(false), ops(true)],
    /** For the token at each position: bytes of all entries that it needs, its own included, bytes of its own, and operations. */
    positions = Array.from({ length: l.prompt + l.output }, (_, i) => {
      const sum = { needs: 0, writes: 0, ops: 0 };
      for (const c of s.caches.flat()) {
        const own = c.kind === 'kv' ? engine : null,
          size = own?.size ?? (c.bits ?? 16 * c.numbers) / 8,
          complete = (tokens: number) => Math.floor(tokens / c.tokens),
          writes = c.kind === 'state' ? 0 : complete(i + 1) - complete(i),
          // It skips the index while there is nothing to select.
          all = c.selects && complete(i + 1) <= c.selects ? writes : complete(Math.min(c.window, i + 1)),
          needs = Math.min(c.reads, all);
        sum.needs += needs * size;
        sum.writes += writes * size;
        if (c.kind === 'kv') sum.ops += needs * (own?.ops ?? c.ops);
      }
      return sum;
    }),
    requests = l.users * 4,
    start = () => ({ done: 0, replied: 0 });
  let time = 0,
    started = l.users,
    active = Array.from({ length: l.users }, start);
  while (active.length) {
    let bytes = weights,
      ops = 0,
      room = prompts === 'balanced' ? Infinity : prompts;
    const work = (r: ReturnType<typeof start>, first: boolean) => {
      const at = positions[r.done];
      // A pass reads the older tokens from the cache once, and writes the new one.
      bytes += first ? at.needs : at.writes;
      ops += opsPerToken + at.ops;
      r.done++;
      if (r.done < l.prompt) return;
      ops += opsPerOutput;
      r.replied++;
    };
    const inPrompt = active.filter(r => r.done < l.prompt);
    for (const r of active) if (!inPrompt.includes(r)) work(r, true);
    let any = inPrompt.length < active.length;
    for (const r of inPrompt)
      for (let first = true; r.done < l.prompt && room > 0; first = false) {
        if (any && prompts === 'balanced' && ops / hw.flops >= bytes / hw.bandwidth) break;
        work(r, first);
        any = true;
        room--;
      }
    time += Math.max(bytes / hw.bandwidth, ops / hw.flops);
    active = active.flatMap(r => (r.replied < l.output ? [r] : started++ < requests ? [start()] : []));
  }
  return (requests * l.output) / time;
}

/** A DeepSeek model converted to BF16, so that compute has a limit, and with an index that selects fewer entries than the test uses. */
const sparse = (selected: number) => (p: Published) => {
  p.config.index_topk = selected;
  delete p.config.quantization_config;
  for (const [name, text] of Object.entries(p.tensors))
    if (/_scale_inv$|\.scale$/.test(name)) delete p.tensors[name];
    else p.tensors[name] = text.replace('F8_E4M3', 'BF16').replace(/^I8 (\d+) (\d+)$/, (_, rows, bytes) => `BF16 ${rows} ${2 * bytes}`);
};

test('no schedule beats the limit for several users', async () => {
  const best: string[] = [],
    changes: Record<string, ReturnType<typeof sparse>> = { 'deepseek-v3.2': sparse(200), 'deepseek-v4-flash': sparse(20) },
    names = [
      ...['qwen3-0.6b', 'gemma-3-1b', 'qwen3-30b-a3b', 'glm-4.5-air', 'glm-4.7-flash'],
      ...['deepseek-v3.2', 'deepseek-v4-flash', 'qwen3.6-35b-a3b'],
    ];
  for (const name of names) {
    const m = await published(name, changes[name]),
      s = modelShape(m) as Shape;
    for (const flops of [1e13, 1e14, 1e15])
      for (const [prompt, output] of [
        [512, 64],
        [64, 128],
      ])
        for (const users of [1, 4, 32, 128]) {
          const hw = { bandwidth: 1e12, flops, memory: 1e13 },
            l: Load = { precision: 'stored', cache: 'stored', prompt, output, users },
            limit = estimate(s, hw, l).total,
            reached = engines(m).flatMap(e => ([Infinity, 256, 'balanced'] as const).map(p => simulate(m, s, hw, l, p, e) / limit));
          for (const r of reached) assert.ok(r <= 1 + 1e-9, `${name}, ${flops} FLOPS, ${prompt} + ${output}, ${users} users: ${reached}`);
          if (Math.max(...reached) > 0.95) best.push(name);
        }
  }
  // A limit that no schedule comes near would hold too, but nobody could use it.
  for (const name of names) assert.ok(best.filter(x => x === name).length >= 5, `${best}`);
});
