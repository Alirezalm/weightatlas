/** A limit must hold for every engine, so simulated engines try to beat the limits here. */
import assert from 'node:assert/strict';
import { test } from 'node:test';
import type { Model } from '../src/core/model.ts';
import { estimate, modelShape, type Load, type Shape } from '../src/core/perf.ts';
import { published } from './models/load.ts';

/**
 * Output tokens per second when `users` requests are always in flight on a perfect machine: each pass over the model takes
 * exactly as long as its traffic or its operations need, whichever is more. As in vLLM, every reply gets one token in each
 * pass, and prompts fill what is left. `prompts` is how many prompt tokens a pass takes. "balanced" adds them until compute
 * takes as long as memory, which wastes neither. All requests use the same experts, the luckiest case.
 */
function simulate(m: Model, s: Shape, hw: { bandwidth: number; flops: number }, l: Load, prompts: number | 'balanced'): number {
  const used = (name: string) => (s.roles.get(name) === 'experts' ? s.moe!.used / s.moe!.total : 1),
    read = m.tensors.filter(t => !['idle', 'draft', 'unused'].includes(s.roles.get(t.name)!)),
    matrices = read.filter(t => t.shape.length > 1 && s.roles.get(t.name) !== 'head'),
    weights = read.reduce((sum, t) => sum + t.bytes * used(t.name), 0),
    opsPerToken = matrices.reduce((sum, t) => sum + 2 * t.params! * used(t.name), 0),
    opsPerOutput = 2 * s.vocab * s.hidden,
    cachePerToken = 2 * s.kvHeads * s.headDim * 2,
    /** Tokens that the token at this position attends to in all layers, itself included. */
    attended = Array.from({ length: l.prompt + l.output }, (_, i) => s.windows.reduce((sum, w) => sum + Math.min(w, i + 1), 0)),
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
      // A pass reads the older tokens from the cache once, and writes the new one.
      bytes += (first ? attended[r.done] : s.layers) * cachePerToken;
      ops += opsPerToken + attended[r.done] * 4 * s.heads * s.headDim;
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

test('no schedule beats the limit for several users', async () => {
  const best: string[] = [];
  const names = ['qwen3-0.6b', 'gemma-3-1b', 'qwen3-30b-a3b', 'glm-4.5-air'];
  for (const name of names)
    for (const flops of [1e13, 1e14, 1e15])
      for (const [prompt, output] of [
        [512, 64],
        [64, 128],
      ])
        for (const users of [1, 4, 32, 128]) {
          const m = await published(name),
            s = modelShape(m) as Shape,
            hw = { bandwidth: 1e12, flops, memory: 1e13 },
            l: Load = { precision: 'stored', cache: 'stored', prompt, output, users },
            limit = estimate(s, hw, l).total,
            reached = ([Infinity, 256, 'balanced'] as const).map(p => simulate(m, s, hw, l, p) / limit);
          for (const r of reached) assert.ok(r <= 1 + 1e-9, `${name}, ${flops} FLOPS, ${prompt} + ${output}, ${users} users: ${reached}`);
          if (Math.max(...reached) > 0.95) best.push(name);
        }
  // A limit that no schedule comes near would hold too, but nobody could use it.
  for (const name of names) assert.ok(best.filter(x => x === name).length >= 5, `${best}`);
});
