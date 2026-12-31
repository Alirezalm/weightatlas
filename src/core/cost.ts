/** What each tensor costs while a model generates text, and what that means in plain sentences. */
import { bytes, count, plural } from './format.ts';
import type { Model, Tensor } from './model.ts';
import { cacheBytes, estimate, roleOf, touched, weightBytes, type Load, type Setup, type Shape } from './perf.ts';
import { componentOf } from './structure.ts';

export type Part = 'attention' | 'mlp' | 'experts' | 'head' | 'other';
export const PARTS: { id: Part | 'kv'; label: string }[] = [
  { id: 'attention', label: 'attention' },
  { id: 'mlp', label: 'MLP' },
  { id: 'experts', label: 'MoE experts' },
  { id: 'head', label: 'lm_head' },
  { id: 'other', label: 'norms and other' },
  { id: 'kv', label: 'KV cache' },
];
/** Bytes and operations of one tensor in one decode step for all users. */
export interface Cost {
  part: Part /** Weights and cache together. */;
  read: number /** The part of `read` that is cache. */;
  readCache: number;
  ops: number /** Cache in memory once every reply is complete. */;
  cache: number;
}

/** Tensors that fill the cache of each layer: keys and values, or the one matrix that makes both. */
function cacheOwners(m: Model): Map<number, Tensor[]> {
  const size = new Map<string, number>(),
    out = new Map<number, Tensor[]>();
  for (const t of m.tensors) if (t.layer >= 0) size.set(t.stack, (size.get(t.stack) ?? 0) + t.params);
  // Vision or audio towers have attention too, but keep no cache.
  const main = [...size].sort((a, b) => b[1] - a[1])[0]?.[0],
    all = m.tensors.filter(t => t.layer >= 0 && t.stack === main && t.rows > 1 && componentOf(t) === 'attention');
  for (const t of all) out.set(t.layer, [...(out.get(t.layer) ?? []), t]);
  // The first pattern that matches in a layer wins; without any, the whole attention shares the cache.
  const KV = [/(^|[._])(k_proj|v_proj|key|value|wk|wv|to_k|to_v)\.weight$/, /(qkv|c_attn|query_key_value|qkv_proj)\.weight$/];
  for (const [layer, list] of out) out.set(layer, KV.map(x => list.filter(t => x.test(t.role))).find(x => x.length) ?? list);
  return out;
}

/** The sums over all tensors equal what `estimate` counts for the whole model. */
export function tensorCosts(m: Model, s: Shape, l: Load): Map<string, Cost> {
  const out = new Map<string, Cost>(),
    owners = cacheOwners(m),
    mid = l.prompt + l.output / 2,
    hasHead = m.tensors.some(t => roleOf(t, !!s.moe) === 'head');
  for (const t of m.tensors) {
    let r = roleOf(t, !!s.moe);
    // Tied models read the embedding as their output layer, or a stored copy of it.
    if (r === 'embed') {
      if (!s.tied || hasHead) {
        out.set(t.name, { part: 'other', read: 0, readCache: 0, ops: 0, cache: 0 });
        continue;
      }
      r = 'head';
    }
    const c = componentOf(t),
      share = r === 'experts' ? touched(s, l.users) : 1,
      active = r === 'experts' ? s.moe!.used / s.moe!.total : 1;
    const cost: Cost = {
      part: r === 'experts' ? 'experts' : r === 'head' ? 'head' : c === 'attention' ? 'attention' : c === 'mlp' ? 'mlp' : 'other',
      read: (l.precision === 'stored' ? t.bytes : (t.params * l.precision) / 8) * share,
      readCache: 0,
      ops: 2 * t.params * active * l.users,
      cache: 0,
    };
    const own = owners.get(t.layer),
      w = s.windows[t.layer];
    if (own?.includes(t) && w) {
      cost.readCache = (l.users * Math.min(w, mid) * s.kvPerLayerToken) / own.length;
      cost.read += cost.readCache;
      cost.cache = (l.users * Math.min(w, l.prompt + l.output) * s.kvPerLayerToken) / own.length;
      cost.ops += (l.users * 4 * Math.min(w, mid) * s.heads * s.headDim) / own.length;
    }
    out.set(t.name, cost);
  }
  return out;
}

/** Bytes read in one step by part, largest first, with the cache as its own part at the end. */
export function readParts(costs: Map<string, Cost>): { id: Part | 'kv'; label: string; bytes: number }[] {
  const sum = new Map<string, number>();
  for (const c of costs.values()) {
    sum.set(c.part, (sum.get(c.part) ?? 0) + c.read - c.readCache);
    sum.set('kv', (sum.get('kv') ?? 0) + c.readCache);
  }
  const all = PARTS.map(p => ({ ...p, bytes: sum.get(p.id) ?? 0 })).filter(p => p.bytes > 0);
  return [...all.filter(p => p.id !== 'kv').sort((a, b) => b.bytes - a.bytes), ...all.filter(p => p.id === 'kv')];
}

/** The smallest number of users for which something holds, or null when it never does. */
function firstUsers(test: (users: number) => boolean): number | null {
  let hi = 1;
  while (!test(hi)) {
    hi *= 2;
    if (hi > 2 ** 20) return null;
  }
  let lo = hi / 2;
  while (hi - lo > 1) {
    const mid = Math.floor((lo + hi) / 2);
    if (test(mid)) hi = mid;
    else lo = mid;
  }
  return hi;
}

const cacheRead = (s: Shape, l: Load) => l.users * cacheBytes(s, l.prompt + l.output / 2);
const share = (x: number) => (x < 0.01 ? 'under 1%' : `${Math.round(x * 100)}%`);

/** At most three sentences on what decides the speed under this load. */
export function insights(s: Shape, hw: Setup, l: Load): string[] {
  const e = estimate(s, hw, l),
    out: string[] = [],
    kv = cacheRead(s, l),
    at = (users: number) => estimate(s, hw, { ...l, users });
  if (s.moe)
    out.push(
      `MoE routes each token to ${s.moe.used} of ${s.moe.total} experts, so a single request reads ${bytes(at(1).bytesPerStep)} per token from ${bytes(e.weights)} of weights.${l.users > 1 ? ` At concurrency ${l.users}, ${touched(s, l.users) > 0.99 ? 'nearly all' : share(touched(s, l.users))} of the experts are active in each step.` : ''}`,
    );
  if (e.limit === 'compute')
    out.push(`Decode is compute-bound here: memory traffic takes ${share(e.stepMemory / e.stepCompute!)} of the compute time.`);
  const cross = firstUsers(users => {
    const k = cacheRead(s, { ...l, users });
    return k > at(users).bytesPerStep - k;
  });
  if (kv > e.bytesPerStep / 2)
    out.push(
      `KV cache is ${share(kv / e.bytesPerStep)} of memory traffic, more than all weights. Weight quantization can remove at most ${share(1 - kv / e.bytesPerStep)}; shorter context or fewer KV heads can remove more.`,
    );
  else if (cross && cross <= e.maxUsers)
    out.push(
      `Above concurrency ${cross - 1}, KV cache traffic exceeds weight traffic. It is now ${share(kv / e.bytesPerStep)} of the total.`,
    );
  else
    out.push(
      `Weights are ${share(1 - kv / e.bytesPerStep)} of memory traffic, so weight quantization shortens each decode step${e.limit === 'compute' ? ' only once decode is memory-bound' : ''}.`,
    );
  if (e.limit !== 'compute' && e.stepCompute !== null) {
    const busy = firstUsers(users => at(users).limit === 'compute');
    if (busy && busy <= e.maxUsers) out.push(`Decode becomes compute-bound from concurrency ${busy}.`);
  }
  return out.slice(0, 3);
}

export const cachePerToken = (s: Shape): number => s.layers * s.kvPerLayerToken;
export const attentionKind = (s: Shape): string =>
  s.kvHeads === 1 && s.heads > 1 ? 'Multi-query' : s.kvHeads < s.heads ? 'Grouped-query' : 'Multi-head';

const times = (r: number) => `${Number(r.toPrecision(r < 10 ? 2 : 3))}×`;
/** What sets two designs apart, in sentences. `a` and `b` are the names to use. */
export function contrast(a: Shape, b: Shape, na: string, nb: string, hw: Setup | null, l: Load): string[] {
  const out: string[] = [],
    ka = cachePerToken(a),
    kb = cachePerToken(b);
  if (Math.max(ka / kb, kb / ka) >= 1.1) {
    const [few, many, name, other] = ka < kb ? [a, b, na, nb] : [b, a, nb, na],
      why: string[] = [];
    if (few.kvHeads < many.kvHeads) why.push(`${plural(few.kvHeads, 'KV head')} instead of ${many.kvHeads}`);
    if (few.headDim < many.headDim) why.push(`head dim ${few.headDim} instead of ${many.headDim}`);
    if (few.layers < many.layers) why.push(`${few.layers} layers instead of ${many.layers}`);
    out.push(
      `${name} needs ${times(Math.max(ka, kb) / Math.min(ka, kb))} less KV cache per token than ${other}: ${why.join(', ').replace(/, ([^,]*)$/, ' and $1')}. The same memory holds that many more tokens.`,
    );
  } else out.push(`Both need about the same KV cache per token, ${bytes(ka)}.`);
  for (const [s, n, o, on] of [
    [a, na, b, nb],
    [b, nb, a, na],
  ] as const)
    if (s.moe && !o.moe)
      out.push(
        `${n} is an MoE with ${count(s.experts + s.dense)} total and ${count(s.dense + (s.experts * s.moe.used) / s.moe.total)} active parameters per token in its layers. ${on} is dense.`,
      );
  if (hw) {
    const ea = estimate(a, hw, l),
      eb = estimate(b, hw, l),
      r = ea.perUser / eb.perUser;
    const none = [
      [ea, na],
      [eb, nb],
    ]
      .filter(x => !(x[0] as typeof ea).fits)
      .map(x => x[1]);
    out.push(
      none.length
        ? `${none.join(' and ')} ${none.length > 1 ? 'do' : 'does'} not fit in GPU memory at concurrency ${l.users} and this sequence length.`
        : Math.max(r, 1 / r) < 1.05
          ? `At concurrency ${l.users}, both have about the same throughput bound.`
          : `At concurrency ${l.users}, the throughput bound of ${r > 1 ? na : nb} is ${times(Math.max(r, 1 / r))} that of ${r > 1 ? nb : na}.`,
    );
  }
  return out;
}

/** Numbers of two models side by side. `better` says which direction is cheaper, when one is. */
export interface Fact {
  label: string;
  get: (s: Shape) => number | null;
  format: (v: number) => string;
  note?: string;
}
export function costFacts(hw: Setup | null, l: Load): Fact[] {
  const e = (f: (x: ReturnType<typeof estimate>) => number | null) => (s: Shape) => (hw ? f(estimate(s, hw, l)) : null),
    any = { bandwidth: 1, flops: 1, memory: 1, usable: 1 };
  return [
    { label: 'Weight memory', get: s => weightBytes(s, l.precision), format: bytes },
    { label: 'KV cache per token', get: cachePerToken, format: bytes },
    {
      label: 'KV cache per request',
      get: s => cacheBytes(s, l.prompt + l.output),
      format: bytes,
      note: `${count(l.prompt + l.output)} tokens`,
    },
    { label: 'Memory traffic per decode step', get: s => estimate(s, any, l).bytesPerStep, format: bytes, note: `concurrency ${l.users}` },
    {
      label: 'FLOPs per decode step',
      get: s => estimate(s, any, l).stepCompute,
      format: v => `${count(Math.round(v))} FLOP`,
      note: `concurrency ${l.users}`,
    },
    { label: 'Max. concurrency', get: e(x => x.maxUsers), format: count },
    {
      label: 'Throughput per request, upper bound',
      get: e(x => (x.fits ? x.perUser : null)),
      format: v => `${v >= 100 ? Math.round(v).toLocaleString('en-US') : v.toFixed(1)} tok/s`,
      note: 'TTFT included',
    },
  ];
}
