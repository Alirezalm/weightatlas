/** What each tensor costs while a model generates text, and what that means in plain sentences. */
import { bytes, count, plural, times } from './format.ts';
import type { Cache } from './arch.ts';
import type { Model } from './model.ts';
import { splitName } from './packed.ts';
import {
  cacheBytes,
  cachedTokens,
  computeLimit,
  entryBytes,
  estimate,
  fewestExperts,
  kept,
  multiplies,
  readPerStep,
  weightBytes,
  work,
  type Load,
  type Setup,
  type Shape,
} from './perf.ts';

export type Part = 'attention' | 'mlp' | 'experts' | 'head' | 'other';
export const PARTS: { id: Part | 'kv'; label: string }[] = [
  { id: 'attention', label: 'attention' },
  { id: 'mlp', label: 'MLP' },
  { id: 'experts', label: 'MoE experts' },
  { id: 'head', label: 'lm_head' },
  { id: 'other', label: 'norms' },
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

/**
 * The sums over all tensors equal what `estimate` counts for the whole model. A step reads only some of the experts, and which
 * ones is unknown, so each of them gets an equal share.
 */
export function tensorCosts(m: Model, s: Shape, l: Load): Map<string, Cost> {
  const out = new Map<string, Cost>();
  for (const t of m.tensors) {
    const role = s.roles.get(t.name)!;
    if (role === 'idle' || role === 'table' || role === 'draft' || role === 'unused') {
      out.set(t.name, { part: 'other', read: 0, readCache: 0, ops: 0, cache: 0 });
      continue;
    }
    const params = t.params!, // There is no shape without it.
      share = role === 'experts' ? fewestExperts(s) : 1;
    const cost: Cost = {
      part: role === 'cache' ? 'attention' : role === 'norm' ? 'other' : role,
      read: (l.precision === 'stored' ? t.bytes : (params * l.precision) / 8) * share,
      readCache: 0,
      ops: multiplies(t, role) ? 2 * params * share * l.users : 0,
      cache: 0,
    };
    // A cache belongs to the matrices that make it, such as the ones for keys and values.
    const made = role === 'cache' ? s.caches[t.layer].filter(c => c.from.includes(splitName(t.role)[0])) : [];
    for (const c of made) {
      const part = l.users / c.from.length,
        entries = readPerStep(c, l) * part,
        size = entryBytes(s, c, l.cache);
      cost.readCache += entries * size;
      cost.cache += kept(c, cachedTokens(l)) * part * size;
      cost.ops += entries * c.ops;
    }
    cost.read += cost.readCache;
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

const share = (x: number) => (x < 0.01 ? 'under 1%' : `${Math.round(x * 100)}%`);
/** Layers with linear attention. Their cache does not grow with the tokens. */
export const linearLayers = (s: Shape): number => s.caches.filter(layer => layer.some(c => c.kind === 'state')).length;

/** At most three sentences on what decides the speed under this load. */
export function insights(s: Shape, hw: Setup, l: Load): string[] {
  const e = estimate(s, hw, l),
    out: string[] = [],
    kv = e.cachePerStep,
    how = e.for16Bit ? ' with 16-bit arithmetic' : '',
    at = (users: number) => estimate(s, hw, { ...l, users });
  if (s.moe)
    out.push(
      l.users > 1
        ? `MoE routes each token to ${s.moe.used} of ${s.moe.total} experts. A step reads ${bytes(e.weightsPerPass)} of weights if all requests need the same ones, as shown here, and up to ${bytes(e.mostPerPass)} if not.`
        : `MoE routes each token to ${s.moe.used} of ${s.moe.total} experts, so a step for one request reads only ${bytes(e.weightsPerPass)} of ${bytes(e.weights)} of weights.`,
    );
  if (e.limit === 'compute')
    out.push(`Decode${how} is compute-bound here: memory traffic takes ${share(e.stepMemory / e.stepCompute!)} of the compute time.`);
  const cross = firstUsers(users => at(users).cachePerStep > at(users).bytesPerStep / 2),
    // A state has the same size for any context.
    remedy = linearLayers(s) ? '' : `; ${s.kvHeads === null ? 'a shorter context' : 'shorter context or fewer KV heads'} can remove more`;
  if (kv > e.bytesPerStep / 2)
    out.push(
      `KV cache is ${share(kv / e.bytesPerStep)} of memory traffic, more than all weights. Weight quantization can remove at most ${share(1 - kv / e.bytesPerStep)}${remedy}.`,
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
    if (busy && busy <= e.maxUsers) out.push(`Decode becomes compute-bound from concurrency ${busy}${how}.`);
  }
  return out.slice(0, 3);
}

/** Without a limit for compute, a throughput bound counts less than others do, so a ratio of the two means nothing. */
const comparable = (hw: Setup, l: Load) => (a: Shape, b: Shape) => !computeLimit(a, hw, l) === !computeLimit(b, hw, l);

/** What sets two designs apart, in sentences. `a` and `b` are the names to use. */
export function contrast(a: Shape, b: Shape, na: string, nb: string, hw: Setup | null, l: Load): string[] {
  const out: string[] = [],
    tokens = l.prompt + l.output,
    length = `${tokens.toLocaleString('en-US')} tokens`,
    end = cachedTokens(l),
    cache = (s: Shape) => cacheBytes(s, end, l.cache),
    ka = cache(a),
    kb = cache(b);
  if (Math.max(ka / kb, kb / ka) >= 1.1) {
    const [few, many, name, other] = ka < kb ? [a, b, na, nb] : [b, a, nb, na],
      why: string[] = [],
      round = (x: number) => Number(x.toPrecision(3)),
      sum = (s: Shape, f: (c: Cache) => number) => s.caches.flat().reduce((n, c) => n + f(c), 0),
      numbers = (s: Shape) => sum(s, c => kept(c, end) * c.numbers),
      // With the scales, and on average if the model has several caches.
      [fewBits, manyBits] = [few, many].map(s => round((8 * cache(s)) / numbers(s))),
      /** Tokens that a layer keeps, on average. */
      perLayer = (s: Shape) => sum(s, c => kept(c, end)) / s.layers,
      windows = few.windows.filter(w => w < tokens),
      linear = linearLayers(few),
      heads = few.kvHeads !== null && many.kvHeads !== null && !linear && !linearLayers(many) ? [few.kvHeads, many.kvHeads] : null;
    if (heads) {
      if (heads[0] < heads[1]) why.push(`${plural(heads[0], 'KV head')} instead of ${heads[1]}`);
      if (few.headDim < many.headDim) why.push(`head dim ${few.headDim} instead of ${many.headDim}`);
    } else {
      const [x, y] = [few, many].map(s => numbers(s) / end / s.layers).map(x => (x < 100 ? round(x) : Math.round(x)));
      // A state does not belong to single tokens.
      const average = linear || linearLayers(many) ? ' on average' : '';
      if (x < y) why.push(`${x.toLocaleString('en-US')} numbers per token and layer${average} instead of ${y.toLocaleString('en-US')}`);
    }
    if (linear && !linearLayers(many)) why.push(`linear attention in ${plural(linear, 'layer')}`);
    if (few.layers < many.layers) why.push(`${few.layers} layers instead of ${many.layers}`);
    if (fewBits < manyBits) why.push(`${fewBits} bits instead of ${manyBits}`);
    if (heads && perLayer(few) < perLayer(many))
      why.push(`a window of ${windows[0].toLocaleString('en-US')} tokens in ${plural(windows.length, 'layer')}`);
    const last = why.pop();
    out.push(
      `${name} needs ${times(Math.max(ka, kb) / Math.min(ka, kb))} less KV cache than ${other} for ${length}: ${why.length ? `${why.join(', ')} and ` : ''}${last}. The same memory holds that many more requests of this length.`,
    );
  } else if (ka === kb) out.push(`Both need the same KV cache for ${length}, ${bytes(ka)}.`);
  else out.push(`Both need about the same KV cache for ${length}, ${bytes(ka)} and ${bytes(kb)}.`);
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
        : !comparable(hw, l)(a, b)
          ? `The throughput bounds cannot be compared. Engines compute ${computeLimit(a, hw, l) ? nb : na} with fewer than 16 bits, and the benchmark measures only 16.`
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
  /** Whether a ratio of the two numbers means anything. It does when this is missing. */
  comparable?: (a: Shape, b: Shape) => boolean;
}
export function costFacts(hw: Setup | null, l: Load): Fact[] {
  const tokens = l.prompt + l.output,
    cache = (s: Shape) => cacheBytes(s, cachedTokens(l), l.cache);
  return [
    { label: 'Weight memory', get: s => weightBytes(s, l.precision), format: bytes },
    // With a sliding window, further tokens need less than the first ones.
    { label: 'KV cache per token', get: s => cache(s) / cachedTokens(l), format: bytes, note: `average over ${count(tokens)} tokens` },
    { label: 'KV cache per request', get: cache, format: bytes, note: `${count(tokens)} tokens` },
    { label: 'Memory traffic per decode step', get: s => work(s, l).bytesPerStep, format: bytes, note: `concurrency ${l.users}` },
    {
      label: 'FLOPs per decode step',
      get: s => {
        const w = work(s, l);
        return w.opsPerStep + w.otherOps.step;
      },
      format: v => `${count(Math.round(v))} FLOP`,
      note: `concurrency ${l.users}`,
    },
    ...(hw ? speedFacts(hw, l) : []),
  ];
}
const speedFacts = (hw: Setup, l: Load): Fact[] => [
  { label: 'Max. concurrency, upper bound', get: s => estimate(s, hw, l).maxUsers, format: count },
  {
    label: 'Throughput per request, upper bound',
    get: s => {
      const e = estimate(s, hw, l);
      return e.fits ? e.perUser : null;
    },
    format: v => `${v >= 100 ? Math.round(v).toLocaleString('en-US') : v.toFixed(1)} tok/s`,
    note: 'TTFT included',
    comparable: comparable(hw, l),
  },
];
