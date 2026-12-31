/**
 * Upper limits for LLM inference speed. A decode step must read every active weight and the whole
 * key-value cache from memory once, and do a known amount of arithmetic. Whichever takes longer sets
 * the best possible time. Real engines are always slower than this.
 */
import { architecture, type Architecture } from './arch.ts';
import type { Model } from './model.ts';

export interface Shape extends Architecture {
  name: string;
  /** Bytes of key-value cache for one token in one layer at 16 bits. */
  kvPerLayerToken: number;
  /** Parameters outside experts that every token uses, without the output layer. */
  dense: number;
  head: number;
  experts: number;
  /** Bytes per parameter as stored, for each part. */
  stored: { dense: number; head: number; experts: number };
  /** Parameters and bytes held in memory but not read in full, such as an embedding table. */
  resident: { params: number; bytes: number };
}

/** A sentence with the reason when there can be no estimate for this model. */
export function modelShape(m: Model): Shape | string {
  const a = architecture(m);
  if (typeof a === 'string') return a;
  const sum = { dense: [0, 0], head: [0, 0], experts: [0, 0], idle: [0, 0], unused: [0, 0] };
  for (const t of m.tensors) {
    const role = a.roles.get(t.name)!,
      part = sum[role in sum ? (role as keyof typeof sum) : 'dense'];
    part[0] += t.params!; // There is no architecture without it.
    part[1] += t.bytes;
  }
  const per = ([p, b]: number[]) => (p ? b / p : 0);
  return {
    ...a,
    name: m.name,
    kvPerLayerToken: 2 * a.kvHeads * a.headDim * 2,
    dense: sum.dense[0],
    head: sum.head[0],
    experts: sum.experts[0],
    stored: { dense: per(sum.dense), head: per(sum.head), experts: per(sum.experts) },
    resident: { params: sum.idle[0], bytes: sum.idle[1] },
  };
}

/**
 * Parameters an engine keeps in memory. An output layer stored as a copy of a tied embedding is loaded once. Null when
 * the packing of some weights is unknown.
 */
export const loadedParams = (m: Model, s: Shape | string): number | null =>
  typeof s === 'string' ? m.params : s.dense + s.head + s.experts + s.resident.params;

export type Precision = 'stored' | 16 | 8 | 4;
export interface Setup {
  /** Bytes per second and operations per second for all GPUs together. */ bandwidth: number;
  flops: number | null;
  memory: number /** Share of memory the engine may use. */;
  usable: number;
}
export interface Load {
  precision: Precision;
  prompt: number;
  output: number;
  users: number;
}

const bytesPer = (s: Shape, part: 'dense' | 'head' | 'experts', p: Precision) => (p === 'stored' ? s.stored[part] : p / 8);
export function weightBytes(s: Shape, p: Precision): number {
  return (
    s.dense * bytesPer(s, 'dense', p) +
    s.head * bytesPer(s, 'head', p) +
    s.experts * bytesPer(s, 'experts', p) +
    (p === 'stored' ? s.resident.bytes : (s.resident.params * p) / 8)
  );
}
/** Cache for one sequence that is `tokens` long. */
export const cacheBytes = (s: Shape, tokens: number): number => s.windows.reduce((a, w) => a + Math.min(w, tokens), 0) * s.kvPerLayerToken;

/** How many tokens the first `n` tokens attend to together. Each one sees itself and what is still in the window. */
const attendedBy = (n: number, window: number): number =>
  n <= window ? (n * (n + 1)) / 2 : (window * (window + 1)) / 2 + (n - window) * window;
/**
 * Tokens that a layer attends to in one decode step, averaged over the steps of a reply. The window shortens every step
 * on its own, so this can be less than the average length cut to the window.
 */
export function attendedPerStep(window: number, l: Load): number {
  const steps = Math.max(1, l.output - 1); // The pass over the prompt yields the first token.
  return (attendedBy(l.prompt + steps, window) - attendedBy(l.prompt, window)) / steps;
}

/** Expected share of experts that at least one of `n` tokens needs, if routing were even. */
export const touched = (s: Shape, n: number) => (s.moe ? 1 - (1 - s.moe.used / s.moe.total) ** n : 0);
const activePerToken = (s: Shape) => s.dense + (s.moe ? (s.experts * s.moe.used) / s.moe.total : s.experts);
/** Bytes of weights that one pass over `tokens` tokens reads. The embedding table is only looked up. */
const readBytes = (s: Shape, p: Precision, tokens: number) =>
  s.dense * bytesPer(s, 'dense', p) + s.head * bytesPer(s, 'head', p) + s.experts * bytesPer(s, 'experts', p) * touched(s, tokens);

/** What a model needs under a load. This is the same on every machine. */
export interface Work {
  /** Bytes in memory: all weights, and the cache of one request at its full length. */
  weights: number;
  cachePerUser: number;
  /** One decode step for all requests: bytes read, the part of them that is cache, and operations. */
  bytesPerStep: number;
  cachePerStep: number;
  opsPerStep: number;
  /** Processing one prompt: the operations, and the weights they are done with, which are read once. */
  prefillOps: number;
  prefillBytes: number;
}

export function work(s: Shape, l: Load): Work {
  const allLayers = (f: (window: number) => number) => s.windows.reduce((a, w) => a + f(w), 0),
    opsPerAttended = 4 * s.heads * s.headDim,
    attended = allLayers(w => attendedPerStep(w, l)),
    cachePerStep = l.users * attended * s.kvPerLayerToken;
  return {
    weights: weightBytes(s, l.precision),
    cachePerUser: cacheBytes(s, l.prompt + l.output),
    bytesPerStep: readBytes(s, l.precision, l.users) + cachePerStep,
    cachePerStep,
    opsPerStep: l.users * (2 * (activePerToken(s) + s.head) + attended * opsPerAttended),
    // Only the last token of the prompt needs the output layer.
    prefillOps: 2 * (l.prompt * activePerToken(s) + s.head) + allLayers(w => attendedBy(l.prompt, w)) * opsPerAttended,
    prefillBytes: readBytes(s, l.precision, l.prompt),
  };
}

export interface Estimate extends Work {
  room: number /** Sequences whose full length fits in memory. */;
  maxUsers: number;
  fits: boolean;
  /** Seconds. Null when compute speed is unknown. */
  prefill: number | null;
  step: number;
  stepMemory: number;
  stepCompute: number | null;
  /** Seconds from sending a request to its last token, on average, when `users` requests are always in flight. */
  latency: number;
  /** Output tokens per second, with the time for the prompts included. */
  perUser: number;
  total: number;
  limit: 'memory bandwidth' | 'compute';
}

export function estimate(s: Shape, hw: Setup, l: Load): Estimate {
  const w = work(s, l),
    room = hw.memory * hw.usable - w.weights,
    maxUsers = Math.max(0, Math.floor(room / w.cachePerUser));
  const stepMemory = w.bytesPerStep / hw.bandwidth,
    stepCompute = hw.flops ? w.opsPerStep / hw.flops : null,
    step = Math.max(stepMemory, stepCompute ?? 0);
  const prefillMemory = w.prefillBytes / hw.bandwidth,
    prefill = hw.flops ? Math.max(w.prefillOps / hw.flops, prefillMemory) : null;
  // The pass over a prompt also yields the first token. While one request is served, every user's prompt has to be
  // processed once, and the further tokens of all of them take one step each.
  const latency = l.users * (prefill ?? prefillMemory) + (l.output - 1) * step;
  return {
    ...w,
    room,
    maxUsers,
    fits: maxUsers >= l.users,
    prefill,
    step,
    stepMemory,
    stepCompute,
    latency,
    perUser: l.output / latency,
    total: (l.users * l.output) / latency,
    limit: stepCompute !== null && stepCompute > stepMemory ? 'compute' : 'memory bandwidth',
  };
}
/** FLOPS that the roofline allows at an operational intensity in FLOP per byte. */
export const attainable = (hw: Pick<Setup, 'bandwidth' | 'flops'>, intensity: number): number =>
  Math.min(hw.bandwidth * intensity, hw.flops ?? Infinity);
/** 1, 2, 4 ... up to a maximum. */
export function sweep(max: number): number[] {
  const o: number[] = [];
  for (let n = 1; n <= max; n *= 2) o.push(n);
  return o;
}
