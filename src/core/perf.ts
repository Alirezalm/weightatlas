/**
 * Limits for the speed of LLM inference that no engine can beat. A decode step must read every active weight and the whole
 * key-value cache from memory once, and do a known amount of arithmetic. Whichever takes longer sets the best possible
 * time. What this takes for granted: the matrices are much larger than the caches of the GPU, each pass over the model
 * yields at most one token for a request (no speculative decoding), prompts are not in the cache already, and engines
 * calculate with 16 bits.
 */
import { architecture, type Architecture, type Role } from './arch.ts';
import type { Model, Tensor } from './model.ts';
import { quantizedMath, splitName } from './packed.ts';

export interface Shape extends Architecture {
  name: string;
  /** Numbers in the key-value cache for one token in one layer, and the bits for each if the engine follows the checkpoint. */
  kvPerToken: number;
  kvBits: number;
  /** Values between the matrices of a feed-forward layer. Null if the layers differ or have experts. */
  intermediate: number | null;
  /** Parameters outside experts that every token uses, without the output layer. */
  dense: number;
  head: number;
  experts: number;
  /** The part of them that multiplies. Norms and biases are not in it. */
  matrices: { dense: number; head: number; experts: number };
  /** The checkpoint also quantizes what the matrices are multiplied with, so engines calculate with fewer than 16 bits. */
  quantizedMath: boolean;
  /** Bytes per parameter as stored, for each part. */
  stored: { dense: number; head: number; experts: number };
  /** Parameters and bytes held in memory but not read in full, such as an embedding table. */
  resident: { params: number; bytes: number };
  /** Parameters in the files that are not loaded: a second copy of the embedding, and layers for speculative decoding. */
  spare: { copy: number; draft: number };
}

/** Whether tokens are multiplied with this tensor as a matrix. The time for everything else is small, but not known. */
export const multiplies = (t: Tensor, role: Role): boolean => role !== 'norm' && t.shape.length > 1 && splitName(t.name)[1] !== 'bias';

/** Bits for each number in the key-value cache that the checkpoint asks for, or a sentence with the reason why that is unknown. */
function cacheScheme(m: Model): number | string {
  const q = m.config?.quantization_config,
    named = q?.kv_cache_quant_algo ?? q?.quantization?.kv_cache_quant_algo,
    bits = q?.kv_cache_scheme?.num_bits ?? (named ? { FP8: 8, INT8: 8, NVFP4: 4 }[named as string] : undefined),
    scale = m.tensors.find(t => /\.[kv]_scale$/.test(t.name));
  if (Number.isInteger(bits) && bits > 0) return bits;
  if (bits !== undefined || named) return `The config asks for a KV cache of type ${bits ?? named}, which is not supported.`;
  return scale ? `${scale.name} is a scale for the KV cache, but config.json does not state the type of the cache.` : 16;
}

/** A sentence with the reason when there can be no estimate for this model. */
export function modelShape(m: Model): Shape | string {
  const a = architecture(m),
    kvBits = cacheScheme(m);
  if (typeof a === 'string') return a;
  if (typeof kvBits === 'string') return kvBits;
  const sum = { dense: [0, 0, 0], head: [0, 0, 0], experts: [0, 0, 0], idle: [0, 0, 0], draft: [0, 0, 0], unused: [0, 0, 0] },
    widths = new Set<number>();
  for (const t of m.tensors) {
    const role = a.roles.get(t.name)!,
      part = sum[role in sum ? (role as keyof typeof sum) : 'dense'];
    part[0] += t.params!; // There is no architecture without it.
    part[1] += t.bytes;
    if (!multiplies(t, role)) continue;
    part[2] += t.params!;
    if (role === 'mlp' && t.params) widths.add(t.params / a.hidden);
  }
  const per = ([p, b]: number[]) => (p ? b / p : 0);
  return {
    ...a,
    name: m.name,
    kvPerToken: 2 * a.kvHeads * a.headDim,
    kvBits,
    intermediate: !a.moe && widths.size === 1 ? [...widths][0] : null,
    dense: sum.dense[0],
    head: sum.head[0],
    experts: sum.experts[0],
    matrices: { dense: sum.dense[2], head: sum.head[2], experts: sum.experts[2] },
    quantizedMath: quantizedMath(m),
    stored: { dense: per(sum.dense), head: per(sum.head), experts: per(sum.experts) },
    resident: { params: sum.idle[0], bytes: sum.idle[1] },
    spare: { copy: sum.unused[0], draft: sum.draft[0] },
  };
}

/**
 * Parameters an engine keeps in memory. An output layer stored as a copy of a tied embedding is loaded once. Null when
 * the packing of some weights is unknown.
 */
export const loadedParams = (m: Model, s: Shape | string): number | null =>
  typeof s === 'string' ? m.params : s.dense + s.head + s.experts + s.resident.params;

/** Bits for each number, or as the checkpoint has it. */
export type Precision = 'stored' | 16 | 8 | 4;
export interface Setup {
  /** Bytes per second and operations per second for all GPUs together. The operations are measured with 16-bit numbers. */
  bandwidth: number;
  flops: number | null;
  /** Bytes that weights and cache can use at most. */
  memory: number;
}
export interface Load {
  /** Of the weights, and of the key-value cache. */
  precision: Precision;
  cache: Precision;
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
export const cacheBits = (s: Shape, p: Precision): number => (p === 'stored' ? s.kvBits : p);
/** Bytes of cache for one token in one layer. */
export const kvBytes = (s: Shape, p: Precision): number => (s.kvPerToken * cacheBits(s, p)) / 8;
/** Tokens in the cache of a layer after `tokens` tokens. The next token only needs those that share a window with it. */
export const kept = (window: number, tokens: number): number => Math.min(window - 1, tokens);
/** Cache for one sequence after `tokens` tokens. */
export const cacheBytes = (s: Shape, tokens: number, p: Precision): number =>
  s.windows.reduce((a, w) => a + kept(w, tokens), 0) * kvBytes(s, p);
/** Tokens in the cache at the end of a request. The last token of the reply is never processed. */
export const cachedTokens = (l: Load): number => l.prompt + l.output - 1;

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

/** The part of the experts that a pass needs at least, because all requests can be routed to the same ones. */
export const fewestExperts = (s: Shape): number => (s.moe ? s.moe.used / s.moe.total : 1);
/** The part that a pass needs at most, when no two tokens share an expert. */
export const mostExperts = (s: Shape, tokens: number): number => Math.min(1, fewestExperts(s) * tokens);
/** Bytes of weights in one pass over the model. The embedding table is only looked up. */
const passBytes = (s: Shape, p: Precision, experts: number) =>
  s.dense * bytesPer(s, 'dense', p) + s.head * bytesPer(s, 'head', p) + s.experts * bytesPer(s, 'experts', p) * experts;

/** What a model needs under a load. This is the same on every machine. */
export interface Work {
  /** Bytes in memory: all weights, and the cache of one request at its full length. */
  weights: number;
  cachePerUser: number;
  /** Bytes of weights that any pass reads. For an MoE model this is the least, and `mostPerPass` the most for one decode step. */
  weightsPerPass: number;
  mostPerPass: number;
  /** One decode step for all requests: bytes read, the part of them that is cache, and operations. */
  bytesPerStep: number;
  cachePerStep: number;
  opsPerStep: number;
  /** Operations for one prompt. */
  prefillOps: number;
}

export function work(s: Shape, l: Load): Work {
  const allLayers = (f: (window: number) => number) => s.windows.reduce((a, w) => a + f(w), 0),
    opsPerAttended = 4 * s.heads * s.headDim,
    opsPerToken = 2 * (s.matrices.dense + s.matrices.experts * fewestExperts(s)),
    attended = allLayers(w => attendedPerStep(w, l)),
    cachePerStep = l.users * attended * kvBytes(s, l.cache),
    weightsPerPass = passBytes(s, l.precision, fewestExperts(s));
  return {
    weights: weightBytes(s, l.precision),
    cachePerUser: cacheBytes(s, cachedTokens(l), l.cache),
    weightsPerPass,
    mostPerPass: passBytes(s, l.precision, mostExperts(s, l.users)),
    bytesPerStep: weightsPerPass + cachePerStep,
    cachePerStep,
    opsPerStep: l.users * (opsPerToken + 2 * s.matrices.head + attended * opsPerAttended),
    // Only the last token of the prompt needs the output layer.
    prefillOps: l.prompt * opsPerToken + 2 * s.matrices.head + allLayers(w => attendedBy(l.prompt, w)) * opsPerAttended,
  };
}

export interface Estimate extends Work {
  /** Bytes left for the cache. */
  room: number;
  /** Requests whose full length fits in memory at most. */
  maxUsers: number;
  fits: boolean;
  /** Seconds. Null when the speed of the arithmetic is unknown. */
  prefill: number | null;
  /** Seconds for one decode step of all requests together. */
  step: number;
  stepMemory: number;
  stepCompute: number | null;
  /** Seconds from sending a request to its last token, on average, when `users` requests are always in flight. */
  latency: number;
  /** Output tokens per second, with the time for the prompts included. */
  perUser: number;
  total: number;
  /** What a decode step waits for, and what all requests together wait for, with their prompts. */
  limit: Limit;
  limitTogether: Limit;
  /** Weights or cache have fewer than 16 bits. Some engines then also calculate with fewer, and can beat a limit for 16 bits. */
  for16Bit: boolean;
}
type Limit = 'memory bandwidth' | 'compute';

/** The benchmark multiplies 16-bit numbers. That is no limit for a checkpoint that engines run with fewer bits. */
export const computeLimit = (s: Shape, hw: Setup, l: Load): number | null =>
  s.quantizedMath && l.precision === 'stored' ? null : hw.flops;

export function estimate(s: Shape, hw: Setup, l: Load): Estimate {
  const w = work(s, l),
    flops = computeLimit(s, hw, l),
    room = hw.memory - w.weights,
    maxUsers = Math.max(0, Math.floor(room / w.cachePerUser)),
    seconds = (bytes: number, ops: number) => Math.max(bytes / hw.bandwidth, flops ? ops / flops : 0),
    limit = (bytes: number, ops: number): Limit => (flops && ops / flops > bytes / hw.bandwidth ? 'compute' : 'memory bandwidth');
  const cache = w.cachePerStep / l.users,
    ops = w.opsPerStep / l.users,
    steps = l.output - 1, // The pass over the prompt also yields the first token.
    // Every request needs all of its passes one after another, even if it is the only one.
    alone = seconds(w.weightsPerPass, w.prefillOps) + steps * seconds(w.weightsPerPass + cache, ops),
    // An engine can put the prompt of one request and the replies of others into the same pass. Memory and compute then
    // work at the same time on different requests, so only the totals count. While one request passes through, the weights
    // are read once for each of its tokens, and on average every user has one request processed.
    all = [l.output * w.weightsPerPass + l.users * steps * cache, l.users * (w.prefillOps + steps * ops)] as const,
    latency = Math.max(alone, seconds(...all)),
    stepMemory = w.bytesPerStep / hw.bandwidth,
    stepCompute = flops && w.opsPerStep / flops;
  return {
    ...w,
    room,
    maxUsers,
    fits: maxUsers >= l.users,
    prefill: flops && seconds(w.weightsPerPass, w.prefillOps),
    step: Math.max(stepMemory, stepCompute ?? 0),
    stepMemory,
    stepCompute,
    latency,
    perUser: l.output / latency,
    total: (l.users * l.output) / latency,
    limit: limit(w.bytesPerStep, w.opsPerStep),
    limitTogether: limit(...all),
    for16Bit: !!flops && ((l.precision !== 'stored' && l.precision < 16) || cacheBits(s, l.cache) < 16),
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
