/**
 * Upper limits for LLM inference speed. A decode step must read every active weight and the whole
 * key-value cache from memory once, and do a known amount of arithmetic. Whichever takes longer sets
 * the best possible time. Real engines are always slower than this.
 */
import type { Model, Tensor } from './model.ts';
import { componentOf } from './structure.ts';

export interface Shape {
  name: string;
  layers: number;
  hidden: number;
  heads: number;
  headDim: number;
  vocab: number;
  maxContext: number | null;
  /** Bytes of key-value cache for one token in one layer at 16 bits. */
  kvPerLayerToken: number;
  kvHeads: number;
  /** Attention window of each layer; Infinity for full attention. */
  windows: number[];
  /** Parameters outside experts that every token uses, without the output layer. */
  dense: number;
  head: number;
  experts: number;
  moe: { total: number; used: number } | null;
  /** Bytes per parameter as stored, for each part. */
  stored: { dense: number; head: number; experts: number };
  /** Embedding parameters and bytes held in memory but not read in full. */
  resident: { params: number; bytes: number };
  tied: boolean;
}

export type Role = 'dense' | 'head' | 'experts' | 'embed';
/** How a tensor takes part in a decode step. The parts of a tied model still have to be merged, see modelShape. */
export function roleOf(t: Tensor, moe: boolean): Role {
  if (t.layer < 0 && /lm_head|^output\./.test(t.name)) return 'head';
  if (t.layer < 0 && componentOf(t) === 'embedding') return 'embed';
  return moe && /expert/.test(t.name) && !/shared/.test(t.name) ? 'experts' : 'dense';
}

/** A sentence with the reason when there can be no estimate for this model. */
export function modelShape(m: Model): Shape | string {
  const c = m.config?.text_config ?? m.config;
  if (!c) return 'There is no config.json next to the weights.';
  const layers = c.num_hidden_layers ?? c.n_layer,
    heads = c.num_attention_heads ?? c.n_head,
    hidden = c.hidden_size ?? c.n_embd;
  if (!layers || !heads || !hidden) return 'config.json does not define the number of layers, attention heads and hidden size.';
  if (/bert|vit|clip|t5|whisper/i.test(c.model_type ?? '')) return 'This is not a decoder-only language model.';
  if (c.kv_lora_rank) return 'Multi-head latent attention (MLA) is not supported yet.';
  if (m.issues.some(x => /^(Missing shard|Found \d+ of)/.test(x))) return 'Some shards of this model are missing, so its size is unknown.';
  const headDim = c.head_dim ?? hidden / heads,
    kvHeads = c.num_key_value_heads ?? heads;
  const E = c.num_local_experts ?? c.num_experts ?? c.n_routed_experts,
    k = c.num_experts_per_tok ?? c.experts_per_token;
  const sum = { dense: [0, 0], head: [0, 0], experts: [0, 0], embed: [0, 0] };
  for (const t of m.tensors) {
    if (t.params === null) return `The number of weights in ${t.name} is unknown, because the way they are packed is not supported.`;
    const part = roleOf(t, !!(E && k));
    sum[part][0] += t.params;
    sum[part][1] += t.bytes;
  }
  // Tied models reuse the embedding as the output layer, so it is read on every step. A stored copy is not loaded twice.
  const tied: boolean = c.tie_word_embeddings ?? m.config?.tie_word_embeddings ?? sum.head[0] === 0;
  if (tied) {
    if (!sum.head[0]) sum.head = sum.embed;
    sum.embed = [0, 0];
  }
  const per = ([p, b]: number[]) => (p ? b / p : 0);
  const slide = typeof c.sliding_window === 'number' && c.use_sliding_window !== false ? (c.sliding_window as number) : Infinity;
  return {
    name: m.name,
    layers,
    hidden,
    heads,
    headDim,
    vocab: c.vocab_size ?? 32000,
    maxContext: c.max_position_embeddings ?? null,
    kvPerLayerToken: 2 * kvHeads * headDim * 2,
    kvHeads,
    tied,
    windows: Array.from({ length: layers }, (_, i) =>
      Array.isArray(c.layer_types) ? (/sliding/.test(c.layer_types[i]) ? slide : Infinity) : slide,
    ),
    dense: sum.dense[0],
    head: sum.head[0],
    experts: sum.experts[0],
    moe: E && k && sum.experts[0] ? { total: E, used: k } : null,
    stored: { dense: per(sum.dense), head: per(sum.head), experts: per(sum.experts) },
    resident: { params: sum.embed[0], bytes: sum.embed[1] },
  };
}

/**
 * Parameters an engine keeps in memory. An output layer stored as a copy of a tied embedding is loaded once. Null when
 * the packing of some weights is unknown.
 */
export function loadedParams(m: Model): number | null {
  const s = modelShape(m);
  return typeof s === 'string' ? m.params : s.dense + s.head + s.experts + s.resident.params;
}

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

export interface Estimate {
  weights: number;
  cachePerUser: number;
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
  bytesPerStep: number;
  /** The part of `bytesPerStep` that is cache. */
  cachePerStep: number;
  opsPerStep: number;
  /** Processing one prompt: the operations, and the weights they are done with, which are read once. */
  prefillOps: number;
  prefillBytes: number;
}

export function estimate(s: Shape, hw: Setup, l: Load): Estimate {
  const weights = weightBytes(s, l.precision),
    length = l.prompt + l.output,
    cachePerUser = cacheBytes(s, length),
    room = hw.memory * hw.usable - weights;
  const maxUsers = Math.max(0, Math.floor(room / cachePerUser));
  const allLayers = (f: (window: number) => number) => s.windows.reduce((a, w) => a + f(w), 0),
    opsPerAttended = 4 * s.heads * s.headDim;
  const attended = allLayers(w => attendedPerStep(w, l)),
    cachePerStep = l.users * attended * s.kvPerLayerToken,
    bytesPerStep = readBytes(s, l.precision, l.users) + cachePerStep,
    opsPerStep = l.users * (2 * (activePerToken(s) + s.head) + attended * opsPerAttended);
  const stepMemory = bytesPerStep / hw.bandwidth,
    stepCompute = hw.flops ? opsPerStep / hw.flops : null;
  const step = Math.max(stepMemory, stepCompute ?? 0);
  // Only the last token of the prompt needs the output layer.
  const prefillOps = 2 * (l.prompt * activePerToken(s) + s.head) + allLayers(w => attendedBy(l.prompt, w)) * opsPerAttended,
    prefillBytes = readBytes(s, l.precision, l.prompt);
  const prefillMemory = prefillBytes / hw.bandwidth,
    prefill = hw.flops ? Math.max(prefillOps / hw.flops, prefillMemory) : null;
  // The pass over a prompt also yields the first token. While one request is served, every user's prompt has to be
  // processed once, and the further tokens of all of them take one step each.
  const latency = l.users * (prefill ?? prefillMemory) + (l.output - 1) * step;
  return {
    weights,
    cachePerUser,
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
    bytesPerStep,
    cachePerStep,
    opsPerStep,
    prefillOps,
    prefillBytes,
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
