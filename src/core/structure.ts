/** What a tensor is for, where it sits in the data flow, and how the repeated stack is laid out. */
import { isWeights } from './metrics.ts';
import { cells, sizeOf, type Model, type Tensor } from './model.ts';
import type { Stats } from './scan.ts';

export type Component = 'embedding' | 'attention' | 'mlp' | 'norm' | 'other';
export const COMPONENTS: { id: Component; label: string }[] = [
  { id: 'attention', label: 'Attention' },
  { id: 'mlp', label: 'MLP' },
  { id: 'embedding', label: 'Embedding and lm_head' },
  { id: 'norm', label: 'Norm' },
  { id: 'other', label: 'Other' },
];

export function componentOf(t: Pick<Tensor, 'name' | 'role' | 'layer'>): Component {
  const n = (t.layer < 0 ? t.name : t.role).toLowerCase();
  if (/norm|(^|[._])ln(_|\.|\d|$)/.test(n)) return 'norm';
  if (t.layer < 0 && /embed|wte|wpe|lm_head|patch|^output\.|tok_/.test(n)) return 'embedding';
  if (/att|[qkvo]_proj|query|key|value|qkv/.test(n)) return 'attention';
  if (/mlp|ffn|feed_forward|expert|moe|(^|\.)fc\d?|intermediate|output\.dense|(gate|up|down)_proj/.test(n)) return 'mlp';
  if (/embed/.test(n)) return 'embedding';
  return 'other';
}

/** Rank of a role inside one block, following the order in which data passes through it. */
export function flowRank(role: string): number {
  const r = role.toLowerCase(),
    c = componentOf({ name: r, role: r, layer: 0 });
  const tail = r.endsWith('.bias') ? 0.5 : 0;
  const first = (list: [RegExp, number][], other: number) => (list.find(([x]) => x.test(r))?.[1] ?? other) + tail;
  if (/att/.test(r) && !/(input|pre|post|before|after)[a-z_]*att[a-z_]*norm|^att[a-z]*_norm|layer_?norm/.test(r)) {
    return first(
      [
        [/q_norm|query_norm/, 12],
        [/k_norm|key_norm/, 14],
        [/q_proj|query|qkv|c_attn|\bwq/, 11],
        [/k_proj|key|\bwk/, 13],
        [/v_proj|value|\bwv/, 15],
        [/o_proj|out|c_proj|dense|\bwo/, 18],
      ],
      16,
    );
  }
  if (c === 'norm')
    return first(
      [
        [/^attention\.output/, 20],
        [/input|ln_1|before_att|pre_att|^att[a-z]*_norm|self_attn_layer_?norm/, 0],
        [/post_feed|post_ffn|post_mlp|output\.layer|final/, 40],
        [/post_att|ln_2|ffn_norm|pre_feed|pre_mlp/, 20],
      ],
      20,
    );
  if (c === 'attention')
    return first(
      [
        [/q_proj/, 11],
        [/k_proj/, 13],
        [/v_proj/, 15],
      ],
      18,
    );
  if (c === 'mlp')
    return first(
      [
        [/router|gate\.weight|shared_expert_gate/, 30],
        [/down_proj|w2|c_proj|fc2|output\.dense|wo\b/, 34],
        [/gate_proj|w1|c_fc|fc1|intermediate/, 31],
        [/up_proj|w3|wi\b/, 32],
      ],
      33,
    );
  return 50 + tail;
}

export interface Row {
  role: string;
  component: Component /** Tensors by layer; several when the block repeats a part, such as experts. */;
  cells: Tensor[][];
  size: number;
  flat: boolean;
}
export interface Stack {
  name: string;
  layers: number;
  rows: Row[];
  size: number;
}
export interface Structure {
  stacks: Stack[];
  before: Tensor[];
  after: Tensor[];
  hidden: number;
}

/** Width of the residual stream: from config.json, or the most common matrix side. */
export function hiddenSize(m: Model): number {
  const c = m.config?.text_config ?? m.config,
    stated = c?.hidden_size ?? c?.n_embd ?? c?.d_model ?? c?.dim;
  if (typeof stated === 'number') return stated;
  const seen = new Map<number, number>();
  for (const t of m.tensors) if (t.rows > 1 && t.cols > 1) for (const d of new Set([t.rows, t.cols])) seen.set(d, (seen.get(d) ?? 0) + 1);
  return [...seen].sort((a, b) => b[1] - a[1])[0]?.[0] ?? 0;
}

/** True when drawing the transpose puts the residual stream on the vertical axis. */
export function transposed(t: Tensor, hidden: number): boolean {
  if (t.rows === 1) return true; // a vector stands upright, like the stream it scales
  if (t.cols !== hidden) return false;
  if (t.rows !== hidden) return true;
  // Square: outputs of a linear layer are rows, except in GPT-2 style Conv1D.
  return /c_proj/.test(t.role) || !/o_proj|out|dense|down_proj|wo\b/.test(t.role);
}

export function structure(m: Model): Structure {
  const stacks = new Map<string, Map<string, Row>>(),
    loose: Tensor[] = [];
  for (const t of m.tensors) {
    if (t.layer < 0) {
      if (cells(t)) loose.push(t);
      continue;
    }
    if (!stacks.has(t.stack)) stacks.set(t.stack, new Map());
    const rows = stacks.get(t.stack)!;
    if (!rows.has(t.role)) rows.set(t.role, { role: t.role, component: componentOf(t), cells: [], size: 0, flat: true });
    const row = rows.get(t.role)!;
    (row.cells[t.layer] ??= []).push(t);
    row.size += sizeOf(t);
    if (t.rows > 1 && t.cols > 1) row.flat = false;
  }
  const out: Stack[] = [...stacks]
    .map(([name, rows]) => {
      const r = [...rows.values()].sort(
        (a, b) => flowRank(a.role) - flowRank(b.role) || a.role.localeCompare(b.role, 'en', { numeric: true }),
      );
      return { name, rows: r, layers: Math.max(...r.map(x => x.cells.length)), size: r.reduce((s, x) => s + x.size, 0) };
    })
    .sort((a, b) => b.size - a.size);
  const input = (t: Tensor) => /embed|wte|wpe|patch|tok_|stem|conv_?(in|1)\b|cls_token|pos_/.test(t.name.toLowerCase());
  const largest = (a: Tensor, b: Tensor) => sizeOf(b) - sizeOf(a);
  return {
    stacks: out,
    before: loose.filter(input).sort(largest),
    after: loose.filter(t => !input(t)).sort(largest),
    hidden: hiddenSize(m),
  };
}

/** Quantiles of |x| over the non-zero values, read from exponent counts and interpolated within each factor of two. */
export function magnitudeQuantiles(list: Stats[], qs: number[]): number[] | null {
  const e = new Float64Array(256);
  for (const s of list) for (let i = 0; i < 256; i++) e[i] += s.exponents[i];
  const total = e.reduce((a, b) => a + b, 0);
  if (!total) return null;
  const max = Math.max(...list.map(s => s.absMax));
  return qs.map(q => {
    let left = q * total;
    for (let i = 0; i < 256; i++) {
      if (e[i] && left <= e[i]) return Math.min(max, 2 ** (i - 127 + left / e[i]));
      left -= e[i];
    }
    return max;
  });
}

/** Mean of a value for each layer over weight matrices, weighted by their size. */
export function byLayer(m: Model, value: (t: Tensor) => number, log: boolean): number[] {
  const sum: number[] = [],
    weight: number[] = [],
    main = new Map<string, number>();
  for (const t of m.tensors) if (t.layer >= 0) main.set(t.stack, (main.get(t.stack) ?? 0) + sizeOf(t));
  const stack = [...main].sort((a, b) => b[1] - a[1])[0]?.[0];
  for (const t of m.tensors) {
    if (t.stack !== stack || t.layer < 0 || !isWeights(t)) continue;
    let v = value(t);
    if (!Number.isFinite(v) || (log && !(v > 0))) continue;
    if (log) v = Math.log(v);
    sum[t.layer] = (sum[t.layer] ?? 0) + v * cells(t);
    weight[t.layer] = (weight[t.layer] ?? 0) + cells(t);
  }
  return Array.from({ length: sum.length }, (_, i) => (weight[i] ? sum[i] / weight[i] : NaN));
}

/** Bytes per token of context for a standard key-value cache at 16 bits. */
export function cachePerToken(config: Record<string, any> | null): number | null {
  const c = config?.text_config ?? config,
    layers = c?.num_hidden_layers ?? c?.n_layer,
    heads = c?.num_attention_heads ?? c?.n_head,
    hidden = c?.hidden_size ?? c?.n_embd;
  if (!layers || !heads || !hidden || c.kv_lora_rank || c.is_decoder === false || /bert|vit|clip|t5/i.test(c.model_type ?? '')) return null;
  return 2 * layers * (c.num_key_value_heads ?? heads) * (c.head_dim ?? hidden / heads) * 2;
}
