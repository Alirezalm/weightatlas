/**
 * One layer of a model as a diagram: the steps that the data passes, in their order. The order follows the models of Hugging
 * Face Transformers 5.27.1. If a layer has any other parts, there is no diagram.
 */
import { architecture, type Architecture } from './arch.ts';
import type { Model, Tensor } from './model.ts';
import { splitName } from './packed.ts';

export interface Step {
  label: string;
  /** Name in the checkpoint, without the number of the layer. Null for a step without weights. */
  module: string | null;
  /** The weights, to look at them. For experts, the first of them. */
  tensor: Tensor | null;
  /** Length of the vectors that go in and come out. For a norm, both are the same. */
  size: [from: number, to: number] | null;
  /** Steps that run side by side have a lane each. The others take all lanes. */
  lanes: [first: number, end: number];
}
/** A part of the layer whose result is added to its input. */
export interface Branch {
  title: string;
  facts: string[];
  before: Step;
  lanes: number;
  rows: Step[][];
  /** What happens to the result before the input is added. */
  after: Step[];
}
export interface LayerDiagram {
  layer: number;
  layers: number;
  /** All layers with the same steps, sizes and attention window. */
  same: number[];
  branches: [attention: Branch, feedForward: Branch];
  /** What comes before the first layer and after the last one. */
  input: Step[];
  output: Step[];
}

const n = (x: number) => x.toLocaleString('en-US'),
  ACTIVATIONS: Record<string, string> = {
    silu: 'SiLU',
    gelu: 'GELU',
    gelu_new: 'GELU (tanh)',
    gelu_pytorch_tanh: 'GELU (tanh)',
  };

type Modules = Map<string, { t: Tensor; count: number }>;
/** For each layer the main tensor of every module, and how many of them there are. */
function modulesByLayer(m: Model, a: Architecture): Modules[] {
  const out: Modules[] = Array.from({ length: a.layers }, () => new Map());
  for (const t of m.tensors) {
    const role = a.roles.get(t.name);
    if (t.layer < 0 || role === 'idle' || role === 'draft' || role === 'unused' || !t.params) continue;
    const [module, part] = splitName(t.role),
      had = out[t.layer].get(module);
    if (part === 'bias') continue;
    if (had) had.count++;
    else out[t.layer].set(module, { t, count: 1 });
  }
  return out;
}

/** The steps of this layer, or a sentence with the reason why they are not known. */
export function layerDiagram(m: Model, layer: number): LayerDiagram | string {
  const a = architecture(m);
  if (typeof a === 'string') return a;
  const all = modulesByLayer(m, a),
    left = new Map(all[layer]),
    has = (name: string) => left.has(name),
    /**
     * Uses up a module. One side of its matrix is known, by default the hidden size, so the number of weights states the other
     * one. `each` is the number of matrices that are stored in one tensor.
     */
    use = (module: string, label: string, side: 'in' | 'out' | 'norm', lanes: [number, number], known = a.hidden, each = 1): Step => {
      const { t } = left.get(module)!,
        other = side === 'norm' ? t.params! : t.params! / each / known;
      left.delete(module);
      return { label, module, tensor: t, size: side === 'in' ? [other, known] : [side === 'norm' ? other : known, other], lanes };
    },
    plain = (label: string, lanes: [number, number]): Step => ({ label, module: null, tensor: null, size: null, lanes }),
    config = m.config!.text_config ?? m.config!,
    stated: string | undefined = config.hidden_activation ?? config.hidden_act ?? config.activation_function,
    activation = stated ? (ACTIVATIONS[stated] ?? stated) : 'Activation function',
    normName = has('ln_1') ? 'LayerNorm' : 'RMSNorm';

  // Where the norms are. The names are misleading: in Llama, the "post attention" norm comes before the feed-forward part.
  const places = [
      ['ln_1', null, 'ln_2', null],
      ['input_layernorm', 'post_attention_layernorm', 'pre_feedforward_layernorm', 'post_feedforward_layernorm'],
      // Here, the norm after the attention has no weights.
      ['input_layernorm', null, 'pre_feedforward_layernorm', 'post_feedforward_layernorm'],
      ['input_layernorm', null, 'post_attention_layernorm', null],
    ].find(p => p.every(x => x === null || has(x))),
    order = `The order of the steps in ${m.config!.model_type} is not known.`;
  if (!places) return order;

  const norm = (module: string, lanes: number) => use(module, normName, 'norm', [0, lanes]),
    // Muse Spark weights the input and the result before it adds them.
    factors = (part: string, short: string): Step[] =>
      [
        [`post_${part}_residual_gate.gate`, 'Gate for input and result'],
        [`add_${short}_alpha`, 'Factor for the input'],
        [`add_${short}_beta`, 'Factor for the result'],
      ].flatMap(([name, label]) => (has(name) ? [use(name, label, 'norm', [0, 1])] : [])),
    joint = has('attn.c_attn'),
    fused = has('self_attn.qkvg_proj'),
    gated = fused || has('self_attn.gate_proj'),
    needed = joint ? ['attn.c_proj'] : [...(fused ? [] : ['q', 'k', 'v'].map(x => `self_attn.${x}_proj`)), 'self_attn.o_proj'];
  if (!needed.every(has)) return order;
  const window = a.windows[layer],
    grouped = a.kvHeads < a.heads,
    width = gated ? 4 : 3,
    attention: Branch = {
      title: 'Self-attention',
      facts: [
        `${n(a.heads)} heads of size ${n(a.headDim)}`,
        ...(grouped ? [`${n(a.kvHeads)} ${a.kvHeads === 1 ? 'head' : 'heads'} for keys and values`] : []),
        Number.isFinite(window) ? `sees the last ${n(window)} tokens` : 'sees all earlier tokens',
      ],
      before: norm(places[0]!, width),
      lanes: width,
      rows: joint
        ? [[use('attn.c_attn', 'Queries, keys and values', 'out', [0, 3])]]
        : fused
          ? [[use('self_attn.qkvg_proj', 'Queries, keys, values and gate', 'out', [0, 4])]]
          : [
              [
                use('self_attn.q_proj', 'Queries', 'out', [0, 1]),
                use('self_attn.k_proj', 'Keys', 'out', [1, 2]),
                use('self_attn.v_proj', 'Values', 'out', [2, 3]),
                ...(gated ? [use('self_attn.gate_proj', 'Gate', 'out', [3, 4])] : []),
              ],
            ],
      after: [],
    };
  if (gated) attention.rows.push([plain(normName, [0, 1]), plain(normName, [1, 2]), plain('Sigmoid', [3, 4])]);
  else if (has('self_attn.q_norm') && has('self_attn.k_norm'))
    attention.rows.push([use('self_attn.q_norm', normName, 'norm', [0, 1]), use('self_attn.k_norm', normName, 'norm', [1, 2])]);
  // GPT-2 adds the position to the input of the first layer instead. Muse Spark leaves it out in every fourth layer.
  const thetas: number[] | undefined = config.layer_rope_theta,
    rotary = gated ? (thetas ? thetas[layer] !== 0 : (a.layers - 1 - layer) % 4 !== 0) : !joint;
  if (rotary) attention.rows.push([plain('Rotary position embedding', [0, 2])]);
  attention.rows.push([plain('Scaled dot-product attention', [0, 3])]);
  if (gated) attention.rows.push([plain(normName, [0, 3])], [plain('Multiply', [0, 4])]);
  attention.rows.push([use(joint ? 'attn.c_proj' : 'self_attn.o_proj', 'Output', 'in', [0, width])]);
  if (places[1]) attention.after.push(norm(places[1], width));
  else if (gated) attention.after.push(plain(normName, [0, width]));
  attention.after.push(...factors('attention', 'attn'));
  // Numbers that belong to a step: one for each head, added to its keys, and one for each expert, added to its score.
  for (const x of ['self_attn.sinks', 'mlp.gate.e_score_correction_bias', 'block_sparse_moe.e_score_correction_bias']) left.delete(x);

  const router = ['block_sparse_moe.gate', 'mlp.gate', 'mlp.router'].find(has),
    isShared = (x: string) => x.startsWith('mlp.shared_experts.'),
    downs = [...left.keys()].filter(x => /(^|\.)(down_proj|w2)$/.test(x)),
    down = downs.find(x => !isShared(x)),
    shared = downs.find(isShared),
    // The router runs next to the experts, so it has a lane of its own.
    lanes = shared ? 5 : router ? 3 : 2,
    feedForward: Branch = {
      title: router ? 'Mixture of experts' : 'Feed-forward network',
      facts:
        router && a.moe
          ? [
              `${n(a.moe.total)} experts, one of them is drawn`,
              `${n(a.moe.used)} of them work on each token`,
              ...(shared ? ['a shared expert works on every token'] : []),
            ]
          : [],
      before: norm(places[2]!, lanes),
      lanes,
      rows: [],
      after: [],
    };
  /** Matrices with a gate, in two lanes. Muse Spark has shorter vectors between its experts and the rest of the layer. */
  const gatedRows = (down: string, lane: number, known: number, each: number): Step[][] => {
    const path = down.slice(0, down.search(/[^.]+$/)),
      [gate, up] = down.endsWith('w2') ? ['w1', 'w3'] : ['gate_proj', 'up_proj'],
      both = `${path}gate_up_proj`;
    return [
      has(both)
        ? [use(both, 'Gate and up', 'out', [lane, lane + 2], known, each)]
        : [gate, up].flatMap((x, i) =>
            has(path + x) ? [use(path + x, i ? 'Up' : 'Gate', 'out', [lane + i, lane + i + 1], known, each)] : [],
          ),
      // gpt-oss has a gate of its own, although its config names SiLU.
      router === 'mlp.router'
        ? [plain('Swish', [lane, lane + 1]), plain('Add 1', [lane + 1, lane + 2])]
        : [plain(activation, [lane, lane + 1])],
      [plain('Multiply', [lane, lane + 2])],
      [use(down, 'Down', 'in', [lane, lane + 2], known, each)],
    ];
  };
  if (has('mlp.c_fc') && has('mlp.c_proj'))
    feedForward.rows.push([use('mlp.c_fc', 'Up', 'out', [0, 2])], [plain(activation, [0, 2])], [use('mlp.c_proj', 'Down', 'in', [0, 2])]);
  else if (down) {
    const short = has('mlp.pre_expert_proj') && has('mlp.pre_expert_norm') && has('mlp.post_expert_proj'),
      known = short ? left.get('mlp.pre_expert_norm')!.t.params! : a.hidden,
      // Experts are stored one by one, or all of them in one tensor.
      rows = gatedRows(down, 0, known, router && left.get(down)!.count === 1 ? a.moe!.total : 1);
    if (short)
      rows.unshift(
        [use('mlp.pre_expert_proj', 'Input of the experts', 'out', [0, 2])],
        [use('mlp.pre_expert_norm', normName, 'norm', [0, 2])],
      );
    if (router) rows[0].push(use(router, 'Router', 'out', [2, 3]));
    if (shared) for (const [i, row] of gatedRows(shared, 3, a.hidden, 1).entries()) rows[i].push(...row);
    if (has('mlp.experts.post_expert_norm')) rows.push([use('mlp.experts.post_expert_norm', normName, 'norm', [0, 2])]);
    if (router) rows.push([plain(`Sum of the ${n(a.moe!.used)} selected experts, weighted by the router`, [0, 3])]);
    if (short) rows.push([use('mlp.post_expert_proj', 'Output of the experts', 'in', [0, 3])]);
    if (shared) rows.push([plain('Add', [0, 5])]);
    feedForward.rows.push(...rows);
  }
  if (places[3]) feedForward.after.push(norm(places[3], lanes));
  feedForward.after.push(...factors('feedforward', 'ffn'));
  if (left.size) return order;

  const design = (i: number) => JSON.stringify([String(a.windows[i]), [...all[i]].map(([k, { t }]) => [k, t.params]).sort()]),
    mine = design(layer),
    find = (names: string[]) =>
      m.tensors.find(
        t => t.layer < 0 && a.roles.get(t.name) !== 'unused' && names.some(x => new RegExp(`(^|\\.)${x}\\.weight$`).test(t.name)),
      ),
    outside = (names: string[], label: string, size: [number, number]): Step[] => {
      const tensor = find(names);
      return tensor ? [{ label, module: splitName(tensor.name)[0].split('.').at(-1)!, tensor, size, lanes: [0, 1] }] : [];
    };
  return {
    layer,
    layers: a.layers,
    same: a.windows.flatMap((_, i) => (design(i) === mine ? [i] : [])),
    branches: [attention, feedForward],
    input: [
      ...outside(['embed_tokens', 'wte'], 'Token embedding', [a.vocab, a.hidden]),
      ...outside(['wpe'], 'Position embedding, added', [a.maxContext, a.hidden]),
    ],
    output: [
      ...outside(['norm', 'ln_f'], normName, [a.hidden, a.hidden]),
      ...(a.tied
        ? outside(['embed_tokens', 'wte'], 'Output, with the weights of the embedding', [a.hidden, a.vocab])
        : outside(['lm_head'], 'Output', [a.hidden, a.vocab])),
    ],
  };
}
