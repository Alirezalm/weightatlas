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
  after: Step | null;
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
    if (t.layer < 0 || role === 'idle' || role === 'unused' || !t.params) continue;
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
    /** Uses up a module. Its matrix has the hidden size on one side, so the number of weights states the other side. */
    use = (module: string, label: string, side: 'in' | 'out' | 'norm', lanes: [number, number], each = 1): Step => {
      const { t } = left.get(module)!,
        other = side === 'norm' ? t.params! : t.params! / each / a.hidden;
      left.delete(module);
      return { label, module, tensor: t, size: side === 'in' ? [other, a.hidden] : [side === 'norm' ? other : a.hidden, other], lanes };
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
      ['input_layernorm', null, 'post_attention_layernorm', null],
    ].find(p => p.every(x => x === null || has(x))),
    order = `The order of the steps in ${m.config!.model_type} is not known.`;
  if (!places) return order;

  const norm = (module: string | null, lanes: number) => (module ? use(module, normName, 'norm', [0, lanes]) : null),
    joint = has('attn.c_attn'),
    needed = joint ? ['attn.c_proj'] : ['q', 'k', 'v', 'o'].map(x => `self_attn.${x}_proj`);
  if (!needed.every(has)) return order;
  const window = a.windows[layer],
    grouped = a.kvHeads < a.heads,
    attention: Branch = {
      title: 'Self-attention',
      facts: [
        `${n(a.heads)} heads of size ${n(a.headDim)}`,
        ...(grouped ? [`${n(a.kvHeads)} ${a.kvHeads === 1 ? 'head' : 'heads'} for keys and values`] : []),
        Number.isFinite(window) ? `sees the last ${n(window)} tokens` : 'sees all earlier tokens',
      ],
      before: norm(places[0], 3)!,
      lanes: 3,
      rows: joint
        ? [[use('attn.c_attn', 'Queries, keys and values', 'out', [0, 3])]]
        : [
            [
              use('self_attn.q_proj', 'Queries', 'out', [0, 1]),
              use('self_attn.k_proj', 'Keys', 'out', [1, 2]),
              use('self_attn.v_proj', 'Values', 'out', [2, 3]),
            ],
          ],
      after: norm(places[1], 3),
    };
  if (has('self_attn.q_norm') && has('self_attn.k_norm'))
    attention.rows.push([use('self_attn.q_norm', normName, 'norm', [0, 1]), use('self_attn.k_norm', normName, 'norm', [1, 2])]);
  // GPT-2 adds the position to the input of the first layer instead.
  if (!joint) attention.rows.push([plain('Rotary position embedding', [0, 2])]);
  attention.rows.push(
    [plain('Scaled dot-product attention', [0, 3])],
    [use(joint ? 'attn.c_proj' : 'self_attn.o_proj', 'Output', 'in', [0, 3])],
  );
  // One number for each head, added to its keys. It is a part of the attention itself.
  left.delete('self_attn.sinks');

  const router = ['block_sparse_moe.gate', 'mlp.gate', 'mlp.router'].find(has),
    down = [...left.keys()].find(x => /(^|\.)(down_proj|w2)$/.test(x)),
    // The router runs next to the experts, so it has a lane of its own.
    lanes = router ? 3 : 2,
    feedForward: Branch = {
      title: router ? 'Mixture of experts' : 'Feed-forward network',
      facts: router && a.moe ? [`${n(a.moe.total)} experts, one of them is drawn`, `${n(a.moe.used)} of them work on each token`] : [],
      before: norm(places[2], lanes)!,
      lanes,
      rows: [],
      after: norm(places[3], lanes),
    };
  if (has('mlp.c_fc') && has('mlp.c_proj'))
    feedForward.rows.push([use('mlp.c_fc', 'Up', 'out', [0, 2])], [plain(activation, [0, 2])], [use('mlp.c_proj', 'Down', 'in', [0, 2])]);
  else if (down) {
    const path = down.slice(0, down.search(/[^.]+$/)),
      [gate, up] = down.endsWith('w2') ? ['w1', 'w3'] : ['gate_proj', 'up_proj'],
      fused = `${path}gate_up_proj`,
      // Experts are stored one by one, or all of them in one tensor.
      each = router && left.get(down)!.count === 1 ? a.moe!.total : 1,
      first = has(fused)
        ? [use(fused, 'Gate and up', 'out', [0, 2], each)]
        : [gate, up].flatMap((x, i) => (has(path + x) ? [use(path + x, i ? 'Up' : 'Gate', 'out', [i, i + 1], each)] : []));
    feedForward.rows.push(
      router ? [...first, use(router, 'Router', 'out', [2, 3])] : first,
      // gpt-oss has a gate of its own, although its config names SiLU.
      router === 'mlp.router' ? [plain('Swish', [0, 1]), plain('Add 1', [1, 2])] : [plain(activation, [0, 1])],
      [plain('Multiply', [0, 2])],
      [use(down, 'Down', 'in', [0, 2], each)],
    );
    if (router) feedForward.rows.push([plain(`Sum of the ${n(a.moe!.used)} selected experts, weighted by the router`, [0, 3])]);
  }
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
