/**
 * The architectures that estimates support. For each one, this states what every tensor does while the model generates
 * text, and how far each layer looks back. A familiar name is not enough: if the config and the files do not fit an
 * architecture exactly, there is no estimate, and the reason is shown instead.
 *
 * Configs leave out fields that have their default value, so the defaults belong to the format. These are the ones of
 * Hugging Face Transformers 5.27.1, and the rules for the layers follow its models.
 */
import type { Model, Tensor } from './model.ts';
import { splitName } from './packed.ts';

/** What a tensor does in a decode step. */
export type Role =
  | 'attention'
  /** Attention matrices whose results are kept in the KV cache. */
  | 'cache'
  | 'mlp'
  | 'norm'
  /** Read only for the tokens that are routed to the expert. */
  | 'experts'
  /** The output layer, or the embedding if the model uses one matrix for both. */
  | 'head'
  /** In memory, but not read as a whole: embeddings are looked up, and a vision tower only works on images. */
  | 'idle'
  /** Layers for speculative decoding. Engines load them only if somebody turns that on. */
  | 'draft'
  /** Not needed: masks, notes about the format, or a second copy of a matrix. */
  | 'unused';

export interface Architecture {
  layers: number;
  hidden: number;
  heads: number;
  headDim: number;
  kvHeads: number;
  vocab: number;
  maxContext: number;
  /** Attention window of each layer; Infinity for full attention. */
  windows: number[];
  moe: { total: number; used: number } | null;
  /** The embedding is also the output layer. */
  tied: boolean;
  /** For every tensor by name. */
  roles: Map<string, Role>;
}

type Config = Record<string, any>;
/** Modules and what they do. A star stands for the number of an expert. */
type Modules = Record<string, Role>;

interface Adapter {
  defaults: Config;
  /** Gets the config of the language model with the field names of Llama, if config.json has another form. */
  language?: (config: Config) => Config;
  /** Size of the sliding window, if the architecture has one. */
  window?: (c: Config) => number | null;
  /** The layers with this window. A config can also list the type of each layer, unless `fixed` is set. */
  slides?: (layer: number, c: Config) => boolean;
  fixed?: boolean;
  /** Number of experts. */
  experts?: (c: Config) => number;
  /** Layers for speculative decoding. If a file has them, they follow the last layer of the model, which does not need them. */
  drafts?: (c: Config) => number;
  /** The modules of a layer. There are several sets if files can store the same weights under different names. */
  layer: (layer: number, c: Config) => Modules[];
  /** Name of the list of layers, of the embedding, and what else is outside of the layers. */
  stack: string;
  embedding: string;
  outside: Modules;
  /** What takes no part when the model generates text. */
  idle?: RegExp;
}

const all = (prefix: string, names: string[], role: Role): Modules => Object.fromEntries(names.map(n => [prefix + n, role])),
  NORMS = all('', ['input_layernorm', 'post_attention_layernorm'], 'norm'),
  MLP_NORMS = all('', ['pre_feedforward_layernorm', 'post_feedforward_layernorm'], 'norm'),
  QK_NORMS = all('self_attn.', ['q_norm', 'k_norm'], 'norm'),
  ATTENTION = { ...all('self_attn.', ['q_proj', 'o_proj'], 'attention'), ...all('self_attn.', ['k_proj', 'v_proj'], 'cache') },
  GATED = ['gate_proj', 'up_proj', 'down_proj'],
  MLP = all('mlp.', GATED, 'mlp'),
  LLAMA = { ...NORMS, ...ATTENTION, ...MLP },
  QWEN3 = { ...LLAMA, ...QK_NORMS };
/** The same layer with experts. They are stored one by one, or stacked into one tensor in MLX files. */
const experts = (rest: Modules, router: string, ...stored: [prefix: string, names: string[]][]): Modules[] =>
  stored.map(([prefix, names]) => ({ ...rest, [router]: 'mlp', ...all(prefix, names, 'experts') }));

/** DeepSeek V3 and the models that follow it: the first layers are dense, and in the others, one expert works on every token. */
const deepseekLayer = (attention: Modules, dense: boolean): Modules[] =>
  dense
    ? [{ ...NORMS, ...attention, ...MLP }]
    : experts(
        { ...NORMS, ...attention, ...all('mlp.shared_experts.', GATED, 'mlp'), 'mlp.gate.e_score_correction_bias': 'mlp' },
        'mlp.gate',
        ['mlp.experts.*.', GATED],
        ['mlp.switch_mlp.', GATED],
      );

const defaults = (
  hidden_size: number,
  num_hidden_layers: number,
  num_attention_heads: number,
  /** Null means one for each attention head. */
  num_key_value_heads: number | null,
  /** Null means the hidden size divided by the heads. */
  head_dim: number | null,
  max_position_embeddings: number,
  more: Config = {},
): Config => ({
  ...{ hidden_size, num_hidden_layers, num_attention_heads, num_key_value_heads, head_dim, max_position_embeddings },
  tie_word_embeddings: false,
  ...more,
});

const LIKE_LLAMA = { stack: 'layers', embedding: 'embed_tokens', outside: { norm: 'norm' } as Modules },
  statedWindow = (c: Config) => c.sliding_window,
  /** Qwen configs state the size of a window that most models do not use. */
  qwenWindow = (c: Config) => (c.use_sliding_window ? c.sliding_window : null),
  QWEN_WINDOW = { use_sliding_window: false, sliding_window: 4096, max_window_layers: 28 },
  fromLayer = (layer: number, c: Config) => layer >= c.max_window_layers,
  /** The field has another name in newer configs. Transformers assumes one layer if both are missing. */
  drafts = (c: Config): number => c.num_nextn_predict_layers ?? c.num_mtp_layers ?? 1,
  everyLayer = () => true;

const GEMMA3: Adapter = {
    ...LIKE_LLAMA,
    defaults: defaults(2304, 26, 8, 4, 256, 131_072, { sliding_window: 4096, sliding_window_pattern: 6, tie_word_embeddings: true }),
    window: statedWindow,
    slides: (layer, c) => (layer + 1) % c.sliding_window_pattern !== 0,
    layer: () => [{ ...QWEN3, ...MLP_NORMS }],
  },
  MUSE_SPARK: Adapter = {
    ...LIKE_LLAMA,
    defaults: defaults(8192, 62, 128, 16, 64, 1_048_576, {
      ...{ sliding_window: 2048, num_local_experts: 256, num_experts_per_tok: 8, mlp_layer_types: null },
    }),
    language: config => config.text_config ?? config,
    window: statedWindow,
    slides: (layer, c) => (c.num_hidden_layers - 1 - layer) % 4 !== 0,
    experts: c => c.num_local_experts,
    layer: (layer, c) => {
      const rest: Modules = { input_layernorm: 'norm', ...MLP_NORMS },
        gates = all('', ['post_attention_residual_gate.gate', 'post_feedforward_residual_gate.gate'], 'norm'),
        routed: Modules = {
          ...rest,
          ...all('mlp.', ['pre_expert_proj', 'gate', 'gate.e_score_correction_bias', 'post_expert_proj'], 'mlp'),
          ...all('mlp.', ['pre_expert_norm', 'experts.post_expert_norm'], 'norm'),
        },
        attention: Modules = { ...ATTENTION, 'self_attn.gate_proj': 'attention' };
      if (c.mlp_layer_types?.[layer] === 'dense') return [{ ...rest, ...gates, ...attention, ...MLP }];
      return [
        { ...routed, ...gates, ...attention, ...all('mlp.experts.', ['gate_up_proj', 'down_proj'], 'experts') },
        // MLX files have the four matrices of the attention in one, and two factors instead of each gate.
        {
          ...routed,
          ...all('', ['add_attn_alpha', 'add_attn_beta', 'add_ffn_alpha', 'add_ffn_beta'], 'norm'),
          ...{ 'self_attn.qkvg_proj': 'cache', 'self_attn.o_proj': 'attention' },
          ...all('mlp.experts.', GATED, 'experts'),
        },
      ];
    },
    idle: /^model\.(vision_tower|vision_adapter|vision_projection|audio_tower)\./,
  },
  GPT2_FIELDS: Record<string, string> = {
    n_embd: 'hidden_size',
    n_layer: 'num_hidden_layers',
    n_head: 'num_attention_heads',
    n_positions: 'max_position_embeddings',
  };

const ADAPTERS: Record<string, Adapter> = {
  llama: { ...LIKE_LLAMA, defaults: defaults(4096, 32, 32, null, null, 2048), layer: () => [LLAMA] },
  mistral: {
    ...LIKE_LLAMA,
    defaults: defaults(4096, 32, 32, 8, null, 131_072, { sliding_window: 4096 }),
    window: statedWindow,
    slides: everyLayer,
    fixed: true,
    layer: () => [LLAMA],
  },
  mixtral: {
    ...LIKE_LLAMA,
    defaults: defaults(4096, 32, 32, 8, null, 131_072, { sliding_window: null, num_local_experts: 8, num_experts_per_tok: 2 }),
    window: statedWindow,
    slides: everyLayer,
    fixed: true,
    experts: c => c.num_local_experts,
    layer: () =>
      experts(
        { ...NORMS, ...ATTENTION },
        'block_sparse_moe.gate',
        ['block_sparse_moe.experts.*.', ['w1', 'w2', 'w3']],
        ['block_sparse_moe.switch_mlp.', GATED],
      ),
  },
  qwen2: {
    ...LIKE_LLAMA,
    defaults: defaults(4096, 32, 32, 32, null, 32_768, QWEN_WINDOW),
    window: qwenWindow,
    slides: fromLayer,
    layer: () => [LLAMA],
  },
  qwen2_5_vl: {
    ...LIKE_LLAMA,
    defaults: defaults(8192, 80, 64, 8, null, 32_768, { ...QWEN_WINDOW, max_window_layers: 80 }),
    language: config => config.text_config ?? config,
    window: qwenWindow,
    slides: fromLayer,
    layer: () => [LLAMA],
    idle: /^(model\.)?visual\./,
  },
  qwen3: {
    ...LIKE_LLAMA,
    defaults: defaults(4096, 32, 32, 32, 128, 32_768, QWEN_WINDOW),
    window: qwenWindow,
    slides: fromLayer,
    layer: () => [QWEN3],
  },
  qwen3_moe: {
    ...LIKE_LLAMA,
    defaults: defaults(2048, 24, 32, 4, null, 32_768, {
      ...QWEN_WINDOW,
      num_experts: 128,
      num_experts_per_tok: 8,
      decoder_sparse_step: 1,
      mlp_only_layers: null,
    }),
    window: qwenWindow,
    slides: everyLayer,
    fixed: true,
    experts: c => c.num_experts,
    layer: (layer, c) =>
      c.mlp_only_layers?.includes(layer) || (layer + 1) % c.decoder_sparse_step !== 0
        ? [QWEN3]
        : experts({ ...NORMS, ...ATTENTION, ...QK_NORMS }, 'mlp.gate', ['mlp.experts.*.', GATED], ['mlp.switch_mlp.', GATED]),
  },
  gemma2: {
    ...LIKE_LLAMA,
    defaults: defaults(2304, 26, 8, 4, 256, 8192, { sliding_window: 4096, tie_word_embeddings: true }),
    window: statedWindow,
    slides: layer => layer % 2 === 0,
    layer: () => [{ ...LLAMA, ...MLP_NORMS }],
  },
  gemma3_text: GEMMA3,
  gemma3: { ...GEMMA3, language: config => config.text_config ?? {}, idle: /^(model\.)?(vision_tower|multi_modal_projector)\./ },
  gpt_oss: {
    ...LIKE_LLAMA,
    defaults: defaults(2880, 36, 64, 8, 64, 131_072, { sliding_window: 128, num_local_experts: 128, num_experts_per_tok: 4 }),
    window: statedWindow,
    slides: layer => layer % 2 === 0,
    experts: c => c.num_local_experts,
    layer: () =>
      experts(
        { ...NORMS, ...ATTENTION, 'self_attn.sinks': 'attention' },
        'mlp.router',
        ['mlp.experts.', ['gate_up_proj', 'down_proj']],
        ['mlp.experts.', GATED],
      ),
  },
  minimax_m2: {
    ...LIKE_LLAMA,
    defaults: defaults(3072, 62, 48, 8, 128, 196_608, { num_local_experts: 256, num_experts_per_tok: 8 }),
    experts: c => c.num_local_experts,
    layer: () =>
      experts(
        { ...NORMS, ...ATTENTION, ...QK_NORMS, 'block_sparse_moe.e_score_correction_bias': 'mlp' },
        'block_sparse_moe.gate',
        ['block_sparse_moe.experts.*.', ['w1', 'w2', 'w3']],
        ['block_sparse_moe.switch_mlp.', GATED],
      ),
  },
  glm4_moe: {
    ...LIKE_LLAMA,
    defaults: defaults(4096, 46, 96, 8, null, 131_072, {
      ...{ n_routed_experts: 128, num_experts_per_tok: 8, first_k_dense_replace: 1, use_qk_norm: false },
    }),
    experts: c => c.n_routed_experts,
    drafts,
    layer: (layer, c) => deepseekLayer({ ...ATTENTION, ...(c.use_qk_norm ? QK_NORMS : {}) }, layer < c.first_k_dense_replace),
  },
  muse_spark: MUSE_SPARK,
  muse_spark_text: MUSE_SPARK,
  gpt2: {
    defaults: defaults(768, 12, 12, null, null, 1024, { tie_word_embeddings: true }),
    language: config => Object.fromEntries(Object.entries(config).map(([k, v]) => [GPT2_FIELDS[k] ?? k, v])),
    layer: () => [
      {
        ...all('', ['ln_1', 'ln_2'], 'norm'),
        'attn.c_attn': 'cache',
        'attn.c_proj': 'attention',
        ...all('mlp.', ['c_fc', 'c_proj'], 'mlp'),
      },
    ],
    stack: 'h',
    embedding: 'wte',
    outside: { wpe: 'idle', ln_f: 'norm' },
  },
};

/** What comes before the names of the language model, depending on the class that saved it. */
const ROOT = /^(model\.language_model|language_model\.model|language_model|model|transformer)\./;
const n = (x: number) => x.toLocaleString('en-US');

function layerWindows(a: Adapter, c: Config): number[] | string {
  const layers: number = c.num_hidden_layers,
    size = a.window?.(c) ?? null,
    types: string[] =
      (a.window && !a.fixed && c.layer_types) ||
      Array.from({ length: layers }, (_, i) => (size !== null && a.slides?.(i, c) ? 'sliding_attention' : 'full_attention'));
  if (types.length !== layers) return `config.json lists the types of ${types.length} layers, but describes ${layers}.`;
  for (const t of types) {
    if (t !== 'sliding_attention' && t !== 'full_attention') return `Layers of the type ${t} are not supported.`;
    if (t === 'sliding_attention' && !size) return 'config.json lists layers with a sliding window, but does not state its size.';
  }
  return types.map(t => (t === 'sliding_attention' ? size! : Infinity));
}

/** Everything that estimates need to know about a model, or a sentence with the reason why there can be none. */
export function architecture(m: Model): Architecture | string {
  if (m.issues.some(x => /^(Missing shard|Found \d+ of)/.test(x))) return 'Some shards of this model are missing, so its size is unknown.';
  return fit(m);
}

function fit(m: Model): Architecture | string {
  if (!m.config)
    return m.entry.config ? 'config.json could not be read.' : 'config.json was not found. Put it next to the weights and open the folder.';
  for (const t of m.tensors)
    if (t.params === null) return `The number of weights in ${t.name} is unknown, because the way they are packed is not supported.`;
  const type: unknown = m.config.model_type;
  if (typeof type !== 'string') return 'config.json does not state the model type.';
  if (!Object.hasOwn(ADAPTERS, type)) return `The architecture ${type} is not supported.`;

  const a = ADAPTERS[type],
    language = a.language?.(m.config) ?? m.config,
    c = { ...a.defaults, ...language },
    layers: number = c.num_hidden_layers,
    hidden: number = c.hidden_size,
    heads: number = c.num_attention_heads,
    kvHeads: number = c.num_key_value_heads ?? heads,
    headDim: number = c.head_dim ?? hidden / heads,
    // Files with several models state this for all of them, or only for the language model.
    tied: boolean = language.tie_word_embeddings || (m.config.tie_word_embeddings ?? a.defaults.tie_word_embeddings),
    moe = a.experts ? { total: a.experts(c), used: c.num_experts_per_tok as number } : null,
    drafts = a.drafts?.(c) ?? 0;
  if (c.use_bidirectional_attention) return 'This model reads text in both directions, so it does not generate it token by token.';
  if (moe && !(moe.used >= 1 && moe.used <= moe.total)) return `config.json routes each token to ${moe.used} of ${moe.total} experts.`;

  type Found = Map<string, { t: Tensor; part: string }[]>;
  const roles = new Map<string, Role>(),
    outside: Found = new Map(),
    inside: Found[] = [];
  for (const t of m.tensors) {
    const inLayer = t.layer >= 0 && t.stack.replace(ROOT, '') === a.stack;
    if (t.unused) roles.set(t.name, 'unused');
    else if (inLayer && t.layer >= layers && t.layer < layers + drafts) roles.set(t.name, 'draft');
    else if (a.idle?.test(t.name)) roles.set(t.name, 'idle');
    else {
      if (inLayer) inside[t.layer] ??= new Map();
      const found = inLayer ? inside[t.layer] : outside,
        [module, part] = splitName(inLayer ? t.role : t.name.replace(ROOT, ''));
      if (!found.has(module)) found.set(module, []);
      found.get(module)!.push({ t, part });
    }
  }
  if (inside.length !== layers) return `config.json describes ${layers} layers, but the files have ${inside.length}.`;
  const windows = layerWindows(a, c);
  if (typeof windows === 'string') return windows;

  const embedding = outside.get(a.embedding)?.find(x => x.t.params)?.t.params ?? 0,
    vocab: number = c.vocab_size ?? Math.floor(embedding / hidden),
    /** The numbers that decide the size of the cache and the work of the attention must agree with the matrices. */
    sizes = new Map([
      [a.embedding, vocab * hidden],
      ['lm_head', vocab * hidden],
      ['self_attn.q_proj', heads * headDim * hidden],
      ['self_attn.k_proj', kvHeads * headDim * hidden],
      ['self_attn.v_proj', kvHeads * headDim * hidden],
      ['self_attn.gate_proj', heads * headDim * hidden],
      ['self_attn.qkvg_proj', 2 * (heads + kvHeads) * headDim * hidden],
      ['attn.c_attn', (heads + 2 * kvHeads) * headDim * hidden],
    ]);
  /** Gives the tensors their roles, or says what does not fit. */
  const assign = (found: Found, designs: Modules[], where: string): string | null => {
    const misfits = (d: Modules) => [...[...found.keys()].filter(k => !Object.hasOwn(d, k)), ...Object.keys(d).filter(k => !found.has(k))],
      design = designs.map(d => ({ d, wrong: misfits(d) })).sort((x, y) => x.wrong.length - y.wrong.length)[0],
      [wrong] = design.wrong;
    if (wrong !== undefined)
      return found.has(wrong)
        ? `${found.get(wrong)![0].t.name} is not part of the architecture ${type}.`
        : `The files have no ${wrong}${where}.`;
    for (const [module, list] of found) {
      const role = design.d[module],
        weights = list.filter(x => x.t.params && x.part !== 'bias').map(x => x.t),
        stacked = role === 'experts' && !module.includes('*'),
        have = stacked ? weights.reduce((sum, t) => sum + t.shape[0], 0) : weights.length,
        want = role === 'experts' ? moe!.total : 1;
      if (have !== want) return `The files have ${have} of ${module}${where} instead of ${want}.`;
      const size = sizes.get(module);
      if (size !== undefined && weights[0].params !== size)
        return `${weights[0].name} has ${n(weights[0].params!)} weights, but config.json describes ${n(size)}.`;
      for (const { t } of list) roles.set(t.name, role === 'cache' && t !== weights[0] ? 'attention' : role);
    }
    return null;
  };
  const untied: Modules = { ...a.outside, [a.embedding]: 'idle', lm_head: 'head' },
    shared: Modules = { ...a.outside, [a.embedding]: 'head' };
  // Some files of tied models also contain the output layer. Nobody needs this copy.
  let reason = assign(outside, tied ? [shared, { ...shared, lm_head: 'unused' }] : [untied], '');
  for (let i = 0; i < layers && !reason; i++) reason = assign(inside[i] ?? new Map(), a.layer(i, c), ` for layer ${i}`);
  if (reason) return reason;
  return { layers, hidden, heads, headDim, kvHeads, vocab, maxContext: c.max_position_embeddings, windows, moe, tied, roles };
}
