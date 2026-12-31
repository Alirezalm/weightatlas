/**
 * The architectures that estimates support. For each one, this states what every tensor does while the model generates
 * text, and how far each layer looks back. A familiar name is not enough: if the config and the files do not fit an
 * architecture exactly, there is no estimate, and the reason is shown instead.
 *
 * Configs leave out fields that have their default value, so the defaults belong to the format. These are the ones of
 * Hugging Face Transformers 5.27.1, and the rules for the layers follow its models. DeepSeek V4 and V4.1 follow the code that
 * the authors publish with the weights.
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
  /** Tables from which a token needs only a few rows. They can be larger than the model, and engines can leave them in main memory. */
  | 'table'
  /** Layers for speculative decoding. Engines load them only if somebody turns that on. */
  | 'draft'
  /** Not needed: masks, notes about the format, or a second copy of a matrix. */
  | 'unused';

/** What a layer keeps of earlier tokens, because the next ones need it again. */
export interface Cache {
  /**
   * Keys and values, short keys that only select some of them, or a state of fixed size that every token changes. The precision
   * of the KV cache is a setting for the first. Engines keep an index as the authors do, and also calculate with fewer than 16
   * bits there. A state has at least 16 bits for each number.
   */
  kind: 'kv' | 'index' | 'state';
  /** The modules that calculate it. What it costs belongs to them. */
  from: string[];
  /** Numbers in one entry. It is 0 if a step has already read the same entries for another layer. */
  numbers: number;
  /** Bits of one entry with its scales, as published. For keys and values only if the model was trained with fewer than 16 for each number. */
  bits?: number;
  /** Tokens that share an entry. */
  tokens: number;
  /** Tokens that the layer looks back, the current one included. Infinity for all. */
  window: number;
  /** Entries that a token reads at most, if something selects them. Infinity for all. */
  reads: number;
  /** For an index: how many entries it selects. As long as there are no more, an engine can take all of them without reading it. */
  selects?: number;
  /** The fewest operations that an engine needs for each entry that a token reads. For a state, the ones that define it. */
  ops: number;
}

export interface Architecture {
  layers: number;
  hidden: number;
  /** The kind of attention in words. */
  attention: string;
  heads: number;
  headDim: number;
  /** Null if the cache does not hold the keys and values of single heads. */
  kvHeads: number | null;
  vocab: number;
  maxContext: number;
  /** The caches of each layer. */
  caches: Cache[][];
  /** How far each layer looks back at most; Infinity for all tokens. */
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
  /** Fields without a default value. */
  needs?: string[];
  /** Gets the config of the language model with the field names of Llama, if config.json has another form. */
  language?: (config: Config) => Config;
  /** Size of the sliding window, if the architecture has one. */
  window?: (c: Config) => number | null;
  /** The layers with this window. A config can also list the type of each layer, unless `fixed` is set. */
  slides?: (layer: number, c: Config) => boolean;
  fixed?: boolean;
  /** The layers with linear attention, if the config does not list the type of each layer. */
  linear?: (layer: number, c: Config) => boolean;
  /**
   * If the cache does not hold the keys and values of every token: the name of this attention, the size of a head, and the
   * caches. Null stands for a layer that does hold them.
   */
  attention?: string;
  headDim?: (c: Config) => number;
  caches?: (layer: number, c: Config) => Cache[] | null;
  /** The number of weights in matrices of a layer that other architectures do not have. */
  sizes?: (layer: number, c: Config) => Record<string, number>;
  /** Number of experts. */
  experts?: (c: Config) => number;
  /** Layers for speculative decoding. If a file has them, they follow the last layer of the model, which does not need them. */
  drafts?: (c: Config) => number;
  /** The modules of a layer. There are several sets if files can store the same weights under different names. `layer_types` is always set. */
  layer: (layer: number, c: Config) => Modules[];
  /** Name of the list of layers, of the embedding, of the output layer, and what else is outside of the layers. */
  stack: string;
  embedding: string;
  output?: string;
  outside: Modules;
  /** What takes no part when the model generates text. */
  idle?: RegExp;
  /** Layers for speculative decoding that are not in the list of layers. */
  draft?: RegExp;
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
  everyLayer = () => true,
  denseQwen = (layer: number, c: Config): boolean => c.mlp_only_layers?.includes(layer) || (layer + 1) % c.decoder_sparse_step !== 0,
  /** A config can list the type of each layer, or state how many dense ones come first. */
  isDense = (layer: number, c: Config): boolean =>
    c.mlp_layer_types ? c.mlp_layer_types[layer] === 'dense' : layer < c.first_k_dense_replace;

/**
 * Multi-head latent attention of DeepSeek V3: the keys and values of all heads are made from one short vector, and engines keep
 * only that. Its last numbers are a key with the position, which all heads share.
 */
const LATENT_DEFAULTS = {
    ...{ num_experts_per_tok: 8, first_k_dense_replace: 3, n_routed_experts: 256 },
    ...{ kv_lora_rank: 512, q_lora_rank: 1536, qk_rope_head_dim: 64, qk_nope_head_dim: 128, v_head_dim: 128 },
  },
  SPARSE_DEFAULTS = { index_topk: 2048, index_head_dim: 128, index_n_heads: 64 };
const latent = (c: Config, index: boolean): Modules[] => {
  const p = 'self_attn.',
    rest: Modules = {
      ...all(p, c.q_lora_rank ? ['q_a_proj', 'q_b_proj', 'o_proj'] : ['q_proj', 'o_proj'], 'attention'),
      ...all(p, c.q_lora_rank ? ['q_a_layernorm', 'kv_a_layernorm'] : ['kv_a_layernorm'], 'norm'),
      [`${p}kv_a_proj_with_mqa`]: 'cache',
      ...(index
        ? { ...all(`${p}indexer.`, ['wq_b', 'weights_proj'], 'attention'), [`${p}indexer.wk`]: 'cache', [`${p}indexer.k_norm`]: 'norm' }
        : {}),
    };
  // Newer MLX files have two matrices instead of the one that makes keys and values.
  return [
    { ...rest, [`${p}kv_b_proj`]: 'attention' },
    { ...rest, ...all(p, ['embed_q', 'unembed_out'], 'attention') },
  ];
};
/** With an index, a token reads only the entries that the index selects. */
const latentCache = (c: Config, reads = Infinity): Cache => ({
  ...{ kind: 'kv', from: ['self_attn.kv_a_proj_with_mqa'], numbers: c.kv_lora_rank + c.qk_rope_head_dim },
  ...{ tokens: 1, window: Infinity, reads },
  // Engines such as vLLM calculate the scores and the sum of the values with the short vectors. Others keep the unpacked keys
  // and values, which takes more memory but fewer operations. A limit has to hold for both.
  ops: 2 * c.num_attention_heads * (c.qk_rope_head_dim + Math.min(2 * c.kv_lora_rank, c.qk_nope_head_dim + c.v_head_dim)),
});
/** Every token compares itself with these keys of all earlier ones. The authors and vLLM keep them as FP8, with an FP32 scale for 128. */
const indexCache = (c: Config): Cache => ({
  ...{ kind: 'index', from: ['self_attn.indexer.wk'], numbers: c.index_head_dim },
  ...{ bits: 8 * c.index_head_dim + 32 * Math.ceil(c.index_head_dim / 128), tokens: 1, window: Infinity, reads: Infinity },
  ...{ selects: c.index_topk, ops: 2 * c.index_n_heads * c.index_head_dim },
});
const latentSizes = (_: number, c: Config): Record<string, number> => {
  const heads = c.num_attention_heads,
    query = c.qk_nope_head_dim + c.qk_rope_head_dim;
  return {
    'self_attn.q_a_proj': c.q_lora_rank * c.hidden_size,
    'self_attn.q_b_proj': heads * query * c.q_lora_rank,
    'self_attn.kv_a_proj_with_mqa': (c.kv_lora_rank + c.qk_rope_head_dim) * c.hidden_size,
    'self_attn.kv_b_proj': heads * (c.qk_nope_head_dim + c.v_head_dim) * c.kv_lora_rank,
    'self_attn.embed_q': heads * c.qk_nope_head_dim * c.kv_lora_rank,
    'self_attn.unembed_out': heads * c.v_head_dim * c.kv_lora_rank,
    'self_attn.o_proj': heads * c.v_head_dim * c.hidden_size,
    'self_attn.indexer.wk': c.index_head_dim * c.hidden_size,
    'self_attn.indexer.wq_b': c.index_n_heads * c.index_head_dim * c.q_lora_rank,
  };
};
/** The layers of GLM-5 that select tokens. The others use the selection of the last one before them. */
const selects = (layer: number, c: Config): boolean =>
  c.indexer_types
    ? c.indexer_types[layer] === 'full'
    : c.index_topk_pattern
      ? c.index_topk_pattern[layer] === 'F'
      : Math.max(layer - c.index_skip_topk_offset + 1, 0) % Math.max(c.index_topk_freq, 1) === 0;

/**
 * DeepSeek V4 keeps the last tokens one by one, and all earlier ones in groups that have one entry together. For all heads, one
 * vector is the key and the value. Four copies of the vector of a token pass each layer, and small matrices decide how to mix them.
 */
const V4_LAYER: Modules = {
    ...all('', ['attn_norm', 'ffn_norm', 'hc_attn_base', 'hc_attn_scale', 'hc_ffn_base', 'hc_ffn_scale'], 'norm'),
    ...all('attn.', ['q_norm', 'kv_norm'], 'norm'),
    ...all('attn.', ['attn_sink', 'wq_a', 'wq_b', 'wo_a', 'wo_b'], 'attention'),
    ...{ hc_attn_fn: 'attention', hc_ffn_fn: 'mlp', 'attn.wkv': 'cache', 'ffn.gate': 'mlp' },
    ...all('ffn.shared_experts.', ['w1', 'w2', 'w3'], 'mlp'),
    ...all('ffn.experts.*.', ['w1', 'w2', 'w3'], 'experts'),
  },
  V4_INDEX = all('attn.indexer.', ['wq_b', 'weights_proj'], 'attention');
/** Makes one entry from the tokens of a group. */
const compressor = (prefix: string): Modules => ({ [`${prefix}wkv`]: 'cache', [`${prefix}wgate`]: 'attention', [`${prefix}norm`]: 'norm' });
/** The last tokens, one by one. The caches with groups differ from it. */
const v4Window = (c: Config, bits: number): Cache => ({
  ...{ kind: 'kv', from: ['attn.wkv'], numbers: c.head_dim, bits, tokens: 1, window: c.sliding_window, reads: Infinity },
  ops: 4 * c.num_attention_heads * c.head_dim,
});
/** Keys of an index with 4 bits, and one scale of 8 bits for 32 of them. */
const v4Index = (c: Config): Cache => ({
  ...{ kind: 'index', from: [], numbers: c.index_head_dim, bits: 4 * c.index_head_dim + 8 * Math.ceil(c.index_head_dim / 32) },
  ...{ tokens: 1, window: Infinity, reads: Infinity, selects: c.index_topk, ops: 2 * c.index_n_heads * c.index_head_dim },
});
const v4Sizes = (layer: number, c: Config): Record<string, number> => {
  const { hidden_size: hidden, head_dim: head, index_head_dim: key } = c,
    // Groups of 4 overlap in V4, so each token has a part in two of them.
    groups = c.compress_ratios[layer] === 4 ? 2 : 1;
  return {
    'attn.wq_a': c.q_lora_rank * hidden,
    'attn.wq_b': c.num_attention_heads * head * c.q_lora_rank,
    'attn.wkv': head * hidden,
    'attn.wo_a': c.o_lora_rank * c.num_attention_heads * head,
    'attn.wo_b': hidden * c.o_groups * c.o_lora_rank,
    'attn.compressor.wkv': groups * head * hidden,
    'attn.indexer.compressor.wkv': groups * key * hidden,
    'attn.indexer.wk': key * head,
    'attn.indexer.wq_b': c.index_n_heads * key * c.q_lora_rank,
  };
};
/** V4 was trained with 8-bit keys and values, except for the numbers with the position, and one scale of 8 bits for 64 of them. */
function v4Caches(layer: number, c: Config): Cache[] {
  const ratio: number = c.compress_ratios[layer],
    plain = c.head_dim - c.qk_rope_head_dim,
    recent = v4Window(c, 8 * plain + 8 * Math.ceil(plain / 64) + 16 * c.qk_rope_head_dim),
    groups: Cache = { ...recent, from: ['attn.compressor.wkv'], tokens: ratio, window: Infinity };
  if (!ratio) return [recent];
  if (ratio !== 4) return [recent, groups];
  return [recent, { ...groups, reads: c.index_topk }, { ...v4Index(c), from: ['attn.indexer.compressor.wkv'], tokens: ratio }];
}
/**
 * In V4.1, only a few layers compress older tokens, and the layers after them use the same entries. Some layers select from them
 * with an index, and the ones after them use the selection. What a step has read already does not count again. It was trained
 * with one scale of 8 bits for 32 numbers of 8 bits, or for 16 numbers of 4 bits in the compressed entries.
 */
function v41Caches(layer: number, c: Config): Cache[] {
  const ratio: number = c.compress_ratios[layer],
    own = c.kv_source_layer_ids.includes(layer),
    recent = v4Window(c, 8 * c.head_dim + 8 * Math.ceil(c.head_dim / 32)),
    older = { tokens: ratio, ...(own ? {} : { from: ['attn.wkv'], numbers: 0, bits: 0 }) },
    // From one layer on, the index compares only with the best blocks of that layer.
    blocks = c.candidate_source_layer_id >= 0 && layer > c.candidate_source_layer_id,
    out = [recent];
  if (!ratio) return out;
  out.push({
    ...{ ...recent, from: ['attn.compressor.wkv'], bits: 4 * c.head_dim + 8 * Math.ceil(c.head_dim / 16), window: Infinity },
    ...{ reads: c.index_topk, ...older },
  });
  if (c.index_source_layer_ids.includes(layer))
    out.push({
      ...{ ...v4Index(c), from: ['attn.indexer.wk'], reads: blocks ? c.candidate_topk_blocks * c.candidate_block_size : Infinity },
      ...older,
    });
  return out;
}
const V4: Pick<Adapter, 'attention' | 'sizes' | 'experts' | 'stack' | 'embedding' | 'output' | 'draft'> = {
  ...{ attention: 'Compressed, sparse', sizes: v4Sizes, experts: c => c.n_routed_experts },
  ...{ stack: 'layers', embedding: 'embed', output: 'head', draft: /^mtp\./ },
};

/**
 * Most layers of Qwen3-Next and Qwen3.5 have linear attention. They do not keep the keys and values of earlier tokens, but a
 * matrix for each head, and every token changes it. This state has the same size for any number of tokens. A convolution over the
 * last tokens comes before it. The other layers have normal attention, whose queries come from the same matrix as a gate.
 */
export const LINEAR_DEFAULTS = {
  ...{ linear_conv_kernel_dim: 4, linear_key_head_dim: 128, linear_value_head_dim: 128 },
  ...{ linear_num_key_heads: 16, linear_num_value_heads: 32, full_attention_interval: 4 },
  // Without this field, vLLM keeps the state with the type of the model. Transformers always uses 32 bits.
  mamba_ssm_dtype: 'bfloat16',
};
const isLinear = (layer: number, c: Config): boolean => c.layer_types[layer] === 'linear_attention',
  STATE_BITS: Record<string, number> = { float32: 32, float16: 16, bfloat16: 16 },
  LINEAR: Modules = {
    ...all('linear_attn.', ['conv1d', 'out_proj'], 'attention'),
    ...all('linear_attn.', ['norm', 'A_log', 'dt_bias'], 'norm'),
  },
  /** Qwen3-Next has one matrix for the first four of these, and one for the last two. */
  JOINT: Modules = { ...LINEAR, 'linear_attn.in_proj_qkvz': 'cache', 'linear_attn.in_proj_ba': 'attention' },
  SPLIT: Modules = {
    ...LINEAR,
    'linear_attn.in_proj_qkv': 'cache',
    ...all('linear_attn.', ['in_proj_z', 'in_proj_a', 'in_proj_b'], 'attention'),
  };
const hybridLayer = (linear: Modules, layer: number, c: Config, dense: boolean): Modules[] => {
  const rest: Modules = { ...NORMS, ...(isLinear(layer, c) ? linear : { ...ATTENTION, ...QK_NORMS }) };
  return dense
    ? [{ ...rest, ...MLP }]
    : experts(
        { ...rest, ...all('mlp.shared_expert.', GATED, 'mlp'), 'mlp.shared_expert_gate': 'mlp' },
        'mlp.gate',
        ['mlp.experts.*.', GATED],
        ['mlp.experts.', ['gate_up_proj', 'down_proj']],
        ['mlp.switch_mlp.', GATED],
      );
};
/** `from` is the matrix that makes the keys and values. */
const hybridCaches =
  (from: string) =>
  (layer: number, c: Config): Cache[] | null => {
    if (!isLinear(layer, c)) return null;
    const state = c.linear_num_value_heads * c.linear_key_head_dim * c.linear_value_head_dim,
      token = 2 * c.linear_num_key_heads * c.linear_key_head_dim + c.linear_num_value_heads * c.linear_value_head_dim,
      base = { kind: 'state' as const, from: [`linear_attn.${from}`], tokens: 1 };
    return [
      // A step has to read the state, but not to write it: engines can collect the changes of several tokens first. Each token
      // multiplies the state with its key, adds its change, and multiplies the state with its query.
      { ...base, numbers: state, bits: STATE_BITS[c.mamba_ssm_dtype] * state, window: 2, reads: 1, ops: 6 * state },
      // The last inputs of the convolution. Its operations belong to the weights.
      { ...base, numbers: token, bits: 16 * token, window: c.linear_conv_kernel_dim, reads: Infinity, ops: 0 },
    ];
  };
const hybridSizes = (_: number, c: Config): Record<string, number> => {
  const hidden = c.hidden_size,
    heads = c.linear_num_value_heads,
    values = heads * c.linear_value_head_dim,
    token = 2 * c.linear_num_key_heads * c.linear_key_head_dim + values;
  return {
    'linear_attn.in_proj_qkvz': (token + values) * hidden,
    'linear_attn.in_proj_qkv': token * hidden,
    'linear_attn.in_proj_z': values * hidden,
    'linear_attn.in_proj_ba': 2 * heads * hidden,
    'linear_attn.in_proj_a': heads * hidden,
    'linear_attn.in_proj_b': heads * hidden,
    'linear_attn.conv1d': token * c.linear_conv_kernel_dim,
    'linear_attn.out_proj': values * hidden,
    'self_attn.q_proj': 2 * c.num_attention_heads * c.head_dim * hidden,
  };
};
const HYBRID: Pick<Adapter, 'linear' | 'sizes' | 'draft' | keyof typeof LIKE_LLAMA> = {
    ...LIKE_LLAMA,
    linear: (layer, c) => (layer + 1) % c.full_attention_interval !== 0,
    ...{ sizes: hybridSizes, draft: /^mtp\./ },
  },
  QWEN35: Adapter = {
    ...HYBRID,
    defaults: defaults(4096, 32, 16, 4, 256, 32_768, LINEAR_DEFAULTS),
    language: config => config.text_config ?? config,
    caches: hybridCaches('in_proj_qkv'),
    layer: (layer, c) => hybridLayer(SPLIT, layer, c, true),
    idle: /^((model\.)?visual|vision_tower)\./,
  },
  QWEN35_MOE: Adapter = {
    ...QWEN35,
    defaults: defaults(2048, 40, 16, 2, 256, 32_768, { ...LINEAR_DEFAULTS, num_experts: 256, num_experts_per_tok: 8 }),
    experts: c => c.num_experts,
    layer: (layer, c) => hybridLayer(SPLIT, layer, c, false),
  };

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
  DEEPSEEK_V3: Adapter = {
    ...LIKE_LLAMA,
    defaults: defaults(7168, 61, 128, null, null, 4096, LATENT_DEFAULTS),
    attention: 'Multi-head latent',
    headDim: c => c.qk_nope_head_dim + c.qk_rope_head_dim,
    caches: (_, c) => [latentCache(c)],
    sizes: latentSizes,
    experts: c => c.n_routed_experts,
    drafts,
    layer: (layer, c) => latent(c, false).flatMap(x => deepseekLayer(x, isDense(layer, c))),
  },
  DEEPSEEK_V32: Adapter = {
    ...DEEPSEEK_V3,
    defaults: defaults(7168, 61, 128, null, null, 163_840, { ...LATENT_DEFAULTS, ...SPARSE_DEFAULTS }),
    attention: 'Multi-head latent, sparse',
    caches: (_, c) => [latentCache(c, c.index_topk), indexCache(c)],
    layer: (layer, c) => latent(c, true).flatMap(x => deepseekLayer(x, isDense(layer, c))),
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
      denseQwen(layer, c)
        ? [QWEN3]
        : experts({ ...NORMS, ...ATTENTION, ...QK_NORMS }, 'mlp.gate', ['mlp.experts.*.', GATED], ['mlp.switch_mlp.', GATED]),
  },
  qwen3_next: {
    ...HYBRID,
    defaults: defaults(2048, 48, 16, 2, 256, 32_768, {
      ...LINEAR_DEFAULTS,
      ...{ num_experts: 512, num_experts_per_tok: 10, decoder_sparse_step: 1, mlp_only_layers: null },
    }),
    caches: hybridCaches('in_proj_qkvz'),
    experts: c => c.num_experts,
    layer: (layer, c) => hybridLayer(JOINT, layer, c, denseQwen(layer, c)),
  },
  qwen3_5: QWEN35,
  qwen3_5_text: QWEN35,
  qwen3_5_moe: QWEN35_MOE,
  qwen3_5_moe_text: QWEN35_MOE,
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
    layer: (layer, c) => deepseekLayer({ ...ATTENTION, ...(c.use_qk_norm ? QK_NORMS : {}) }, isDense(layer, c)),
  },
  deepseek_v3: DEEPSEEK_V3,
  kimi_k2: DEEPSEEK_V3,
  kimi_k25: { ...DEEPSEEK_V3, language: config => config.text_config ?? {}, idle: /^(vision_tower|mm_projector)\./ },
  deepseek_v32: DEEPSEEK_V32,
  glm4_moe_lite: {
    ...DEEPSEEK_V3,
    defaults: defaults(2048, 47, 20, null, null, 202_752, {
      ...{ num_experts_per_tok: 4, first_k_dense_replace: 1, n_routed_experts: 64 },
      ...{ kv_lora_rank: 512, q_lora_rank: 768, qk_rope_head_dim: 64, qk_nope_head_dim: 192, v_head_dim: 256 },
    }),
  },
  glm_moe_dsa: {
    ...DEEPSEEK_V32,
    defaults: defaults(6144, 78, 64, null, null, 202_752, {
      ...{ ...LATENT_DEFAULTS, ...SPARSE_DEFAULTS, index_n_heads: 32, index_skip_topk_offset: 2, index_topk_freq: 1 },
      ...{ q_lora_rank: 2048, qk_nope_head_dim: 192, v_head_dim: 256 },
    }),
    caches: (layer, c) => [latentCache(c, c.index_topk), ...(selects(layer, c) ? [indexCache(c)] : [])],
    layer: (layer, c) => latent(c, selects(layer, c)).flatMap(x => deepseekLayer(x, isDense(layer, c))),
  },
  deepseek_v4: {
    ...V4,
    defaults: defaults(4096, 43, 64, 1, 512, 1_048_576, {
      ...{ q_lora_rank: 1024, o_lora_rank: 1024, o_groups: 8, qk_rope_head_dim: 64, sliding_window: 128 },
      ...{ n_routed_experts: 256, num_experts_per_tok: 6, num_hash_layers: 3 },
      ...{ index_n_heads: 64, index_head_dim: 128, index_topk: 512 },
    }),
    needs: ['compress_ratios'],
    caches: v4Caches,
    layer: (layer, c) => {
      const ratio = c.compress_ratios[layer],
        [older, keys] = ['attn.compressor.', 'attn.indexer.compressor.'];
      return [
        {
          ...V4_LAYER,
          ...(ratio ? { ...compressor(older), [`${older}ape`]: 'norm' } : {}),
          ...(ratio === 4 ? { ...compressor(keys), [`${keys}ape`]: 'norm', ...V4_INDEX } : {}),
          // In the first layers, a table states the experts for each token.
          ...(layer < c.num_hash_layers ? { 'ffn.gate.tid2eid': 'idle' } : {}),
        },
      ];
    },
    outside: { norm: 'norm', hc_head_fn: 'head', hc_head_base: 'norm', hc_head_scale: 'norm' },
  },
  deepseek_v41: {
    ...V4,
    // Transformers does not have this model, so nobody states default values.
    defaults: { tie_word_embeddings: false },
    needs: [
      ...['hidden_size', 'num_hidden_layers', 'num_attention_heads', 'head_dim', 'max_position_embeddings', 'sliding_window'],
      ...['q_lora_rank', 'o_lora_rank', 'o_groups', 'n_routed_experts', 'num_experts_per_tok', 'compress_ratios'],
      ...['kv_source_layer_ids', 'index_source_layer_ids', 'index_n_heads', 'index_head_dim', 'index_topk'],
      ...['candidate_source_layer_id', 'candidate_topk_blocks', 'candidate_block_size', 'engram_layer_ids'],
    ],
    language: config => config.text_config ?? {},
    caches: v41Caches,
    layer: (layer, c) => {
      const { 'attn.compressor.wgate': gate, ...plain } = compressor('attn.compressor.');
      return [
        {
          ...{ ...V4_LAYER, 'ffn.gate.bias_vl': 'mlp' },
          ...(c.kv_source_layer_ids.includes(layer)
            ? {
                ...plain,
                ...(c.compress_ratios[layer] > 1 ? { 'attn.compressor.wgate': gate } : {}),
                ...{ 'attn.indexer.wk': 'cache', 'attn.indexer.k_norm': 'norm' },
              }
            : {}),
          ...(c.index_source_layer_ids.includes(layer) ? V4_INDEX : {}),
          // Rows of a large table for the last words of the text, chosen by their hash.
          ...(c.engram_layer_ids.includes(layer)
            ? { 'engram.embed': 'table', 'engram.wkv': 'mlp', ...all('engram.', ['q_weight', 'k_weight'], 'norm') }
            : {}),
        },
      ];
    },
    outside: { norm: 'norm' },
    idle: /^(vision|aligner)\.|^image_(start|end|newline)$/,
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

/** The attention of each layer, with the names that configs use. */
function layerTypes(a: Adapter, c: Config): string[] | string {
  const layers: number = c.num_hidden_layers,
    size = a.window?.(c) ?? null,
    known = ['full_attention', ...(a.window ? ['sliding_attention'] : []), ...(a.linear ? ['linear_attention'] : [])],
    types: string[] =
      ((a.window || a.linear) && !a.fixed && c.layer_types) ||
      Array.from({ length: layers }, (_, i) =>
        a.linear?.(i, c) ? 'linear_attention' : size !== null && a.slides?.(i, c) ? 'sliding_attention' : 'full_attention',
      );
  if (types.length !== layers) return `config.json lists the types of ${types.length} layers, but describes ${layers}.`;
  for (const t of types) {
    if (!known.includes(t)) return `Layers of the type ${t} are not supported.`;
    if (t === 'sliding_attention' && !size) return 'config.json lists layers with a sliding window, but does not state its size.';
  }
  return types;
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
    headDim: number = a.headDim?.(c) ?? c.head_dim ?? hidden / heads,
    output = a.output ?? 'lm_head',
    // Files with several models state this for all of them, or only for the language model.
    tied: boolean = language.tie_word_embeddings || (m.config.tie_word_embeddings ?? a.defaults.tie_word_embeddings),
    moe = a.experts ? { total: a.experts(c), used: c.num_experts_per_tok as number } : null,
    drafts = a.drafts?.(c) ?? 0;
  for (const field of a.needs ?? []) if (c[field] === undefined) return `config.json does not state ${field}.`;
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
    else if (a.draft?.test(t.name)) roles.set(t.name, 'draft');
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
  const types = layerTypes(a, c);
  if (typeof types === 'string') return types;
  c.layer_types = types;
  if (a.linear && !Object.hasOwn(STATE_BITS, c.mamba_ssm_dtype))
    return `config.json asks for a state of the type ${c.mamba_ssm_dtype}, which is not supported.`;

  const embedding = outside.get(a.embedding)?.find(x => x.t.params)?.t.params ?? 0,
    vocab: number = c.vocab_size ?? Math.floor(embedding / hidden),
    /** The numbers that decide the size of the cache and the work of the attention must agree with the matrices. */
    sizes = new Map([
      [a.embedding, vocab * hidden],
      [output, vocab * hidden],
      ['self_attn.q_proj', heads * headDim * hidden],
      ['self_attn.k_proj', kvHeads * headDim * hidden],
      ['self_attn.v_proj', kvHeads * headDim * hidden],
      ['self_attn.gate_proj', heads * headDim * hidden],
      ['self_attn.qkvg_proj', 2 * (heads + kvHeads) * headDim * hidden],
      ['attn.c_attn', (heads + 2 * kvHeads) * headDim * hidden],
    ]),
    caches: Cache[][] = [];
  /** Gives the tensors their roles, or says what does not fit. */
  const assign = (found: Found, designs: Modules[], where = '', layer = -1): string | null => {
    const misfits = (d: Modules) => [...[...found.keys()].filter(k => !Object.hasOwn(d, k)), ...Object.keys(d).filter(k => !found.has(k))],
      design = designs.map(d => ({ d, wrong: misfits(d) })).sort((x, y) => x.wrong.length - y.wrong.length)[0],
      [wrong] = design.wrong;
    if (wrong !== undefined)
      return found.has(wrong)
        ? `${found.get(wrong)![0].t.name} is not part of the architecture ${type}.`
        : `The files have no ${wrong}${where}.`;
    const special = layer < 0 ? {} : (a.sizes?.(layer, c) ?? {});
    for (const [module, list] of found) {
      const role = design.d[module],
        weights = list.filter(x => x.t.params && x.part !== 'bias').map(x => x.t),
        stacked = role === 'experts' && !module.includes('*'),
        have = stacked ? weights.reduce((sum, t) => sum + t.shape[0], 0) : weights.length,
        want = role === 'experts' ? moe!.total : 1;
      // Tables of indices have no weights.
      if (have !== want && (have || role !== 'idle')) return `The files have ${have} of ${module}${where} instead of ${want}.`;
      const size = special[module] ?? sizes.get(module);
      if (size !== undefined && weights[0].params !== size)
        return `${weights[0].name} has ${n(weights[0].params!)} weights, but config.json describes ${n(size)}.`;
      for (const { t } of list) roles.set(t.name, role === 'cache' && t !== weights[0] ? 'attention' : role);
    }
    if (layer >= 0)
      caches[layer] = a.caches?.(layer, c) ?? [
        {
          kind: 'kv',
          from: [...found.keys()].filter(k => design.d[k] === 'cache'),
          ...{ numbers: 2 * kvHeads * headDim, tokens: 1, reads: Infinity, ops: 4 * heads * headDim },
          window: types[layer] === 'sliding_attention' ? a.window!(c)! : Infinity,
        },
      ];
    return null;
  };
  const untied: Modules = { ...a.outside, [a.embedding]: 'idle', [output]: 'head' },
    shared: Modules = { ...a.outside, [a.embedding]: 'head' };
  // Some files of tied models also contain the output layer. Nobody needs this copy.
  let reason = assign(outside, tied ? [shared, { ...shared, [output]: 'unused' }] : [untied]);
  for (let i = 0; i < layers && !reason; i++) reason = assign(inside[i] ?? new Map(), a.layer(i, c), ` for layer ${i}`, i);
  if (reason) return reason;
  const usual = kvHeads === 1 && heads > 1 ? 'Multi-query' : kvHeads < heads ? 'Grouped-query' : 'Multi-head';
  return {
    ...{ layers, hidden, heads, headDim, vocab, moe, tied, roles, caches },
    attention: a.attention ?? (types.includes('linear_attention') ? `Linear and ${usual.toLowerCase()}` : usual),
    kvHeads: a.caches && !a.linear ? null : kvHeads,
    maxContext: c.max_position_embeddings,
    // A state depends on all earlier tokens.
    windows: caches.map(layer => Math.max(...layer.map(x => (x.kind === 'state' ? Infinity : x.window)))),
  };
}
