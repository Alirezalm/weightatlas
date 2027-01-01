/**
 * One layer of a model as a diagram: the steps that the data passes, in their order. The order follows the models of Hugging
 * Face Transformers 5.27.1, and for DeepSeek V4 and V4.1 the code of the authors. If a layer has any other parts, there is no
 * diagram.
 */
import { architecture, LINEAR_DEFAULTS, type Architecture, type Role } from './arch.ts';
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
  lanes: Lanes;
}
type Lanes = [first: number, end: number];
/** A part of the layer whose result is added to its input. */
export interface Branch {
  title: string;
  facts: string[];
  before: Step[];
  lanes: number;
  rows: Step[][];
  /** What happens to the result before the input is added. */
  after: Step[];
}
export interface LayerDiagram {
  layer: number;
  layers: number;
  /** All layers with the same steps, sizes and caches. */
  same: number[];
  /** What the steps do not show. */
  note: string | null;
  /** The attention and the feed-forward part. Something else can come before them. */
  branches: Branch[];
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
  },
  activationOf = (config: Record<string, any>): string => {
    const stated: string | undefined = config.hidden_activation ?? config.hidden_act ?? config.activation_function;
    return stated ? (ACTIVATIONS[stated] ?? stated) : 'Activation function';
  },
  ROTARY = 'Rotary position embedding',
  ATTENTION = 'Scaled dot-product attention';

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

/** What the parts of a layer are drawn with. */
interface Kit {
  a: Architecture;
  config: Record<string, any>;
  layer: number;
  normName: string;
  /** The modules that no step has used yet. */
  left: Modules;
  has: (...names: string[]) => boolean;
  /**
   * Uses up a module. One side of its matrix is known, by default the hidden size, so the number of weights states the other
   * one. `each` is the number of matrices that are stored in one tensor.
   */
  use: (module: string, label: string, side: 'in' | 'out' | 'norm', lanes: Lanes, known?: number, each?: number) => Step;
}
const plain = (label: string, lanes: Lanes): Step => ({ label, module: null, tensor: null, size: null, lanes }),
  headsOf = (a: Architecture) => `${n(a.heads)} heads of size ${n(a.headDim)}`;

type Rows = Pick<Branch, 'facts' | 'lanes' | 'rows' | 'after'>;

/** Keys and values for every token, in heads. Null if a step is missing. */
function headAttention({ a, config, layer, normName, has, use }: Kit): Rows | null {
  const joint = has('attn.c_attn'),
    fused = has('self_attn.qkvg_proj'),
    gated = fused || has('self_attn.gate_proj'),
    needed = joint ? ['attn.c_proj'] : [...(fused ? [] : ['q', 'k', 'v'].map(x => `self_attn.${x}_proj`)), 'self_attn.o_proj'],
    window = a.windows[layer],
    kvHeads = a.kvHeads;
  if (!has(...needed) || kvHeads === null) return null;
  const lanes = gated ? 4 : 3,
    rows = joint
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
          ];
  if (gated) rows.push([plain(normName, [0, 1]), plain(normName, [1, 2]), plain('Sigmoid', [3, 4])]);
  else if (has('self_attn.q_norm', 'self_attn.k_norm'))
    rows.push([use('self_attn.q_norm', normName, 'norm', [0, 1]), use('self_attn.k_norm', normName, 'norm', [1, 2])]);
  // GPT-2 adds the position to the input of the first layer instead. Muse Spark leaves it out in every fourth layer.
  const thetas: number[] | undefined = config.layer_rope_theta,
    rotary = gated ? (thetas ? thetas[layer] !== 0 : (a.layers - 1 - layer) % 4 !== 0) : !joint;
  if (rotary) rows.push([plain(ROTARY, [0, 2])]);
  rows.push([plain(ATTENTION, [0, 3])]);
  if (gated) rows.push([plain(normName, [0, 3])], [plain('Multiply', [0, 4])]);
  rows.push([use(joint ? 'attn.c_proj' : 'self_attn.o_proj', 'Output', 'in', [0, lanes])]);
  return {
    lanes,
    rows,
    after: [],
    facts: [
      headsOf(a),
      ...(kvHeads < a.heads ? [`${n(kvHeads)} ${kvHeads === 1 ? 'head' : 'heads'} for keys and values`] : []),
      Number.isFinite(window) ? `sees the last ${n(window)} tokens` : 'sees all earlier tokens',
    ],
  };
}

/** The full attention of Qwen3-Next and Qwen3.5: one matrix makes the queries and a gate for the result. */
function gatedAttention({ a, normName, has, use }: Kit): Rows | null {
  const p = 'self_attn.',
    kvHeads = a.kvHeads;
  if (!has(...['q_proj', 'k_proj', 'v_proj', 'o_proj', 'q_norm', 'k_norm'].map(x => p + x)) || kvHeads === null) return null;
  return {
    lanes: 4,
    rows: [
      [
        use(`${p}q_proj`, 'Gate and queries', 'out', [0, 2]),
        use(`${p}k_proj`, 'Keys', 'out', [2, 3]),
        use(`${p}v_proj`, 'Values', 'out', [3, 4]),
      ],
      [plain('Sigmoid', [0, 1]), use(`${p}q_norm`, normName, 'norm', [1, 2]), use(`${p}k_norm`, normName, 'norm', [2, 3])],
      [plain(ROTARY, [1, 3])],
      [plain(ATTENTION, [1, 4])],
      [plain('Multiply', [0, 4])],
      [use(`${p}o_proj`, 'Output', 'in', [0, 4])],
    ],
    after: [],
    facts: [headsOf(a), `${n(kvHeads)} heads for keys and values`, 'sees all earlier tokens'],
  };
}

/** Linear attention of Qwen3-Next and Qwen3.5: every token changes a matrix for each head, and reads its result from it. */
function linearAttention({ config, normName, has, use }: Kit): Rows | null {
  const p = 'linear_attn.',
    // Qwen3-Next has one matrix where Qwen3.5 has two.
    joint = has(`${p}in_proj_qkvz`, `${p}in_proj_ba`);
  if (!joint && !has(...['in_proj_qkv', 'in_proj_z', 'in_proj_a', 'in_proj_b'].map(x => p + x))) return null;
  if (!has(...['conv1d', 'norm', 'out_proj'].map(x => p + x))) return null;
  const rates = joint ? 1 : 2,
    all: Lanes = [0, rates + 4],
    inputs: Lanes = [rates, rates + 3],
    gate: Lanes = [rates + 3, rates + 4],
    c = { ...LINEAR_DEFAULTS, ...config },
    tokens: number = c.linear_conv_kernel_dim,
    convolution = use(`${p}conv1d`, `Convolution over ${n(tokens)} tokens`, 'out', inputs, tokens),
    numbers = convolution.size![1];
  return {
    lanes: all[1],
    rows: [
      joint
        ? [
            use(`${p}in_proj_ba`, 'Decay and learning rate', 'out', [0, 1]),
            use(`${p}in_proj_qkvz`, 'Queries, keys, values and gate', 'out', [1, 5]),
          ]
        : [
            use(`${p}in_proj_a`, 'Decay', 'out', [0, 1]),
            use(`${p}in_proj_b`, 'Learning rate', 'out', [1, 2]),
            use(`${p}in_proj_qkv`, 'Queries, keys and values', 'out', inputs),
            use(`${p}in_proj_z`, 'Gate', 'out', gate),
          ],
      // Each number has its own weights for the last tokens.
      [{ ...convolution, size: [numbers, numbers] }, plain('SiLU', gate)],
      [plain(activationOf(config), inputs)],
      [plain('Queries and keys to length 1', [rates, rates + 2])],
      [plain('Update the state, then multiply it with the queries', [0, rates + 3])],
      [use(`${p}norm`, normName, 'norm', [0, rates + 3])],
      [plain('Multiply', all)],
      [use(`${p}out_proj`, 'Output', 'in', all)],
    ],
    after: [],
    facts: [
      `${n(c.linear_num_value_heads)} heads, each with a state of ${n(c.linear_key_head_dim)} × ${n(c.linear_value_head_dim)} numbers`,
      'the state depends on all earlier tokens and does not grow',
    ],
  };
}

/** Keys and values of all heads from one short vector, as in DeepSeek V3. An index can select the tokens. */
function latentAttention({ a, layer, normName, left, has, use }: Kit): Rows | null {
  const p = 'self_attn.',
    // MLX files have one matrix that brings the queries to the size of the short vector, and one for the result.
    short = has(`${p}embed_q`, `${p}unembed_out`),
    twice = has(`${p}q_a_proj`, `${p}q_a_layernorm`, `${p}q_b_proj`),
    index = has(...['wk', 'k_norm', 'wq_b', 'weights_proj'].map(x => `${p}indexer.${x}`)),
    [cache] = a.caches[layer],
    sparse = Number.isFinite(cache.reads);
  if (!has(`${p}kv_a_proj_with_mqa`, `${p}kv_a_layernorm`, `${p}o_proj`) || !(short || has(`${p}kv_b_proj`))) return null;
  if (!(twice || has(`${p}q_proj`)) || (index && !(twice && sparse))) return null;
  const lanes = index ? 5 : 2,
    query: Lanes = [1, index ? 3 : 2],
    rank = left.get(`${p}kv_a_layernorm`)!.t.params!,
    queryRank = twice ? left.get(`${p}q_a_layernorm`)!.t.params! : a.hidden,
    rows = [
      [
        use(`${p}kv_a_proj_with_mqa`, 'Compressed keys and values', 'out', [0, 1]),
        ...(twice ? [use(`${p}q_a_proj`, 'Compressed queries', 'out', query)] : []),
        ...(index
          ? [
              use(`${p}indexer.wk`, 'Keys of the index', 'out', [3, 4]),
              use(`${p}indexer.weights_proj`, 'Weights of its heads', 'out', [4, 5]),
            ]
          : []),
      ],
      [
        use(`${p}kv_a_layernorm`, normName, 'norm', [0, 1]),
        ...(twice ? [use(`${p}q_a_layernorm`, normName, 'norm', query)] : []),
        ...(index ? [use(`${p}indexer.k_norm`, 'LayerNorm', 'norm', [3, 4])] : []),
      ],
      [
        ...(short ? [] : [use(`${p}kv_b_proj`, 'Keys and values', 'out', [0, 1], rank)]),
        use(twice ? `${p}q_b_proj` : `${p}q_proj`, 'Queries', 'out', [1, 2], queryRank),
        ...(index ? [use(`${p}indexer.wq_b`, 'Queries of the index', 'out', [2, 3], queryRank)] : []),
      ],
      [plain(ROTARY, [0, 2]), ...(index ? [plain(ROTARY, [2, 4])] : [])],
    ];
  if (short) rows.push([use(`${p}embed_q`, 'Queries for the compressed keys', 'in', [1, 2], rank, a.heads)]);
  if (index) rows.push([plain(`Select ${n(cache.reads)} earlier tokens`, [2, 5])]);
  else if (sparse) {
    const source = a.caches.findLastIndex((x, i) => i < layer && x.some(c => c.kind === 'index'));
    rows.push([plain(`Use the ${n(cache.reads)} tokens that layer ${source} has selected`, [0, 2])]);
  }
  rows.push([plain(ATTENTION, [0, lanes])]);
  if (short) rows.push([use(`${p}unembed_out`, 'Values', 'out', [0, lanes], rank, a.heads)]);
  rows.push([use(`${p}o_proj`, 'Output', 'in', [0, lanes])]);
  return {
    ...{ lanes, rows, after: [] },
    facts: [
      headsOf(a),
      `the cache holds ${n(cache.numbers)} numbers for each token`,
      sparse ? `sees up to ${n(cache.reads)} of all earlier tokens` : 'sees all earlier tokens',
    ],
  };
}

/** DeepSeek V4 and V4.1: the last tokens one by one, and all earlier ones in groups. An index can select some of the groups. */
function compressedAttention({ a, config, layer, normName, left, has, use }: Kit): Rows | null {
  const p = 'attn.',
    ratio: number = config.compress_ratios[layer],
    own = has(`${p}compressor.wkv`, `${p}compressor.norm`),
    pooled = has(`${p}compressor.wgate`),
    index = has(`${p}indexer.wq_b`, `${p}indexer.weights_proj`),
    // In V4, the index has a compressor of its own. In V4.1, its keys are made from the compressed keys and values.
    separate = has(...['wkv', 'wgate', 'norm'].map(x => `${p}indexer.compressor.${x}`)),
    derived = has(`${p}indexer.wk`, `${p}indexer.k_norm`),
    [recent, older] = a.caches[layer],
    source = (kind: 'numbers' | 'index') =>
      a.caches.findLastIndex((x, i) => i <= layer && x.some((c, k) => (kind === 'index' ? c.kind === kind : k === 1 && c.numbers > 0)));
  if (!has(...['wkv', 'kv_norm', 'wq_a', 'q_norm', 'wq_b', 'wo_a', 'wo_b'].map(x => p + x))) return null;
  let lanes = 0;
  const take = (count: number): Lanes => [lanes, (lanes += count)],
    half = ([first, end]: Lanes, second: boolean): Lanes => (second ? [first + 1, end] : [first, first + 1]),
    window = take(1),
    groups = own ? take(pooled || derived ? 2 : 1) : null,
    keys = separate ? take(2) : derived ? half(groups!, true) : null,
    weights = index ? take(1) : null,
    indexQuery = index ? take(1) : null,
    query = take(1),
    queries: Lanes = [indexQuery?.[0] ?? query[0], query[1]],
    all: Lanes = [0, lanes],
    rank = left.get(`${p}q_norm`)!.t.params!,
    // The groups of 4 overlap in V4, so an entry has twice the size before its tokens are added up.
    tokens = own ? (ratio * left.get(`${p}compressor.wkv`)!.t.params!) / a.hidden / a.headDim : 0,
    entries = `${ratio > 1 ? `groups of ${n(ratio)} tokens` : 'earlier tokens'}`,
    rows: Step[][] = [
      [
        use(`${p}wkv`, 'Keys and values', 'out', window),
        ...(own
          ? [
              use(
                `${p}compressor.wkv`,
                `Keys and values ${pooled ? 'to group' : 'of earlier tokens'}`,
                'out',
                pooled ? half(groups!, false) : groups!,
              ),
            ]
          : []),
        ...(pooled ? [use(`${p}compressor.wgate`, 'Weights of the tokens', 'out', half(groups!, true))] : []),
        ...(separate
          ? [
              use(`${p}indexer.compressor.wkv`, 'Keys of the index', 'out', half(keys!, false)),
              use(`${p}indexer.compressor.wgate`, 'Weights of the tokens', 'out', half(keys!, true)),
            ]
          : []),
        ...(index ? [use(`${p}indexer.weights_proj`, 'Weights of its heads', 'out', weights!)] : []),
        use(`${p}wq_a`, 'Compressed queries', 'out', queries),
      ],
      [
        use(`${p}kv_norm`, normName, 'norm', window),
        ...(pooled ? [plain(`Weighted sum of ${n(tokens)} tokens`, groups!)] : []),
        ...(separate ? [plain(`Weighted sum of ${n(tokens)} tokens`, keys!)] : []),
        use(`${p}q_norm`, normName, 'norm', queries),
      ],
      [
        ...(own ? [use(`${p}compressor.norm`, normName, 'norm', groups!)] : []),
        ...(separate ? [use(`${p}indexer.compressor.norm`, normName, 'norm', keys!)] : []),
        ...(index ? [use(`${p}indexer.wq_b`, 'Queries of the index', 'out', indexQuery!, rank)] : []),
        use(`${p}wq_b`, 'Queries', 'out', query, rank),
      ],
    ];
  if (derived)
    rows.push([use(`${p}indexer.wk`, 'Keys of the index', 'out', keys!, a.headDim)], [use(`${p}indexer.k_norm`, normName, 'norm', keys!)]);
  // Only V4 has this norm. It has no weights.
  if (config.model_type === 'deepseek_v4') rows.push([plain(normName, query)]);
  rows.push([plain(ROTARY, [0, (keys ?? groups ?? window)[1]]), plain(ROTARY, queries)]);
  if (index) {
    const from = own ? '' : ` of layer ${source('numbers')}`;
    rows.push([plain(`Select ${n(older.reads)} ${entries}${from}`, [keys?.[0] ?? weights![0], indexQuery![1]])]);
  } else if (older && !own) rows.push([plain(`Use the ${n(older.reads)} ${entries} that layer ${source('index')} has selected`, [0, 2])]);
  rows.push(
    [plain(ATTENTION, all)],
    [plain(`${ROTARY}, reversed`, all)],
    [
      use(
        `${p}wo_a`,
        `Compressed output in ${n(config.o_groups)} parts`,
        'out',
        all,
        (a.heads * a.headDim) / config.o_groups,
        config.o_groups,
      ),
    ],
    [use(`${p}wo_b`, 'Output', 'in', all)],
  );
  const read = older && Number.isFinite(older.reads) ? `up to ${n(older.reads)} ` : 'all ';
  return {
    ...{ lanes, rows, after: [] },
    facts: [
      headsOf(a),
      'one vector is the key and the value for all heads',
      `sees the last ${n(recent.window)} tokens${older ? ` and ${read}${read === 'all ' || ratio > 1 ? entries : `of the ${entries}`}` : ''}`,
    ],
  };
}

/** A table in DeepSeek V4.1 with vectors for short sequences of tokens. */
function engram({ config, left, use }: Kit): Branch {
  const size = left.get('engram.embed')!.t.shape[1],
    input = left.get('engram.wkv')!.t.shape[1],
    table = use('engram.embed', 'Table', 'in', [0, 2], size),
    rows = n(input / size);
  return {
    title: 'Engram',
    facts: [`${rows} rows of a table for the last ${n(config.engram_max_ngram_size)} tokens, chosen by their hash`],
    ...{ before: [], after: [], lanes: 2 },
    rows: [
      [table],
      [use('engram.wkv', 'Keys and value', 'out', [0, 2], input)],
      [use('engram.k_weight', 'Factors for the keys', 'norm', [0, 1]), use('engram.q_weight', 'Factors for the input', 'norm', [1, 2])],
      [plain(`Sigmoid of the similarity, for each of the ${n(config.hc_mult)} copies`, [0, 2])],
      [plain('Multiply the value', [0, 2])],
    ],
  };
}

/** The feed-forward part, dense or with experts. */
function feedForward({ a, config, normName, left, has, use }: Kit, fixedExperts: boolean): Rows & { title: string } {
  const activation = activationOf(config),
    limit: number = config.swiglu_limit ?? 0,
    router = ['block_sparse_moe.gate', 'mlp.gate', 'mlp.router', 'ffn.gate'].find(x => has(x)),
    isShared = (x: string) => /\.shared_experts?\./.test(x),
    // In Qwen3-Next, a gate decides how much the shared expert counts.
    sharedGate = has('mlp.shared_expert_gate'),
    downs = [...left.keys()].filter(x => /(^|\.)(down_proj|w2)$/.test(x)),
    down = downs.find(x => !isShared(x)),
    shared = downs.find(isShared),
    // The router runs next to the experts, so it has a lane of its own.
    lanes = shared ? (sharedGate ? 6 : 5) : router ? 3 : 2,
    rows: Step[][] = [];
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
        : limit
          ? [plain(`Cut above ${limit}, ${activation}`, [lane, lane + 1]), plain(`Cut beyond ±${limit}`, [lane + 1, lane + 2])]
          : [plain(activation, [lane, lane + 1])],
      [plain('Multiply', [lane, lane + 2])],
      [use(down, 'Down', 'in', [lane, lane + 2], known, each)],
    ];
  };
  if (has('mlp.c_fc', 'mlp.c_proj'))
    rows.push([use('mlp.c_fc', 'Up', 'out', [0, 2])], [plain(activation, [0, 2])], [use('mlp.c_proj', 'Down', 'in', [0, 2])]);
  else if (down) {
    const short = has('mlp.pre_expert_proj', 'mlp.pre_expert_norm', 'mlp.post_expert_proj'),
      known = short ? left.get('mlp.pre_expert_norm')!.t.params! : a.hidden;
    // Experts are stored one by one, or all of them in one tensor.
    rows.push(...gatedRows(down, 0, known, router && left.get(down)!.count === 1 ? a.moe!.total : 1));
    if (short)
      rows.unshift(
        [use('mlp.pre_expert_proj', 'Input of the experts', 'out', [0, 2])],
        [use('mlp.pre_expert_norm', normName, 'norm', [0, 2])],
      );
    if (router) rows[0].push(use(router, 'Router', 'out', [2, 3]));
    if (shared) for (const [i, row] of gatedRows(shared, 3, a.hidden, 1).entries()) rows[i].push(...row);
    if (sharedGate) {
      rows[0].push(use('mlp.shared_expert_gate', 'Gate', 'out', [5, 6]));
      rows[1].push(plain('Sigmoid', [5, 6]));
    }
    if (has('mlp.experts.post_expert_norm')) rows.push([use('mlp.experts.post_expert_norm', normName, 'norm', [0, 2])]);
    if (router)
      rows.push([
        plain(`Sum of the ${n(a.moe!.used)} selected experts, weighted by the router`, [0, 3]),
        ...(sharedGate ? [plain('Multiply', [3, 6])] : []),
      ]);
    if (short) rows.push([use('mlp.post_expert_proj', 'Output of the experts', 'in', [0, 3])]);
    if (shared) rows.push([plain('Add', [0, lanes])]);
  }
  return {
    title: router ? 'Mixture of experts' : 'Feed-forward network',
    facts:
      router && a.moe
        ? [
            `${n(a.moe.total)} experts, one of them is drawn`,
            fixedExperts ? `a table states the ${n(a.moe.used)} experts for each token` : `${n(a.moe.used)} of them work on each token`,
            ...(shared ? ['a shared expert works on every token'] : []),
          ]
        : [],
    ...{ lanes, rows, after: [] },
  };
}

/** Numbers that belong to a step: added to the keys of a head, to the score of an expert, to the weight of a position, or to a decay. */
const BESIDE = [
  ...['linear_attn.A_log', 'linear_attn.dt_bias'],
  ...['self_attn.sinks', 'attn.attn_sink', 'attn.compressor.ape', 'attn.indexer.compressor.ape'],
  ...['mlp.gate.e_score_correction_bias', 'block_sparse_moe.e_score_correction_bias', 'ffn.gate.bias_vl'],
  ...['hc_attn_base', 'hc_attn_scale', 'hc_ffn_base', 'hc_ffn_scale'],
];

/** The steps of this layer, or a sentence with the reason why they are not known. */
export function layerDiagram(m: Model, layer: number): LayerDiagram | string {
  const a = architecture(m);
  if (typeof a === 'string') return a;
  const all = modulesByLayer(m, a),
    left = new Map(all[layer]),
    has = (...names: string[]) => names.every(x => left.has(x)),
    normName = has('ln_1') ? 'LayerNorm' : 'RMSNorm',
    config = m.config!.text_config ?? m.config!,
    use: Kit['use'] = (module, label, side, lanes, known = a.hidden, each = 1) => {
      const { t } = left.get(module)!,
        other = side === 'norm' ? t.params! : t.params! / each / known;
      left.delete(module);
      return { label, module, tensor: t, size: side === 'in' ? [other, known] : [side === 'norm' ? other : known, other], lanes };
    },
    kit: Kit = { a, config, layer, normName, left, has, use },
    norm = (module: string | null): Step[] => (module ? [use(module, normName, 'norm', [0, 1])] : []);

  // Where the norms are. The names are misleading: in Llama, the "post attention" norm comes before the feed-forward part.
  const places = [
      ['ln_1', null, 'ln_2', null],
      ['input_layernorm', 'post_attention_layernorm', 'pre_feedforward_layernorm', 'post_feedforward_layernorm'],
      // Here, the norm after the attention has no weights.
      ['input_layernorm', null, 'pre_feedforward_layernorm', 'post_feedforward_layernorm'],
      ['input_layernorm', null, 'post_attention_layernorm', null],
      ['attn_norm', null, 'ffn_norm', null],
    ].find(p => p.every(x => x === null || has(x))),
    order = `The order of the steps in ${m.config!.model_type} is not known.`;
  if (!places) return order;
  for (const x of BESIDE) left.delete(x);
  // DeepSeek V4 passes on several copies of the vector. Small matrices decide how much each one counts.
  const v41 = m.config!.model_type === 'deepseek_v41',
    copies: number = has('hc_attn_fn', 'hc_ffn_fn') ? config.hc_mult : 1,
    sum = plain(`Weighted sum of the ${n(copies)} copies`, [0, 1]),
    mix = (module: string): Step[] => (copies > 1 ? [use(module, 'Weights of the copies', 'out', [0, 1], copies * a.hidden), sum] : []);

  // Muse Spark weights the input and the result before it adds them.
  const factors = (part: string, short: string): Step[] =>
      [
        [`post_${part}_residual_gate.gate`, 'Gate for input and result'],
        [`add_${short}_alpha`, 'Factor for the input'],
        [`add_${short}_beta`, 'Factor for the result'],
      ].flatMap(([name, label]) => (has(name) ? [use(name, label, 'norm', [0, 1])] : [])),
    weightless = !places[1] && (has('self_attn.qkvg_proj') || has('self_attn.gate_proj')),
    linear = has('linear_attn.out_proj'),
    // Only the full layers of hybrid models have twice as many numbers in this matrix.
    queries = left.get('self_attn.q_proj')?.t.params === 2 * a.heads * a.headDim * a.hidden,
    attention = (
      linear
        ? linearAttention
        : has('attn.wq_a')
          ? compressedAttention
          : has('self_attn.kv_a_proj_with_mqa')
            ? latentAttention
            : queries
              ? gatedAttention
              : headAttention
    )(kit);
  if (!attention) return order;
  const forward = feedForward(
      kit,
      m.tensors.some(t => t.layer === layer && a.roles.get(t.name) === 'idle' && t.role === 'ffn.gate.tid2eid'),
    ),
    branches: Branch[] = [
      ...(has('engram.embed', 'engram.wkv', 'engram.k_weight', 'engram.q_weight') ? [engram(kit)] : []),
      {
        title: linear ? 'Linear attention' : 'Self-attention',
        ...attention,
        before: [...mix('hc_attn_fn'), ...norm(places[0])],
        after: [...(weightless ? [plain(normName, [0, 1])] : norm(places[1])), ...factors('attention', 'attn')],
      },
      { ...forward, before: [...mix('hc_ffn_fn'), ...norm(places[2])], after: [...norm(places[3]), ...factors('feedforward', 'ffn')] },
    ];
  if (left.size) return order;

  const design = (i: number) =>
      JSON.stringify([a.caches[i].map(c => Object.values(c).map(String)), [...all[i]].map(([k, { t }]) => [k, t.params]).sort()]),
    mine = design(layer),
    /** The first one with this name and purpose, because other parts of a file can use the same names. */
    outside = (names: string[], label: string, size: [number, number], roles: Role[] = ['idle', 'head']): Step[] => {
      const named = new RegExp(`(^|\\.)(${names.join('|')})(\\.weight)?$`),
        tensor = m.tensors.find(t => t.layer < 0 && roles.includes(a.roles.get(t.name)!) && named.test(t.name));
      return tensor ? [{ label, module: splitName(tensor.name)[0].split('.').at(-1)!, tensor, size, lanes: [0, 1] }] : [];
    };
  return {
    layer,
    layers: a.layers,
    same: a.caches.flatMap((_, i) => (design(i) === mine ? [i] : [])),
    note:
      copies > 1
        ? `The layers pass on ${n(copies)} copies of the vector. Each part works on a weighted sum of them, and its result is added to a mix of all copies.${v41 ? ' The weights of this sum come from the part before it.' : ''}`
        : null,
    branches,
    input: [
      ...outside(['embed_tokens', 'wte', 'embed'], 'Token embedding', [a.vocab, a.hidden]),
      ...outside(['wpe'], 'Position embedding, added', [a.maxContext, a.hidden]),
    ],
    output: [
      ...outside(['hc_head_fn'], 'Weights of the copies', [copies * a.hidden, copies], ['head']),
      ...(copies > 1 ? [sum] : []),
      ...outside(['norm', 'ln_f'], normName, [a.hidden, a.hidden], ['norm']),
      ...(a.tied
        ? outside(['embed_tokens', 'wte'], 'Output, with the weights of the embedding', [a.hidden, a.vocab])
        : outside(['lm_head', 'head'], 'Output', [a.hidden, a.vocab], ['head'])),
    ],
  };
}
