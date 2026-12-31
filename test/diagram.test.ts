/** The diagram of one layer, checked with published models against the source code of Transformers and the stated sizes. */
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { layerDiagram, type Branch, type LayerDiagram } from '../src/core/diagram.ts';
import { published, SUPPORTED } from './models/load.ts';

const diagram = async (name: string, layer = 0): Promise<LayerDiagram> => {
    const d = layerDiagram(await published(name), layer);
    assert.ok(typeof d !== 'string', `${name}: ${d}`);
    return d;
  },
  /** Everything in a branch from top to bottom, with steps side by side in one line. */
  lines = (b: Branch) =>
    [...b.before.map(x => [x]), ...b.rows, ...b.after.map(x => [x])].map(row =>
      row.map(s => [s.module ?? s.label, ...(s.size ? [s.size.join('→')] : [])].join(' ')).join(' | '),
    );

test('Qwen3 0.6B has two norms per layer, and norms for queries and keys', async () => {
  const d = await diagram('qwen3-0.6b');
  assert.deepEqual(lines(d.branches[0]), [
    'input_layernorm 1024→1024',
    'self_attn.q_proj 1024→2048 | self_attn.k_proj 1024→1024 | self_attn.v_proj 1024→1024',
    'self_attn.q_norm 128→128 | self_attn.k_norm 128→128',
    'Rotary position embedding',
    'Scaled dot-product attention',
    'self_attn.o_proj 2048→1024',
  ]);
  // The config states an intermediate size of 3072.
  assert.deepEqual(lines(d.branches[1]), [
    'post_attention_layernorm 1024→1024',
    'mlp.gate_proj 1024→3072 | mlp.up_proj 1024→3072',
    'SiLU',
    'Multiply',
    'mlp.down_proj 3072→1024',
  ]);
  assert.deepEqual(d.branches[0].facts, ['16 heads of size 128', '8 heads for keys and values', 'sees all earlier tokens']);
  assert.equal(d.same.length, 28);
  assert.deepEqual(
    [...d.input, ...d.output].map(s => [s.module, s.size!.join('→')]),
    [
      ['embed_tokens', '151936→1024'],
      ['norm', '1024→1024'],
      ['embed_tokens', '1024→151936'],
    ],
  );
});

test('Gemma has a second norm at the end of each part, and layers with two kinds of windows', async () => {
  const d = await diagram('gemma-3-1b');
  assert.deepEqual(
    d.branches.map(b => [b.before, b.after].map(x => x.map(s => s.module))),
    [
      [['input_layernorm'], ['post_attention_layernorm']],
      [['pre_feedforward_layernorm'], ['post_feedforward_layernorm']],
    ],
  );
  assert.ok(d.branches[0].facts.includes('sees the last 512 tokens'));
  assert.equal(d.same.length, 22);
  const full = await diagram('gemma-3-1b', 5);
  assert.deepEqual(full.same, [5, 11, 17, 23]);
  assert.ok(full.branches[0].facts.includes('sees all earlier tokens'));
});

test('GPT-2 has one matrix for queries, keys and values, and no gate', async () => {
  const d = await diagram('gpt2');
  assert.deepEqual(lines(d.branches[0]), ['ln_1 768→768', 'attn.c_attn 768→2304', 'Scaled dot-product attention', 'attn.c_proj 768→768']);
  assert.deepEqual(lines(d.branches[1]), ['ln_2 768→768', 'mlp.c_fc 768→3072', 'GELU (tanh)', 'mlp.c_proj 3072→768']);
  assert.equal(d.branches[0].before[0].label, 'LayerNorm');
  assert.deepEqual(
    d.input.map(s => s.module),
    ['wte', 'wpe'],
  );
});

test('experts are drawn once, however they are stored', async () => {
  // Stated by the authors: Qwen3 30B has 128 experts of size 768 and uses 8, Mixtral 8 of size 14336 and uses 2.
  for (const name of ['qwen3-30b-a3b', 'qwen3-30b-a3b-mlx-4bit', 'qwen3-30b-a3b-gptq']) {
    const [, b] = (await diagram(name)).branches,
      sizes = lines(b).map(x => x.replace(/mlp\.(experts\.\*|switch_mlp)\./g, ''));
    assert.deepEqual(sizes, [
      'post_attention_layernorm 2048→2048',
      'gate_proj 2048→768 | up_proj 2048→768 | mlp.gate 2048→128',
      'SiLU',
      'Multiply',
      'down_proj 768→2048',
      'Sum of the 8 selected experts, weighted by the router',
    ]);
    assert.deepEqual(b.facts, ['128 experts, one of them is drawn', '8 of them work on each token']);
  }
  const [, mixtral] = (await diagram('mixtral-8x7b')).branches;
  assert.equal(
    lines(mixtral)[1],
    'block_sparse_moe.experts.*.w1 4096→14336 | block_sparse_moe.experts.*.w3 4096→14336 | block_sparse_moe.gate 4096→8',
  );
  // gpt-oss has both matrices in one, and a gate of its own.
  const [, oss] = (await diagram('gpt-oss-20b')).branches;
  assert.deepEqual(lines(oss).slice(1, 4), ['mlp.experts.gate_up_proj 2880→5760 | mlp.router 2880→32', 'Swish | Add 1', 'Multiply']);
});

test('GLM-4.5 has a dense first layer, and an expert that works on every token in all others', async () => {
  // Stated by the authors in the config: 128 experts of size 1408, 8 for each token, and a dense layer of size 10944.
  const first = await diagram('glm-4.5-air'),
    second = await diagram('glm-4.5-air', 1);
  assert.deepEqual([first.same, second.same.length], [[0], 45]);
  assert.equal(first.branches[1].title, 'Feed-forward network');
  assert.equal(lines(first.branches[1])[1], 'mlp.gate_proj 4096→10944 | mlp.up_proj 4096→10944');
  assert.deepEqual(lines(second.branches[1]), [
    'post_attention_layernorm 4096→4096',
    'mlp.experts.*.gate_proj 4096→1408 | mlp.experts.*.up_proj 4096→1408 | mlp.gate 4096→128 | mlp.shared_experts.gate_proj 4096→1408 | mlp.shared_experts.up_proj 4096→1408',
    'SiLU | SiLU',
    'Multiply | Multiply',
    'mlp.experts.*.down_proj 1408→4096 | mlp.shared_experts.down_proj 1408→4096',
    'Sum of the 8 selected experts, weighted by the router',
    'Add',
  ]);
  assert.deepEqual(second.branches[1].facts, [
    '128 experts, one of them is drawn',
    '8 of them work on each token',
    'a shared expert works on every token',
  ]);
});

test('Muse Spark has a gate for the attention, and experts that work with shorter vectors', async () => {
  // From modeling_muse_spark.py. Norms without weights have no name.
  const d = await diagram('muse-spark-open'),
    norms = ['RMSNorm | RMSNorm | Sigmoid'],
    after = ['Scaled dot-product attention', 'RMSNorm', 'Multiply', 'self_attn.o_proj 8192→8192', 'RMSNorm'];
  assert.deepEqual(lines(d.branches[0]), [
    'input_layernorm 8192→8192',
    'self_attn.q_proj 8192→8192 | self_attn.k_proj 8192→1024 | self_attn.v_proj 8192→1024 | self_attn.gate_proj 8192→8192',
    ...norms,
    'Rotary position embedding',
    ...after,
    'post_attention_residual_gate.gate 8192→8192',
  ]);
  assert.deepEqual(lines(d.branches[1]), [
    'pre_feedforward_layernorm 8192→8192',
    'mlp.pre_expert_proj 8192→4096 | mlp.gate 8192→256',
    'mlp.pre_expert_norm 4096→4096',
    'mlp.experts.gate_up_proj 4096→8192',
    'SiLU',
    'Multiply',
    'mlp.experts.down_proj 4096→4096',
    'mlp.experts.post_expert_norm 4096→4096',
    'Sum of the 8 selected experts, weighted by the router',
    'mlp.post_expert_proj 4096→8192',
    'post_feedforward_layernorm 8192→8192',
    'post_feedforward_residual_gate.gate 8192→8192',
  ]);
  // Layers with full attention get no position.
  const full = await diagram('muse-spark-open', 1);
  assert.ok(!lines(full.branches[0]).includes('Rotary position embedding'));
  assert.equal(full.same.length, 16);
  // MLX files have one matrix for the attention, and two factors for each gate.
  const mlx = await diagram('muse-spark-open-mlx-4bit');
  assert.deepEqual(lines(mlx.branches[0]), [
    'input_layernorm 8192→8192',
    'self_attn.qkvg_proj 8192→18432',
    ...norms,
    'Rotary position embedding',
    ...after,
    'add_attn_alpha 8192→8192',
    'add_attn_beta 8192→8192',
  ]);
});

test('DeepSeek V3 makes keys and values from one short vector', async () => {
  // Stated in the config: 128 heads, short vectors of 512 and 1536 numbers, and heads of 128 + 64 and 128 numbers.
  const d = await diagram('deepseek-v3', 3);
  assert.deepEqual(lines(d.branches[0]), [
    'input_layernorm 7168→7168',
    'self_attn.kv_a_proj_with_mqa 7168→576 | self_attn.q_a_proj 7168→1536',
    'self_attn.kv_a_layernorm 512→512 | self_attn.q_a_layernorm 1536→1536',
    'self_attn.kv_b_proj 512→32768 | self_attn.q_b_proj 1536→24576',
    'Rotary position embedding',
    'Scaled dot-product attention',
    'self_attn.o_proj 16384→7168',
  ]);
  assert.deepEqual(d.branches[0].facts, ['128 heads of size 192', 'the cache holds 576 numbers for each token', 'sees all earlier tokens']);
  assert.equal(d.same.length, 58);
  // MLX files have two matrices for each head instead of the one that unpacks the short vector.
  const mlx = await diagram('glm-4.7-flash-mlx-4bit');
  assert.deepEqual(lines(mlx.branches[0]).slice(3), [
    'self_attn.q_b_proj 768→5120',
    'Rotary position embedding',
    'self_attn.embed_q 192→512',
    'Scaled dot-product attention',
    'self_attn.unembed_out 512→256',
    'self_attn.o_proj 5120→2048',
  ]);
});

test('an index next to the attention selects the tokens, and layers without one say whose selection they use', async () => {
  const d = await diagram('deepseek-v3.2');
  assert.deepEqual(lines(d.branches[0]).slice(1, 6), [
    'self_attn.kv_a_proj_with_mqa 7168→576 | self_attn.q_a_proj 7168→1536 | self_attn.indexer.wk 7168→128 | self_attn.indexer.weights_proj 7168→64',
    'self_attn.kv_a_layernorm 512→512 | self_attn.q_a_layernorm 1536→1536 | self_attn.indexer.k_norm 128→128',
    'self_attn.kv_b_proj 512→32768 | self_attn.q_b_proj 1536→24576 | self_attn.indexer.wq_b 1536→8192',
    'Rotary position embedding | Rotary position embedding',
    'Select 2,048 earlier tokens',
  ]);
  assert.equal(d.branches[0].facts[2], 'sees up to 2,048 of all earlier tokens');
  // The config of GLM-5.3 lists full, full, full, shared, shared, shared, full, and so on.
  for (const [layer, source] of [
    [3, 2],
    [5, 2],
    [7, 6],
  ])
    assert.ok(lines((await diagram('glm-5.3', layer)).branches[0]).includes(`Use the 2,048 tokens that layer ${source} has selected`));
});

test('every supported model has a diagram that contains all of its weights', async () => {
  for (const name of SUPPORTED)
    for (const layer of [0, 1, 3]) {
      const d = await diagram(name, layer),
        m = await published(name),
        steps = [...d.input, ...d.output, ...d.branches.flatMap(b => [...b.before, ...b.rows.flat(), ...b.after])];
      for (const s of steps) if (s.size) assert.ok(s.size.every(Number.isInteger), `${name}, ${s.module}: ${s.size}`);
      // An independent count: the names in the file, without numbers, scales and biases.
      const drawn = new Set(steps.flatMap(s => (s.tensor && s.tensor.layer >= 0 ? [s.tensor.role] : []))),
        inFile = new Set(
          m.tensors
            .filter(t => t.layer === layer && t.params && !t.unused && !/bias$|sinks$|vis(ual|ion)|audio/.test(t.name))
            .map(t => t.role),
        );
      assert.deepEqual([...drawn].sort(), [...inFile].sort(), name);
    }
});

test('without a supported architecture there is a reason instead of a diagram', async () => {
  assert.equal(layerDiagram(await published('qwen3-next-80b'), 0), 'The architecture qwen3_next is not supported.');
});
