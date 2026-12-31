/** Synthetic models with planted problems, so the app can be tried without a download. */
import { groupModels, type ModelEntry } from './discover.ts';

function rng(seed: number): () => number {
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Serialise F32 tensors to safetensors bytes. */
export function encodeSafetensors(tensors: { name: string; shape: number[]; data: Float32Array }[], metadata = {}): Uint8Array {
  const header: Record<string, unknown> = { __metadata__: metadata };
  let at = 0;
  for (const t of tensors) {
    header[t.name] = { dtype: 'F32', shape: t.shape, data_offsets: [at, (at += t.data.byteLength)] };
  }
  let json = JSON.stringify(header);
  json += ' '.repeat((8 - (new TextEncoder().encode(json).length % 8)) % 8);
  const head = new TextEncoder().encode(json),
    out = new Uint8Array(8 + head.length + at);
  new DataView(out.buffer).setBigUint64(0, BigInt(head.length), true);
  out.set(head, 8);
  let p = 8 + head.length;
  for (const t of tensors) {
    out.set(new Uint8Array(t.data.buffer, t.data.byteOffset, t.data.byteLength), p);
    p += t.data.byteLength;
  }
  return out;
}

const LAYERS = 12,
  D = 256,
  FF = 768,
  VOCAB = 4096;

export function demoTensors(tuned: boolean): { name: string; shape: number[]; data: Float32Array }[] {
  const rand = rng(7),
    out: { name: string; shape: number[]; data: Float32Array }[] = [];
  const normal = (r: () => number) => () => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(2 * Math.PI * r());
  // The adapter has its own stream, so tensors it does not touch stay byte-identical.
  const gauss = normal(rand),
    adapter = normal(rng(99));
  const outlier = 97;
  const matrix = (name: string, rows: number, cols: number, std: number, rank = 6) => {
    const data = new Float32Array(rows * cols);
    const colGain = Float32Array.from({ length: cols }, () => Math.exp(0.18 * gauss()));
    if (cols === D) colGain[outlier] = 11;
    const rowGain = Float32Array.from({ length: rows }, () => Math.exp(0.14 * gauss()));
    const u = Float32Array.from({ length: rows * rank }, gauss),
      v = Float32Array.from({ length: cols * rank }, gauss);
    for (let r = 0; r < rows; r++)
      for (let c = 0; c < cols; c++) {
        let x = gauss();
        for (let k = 0; k < rank; k++) x += 0.22 * u[r * rank + k] * v[c * rank + k];
        data[r * cols + c] = x * std * colGain[c] * rowGain[r];
      }
    out.push({ name, shape: [rows, cols], data });
    return data;
  };
  const vector = (name: string, n: number, mean: number, std: number) =>
    out.push({ name, shape: [n], data: Float32Array.from({ length: n }, () => mean + std * gauss()) });

  const emb = matrix('model.embed_tokens.weight', VOCAB, D, 0.02);
  emb.fill(0, (VOCAB - 96) * D);
  for (let l = 0; l < LAYERS; l++) {
    const p = `model.layers.${l}`,
      depth = 0.02 * (1 + 0.6 * Math.sin(l / 3));
    vector(`${p}.input_layernorm.weight`, D, 1 + l * 0.05, 0.08);
    const q = matrix(`${p}.self_attn.q_proj.weight`, D, D, depth);
    matrix(`${p}.self_attn.k_proj.weight`, D, D, depth);
    const v = matrix(`${p}.self_attn.v_proj.weight`, D, D, depth * 0.8);
    const o = matrix(`${p}.self_attn.o_proj.weight`, D, D, depth * 0.7 * (l === 9 ? 6 : 1));
    vector(`${p}.post_attention_layernorm.weight`, D, 0.8 + l * 0.04, 0.06);
    matrix(`${p}.mlp.gate_proj.weight`, FF, D, depth);
    const up = matrix(`${p}.mlp.up_proj.weight`, FF, D, depth * 0.9);
    const down = matrix(`${p}.mlp.down_proj.weight`, D, FF, depth * 0.8);
    if (l === 3) for (let r = 200; r < 224; r++) up.fill(0, r * D, (r + 1) * D); // dead neurons
    if (l === 5) down[120 * FF + 400] = 9.5; // one extreme value
    if (l === 7) for (let c = 60; c < 76; c++) v[130 * D + c] = NaN; // corruption
    if (tuned && l >= 6) {
      // merged rank-4 adapter on q and o
      for (const w of [q, o]) {
        const a = Float32Array.from({ length: D * 4 }, adapter),
          b = Float32Array.from({ length: D * 4 }, adapter);
        for (let r = 0; r < D; r++)
          for (let c = 0; c < D; c++) {
            let x = 0;
            for (let k = 0; k < 4; k++) x += a[r * 4 + k] * b[c * 4 + k];
            w[r * D + c] += 0.0012 * (l - 4) * x;
          }
      }
    }
  }
  vector('model.norm.weight', D, 2, 0.2);
  out.push({ name: 'lm_head.weight', shape: [VOCAB, D], data: Float32Array.from(emb) });
  return out;
}

export function demoModels(): Promise<ModelEntry[]> {
  return groupModels(
    (
      [
        ['demo-base', false],
        ['demo-finetuned', true],
      ] as const
    ).flatMap(([dir, tuned]) => {
      const data = encodeSafetensors(demoTensors(tuned), { note: 'Synthetic demo data. Not a trained model.' });
      const file = new Blob([data as BlobPart]);
      const config = new Blob([
        JSON.stringify({
          model_type: 'llama',
          num_hidden_layers: LAYERS,
          hidden_size: D,
          intermediate_size: FF,
          num_attention_heads: 8,
          num_key_value_heads: 8,
          vocab_size: VOCAB,
          max_position_embeddings: 4096,
          tie_word_embeddings: false,
        }),
      ]);
      return (
        [
          ['model.safetensors', file],
          ['config.json', config],
        ] as const
      ).map(([name, f]) => ({
        path: `${dir}/${name}`,
        desc: { kind: 'file', id: crypto.randomUUID(), name, size: f.size, mtime: 1, file: f } as const,
      }));
    }),
  );
}
