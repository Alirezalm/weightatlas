/** A model: tensors from all shards, with quantized parts folded into one logical tensor. */
import { dtypeKind } from './dtype.ts';
import type { ModelEntry } from './discover.ts';
import { readHeader, type RawTensor } from './safetensors.ts';
import { readText, type SourceDesc } from './source.ts';

export interface Part {
  src: SourceDesc;
  dtype: string;
  shape: number[];
  start: number;
  end: number;
}

export interface Quant {
  bits: number;
  group: number;
  scales: Part;
  biases: Part;
  guessed: boolean;
}

/** Everything a worker needs to read a tensor's values. */
export interface TensorRef {
  name: string;
  part: Part;
  rows: number;
  cols: number;
  quant?: Quant;
}

export type TensorKind = 'float' | 'int' | 'quant' | 'opaque';

export interface Tensor {
  name: string;
  /** Display dtype, e.g. BF16 or "Q4 g64". */
  dtype: string;
  kind: TensorKind;
  shape: number[];
  rows: number;
  cols: number;
  params: number;
  bytes: number;
  shard: string;
  ref: TensorRef;
  /** Block index, or -1 outside the repeated stack. */
  layer: number;
  /** Prefix of the repeated stack, e.g. "model.layers". */
  stack: string;
  /** Name inside the block with indices removed, e.g. "self_attn.q_proj.weight". */
  role: string;
}

export interface Model {
  entry: ModelEntry;
  name: string;
  tensors: Tensor[];
  byName: Map<string, Tensor>;
  params: number;
  bytes: number;
  config: Record<string, any> | null;
  metadata: Record<string, string>;
  issues: string[];
  /** Changes when any file changes; used as the cache key. */
  fingerprint: string;
}

const prod = (a: number[]) => a.reduce((x, y) => x * y, 1);

/** How an N-d tensor is flattened to rows x columns for display and row/column statistics. */
export function matrixShape(shape: number[]): [rows: number, cols: number] {
  if (shape.length === 0) return [1, 1];
  if (shape.length === 1) return [1, shape[0]];
  const last = shape.at(-1)!,
    prev = shape.at(-2)!;
  // Convolution kernels read best as one row per output channel.
  if (shape.length >= 3 && last <= 15 && (prev <= 15 || shape.length === 3)) return [shape[0], prod(shape.slice(1))];
  return [prod(shape.slice(0, -1)), last];
}

const STACK =
  /^(.*?(?:layers|layer|blocks|block|h|resblocks|down_blocks|up_blocks|transformer_blocks|single_transformer_blocks|double_blocks|single_blocks))\.(\d+)\.(.+)$/;

export function parseName(name: string): { layer: number; stack: string; role: string } {
  const m = STACK.exec(name);
  if (!m) return { layer: -1, stack: '', role: name };
  return { layer: Number(m[2]), stack: m[1], role: m[3].replace(/(^|\.)\d+(?=\.|$)/g, '$1*') };
}

export async function loadModel(entry: ModelEntry): Promise<Model> {
  const issues: string[] = [];
  const config = entry.config ? await readJson(entry.config, issues) : null;
  const raw: { t: RawTensor; src: SourceDesc }[] = [];
  const metadata: Record<string, string> = {};
  const seen = new Set<string>();
  const headers = await Promise.all(entry.files.map(f => readHeader(f).catch(e => e as Error)));
  headers.forEach((h, i) => {
    const src = entry.files[i];
    if (h instanceof Error) {
      issues.push(h.message);
      return;
    }
    Object.assign(metadata, h.metadata);
    issues.push(...h.issues.map(x => `${src.name}: ${x}`));
    for (const t of h.tensors) {
      if (seen.has(t.name)) {
        issues.push(`${t.name} appears in more than one shard`);
        continue;
      }
      seen.add(t.name);
      raw.push({ t, src });
    }
  });
  if (!raw.length) throw new Error(issues[0] ?? 'No tensors found');

  if (entry.index) {
    const map = (await readJson(entry.index, issues))?.weight_map as Record<string, string> | undefined;
    if (map) {
      const have = new Set(entry.files.map(f => f.name));
      const missingFiles = [...new Set(Object.values(map))].filter(f => !have.has(f));
      if (missingFiles.length) issues.push(`Missing shard${missingFiles.length > 1 ? 's' : ''}: ${missingFiles.join(', ')}`);
      const lost = Object.entries(map)
        .filter(([n, f]) => have.has(f) && !seen.has(n))
        .map(([n]) => n);
      if (lost.length) issues.push(`${lost.length} tensor(s) listed in the index are absent from their shard, e.g. ${lost[0]}`);
    }
  } else {
    const total = /-of-(\d{5})\.safetensors$/.exec(entry.files[0].name);
    if (total && Number(total[1]) !== entry.files.length) issues.push(`Found ${entry.files.length} of ${Number(total[1])} shards`);
  }

  const tensors = assemble(raw, config);
  return {
    entry,
    name: entry.name,
    tensors,
    byName: new Map(tensors.map(t => [t.name, t])),
    params: tensors.reduce((s, t) => s + t.params, 0),
    bytes: tensors.reduce((s, t) => s + t.bytes, 0),
    config,
    metadata,
    issues,
    fingerprint: entry.files.map(f => `${f.name}:${f.size}:${f.mtime}`).join('|'),
  };
}

async function readJson(src: SourceDesc, issues: string[]): Promise<Record<string, any> | null> {
  try {
    return JSON.parse(await readText(src));
  } catch {
    issues.push(`${src.name} is not valid JSON`);
    return null;
  }
}

function assemble(raw: { t: RawTensor; src: SourceDesc }[], config: Record<string, any> | null): Tensor[] {
  const byName = new Map(raw.map(r => [r.t.name, r]));
  const folded = new Set<string>();
  const part = (r: { t: RawTensor; src: SourceDesc }): Part => ({
    src: r.src,
    dtype: r.t.dtype,
    shape: r.t.shape,
    start: r.t.start,
    end: r.t.end,
  });
  const out: Tensor[] = [];

  for (const r of raw) {
    const { t } = r;
    let shape = t.shape,
      dtype = t.dtype,
      kind: TensorKind = dtypeKind(dtype),
      bytes = t.end - t.start;
    let quant: Quant | undefined;

    // MLX layout: packed U32 "x.weight" beside "x.scales" (and "x.biases" for affine mode).
    if (t.dtype === 'U32' && t.name.endsWith('.weight')) {
      const base = t.name.slice(0, -'.weight'.length);
      const s = byName.get(`${base}.scales`),
        b = byName.get(`${base}.biases`);
      if (s) {
        const q = mlxQuant(base, t, s.t, config);
        for (const x of [s, b])
          if (x) {
            folded.add(x.t.name);
            bytes += x.t.end - x.t.start;
          }
        if (q && b) {
          quant = { ...q, scales: part(s), biases: part(b) };
          shape = [...t.shape.slice(0, -1), (t.shape.at(-1)! * 32) / q.bits];
          kind = 'quant';
          dtype = `Q${q.bits} g${q.group}`;
        } else {
          kind = 'opaque'; // e.g. mxfp4, which we do not decode
          if (q) shape = [...t.shape.slice(0, -1), (t.shape.at(-1)! * 32) / q.bits];
          dtype = q ? `Q${q.bits} packed` : 'packed';
        }
      }
    }
    const [rows, cols] = quant ? [prod(shape.slice(0, -1)), shape.at(-1)!] : matrixShape(shape);
    out.push({
      name: t.name,
      dtype,
      kind,
      shape,
      rows,
      cols,
      params: prod(shape),
      bytes,
      shard: r.src.name,
      ref: { name: t.name, part: part(r), rows, cols, quant },
      ...parseName(t.name),
    });
  }
  return out.filter(t => !folded.has(t.name)).sort((a, b) => a.name.localeCompare(b.name, 'en', { numeric: true }));
}

function mlxQuant(base: string, w: RawTensor, s: RawTensor, config: Record<string, any> | null) {
  const q = config?.quantization ?? config?.quantization_config;
  const own = q?.[base] && typeof q[base] === 'object' ? q[base] : null;
  const product = (w.shape.at(-1)! * 32) / s.shape.at(-1)!; // = bits * group
  const bits = own?.bits ?? q?.bits,
    group = own?.group_size ?? q?.group_size;
  if (bits && group && bits * group === product) return { bits: bits as number, group: group as number, guessed: false };
  for (const g of [64, 32, 128]) {
    if ([2, 3, 4, 5, 6, 8].includes(product / g)) return { bits: product / g, group: g, guessed: true };
  }
  return null;
}

const PREFIX = /^(?:module\.|model\.|language_model\.|transformer\.|base_model\.)+/;

/** Pair tensors of two models by name, tolerating wrapper prefixes such as "language_model.". */
export function matchTensors(a: Model, b: Model): Map<string, Tensor> {
  const loose = new Map<string, Tensor | null>();
  for (const t of b.tensors) {
    const k = t.name.replace(PREFIX, '');
    loose.set(k, loose.has(k) ? null : t);
  }
  const out = new Map<string, Tensor>();
  for (const t of a.tensors) {
    const m = b.byName.get(t.name) ?? loose.get(t.name.replace(PREFIX, ''));
    if (m && m.rows === t.rows && m.cols === t.cols && m.kind !== 'opaque' && t.kind !== 'opaque') out.set(t.name, m);
  }
  return out;
}
