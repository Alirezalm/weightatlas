/** A model: tensors from all shards, with quantized parts folded into one logical tensor. */
import { dtypeKind } from './dtype.ts';
import { fingerprint, shardsStated, type ModelEntry } from './discover.ts';
import { readPacking, type Packing } from './packed.ts';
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
}

/** The weights are the stored numbers times a scale. See `Scaling` in packed.ts. */
export interface Scale {
  scales: Part;
  zeros?: Part;
  /** The rows and columns that share one scale. */
  rows: number;
  cols: number;
  unit: number;
  order?: Part;
}

/** Everything a worker needs to read a tensor's values. */
export interface TensorRef {
  name: string;
  part: Part;
  rows: number;
  cols: number;
  quant?: Quant;
  scale?: Scale;
}

/** Opaque tensors have values that we cannot decode. Only their size is known, and for some the number of weights. */
export type TensorKind = 'float' | 'int' | 'quant' | 'opaque';

export interface Tensor {
  name: string;
  /** Display dtype, e.g. BF16, "Q4 g64" or "Q4 packed". */
  dtype: string;
  kind: TensorKind;
  /** Shape of the weights where it is known, not of the packed form. */
  shape: number[];
  rows: number;
  cols: number;
  /** Number of weights. Zero for data that only helps to unpack others, null when the packing is unknown. */
  params: number | null;
  /** Nobody needs this tensor to calculate with the model, such as a causal mask. */
  unused: boolean;
  /** Why the values are unknown. Only opaque tensors have it. */
  undecoded?: string;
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
  /** Null when the packing of some weights is unknown. */
  params: number | null;
  bytes: number;
  config: Record<string, any> | null;
  metadata: Record<string, string>;
  issues: string[];
  /** Files that the index names and that do not exist, although none of their tensors is missing. */
  outdated: string[];
  /** Changes when any file changes; used as the cache key. */
  fingerprint: string;
}

const prod = (a: number[]) => a.reduce((x, y) => x * y, 1);
/** Null as soon as one number is unknown. */
export const sumOrNull = (a: (number | null)[]): number | null => a.reduce((x, y) => (x === null || y === null ? null : x + y), 0);
/** The number of cells when a tensor is drawn as a matrix. */
export const cells = (t: Pick<Tensor, 'rows' | 'cols'>): number => t.rows * t.cols;
/** What layouts use as the size of a tensor, because the number of weights can be zero or unknown. */
export const sizeOf = (t: Pick<Tensor, 'rows' | 'cols' | 'params'>): number => t.params || cells(t);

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
  const issues: string[] = [],
    outdated: string[] = [];
  const config = entry.config ? await readJson(entry.config, issues) : null;
  // Models with several parts can state this only for the language model.
  if (config && !config.quantization_config && config.text_config?.quantization_config)
    config.quantization_config = config.text_config.quantization_config;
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
      // Converted models often keep the index of the original, which names other files. Only a lost tensor is a problem.
      const have = new Set(entry.files.map(f => f.name)),
        lost = Object.entries(map).filter(([n]) => !seen.has(n)),
        missing = new Set(lost.map(([, f]) => f).filter(f => !have.has(f))),
        cut = lost.filter(([, f]) => have.has(f));
      if (missing.size) issues.push(`Missing shard${missing.size > 1 ? 's' : ''}: ${[...missing].join(', ')}`);
      if (cut.length) issues.push(`${cut.length} tensor(s) listed in the index are absent from their shard, e.g. ${cut[0][0]}`);
      outdated.push(...[...new Set(Object.values(map))].filter(f => !have.has(f) && !missing.has(f)));
    }
  } else {
    const total = shardsStated(entry.files.map(f => f.name));
    if (total !== null && total > entry.files.length) issues.push(`Found ${entry.files.length} of ${total} shards`);
  }

  const tensors = assemble(raw, config);
  return {
    entry,
    name: entry.name,
    tensors,
    byName: new Map(tensors.map(t => [t.name, t])),
    params: sumOrNull(tensors.map(t => t.params)),
    bytes: tensors.reduce((s, t) => s + t.bytes, 0),
    config,
    metadata,
    issues,
    outdated,
    fingerprint: fingerprint(entry),
  };
}

async function readJson(src: SourceDesc, issues: string[]): Promise<Record<string, any> | null> {
  const text = await readText(src).catch(e => e as Error);
  try {
    if (typeof text === 'string') return JSON.parse(text);
    issues.push(text.message);
  } catch {
    issues.push(`${src.name} is not valid JSON`);
  }
  return null;
}

/** Layer 2 comes before layer 10. Creating this once makes a difference, because some models have 200,000 tensors. */
const BY_NAME = new Intl.Collator('en', { numeric: true });

function whyOpaque(dtype: string, p: Packing | undefined): string {
  if (p?.params === null) return 'These weights are packed in a way that is not supported, or config.json does not state it.';
  if (p?.unscaled) return 'These numbers need a scale, which is missing or stored in a way that is not supported.';
  return `Decoding ${dtype} is not supported yet.`;
}

function assemble(raw: { t: RawTensor; src: SourceDesc }[], config: Record<string, any> | null): Tensor[] {
  const byName = new Map(raw.map(r => [r.t.name, r])),
    packing = readPacking(
      raw.map(r => r.t),
      config,
    ),
    folded = new Set<string>();
  const part = (name: string): Part => {
    const { t, src } = byName.get(name)!;
    return { src, dtype: t.dtype, shape: t.shape, start: t.start, end: t.end };
  };
  const out: Tensor[] = [];

  for (const r of raw) {
    const { t } = r,
      p = packing.get(t.name),
      shape = p?.shape ?? t.shape;
    const [rows, cols] = p?.bits ? [prod(shape.slice(0, -1)), shape.at(-1) ?? 1] : matrixShape(shape);
    let dtype = t.dtype,
      kind: TensorKind = dtypeKind(dtype),
      bytes = t.end - t.start,
      quant: Quant | undefined,
      scale: Scale | undefined;

    if (p && (p.bits || p.params === null)) {
      kind = 'opaque';
      dtype = p.bits ? `Q${p.bits} packed` : 'packed';
    }
    // A weight and what is needed to read it count as one tensor.
    for (const name of p?.parts ?? []) {
      const x = byName.get(name)!.t;
      folded.add(name);
      bytes += x.end - x.start;
    }
    // MLX has scales and biases in affine mode. Its other modes have no biases.
    const [scales, biases] = p?.parts ?? [];
    if (p?.bits && p.group && biases) {
      quant = { bits: p.bits, group: p.group, scales: part(scales), biases: part(biases) };
      kind = 'quant';
      dtype = `Q${p.bits} g${p.group}`;
    }
    if (p?.scaling) {
      const { scale: name, zero, order, unit, block } = p.scaling,
        [sharedRows, sharedCols] = block ?? [rows, cols];
      scale = { scales: part(name), zeros: zero ? part(zero) : undefined, rows: sharedRows, cols: sharedCols, unit };
      if (order) scale.order = part(order);
      kind = 'quant';
    }
    if (p?.unscaled) kind = 'opaque';
    const [storedRows, storedCols] = quant ? [rows, cols] : matrixShape(t.shape);
    out.push({
      name: t.name,
      dtype,
      kind,
      shape,
      rows,
      cols,
      params: p ? p.params : prod(shape),
      unused: !!p?.unused,
      ...(kind === 'opaque' ? { undecoded: whyOpaque(dtype, p) } : {}),
      bytes,
      shard: r.src.name,
      ref: { name: t.name, part: part(t.name), rows: storedRows, cols: storedCols, quant, scale },
      ...parseName(t.name),
    });
  }
  return out.filter(t => !folded.has(t.name)).sort((a, b) => BY_NAME.compare(a.name, b.name));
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
