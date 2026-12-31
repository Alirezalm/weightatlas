/**
 * Quantized checkpoints pack several weights into one stored number and keep scales and other data beside them. This
 * finds out how many weights a tensor holds. The stored shape looks plausible but is wrong by a factor of 2 to 16, so
 * the number stays unknown unless the parts of a weight fit together exactly.
 */
import { dtypeBytes, dtypeKind } from './dtype.ts';
import type { RawTensor } from './safetensors.ts';

export interface Packing {
  /** Null when the format is unknown. */
  params: number | null;
  /** Shape before packing. Missing when the file does not tell, or when it is the stored one. */
  shape?: number[];
  /** Missing when every weight has its own number. */
  bits?: number;
  /** Only in MLX files: weights that share a scale. */
  group?: number;
  /** Names of the tensors that belong to this one, because nobody can read its weights without them. */
  parts?: string[];
  /** How the stored numbers become weights, if each weight has its own number and a scale. */
  scaling?: Scaling;
  /** The numbers need a scale that is missing or not supported, so the weights cannot be read. Their number is known. */
  unscaled?: boolean;
  /** Nobody needs this tensor to calculate with the model. */
  unused?: boolean;
}
/** The weights are the stored numbers times `scale`. This is also true for the format that calls it "weight_scale_inv". */
export interface Scaling {
  scale: string;
  /** The rows and columns that share one scale, or null if there is only one for the whole matrix. */
  block: [rows: number, cols: number] | null;
  /** Subtracted from the stored numbers first. */
  zero?: string;
  /** The stored number that stands for the scale. In bitsandbytes files, the scale is the largest value of a row. */
  unit: number;
  /** Contains a zero if the numbers are in the usual order. */
  order?: string;
}
type Config = Record<string, any> | null;
type Find = (name: string) => RawTensor | undefined;

const UNKNOWN: Packing = { params: null },
  NOT_WEIGHTS: Packing = { params: 0 },
  UNUSED: Packing = { params: 0, unused: true };
const prod = (a: number[]) => a.reduce((x, y) => x * y, 1);

// What the formats store beside a weight: GPTQ and AWQ, then compressed-tensors and FP8, then bitsandbytes.
/** Nobody can calculate with the weight without these. */
const SCALES = [
    ...['scales', 'scale', 'weight_scale', 'weight_scale_inv', 'weight_scale_2', 'weight_global_scale', 'SCB'],
    ...['weight.absmax', 'weight.quant_map', 'weight.nested_absmax', 'weight.nested_quant_map'],
  ],
  /** These are all the same in a symmetric format, so they are only needed in others. */
  ZEROS = ['qzeros', 'weight_zero_point'],
  /** An engine can work without these: shapes, an order that can be applied while loading, and scales of activations and cache. */
  NOTES = [
    ...['g_idx', 'weight_g_idx', 'weight_shape', 'input_scale', 'input_zero_point', 'input_global_scale', 'output_scale'],
    ...['output_zero_point', 'weight_format', 'weight.quant_state.bitsandbytes__nf4', 'weight.quant_state.bitsandbytes__fp4'],
    ...['k_scale', 'v_scale'],
  ],
  /** Experts in one tensor have names without ".weight", so what belongs to them follows after an underscore. */
  JOINED = ['blocks', 'scales', 'weight_scale', 'weight_scale_2', 'input_scale', '(?<!score_correction_)bias'];

const PART = new RegExp(
  `^(.*?)(?:\\.(${['weight', 'bias', 'qweight', 'weight_packed', ...SCALES, ...ZEROS, ...NOTES].join('|').replaceAll('.', '\\.')})|_(${JOINED.join('|')}))?$`,
);
/** Separates the module from the part of it: "mlp.up_proj" and "weight_scale". */
export function splitName(name: string): [module: string, part: string] {
  const [, module, part, joined] = PART.exec(name)!;
  return [module, part ?? joined ?? ''];
}

/** How compressed-tensors has quantized the weights of its groups of layers. */
const weightGroups = (config: Config): Record<string, any>[] =>
  Object.values(config?.quantization_config?.config_groups ?? {}).map(g => (g as { weights?: Record<string, any> }).weights ?? {});

function symmetric(config: Config): boolean {
  const groups = weightGroups(config);
  return config?.quantization_config?.sym === true || (groups.length > 0 && groups.every(w => w.symmetric !== false));
}

/**
 * Whether engines also quantize what the weights are multiplied with, and so calculate with 8 or 4 bits. With other formats,
 * such as GPTQ, AWQ, NF4 and MLX, they unpack the weights and calculate with 16 bits. Int8 can mean both, so without a config
 * that tells, this has to count as quantized.
 */
export function quantizedMath({ config, tensors }: { config: Config; tensors: { dtype: string }[] }): boolean {
  const q = config?.quantization_config,
    groups = Object.values(q?.config_groups ?? {}) as { input_activations?: object | null }[];
  return (
    q?.quant_method === 'fp8' ||
    !!q?.load_in_8bit ||
    groups.some(g => g.input_activations) ||
    tensors.some(t => /^F8_/.test(t.dtype) || (t.dtype === 'I8' && !q))
  );
}

/** GPTQ packs along the inputs and AWQ along the outputs. Both store the weight transposed. */
function gptqOrAwq(w: RawTensor, base: string, find: Find, config: Config): Packing {
  const outputs = find(`${base}.scales`)?.shape[1],
    zeros = find(`${base}.qzeros`),
    word = 8 * dtypeBytes(w.dtype);
  if (w.shape.length !== 2 || !outputs) return UNKNOWN;
  // The zero points are packed like the weights, but there is one for every scale.
  const bits = zeros ? (word * zeros.shape[1]) / outputs : config?.quantization_config?.bits,
    each = word / bits;
  if (![2, 4, 8].includes(bits)) return UNKNOWN;
  if (w.shape[1] === outputs) return { params: prod(w.shape) * each, shape: [outputs, w.shape[0] * each], bits };
  if (w.shape[1] * each === outputs) return { params: prod(w.shape) * each, shape: [outputs, w.shape[0]], bits };
  return UNKNOWN;
}

/** compressed-tensors packs along the inputs. The config has the number of bits, the scales show whether it fits. */
function compressed(w: RawTensor, base: string, find: Find, config: Config): Packing {
  const scale = find(`${base}.weight_scale`)?.shape;
  if (w.shape.length !== 2 || !scale) return UNKNOWN;
  const word = 8 * dtypeBytes(w.dtype),
    fitting = new Set<number>();
  for (const q of weightGroups(config)) {
    const cols = (w.shape[1] * word) / q.num_bits,
      scales = { group: cols / q.group_size, tensor_group: cols / q.group_size, channel: 1 }[q.strategy as string];
    if (Number.isInteger(cols) && scale[0] === w.shape[0] && scale[1] === scales) fitting.add(q.num_bits);
  }
  if (fitting.size !== 1) return UNKNOWN;
  const [bits] = fitting,
    shape = [w.shape[0], (w.shape[1] * word) / bits];
  return { params: prod(shape), shape, bits };
}

/** NVFP4 files of NVIDIA: two weights in a byte, a scale of 8 bits for every 16 weights, and another one for all of them. */
function nvfp4(w: RawTensor, name: string, find: Find): Packing {
  const [rows, cols] = [w.shape.slice(0, -1), w.shape.at(-1)!],
    scale = find(name);
  if (scale?.dtype !== 'F8_E4M3' || String(scale.shape) !== String([...rows, cols / 8]) || !find(`${name}_2`)) return UNKNOWN;
  return { params: 2 * prod(w.shape), shape: [...rows, 2 * cols], bits: 4 };
}

/** The experts of DeepSeek V4: two weights of 4 bits in a byte, and a scale for every 32 weights of a row. */
const statesFp4 = (config: Config) =>
  config?.quantization_config?.quant_method === 'fp8' && (config.quantization_config.expert_dtype ?? config.expert_dtype) === 'fp4';
function fp4(w: RawTensor, base: string, find: Find): Packing {
  const [rows, bytes] = w.shape,
    scale = find(`${base}.scale`);
  if (w.shape.length !== 2 || scale?.dtype !== 'F8_E8M0' || String(scale.shape) !== String([rows, bytes / 16])) return UNKNOWN;
  return { params: 2 * prod(w.shape), shape: [rows, 2 * bytes], bits: 4 };
}

/** MLX packs along the inputs. The shapes show only the bits times the group size, so the config has to state them. */
function mlx(w: RawTensor, base: string, find: Find, config: Config): Packing {
  const all = config?.quantization ?? config?.quantization_config,
    { bits, group_size: group } = { ...all, ...all?.[base] },
    cols = (w.shape.at(-1)! * 32) / bits;
  if (!bits || !group || cols / group !== find(`${base}.scales`)!.shape.at(-1)) return UNKNOWN;
  const shape = [...w.shape.slice(0, -1), cols];
  return { params: prod(shape), shape, bits, group };
}

/**
 * The rows and columns that share a scale: null for all of them, undefined if that is not clear. The number of scales is not
 * enough. Different blocks can lead to the same one, the last blocks can be incomplete, and a matrix of 7168 rows can have
 * 56 × 128 blocks.
 */
function sharing([rows, cols]: number[], scale: number[], config: Config): [number, number] | null | undefined {
  if (prod(scale) === 1) return null;
  if (scale[0] === rows && prod(scale) === rows) return [1, cols];
  const stated = [
      config?.quantization_config?.weight_block_size,
      ...weightGroups(config).flatMap(w => [w.block_structure, w.group_size && [1, w.group_size]]),
    ].filter(b => Array.isArray(b) && b.length === 2),
    // In a table, only one row is read at a time, so no other row shares its scales.
    blocks = stated.flatMap(([r, c]) => [
      [r, c],
      [1, c],
    ]) as [number, number][],
    fitting = blocks.filter(([r, c]) => String([Math.ceil(rows / r), Math.ceil(cols / c)]) === String(scale));
  return new Set(fitting.map(String)).size === 1 ? fitting[0] : undefined;
}

const isFp8 = (t: RawTensor) => t.dtype === 'F8_E4M3' || t.dtype === 'F8_E5M2';

/** FP8 and int8: one byte for each weight, and scales. `beside` has the names of all tensors of the same module. */
function eightBit(w: RawTensor, base: string, beside: string[], find: Find, config: Config): Packing {
  const q = config?.quantization_config,
    ofFp8Model = q?.quant_method === 'fp8',
    part = (name: string) => find(`${base}.${name}`),
    unscaled: Packing = { params: prod(w.shape), unscaled: true };
  // Some FP8 models have other names for the scales, which Transformers translates. Their I8 holds two weights of 4 bits.
  const names = isFp8(w)
      ? ['weight_scale', 'weight_scale_inv', ...(ofFp8Model ? ['scale', 'qscale_weight'] : [])]
      : ['SCB', ...(ofFp8Model ? [] : ['weight_scale'])],
    [name, second] = names.filter(part);
  if (!name) {
    if (!isFp8(w)) return UNKNOWN;
    // Files that were only converted to FP8 have no scale. Everything else beside the weight could be one.
    return q || beside.some(x => x !== 'weight' && x !== 'bias') ? unscaled : { params: prod(w.shape) };
  }
  const scale = part(name)!,
    zero = symmetric(config) ? undefined : part('weight_zero_point'),
    block = sharing(w.shape, scale.shape, config),
    clear =
      !second &&
      block !== undefined &&
      (block === null || w.shape.length === 2) &&
      dtypeKind(scale.dtype) === 'float' &&
      !['weight_global_scale', 'weight_scale_2', 'weight_g_idx'].some(part) &&
      (!zero || String(zero.shape) === String(scale.shape));
  if (!clear) return unscaled;
  return {
    params: prod(w.shape),
    parts: [scale.name, ...(zero ? [zero.name] : [])],
    scaling: {
      ...{ scale: scale.name, block, zero: zero?.name },
      ...(name === 'SCB' ? { unit: 127, order: part('weight_format')?.name } : { unit: 1 }),
    },
  };
}

const isMask = (t: RawTensor) =>
  /(^|\.)attn\.(bias|masked_bias)$/.test(t.name) && (t.shape.length === 0 || (t.shape.length === 4 && t.shape[0] * t.shape[1] === 1));

/** The packing of all tensors that do not simply store one floating-point number for each weight. */
export function readPacking(tensors: RawTensor[], config: Config): Map<string, Packing> {
  const byName = new Map(tensors.map(t => [t.name, t])),
    find: Find = name => byName.get(name),
    even = symmetric(config),
    beside = new Map<string, string[]>(),
    out = new Map<string, Packing>(),
    last = (name: string) => name.slice(name.lastIndexOf('.') + 1),
    parts = new Set(tensors.map(t => last(t.name))),
    // A model can have 200,000 tensors, so this looks only for what the file has at all.
    [scalesHere, zerosHere, notesHere] = [SCALES, ZEROS, NOTES].map(names => names.filter(x => parts.has(last(x))).map(x => `.${x}`));
  for (const { name } of tensors) {
    const cut = name.lastIndexOf('.'),
      module = name.slice(0, Math.max(0, cut));
    if (!beside.has(module)) beside.set(module, []);
    beside.get(module)!.push(name.slice(cut + 1));
  }
  for (const t of tensors) {
    const [, base, kind] = /^(.*)([._](?:weight|qweight|weight_packed|blocks))$/.exec(t.name) ?? [t.name, t.name, ''];
    const known = (p: Packing, scales = scalesHere, notes = notesHere) => {
      out.set(t.name, p);
      // In an unknown format nobody can say what is needed, but these are not weights in any of them.
      const unknown = p.params === null;
      for (const x of [...scales, ...(p.parts ?? []).map(n => n.slice(base.length))])
        if (byName.has(base + x)) out.set(base + x, NOT_WEIGHTS);
      for (const x of zerosHere) if (byName.has(base + x)) out.set(base + x, even && !unknown ? UNUSED : NOT_WEIGHTS);
      for (const x of notes) if (byName.has(base + x)) out.set(base + x, unknown ? NOT_WEIGHTS : UNUSED);
    };
    const has = (name: string) => byName.has(`${base}.${name}`);
    if (kind === '.qweight') known(gptqOrAwq(t, base, find, config));
    else if (kind === '.weight_packed') known(compressed(t, base, find, config));
    // MXFP4 in gpt-oss: blocks of 32 weights in 16 bytes, with one scale for each block.
    else if (kind === '_blocks' && t.shape.at(-1) === 16 && String(find(`${base}_scales`)?.shape) === String(t.shape.slice(0, -1)))
      known({ params: 2 * prod(t.shape), shape: [...t.shape.slice(0, -2), 32 * t.shape.at(-2)!], bits: 4 }, ['_scales']);
    else if (kind === '.weight' && t.dtype === 'U8' && has('weight_scale')) known(nvfp4(t, `${base}.weight_scale`, find));
    else if (!kind && t.dtype === 'U8' && byName.has(`${base}_weight_scale`))
      known(nvfp4(t, `${base}_weight_scale`, find), ['_weight_scale', '_weight_scale_2'], ['_input_scale']);
    // bitsandbytes flattens the weight. The type of the storage can differ, but two weights always share one byte.
    else if (kind === '.weight' && (has('weight.quant_state.bitsandbytes__nf4') || has('weight.quant_state.bitsandbytes__fp4')))
      known({ params: 2 * (t.end - t.start), bits: 4 });
    else if (kind === '.weight' && t.dtype === 'U32' && has('scales'))
      known({ ...mlx(t, base, find, config), parts: ['scales', 'biases'].filter(has).map(x => `${base}.${x}`) });
    else if (kind === '.weight' && t.dtype === 'I8' && statesFp4(config)) known(fp4(t, base, find));
    else if (kind === '.weight' && (isFp8(t) || t.dtype === 'I8')) known(eightBit(t, base, beside.get(base)!, find, config));
    // Weights saved before their conversion have a scale beside them, but are ordinary numbers.
    else if (kind === '.weight' && (has('weight_scale') || has('weight_scale_inv') || has('SCB')))
      known(dtypeKind(t.dtype) === 'float' ? { params: prod(t.shape) } : UNKNOWN);
    else if (t.dtype === 'F8_E8M0') out.set(t.name, NOT_WEIGHTS);
    // The scale of an FP8 tensor with another name could be anywhere.
    else if (isFp8(t) && config?.quantization_config && !out.has(t.name)) out.set(t.name, { params: prod(t.shape), unscaled: true });
    // Old files contain what the model calculates itself: rotary frequencies, and the causal masks of GPT-2.
    else if (/(^|\.)rotary_emb\.inv_freq$/.test(t.name) || isMask(t)) out.set(t.name, UNUSED);
    // PyTorch trains only floating-point numbers. Other integers are packed weights, or indices and masks.
    else if (dtypeKind(t.dtype) === 'int' && !out.has(t.name))
      out.set(t.name, /weight/.test(t.name.split('.').at(-1)!) ? UNKNOWN : NOT_WEIGHTS);
  }
  return out;
}
