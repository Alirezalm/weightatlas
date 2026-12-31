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
  /** Nobody needs this tensor to calculate with the model. */
  unused?: boolean;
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
    ...['scales', 'weight_scale', 'weight_scale_inv', 'weight_global_scale', 'SCB'],
    ...['weight.absmax', 'weight.quant_map', 'weight.nested_absmax', 'weight.nested_quant_map'],
  ],
  /** These are all the same in a symmetric format, so they are only needed in others. */
  ZEROS = ['qzeros', 'weight_zero_point'],
  /** An engine can work without these: shapes, an order that can be applied while loading, and scales of activations. */
  NOTES = [
    ...['g_idx', 'weight_g_idx', 'weight_shape', 'input_scale', 'input_zero_point', 'input_global_scale', 'output_scale'],
    ...['output_zero_point', 'weight_format', 'weight.quant_state.bitsandbytes__nf4', 'weight.quant_state.bitsandbytes__fp4'],
  ];

const PART = new RegExp(
  `^(.*?)(?:\\.(${['weight', 'bias', 'qweight', 'weight_packed', ...SCALES, ...ZEROS, ...NOTES].join('|').replaceAll('.', '\\.')})|_(blocks|scales|bias))?$`,
);
/** Separates the module from the part of it: "mlp.up_proj" and "weight_scale". */
export function splitName(name: string): [module: string, part: string] {
  const [, module, part, joined] = PART.exec(name)!;
  return [module, part ?? joined ?? ''];
}

function symmetric(config: Config): boolean {
  const q = config?.quantization_config,
    groups = Object.values(q?.config_groups ?? {}) as { weights?: Record<string, any> }[];
  return q?.sym === true || (groups.length > 0 && groups.every(g => g.weights?.symmetric !== false));
}

/**
 * Whether engines also quantize what the weights are multiplied with, and so calculate with 8 or 4 bits. With other formats,
 * such as GPTQ, AWQ, NF4 and MLX, they unpack the weights and calculate with 16 bits.
 */
export function quantizedMath({ config, tensors }: { config: Config; tensors: { dtype: string }[] }): boolean {
  const q = config?.quantization_config,
    groups = Object.values(q?.config_groups ?? {}) as { input_activations?: object | null }[];
  return q?.quant_method === 'fp8' || !!q?.load_in_8bit || groups.some(g => g.input_activations) || tensors.some(t => /^F8_/.test(t.dtype));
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
  const groups = Object.values(config?.quantization_config?.config_groups ?? {}) as { weights?: Record<string, any> }[],
    word = 8 * dtypeBytes(w.dtype),
    fitting = new Set<number>();
  for (const { weights: q } of groups) {
    const cols = (w.shape[1] * word) / q?.num_bits,
      scales = { group: cols / q?.group_size, tensor_group: cols / q?.group_size, channel: 1 }[q?.strategy as string];
    if (Number.isInteger(cols) && scale[0] === w.shape[0] && scale[1] === scales) fitting.add(q!.num_bits);
  }
  if (fitting.size !== 1) return UNKNOWN;
  const [bits] = fitting,
    shape = [w.shape[0], (w.shape[1] * word) / bits];
  return { params: prod(shape), shape, bits };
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

const isMask = (t: RawTensor) =>
  /(^|\.)attn\.(bias|masked_bias)$/.test(t.name) && (t.shape.length === 0 || (t.shape.length === 4 && t.shape[0] * t.shape[1] === 1));

/** The packing of all tensors that do not simply store one floating-point number for each weight. */
export function readPacking(tensors: RawTensor[], config: Config): Map<string, Packing> {
  const byName = new Map(tensors.map(t => [t.name, t])),
    find: Find = name => byName.get(name),
    even = symmetric(config),
    out = new Map<string, Packing>();
  for (const t of tensors) {
    const [, base, kind] = /^(.*)([._](?:weight|qweight|weight_packed|blocks))$/.exec(t.name) ?? [t.name, t.name, ''];
    const known = (p: Packing, scales = SCALES.map(x => `.${x}`)) => {
      out.set(t.name, p);
      if (p.params === null) return;
      for (const x of scales) if (byName.has(base + x)) out.set(base + x, NOT_WEIGHTS);
      for (const x of ZEROS) if (has(x)) out.set(`${base}.${x}`, even ? UNUSED : NOT_WEIGHTS);
      for (const x of NOTES) if (has(x)) out.set(`${base}.${x}`, UNUSED);
    };
    const has = (name: string) => byName.has(`${base}.${name}`);
    if (kind === '.qweight') known(gptqOrAwq(t, base, find, config));
    else if (kind === '.weight_packed') known(compressed(t, base, find, config));
    // MXFP4 in gpt-oss: blocks of 32 weights in 16 bytes, with one scale for each block.
    else if (kind === '_blocks' && t.shape.at(-1) === 16 && String(find(`${base}_scales`)?.shape) === String(t.shape.slice(0, -1)))
      known({ params: 2 * prod(t.shape), shape: [...t.shape.slice(0, -2), 32 * t.shape.at(-2)!], bits: 4 }, ['_scales']);
    // bitsandbytes flattens the weight. The type of the storage can differ, but two weights always share one byte.
    else if (kind === '.weight' && (has('weight.quant_state.bitsandbytes__nf4') || has('weight.quant_state.bitsandbytes__fp4')))
      known({ params: 2 * (t.end - t.start), bits: 4 });
    else if (kind === '.weight' && t.dtype === 'U32' && has('scales')) known(mlx(t, base, find, config), ['.scales', '.biases']);
    else if (kind === '.weight' && (has('weight_scale') || has('weight_scale_inv') || has('SCB')))
      known(dtypeKind(t.dtype) === 'float' || t.dtype === 'I8' ? { params: prod(t.shape) } : UNKNOWN);
    // Old files contain what the model calculates itself: rotary frequencies, and the causal masks of GPT-2.
    else if (/(^|\.)rotary_emb\.inv_freq$/.test(t.name) || isMask(t)) out.set(t.name, UNUSED);
    // PyTorch trains only floating-point numbers. Other integers are packed weights, or indices and masks.
    else if (dtypeKind(t.dtype) === 'int' && !out.has(t.name))
      out.set(t.name, /weight/.test(t.name.split('.').at(-1)!) ? UNKNOWN : NOT_WEIGHTS);
  }
  return out;
}
