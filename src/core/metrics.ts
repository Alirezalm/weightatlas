/** Metrics that can color the map, fill the layer matrix and sort the table. */
import type { Cost } from './cost.ts';
import { bytes, count, db, num, pct } from './format.ts';
import type { Tensor } from './model.ts';
import type { DiffStats, Stats } from './scan.ts';

export interface Metric {
  id: string;
  label: string;
  /** What it tells you, in one sentence. */
  help: string;
  needsDiff?: boolean;
  /** What the tensor costs while generating text. Depends on the load, not on the values. */
  cost?: boolean;
  /** Color on a log scale. */
  log?: boolean;
  /** Low values are the interesting ones, so the ramp is flipped. */
  invert?: boolean;
  get(t: Tensor, s: Stats | undefined, d: DiffStats | undefined, c?: Cost): number;
  format(x: number): string;
}

/** Whether we know the numbers as they are used. Scales and masks have them too, but they are not weights. */
export const isDecoded = (t: Tensor): boolean => t.kind === 'float' || t.kind === 'quant';
export const isWeights = (t: Tensor): boolean => isDecoded(t) && t.params !== 0;
const w = (f: (s: Stats) => number) => (t: Tensor, s?: Stats) => (s && isWeights(t) ? f(s) : NaN);
const d = (f: (d: DiffStats) => number) => (_: Tensor, __?: Stats, x?: DiffStats) => (x ? f(x) : NaN);

export const METRICS: Metric[] = [
  {
    id: 'relative',
    label: 'Relative change',
    needsDiff: true,
    log: true,
    format: pct,
    get: d(x => x.relative),
    help: 'Frobenius norm of the weight delta over the norm of the original, ‖ΔW‖ / ‖W‖. Shows where fine-tuning or quantization changed the model.',
  },
  {
    id: 'sqnr',
    label: 'Error (SQNR)',
    needsDiff: true,
    invert: true,
    format: db,
    get: d(x => x.sqnr),
    help: 'Signal-to-quantization-noise ratio of the compared weights. Lower means more error; 6 dB is about one bit.',
  },
  {
    id: 'cosine',
    label: 'Cosine distance',
    needsDiff: true,
    log: true,
    format: x => num(x),
    get: d(x => Math.max(0, 1 - x.cosine)),
    help: '1 − cosine similarity between the two tensors. Invariant to rescaling.',
  },
  {
    id: 'changed',
    label: 'Values changed',
    needsDiff: true,
    format: pct,
    get: d(x => x.changed),
    help: 'Fraction of elements that differ. Zero means the tensor was frozen or copied.',
  },
  {
    id: 'rms',
    label: 'Magnitude (RMS)',
    log: true,
    format: x => num(x),
    get: w(s => s.rms),
    help: 'Root mean square of the weights. Compare the same projection across layers to find blocks with unusual scale.',
  },
  {
    id: 'peak',
    label: 'Outliers (max ÷ RMS)',
    log: true,
    format: x => `${num(x)}×`,
    get: w(s => s.absMax / s.rms),
    help: 'Crest factor: max |w| over RMS. High values stretch the quantization range and cost precision for all other weights.',
  },
  {
    id: 'kurtosis',
    label: 'Kurtosis',
    log: true,
    format: x => num(x),
    get: w(s => s.kurtosis),
    help: 'Fourth standardized moment: 3 for a Gaussian, 1.8 for a uniform distribution. High values mean a few weights carry much of the energy.',
  },
  {
    id: 'q4',
    label: 'Int4 SQNR',
    invert: true,
    format: db,
    get: w(s => s.q4),
    help: 'SQNR after simulated asymmetric int4 rounding, group size 32. Low tensors are candidates for higher precision.',
  },
  {
    id: 'q8',
    label: 'Int8 SQNR',
    invert: true,
    format: db,
    get: w(s => s.q8),
    help: 'SQNR after simulated symmetric per-row int8 rounding. Low values usually mean outliers stretch the row scale.',
  },
  {
    id: 'colpeak',
    label: 'Column outliers',
    log: true,
    format: x => `${num(x)}×`,
    get: w(s => s.colPeak),
    help: 'Largest input-column RMS over the median column RMS. High values flag outlier feature dimensions.',
  },
  { id: 'sparsity', label: 'Sparsity', format: pct, get: w(s => s.zeros / s.count), help: 'Fraction of elements that are exactly zero.' },
  { id: 'params', label: 'Parameters', log: true, format: count, get: t => t.params ?? NaN, help: 'Number of weights in the tensor.' },
  {
    id: 'read',
    label: 'Memory traffic',
    cost: true,
    log: true,
    format: bytes,
    get: (_, __, ___, c) => c?.read || NaN,
    help: 'Bytes read from GPU memory per decode step over the whole batch. KV cache reads are attributed to the K and V projections.',
  },
  {
    id: 'ops',
    label: 'FLOPs',
    cost: true,
    log: true,
    format: x => `${count(Math.round(x))} FLOP`,
    get: (_, __, ___, c) => c?.ops || NaN,
    help: 'Floating-point operations per decode step over the whole batch. Attention over the KV cache is attributed to the K and V projections.',
  },
  {
    id: 'cache',
    label: 'KV cache',
    cost: true,
    log: true,
    format: bytes,
    get: (_, __, ___, c) => c?.cache || NaN,
    help: 'KV cache for the whole batch at full sequence length. Layers with a sliding window hold less.',
  },
];

export const metricById = (id: string): Metric | undefined => METRICS.find(m => m.id === id);

/**
 * Robust color range: 2nd to 98th percentile weighted by parameter count, so neither one outlier
 * nor a crowd of tiny norm layers flattens the contrast between the large matrices.
 */
export function metricRange(m: Metric, items: { value: number; weight: number }[]): [number, number] {
  const v = items.filter(x => Number.isFinite(x.value) && x.weight > 0 && (!m.log || x.value > 0)).sort((a, b) => a.value - b.value);
  if (!v.length) return [0, 1];
  // Costs add up, so their scale is anchored at the largest one and always spans ten doublings.
  if (m.cost) {
    const top = v.at(-1)!.value;
    return [top / 1024, top];
  }
  const total = v.reduce((s, x) => s + x.weight, 0);
  const at = (p: number) => {
    let s = 0;
    return (v.find(x => (s += x.weight) >= p * total) ?? v.at(-1)!).value;
  };
  const lo = at(0.02),
    hi = at(0.98),
    min = v[0].value,
    max = v.at(-1)!.value;
  return hi > lo ? [lo, hi] : [min, max > min ? max : min + (Math.abs(min) || 1) * 1e-6];
}

/** Position in the ramp, 0..1, where 1 is always "look here". NaN when there is no value. */
export function metricPosition(m: Metric, [lo, hi]: [number, number], x: number): number {
  if (Number.isNaN(x)) return NaN;
  const f = m.log ? (v: number) => Math.log(Math.max(v, 1e-300)) : (v: number) => v;
  const t = Math.min(1, Math.max(0, (f(Math.min(x, Number.MAX_VALUE)) - f(lo)) / (f(hi) - f(lo))));
  return m.invert ? 1 - t : t;
}
