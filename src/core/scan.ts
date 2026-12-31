/** One streaming pass over a tensor (or a pair of tensors) that yields every statistic we show. */
import type { TensorRef } from './model.ts';
import type { Values } from './dtype.ts';
import { readRaw, readRows, rowsPerChunk, toWeights } from './reader.ts';
import { readBytes } from './source.ts';

export const HIST_BINS = 2048;
export const THUMB = 64;

/** Exact counts over the symmetric range [-range, range]; range is always a power of two. */
export interface Hist {
  range: number;
  bins: Uint32Array;
}
export interface Thumb {
  rows: number;
  cols: number;
  rms: Float32Array;
}

export interface Stats {
  count: number;
  nan: number;
  inf: number;
  zeros: number;
  subnormal: number;
  min: number;
  max: number;
  absMax: number;
  mean: number;
  std: number;
  rms: number;
  /** 3 for a Gaussian, large for heavy tails, never below 1. Not the excess over a Gaussian, which can be negative. */
  kurtosis: number;
  hist: Hist;
  /** Counts by binary exponent; index e holds |x| in [2^(e-127), 2^(e-126)). */
  exponents: Uint32Array;
  thumb: Thumb;
  /** Rows and columns in which every value is exactly zero. */
  deadRows: number;
  deadCols: number;
  /** Largest column RMS divided by the median column RMS (NaN for vectors). */
  colPeak: number;
  colPeakIndex: number;
  rowPeak: number;
  rowPeakIndex: number;
  /** Signal-to-noise in dB if rounded to int4 (groups of 32, affine). NaN when not applicable. */
  q4: number;
  /** Signal-to-noise in dB if rounded to int8 (per row, symmetric). NaN when not applicable. */
  q8: number;
  /** True when F32 data would survive a cast to BF16 bit for bit. */
  fitsBf16: boolean;
  /** Content hash of the raw bytes and their scales, for finding duplicates. */
  hash: string;
}

/** RMS of the finite values in each row and column. NaN where there are none. */
export interface Marginals {
  rowRms: Float32Array;
  colRms: Float32Array;
}

/** Everything but `skipped` is NaN when no position could be compared. */
export interface DiffStats {
  /** ||A-B|| / ||A|| */
  relative: number;
  cosine: number;
  /** Signal-to-noise of B as an approximation of A, in dB. Infinity when identical. */
  sqnr: number;
  maxDelta: number;
  /** Fraction of values that differ at all. */
  changed: number;
  rmsDelta: number;
  /** Positions where either side is NaN or infinite; left out of the numbers above. */
  skipped: number;
  thumb: Thumb;
}
/** Whether all values are equal. Skipped positions leave that open. */
export const identical = (d: DiffStats): boolean => d.changed === 0 && d.skipped === 0;

export class HistogramBuilder {
  range = 0;
  bins = new Uint32Array(HIST_BINS);

  /** Grow the range by doubling: pairs of bins merge exactly, so no count is ever approximated. */
  fit(absMax: number): void {
    if (this.range === 0) {
      this.range = absMax > 0 ? 2 ** Math.max(-140, Math.floor(Math.log2(absMax)) + 1) : 2 ** -140;
      return;
    }
    while (absMax >= this.range) {
      const old = this.bins,
        next = new Uint32Array(HIST_BINS),
        half = HIST_BINS / 2;
      for (let i = 0; i < HIST_BINS; i++) next[half + Math.floor((i - half) / 2)] += old[i];
      this.bins = next;
      this.range *= 2;
    }
  }
}

class Grid {
  rows: number;
  cols: number;
  sum: Float64Array;
  n: Float64Array;
  private rowOf: (r: number) => number;
  readonly colCell: Uint16Array;
  constructor(rows: number, cols: number) {
    this.rows = Math.min(THUMB, rows);
    this.cols = Math.min(THUMB, cols);
    this.sum = new Float64Array(this.rows * this.cols);
    this.n = new Float64Array(this.rows * this.cols);
    this.rowOf = r => Math.floor((r * this.rows) / rows);
    this.colCell = new Uint16Array(cols);
    for (let c = 0; c < cols; c++) this.colCell[c] = Math.floor((c * this.cols) / cols);
  }
  base(r: number): number {
    return this.rowOf(r) * this.cols;
  }
  done(): Thumb {
    const rms = new Float32Array(this.sum.length);
    for (let i = 0; i < rms.length; i++) rms[i] = this.n[i] ? Math.sqrt(this.sum[i] / this.n[i]) : NaN;
    return { rows: this.rows, cols: this.cols, rms };
  }
}

const f32 = new Float32Array(1),
  u32 = new Uint32Array(f32.buffer);
const GROUP = 32;

export async function scanTensor(ref: TensorRef): Promise<{ stats: Stats; marginals: Marginals }> {
  const { rows, cols } = ref;
  const total = rows * cols;
  let nan = 0,
    inf = 0,
    zeros = 0,
    subnormal = 0,
    min = Infinity,
    max = -Infinity;
  let s1 = 0,
    s2 = 0,
    s3 = 0,
    s4 = 0,
    errQ4 = 0,
    errQ8 = 0;
  let h1 = 0x811c9dc5,
    h2 = 0x9e3779b9,
    lowBits = 0;
  const mix = (bytes: ArrayBuffer) => {
    const words = new Uint32Array(bytes, 0, bytes.byteLength >> 2);
    let a = h1,
      b = h2,
      low = lowBits;
    for (let i = 0; i < words.length; i++) {
      const w = words[i];
      a = Math.imul(a ^ w, 0x01000193);
      b = Math.imul(b + w, 0x85ebca6b) ^ (b >>> 13);
      low |= w;
    }
    for (const byte of new Uint8Array(bytes, words.length * 4)) a = Math.imul(a ^ byte, 0x01000193);
    h1 = a;
    h2 = b;
    lowBits = low;
  };
  const hist = new HistogramBuilder(),
    exponents = new Uint32Array(256);
  const grid = new Grid(rows, cols);
  const colSum = new Float64Array(cols),
    colZeros = new Uint32Array(cols),
    colBad = new Uint32Array(cols),
    rowRms = new Float32Array(rows);
  let deadRows = 0;
  const isF32 = ref.part.dtype === 'F32';
  const isInt = /^[IUB](?!F)/.test(ref.part.dtype) && !ref.quant;
  const quantizable = !ref.quant && !isInt && rows > 1 && cols >= GROUP;
  const step = rowsPerChunk(cols);

  for (let r0 = 0; r0 < rows; r0 += step) {
    const r1 = Math.min(rows, r0 + step);
    const raw = await readRaw2(ref, r0, r1);
    if (raw.bytes) mix(raw.bytes);
    const v = raw.values;
    const bitsView = v instanceof Float32Array ? new Uint32Array(v.buffer, v.byteOffset, v.length) : null;

    let absMax = 0;
    for (let i = 0; i < v.length; i++) {
      const x = v[i];
      if (x - x !== 0) continue;
      if (x < min) min = x;
      if (x > max) max = x;
      const a = x < 0 ? -x : x;
      if (a > absMax) absMax = a;
    }
    hist.fit(absMax);
    const bins = hist.bins,
      half = HIST_BINS / 2,
      inv = half / hist.range;

    for (let r = r0, i = 0; r < r1; r++) {
      const base = grid.base(r),
        rowStart = i,
        zerosBefore = zeros;
      let rowSum = 0,
        rMax = 0,
        rowBad = 0;
      for (let c = 0; c < cols; c++, i++) {
        const x = v[i];
        if (x - x !== 0) {
          if (Number.isNaN(x)) nan++;
          else inf++;
          rowBad++;
          colBad[c]++;
          continue;
        }
        let e: number;
        if (bitsView) e = (bitsView[i] >>> 23) & 255;
        else {
          f32[0] = x;
          e = (u32[0] >>> 23) & 255;
        }
        if (x === 0) {
          zeros++;
          colZeros[c]++;
        } else {
          exponents[e]++;
          if (e === 0) subnormal++;
        }
        const a = x < 0 ? -x : x,
          q = x * x;
        s1 += x;
        rowSum += q;
        s3 += q * x;
        s4 += q * q;
        bins[Math.floor(x * inv) + half]++;
        if (a > rMax) rMax = a;
        colSum[c] += q;
        const cell = base + grid.colCell[c];
        grid.sum[cell] += q;
        grid.n[cell]++;
      }
      s2 += rowSum;
      rowRms[r] = Math.sqrt(rowSum / (cols - rowBad)); // 0 / 0 is NaN: a row without finite values has no RMS.
      if (zeros - zerosBefore === cols) deadRows++;
      if (quantizable && !rowBad) {
        const d8 = rMax / 127;
        for (let g = rowStart; g < i; g += GROUP) {
          const end = Math.min(i, g + GROUP);
          let lo = v[g],
            hi = v[g];
          for (let k = g + 1; k < end; k++) {
            const x = v[k];
            if (x < lo) lo = x;
            else if (x > hi) hi = x;
          }
          const d4 = (hi - lo) / 15;
          for (let k = g; k < end; k++) {
            const x = v[k];
            if (d4 > 0) {
              const e = x - (Math.floor((x - lo) / d4 + 0.5) * d4 + lo);
              errQ4 += e * e;
            }
            if (d8 > 0) {
              const e = x - Math.floor(x / d8 + 0.5) * d8;
              errQ8 += e * e;
            }
          }
        }
      }
    }
  }

  for (const p of [ref.scale?.scales, ref.scale?.zeros]) if (p) mix(await readBytes(p.src, p.start, p.end));

  const n = total - nan - inf;
  const mean = n ? s1 / n : NaN,
    m2 = s2 / n;
  const variance = Math.max(0, m2 - mean * mean);
  const m4 = s4 / n - (4 * mean * s3) / n + 6 * mean * mean * m2 - 3 * mean ** 4;
  // Rounding noise can fake a tiny variance for constant tensors.
  const std = min === max ? 0 : Math.sqrt(variance);
  const colRms = new Float32Array(cols);
  for (let c = 0; c < cols; c++) colRms[c] = Math.sqrt(colSum[c] / (rows - colBad[c]));
  const matrix = rows >= 16 && cols >= 16;
  const cp = matrix ? peak(colRms) : NO_PEAK,
    rp = matrix ? peak(rowRms) : NO_PEAK;
  const db = (err: number) => (!quantizable || nan + inf > 0 || s2 === 0 ? NaN : err === 0 ? Infinity : 10 * Math.log10(s2 / err));

  return {
    stats: {
      count: total,
      nan,
      inf,
      zeros,
      subnormal,
      min: n ? min : NaN,
      max: n ? max : NaN,
      absMax: n ? Math.max(Math.abs(min), Math.abs(max)) : NaN,
      mean,
      std,
      rms: Math.sqrt(m2),
      kurtosis: std > 0 ? m4 / (variance * variance) : NaN,
      hist: { range: hist.range, bins: hist.bins },
      exponents,
      thumb: grid.done(),
      deadRows: rows > 1 ? deadRows : 0,
      deadCols: rows > 1 ? colZeros.reduce((sum, zero) => sum + (zero === rows ? 1 : 0), 0) : 0,
      colPeak: cp.ratio,
      colPeakIndex: cp.index,
      rowPeak: rp.ratio,
      rowPeakIndex: rp.index,
      q4: db(errQ4),
      q8: db(errQ8),
      fitsBf16: isF32 && total > 0 && nan + inf === 0 && (lowBits & 0xffff) === 0,
      hash: ref.quant ? '' : hex(h1) + hex(h2),
    },
    marginals: { rowRms, colRms },
  };
}

const NO_PEAK = { ratio: NaN, index: -1 };
const hex = (x: number) => (x >>> 0).toString(16).padStart(8, '0');

async function readRaw2(ref: TensorRef, r0: number, r1: number): Promise<{ values: Values; bytes: ArrayBuffer | null }> {
  if (ref.quant) return { values: await readRows(ref, r0, r1), bytes: null };
  const bytes = await readRaw(ref, r0, r1);
  return { values: await toWeights(ref, bytes, r0, r1), bytes };
}

/** The largest RMS in units of the median. Rows and columns without one are left out. */
function peak(rms: Float32Array): { ratio: number; index: number } {
  const known = rms.filter(x => !Number.isNaN(x)).sort(),
    top = known[known.length - 1],
    mid = (known[(known.length - 1) >> 1] + known[known.length >> 1]) / 2;
  return mid > 0 ? { ratio: top / mid, index: rms.indexOf(top) } : NO_PEAK;
}

/** Row and column profiles of a - b. */
export async function diffMarginals(a: TensorRef, b: TensorRef): Promise<Marginals> {
  const { rows, cols } = a,
    step = rowsPerChunk(cols),
    colSum = new Float64Array(cols),
    colBad = new Uint32Array(cols),
    rowRms = new Float32Array(rows);
  for (let r0 = 0; r0 < rows; r0 += step) {
    const r1 = Math.min(rows, r0 + step);
    const [x, y] = await Promise.all([readRows(a, r0, r1), readRows(b, r0, r1)]);
    for (let r = r0, i = 0; r < r1; r++) {
      let sum = 0,
        bad = 0;
      for (let c = 0; c < cols; c++, i++) {
        const d = x[i] - y[i];
        if (d - d !== 0) {
          bad++;
          colBad[c]++;
          continue;
        }
        sum += d * d;
        colSum[c] += d * d;
      }
      rowRms[r] = Math.sqrt(sum / (cols - bad));
    }
  }
  return { rowRms, colRms: Float32Array.from(colSum, (s, c) => Math.sqrt(s / (rows - colBad[c]))) };
}

export async function scanDiff(a: TensorRef, b: TensorRef): Promise<DiffStats> {
  const { rows, cols } = a,
    grid = new Grid(rows, cols),
    step = rowsPerChunk(cols);
  let aa = 0,
    bb = 0,
    ab = 0,
    dd = 0,
    maxDelta = 0,
    changed = 0,
    skipped = 0;
  for (let r0 = 0; r0 < rows; r0 += step) {
    const r1 = Math.min(rows, r0 + step);
    const [x, y] = await Promise.all([readRows(a, r0, r1), readRows(b, r0, r1)]);
    for (let r = r0, i = 0; r < r1; r++) {
      const base = grid.base(r);
      for (let c = 0; c < cols; c++, i++) {
        const p = x[i],
          q = y[i],
          d = p - q;
        if (d - d !== 0) {
          skipped++;
          continue;
        }
        aa += p * p;
        bb += q * q;
        ab += p * q;
        dd += d * d;
        if (d !== 0) {
          changed++;
          const m = d < 0 ? -d : d;
          if (m > maxDelta) maxDelta = m;
        }
        const cell = base + grid.colCell[c];
        grid.sum[cell] += d * d;
        grid.n[cell]++;
      }
    }
  }
  const n = rows * cols - skipped,
    known = (x: number) => (n ? x : NaN);
  return {
    relative: known(dd === 0 ? 0 : Math.sqrt(dd / aa)),
    cosine: known(dd === 0 ? 1 : ab / Math.sqrt(aa * bb)),
    sqnr: known(dd === 0 ? Infinity : 10 * Math.log10(aa / dd)),
    maxDelta: known(maxDelta),
    changed: changed / n,
    rmsDelta: Math.sqrt(dd / n),
    skipped,
    thumb: grid.done(),
  };
}
