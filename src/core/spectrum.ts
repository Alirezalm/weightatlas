/** Singular values of a tensor (or of the change between two), via the Gram matrix of its short side. */
import type { TensorRef } from './model.ts';
import { readRows, rowsPerChunk } from './reader.ts';

export const MAX_SIDE = 2048;
/** Multiply-adds allowed for the Gram matrix; beyond this the long side is sampled. */
const BUDGET = 6e9;

export interface Spectrum {
  /** Descending. */
  values: Float64Array;
  /** exp(entropy) of the normalised energy: how many directions really carry the matrix. */
  effectiveRank: number;
  /** ||A||_F^2 / sigma_1^2 */
  stableRank: number;
  /** Directions needed for 90% of the energy. */
  rank90: number;
  /** Largest singular value expected from random noise of the same size and variance. */
  noiseEdge: number;
  aboveNoise: number;
  /** Fraction of the long side that was read; below 1 the result is an estimate. */
  sampled: number;
}

export async function computeSpectrum(a: TensorRef, b: TensorRef | null): Promise<Spectrum> {
  const { rows, cols } = a,
    n = Math.min(rows, cols),
    long = Math.max(rows, cols);
  if (n > MAX_SIDE) throw new Error(`Spectrum supports matrices whose short side is at most ${MAX_SIDE}`);
  const m = Math.min(long, Math.max(n, Math.floor(BUDGET / ((n * n) / 2))));
  const tall = rows >= cols;
  const pick = (i: number) => Math.floor((i * long) / m);
  const vec = new Float32Array(n * m); // n vectors of length m, one per short-side index

  const step = rowsPerChunk(cols);
  let next = 0;
  for (let r0 = 0; r0 < rows; r0 += step) {
    const r1 = Math.min(rows, r0 + step);
    if (tall && (next >= m || pick(next) >= r1)) continue;
    const [x, y] = await Promise.all([readRows(a, r0, r1), b ? readRows(b, r0, r1) : null]);
    const at = (i: number) => {
      const v = y ? x[i] - y[i] : x[i];
      return v - v === 0 ? v : 0;
    };
    if (tall) {
      for (; next < m && pick(next) < r1; next++) {
        const src = (pick(next) - r0) * cols;
        for (let c = 0; c < n; c++) vec[c * m + next] = at(src + c);
      }
    } else {
      for (let r = r0; r < r1; r++) for (let j = 0; j < m; j++) vec[r * m + j] = at((r - r0) * cols + pick(j));
    }
  }

  const g = new Float64Array(n * n),
    BLOCK = 1024;
  for (let k0 = 0; k0 < m; k0 += BLOCK) {
    const k1 = Math.min(m, k0 + BLOCK),
      k4 = k0 + ((k1 - k0) & ~3);
    for (let i = 0; i < n; i++) {
      for (let j = 0; j <= i; j++) {
        let p = i * m + k0,
          q = j * m + k0,
          s0 = 0,
          s1 = 0,
          s2 = 0,
          s3 = 0,
          k = k0;
        for (; k < k4; k += 4, p += 4, q += 4) {
          s0 += vec[p] * vec[q];
          s1 += vec[p + 1] * vec[q + 1];
          s2 += vec[p + 2] * vec[q + 2];
          s3 += vec[p + 3] * vec[q + 3];
        }
        for (; k < k1; k++, p++, q++) s0 += vec[p] * vec[q];
        g[i * n + j] += s0 + s1 + s2 + s3;
      }
    }
  }
  for (let i = 0; i < n; i++) for (let j = 0; j < i; j++) g[j * n + i] = g[i * n + j];

  const scale = long / m;
  const eig = symmetricEigenvalues(g, n).sort().reverse();
  const values = Float64Array.from(eig, v => Math.sqrt(Math.max(0, v) * scale));
  const energy = values.reduce((s, v) => s + v * v, 0);
  let entropy = 0,
    cum = 0,
    rank90 = 0;
  for (const v of values) {
    const p = energy ? (v * v) / energy : 0;
    if (p > 0) entropy -= p * Math.log(p);
    if (cum < 0.9 && energy) {
      cum += p;
      rank90++;
    }
  }
  const noiseEdge = Math.sqrt(energy / (rows * cols)) * (Math.sqrt(rows) + Math.sqrt(cols));
  return {
    values,
    effectiveRank: energy ? Math.exp(entropy) : 0,
    stableRank: energy ? energy / values[0] ** 2 : 0,
    rank90,
    noiseEdge,
    aboveNoise: values.filter(v => v > noiseEdge * 1.02).length,
    sampled: m / long,
  };
}

/** Householder tridiagonalisation then implicit QL. Destroys `a` (row-major, symmetric). */
export function symmetricEigenvalues(a: Float64Array, n: number): Float64Array {
  const d = new Float64Array(n),
    e = new Float64Array(n),
    v = new Float64Array(n),
    p = new Float64Array(n);
  for (let k = 0; k < n - 2; k++) {
    d[k] = a[k * n + k];
    let norm = 0;
    for (let i = k + 1; i < n; i++) {
      v[i] = a[k * n + i];
      norm += v[i] * v[i];
    }
    norm = Math.sqrt(norm);
    if (norm === 0) {
      e[k] = 0;
      continue;
    }
    const alpha = v[k + 1] > 0 ? -norm : norm;
    e[k] = alpha;
    v[k + 1] -= alpha;
    let vv = 0;
    for (let i = k + 1; i < n; i++) vv += v[i] * v[i];
    const beta = 2 / vv;
    let pv = 0;
    for (let i = k + 1; i < n; i++) {
      const row = i * n;
      let s = 0;
      for (let j = k + 1; j < n; j++) s += a[row + j] * v[j];
      p[i] = beta * s;
      pv += p[i] * v[i];
    }
    const h = (beta * pv) / 2;
    for (let i = k + 1; i < n; i++) p[i] -= h * v[i];
    for (let i = k + 1; i < n; i++) {
      const row = i * n,
        vi = v[i],
        pi = p[i];
      for (let j = k + 1; j < n; j++) a[row + j] -= vi * p[j] + pi * v[j];
    }
  }
  if (n >= 2) {
    d[n - 2] = a[(n - 2) * n + n - 2];
    e[n - 2] = a[(n - 2) * n + n - 1];
  }
  d[n - 1] = a[n * n - 1];

  // Tolerance relative to the whole matrix: low-rank inputs have near-zero diagonals that would never pass a local test.
  let norm = 0;
  for (let i = 0; i < n; i++) norm = Math.max(norm, Math.abs(d[i]) + Math.abs(e[i]));
  const eps = Number.EPSILON * norm;
  for (let l = 0; l < n; l++) {
    for (let iter = 0; ; iter++) {
      let m = l;
      for (; m < n - 1; m++) if (Math.abs(e[m]) <= eps) break;
      if (m === l) break;
      if (iter > 60) throw new Error('Eigenvalue iteration did not converge');
      let g = (d[l + 1] - d[l]) / (2 * e[l]),
        r = Math.hypot(g, 1);
      g = d[m] - d[l] + e[l] / (g + (g >= 0 ? r : -r));
      let s = 1,
        c = 1,
        q = 0,
        i = m - 1;
      for (; i >= l; i--) {
        const f = s * e[i],
          b = c * e[i];
        e[i + 1] = r = Math.hypot(f, g);
        if (r === 0) {
          d[i + 1] -= q;
          e[m] = 0;
          break;
        }
        s = f / r;
        c = g / r;
        g = d[i + 1] - q;
        r = (d[i] - g) * s + 2 * c * b;
        q = s * r;
        d[i + 1] = g + q;
        g = c * r - b;
      }
      if (r === 0 && i >= l) continue;
      d[l] -= q;
      e[l] = g;
      e[m] = 0;
    }
  }
  return d;
}
