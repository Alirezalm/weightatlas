/** Singular values of a tensor (or of the change between two), via the Gram matrix of its short side. */
import { plural } from './format.ts';
import type { TensorRef } from './model.ts';
import { readRows, rowsPerChunk } from './reader.ts';

export const MAX_SIDE = 2048;
/** Values held in memory at once. */
const BLOCK = 1 << 25;

export interface Spectrum {
  /** Descending. */
  values: Float64Array;
  /** exp(entropy) of the normalised energy: how many directions really carry the matrix. */
  effectiveRank: number;
  /** ||A||_F^2 / sigma_1^2 */
  stableRank: number;
  /** Directions needed for 90% of the energy. */
  rank90: number;
  /** Directions that random noise does not reach, see noiseLimit. */
  aboveNoise: number;
}

/** Reads every value. A sample of the long side would have other ranks than the whole matrix. */
export async function computeSpectrum(a: TensorRef, b: TensorRef | null, block = BLOCK): Promise<Spectrum> {
  const { rows, cols } = a,
    n = Math.min(rows, cols),
    long = Math.max(rows, cols),
    tall = rows >= cols,
    step = rowsPerChunk(cols);
  if (n > MAX_SIDE) throw new Error(`Spectrum supports matrices whose short side is at most ${MAX_SIDE}`);
  // One vector for each index of the short side, holding a part of the long side. Files store whole rows, so a wide
  // matrix that is larger than a block is read again for each part.
  const most = Math.max(1, Math.floor(block / n)),
    size = Math.min(long, tall ? Math.min(step, most) : most),
    side = Math.ceil(n / 4) * 4, // Rows of zeros at the end, because the products are made four rows at a time.
    vec = new Float32Array(side * size);
  let bad = 0;
  const eachPart = async (use: () => void): Promise<void> => {
    for (let from = 0; from < long; from += size) {
      const to = Math.min(long, from + size),
        [first, last] = tall ? [from, to] : [0, rows];
      if (to - from < size) vec.fill(0);
      for (let r0 = first; r0 < last; r0 += step) {
        const r1 = Math.min(last, r0 + step),
          [x, y] = await Promise.all([readRows(a, r0, r1), b ? readRows(b, r0, r1) : null]);
        for (let r = r0; r < r1; r++) {
          const row = (r - r0) * cols;
          for (let c = tall ? 0 : from; c < (tall ? cols : to); c++) {
            const v = y ? x[row + c] - y[row + c] : x[row + c];
            if (v - v !== 0) bad++;
            vec[tall ? c * size + r - from : r * size + c - from] = v;
          }
        }
      }
      use();
    }
  };

  // Noise in large rows or columns would pass as structure. Scaling both to the same size keeps the rank, but makes such
  // noise even. The sizes depend on each other: these are the ones of the short side, with the long side already scaled.
  const energies = new Float64Array(n),
    filled = { long: 0, short: 0 };
  await eachPart(() => {
    filled.long += scaleLongSide(vec, size, null);
    for (let i = 0; i < n; i++) for (let k = i * size; k < (i + 1) * size; k++) energies[i] += vec[k] * vec[k];
  });
  if (bad) throw new Error(`${plural(bad, 'value')} ${bad > 1 ? 'are' : 'is'} NaN or infinity, so the matrix has no singular values`);
  filled.short = energies.filter(e => e > 0).length;

  const products = new Float64Array(side * side),
    scaled = new Float64Array(side * side);
  await eachPart(() => {
    addProducts(products, vec, side, size);
    scaleLongSide(vec, size, energies);
    addProducts(scaled, vec, side, size);
  });

  const values = eigenvalues(products, side, n, () => 1).map(v => Math.sqrt(Math.max(0, v))),
    lengths = Float64Array.from(energies, (_, i) => Math.sqrt(scaled[i * side + i])),
    limit = noiseLimit(filled.long, filled.short) / filled.long,
    aboveNoise = eigenvalues(scaled, side, n, (i, j) => lengths[i] * lengths[j] || 1).filter(v => v > limit).length;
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
  return {
    values,
    effectiveRank: energy ? Math.exp(entropy) : 0,
    stableRank: energy ? energy / values[0] ** 2 : 0,
    rank90,
    aboveNoise,
  };
}

/**
 * The square of the largest singular value stays below this in 99.9% of all matrices of independent noise with a
 * variance of one: the edge of Marchenko and Pastur, plus how far the law of Tracy and Widom lets it vary.
 */
function noiseLimit(rows: number, cols: number): number {
  const r = Math.sqrt(rows - 0.5),
    c = Math.sqrt(cols - 0.5);
  return (r + c) ** 2 + 3.2724 * (r + c) * (1 / r + 1 / c) ** (1 / 3);
}

/**
 * Gives every index of the long side the same energy over all vectors. The vectors are first divided by the square root
 * of their own `energies`, if these are known, so that a large one does not count more. Returns how many are not zero.
 */
function scaleLongSide(vec: Float32Array, size: number, energies: Float64Array | null): number {
  const sums = new Float64Array(size),
    factor = (i: number) => (energies ? (energies[i] > 0 ? 1 / Math.sqrt(energies[i]) : 0) : 1);
  for (let i = 0; i * size < vec.length; i++) {
    const f = factor(i);
    for (let k = 0, p = i * size; k < size; k++, p++) sums[k] += (vec[p] * f) ** 2;
  }
  const scale = sums.map(s => (s > 0 ? 1 / Math.sqrt(s) : 0));
  for (let i = 0; i * size < vec.length; i++) {
    const f = factor(i);
    for (let k = 0, p = i * size; k < size; k++, p++) vec[p] *= f * scale[k];
  }
  return sums.reduce((n, s) => n + (s > 0 ? 1 : 0), 0);
}

/** Eigenvalues of the first `n` rows and columns of `lower`, each value divided by `by`. Descending. */
function eigenvalues(lower: Float64Array, side: number, n: number, by: (i: number, j: number) => number): Float64Array {
  const g = new Float64Array(n * n);
  for (let i = 0; i < n; i++) for (let j = 0; j <= i; j++) g[i * n + j] = g[j * n + i] = lower[i * side + j] / by(i, j);
  return symmetricEigenvalues(g, n).sort().reverse();
}

/**
 * Adds the dot products of `n` vectors with `size` values each to the lower triangle of `sum`. Two vectors against four
 * at a time reuse the values that were loaded, which is twice as fast as one pair at a time. `n` is a multiple of four.
 */
function addProducts(sum: Float64Array, vec: Float32Array, n: number, size: number): void {
  const PART = 1024; // values of a vector that fit into the processor cache together with all others
  for (let k = 0; k < size; k += PART) {
    const length = Math.min(PART, size - k);
    for (let i = 0; i < n; i += 2)
      for (let j = 0; j <= i + 1; j += 4) {
        let p = i * size + k,
          q = p + size,
          a = j * size + k,
          b = a + size,
          c = b + size,
          d = c + size;
        let p0 = 0,
          p1 = 0,
          p2 = 0,
          p3 = 0,
          q0 = 0,
          q1 = 0,
          q2 = 0,
          q3 = 0;
        for (const end = p + length; p < end; p++, q++, a++, b++, c++, d++) {
          const x = vec[p],
            y = vec[q],
            va = vec[a],
            vb = vec[b],
            vc = vec[c],
            vd = vec[d];
          p0 += x * va;
          p1 += x * vb;
          p2 += x * vc;
          p3 += x * vd;
          q0 += y * va;
          q1 += y * vb;
          q2 += y * vc;
          q3 += y * vd;
        }
        const at = i * n + j;
        sum[at] += p0;
        sum[at + 1] += p1;
        sum[at + 2] += p2;
        sum[at + 3] += p3;
        sum[at + n] += q0;
        sum[at + n + 1] += q1;
        sum[at + n + 2] += q2;
        sum[at + n + 3] += q3;
      }
  }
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
