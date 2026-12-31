/** Map tiles: aggregated blocks of a tensor at power-of-two zoom levels, independent per axis. */
import type { TensorRef } from './model.ts';
import { readRows, rowsPerChunk } from './reader.ts';

export const TILE = 512;

/** Level lr means one cell covers 2^lr rows; likewise lc for columns. Level 0 is raw values. */
export interface TileKey {
  lr: number;
  lc: number;
  tr: number;
  tc: number;
}

/** Four floats per cell: signed peak, RMS, mean, fraction of non-finite values. */
export interface Tile {
  rows: number;
  cols: number;
  data: Float32Array;
}

export const baseLevel = (n: number): number => Math.max(0, Math.ceil(Math.log2(n / TILE)));

/** With `b` given, the tile shows a - b. */
export async function computeTile(a: TensorRef, b: TensorRef | null, k: TileKey): Promise<Tile> {
  const spanR = TILE * 2 ** k.lr,
    spanC = TILE * 2 ** k.lc;
  const r0 = k.tr * spanR,
    r1 = Math.min(a.rows, r0 + spanR);
  const c0 = k.tc * spanC,
    c1 = Math.min(a.cols, c0 + spanC);
  if (r0 >= r1 || c0 >= c1) throw new Error('Tile outside tensor');
  const sr = 2 ** k.lr,
    sc = 2 ** k.lc;
  const rows = Math.ceil((r1 - r0) / sr),
    cols = Math.ceil((c1 - c0) / sc),
    cells = rows * cols;
  const peak = new Float32Array(cells),
    mag = new Float32Array(cells);
  const sum = new Float64Array(cells),
    sq = new Float64Array(cells);
  const n = new Uint32Array(cells),
    bad = new Uint32Array(cells);

  const step = rowsPerChunk(a.cols);
  for (let from = r0; from < r1; from += step) {
    const to = Math.min(r1, from + step);
    const [x, y] = await Promise.all([readRows(a, from, to), b ? readRows(b, from, to) : null]);
    for (let r = from; r < to; r++) {
      const src = (r - from) * a.cols,
        row = Math.floor((r - r0) / sr) * cols;
      for (let c = c0; c < c1; c++) {
        const cell = row + Math.floor((c - c0) / sc);
        const v = y ? x[src + c] - y[src + c] : x[src + c];
        n[cell]++;
        if (v - v !== 0) {
          bad[cell]++;
          continue;
        }
        const m = v < 0 ? -v : v;
        if (m > mag[cell]) {
          mag[cell] = m;
          peak[cell] = v;
        }
        sum[cell] += v;
        sq[cell] += v * v;
      }
    }
  }
  const data = new Float32Array(cells * 4);
  for (let i = 0; i < cells; i++) {
    const ok = n[i] - bad[i];
    data[i * 4] = peak[i];
    data[i * 4 + 1] = ok ? Math.sqrt(sq[i] / ok) : 0;
    data[i * 4 + 2] = ok ? sum[i] / ok : 0;
    data[i * 4 + 3] = bad[i] / n[i];
  }
  return { rows, cols, data };
}
