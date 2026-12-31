/** Reads tensor values row by row, dequantizing on the way when needed. */
import { decode, dtypeBytes, type Values } from './dtype.ts';
import type { Part, Quant, TensorRef } from './model.ts';
import { readBytes } from './source.ts';

/** Values per chunk; keeps worker memory flat no matter how large the tensor is. */
export const CHUNK = 1 << 21;

export const rowsPerChunk = (cols: number): number => Math.max(1, Math.floor(CHUNK / Math.max(1, cols)));

export async function readRaw(ref: TensorRef, r0: number, r1: number): Promise<ArrayBuffer> {
  const b = dtypeBytes(ref.part.dtype) * ref.cols;
  return readBytes(ref.part.src, ref.part.start + r0 * b, ref.part.start + r1 * b);
}

export async function readRows(ref: TensorRef, r0: number, r1: number): Promise<Values> {
  return ref.quant ? readQuantRows(ref, ref.quant, r0, r1) : decode(ref.part.dtype, await readRaw(ref, r0, r1));
}

async function readQuantRows(ref: TensorRef, q: Quant, r0: number, r1: number): Promise<Values> {
  const cols = ref.cols,
    groups = cols / q.group,
    rowBytes = (cols * q.bits) / 8;
  const p = ref.part;
  const small = (s: Part) => {
    const b = dtypeBytes(s.dtype) * groups;
    return readBytes(s.src, s.start + r0 * b, s.start + r1 * b).then(x => decode(s.dtype, x));
  };
  const [packed, scales, biases] = await Promise.all([
    readBytes(p.src, p.start + r0 * rowBytes, p.start + r1 * rowBytes).then(x => new Uint8Array(x)),
    small(q.scales),
    small(q.biases),
  ]);
  const n = (r1 - r0) * cols,
    out = new Float32Array(n),
    bits = q.bits,
    mask = (1 << bits) - 1;
  for (let g = 0, i = 0; i < n; g++) {
    const s = scales[g],
      b = biases[g];
    for (let k = 0; k < q.group; k++, i++) {
      const at = i * bits,
        byte = Math.floor(at / 8);
      const word = packed[byte] | ((packed[byte + 1] ?? 0) << 8);
      out[i] = ((word >> (at & 7)) & mask) * s + b;
    }
  }
  return out;
}
