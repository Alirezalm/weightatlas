/** Reads tensor values row by row, dequantizing on the way when needed. */
import { decode, dtypeBytes, type Values } from './dtype.ts';
import type { Part, Quant, Scale, TensorRef } from './model.ts';
import { readBytes } from './source.ts';

/** Values per chunk; keeps worker memory flat no matter how large the tensor is. */
export const CHUNK = 1 << 21;

export const rowsPerChunk = (cols: number): number => Math.max(1, Math.floor(CHUNK / Math.max(1, cols)));

export async function readRaw(ref: TensorRef, r0: number, r1: number): Promise<ArrayBuffer> {
  const b = dtypeBytes(ref.part.dtype) * ref.cols;
  return readBytes(ref.part.src, ref.part.start + r0 * b, ref.part.start + r1 * b);
}

export async function readRows(ref: TensorRef, r0: number, r1: number): Promise<Values> {
  return ref.quant ? readQuantRows(ref, ref.quant, r0, r1) : toWeights(ref, await readRaw(ref, r0, r1), r0, r1);
}

/** The weights in rows that were already read with `readRaw`. */
export async function toWeights(ref: TensorRef, raw: ArrayBuffer, r0: number, r1: number): Promise<Values> {
  const values = decode(ref.part.dtype, raw);
  if (ref.scale) await multiply(values, ref, ref.scale, r0, r1);
  return values;
}

async function multiply(v: Values, ref: TensorRef, s: Scale, r0: number, r1: number): Promise<void> {
  const across = Math.ceil(ref.cols / s.cols),
    first = Math.floor(r0 / s.rows),
    last = Math.ceil(r1 / s.rows);
  const read = (p: Part) => {
    const b = dtypeBytes(p.dtype) * across;
    return readBytes(p.src, p.start + first * b, p.start + last * b).then(x => decode(p.dtype, x));
  };
  const [scales, zeros, order] = await Promise.all([
    read(s.scales),
    s.zeros && read(s.zeros),
    s.order && readBytes(s.order.src, s.order.start, s.order.end).then(x => decode(s.order!.dtype, x)),
  ]);
  if (order?.some(x => x !== 0)) throw new Error('The numbers are in the order of an old version of bitsandbytes, which is not supported.');
  for (let r = r0, i = 0; r < r1; r++) {
    let at = (Math.floor(r / s.rows) - first) * across;
    for (let c = 0; c < ref.cols; at++) {
      const scale = scales[at] / s.unit,
        zero = zeros ? zeros[at] : 0,
        end = Math.min(ref.cols, c + s.cols);
      for (; c < end; c++, i++) v[i] = (v[i] - zero) * scale;
    }
  }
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
