/** Safetensors dtypes and decoding of raw little-endian bytes into numbers. */

export type Values = Float32Array | Float64Array;
export type DtypeKind = 'float' | 'int' | 'opaque';

const BYTES: Record<string, [bytes: number, kind: DtypeKind]> = {
  F64: [8, 'float'],
  F32: [4, 'float'],
  F16: [2, 'float'],
  BF16: [2, 'float'],
  F8_E4M3: [1, 'float'],
  F8_E5M2: [1, 'float'],
  F8_E8M0: [1, 'float'],
  I64: [8, 'int'],
  U64: [8, 'int'],
  I32: [4, 'int'],
  U32: [4, 'int'],
  I16: [2, 'int'],
  U16: [2, 'int'],
  I8: [1, 'int'],
  U8: [1, 'int'],
  BOOL: [1, 'int'],
};

/** Bytes per element, or 0 when the dtype is unknown to us. */
export const dtypeBytes = (d: string): number => BYTES[d]?.[0] ?? 0;
export const dtypeKind = (d: string): DtypeKind => BYTES[d]?.[1] ?? 'opaque';

let f16Table: Float32Array | null = null;
function halfTable(): Float32Array {
  if (f16Table) return f16Table;
  const t = new Float32Array(65536);
  for (let h = 0; h < 65536; h++) {
    const s = h & 0x8000 ? -1 : 1,
      e = (h >> 10) & 31,
      m = h & 1023;
    t[h] = e === 0 ? s * m * 2 ** -24 : e === 31 ? (m ? NaN : s * Infinity) : s * (1 + m / 1024) * 2 ** (e - 15);
  }
  return (f16Table = t);
}

function e4m3(b: number): number {
  const s = b & 0x80 ? -1 : 1,
    e = (b >> 3) & 15,
    m = b & 7;
  if (e === 15 && m === 7) return NaN; // this format has no infinities
  return e === 0 ? s * (m / 8) * 2 ** -6 : s * (1 + m / 8) * 2 ** (e - 7);
}

/** The value of each byte. Powers of two have no sign, so only scales are stored that way. */
const BYTE_VALUES: Record<string, (b: number) => number> = {
  F8_E4M3: e4m3,
  F8_E5M2: b => halfTable()[b << 8],
  F8_E8M0: b => (b === 255 ? NaN : 2 ** (b - 127)),
};
const byteTables = new Map<string, Float32Array>();
function byteTable(dtype: string): Float32Array {
  let t = byteTables.get(dtype);
  if (!t) byteTables.set(dtype, (t = Float32Array.from({ length: 256 }, (_, b) => BYTE_VALUES[dtype](b))));
  return t;
}

/**
 * Decode a buffer. Types that fit exactly in float32 decode to Float32Array;
 * wider ones use Float64Array so nothing overflows into a false infinity.
 */
export function decode(dtype: string, buf: ArrayBuffer): Values {
  switch (dtype) {
    case 'F32':
      return new Float32Array(buf);
    case 'F64':
      return new Float64Array(buf);
    case 'BF16': {
      const src = new Uint16Array(buf),
        bits = new Uint32Array(src.length);
      for (let i = 0; i < src.length; i++) bits[i] = src[i] << 16;
      return new Float32Array(bits.buffer);
    }
    case 'F16': {
      const src = new Uint16Array(buf),
        out = new Float32Array(src.length),
        t = halfTable();
      for (let i = 0; i < src.length; i++) out[i] = t[src[i]];
      return out;
    }
    case 'F8_E4M3':
    case 'F8_E5M2':
    case 'F8_E8M0': {
      const src = new Uint8Array(buf),
        out = new Float32Array(src.length),
        t = byteTable(dtype);
      for (let i = 0; i < src.length; i++) out[i] = t[src[i]];
      return out;
    }
    case 'I32':
      return Float64Array.from(new Int32Array(buf));
    case 'U32':
      return Float64Array.from(new Uint32Array(buf));
    case 'I64':
      return Float64Array.from(new BigInt64Array(buf) as unknown as ArrayLike<bigint>, Number);
    case 'U64':
      return Float64Array.from(new BigUint64Array(buf) as unknown as ArrayLike<bigint>, Number);
    case 'I16':
      return Float32Array.from(new Int16Array(buf));
    case 'U16':
      return Float32Array.from(new Uint16Array(buf));
    case 'I8':
      return Float32Array.from(new Int8Array(buf));
    case 'U8':
    case 'BOOL':
      return Float32Array.from(new Uint8Array(buf));
    default:
      throw new Error(`Cannot decode dtype ${dtype}`);
  }
}
