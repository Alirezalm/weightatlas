/** Safetensors header parsing and layout validation. */
import { dtypeBytes } from './dtype.ts';
import { readBytes, type SourceDesc } from './source.ts';

export interface RawTensor {
  name: string;
  dtype: string;
  shape: number[];
  /** Absolute byte range in the file. */
  start: number;
  end: number;
}

export interface Header {
  tensors: RawTensor[];
  metadata: Record<string, string>;
  /** Problems with the file layout, in plain words. */
  issues: string[];
}

const MAX_HEADER = 100_000_000; // same limit as the reference implementation

export async function readHeader(src: SourceDesc): Promise<Header> {
  if (src.size < 8) throw new Error(`${src.name} is too small to be a safetensors file`);
  const n = Number(new DataView(await readBytes(src, 0, 8)).getBigUint64(0, true));
  if (n > MAX_HEADER || n + 8 > src.size) throw new Error(`${src.name} is not a valid safetensors file (header length ${n})`);
  let json: Record<string, any>;
  try {
    json = JSON.parse(new TextDecoder().decode(await readBytes(src, 8, 8 + n)));
  } catch {
    throw new Error(`${src.name} has an unreadable header`);
  }
  return parseHeader(json, 8 + n, src.size);
}

export function parseHeader(json: Record<string, any>, dataStart: number, fileSize: number): Header {
  const issues: string[] = [];
  const tensors: RawTensor[] = [];
  for (const [name, t] of Object.entries(json)) {
    if (name === '__metadata__') continue;
    const [a, b] = (t?.data_offsets ?? []) as number[];
    if (!Array.isArray(t?.shape) || !Number.isFinite(a) || !Number.isFinite(b) || b < a || a < 0) {
      issues.push(`${name}: malformed header entry`);
      continue;
    }
    const shape = t.shape as number[],
      start = dataStart + a,
      end = dataStart + b;
    if (end > fileSize) {
      issues.push(`${name}: data runs past the end of the file (file is truncated)`);
      continue;
    }
    const size = dtypeBytes(t.dtype) * shape.reduce((x, y) => x * y, 1);
    if (dtypeBytes(t.dtype) && size !== b - a) {
      issues.push(`${name}: header reserves ${b - a} bytes but its shape needs ${size}`);
      continue;
    }
    tensors.push({ name, dtype: t.dtype, shape, start, end });
  }
  const sorted = [...tensors].sort((x, y) => x.start - y.start || x.end - y.end);
  let cursor = dataStart;
  for (const t of sorted) {
    if (t.start < cursor) issues.push(`${t.name}: overlaps the previous tensor's bytes`);
    else if (t.start > cursor && !issues.length) issues.push(`${t.start - cursor} unused bytes before ${t.name}`);
    cursor = Math.max(cursor, t.end);
  }
  if (cursor < fileSize && !issues.length) issues.push(`${fileSize - cursor} unused bytes at the end of the file`);
  return { tensors, metadata: json.__metadata__ ?? {}, issues };
}
