/** Builds the files of a model in memory. */
import { groupModels } from '../src/core/discover.ts';
import { loadModel, type Model } from '../src/core/model.ts';
import type { SourceDesc } from '../src/core/source.ts';

export const blob = (data: Uint8Array, name = 'model.safetensors'): SourceDesc => ({
  kind: 'file',
  id: name,
  name,
  size: data.length,
  mtime: 0,
  file: new Blob([data as BlobPart]),
});

/** A safetensors file from raw parts of any dtype. */
export function raw(parts: Record<string, { dtype: string; shape: number[]; data: ArrayBufferView }>): Uint8Array {
  const header: any = {};
  let at = 0;
  for (const [n, p] of Object.entries(parts)) header[n] = { dtype: p.dtype, shape: p.shape, data_offsets: [at, (at += p.data.byteLength)] };
  const head = new TextEncoder().encode(JSON.stringify(header)),
    out = new Uint8Array(8 + head.length + at);
  new DataView(out.buffer).setBigUint64(0, BigInt(head.length), true);
  out.set(head, 8);
  let q = 8 + head.length;
  for (const p of Object.values(parts)) {
    out.set(new Uint8Array(p.data.buffer, p.data.byteOffset, p.data.byteLength), q);
    q += p.data.byteLength;
  }
  return out;
}

/** Opens one model from all its files. Objects are written as JSON. */
export async function openFiles(files: Record<string, Uint8Array | object>): Promise<Model> {
  const [entry] = await groupModels(
    Object.entries(files).map(([name, x]) => ({
      path: `m/${name}`,
      desc: blob(x instanceof Uint8Array ? x : new TextEncoder().encode(JSON.stringify(x)), name),
    })),
  );
  return loadModel(entry);
}
export const open = (data: Uint8Array, config?: object): Promise<Model> =>
  openFiles({ 'model.safetensors': data, ...(config ? { 'config.json': config } : {}) });
