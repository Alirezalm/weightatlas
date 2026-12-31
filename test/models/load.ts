/** Published models for the tests: the original config and tensor names, without the weights. See fetch.ts. */
import { readFile } from 'node:fs/promises';
import { groupModels } from '../../src/core/discover.ts';
import { dtypeBytes } from '../../src/core/dtype.ts';
import { loadModel, type Model } from '../../src/core/model.ts';
import { registerReader } from '../../src/core/source.ts';

export interface Published {
  source: string;
  config: Record<string, any>;
  /** Type and shape by name. "layers.{0-47}." stands for 48 names. */
  tensors: Record<string, string>;
}

export function expand(name: string): string[] {
  const set = /\{([\d,-]+)\}/.exec(name);
  if (!set) return [name];
  const numbers = set[1].split(',').flatMap(range => {
    const [from, to = from] = range.split('-').map(Number);
    return Array.from({ length: to - from + 1 }, (_, i) => from + i);
  });
  return numbers.flatMap(n => expand(name.slice(0, set.index) + n + name.slice(set.index + set[0].length)));
}

const headers = new Map<string, Uint8Array>();
registerReader('fs', async (d, start, end) => {
  const header = headers.get(d.id)!;
  if (end > header.length) throw new Error('Published models are stored without their weights');
  return header.slice(start, end).buffer as ArrayBuffer;
});

/** Loads a published model like a downloaded one. `change` can alter it first. */
export async function published(name: string, change: (p: Published) => void = () => {}): Promise<Model> {
  const p: Published = JSON.parse(await readFile(new URL(`${name}.json`, import.meta.url), 'utf8'));
  change(p);
  const entries: Record<string, object> = {};
  let at = 0;
  for (const [names, text] of Object.entries(p.tensors)) {
    const [dtype, ...shape] = text.split(' '),
      size = shape.reduce((n, x) => n * Number(x), dtypeBytes(dtype));
    for (const n of expand(names)) entries[n] = { dtype, shape: shape.map(Number), data_offsets: [at, (at += size)] };
  }
  const json = new TextEncoder().encode(JSON.stringify(entries)),
    header = new Uint8Array(8 + json.length),
    config = new Blob([JSON.stringify(p.config)]);
  new DataView(header.buffer).setBigUint64(0, BigInt(json.length), true);
  header.set(json, 8);
  headers.set(name, header);
  const file = { id: name, name: 'model.safetensors', size: header.length + at, mtime: 1 };
  const [entry] = groupModels([
    { path: `${name}/model.safetensors`, desc: { ...file, kind: 'fs', path: name } },
    {
      path: `${name}/config.json`,
      desc: { id: `${name} config`, name: 'config.json', size: config.size, mtime: 1, kind: 'file', file: config },
    },
  ]);
  return loadModel(entry);
}
