/** Published models for the tests: the original config and tensor names, without the weights. See fetch.ts. */
import { readdirSync } from 'node:fs';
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

/**
 * For these there is no estimate: an unknown packing, architectures without an adapter, a model that reads in both directions,
 * and one with scales for a KV cache whose type is not in config.json.
 */
const UNSUPPORTED = ['bitnet-2b', 'qwen3-next-80b', 'embeddinggemma-300m', 'llama-3.1-8b-fp8'];
/** Built like the smaller DeepSeek V4, but with 150,000 tensors. Only the test for the numbers that its authors state loads it. */
const LARGE = ['deepseek-v4-pro'];
export const SUPPORTED: string[] = readdirSync(new URL('.', import.meta.url))
  .filter(f => f.endsWith('.json'))
  .map(f => f.slice(0, -'.json'.length))
  .filter(x => ![...UNSUPPORTED, ...LARGE].includes(x));

const headers = new Map<string, Uint8Array>();
registerReader('fs', async (d, start, end) => {
  const header = headers.get(d.id)!;
  if (end > header.length) throw new Error('Published models are stored without their weights');
  return header.slice(start, end).buffer as ArrayBuffer;
});

const unchanged = new Map<string, Promise<Model>>();
/** Loads a published model like a downloaded one. `change` can alter it first. */
export function published(name: string, change?: (p: Published) => void): Promise<Model> {
  if (change) return load(name, change);
  if (!unchanged.has(name)) unchanged.set(name, load(name));
  return unchanged.get(name)!;
}

async function load(name: string, change?: (p: Published) => void): Promise<Model> {
  const p: Published = JSON.parse(await readFile(new URL(`${name}.json`, import.meta.url), 'utf8'));
  change?.(p);
  // Several versions of a model can be loaded at the same time.
  const id = crypto.randomUUID(),
    entries: Record<string, object> = {};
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
  headers.set(id, header);
  const file = { id, name: 'model.safetensors', size: header.length + at, mtime: 1 };
  const [entry] = await groupModels([
    { path: `${name}/model.safetensors`, desc: { ...file, kind: 'fs', path: id } },
    {
      path: `${name}/config.json`,
      desc: { id: `${id} config`, name: 'config.json', size: config.size, mtime: 1, kind: 'file', file: config },
    },
  ]);
  return loadModel(entry);
}
