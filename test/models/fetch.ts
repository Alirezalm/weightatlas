/**
 * Stores the config and the names, types and shapes of all tensors of a published model as test data. It reads only the
 * start of each file, never the weights.
 *
 *   node test/models/fetch.ts qwen3-0.6b Qwen/Qwen3-0.6B c1899de289a04d12100db370d81485cdf75e47ca
 *   npm run format
 *
 * Give the full revision of the repository, so everybody gets the same data.
 */
import { writeFile } from 'node:fs/promises';
import { dtypeBytes } from '../../src/core/dtype.ts';
import { expand } from './load.ts';

const [name, repo, revision] = process.argv.slice(2);
if (!name || !repo || !/^[0-9a-f]{40}$/.test(revision ?? ''))
  throw new Error('Usage: node test/models/fetch.ts <name> <repository> <revision>');
const HOST = 'https://huggingface.co';

async function get(path: string, from?: number, to?: number): Promise<Buffer> {
  const range = from === undefined ? undefined : { Range: `bytes=${from}-${to! - 1}` },
    r = await fetch(`${HOST}/${path}`, { headers: range });
  // A server that ignores the range would send the whole file.
  if (r.status !== (range ? 206 : 200)) throw new Error(`${path}: status ${r.status}`);
  return Buffer.from(await r.arrayBuffer());
}
const json = async (path: string) => JSON.parse(String(await get(path)));

async function header(file: string): Promise<Record<string, { dtype: string; shape: number[]; data_offsets: [number, number] }>> {
  const path = `${repo}/resolve/${revision}/${file}`,
    length = Number((await get(path, 0, 8)).readBigUInt64LE());
  const { __metadata__: _, ...tensors } = JSON.parse(String(await get(path, 8, 8 + length)));
  return tensors;
}

function groupBy<T>(list: Iterable<T>, key: (x: T) => string | number): T[][] {
  const out = new Map<string | number, T[]>();
  for (const x of list) {
    const k = key(x);
    if (!out.has(k)) out.set(k, []);
    out.get(k)!.push(x);
  }
  return [...out.values()];
}
/** 0, 1, 2, 5 becomes "0-2,5". */
function ranges(numbers: number[]): string {
  const out: [number, number][] = [];
  for (const n of numbers.sort((a, b) => a - b)) {
    if (out.length && out.at(-1)![1] === n - 1) out.at(-1)![1] = n;
    else out.push([n, n]);
  }
  return out.map(([a, b]) => (a === b ? a : `${a}-${b}`)).join(',');
}
/** Describes a list of number sequences, such as layer and expert, with as few sets as possible. */
function sets(list: number[][]): string[][] {
  if (!list[0].length) return [[]];
  // Layers with the same experts belong together.
  const byFirst = groupBy(list, x => x[0]).map(g => ({ first: g[0][0], rest: g.map(x => x.slice(1)) }));
  return groupBy(byFirst, g => JSON.stringify(g.rest)).flatMap(alike =>
    sets(alike[0].rest).map(more => [ranges(alike.map(g => g.first)), ...more]),
  );
}

const files: string[] = (await json(`api/models/${repo}/revision/${revision}`)).siblings.map((s: { rfilename: string }) => s.rfilename),
  config = await json(`${repo}/resolve/${revision}/config.json`),
  original = new Map<string, string>();
// Not every index is complete, so it only adds files with other names.
const index = files.includes('model.safetensors.index.json')
    ? await json(`${repo}/resolve/${revision}/model.safetensors.index.json`)
    : { weight_map: {} },
  named = new Set(Object.values(index.weight_map));
for (const h of await Promise.all(files.filter(f => /^model[^/]*\.safetensors$/.test(f) || named.has(f)).map(header)))
  for (const [n, t] of Object.entries(h)) {
    if (original.has(n)) throw new Error(`${n} is stored twice`);
    if (t.shape.reduce((a, b) => a * b, dtypeBytes(t.dtype)) !== t.data_offsets[1] - t.data_offsets[0])
      throw new Error(`${n} has an unexpected size`);
    original.set(n, [t.dtype, ...t.shape].join(' '));
  }

const NUMBER = /(?<=\.)\d+(?=\.)/g,
  tensors: Record<string, string> = {};
for (const group of groupBy(original, ([n, text]) => `${n.replace(NUMBER, '#')} ${text}`))
  for (const s of sets(group.map(([n]) => (n.match(NUMBER) ?? []).map(Number)))) {
    let i = 0;
    tensors[group[0][0].replace(NUMBER, () => (/^\d+$/.test(s[i]) ? s[i++] : `{${s[i++]}}`))] = group[0][1];
  }
const again = new Map(Object.entries(tensors).flatMap(([names, text]) => expand(names).map(n => [n, text])));
if (again.size !== original.size || [...original].some(([n, text]) => again.get(n) !== text))
  throw new Error('The short form does not give the same tensors');

// Where the author kept the model says nothing about it.
delete config._name_or_path;
await writeFile(
  new URL(`${name}.json`, import.meta.url),
  JSON.stringify({ source: `${HOST}/${repo}/tree/${revision}`, config, tensors }, null, 2),
);
console.log(`${name}: ${original.size} tensors in ${Object.keys(tensors).length} lines`);
