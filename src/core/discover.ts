/** Turn a flat list of files into models: shards are stitched, loose checkpoints stay separate. */
import { readText, type SourceDesc } from './source.ts';

export interface FoundFile {
  /** For people to read. Files from different folders can have the same one. */
  path: string;
  /** Differs for every folder. The browser hides the real folder of opened files, then the path has to do. */
  folder?: string;
  desc: SourceDesc;
  /** The user gave this file itself instead of its folder, so the model is named after the file. */
  chosen?: boolean;
}

export interface ModelEntry {
  id: string;
  /** Differs from the names of all other listed models, see tellApart. */
  name: string;
  /** What the model can be called, from short to long. */
  names: string[];
  /** Folder the model was found in, relative to what the user opened. */
  location: string;
  files: SourceDesc[];
  bytes: number;
  mtime: number;
  config?: SourceDesc;
  index?: SourceDesc;
}

/**
 * Results may be reused only for files with the same fingerprint. The config is part of it, because it decides how
 * packed weights are read.
 */
export const fingerprint = (e: ModelEntry): string =>
  [...e.files, ...(e.config ? [e.config] : [])].map(f => `${f.id}:${f.size}:${f.mtime}`).join('|');
/** The browser hides where opened files are, so they get a new id each time and cannot be recognised later. */
export const recognisable = (e: ModelEntry): boolean => e.files.every(f => f.kind !== 'file');

/** Authors use one to six digits, and some end the first part with ".safetensors", too. */
const SHARD = /^(.*?)(?:\.safetensors)?[-_.]?(\d+)-of-(\d+)\.safetensors$/,
  INDEX = '.safetensors.index.json';

/** How many files there should be according to their numbers, or null if they have none. */
export function shardsStated(names: string[]): number | null {
  const shards = names.map(n => SHARD.exec(n)).filter(m => m !== null);
  if (!shards.length) return null;
  const numbers = new Set(shards.map(m => Number(m[2]))),
    total = Number(shards[0][3]);
  // Some authors count from 0. The total can then be the number of files or the last of these numbers.
  return numbers.has(0) && numbers.has(total) ? total + 1 : total;
}

/** The files that an index names. One that cannot be read is reported when its model is opened. */
async function indexed(index: SourceDesc): Promise<Set<unknown>> {
  try {
    return new Set(Object.values(JSON.parse(await readText(index)).weight_map));
  } catch {
    return new Set();
  }
}

export async function groupModels(files: FoundFile[]): Promise<ModelEntry[]> {
  const dirs = new Map<string, { dir: string; chosen: boolean; entries: Map<string, SourceDesc> }>();
  for (const f of files) {
    const cut = f.path.lastIndexOf('/');
    const dir = cut < 0 ? '' : f.path.slice(0, cut),
      key = f.folder ?? dir;
    if (!dirs.has(key)) dirs.set(key, { dir, chosen: !!f.chosen, entries: new Map() });
    dirs.get(key)!.entries.set(f.path.slice(cut + 1), f.desc);
  }
  const out: ModelEntry[] = [];
  for (const { dir, chosen, entries } of dirs.values()) {
    const groups = new Map<string, { stem: string; files: SourceDesc[] }>(),
      byNumber = (a: { name: string }, b: { name: string }) => a.name.localeCompare(b.name, 'en', { numeric: true });
    for (const [base, desc] of entries) {
      if (!base.endsWith('.safetensors')) continue;
      const m = SHARD.exec(base);
      const stem = m ? m[1] : base.slice(0, -'.safetensors'.length);
      const key = m ? `${m[1]}#${m[3]}` : base;
      if (!groups.has(key)) groups.set(key, { stem, files: [] });
      groups.get(key)!.files.push(desc);
    }
    // Files can also have names such as "layers-0" and "mtp". Then only the index tells that they are one model.
    if (groups.size > 1)
      for (const [base, desc] of entries) {
        if (!base.endsWith(INDEX)) continue;
        const names = await indexed(desc),
          together = [...groups].filter(([, g]) => g.files.some(f => names.has(f.name)));
        if (together.length < 2) continue;
        for (const [key] of together) groups.delete(key);
        groups.set(base, { stem: base.slice(0, -INDEX.length), files: together.flatMap(([, g]) => g.files) });
      }
    for (const g of groups.values()) g.files.sort(byNumber);
    for (const [key, g] of groups) {
      const generic = /^(model|pytorch_model|diffusion_pytorch_model|weights)$/.test(g.stem),
        folders = folderNames(dir);
      const names = chosen
        ? [g.stem, ...folders.map(x => `${x}/${g.stem}`)]
        : !folders.length
          ? [g.stem]
          : groups.size === 1 || generic
            ? folders
            : folders.map(x => `${x} / ${g.stem}`);
      out.push({
        id: `${dir}/${key}`,
        name: names[0],
        names,
        location: dir,
        files: g.files,
        bytes: g.files.reduce((s, f) => s + f.size, 0),
        mtime: Math.max(...g.files.map(f => f.mtime)),
        config: entries.get('config.json'),
        index: entries.get(g.stem + INDEX),
      });
    }
  }
  out.sort((a, b) => (a.id < b.id ? -1 : a.id > b.id ? 1 : 0)); // Files arrive in any order, but the names must not change.
  tellApart(out, []);
  return out.sort(byName);
}

export const byName = (a: ModelEntry, b: ModelEntry): number => a.name.localeCompare(b.name, 'en', { numeric: true });

/**
 * What to call a folder: its own name, then with one more parent each time. In the Hugging Face cache, which looks like
 * models--org--name/snapshots/<revision>, it is the name of the model, then with its revision.
 */
function folderNames(dir: string): string[] {
  const hf = /models--([^/]+)\/snapshots\/([^/]+)(?:\/(.+))?$/.exec(dir);
  if (hf) {
    const model = hf[1].replace('--', '/'),
      rest = hf[3] ? ` / ${hf[3]}` : '';
    return [`${model}${rest}`, `${model} (${hf[2].slice(0, 7)})${rest}`];
  }
  const parts = dir.split('/').filter(Boolean);
  return parts.map((_, i) => parts.slice(-1 - i).join('/'));
}

/**
 * Gives `added` names and ids that differ from each other and from the `listed` models, which keep theirs. Equal names
 * get more of their folders, and a number when that is not enough: the browser hides the parents of an opened folder.
 */
export function tellApart(added: ModelEntry[], listed: ModelEntry[]): void {
  const taken = new Set(listed.map(e => e.name)),
    ids = new Set(listed.map(e => e.id)),
    longest = Math.max(0, ...added.map(e => e.names.length));
  for (let i = 1; i < longest; i++) {
    const times = new Map<string, number>();
    for (const e of added) times.set(e.name, (times.get(e.name) ?? 0) + 1);
    for (const e of added) if (taken.has(e.name) || times.get(e.name)! > 1) e.name = e.names[i] ?? e.name;
  }
  const unused = (text: string, used: Set<string>) => {
    let s = text;
    for (let n = 2; used.has(s); n++) s = `${text} (${n})`;
    used.add(s);
    return s;
  };
  for (const e of added) {
    e.name = unused(e.name, taken);
    e.id = unused(e.id, ids);
  }
}
