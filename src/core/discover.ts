/** Turn a flat list of files into models: shards are stitched, loose checkpoints stay separate. */
import type { SourceDesc } from './source.ts';

export interface FoundFile {
  path: string;
  desc: SourceDesc;
}

export interface ModelEntry {
  id: string;
  name: string;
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

const SHARD = /^(.*?)[-_.]?(\d{5})-of-(\d{5})\.safetensors$/;

export function groupModels(files: FoundFile[]): ModelEntry[] {
  const dirs = new Map<string, Map<string, SourceDesc>>();
  for (const f of files) {
    const cut = f.path.lastIndexOf('/');
    const dir = cut < 0 ? '' : f.path.slice(0, cut),
      base = f.path.slice(cut + 1);
    if (!dirs.has(dir)) dirs.set(dir, new Map());
    dirs.get(dir)!.set(base, f.desc);
  }
  const out: ModelEntry[] = [];
  for (const [dir, entries] of dirs) {
    const groups = new Map<string, { stem: string; files: SourceDesc[] }>();
    for (const [base, desc] of [...entries].sort((a, b) => a[0].localeCompare(b[0], 'en', { numeric: true }))) {
      if (!base.endsWith('.safetensors')) continue;
      const m = SHARD.exec(base);
      const stem = m ? m[1] : base.slice(0, -'.safetensors'.length);
      const key = m ? `${m[1]}#${m[3]}` : base;
      if (!groups.has(key)) groups.set(key, { stem, files: [] });
      groups.get(key)!.files.push(desc);
    }
    for (const [key, g] of groups) {
      const label = folderName(dir);
      const generic = /^(model|pytorch_model|diffusion_pytorch_model|weights)$/.test(g.stem);
      out.push({
        id: `${dir}/${key}`,
        name: !label ? g.stem : groups.size === 1 || generic ? label : `${label} / ${g.stem}`,
        location: dir,
        files: g.files,
        bytes: g.files.reduce((s, f) => s + f.size, 0),
        mtime: Math.max(...g.files.map(f => f.mtime)),
        config: entries.get('config.json'),
        index: entries.get(`${g.stem}.safetensors.index.json`),
      });
    }
  }
  return out.sort((a, b) => a.name.localeCompare(b.name, 'en', { numeric: true }));
}

/** Understands the Hugging Face cache layout: models--org--name/snapshots/<hash>. */
function folderName(dir: string): string {
  const hf = /models--([^/]+)\/snapshots\/([^/]+)(?:\/(.+))?$/.exec(dir);
  if (hf) return hf[1].replace('--', '/') + (hf[3] ? ` / ${hf[3]}` : '');
  const parts = dir.split('/').filter(Boolean);
  return parts.at(-1) ?? '';
}
