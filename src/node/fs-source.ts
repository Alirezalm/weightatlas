import { open, readdir, stat, type FileHandle } from 'node:fs/promises';
import { basename, join, resolve } from 'node:path';
import type { FoundFile } from '../core/discover.ts';
import { registerReader, type SourceDesc } from '../core/source.ts';

const handles = new Map<string, Promise<FileHandle>>();

registerReader('fs', async (d, start, end) => {
  const path = (d as Extract<SourceDesc, { kind: 'fs' }>).path;
  if (!handles.has(path)) handles.set(path, open(path, 'r'));
  const h = await handles.get(path)!,
    buf = new Uint8Array(end - start);
  let at = 0;
  while (at < buf.length) {
    const { bytesRead } = await h.read(buf, at, Math.min(buf.length - at, 1 << 30), start + at);
    if (!bytesRead) break;
    at += bytesRead;
  }
  return buf.buffer.slice(0, at);
});

const SKIP = new Set(['node_modules', '.git', '.venv', 'venv', '__pycache__', 'blobs', '.locks']);
const wanted = (n: string) => n.endsWith('.safetensors') || n === 'config.json' || n.endsWith('.safetensors.index.json');

/** Find model files under a folder. Follows symlinks, because the Hugging Face cache is built from them. */
export async function findFiles(root: string, maxDepth = 8): Promise<FoundFile[]> {
  root = resolve(root);
  const top = await stat(root);
  if (top.isFile()) {
    if (!root.endsWith('.safetensors')) throw new Error(`${root} is not a .safetensors file`);
    return [{ path: basename(root), desc: describe(root, top) }];
  }
  const out: FoundFile[] = [],
    prefix = basename(root);
  const walk = async (dir: string, rel: string, depth: number): Promise<void> => {
    const entries = await readdir(dir, { withFileTypes: true }).catch(() => []);
    await Promise.all(
      entries.map(async e => {
        const full = join(dir, e.name),
          r = `${rel}/${e.name}`;
        if (e.isDirectory()) {
          if (depth < maxDepth && !SKIP.has(e.name)) await walk(full, r, depth + 1);
          return;
        }
        if (!wanted(e.name)) return; // symlinked folders are not followed, so loops are impossible
        const s = await stat(full).catch(() => null);
        if (s?.isFile()) out.push({ path: r, desc: describe(full, s) });
      }),
    );
  };
  await walk(root, prefix, 0);
  return out;
}

const describe = (path: string, s: { size: number; mtimeMs: number }): SourceDesc => ({
  kind: 'fs',
  name: basename(path),
  size: s.size,
  mtime: Math.round(s.mtimeMs),
  path,
});
