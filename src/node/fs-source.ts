import { createHash } from 'node:crypto';
import { open, readdir, realpath, stat, type FileHandle } from 'node:fs/promises';
import { basename, dirname, join, resolve, sep } from 'node:path';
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
export const isModelFile = (n: string): boolean =>
  n.endsWith('.safetensors') || n === 'config.json' || n.endsWith('.safetensors.index.json');

/** The shortest ends of the paths that tell them apart: "ckpt" alone, but "run1/ckpt" next to "run2/ckpt". */
export function shortestEnds(paths: string[]): string[] {
  const parts = paths.map(p => p.split(sep).filter(Boolean)),
    end = (p: string[], n: number) => p.slice(-n).join('/');
  return parts.map((p, i) => {
    let n = 1;
    while (parts.some((q, j) => paths[j] !== paths[i] && end(q, n) === end(p, n))) n++;
    return end(p, n);
  });
}

/**
 * Find model files under these folders, or these files themselves with the config next to them. A file that is reached
 * twice is listed once.
 */
export async function findFiles(paths: string[]): Promise<FoundFile[]> {
  const roots = await Promise.all(
    [...new Set(paths.map(p => resolve(p)))].map(async path => {
      const isFile = (await stat(path)).isFile();
      if (isFile && !path.endsWith('.safetensors')) throw new Error(`${path} is not a .safetensors file`);
      return { path, isFile, folder: isFile ? dirname(path) : path };
    }),
  );
  const folders = [...new Set(roots.map(r => r.folder))],
    names = shortestEnds(folders),
    nameOf = (folder: string) => names[folders.indexOf(folder)];
  const found = await Promise.all([
    // Folders come first, because they also bring the config of a file that was given with them.
    ...roots.filter(r => !r.isFile).map(r => walkFolder(r.path, nameOf(r.path))),
    ...roots
      .filter(r => r.isFile)
      .map(async r => {
        // The config decides how the weights are read. The index would only name shards that were not given.
        const files = await Promise.all([r.path, join(r.folder, 'config.json')].map(describeFile));
        return files.flatMap(desc =>
          desc ? [{ path: `${nameOf(r.folder)}/${desc.name}`, folder: hash(r.folder), desc, chosen: true }] : [],
        );
      }),
  ]);
  const seen = new Set<string>();
  return found.flat().filter(f => !seen.has(f.desc.path) && seen.add(f.desc.path));
}

type OnDisk = FoundFile & { desc: Extract<SourceDesc, { kind: 'fs' }> };
/** Follows symlinks, because the Hugging Face cache is built from them. */
async function walkFolder(root: string, name: string, maxDepth = 8): Promise<OnDisk[]> {
  const out: OnDisk[] = [];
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
        if (!isModelFile(e.name)) return; // symlinked folders are not followed, so loops are impossible
        const desc = await describeFile(full);
        if (desc) out.push({ path: r, folder: hash(dir), desc });
      }),
    );
  };
  await walk(root, name, 0);
  return out;
}

/** Stands for a path in the browser, which must not learn the path itself. */
const hash = (path: string) => createHash('sha256').update(path).digest('hex').slice(0, 32);

/** The file as it is now, or null when it is gone. */
export async function describeFile(path: string): Promise<Extract<SourceDesc, { kind: 'fs' }> | null> {
  try {
    const [s, real] = await Promise.all([stat(path), realpath(path)]);
    if (!s.isFile()) return null;
    // Links are resolved, because "latest" may point elsewhere tomorrow.
    return { kind: 'fs', id: hash(real), name: basename(path), size: s.size, mtime: Math.round(s.mtimeMs), path };
  } catch {
    return null;
  }
}
