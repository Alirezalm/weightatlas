/** Ways to get local files into the page. Files are only ever read in place, never uploaded. */
import type { FoundFile } from '../core/discover.ts';

const wanted = (n: string) => n.endsWith('.safetensors') || n === 'config.json' || n.endsWith('.safetensors.index.json');
const SKIP = /^(node_modules|\.git|\.venv|venv|__pycache__)$/;
const found = (path: string, file: File): FoundFile => ({
  path,
  desc: { kind: 'file', id: crypto.randomUUID(), name: file.name, size: file.size, mtime: file.lastModified, file },
});

/** Resolves to null when the user cancels. */
export async function pickFolder(): Promise<FoundFile[] | null> {
  const picker = (window as any).showDirectoryPicker as undefined | ((o: object) => Promise<any>);
  if (!picker) return pickInput(true);
  let root: any;
  try {
    root = await picker.call(window, { id: 'models', mode: 'read' });
  } catch (e) {
    if ((e as Error).name === 'AbortError') return null;
    throw e;
  }
  const out: FoundFile[] = [];
  const walk = async (dir: any, path: string, depth: number): Promise<void> => {
    for await (const e of dir.values()) {
      if (e.kind === 'directory') {
        if (depth < 8 && !SKIP.test(e.name)) await walk(e, `${path}/${e.name}`, depth + 1);
      } else if (wanted(e.name)) out.push(found(`${path}/${e.name}`, await e.getFile()));
    }
  };
  await walk(root, root.name, 0);
  return out;
}

export function pickInput(folder: boolean): Promise<FoundFile[] | null> {
  return new Promise(ok => {
    const i = document.createElement('input');
    i.type = 'file';
    i.multiple = true;
    if (folder) i.webkitdirectory = true;
    else i.accept = '.safetensors,.json';
    i.onchange = () => ok([...i.files!].filter(f => wanted(f.name)).map(f => found(f.webkitRelativePath || f.name, f)));
    i.oncancel = () => ok(null);
    i.click();
  });
}

export async function readDrop(dt: DataTransfer): Promise<FoundFile[]> {
  // Entries must be collected before the first await, or the browser clears them.
  const entries = [...dt.items].map(i => i.webkitGetAsEntry()).filter(e => e !== null);
  const out: FoundFile[] = [];
  const walk = async (e: FileSystemEntry): Promise<void> => {
    if (e.isFile) {
      if (wanted(e.name))
        out.push(found(e.fullPath.slice(1), await new Promise<File>((ok, no) => (e as FileSystemFileEntry).file(ok, no))));
      return;
    }
    if (SKIP.test(e.name)) return;
    const reader = (e as FileSystemDirectoryEntry).createReader();
    for (;;) {
      // readEntries returns results in batches
      const batch = await new Promise<FileSystemEntry[]>((ok, no) => reader.readEntries(ok, no));
      if (!batch.length) break;
      for (const c of batch) await walk(c);
    }
  };
  for (const e of entries) await walk(e);
  return out;
}
