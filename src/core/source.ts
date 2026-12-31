/** Random-access byte sources. Descriptors are structured-cloneable so workers can reopen them. */

interface FileInfo {
  /** Differs for every file on this machine, even when name, size and time are the same. */
  id: string;
  name: string;
  size: number;
  mtime: number;
}
export type SourceDesc = FileInfo &
  ({ kind: 'file'; file: Blob } | { kind: 'http'; url: string; token: string } | { kind: 'fs'; path: string });

/** The local server answers only requests with its access token in this header. Browsers do not let other websites send it. */
export const TOKEN_HEADER = 'X-Weight-Atlas';
export const NO_ACCESS = 'No access to this machine. Open the link that Weight Atlas printed in the terminal.';

export type ReadFn = (desc: SourceDesc, start: number, end: number) => Promise<ArrayBuffer>;

const readers: Partial<Record<SourceDesc['kind'], ReadFn>> = {
  file: (d, start, end) => (d as Extract<SourceDesc, { kind: 'file' }>).file.slice(start, end).arrayBuffer(),
  http: async (d, start, end) => {
    if (end <= start) return new ArrayBuffer(0);
    const { url, token } = d as Extract<SourceDesc, { kind: 'http' }>;
    // Under heavy parallel load Chrome sometimes cancels every new worker request for a few
    // milliseconds. Reads are idempotent, so wait it out instead of losing the tensor.
    for (let attempt = 0; ; attempt++) {
      let res: Response;
      try {
        res = await fetch(url, {
          headers: { Range: `bytes=${start}-${end - 1}`, [TOKEN_HEADER]: token },
          cache: 'no-store',
        });
        if (res.status === 206) return await res.arrayBuffer();
      } catch (e) {
        if (attempt >= 6) throw new Error(`Could not read ${d.name}: ${(e as Error).message}. Is the weightatlas command still running?`);
        await new Promise(r => setTimeout(r, 20 * 2 ** attempt));
        continue;
      }
      if (res.status === 401) throw new Error(NO_ACCESS);
      if (res.status === 409) throw new Error(`${d.name} has changed on disk. Reload the page to read it again.`);
      throw new Error(`Range read failed (${res.status}) for ${d.name}`);
    }
  },
};

/** The Node build registers an 'fs' reader; core itself never imports Node modules. */
export function registerReader(kind: SourceDesc['kind'], fn: ReadFn): void {
  readers[kind] = fn;
}

export async function readBytes(desc: SourceDesc, start: number, end: number): Promise<ArrayBuffer> {
  const fn = readers[desc.kind];
  if (!fn) throw new Error(`No reader registered for ${desc.kind} sources`);
  const buf = await fn(desc, start, end);
  if (buf.byteLength !== end - start) {
    throw new Error(`${desc.name}: wanted ${end - start} bytes at ${start}, got ${buf.byteLength} (file truncated or changed)`);
  }
  return buf;
}

export const readText = async (d: SourceDesc): Promise<string> => new TextDecoder().decode(await readBytes(d, 0, d.size));
