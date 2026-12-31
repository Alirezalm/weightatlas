/** Local-only file server: the built app plus byte ranges of the model files that were found. */
import { timingSafeEqual } from 'node:crypto';
import { createReadStream } from 'node:fs';
import { readFile } from 'node:fs/promises';
import { createServer, type IncomingMessage, type Server } from 'node:http';
import { extname, join, normalize, sep } from 'node:path';
import type { FoundFile } from '../core/discover.ts';
import type { Bench, Machine } from '../core/hardware.ts';
import { NO_ACCESS, TOKEN_HEADER, type SourceDesc } from '../core/source.ts';
import { loadBench, renewBench } from './bench.ts';
import { describeFile } from './fs-source.ts';
import { readLive, readMachine } from './machine.ts';
import { LoadTest, readMetrics } from './serving.ts';

const MIME: Record<string, string> = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript',
  '.css': 'text/css',
  '.svg': 'image/svg+xml',
  '.json': 'application/json',
  '.woff2': 'font/woff2',
  '.txt': 'text/plain',
};
const LOCAL = /^(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$/;

async function body(req: IncomingMessage): Promise<any> {
  let s = '';
  for await (const c of req) {
    s += c;
    if (s.length > 1e5) throw new Error('Request too large');
  }
  return s ? JSON.parse(s) : {};
}

/** Everything below /api needs the token. The app itself does not, because it has to tell how to get access. */
export function makeServer(webRoot: string, files: FoundFile[], token: string): Server {
  const secret = Buffer.from(token);
  const allowed = (req: IncomingMessage) => {
    const given = Buffer.from(String(req.headers[TOKEN_HEADER.toLowerCase()]));
    return given.length === secret.length && timingSafeEqual(given, secret);
  };
  // Files are addressed by index only, so a request can never name a path on disk.
  const current = async (i: number) => {
    const d = files[i]?.desc;
    return d?.kind === 'fs' ? describeFile(d.path) : null;
  };
  // The URL names the version that was listed. A page must not mix it with one that was written later.
  const version = (d: SourceDesc) => `${d.size}-${d.mtime}`;
  const list = async () => {
    const now = await Promise.all(files.map((_, i) => current(i)));
    return files.flatMap((f, i) => {
      const d = now[i];
      if (!d) return [];
      const { id, name, size, mtime } = d;
      const desc: SourceDesc = { kind: 'http', id, name, size, mtime, url: `/api/file/${i}?v=${version(d)}`, token };
      return [{ path: f.path, folder: f.folder, chosen: f.chosen, desc }];
    });
  };
  let machine: Promise<Machine> | null = null,
    bench: Promise<Bench> | null = null,
    measured: Bench | null = null;
  const load = new LoadTest(),
    getMachine = () => (machine ??= readMachine());
  // The largest model file stands in for "the disk that models load from".
  const biggest = () =>
    files
      .map(f => f.desc)
      .filter(d => d.kind === 'fs')
      .sort((a, b) => b.size - a.size)[0]?.path ?? null;
  const actions: Record<string, (b: any) => Promise<unknown>> = {
    machine: async () => {
      const m = await getMachine();
      return { machine: m, bench: (measured ??= await loadBench(m)) };
    },
    live: async () => {
      await getMachine();
      return readLive();
    },
    bench: async () => {
      if (load.state.running) throw new Error('Wait for the load test to finish');
      bench ??= getMachine()
        .then(m => renewBench(m, biggest(), measured))
        .finally(() => {
          bench = null;
        });
      return (measured = await bench);
    },
    metrics: b => readMetrics(String(b.url), b.key ? String(b.key) : undefined),
    'load/start': async b => {
      if (bench) throw new Error('Wait for the benchmark to finish');
      load.start(b);
      return load.state;
    },
    'load/state': async () => load.state,
    'load/stop': async () => {
      load.cancel();
      return load.state;
    },
  };
  return createServer(async (req, res) => {
    const fail = (code: number, msg: string) => {
      res.writeHead(code, { 'Content-Type': 'text/plain' }).end(msg);
    };
    // Rejecting foreign Host headers stops other websites from reaching us through DNS rebinding.
    if (!LOCAL.test(req.headers.host ?? '')) return fail(403, 'Forbidden');
    let path: string, wanted: string | null;
    try {
      const url = new URL(req.url ?? '/', 'http://localhost');
      path = url.pathname;
      wanted = url.searchParams.get('v');
    } catch {
      return fail(400, 'Bad path');
    }
    // Everything below uses this path. A check of req.url would miss other spellings, such as /x/../api/files.
    if (path.startsWith('/api/') && !allowed(req))
      return void res.writeHead(401, { 'Content-Type': 'application/json' }).end(JSON.stringify({ error: NO_ACCESS }));
    const name = /^\/api\/(.+)$/.exec(path)?.[1] ?? '',
      act = req.method === 'POST' && Object.hasOwn(actions, name) ? actions[name] : undefined;
    if (act) {
      try {
        const r = JSON.stringify(await act(await body(req)));
        res.writeHead(200, { 'Content-Type': 'application/json', 'Cache-Control': 'no-store' }).end(r);
      } catch (e) {
        res.writeHead(400, { 'Content-Type': 'application/json' }).end(JSON.stringify({ error: (e as Error).message }));
      }
      return;
    }
    if (req.method !== 'GET' && req.method !== 'HEAD') return fail(405, 'Method not allowed');
    res.setHeader('X-Content-Type-Options', 'nosniff');
    res.setHeader('Cross-Origin-Resource-Policy', 'same-origin');

    if (path === '/api/files')
      return void res.writeHead(200, { 'Content-Type': 'application/json', 'Cache-Control': 'no-store' }).end(JSON.stringify(await list()));
    const hit = /^\/api\/file\/(\d+)$/.exec(path);
    if (hit) {
      const desc = await current(Number(hit[1]));
      if (!desc) return fail(404, 'Not found');
      if (wanted !== version(desc)) return fail(409, 'The file has changed');
      const m = /^bytes=(\d+)-(\d+)$/.exec(req.headers.range ?? '');
      const start = m ? Number(m[1]) : 0,
        end = m ? Math.min(Number(m[2]), desc.size - 1) : desc.size - 1;
      if (start > end) return fail(416, 'Range not satisfiable');
      res.writeHead(m ? 206 : 200, {
        'Content-Type': 'application/octet-stream',
        'Accept-Ranges': 'bytes',
        'Cache-Control': 'no-store',
        'Content-Length': end - start + 1,
        ...(m ? { 'Content-Range': `bytes ${start}-${end}/${desc.size}` } : {}),
      });
      if (req.method === 'HEAD') return void res.end();
      const stream = createReadStream(desc.path, { start, end, highWaterMark: 1 << 20 });
      stream.on('error', () => res.destroy());
      res.on('close', () => stream.destroy());
      return void stream.pipe(res);
    }

    let file: string;
    try {
      file = normalize(join(webRoot, path === '/' ? 'index.html' : decodeURIComponent(path)));
    } catch {
      return fail(400, 'Bad path');
    }
    if (!file.startsWith(webRoot + sep)) return fail(403, 'Forbidden');
    let data: Buffer;
    try {
      data = await readFile(file);
    } catch {
      return fail(404, 'Not found');
    }
    res.writeHead(200, { 'Content-Type': MIME[extname(file)] ?? 'application/octet-stream' }).end(data);
  });
}
