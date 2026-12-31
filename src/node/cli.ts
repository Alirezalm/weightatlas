#!/usr/bin/env node
import { spawn } from 'node:child_process';
import { randomBytes } from 'node:crypto';
import { constants, existsSync, rmSync } from 'node:fs';
import { access, mkdtemp, stat, writeFile } from 'node:fs/promises';
import { availableParallelism, homedir, tmpdir } from 'node:os';
import { basename, dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';
import { Worker } from 'node:worker_threads';
import { groupModels } from '../core/discover.ts';
import { bytes, db, parameters, pct, plural } from '../core/format.ts';
import type { Job, JobResult } from '../core/jobs.ts';
import { cells, loadModel, matchTensors, type Model } from '../core/model.ts';
import { buildReport, byChange, notCompared, reportMarkdown, type Report } from '../core/report.ts';
import type { DiffStats, Stats } from '../core/scan.ts';
import { findFiles, isModelFile, shortestEnds } from './fs-source.ts';
import { makeServer } from './server.ts';

const HERE = dirname(fileURLToPath(import.meta.url));
const HELP = `Weight Atlas: inspect .safetensors checkpoints, measure this machine, and calculate how fast a model could run on it.

Usage
  weightatlas [folder or file ...]          open the app (default: your Hugging Face cache)
  weightatlas check <folder or file>        scan one model and print its findings

App options
  --port <n>            port to use (default 4747, or the next free one)
  --no-open             only print the link, as always on Linux

Check options
  --baseline <path>     also compare with another model
  --json | --markdown   print the full report instead of a summary
  --output <file>       save that report in a file and print the summary
  --fail-on <level>     exit with code 1 on "critical" (default), "warning" or "never"
`;

/** Runs jobs on worker threads. */
class Pool {
  private idle: Worker[] = [];
  private waiting: (() => void)[] = [];
  private all: Worker[] = [];
  constructor(size: number) {
    for (let i = 0; i < size; i++) {
      const w = new Worker(join(HERE, 'worker.mjs'));
      this.all.push(w);
      this.idle.push(w);
    }
  }
  async run<J extends Job>(job: J): Promise<JobResult[J['type']]> {
    while (!this.idle.length) await new Promise<void>(r => this.waiting.push(r));
    const w = this.idle.pop()!;
    try {
      return await new Promise((ok, no) => {
        w.once('message', m => {
          w.off('error', no);
          m.error ? no(new Error(m.error)) : ok(m.result);
        });
        w.once('error', no);
        w.postMessage({ id: 0, job });
      });
    } finally {
      this.idle.push(w);
      this.waiting.shift()?.();
    }
  }
  close(): void {
    for (const w of this.all) void w.terminate();
  }
}

async function openOne(path: string): Promise<Model> {
  const models = await groupModels(await findFiles([path]));
  if (!models.length) throw new Error(`No .safetensors files in ${path}`);
  if (models.length > 1)
    throw new Error(
      `${path} holds ${models.length} models; point at one of them:\n${models
        .slice(0, 20)
        .map(m => `  ${m.location}  (${m.name})`)
        .join('\n')}`,
    );
  return loadModel(models[0]);
}

/** JSON has no NaN and no infinity. */
const toJson = (r: Report) =>
  JSON.stringify(r, (_, v) => (typeof v === 'number' && !Number.isFinite(v) ? (Number.isNaN(v) ? null : String(v)) : v), 2);

/** A scan can take minutes, so a report that cannot be saved has to be noticed before it. */
async function checkOutput(file: string): Promise<void> {
  if (isModelFile(basename(file))) throw new Error(`${file} is a model file. Choose another name for the report.`);
  const old = await stat(file).catch(() => null);
  if (old?.isDirectory()) throw new Error(`Cannot write to ${file}, because it is a folder`);
  await access(old ? file : dirname(file), constants.W_OK).catch(e => {
    throw new Error(`Cannot write to ${file}: ${(e as Error).message}`);
  });
}

interface CheckOptions {
  baseline?: string;
  json?: boolean;
  markdown?: boolean;
  output?: string;
  'fail-on'?: string;
}
async function check(path: string, o: CheckOptions): Promise<number> {
  const failOn = o['fail-on'] ?? 'critical';
  if (!['critical', 'warning', 'never'].includes(failOn)) throw new Error('--fail-on must be critical, warning or never');
  if (o.output !== undefined) {
    if (!o.json && !o.markdown) throw new Error('--output needs --json or --markdown');
    await checkOutput(o.output);
  }
  const model = await openOne(path),
    base = o.baseline ? await openOne(o.baseline) : null;
  if (base?.name === model.name) [model.name, base.name] = shortestEnds([resolve(path), resolve(o.baseline!)]);
  const pool = new Pool(Math.max(1, Math.min(8, availableParallelism() - 1)));
  const stats = new Map<string, Stats>(),
    diff = new Map<string, DiffStats>();
  const t0 = performance.now();
  try {
    const order = model.tensors.filter(t => t.kind !== 'opaque' && cells(t) > 0).sort((a, b) => b.bytes - a.bytes);
    await Promise.all(
      order.map(async t => {
        stats.set(t.name, await pool.run({ type: 'scan', ref: t.ref }));
      }),
    );
    if (base)
      await Promise.all(
        [...matchTensors(model, base)].map(async ([n, b]) => {
          diff.set(n, await pool.run({ type: 'diff', a: model.byName.get(n)!.ref, b: b.ref }));
        }),
      );
  } finally {
    pool.close();
  }

  const report = buildReport(model, stats, base ? { name: base.name, stats: diff } : undefined);
  const text = o.json ? toJson(report) : o.markdown ? reportMarkdown(report) : null;
  if (text !== null && o.output === undefined) console.log(text);
  else {
    console.log(
      `${model.name}: ${parameters(model.params)}, ${bytes(model.bytes)}, ${plural(model.tensors.length, 'tensor')}, scanned in ${((performance.now() - t0) / 1000).toFixed(1)} s\n`,
    );
    if (!report.findings.length) console.log('No issues found.');
    for (const f of report.findings) {
      console.log(`${f.severity.toUpperCase().padEnd(9)}${f.title}`);
      for (const i of f.items.slice(0, 3)) console.log(`           ${i.tensor ? `${i.tensor}: ` : ''}${i.detail}`);
      if (f.items.length > 3) console.log(`           and ${f.items.length - 3} more`);
    }
    if (base) {
      console.log(`\nCompared with ${base.name}: ${diff.size} of ${model.tensors.length} tensors matched. Largest changes:`);
      for (const [n, d] of byChange(diff).slice(0, 10)) console.log(`  ${pct(d.relative).padStart(8)}  ${db(d.sqnr).padStart(9)}  ${n}`);
      if (!diff.size) console.log('  No tensors matched by name and shape.');
      const gaps = notCompared(diff.values());
      if (gaps) console.log(`  ${gaps}`);
    }
    if (text !== null) {
      await writeFile(o.output!, `${text}\n`);
      console.log(`\nSaved the report in ${o.output}`);
    }
  }
  const bad = report.findings.some(f => f.severity === 'critical' || (failOn === 'warning' && f.severity === 'warning'));
  return bad && failOn !== 'never' ? 1 : 0;
}

/**
 * Shows the app in the default browser, on macOS and Windows. Other users of a Mac or a Linux machine can read every
 * command line, so the link with the token must not be on one. macOS can open it from a file that only this user can
 * read. On Linux that fails for browsers in a sandbox, such as the Firefox of Ubuntu, so there the user opens the link.
 */
async function openBrowser(link: string): Promise<void> {
  const start = (cmd: string, args: string[]) =>
    spawn(cmd, args, { stdio: 'ignore', detached: true })
      .on('error', () => {})
      .unref();
  if (process.platform === 'win32') start('cmd', ['/c', 'start', link]);
  if (process.platform !== 'darwin') return;
  const folder = await mkdtemp(join(tmpdir(), 'weightatlas-')), // only this user can open it
    file = join(folder, 'link.webloc'),
    plist = `<plist version="1.0"><dict><key>URL</key><string>${link}</string></dict></plist>`;
  await writeFile(file, `<?xml version="1.0" encoding="UTF-8"?>\n${plist}\n`, { mode: 0o600 });
  start('open', [file]);
  const clean = () => rmSync(folder, { recursive: true, force: true });
  // The browser may have to start before it reads the file.
  setTimeout(clean, 60_000).unref();
  for (const signal of ['SIGINT', 'SIGTERM', 'SIGHUP'] as const)
    process.once(signal, () => {
      clean();
      process.kill(process.pid, signal);
    });
}

async function serve(paths: string[], o: { port?: string; 'no-open'?: boolean }): Promise<void> {
  const cache = process.env.HF_HUB_CACHE ?? join(process.env.HF_HOME ?? join(homedir(), '.cache/huggingface'), 'hub');
  if (!paths.length && existsSync(cache)) paths = [cache];
  const files = await findFiles(paths);
  const web = join(HERE, 'web');
  if (!existsSync(join(web, 'index.html'))) throw new Error('The app is not built yet. Run "npm run build" first.');
  const token = randomBytes(16).toString('hex'),
    server = makeServer(web, files, token);
  const first = Number(o.port ?? 4747);
  if (!Number.isInteger(first) || first < 0 || first > 65535) throw new Error('--port must be a port number');
  const port = await new Promise<number>((ok, no) => {
    let p = first;
    server.on('error', (e: NodeJS.ErrnoException) => {
      if (e.code === 'EADDRINUSE' && !o.port && p < first + 20) server.listen(++p, '127.0.0.1');
      else no(e);
    });
    server.on('listening', () => ok((server.address() as { port: number }).port));
    server.listen(p, '127.0.0.1');
  });
  // Not "localhost", because Chrome tries ::1 first, and there another user could wait for the token.
  const link = `http://127.0.0.1:${port}/#token=${token}`;
  console.log(`Weight Atlas is running at ${link}`);
  console.log(
    paths.length
      ? `Found ${plural((await groupModels(files)).length, 'model')} in ${paths.join(', ')}`
      : 'No folder given. Open one from the page.',
  );
  console.log('Press Ctrl+C to stop.');
  // The link is in the terminal, so the app can be used even if this fails.
  if (!o['no-open']) await openBrowser(link).catch(() => {});
}

try {
  const { values, positionals } = parseArgs({
    allowPositionals: true,
    options: {
      help: { type: 'boolean', short: 'h' },
      port: { type: 'string' },
      'no-open': { type: 'boolean' },
      baseline: { type: 'string' },
      json: { type: 'boolean' },
      markdown: { type: 'boolean' },
      output: { type: 'string' },
      'fail-on': { type: 'string' },
    },
  });
  if (values.help) console.log(HELP);
  else if (positionals[0] === 'check') {
    if (positionals.length !== 2) throw new Error('Usage: weightatlas check <folder or file>');
    process.exitCode = await check(positionals[1], values);
  } else await serve(positionals, values);
} catch (e) {
  console.error((e as Error).message);
  process.exitCode = 2;
}
