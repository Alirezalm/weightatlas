/** Talks to an inference server that the user names: its metrics, and a load test against its API. */
import type { Live } from '../core/hardware.ts';
import {
  parsePrometheus,
  readServer,
  summarise,
  type Level,
  type LoadPlan,
  type RequestResult,
  type ServerState,
} from '../core/serving.ts';
import { readLive } from './machine.ts';

export function baseUrl(raw: string): string {
  const u = new URL(/^https?:\/\//.test(raw) ? raw : `http://${raw}`);
  if (u.username || u.password) throw new Error('Leave credentials out of the address');
  return `${u.origin}${u.pathname}`.replace(/\/(v1\/?|metrics\/?)?$/, '');
}
const auth = (key?: string): Record<string, string> => (key ? { Authorization: `Bearer ${key}` } : {});

export async function readMetrics(raw: string, key?: string): Promise<{ state: ServerState | null; models: string[]; note?: string }> {
  const url = baseUrl(raw),
    get = (p: string) => fetch(url + p, { headers: auth(key), signal: AbortSignal.timeout(4000) });
  const why = (e: any) => {
    throw new Error(`Nothing answers at ${url} (${e.cause?.code ?? e.message})`);
  };
  const [m, l] = await Promise.all([get('/metrics').catch(why), get('/v1/models').catch(why)]);
  const models = l.ok ? (((await l.json().catch(() => ({}))) as { data?: { id: string }[] }).data?.map(x => x.id) ?? []) : [];
  if (l.status === 401) throw new Error('This server needs an API key');
  if (!m.ok)
    return {
      state: null,
      models,
      note: 'This server does not publish /metrics, so only the load test is available. (llama.cpp needs --metrics.)',
    };
  return { state: readServer(parsePrometheus(await m.text()), Date.now()), models };
}

const WORDS =
  'time year people way day man thing woman life child world school state family student group country problem hand part place case week company system program question work government number night point home water room mother area money story fact month lot right study book eye job word business issue side kind head house service friend father power hour game line end member law car city name team minute idea body back parent face level office door health person art war history party result change morning reason research girl guy moment air teacher force'.split(
    ' ',
  );
/** One streamed completion. Prompts are random token ids, so lengths are exact and no prefix is ever cached. Some servers only take text; random words come close. */
async function request(p: LoadPlan & { text?: boolean }, signal: AbortSignal): Promise<RequestResult> {
  const now = () => performance.now() / 1000,
    start = now(),
    out: RequestResult = { ok: false, start, first: 0, end: 0, prompt: 0, output: 0, gaps: [] };
  try {
    const top = Math.max(200, Math.min(p.vocab, 20000)),
      pick = (n: number) => Math.floor(Math.random() * n);
    const prompt = p.text
      ? Array.from({ length: p.prompt }, () => WORDS[pick(WORDS.length)]).join(' ')
      : Array.from({ length: p.prompt }, () => 100 + pick(top - 100));
    const res = await fetch(`${p.url}/v1/completions`, {
      method: 'POST',
      signal: AbortSignal.any([signal, AbortSignal.timeout(300000)]),
      headers: { 'Content-Type': 'application/json', ...auth(p.key) },
      body: JSON.stringify({
        model: p.model,
        prompt,
        max_tokens: p.output,
        stream: true,
        temperature: 0,
        ignore_eos: true,
        stream_options: { include_usage: true },
      }),
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}: ${(await res.text()).slice(0, 200)}`);
    let buf = '',
      last = 0,
      chunks = 0,
      usage: any = null;
    const dec = new TextDecoder();
    for await (const part of res.body!) {
      buf += dec.decode(part as Uint8Array, { stream: true });
      const lines = buf.split('\n');
      buf = lines.pop()!;
      for (const line of lines) {
        if (!line.startsWith('data:') || line.includes('[DONE]')) continue;
        const d = JSON.parse(line.slice(5));
        if (d.error) throw new Error(d.error.message ?? String(d.error));
        if (d.usage) usage = d.usage;
        // A chunk may carry empty text when a token is only part of a character; it still counts as output.
        if (!d.choices?.length || (d.choices[0].finish_reason && !d.choices[0].text)) continue;
        const t = now();
        if (chunks++) out.gaps.push(t - last);
        else out.first = t;
        last = t;
      }
    }
    if (!chunks) throw new Error('The server returned no output');
    return { ...out, ok: true, end: last, prompt: usage?.prompt_tokens ?? p.prompt, output: usage?.completion_tokens ?? chunks };
  } catch (e) {
    return { ...out, end: now(), error: (e as any).cause?.code ?? (e as Error).message };
  }
}

export interface LoadState {
  running: boolean;
  level: number;
  levels: Level[];
  done: number;
  total: number;
  error?: string;
  before: ServerState | null;
  after: ServerState | null;
}

export class LoadTest {
  state: LoadState = { running: false, level: 0, levels: [], done: 0, total: 0, before: null, after: null };
  private stop = new AbortController();

  start(raw: LoadPlan): void {
    if (this.state.running) throw new Error('A load test is already running');
    const int = (x: unknown, lo: number, hi: number, what: string) => {
      if (!Number.isInteger(x) || (x as number) < lo || (x as number) > hi) throw new Error(`${what} must be between ${lo} and ${hi}`);
      return x as number;
    };
    if (!Array.isArray(raw.users) || !raw.users.length || raw.users.length > 12) throw new Error('Choose 1 to 12 concurrency levels');
    const plan: LoadPlan = {
      url: baseUrl(raw.url),
      model: String(raw.model),
      key: raw.key || undefined,
      vocab: int(raw.vocab, 1, 1e7, 'Vocabulary'),
      prompt: int(raw.prompt, 1, 200000, 'Prompt length'),
      output: int(raw.output, 2, 20000, 'Output length'),
      users: raw.users.map(u => int(u, 1, 512, 'Concurrency')),
    };
    this.stop = new AbortController();
    this.state = { running: true, level: plan.users[0], levels: [], done: 0, total: 0, before: null, after: null };
    void this.run(plan, this.state, this.stop.signal);
  }
  cancel(): void {
    this.stop.abort();
  }

  private async run(p: LoadPlan, s: LoadState, signal: AbortSignal): Promise<void> {
    const metrics = () =>
      readMetrics(p.url, p.key).then(
        r => r.state,
        () => null,
      );
    try {
      s.before = await metrics();
      // The first request pays for warm-up, so it is not counted.
      const small = { ...p, prompt: Math.min(p.prompt, 32), output: 8 };
      let warm = await request(small, signal),
        text = false;
      if (!warm.ok && /^HTTP 4\d\d.*(prompt|input|str)/s.test(warm.error ?? '')) {
        const again = await request({ ...small, text: true }, signal);
        if (again.ok) {
          warm = again;
          text = true;
        }
      }
      if (!warm.ok && !signal.aborted) throw new Error(warm.error);
      for (const users of p.users) {
        if (signal.aborted) break;
        s.level = users;
        s.done = 0;
        s.total = Math.max(3, users * 2);
        const results: RequestResult[] = [],
          live: Live[] = [],
          poll = setInterval(() => {
            void readLive().then(l => {
              if (live.at(-1) !== l) live.push(l);
            });
          }, 500);
        const t0 = performance.now();
        let sent = 0;
        // Fast servers get more requests, so that every level is long enough to be measured.
        const more = () => !signal.aborted && (sent < s.total || (performance.now() - t0 < 4000 && sent < 5000));
        // Each user sends the next request as soon as the last one finishes.
        try {
          await Promise.all(
            Array.from({ length: users }, async () => {
              while (more()) {
                sent++;
                const r = await request({ ...p, text }, signal);
                results.push(r);
                s.done++;
                if (!r.ok && results.filter(x => !x.ok).length > 20) break;
              }
            }),
          );
        } finally {
          clearInterval(poll);
        }
        if (signal.aborted) break;
        s.levels.push(summarise(users, results, live.length > 2 ? live.slice(1) : live));
        if (results.every(r => !r.ok)) break;
      }
      s.after = await metrics();
    } catch (e) {
      s.error = (e as Error).message;
    } finally {
      s.running = false;
    }
  }
}
