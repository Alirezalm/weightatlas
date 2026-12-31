/** A running inference server: live metrics, a load test, and what holds it back. */
import { fingerprint } from '../core/discover.ts';
import { count, pct, plural } from '../core/format.ts';
import { cacheBits, estimate, type Load } from '../core/perf.ts';
import {
  bestWithin,
  diagnose,
  histoMean,
  modelBase,
  modelName,
  rate,
  type Level,
  type LoadPlan,
  type ServerState,
} from '../core/serving.ts';
import { app } from './app.ts';
import { h } from './dom.ts';
import { advice, block, duration, noSpeed } from './hardware.ts';
import { api, box, KEEP } from './machine.ts';
import { lineKey, Plot } from './plot.ts';
import { cachePrecision, gpuCount, hardware, onlyMemory, servedCache } from './scenario.ts';
import { rateText, shapeOf } from './speed.ts';

interface LoadState {
  running: boolean;
  level: number;
  levels: Level[];
  done: number;
  total: number;
  error?: string;
  before: ServerState | null;
  after: ServerState | null;
}
interface Metrics {
  state: ServerState | null;
  models: string[];
  note?: string;
}
interface Run {
  plan: Omit<LoadPlan, 'key'>;
  levels: Level[];
  before: ServerState | null;
  after: ServerState | null;
  at: number;
  engine: string;
  /** Fingerprint of the files that the server ran, or empty when unknown. A name can mean other files tomorrow. */
  files: string;
}

const saved = JSON.parse(localStorage.getItem('server') ?? '{}');
const st = { url: 'http://localhost:8000', prompt: 512, output: 128, max: 16, ttft: 1000, itl: 50, ...saved } as {
  url: string;
  prompt: number;
  output: number;
  max: number;
  ttft: number;
  itl: number;
};
const keep = () => localStorage.setItem('server', JSON.stringify(st));
const users = (max: number) => {
  const o: number[] = [];
  for (let n = 1; n < max; n *= 2) o.push(n);
  return [...o, max];
};

export class ServerView {
  readonly el = h('div', { class: 'deck' });
  /** Kept in memory only. */
  private apiKey = '';
  private info: Metrics | null = null;
  private history: ServerState[] = [];
  private status = '';
  private epoch = 0;
  private load: LoadState | null = null;
  private run: Run | null = JSON.parse(localStorage.getItem('run') ?? 'null');
  private model = '';
  private live = h('div');
  private test = h('div');
  private result = h('div');
  private statusEl = h('p', { class: 'muted status', role: 'status' });
  private button = h('button', { class: 'primary' });
  private plots: Record<string, Plot> = {};
  private built = false;
  private resultKey = '';

  render(): void {
    void box.load();
    if (!this.built) this.build();
    this.results();
  }

  private build(): void {
    this.built = true;
    const url = h('input', { id: 'url', type: 'text', value: st.url, spellcheck: 'false', 'aria-label': 'Server address' }),
      key = h('input', { type: 'password', placeholder: 'API key, if needed', 'aria-label': 'API key', autocomplete: 'off' });
    const form = h(
      'form',
      {
        class: 'connect',
        onsubmit: (e: Event) => {
          e.preventDefault();
          if (this.info) this.disconnect();
          else {
            st.url = url.value.trim();
            this.apiKey = key.value;
            keep();
            void this.connect();
          }
        },
      },
      url,
      key,
      this.button,
    );
    this.button.textContent = 'Connect';
    this.el.replaceChildren(
      h(
        'div',
        { class: 'deck-inner' },
        h(
          'header',
          { class: 'deck-head' },
          h(
            'div',
            {},
            h('h1', {}, 'Inference server'),
            h(
              'p',
              { class: 'muted' },
              'Connect to vLLM or any OpenAI-compatible server to monitor its metrics, run a load test, and compare measured throughput with the roofline.',
            ),
          ),
        ),
        form,
        this.statusEl,
        this.live,
        this.test,
        this.result,
      ),
    );
  }

  private disconnect(): void {
    this.epoch++;
    this.info = null;
    this.history = [];
    this.status = '';
    this.button.textContent = 'Connect';
    this.statusEl.textContent = '';
    this.live.replaceChildren();
    this.test.replaceChildren();
    this.plots = {};
  }

  private async connect(): Promise<void> {
    const epoch = ++this.epoch;
    this.statusEl.textContent = 'Connecting…';
    try {
      this.info = await api<Metrics>('metrics', { url: st.url, key: this.apiKey });
    } catch (e) {
      if (epoch === this.epoch) this.statusEl.textContent = (e as Error).message;
      return;
    }
    if (epoch !== this.epoch) return;
    this.button.textContent = 'Disconnect';
    this.model = this.info.models[0] ?? this.info.state?.model ?? '';
    this.buildTest();
    if (this.info.state) {
      this.history = [this.info.state];
      this.buildLive();
    }
    // A test may still be running from before a reload.
    void api<LoadState>('load/state').then(s => {
      if (s.running) {
        this.load = s;
        void this.follow();
      }
    });
    let failed = 0;
    while (epoch === this.epoch) {
      this.statusEl.textContent =
        this.status ||
        [
          `Connected to ${this.info.state?.engine && this.info.state.engine !== 'unknown' ? this.info.state.engine : 'the server'}`,
          modelName(this.model),
          this.info.note,
        ]
          .filter(Boolean)
          .join('. ');
      await new Promise(r => setTimeout(r, 1000));
      if (epoch !== this.epoch) return;
      if (!this.info.state || document.hidden || app.section !== 'server') continue;
      try {
        const m = await api<Metrics>('metrics', { url: st.url, key: this.apiKey });
        if (epoch !== this.epoch) return;
        failed = 0;
        this.status = '';
        if (m.state) {
          this.history.push(m.state);
          if (this.history.length > KEEP) this.history.shift();
          this.tick();
        }
      } catch (e) {
        if (++failed > 2) this.status = (e as Error).message;
      }
    }
  }

  private buildLive(): void {
    const s = this.info!.state!,
      x = (v: number) => (v === 0 ? 'now' : `${Math.round(-v)} s ago`),
      plot = (id: string, label: string, y: (v: number) => string, max?: number) => {
        const p = (this.plots[id] = new Plot({ height: 110, label, y, x, max, domain: [-KEEP, 0] }));
        return h('figure', {}, h('figcaption', {}, label, h('b', { class: 'num', id: `now-${id}` })), p.el);
      };
    const known: [string, string][] = [
      ['block_size', 'KV block size'],
      ['gpu_memory_utilization', 'GPU memory utilization'],
      ['num_gpu_blocks', 'KV cache blocks'],
      ['enable_prefix_caching', 'Prefix caching'],
      ['cache_dtype', 'KV cache dtype'],
    ];
    const cfg = known
      .filter(([k]) => s.config[k] !== undefined && s.config[k] !== 'None')
      .map(([k, l]) => [l, s.config[k]] as [string, string]);
    this.live.replaceChildren(
      block(
        'Live metrics',
        '',
        h(
          'div',
          { class: 'cols three' },
          plot('gen', 'Generation throughput (tok/s)', rateText),
          plot('prompt', 'Prompt throughput (tok/s)', rateText),
          plot('req', 'Requests', v => String(Math.round(v))),
          s.kvUsage !== null ? plot('kv', 'KV cache usage', v => `${Math.round(v)}%`, 100) : null,
          s.ttft ? plot('ttft', 'TTFT, mean', duration) : null,
          s.itl ? plot('itl', 'ITL, mean', duration) : null,
        ),
        cfg.length
          ? h(
              'div',
              { class: 'tags' },
              cfg.map(([k, v]) => h('span', {}, h('span', { class: 'muted' }, `${k} `), v)),
            )
          : null,
        h('p', { class: 'muted', id: 'now-extra' }),
      ),
    );
    this.tick();
  }

  private tick(): void {
    const H = this.history,
      t = H.at(-1)!.t,
      at = (s: ServerState) => (s.t - t) / 1000;
    // Rates use a few seconds, because short windows jump between zero and large values.
    const back = (i: number) => H[Math.max(0, i - 5)],
      line = (get: (s: ServerState, b: ServerState) => number | null): [number, number][] =>
        H.map((s, i) => [at(s), i ? (get(s, back(i)) ?? NaN) : NaN]);
    const show = (id: string, sets: [string, string, [number, number][]][], f: (v: number) => string) => {
      const p = this.plots[id];
      if (!p) return;
      p.set(sets.map(([name, cls, points]) => ({ name, cls, points, area: sets.length === 1 })));
      const v = sets[0][2].at(-1)![1],
        el = this.live.querySelector(`#now-${id}`);
      if (el)
        el.replaceChildren(
          ...(sets.length > 1 ? sets.map(([name, cls, q]) => lineKey(cls, `${q.at(-1)![1]} ${name}`)) : [Number.isFinite(v) ? f(v) : '–']),
        );
    };
    show('gen', [['generated', 's1', line((s, b) => rate(s.generated, b.generated, (s.t - b.t) / 1000))]], rateText);
    show('prompt', [['prompt', 's1', line((s, b) => rate(s.prompt, b.prompt, (s.t - b.t) / 1000))]], rateText);
    show(
      'req',
      [
        ['running', 's1', H.map(s => [at(s), s.running ?? NaN])],
        ['waiting', 's2', H.map(s => [at(s), s.waiting ?? NaN])],
      ],
      String,
    );
    show('kv', [['in use', 's1', H.map(s => [at(s), (s.kvUsage ?? NaN) * 100])]], v => `${v.toFixed(v < 10 ? 1 : 0)}%`);
    show('ttft', [['average', 's1', line((s, b) => histoMean(s.ttft, b.ttft))]], duration);
    show('itl', [['average', 's1', line((s, b) => histoMean(s.itl, b.itl))]], duration);
    const s = H.at(-1)!,
      extra = this.live.querySelector('#now-extra');
    if (extra)
      extra.textContent = [
        s.prefixQueries ? `${pct((s.prefixHits ?? 0) / s.prefixQueries)} prefix cache hit rate since the server started.` : '',
        s.preemptions ? `${plural(s.preemptions, 'request')} preempted because the KV cache was full.` : '',
      ]
        .filter(Boolean)
        .join(' ');
  }

  private buildTest(): void {
    const num = (id: 'prompt' | 'output' | 'max', label: string, lo: number, hi: number) =>
      h(
        'label',
        {},
        h('span', {}, label),
        h('input', {
          type: 'number',
          min: lo,
          max: hi,
          value: st[id],
          required: true,
          onchange: (e: Event) => {
            const i = e.target as HTMLInputElement;
            if (i.checkValidity()) {
              st[id] = Math.round(Number(i.value));
              keep();
              this.testButton();
            }
          },
        }),
      );
    const models =
      this.info!.models.length > 1
        ? h(
            'label',
            {},
            h('span', {}, 'Model'),
            h(
              'select',
              {
                onchange: (e: Event) => {
                  this.model = (e.target as HTMLSelectElement).value;
                },
              },
              this.info!.models.map(m => h('option', { value: m }, modelName(m))),
            ),
          )
        : null;
    this.test.replaceChildren(
      block(
        'Load test',
        'Closed-loop test with random prompts of fixed length at increasing concurrency. It saturates the server, so do not run it against production.',
        h(
          'form',
          {
            class: 'test-form',
            onsubmit: (e: Event) => {
              e.preventDefault();
              void this.start();
            },
          },
          models,
          num('prompt', 'Prompt tokens', 1, 200000),
          num('output', 'Output tokens', 2, 20000),
          num('max', 'Max. concurrency', 1, 512),
          h('button', { class: 'primary', id: 'go' }),
        ),
        h('p', { class: 'muted', id: 'test-status', role: 'status' }),
      ),
    );
    this.testButton();
  }
  private testButton(): void {
    const b = this.test.querySelector<HTMLElement>('#go'),
      s = this.test.querySelector('#test-status'),
      l = this.load;
    if (!b || !s) return;
    b.textContent = l?.running ? 'Stop' : 'Run load test';
    s.textContent = l?.running
      ? l.total
        ? `Concurrency ${l.level}: ${plural(l.done, 'request')} done, at least ${l.total} planned`
        : 'Warming up'
      : l?.error
        ? `Stopped: ${l.error}`
        : `Concurrency levels: ${users(st.max).join(', ')}.`;
  }

  private async start(): Promise<void> {
    if (this.load?.running) {
      await api('load/stop');
      return;
    }
    const guess = this.localModel(),
      shape = guess ? shapeOf(guess) : null;
    const plan: LoadPlan = {
      url: st.url,
      model: this.model,
      key: this.apiKey,
      prompt: st.prompt,
      output: st.output,
      users: users(st.max),
      vocab: shape && typeof shape !== 'string' ? shape.vocab : 20000,
    };
    try {
      this.load = await api<LoadState>('load/start', plan);
    } catch (e) {
      this.load = { running: false, error: (e as Error).message, level: 0, levels: [], done: 0, total: 0, before: null, after: null };
      this.testButton();
      return;
    }
    const { key: _, ...rest } = plan;
    this.run = {
      plan: rest,
      levels: [],
      before: null,
      after: null,
      at: Date.now(),
      engine: this.info?.state?.engine ?? 'unknown',
      files: guess ? fingerprint(guess) : '',
    };
    void this.follow();
  }
  private async follow(): Promise<void> {
    while (this.load?.running) {
      this.testButton();
      this.results();
      await new Promise(r => setTimeout(r, 600));
      try {
        this.load = await api<LoadState>('load/state');
      } catch (e) {
        this.load = { ...this.load, running: false, error: (e as Error).message };
      }
      if (this.run) Object.assign(this.run, { levels: this.load.levels, before: this.load.before, after: this.load.after });
    }
    if (this.run?.levels.length) localStorage.setItem('run', JSON.stringify(this.run));
    this.testButton();
    this.results();
  }

  /** The files on this machine that the server most likely runs. */
  private localModel(name = this.model) {
    return name ? (app.entries.find(e => e.name === name) ?? app.entries.find(e => modelBase(e.name) === modelBase(name))) : undefined;
  }

  private results(): void {
    const r = this.run;
    if (!r?.levels.length) {
      this.result.replaceChildren();
      this.resultKey = '';
      return;
    }
    const entry = app.entries.find(e => fingerprint(e) === r.files),
      shape = entry ? shapeOf(entry) : null,
      setup = hardware()?.setup,
      cache = servedCache(r.before),
      reported = r.before?.config.cache_dtype,
      local = /^(https?:\/\/)?(localhost|127\.|\[::1\])/.test(r.plan.url);
    const key = JSON.stringify([
      r,
      typeof shape,
      shape === null,
      setup ?? [box.machine?.gpus.length, box.bench, box.benching, box.error],
      cache,
      st.ttft,
      st.itl,
      app.entries.length,
      this.load?.running,
    ]);
    if (key === this.resultKey || (this.result.contains(document.activeElement) && document.activeElement?.tagName === 'SELECT')) return;
    this.resultKey = key;
    const ready = shape && typeof shape !== 'string' && setup && local ? shape : null,
      ok = cache === null ? null : ready,
      load = (u: number, prompt: number, output: number): Load => ({
        precision: 'stored',
        cache: cache!,
        prompt: Math.round(prompt),
        output: Math.round(output),
        users: u,
      }),
      // With fewer bits in the cache, engines can also compute with fewer bits. The benchmark measures only 16.
      hw = ok && setup ? { ...setup, flops: cacheBits(ok, cache!) < 16 ? null : setup.flops } : null,
      est = (u: number, prompt: number, output: number) => (ok && hw ? estimate(ok, hw, load(u, prompt, output)) : null);
    const L = r.levels,
      best = bestWithin(L, { ttft: st.ttft / 1000, perToken: st.itl / 1000 }),
      e = L.map(l => est(l.users, l.prompt || r.plan.prompt, l.output || r.plan.output)),
      ticks = L.map(l => l.users);
    const chart = (
      label: string,
      y: (v: number) => string,
      get: (l: Level) => number,
      limit: ((i: number) => number | null | undefined) | null,
      rule?: { y: number; label: string },
    ) => {
      const p = new Plot({ height: 180, label, y, x: String, logX: true, ticks, rule });
      p.set([
        ...(limit && ok
          ? [{ name: 'limit', cls: 'limit', dots: true, points: L.map((l, i) => [l.users, limit(i) ?? NaN] as [number, number]) }]
          : []),
        { name: 'measured', cls: 's1', dots: true, points: L.map(l => [l.users, get(l)] as [number, number]) },
      ]);
      return h('figure', {}, h('figcaption', {}, label), p.el);
    };
    const goal = (id: 'ttft' | 'itl', label: string) =>
      h(
        'label',
        {},
        label,
        h('input', {
          type: 'number',
          min: 1,
          value: st[id],
          'aria-label': label,
          onchange: (ev: Event) => {
            const v = Number((ev.target as HTMLInputElement).value);
            if (v > 0) {
              st[id] = v;
              keep();
              (ev.target as HTMLElement).blur();
              this.results();
            }
          },
        }),
        'ms',
      );
    const pick = h(
      'select',
      {
        'aria-label': 'Model files',
        onchange: () => {
          r.files = pick.value;
          localStorage.setItem('run', JSON.stringify(r));
          pick.blur();
          app.changed();
          this.results();
        },
      },
      h('option', { value: '' }, 'none'),
      app.entries.map(x => h('option', { value: fingerprint(x) }, x.name)),
    );
    pick.value = entry ? r.files : '';
    const gpus = ready ? gpuCount('server-gpus') : null,
      kv = !ready
        ? null
        : reported === undefined
          ? h('span', { class: 'field' }, h('span', { class: 'muted' }, 'KV cache'), cachePrecision(ready))
          : h('span', { class: 'muted' }, `KV cache: ${ok ? `${cacheBits(ok, cache!)}-bit, the server reports ${reported}` : reported}`);
    // The results are not redrawn while a list is open, and a list with focus counts as open.
    gpus?.addEventListener('change', () => (document.activeElement as HTMLElement).blur());
    const done = !this.load?.running,
      why = !local
        ? 'The server runs on another host, so its roofline is unknown here. Start Weight Atlas on that host to compare.'
        : typeof shape === 'string'
          ? `No roofline for this checkpoint. ${shape}`
          : !entry
            ? 'Select the checkpoint the server runs to compare with the roofline.'
            : shape === null
              ? 'Reading the model…'
              : cache === null
                ? `No roofline, because the KV cache type ${reported} is not supported.`
                : ((ok && e[0] && onlyMemory(e[0], ok, load(1, 1, 1))) ?? '');
    this.result.replaceChildren(
      block(
        'Bottleneck analysis',
        '',
        h('div', { class: 'against' }, h('span', { class: 'muted' }, 'Roofline for'), pick, gpus, kv),
        why ? h('p', { class: 'muted' }, why) : setup ? null : noSpeed(),
        done
          ? advice(diagnose(L, est, local ? box.machine : null, r.before, r.after))
          : h('p', { class: 'muted' }, 'Available when the test ends.'),
      ),
      block(
        'Results',
        `${modelName(r.plan.model)}, ${count(r.plan.prompt)} prompt and ${count(r.plan.output)} output tokens, ${new Date(r.at).toLocaleString()}.`,
        h(
          'div',
          { class: 'goal' },
          goal('ttft', 'SLO: TTFT ≤'),
          goal('itl', 'ITL ≤'),
          h(
            'span',
            {},
            best ? h('b', {}, `Concurrency ${best.users}, ${rateText(best.total)} tok/s`) : h('b', {}, 'No tested level meets the SLO'),
            h('span', { class: 'muted' }, best ? ' is the highest throughput within the SLO at p95.' : ' at p95.'),
          ),
        ),
        h(
          'div',
          { class: 'cols three' },
          chart(
            'Total output tok/s',
            rateText,
            l => l.total,
            i => e[i]?.total,
          ),
          chart('TTFT, p95', duration, l => l.ttft.p95, null, { y: st.ttft / 1000, label: 'SLO' }),
          chart(
            'ITL, p95',
            duration,
            l => l.itl.p95,
            i => e[i]?.step,
            { y: st.itl / 1000, label: 'SLO' },
          ),
        ),
        h('div', { class: 'keys' }, lineKey('s1', 'measured'), ok ? lineKey('limit', 'roofline') : null),
        ok
          ? h(
              'p',
              { class: 'muted' },
              'For ITL, the roofline is the time of one step that serves all requests. A server that lets some of them wait can be faster than that.',
            )
          : null,
        h(
          'div',
          { class: 'scroll' },
          h(
            'table',
            { class: 'plain' },
            h(
              'thead',
              {},
              h(
                'tr',
                {},
                ['Concurrency', 'Output tok/s', '% of roofline', 'TTFT p50', 'TTFT p95', 'ITL p50', 'ITL p95', 'GPU util.', 'Failed'].map(
                  x => h('th', {}, x),
                ),
              ),
            ),
            h(
              'tbody',
              {},
              L.map((l, i) =>
                h(
                  'tr',
                  { class: l === best ? 'best' : '' },
                  [
                    String(l.users),
                    rateText(l.total),
                    e[i] ? pct(l.total / e[i]!.total) : '–',
                    duration(l.ttft.p50),
                    duration(l.ttft.p95),
                    duration(l.itl.p50),
                    duration(l.itl.p95),
                    l.gpu.util === null || !local ? '–' : `${Math.round(l.gpu.util)}%`,
                    l.failed ? `${l.failed} of ${l.requests}` : '0',
                  ].map(x => h('td', {}, x)),
                ),
              ),
            ),
          ),
        ),
      ),
    );
  }
}
