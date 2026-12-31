/** Best possible speed of a model on this machine, before an engine is installed. */
import { fingerprint, type ModelEntry } from '../core/discover.ts';
import { bytes, count, plural } from '../core/format.ts';
import { benchAdvice } from '../core/hardware.ts';
import { loadModel } from '../core/model.ts';
import {
  attainable,
  computeLimit,
  estimate,
  modelShape,
  sweep,
  work,
  type Estimate,
  type Load,
  type Setup,
  type Shape,
  type Work,
} from '../core/perf.ts';
import { app } from './app.ts';
import { h } from './dom.ts';
import { advice, block, duration, flops, noSpeed, speed } from './hardware.ts';
import { box } from './machine.ts';
import { lineKey, Plot } from './plot.ts';
import { Roofline, type Mark } from './roofline.ts';
import {
  bound,
  cachePrecision,
  gpuCount,
  hardware,
  loadNow,
  onlyMemory,
  precision,
  put,
  select,
  slider,
  st,
  servedCache,
  ttft,
} from './scenario.ts';

type Hardware = NonNullable<ReturnType<typeof hardware>>;

const shapes = new WeakMap<ModelEntry, Shape | string | Promise<void>>();
/** The shape of a listed model, read from its headers the first time. */
export function shapeOf(e: ModelEntry): Shape | string | null {
  const s = shapes.get(e);
  if (s && !(s instanceof Promise)) return s;
  if (!s)
    shapes.set(
      e,
      loadModel(e)
        .then(
          m => {
            shapes.set(e, modelShape(m));
          },
          x => {
            shapes.set(e, (x as Error).message);
          },
        )
        .finally(() => app.changed()),
    );
  return null;
}
export const rateText = (v: number): string =>
  v === 0 ? '0' : v >= 100 ? Math.round(v).toLocaleString('en-US') : v >= 10 ? v.toFixed(0) : v.toFixed(1);

export class SpeedView {
  readonly el = h('div', { class: 'main' });
  private side = h('aside', { class: 'form' });
  private out = h('div', { class: 'deck' });
  private key = '';
  private total = new Plot({
    height: 210,
    label: 'Total output throughput by concurrency',
    y: rateText,
    x: v => plural(v, 'request'),
    logX: true,
  });
  private each = new Plot({
    height: 210,
    label: 'Output throughput per request by concurrency',
    y: rateText,
    x: v => plural(v, 'request'),
    logX: true,
  });
  private roof = new Roofline();
  constructor() {
    this.el.append(this.side, this.out);
  }

  render(): void {
    void box.load();
    const entry =
      app.entries.find(e => e.id === st.model) ??
      app.model?.entry ??
      app.entries.find(e => typeof shapeOf(e) !== 'string') ??
      app.entries[0];
    const shape = entry ? shapeOf(entry) : 'Open a model first.',
      key = JSON.stringify([
        st,
        entry?.id,
        shape,
        app.entries.length,
        box.machine?.gpus,
        box.bench,
        box.benching,
        box.error,
        document.documentElement.dataset.theme,
      ]);
    if (key === this.key) return;
    this.key = key;
    this.form(entry, shape);
    const hw = hardware(),
      inner = h('div', { class: 'deck-inner' });
    this.out.replaceChildren(inner);
    if (!shape || typeof shape === 'string') {
      inner.append(h('p', { class: 'empty' }, shape ? `No estimate for this model. ${shape}` : 'Reading the model…'));
      return;
    }
    const load = loadNow(),
      long = load.prompt + load.output > shape.maxContext,
      doubts = hw ? benchAdvice(box.machine!, box.bench!) : [];
    inner.append(
      h(
        'header',
        { class: 'deck-head' },
        h(
          'div',
          {},
          h('h1', {}, app.shortName(shape.name)),
          h(
            'p',
            { class: 'muted' },
            hw
              ? `Roofline estimate on ${hw.name}. Memory bandwidth ${speed(hw.setup.bandwidth)}${hw.setup.flops ? ` and compute ${flops(hw.setup.flops)}` : ''}, measured.`
              : 'The limits of this machine follow from what the model needs and what the machine reaches.',
          ),
        ),
      ),
      doubts.length ? advice(doubts) : '',
      long
        ? h(
            'p',
            { class: 'verdict sev warning' },
            h('span', {}, `Prompt and output exceed the model's context window of ${count(shape.maxContext)} tokens.`),
          )
        : '',
      ...(hw ? this.limits(shape, hw, load, fingerprint(entry!)) : [noSpeed(), this.needs(shape, work(shape, load), load)]),
    );
  }

  private limits(shape: Shape, hw: Hardware, load: Load, files: string): (Node | string)[] {
    const e = estimate(shape, hw.setup, load),
      { memory, gpus } = hw.setup,
      cache = e.cachePerUser * load.users,
      left = Math.max(0, memory - e.weights - cache),
      installed = gpus.reduce((a, g) => a + g.memory, 0);
    const stat = (v: string, unit: string, text: string) =>
      h('div', {}, h('b', {}, v, unit ? h('small', {}, ` ${unit}`) : null), h('span', {}, text));
    const most = `most ${count(e.maxUsers)} ${e.maxUsers === 1 ? 'request of this length fits' : 'requests of this length fit'}`,
      verdict = e.fits
        ? `At ${most} in GPU memory.`
        : e.room <= 0
          ? `Out of memory: the weights need ${bytes(e.weights)}, and only ${bytes(memory)} are available.`
          : e.maxUsers
            ? `Out of memory at concurrency ${load.users}: at ${most}.`
            : 'Out of memory: the weights fit, but not the KV cache of a request of this length.';
    const bar = (b: number, cls: string) => h('span', { class: cls, style: `flex:${b} 0 0` });
    return [
      h(
        'div',
        { class: 'stats' },
        stat(rateText(e.perUser), 'tokens/s', `per request, TTFT included, ${bound('upper', e)}`),
        load.users > 1 ? stat(rateText(e.total), 'tokens/s', `total output throughput, ${bound('upper', e)}`) : null,
        stat(e.prefill === null ? '–' : duration(e.prefill), '', ttft(e)),
        stat(
          duration(e.latency),
          '',
          `${load.users > 1 ? 'average ' : ''}end-to-end latency for ${count(load.output)} output tokens, ${bound('lower', e)}`,
        ),
      ),
      onlyMemory(e, shape, load) ? h('p', { class: 'verdict' }, onlyMemory(e, shape, load)) : '',
      h('p', { class: `verdict sev ${e.fits ? 'ok' : 'critical'}` }, h('span', {}, verdict)),
      block(
        'GPU memory',
        `The engine needs a part of it for itself, so fewer requests fit in practice.${memory < installed ? ` macOS recommends using at most ${bytes(memory)} of ${bytes(installed)} for the GPU.` : ''}`,
        h('div', { class: 'stack tall' }, bar(e.weights, 'm-w'), bar(cache, 'm-kv'), left ? bar(left, 'm-free') : null),
        h(
          'div',
          { class: 'keys' },
          h('span', {}, h('i', { class: 'm-w' }), `weights ${bytes(e.weights)}`),
          h('span', {}, h('i', { class: 'm-kv' }), `KV cache ${bytes(cache)}`),
          h('span', {}, h('i', { class: 'm-free' }), `${bytes(left)} of ${bytes(memory)} left`),
        ),
      ),
      this.needs(shape, e, load),
      this.step(shape, hw.setup, e, load),
      this.roofline(shape, hw, load, files) ?? '',
      this.curves(shape, hw.setup, load, e.maxUsers, files) ?? '',
      h(
        'p',
        { class: 'muted fine' },
        'These are limits, not predictions: real engines reach a fraction of them. They take the best run of the benchmark as the top speed of the GPU, and count the traffic of weights and KV cache and the FLOPs of all matrix products. Several GPUs count as one with the sum of their speeds. The limits do not hold with speculative decoding, for prompts that are already in the prefix cache, and for models so small that they fit in the caches of the GPU.',
      ),
    ];
  }

  /** The numbers behind every estimate, so that they can be checked by hand. */
  private needs(s: Shape, w: Work, l: Load): HTMLElement {
    const least = s.moe ? 'at least ' : '',
      row = (name: string, note: string, weights: number, cache: number, ops: number | null, more = '') =>
        h(
          'tr',
          {},
          h('th', {}, name, h('small', { class: 'muted' }, note)),
          [
            more + bytes(weights),
            cache ? bytes(cache) : '–',
            more + bytes(weights + cache),
            ops === null ? '–' : `${count(Math.round(ops))} FLOP`,
          ].map(x => h('td', {}, x)),
        );
    return block(
      'What the model needs',
      'Calculated from the size of every tensor and the workload. It is the same on every machine.',
      h(
        'div',
        { class: 'scroll' },
        h(
          'table',
          { class: 'plain needs' },
          h(
            'thead',
            {},
            h(
              'tr',
              {},
              ['', 'Weights', 'KV cache', 'Weights and cache', 'Compute'].map(x => h('th', {}, x)),
            ),
          ),
          h(
            'tbody',
            {},
            row('Kept in memory', `for ${plural(l.users, 'request')}`, w.weights, w.cachePerUser * l.users, null),
            row('Read for a prompt', `${count(l.prompt)} tokens`, w.weightsPerPass, 0, w.prefillOps, least),
            row(
              'Read for each decode step',
              l.users > 1 ? `one token for each of ${l.users} requests` : 'one token',
              w.bytesPerStep - w.cachePerStep,
              w.cachePerStep,
              w.opsPerStep,
              least,
            ),
          ),
        ),
      ),
    );
  }

  private step(s: Shape, hw: Setup, e: Estimate, l: Load): HTMLElement {
    const kv = e.cachePerStep / hw.bandwidth,
      w = e.stepMemory - kv,
      compute = e.stepCompute;
    const line = (name: string, parts: [number, string][], v: number) =>
      h(
        'div',
        { class: 'time-row' },
        h('span', {}, name),
        h(
          'span',
          { class: 'time-bar' },
          parts.map(([p, c]) => h('i', { class: c, style: `width:${(p / e.step) * 100}%` })),
        ),
        h('b', { class: 'num' }, duration(v)),
      );
    return block(
      'Decode step',
      `One token for every request in the batch. Memory access and compute overlap, so the slower one sets the step time: ${duration(e.step)}, ${e.limit === 'compute' ? 'compute-bound' : 'memory-bound'}.`,
      line(
        'Memory traffic',
        [
          [w, 'm-w'],
          [kv, 'm-kv'],
        ],
        e.stepMemory,
      ),
      compute === null ? h('p', { class: 'muted' }, 'The time for compute is unknown.') : line('Compute', [[compute, 'm-c']], compute),
      s.moe
        ? h(
            'p',
            { class: 'muted' },
            l.users > 1
              ? `MoE: each token is routed to ${s.moe.used} of ${s.moe.total} experts in a layer. The limit counts the fastest case, in which all ${l.users} requests need the same ones. If they share as few as possible, a step reads ${bytes(e.mostPerPass)} of weights and takes at least ${duration(Math.max((e.mostPerPass + e.cachePerStep) / hw.bandwidth, compute ?? 0))}.`
              : `MoE: each token is routed to ${s.moe.used} of ${s.moe.total} experts in a layer, so one request reads only a part of the weights in each step. More requests can need more of them.`,
          )
        : null,
    );
  }

  /** Where this workload sits on the roofline of this machine, and how close the last load test came. */
  private roofline(s: Shape, hw: Hardware, l: Load, files: string): HTMLElement | null {
    const { gpus, bandwidth } = hw.setup,
      flops = computeLimit(s, hw.setup, l),
      e = estimate(s, hw.setup, l);
    if (!flops) return null;
    const at = (label: string, ops: number, read: number): Mark => ({
      label,
      intensity: ops / read,
      flops: attainable(hw.setup, ops / read),
      measured: false,
    });
    const marks = [at(`decode, concurrency ${l.users}`, e.opsPerStep, e.bytesPerStep), at('prefill', e.prefillOps, e.weightsPerPass)],
      run = JSON.parse(localStorage.getItem('run') ?? 'null'),
      cache = run && servedCache(run.before);
    const levels =
      cache && run.files === files && /^(https?:\/\/)?(localhost|127\.|\[::1\])/.test(run.plan.url)
        ? run.levels.filter((x: any) => x.itl?.p50 > 0)
        : [];
    // A step of the server does the work of this model once, in the time between two tokens.
    for (const x of levels) {
      const m = estimate(s, hw.setup, {
        precision: 'stored',
        cache,
        prompt: Math.round(x.prompt || run.plan.prompt),
        output: Math.round(x.output || run.plan.output),
        users: x.users,
      });
      marks.push({
        label: `load test, concurrency ${x.users}`,
        intensity: m.opsPerStep / m.bytesPerStep,
        flops: m.opsPerStep / x.itl.p50,
        measured: true,
      });
    }
    this.roof.set({
      bandwidth,
      flops,
      // The benchmark multiplies on one GPU at a time, so its points say nothing about several.
      sweep: gpus.length === 1 ? box.bench?.gpus.find(g => g.index === gpus[0].index)?.sweep : undefined,
      marks,
    });
    const ridge = flops / bandwidth,
      i = marks[0].intensity;
    return block(
      'Roofline',
      `Decode runs at ${i < 10 ? i.toFixed(1) : Math.round(i)} FLOP/byte, ${i < ridge ? `left of the ridge at ${Math.round(ridge)}, so memory bandwidth limits it to ${Math.round((marks[0].flops / flops) * 100) || 'under 1'}% of peak compute` : `right of the ridge at ${Math.round(ridge)}, so compute limits it`}.`,
      this.roof.el,
      this.roof.keys(),
    );
  }

  private curves(s: Shape, hw: Setup, l: Load, room: number, files: string): HTMLElement | null {
    if (room < 1) return null;
    const most = Math.min(512, room),
      xs = [...new Set([...sweep(most), most])],
      e = xs.map(users => estimate(s, hw, { ...l, users }));
    if (xs.length < 2) return null;
    // From here on, the total grows by less than 1%.
    const flat = e.findIndex(x => x.total > e.at(-1)!.total * 0.99),
      run = JSON.parse(localStorage.getItem('run') ?? 'null');
    // A load test of the same model on this machine belongs in the same picture.
    const got = run?.files === files && run.plan.prompt === l.prompt && run.plan.output === l.output ? run.levels : [],
      ticks = [...new Set([...xs, ...got.map((x: any) => x.users)])].sort((a, b) => a - b);
    this.total.set(
      [
        { name: 'limit', cls: 'limit', dots: true, points: xs.map((u, i) => [u, e[i].total]) },
        ...(got.length ? [{ name: 'measured', cls: 's1', dots: true, points: got.map((x: any) => [x.users, x.total]) }] : []),
      ],
      { ticks, x: v => String(v) },
    );
    this.each.set(
      [
        { name: 'limit', cls: 'limit', dots: true, points: xs.map((u, i) => [u, e[i].perUser]) },
        ...(got.length ? [{ name: 'measured', cls: 's1', dots: true, points: got.map((x: any) => [x.users, x.total / x.users]) }] : []),
      ],
      { ticks, x: v => String(v) },
    );
    return block(
      'Throughput vs. concurrency',
      `Batching amortizes weight traffic over all requests. ${flat === xs.length - 1 ? `The limit still grows at concurrency ${most}${most === room ? ', the most that fits in GPU memory' : ''}.` : `The limit stops growing at concurrency ${xs[flat]}, where ${e[flat].limitTogether === 'compute' ? 'compute' : 'reading the KV cache'} takes up the time.`}`,
      h(
        'div',
        { class: 'cols two' },
        h('figure', {}, h('figcaption', {}, 'Total output tok/s'), this.total.el),
        h('figure', {}, h('figcaption', {}, 'Output tok/s per request, TTFT included'), this.each.el),
      ),
      h('div', { class: 'keys' }, lineKey('limit', 'upper bound'), got.length ? lineKey('s1', 'measured in your last load test') : null),
    );
  }

  private form(entry: ModelEntry | undefined, shape: Shape | string | null): void {
    const gpus = gpuCount();
    // Rebuilding a slider while it is held would end the drag.
    if (this.side.querySelector('input[type=range]:active')) return;
    const act = document.activeElement?.id,
      field = (label: string, el: Node) => h('label', {}, h('span', {}, label), el);
    this.side.replaceChildren(
      h('h3', {}, 'Model'),
      field(
        'Weights',
        select(
          'model',
          entry?.id ?? '',
          app.entries.map(e => [e.id, e.name]),
          v => put({ model: v }),
        ),
      ),
      h('div', { class: 'field' }, h('span', {}, 'Weight precision'), precision()),
      shape && typeof shape !== 'string' ? h('div', { class: 'field' }, h('span', {}, 'KV cache precision'), cachePrecision(shape)) : '',
      h('h3', {}, 'Workload'),
      slider('prompt'),
      slider('output'),
      slider('users'),
      ...(gpus ? [h('h3', {}, 'Hardware'), gpus] : []),
    );
    if (act) document.getElementById(act)?.focus();
  }
}
