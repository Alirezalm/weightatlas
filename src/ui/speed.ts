/** Best possible speed of a model on this machine, before an engine is installed. */
import { fingerprint, type ModelEntry } from '../core/discover.ts';
import { bytes, count, plural } from '../core/format.ts';
import { benchAdvice } from '../core/hardware.ts';
import { loadModel } from '../core/model.ts';
import {
  attainable,
  estimate,
  modelShape,
  sweep,
  work,
  type Estimate,
  type Load,
  type Precision,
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
import { gpuCount, hardware, loadNow, precision, put, select, slider, st } from './scenario.ts';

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
    this.form(entry);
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
      ...(hw ? this.limits(shape, hw, load, fingerprint(entry!)) : [noSpeed(), this.needs(work(shape, load), load)]),
    );
  }

  private limits(shape: Shape, hw: Hardware, load: Load, files: string): (Node | string)[] {
    const e = estimate(shape, hw.setup, load),
      usable = hw.setup.memory * hw.setup.usable,
      cache = e.cachePerUser * load.users;
    const stat = (v: string, unit: string, text: string) =>
      h('div', {}, h('b', {}, v, unit ? h('small', {}, ` ${unit}`) : null), h('span', {}, text));
    const verdict = e.fits
      ? `Fits in GPU memory. Max. concurrency at this sequence length: ${count(e.maxUsers)}.`
      : e.room <= 0
        ? `Out of memory: weights need ${bytes(e.weights)}, ${bytes(usable)} usable.`
        : `Out of memory at concurrency ${load.users}. Max. concurrency: ${e.maxUsers}.`;
    const bar = (b: number, cls: string) => h('span', { class: cls, style: `flex:${b} 0 0` });
    return [
      h(
        'div',
        { class: 'stats' },
        stat(rateText(e.perUser), 'tokens/s', 'per request, TTFT included, upper bound'),
        load.users > 1 ? stat(rateText(e.total), 'tokens/s', 'total output throughput, upper bound') : null,
        stat(
          e.prefill === null ? '–' : duration(e.prefill),
          '',
          e.prefill === null ? 'TTFT: the benchmark could not measure compute' : 'TTFT, lower bound',
        ),
        stat(
          duration(e.latency),
          '',
          `${load.users > 1 ? 'average ' : ''}end-to-end latency for ${count(load.output)} output tokens, lower bound`,
        ),
      ),
      h('p', { class: `verdict sev ${e.fits ? 'ok' : 'critical'}` }, h('span', {}, verdict)),
      block(
        'GPU memory',
        '',
        h(
          'div',
          { class: 'stack tall' },
          bar(e.weights, 'm-w'),
          bar(cache, 'm-kv'),
          e.weights + cache < usable ? bar(usable - e.weights - cache, 'm-free') : null,
        ),
        h(
          'div',
          { class: 'keys' },
          h('span', {}, h('i', { class: 'm-w' }), `weights ${bytes(e.weights)}`),
          h('span', {}, h('i', { class: 'm-kv' }), `KV cache ${bytes(cache)}`),
          h('span', {}, h('i', { class: 'm-free' }), `free ${bytes(Math.max(0, usable - e.weights - cache))} of ${bytes(usable)} usable`),
        ),
      ),
      this.needs(e, load),
      this.step(shape, hw.setup, e),
      this.roofline(shape, hw, load, files) ?? '',
      this.curves(shape, hw.setup, load, e.maxUsers, files) ?? '',
      h(
        'p',
        { class: 'muted fine' },
        'Upper bounds, not predictions; real engines reach a fraction of them. The model counts weight and FP16 KV cache traffic and matmul FLOPs. It assumes linear multi-GPU scaling, no speculative decoding, no prefix caching, and prefill that is not batched with decode.',
      ),
    ];
  }

  /** The numbers behind every estimate, so that they can be checked by hand. */
  private needs(w: Work, l: Load): HTMLElement {
    const row = (name: string, note: string, weights: number, cache: number, ops: number | null) =>
      h(
        'tr',
        {},
        h('th', {}, name, h('small', { class: 'muted' }, note)),
        [bytes(weights), cache ? bytes(cache) : '–', bytes(weights + cache), ops === null ? '–' : `${count(Math.round(ops))} FLOP`].map(x =>
          h('td', {}, x),
        ),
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
            row('Read for a prompt', `${count(l.prompt)} tokens`, w.prefillBytes, 0, w.prefillOps),
            row(
              'Read for each decode step',
              l.users > 1 ? `one token for each of ${l.users} requests` : 'one token',
              w.bytesPerStep - w.cachePerStep,
              w.cachePerStep,
              w.opsPerStep,
            ),
          ),
        ),
      ),
    );
  }

  private step(s: Shape, hw: Setup, e: Estimate): HTMLElement {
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
      compute === null
        ? h('p', { class: 'muted' }, 'Compute: unknown, because the benchmark could not measure it.')
        : line('Compute', [[compute, 'm-c']], compute),
      s.moe
        ? h(
            'p',
            { class: 'muted' },
            `MoE: each token is routed to ${s.moe.used} of ${s.moe.total} experts, so a single request reads only part of the weights. Larger batches activate more experts per step.`,
          )
        : null,
    );
  }

  /** Where this workload sits on the roofline of this machine, and how close the last load test came. */
  private roofline(s: Shape, hw: Hardware, l: Load, files: string): HTMLElement | null {
    if (!hw.setup.flops) return null;
    const { gpus } = hw.setup,
      e = estimate(s, hw.setup, l);
    const at = (label: string, ops: number, read: number): Mark => ({
      label,
      intensity: ops / read,
      flops: attainable(hw.setup, ops / read),
      measured: false,
    });
    const marks = [at(`decode, concurrency ${l.users}`, e.opsPerStep, e.bytesPerStep), at('prefill', e.prefillOps, e.prefillBytes)],
      run = JSON.parse(localStorage.getItem('run') ?? 'null');
    const levels =
      run?.files === files && /^(https?:\/\/)?(localhost|127\.|\[::1\])/.test(run.plan.url)
        ? run.levels.filter((x: any) => x.itl?.p50 > 0)
        : [];
    // A step of the server does the work of this model once, in the time between two tokens.
    for (const x of levels) {
      const m = estimate(s, hw.setup, {
        precision: 'stored',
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
      bandwidth: hw.setup.bandwidth,
      flops: hw.setup.flops,
      // The benchmark multiplies on one GPU at a time, so its points say nothing about several.
      sweep: gpus.length === 1 ? box.bench?.gpus.find(g => g.index === gpus[0].index)?.sweep : undefined,
      marks,
    });
    const ridge = hw.setup.flops / hw.setup.bandwidth,
      i = marks[0].intensity;
    return block(
      'Roofline',
      `Decode runs at ${i < 10 ? i.toFixed(1) : Math.round(i)} FLOP/byte, ${i < ridge ? `left of the ridge at ${Math.round(ridge)}, so memory bandwidth limits it to ${Math.round((marks[0].flops / hw.setup.flops) * 100) || 'under 1'}% of peak compute` : `right of the ridge at ${Math.round(ridge)}, so compute limits it`}.`,
      this.roof.el,
      this.roof.keys(),
    );
  }

  private curves(
    s: Shape,
    hw: Setup,
    l: { precision: Precision; prompt: number; output: number },
    room: number,
    files: string,
  ): HTMLElement | null {
    if (room < 1) return null;
    const most = Math.min(512, room),
      xs = [...new Set([...sweep(most), most])],
      e = xs.map(users => estimate(s, hw, { ...l, users }));
    if (xs.length < 2) return null;
    const best = e.reduce((a, x, i) => (x.total > e[a].total ? i : a), 0),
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
      `Batching amortizes weight traffic over all requests. ${best === xs.length - 1 ? `Total throughput still grows at concurrency ${xs[best]}${most === room ? ', the most that fits in GPU memory' : ''}.` : `Total throughput peaks near concurrency ${xs[best]}.`}`,
      h(
        'div',
        { class: 'cols two' },
        h('figure', {}, h('figcaption', {}, 'Total output tok/s'), this.total.el),
        h('figure', {}, h('figcaption', {}, 'Output tok/s per request, TTFT included'), this.each.el),
      ),
      h('div', { class: 'keys' }, lineKey('limit', 'upper bound'), got.length ? lineKey('s1', 'measured in your last load test') : null),
    );
  }

  private form(entry: ModelEntry | undefined): void {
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
      h('div', { class: 'field' }, h('span', {}, 'Precision'), precision()),
      h('h3', {}, 'Workload'),
      slider('prompt'),
      slider('output'),
      slider('users'),
      ...(gpus ? [h('h3', {}, 'Hardware'), gpus] : []),
    );
    if (act) document.getElementById(act)?.focus();
  }
}
