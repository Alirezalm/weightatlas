/** The load and the hardware that every estimate uses, shared by all pages that show one. */
import { tensorCosts, type Cost } from '../core/cost.ts';
import { measuredSetup } from '../core/hardware.ts';
import type { Model } from '../core/model.ts';
import { modelShape, type Load, type Precision, type Shape } from '../core/perf.ts';
import { app } from './app.ts';
import { h } from './dom.ts';
import { gpuNames } from './hardware.ts';
import { box } from './machine.ts';
import { seg } from './rail.ts';

const LENGTHS = [32, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072],
  USERS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512];
const SLIDERS = {
  prompt: ['Prompt tokens', LENGTHS],
  output: ['Output tokens', LENGTHS.slice(0, 8)],
  users: ['Concurrency', USERS],
} as const;
interface Scenario {
  model: string;
  precision: string;
  prompt: number;
  output: number;
  users: number;
  /** GPUs that serve the model, or 0 for all that were measured. */
  gpus: number;
}
export const st: Scenario = {
  model: '',
  precision: 'stored',
  prompt: 1024,
  output: 256,
  users: 1,
  gpus: 0,
  ...JSON.parse(localStorage.getItem('speed') ?? '{}'),
};
export const put = (p: Partial<Scenario>): void => {
  Object.assign(st, p);
  localStorage.setItem('speed', JSON.stringify(st));
  app.changed();
};

export const loadNow = (): Load => ({
  precision: (st.precision === 'stored' ? 'stored' : Number(st.precision)) as Precision,
  prompt: st.prompt,
  output: st.output,
  users: st.users,
});
/** The GPUs that serve the model, once the benchmark has measured them. */
export function hardware() {
  const setup = box.machine && measuredSetup(box.machine, box.bench, st.gpus || undefined);
  return setup && { setup, name: gpuNames(setup.gpus) };
}

const known = new WeakMap<Model, Shape | string>();
export function shapeNow(m: Model): Shape | string {
  let s = known.get(m);
  if (s === undefined) known.set(m, (s = modelShape(m)));
  return s;
}
let last: { model: Model; key: string; value: Map<string, Cost> } | null = null;
/** Bring the costs of all tensors up to date with the load. Cheap when nothing changed. */
export function updateCosts(): void {
  const m = app.model;
  if (!m) {
    app.costs = '';
    return;
  }
  const s = shapeNow(m),
    l = loadNow(),
    key = JSON.stringify(l);
  if (typeof s === 'string') {
    app.costs = s;
    if (app.metric?.cost) app.metricId = 'rms';
    return;
  }
  if (last?.model !== m || last.key !== key) last = { model: m, key, value: tensorCosts(m, s, l) };
  app.costs = last.value;
}

// ---- controls ----
export function select(id: string, value: string, opts: [string, string][], set: (v: string) => void): HTMLSelectElement {
  const s = h(
    'select',
    { id, onchange: () => set(s.value) },
    opts.map(([v, t]) => h('option', { value: v }, t)),
  );
  s.value = value;
  return s;
}
export const precision = (): HTMLElement =>
  seg(
    'Precision',
    st.precision,
    [
      ['stored', 'As stored'],
      ['16', '16'],
      ['8', '8'],
      ['4', '4-bit'],
    ],
    v => put({ precision: v }),
  );
/** Null when there is nothing to choose. */
export function gpuCount(id = 'gpus'): HTMLElement | null {
  const all = (box.machine && measuredSetup(box.machine, box.bench)?.gpus.length) ?? 0;
  if (all < 2) return null;
  const numbers = Array.from({ length: all }, (_, i) => String(i + 1));
  return h(
    'label',
    { class: 'field' },
    h('span', {}, 'GPUs'),
    select(
      id,
      String(Math.min(st.gpus || all, all)),
      numbers.map(n => [n, Number(n) < all ? n : all < box.machine!.gpus.length ? `${n}, all that were measured` : `${n}, all`]),
      v => put({ gpus: Number(v) < all ? Number(v) : 0 }),
    ),
  );
}
export function slider(id: keyof typeof SLIDERS, prefix = ''): HTMLElement {
  const [label, all] = SLIDERS[id],
    i = all.reduce((a, v, k) => (Math.abs(v - st[id]) < Math.abs(all[a] - st[id]) ? k : a), 0),
    now = h('b', { class: 'num' }, st[id].toLocaleString('en-US'));
  const input = h('input', {
    id: prefix + id,
    type: 'range',
    min: 0,
    max: all.length - 1,
    value: i,
    'aria-valuetext': String(st[id]),
    oninput: () => {
      const v = all[Number(input.value)];
      now.textContent = v.toLocaleString('en-US');
      input.setAttribute('aria-valuetext', String(v));
      put({ [id]: v });
    },
  });
  input.value = String(i);
  return h('label', { class: 'slider' }, h('span', {}, label, now), input);
}
