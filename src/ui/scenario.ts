/** The load and hardware that every estimate uses, shared by the Roofline page and the inference lenses. */
import { tensorCosts, type Cost } from '../core/cost.ts';
import { GPU_SPECS } from '../core/hardware.ts';
import type { Model } from '../core/model.ts';
import { modelShape, type Load, type Precision, type Setup, type Shape } from '../core/perf.ts';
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
  hw: string;
  count: number;
  bandwidth: number;
  flops: number;
  memory: number;
  precision: string;
  prompt: number;
  output: number;
  users: number;
}
export const st: Scenario = {
  model: '',
  hw: 'here',
  count: 1,
  bandwidth: 1000,
  flops: 100,
  memory: 24,
  precision: 'stored',
  prompt: 1024,
  output: 256,
  users: 1,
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
export function hardware(): { setup: Setup; name: string; source: string } | null {
  if (st.hw === 'here') {
    const s = box.setup(),
      g = box.machine?.gpus;
    return s && { setup: s, name: gpuNames(g!.filter(x => x.name === g![0].name)), source: s.source };
  }
  if (st.hw === 'custom')
    return {
      setup: {
        bandwidth: st.bandwidth * 1e9 * st.count,
        flops: st.flops > 0 ? st.flops * 1e12 * st.count : null,
        memory: st.memory * 1e9 * st.count,
        usable: 0.9,
      },
      name: 'Custom GPU',
      source: 'entered by you',
    };
  const g = GPU_SPECS.find(x => x.name === st.hw);
  return g
    ? {
        setup: {
          bandwidth: g.spec.bandwidth * st.count,
          flops: g.spec.flops && g.spec.flops * st.count,
          memory: g.spec.memory! * st.count,
          usable: 0.9,
        },
        name: `${st.count > 1 ? `${st.count} × ` : ''}${g.name}`,
        source: 'from the spec sheet',
      }
    : null;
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
export function gpuSelect(id: string): HTMLSelectElement {
  const here = box.machine?.gpus[0]?.name;
  return select(
    id,
    st.hw,
    [
      ['here', here ? `This machine (${here})` : 'This machine'],
      ...GPU_SPECS.map(g => [g.name, g.name] as [string, string]),
      ['custom', 'Custom…'],
    ],
    v => {
      put({ hw: v });
      if (v === 'custom') app.set({ section: 'speed' });
    },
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
