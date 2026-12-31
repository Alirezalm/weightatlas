/** The load and the hardware that every estimate uses, shared by all pages that show one. */
import { tensorCosts, type Cost } from '../core/cost.ts';
import { measuredSetup } from '../core/hardware.ts';
import type { Model } from '../core/model.ts';
import { cacheBits, modelShape, type Estimate, type Load, type Precision, type Shape } from '../core/perf.ts';
import { cacheType, type ServerState } from '../core/serving.ts';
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
  /** Bits, or "stored". */
  precision: string;
  cache: string;
  prompt: number;
  output: number;
  users: number;
  /** GPUs that serve the model, or 0 for all that were measured. */
  gpus: number;
}
export const st: Scenario = {
  model: '',
  precision: 'stored',
  cache: 'stored',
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

const bits = (x: string) => (x === 'stored' ? x : Number(x)) as Precision;
export const loadNow = (): Load => ({
  precision: bits(st.precision),
  cache: bits(st.cache),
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
    'Weight precision',
    st.precision,
    [
      ['stored', 'As stored'],
      ['16', '16'],
      ['8', '8'],
      ['4', '4-bit'],
    ],
    v => put({ precision: v }),
  );
/** Follows the checkpoint until the user chooses, like the default setting of vLLM. */
export function cachePrecision(s: Shape): HTMLElement {
  const all = [...new Set([16, 8, 4, s.kvBits])].sort((a, b) => b - a);
  return seg(
    'KV cache precision',
    String(cacheBits(s, loadNow().cache)),
    all.map((x, i) => [String(x), i < all.length - 1 ? String(x) : `${x}-bit`]),
    v => put({ cache: Number(v) === s.kvBits ? 'stored' : v }),
  );
}
/** "upper bound", and what it takes for granted. */
export const bound = (kind: 'upper' | 'lower', e: Estimate): string => `${kind} bound${e.for16Bit ? ' for 16-bit arithmetic' : ''}`;
export const ttft = (e: Estimate): string => `TTFT, ${e.prefill === null ? 'unknown' : bound('lower', e)}`;
/** Why the limits leave out compute. Null when they do not. */
export function onlyMemory(e: Estimate, s: Shape, l: Load): string | null {
  if (e.prefill !== null) return null;
  const why = !hardware()?.setup.flops
    ? 'The benchmark could not measure compute.'
    : s.quantizedMath && l.precision === 'stored'
      ? 'Engines compute this checkpoint with fewer than 16 bits, and the benchmark measures only 16.'
      : 'With this KV cache, engines can compute with fewer than 16 bits, and the benchmark measures only 16.';
  return `The limits count only memory traffic. ${why}`;
}
/** The KV cache of a server: what it reports, or what the user chose if it reports nothing. Null for a type that is unknown here. */
export function servedCache(state: ServerState | null): Precision | null {
  const name = state?.config.cache_dtype;
  return name === undefined ? loadNow().cache : cacheType(name);
}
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
