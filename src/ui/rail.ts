/** The left rail: every lens with its trend over depth, and the legend of the active one. */
import { num } from '../core/format.ts';
import { metricPosition, type Metric } from '../core/metrics.ts';
import type { Tensor } from '../core/model.ts';
import { byLayer } from '../core/structure.ts';
import { app } from './app.ts';
import { css, DTYPES, dtypeColor, dtypeLabel, gradient } from './color.ts';
import { h, svg } from './dom.ts';
import { textured } from './paint.ts';

export const shortLabel = (m: Metric): string => m.label.replace(/ \(.*\)$/, '');

const SW = 74,
  SH = 20;
function spark(v: number[]): SVGElement {
  const ok = v.map((y, x) => ({ x, y })).filter(p => Number.isFinite(p.y));
  if (ok.length < 2) return svg('svg', { class: 'spark', viewBox: `0 0 ${SW} ${SH}` });
  const lo = Math.min(...ok.map(p => p.y)),
    hi = Math.max(...ok.map(p => p.y)),
    flat = hi - lo < 1e-9;
  const pts = ok.map(
    p => `${(2 + (p.x / (v.length - 1)) * (SW - 4)).toFixed(1)} ${(flat ? SH / 2 : 2.5 + ((hi - p.y) / (hi - lo)) * (SH - 5)).toFixed(1)}`,
  );
  return svg('svg', { class: 'spark', viewBox: `0 0 ${SW} ${SH}`, 'aria-hidden': 'true' }, svg('path', { d: `M${pts.join('L')}` }));
}

const list = h('div', { class: 'lenses', role: 'radiogroup', 'aria-label': 'Color by' });
const legend = h('div', { class: 'legend' });
const options = h('div', { class: 'rail-options' });
let marker: HTMLElement | null = null;
export const rail = h(
  'aside',
  { class: 'rail', 'aria-label': 'Lenses' },
  h('div', { class: 'rail-scroll' }, list),
  h('div', { class: 'rail-foot' }, options, legend),
);

export function seg<T extends string>(label: string, now: T, opts: [T, string][], set: (v: T) => void): HTMLElement {
  return h(
    'div',
    { class: 'seg', role: 'group', 'aria-label': label },
    opts.map(([v, s]) => h('button', { 'aria-pressed': String(v === now), onclick: () => set(v) }, s)),
  );
}

const choose = (id: string) => app.set({ metricId: id });
const lens = (id: string, label: string, right: Node | null) =>
  h(
    'button',
    { class: 'lens', role: 'radio', 'aria-checked': String(app.metricId === id), 'data-lens': id, onclick: () => choose(id) },
    h('span', {}, label),
    right,
  );

export function renderRail(): void {
  const m = app.model!,
    focus = (document.activeElement as HTMLElement | null)?.dataset?.lens;
  const item = (x: Metric) => {
    const none = x.cost
      ? typeof app.costs === 'string'
      : app.scanned && !x.needsDiff && !m.tensors.some(t => !Number.isNaN(app.value(t, x)));
    const b = lens(
      x.id,
      shortLabel(x),
      x.id === 'params'
        ? null
        : x.cost && !none
          ? h('span', { class: 'none num' }, x.format(m.tensors.reduce((a, t) => a + (app.value(t, x) || 0), 0)).replace(' FLOP', ''))
          : none
            ? h('span', { class: 'none' }, 'no values')
            : spark(byLayer(m, t => app.value(t, x), !!x.log)),
    );
    if (none) {
      b.disabled = true;
      b.title = 'Not applicable: simulated quantization needs unquantized weights.';
      if (x.id !== 'q4' && x.id !== 'q8') b.title = 'This model has no weights that can be read.';
    }
    if (none && x.cost) b.title = `No inference cost for this model. ${app.costs}`;
    return b;
  };
  const diff = app.metrics.filter(x => x.needsDiff),
    own = app.metrics.filter(x => !x.needsDiff && !x.cost && x.id !== 'params');
  list.replaceChildren(
    ...(diff.length ? [h('h3', {}, 'Difference'), ...diff.map(item)] : []),
    h('h3', {}, 'Weights'),
    ...own.map(item),
    h('h3', { title: 'Totals for one decode step at the workload set below the map' }, 'Per decode step'),
    ...app.metrics.filter(x => x.cost).map(item),
    h('h3', {}, 'Storage'),
    item(app.metrics.find(x => x.id === 'params')!),
    lens('dtype', 'Dtype', null),
  );
  if (focus) list.querySelector<HTMLElement>(`[data-lens="${focus}"]`)?.focus();

  const files = m.entry.files.length > 1;
  options.replaceChildren(
    ...(app.view === 'atlas' && app.metric && !app.metric.cost
      ? [
          h('span', { class: 'muted' }, 'Color scale'),
          seg(
            'Color scale',
            app.scale,
            [
              ['row', 'Per row'],
              ['model', 'Whole model'],
            ],
            v => app.set({ scale: v }),
          ),
        ]
      : app.view === 'map'
        ? [
            h('span', { class: 'muted' }, 'Area'),
            seg(
              'Area',
              app.area,
              [['bytes', 'Bytes'], ...(app.metric?.cost ? [['cost', 'Cost'] as ['cost', string]] : []), ['equal', 'Equal']],
              v => app.set({ sizeBy: v }),
            ),
            files ? h('span', { class: 'muted' }, 'Group by') : '',
            files
              ? seg(
                  'Group by',
                  app.groupBy,
                  [
                    ['module', 'Module'],
                    ['shard', 'File'],
                  ],
                  v => app.set({ groupBy: v }),
                )
              : '',
          ]
        : []),
  );
  document.querySelector('.rail-foot')?.toggleAttribute('hidden', app.view === 'depth');
}

/** Drawn after the view, because the Atlas works out the spread. */
export function renderLegend(spread: number): void {
  const m = app.metric,
    model = app.model!;
  marker = null;
  if (app.view === 'depth') {
    legend.replaceChildren();
    return;
  }
  if (!m) {
    const seen = DTYPES.filter(d => model.tensors.some(t => dtypeLabel(t.dtype) === d.label));
    legend.replaceChildren(
      ...seen.map(d =>
        h(
          'div',
          { class: 'key' },
          h('i', {
            class: 'swatch',
            style: `background:${css(dtypeColor(model.tensors.find(t => dtypeLabel(t.dtype) === d.label)!.dtype))}`,
          }),
          d.label,
        ),
      ),
    );
    return;
  }
  const row = app.view === 'atlas' && app.byRow;
  if (row) {
    const ends = textured()
      ? ['row min', 'row max']
      : Number.isNaN(spread)
        ? ['', '']
        : m.log
          ? [`${num(2 ** -spread)}×`, `${num(2 ** spread)}×`]
          : m.invert
            ? [`+${m.format(spread)}`, `−${m.format(spread)}`]
            : [`−${m.format(spread)}`, `+${m.format(spread)}`];
    legend.replaceChildren(
      h('div', { class: 'ramp', style: `background:${gradient(textured() ? 'seq' : 'div')}` }),
      h('div', { class: 'ends' }, h('span', {}, ends[0]), textured() ? '' : h('span', {}, 'row median'), h('span', {}, ends[1])),
      textured()
        ? h(
            'p',
            { class: 'muted' },
            'Each cell is a 64 × 64 RMS thumbnail of its matrix. The hidden dimension is vertical, so an outlier feature forms a line across layers.',
          )
        : '',
    );
    return;
  }
  const range = app.metricRange(),
    N = 32,
    bins = new Array<number>(N).fill(0);
  let any = false;
  for (const t of model.tensors) {
    if (t.rows < 2) continue;
    const p = metricPosition(m, range, app.value(t));
    if (!Number.isNaN(p)) {
      bins[Math.min(N - 1, Math.floor(p * N))] += 1;
      any = true;
    }
  }
  if (!any) {
    legend.replaceChildren();
    return;
  }
  const top = Math.max(...bins),
    [lo, hi] = range;
  marker = h('i', { class: 'mark', hidden: true });
  legend.replaceChildren(
    h(
      'div',
      { class: 'bins', title: 'How many matrices fall on each color' },
      bins.map(b => h('i', { style: `height:${b ? Math.max(6, (b / top) * 100) : 0}%` })),
    ),
    h('div', { class: 'ramp', style: `background:${gradient('seq')}` }, marker),
    h('div', { class: 'ends' }, h('span', {}, m.format(m.invert ? hi : lo)), h('span', {}, m.format(m.invert ? lo : hi))),
  );
}

/** Show where the hovered tensor falls on the scale. */
export function markLegend(t: Tensor | null): void {
  if (!marker || !app.metric) return;
  const p = t ? metricPosition(app.metric, app.metricRange(), app.value(t)) : NaN;
  marker.hidden = Number.isNaN(p);
  if (!marker.hidden) marker.style.left = `${p * 100}%`;
}
