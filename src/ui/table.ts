/** Every tensor and number as a sortable table. Only visible rows are in the DOM. */
import { bytes, shape } from '../core/format.ts';
import type { Tensor } from '../core/model.ts';
import { app } from './app.ts';
import { h } from './dom.ts';

const ROW = 30;

export class TableView {
  readonly el = h('div', { class: 'stage scroll', onscroll: () => this.body() });
  private sort = { id: 'name', dir: 1 };
  private list: Tensor[] = [];
  private spans = new Map<string, [number, number]>();
  private table = h('table', { class: 'grid' });

  constructor() {
    this.el.append(this.table);
    new ResizeObserver(() => this.body()).observe(this.el);
  }

  private columns() {
    return [
      { id: 'name', label: 'Tensor', get: (t: Tensor): string | number => t.name, show: (t: Tensor) => t.name },
      { id: 'dtype', label: 'Type', get: (t: Tensor) => t.dtype, show: (t: Tensor) => t.dtype },
      { id: 'shape', label: 'Shape', get: (t: Tensor) => t.params, show: (t: Tensor) => shape(t.shape) },
      { id: 'bytes', label: 'Size', get: (t: Tensor) => t.bytes, show: (t: Tensor) => bytes(t.bytes) },
      ...app.metrics
        .filter(m => m.id !== 'params' && !(m.cost && typeof app.costs === 'string'))
        .map(m => ({
          id: m.id,
          label: m.label,
          get: (t: Tensor) => app.value(t, m),
          show: (t: Tensor) => {
            const v = app.value(t, m);
            return Number.isNaN(v) ? '–' : m.format(v);
          },
        })),
    ];
  }

  render(): void {
    if (!app.model) return;
    this.spans.clear();
    const cols = this.columns(),
      by = cols.find(c => c.id === this.sort.id) ?? cols[0],
      d = this.sort.dir;
    this.list = app.model.tensors
      .filter(t => app.matches(t))
      .map(t => [t, by.get(t)] as const)
      .sort(([, a], [, b]) => {
        if (typeof a === 'string') return d * a.localeCompare(b as string, 'en', { numeric: true });
        if (Number.isNaN(a) || Number.isNaN(b)) return Number(Number.isNaN(a)) - Number(Number.isNaN(b)); // blanks last, both ways
        return a === b ? 0 : d * (a < (b as number) ? -1 : 1);
      })
      .map(x => x[0]);
    this.table.replaceChildren(
      h(
        'thead',
        {},
        h(
          'tr',
          {},
          cols.map(c =>
            h(
              'th',
              { 'aria-sort': c.id === by.id ? (d > 0 ? 'ascending' : 'descending') : undefined },
              h(
                'button',
                {
                  onclick: () => {
                    this.sort = { id: c.id, dir: this.sort.id === c.id ? -d : c.id === 'name' || c.id === 'dtype' ? 1 : -1 };
                    this.render();
                  },
                },
                c.label,
                c.id === by.id ? (d > 0 ? ' ↑' : ' ↓') : '',
              ),
            ),
          ),
        ),
      ),
      h('tbody'),
    );
    this.body();
  }

  /** A thin bar under each number, so columns can be read as charts. */
  private bar(c: { id: string; get: (t: Tensor) => string | number }, t: Tensor): string | undefined {
    if (c.id === 'name' || c.id === 'dtype') return;
    const m = app.metrics.find(x => x.id === c.id),
      log = m ? m.log : true,
      f = (x: number) => (log ? Math.log(x) : x),
      ok = (x: unknown): x is number => typeof x === 'number' && Number.isFinite(x) && (!log || x > 0);
    if (!this.spans.has(c.id)) {
      const v = app.model!.tensors.map(c.get).filter(ok).map(f);
      this.spans.set(c.id, v.length ? [v.reduce((a, b) => Math.min(a, b)), v.reduce((a, b) => Math.max(a, b))] : [0, 0]);
    }
    const [lo, hi] = this.spans.get(c.id)!,
      x = c.get(t);
    if (!ok(x) || hi <= lo) return;
    return `--fill:${((f(x) - lo) / (hi - lo)).toFixed(3)}`;
  }

  private body(): void {
    const tb = this.table.tBodies[0];
    if (!tb || !this.el.clientHeight) return;
    const cols = this.columns(),
      from = Math.max(0, Math.floor(this.el.scrollTop / ROW) - 10),
      to = Math.min(this.list.length, from + Math.ceil(this.el.clientHeight / ROW) + 20);
    const gap = (n: number) => h('tr', { style: `height:${n * ROW}px`, 'aria-hidden': 'true' });
    tb.replaceChildren(
      gap(from),
      ...this.list.slice(from, to).map(t =>
        h(
          'tr',
          {
            class: t === app.selected ? 'on' : '',
            onclick: () => app.set({ selected: t }),
            ondblclick: () => app.set({ selected: t, open: t }),
          },
          cols.map((c, i) => h(i ? 'td' : 'th', { title: i ? undefined : t.name, style: this.bar(c, t) }, c.show(t))),
        ),
      ),
      gap(this.list.length - to),
    );
  }
}
