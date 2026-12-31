/** Depth: one small chart per role showing how its values spread, layer by layer. */
import { num } from '../core/format.ts';
import type { Metric } from '../core/metrics.ts';
import { sizeOf, type Tensor } from '../core/model.ts';
import type { Stats } from '../core/scan.ts';
import { magnitudeQuantiles, type Row } from '../core/structure.ts';
import { app } from './app.ts';
import { shortRole } from './atlas.ts';
import { componentColor } from './color.ts';
import { h, svg, tooltip } from './dom.ts';
import { seg, shortLabel } from './rail.ts';

const W = 300,
  H = 150,
  L = 42,
  R = 10,
  T = 10,
  B = 22;
// The low end of |x| is always near zero and says little, so the bands start at the first quarter.
const QS = [0.25, 0.5, 0.75, 0.999];
interface Fan {
  layer: number;
  q: number[];
  max: number;
  rms: number;
  list: Tensor[];
}

export class DepthView {
  readonly el = h('div', { class: 'stage scroll page' });
  private mode: 'spread' | 'lens' = 'spread';
  private seen = '';

  render(): void {
    if (!app.model) return;
    // A comparison has no spread of its own, so picking a difference lens switches to it.
    if (app.metricId !== this.seen) {
      if (this.seen) this.mode = app.metricId === 'rms' ? 'spread' : 'lens';
      else if (app.metric?.needsDiff || app.metric?.cost) this.mode = 'lens';
      this.seen = app.metricId;
    }
    const top = this.el.scrollTop,
      m = app.metric,
      lens = this.mode === 'lens' && m;
    const blocks = app.structure.stacks
      .map(s => {
        const rows = s.rows.filter(
          r => (!r.flat || s.rows.every(x => x.flat)) && (!app.filter || r.cells.some(c => c?.some(t => app.matches(t)))),
        );
        return { s, rows, charts: lens ? this.lines(rows, m) : this.fans(rows) };
      })
      .filter(b => b.rows.length);
    this.el.replaceChildren(
      h(
        'div',
        { class: 'depth-bar' },
        seg(
          'Show',
          lens ? 'lens' : 'spread',
          [['spread', '|w| quantiles'], ...(m ? [['lens', shortLabel(m)] as ['lens', string]] : [])],
          v => {
            this.mode = v;
            this.render();
          },
        ),
        lens
          ? null
          : h(
              'div',
              { class: 'keys' },
              h('span', {}, h('i', { class: 'k-max' }), 'max'),
              h('span', {}, h('i', { class: 'k-98' }), 'p99.9'),
              h('span', {}, h('i', { class: 'k-50' }), 'p25–p75'),
              h('span', {}, h('i', { class: 'k-mid' }), 'median'),
            ),
      ),
      ...(blocks.length
        ? blocks
            .flatMap(b => [
              blocks.length > 1 ? h('h2', { class: 'stack-name' }, b.s.name) : null,
              h('div', { class: 'multiples' }, b.charts),
            ])
            .filter(x => x !== null)
        : [
            h(
              'div',
              { class: 'empty' },
              app.filter ? 'No role matches the filter.' : 'This model has no repeated blocks to plot by layer.',
            ),
          ]),
    );
    this.el.scrollTop = top;
  }

  private frame(
    r: Row,
    layers: number,
    lo: number,
    hi: number,
    ticks: { at: number; text: string }[],
    body: SVGElement[],
    sub: string,
    tip: (layer: number) => (Node | string)[] | null,
  ): HTMLElement {
    const X = (l: number) => L + (layers < 2 ? 0.5 : l / (layers - 1)) * (W - L - R),
      Y = (v: number) => T + ((hi - v) / (hi - lo)) * (H - T - B);
    const chosen = app.selected && r.cells.some(c => c?.includes(app.selected!)) ? app.selected.layer : -1;
    const rule = svg('line', { class: 'cross', y1: T, y2: H - B, visibility: 'hidden' });
    const near = (e: MouseEvent) => {
      const b = (e.currentTarget as Element).getBoundingClientRect();
      return Math.min(layers - 1, Math.max(0, Math.round(((((e.clientX - b.left) / b.width) * W - L) / (W - L - R)) * (layers - 1))));
    };
    const every = [1, 2, 5, 10, 20, 50].find(e => layers / e <= 8) ?? 100;
    return h(
      'figure',
      { class: 'multiple' },
      h(
        'figcaption',
        {},
        h('i', { style: `background:${componentColor(r.component)}` }),
        h('b', {}, shortRole(r.role)),
        h('span', { class: 'muted' }, sub),
      ),
      svg(
        'svg',
        {
          viewBox: `0 0 ${W} ${H}`,
          role: 'img',
          'aria-label': `${r.role} by layer`,
          onpointermove: (e: PointerEvent) => {
            const l = near(e),
              t = tip(l);
            tooltip(t ? e : null, ...(t ?? []));
            rule.setAttribute('x1', String(X(l)));
            rule.setAttribute('x2', String(X(l)));
            rule.setAttribute('visibility', 'visible');
          },
          onpointerleave: () => {
            tooltip(null);
            rule.setAttribute('visibility', 'hidden');
          },
          onclick: (e: MouseEvent) => {
            const t = r.cells[near(e)]?.[0];
            if (t) app.set({ selected: t });
          },
          ondblclick: (e: MouseEvent) => {
            const t = r.cells[near(e)]?.[0];
            if (t) {
              tooltip(null);
              app.set({ selected: t, open: t });
            }
          },
        },
        svg('rect', { x: 0, y: 0, width: W, height: H, class: 'hit' }),
        ...ticks.map(t =>
          svg(
            'g',
            {},
            svg('line', { x1: L, x2: W - R, y1: Y(t.at), y2: Y(t.at), class: 'grid-line' }),
            svg('text', { x: L - 6, y: Y(t.at) + 3.5, 'text-anchor': 'end' }, t.text),
          ),
        ),
        chosen >= 0 ? svg('line', { x1: X(chosen), x2: X(chosen), y1: T, y2: H - B, class: 'chosen' }) : null,
        ...body,
        rule,
        ...Array.from({ length: Math.ceil(layers / every) }, (_, i) =>
          svg('text', { x: X(i * every), y: H - 6, 'text-anchor': 'middle' }, String(i * every)),
        ),
      ),
    );
  }

  private fans(rows: Row[]): HTMLElement[] {
    const data = rows.map(r =>
      r.cells.flatMap((list, layer): Fan[] => {
        const s = (list ?? []).map(t => app.stats.get(t.name)).filter((x): x is Stats => !!x && x.absMax > 0),
          q = s.length ? magnitudeQuantiles(s, QS) : null;
        if (!q) return [];
        const n = s.reduce((a, x) => a + x.count, 0);
        return [
          {
            layer,
            q,
            max: Math.max(...s.map(x => x.absMax)),
            rms: Math.sqrt(s.reduce((a, x) => a + x.rms ** 2 * x.count, 0) / n),
            list: list!,
          },
        ];
      }),
    );
    const all = data.flat();
    if (!all.length) return [];
    // One shared axis, so roles can be compared with each other.
    const log = Math.log10,
      lows = all.map(f => log(f.q[0])).sort((a, b) => a - b);
    const lo = lows[Math.floor(lows.length * 0.02)] - 0.1,
      hi = Math.max(...all.map(f => log(f.max))) + 0.12;
    const step = hi - lo > 7 ? 2 : 1,
      ticks: { at: number; text: string }[] = [];
    for (let e = Math.ceil(lo); e <= hi; e += step)
      ticks.push({ at: e, text: e >= -2 && e <= 3 ? String(Number((10 ** e).toPrecision(1))) : `1e${String(e).replace('-', '−')}` });
    return rows.map((r, i) => {
      const f = data[i],
        layers = r.cells.length,
        X = (l: number) => L + (layers < 2 ? 0.5 : l / (layers - 1)) * (W - L - R),
        Y = (v: number) => T + ((hi - Math.max(lo, log(v))) / (hi - lo)) * (H - T - B);
      const area = (a: number, b: number) =>
        `M${f.map(p => `${X(p.layer).toFixed(1)} ${Y(p.q[b]).toFixed(1)}`).join('L')}L${[...f]
          .reverse()
          .map(p => `${X(p.layer).toFixed(1)} ${Y(p.q[a]).toFixed(1)}`)
          .join('L')}Z`;
      const loud = f.filter(p => p.max / p.rms > 60).length;
      return this.frame(
        r,
        layers,
        lo,
        hi,
        ticks,
        f.length
          ? [
              svg('path', { d: area(0, 3), class: 'band-98' }),
              svg('path', { d: area(0, 2), class: 'band-50' }),
              svg('path', { d: `M${f.map(p => `${X(p.layer).toFixed(1)} ${Y(p.q[1]).toFixed(1)}`).join('L')}`, class: 'mid' }),
              ...f.map(p =>
                svg('circle', { cx: X(p.layer), cy: Y(p.max), r: layers > 50 ? 1.6 : 2.4, class: p.max / p.rms > 60 ? 'max loud' : 'max' }),
              ),
            ]
          : [],
        loud ? `extreme outliers in ${loud} layer${loud > 1 ? 's' : ''}` : '',
        l => {
          const p = f.find(x => x.layer === l);
          return p
            ? [
                h('strong', {}, `Layer ${l}`),
                h('div', {}, 'max |w| ', h('b', {}, num(p.max)), ` (${num(p.max / p.rms)}× RMS)`),
                h('div', {}, 'p99.9 ', h('b', {}, num(p.q[3]))),
                h('div', {}, 'median |w| ', h('b', {}, num(p.q[1]))),
                h('div', { class: 'muted hint' }, 'Click for details'),
              ]
            : null;
        },
      );
    });
  }

  private lines(rows: Row[], m: Metric): HTMLElement[] {
    const f = (x: number) => (m.log ? Math.log10(x) : x),
      ok = (x: number) => Number.isFinite(x) && (!m.log || x > 0);
    const data = rows.map(r =>
      r.cells.map(list => {
        const v = (list ?? []).map(t => ({ v: app.value(t), n: sizeOf(t) })).filter(x => ok(x.v)),
          n = v.reduce((a, x) => a + x.n, 0);
        return n ? v.reduce((a, x) => a + x.v * x.n, 0) / n : NaN;
      }),
    );
    const all = data.flat().filter(ok).map(f);
    if (!all.length) return [];
    let lo = Math.min(...all),
      hi = Math.max(...all);
    const pad = (hi - lo) * 0.08 || Math.abs(hi) * 0.1 || 1;
    lo -= pad;
    hi += pad;
    const ticks = [0.1, 0.5, 0.9].map(p => {
      const at = lo + p * (hi - lo);
      return { at, text: m.format(m.log ? 10 ** at : at).replace(' dB', '') };
    });
    return rows.map((r, i) => {
      const layers = r.cells.length,
        X = (l: number) => L + (layers < 2 ? 0.5 : l / (layers - 1)) * (W - L - R),
        Y = (v: number) => T + ((hi - f(v)) / (hi - lo)) * (H - T - B);
      const v = data[i],
        pts = v.map((y, l) => ({ l, y })).filter(p => ok(p.y));
      const worst = pts.length ? pts.reduce((a, p) => ((m.invert ? p.y < a.y : p.y > a.y) ? p : a)) : null;
      return this.frame(
        r,
        layers,
        lo,
        hi,
        ticks,
        pts.length
          ? [
              svg('path', { d: `M${pts.map(p => `${X(p.l).toFixed(1)} ${Y(p.y).toFixed(1)}`).join('L')}`, class: 'mid' }),
              svg('circle', { cx: X(worst!.l), cy: Y(worst!.y), r: 3.5, class: 'peak' }),
            ]
          : [],
        worst ? `${m.invert ? 'lowest' : 'highest'} ${m.format(worst.y)} at layer ${worst.l}` : m.needsDiff ? 'no change' : 'no values',
        l => (ok(v[l]) ? [h('strong', {}, `Layer ${l}`), h('div', {}, `${m.label} `, h('b', {}, m.format(v[l])))] : null),
      );
    });
  }
}
