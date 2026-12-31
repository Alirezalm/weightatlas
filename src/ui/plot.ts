/** A line plot in real pixels that can be redrawn in place, keeping the hover readout while data moves. */
import { h, svg, tooltip } from './dom.ts';

export interface Series {
  name: string;
  cls: string;
  points: [x: number, y: number][];
  dots?: boolean;
  area?: boolean;
}
export interface PlotOptions {
  height: number;
  label: string;
  y: (v: number) => string;
  x: (v: number) => string;
  logX?: boolean;
  logY?: boolean;
  /** Fixed ends of the axes. The y axis otherwise runs from zero to the largest value. */
  max?: number;
  domain?: [number, number];
  ticks?: number[];
  rule?: { y: number; label: string };
  onclick?: (x: number) => void;
}

const nice = (v: number) => {
  const p = 10 ** Math.floor(Math.log10(v));
  return ([1, 2, 2.5, 5, 10].find(k => k * p >= v) ?? 10) * p;
};

export class Plot {
  readonly el = h('div', { class: 'plot' });
  private series: Series[] = [];
  private pointer: { clientX: number; clientY: number } | null = null;
  private o: PlotOptions;
  private waiting = false;
  constructor(o: PlotOptions) {
    this.o = o;
    this.el.style.height = `${o.height}px`;
    this.el.addEventListener('pointermove', e => {
      this.pointer = { clientX: e.clientX, clientY: e.clientY };
      this.draw();
    });
    this.el.addEventListener('pointerleave', () => {
      this.pointer = null;
      tooltip(null);
      this.draw();
    });
    new ResizeObserver(() => this.draw()).observe(this.el);
  }
  set(series: Series[], more: Partial<PlotOptions> = {}): this {
    this.series = series;
    Object.assign(this.o, more);
    this.draw();
    return this;
  }

  private draw(): void {
    const { o, el } = this,
      w = el.clientWidth,
      ht = o.height,
      all = this.series.flatMap(s => s.points).filter(p => Number.isFinite(p[1]));
    // Not on the page yet: whatever is drawn now would be stale by then.
    if (!w) {
      el.replaceChildren();
      if (!this.waiting) {
        this.waiting = true;
        requestAnimationFrame(() => {
          this.waiting = false;
          if (el.isConnected) this.draw();
        });
      }
      return;
    }
    if (!all.length) {
      el.replaceChildren(h('span', { class: 'muted plot-empty' }, 'No data yet'));
      return;
    }
    const L = 46,
      R = 10,
      T = 8,
      B = 20,
      fx = (v: number) => (o.logX ? Math.log2(v) : v),
      fy = (v: number) => (o.logY ? Math.log10(v) : v);
    const xs = all.map(p => p[0]),
      [x0, x1] = o.domain ?? [Math.min(...xs), Math.max(...xs)];
    const peak = Math.max(...all.map(p => p[1]));
    // A far-away rule would squeeze the data into a flat line, so it is left out until the data comes near it.
    const rule = o.rule && o.rule.y < peak * 2.5 ? o.rule : null,
      top = Math.max(peak, rule ? rule.y * 1.1 : 0),
      low = Math.min(...all.map(p => p[1]).filter(v => v > 0), rule?.y || Infinity);
    const y1 = o.max ?? (o.logY ? 10 ** Math.ceil(Math.log10(top) - 1e-9) : nice(top || 1)),
      y0 = o.logY ? 10 ** Math.floor(Math.log10(low) + 1e-9) : 0,
      span = fy(y1) - fy(y0) || 1;
    const X = (v: number) => L + (x1 === x0 ? 0.5 : (fx(v) - fx(x0)) / (fx(x1) - fx(x0))) * (w - L - R),
      Y = (v: number) => T + (1 - (fy(Math.min(y1, Math.max(v, y0))) - fy(y0)) / span) * (ht - T - B);
    const levels = o.logY ? Array.from({ length: Math.round(span) + 1 }, (_, i) => y0 * 10 ** i) : ht < 100 ? [0, y1] : [0, y1 / 2, y1];
    const text = (x: number, y: number, s: string, a = 'start') => svg('text', { x, y, 'text-anchor': a }, s);
    const kids: (SVGElement | null)[] = [
      ...levels.flatMap(v => [
        svg('line', { x1: L, x2: w - R, y1: Y(v), y2: Y(v), class: 'grid-line' }),
        text(L - 6, Y(v) + 3.5, o.y(v), 'end'),
      ]),
    ];
    let lastLabel = -Infinity;
    for (const v of o.ticks ?? [x0, x1]) {
      const x = X(v);
      if (x - lastLabel < 34) continue;
      lastLabel = x;
      kids.push(text(x, ht - 5, o.x(v), o.ticks ? 'middle' : v === x0 ? 'start' : 'end'));
    }
    if (rule)
      kids.push(
        svg('line', { x1: L, x2: w - R, y1: Y(rule.y), y2: Y(rule.y), class: 'plot-rule' }),
        text(w - R, Y(rule.y) - 4, rule.label, 'end'),
      );
    for (const s of this.series) {
      const p = s.points.filter(q => Number.isFinite(q[1]));
      if (!p.length) continue;
      const d = p.map((q, i) => `${i ? 'L' : 'M'}${X(q[0]).toFixed(1)} ${Y(q[1]).toFixed(1)}`).join('');
      if (s.area && p.length > 1)
        kids.push(
          svg('path', { d: `${d}L${X(p.at(-1)![0]).toFixed(1)} ${Y(y0)}L${X(p[0][0]).toFixed(1)} ${Y(y0)}Z`, class: `plot-area ${s.cls}` }),
        );
      kids.push(svg('path', { d, class: `plot-line ${s.cls}` }));
      if (s.dots) for (const q of p) kids.push(svg('circle', { cx: X(q[0]), cy: Y(q[1]), r: 4.5, class: `plot-dot ${s.cls}` }));
    }
    if (this.pointer) {
      const px = this.pointer.clientX - el.getBoundingClientRect().left,
        near = xs.reduce((a, v) => (Math.abs(X(v) - px) < Math.abs(X(a) - px) ? v : a));
      kids.push(svg('line', { x1: X(near), x2: X(near), y1: T, y2: ht - B, class: 'cross' }));
      tooltip(
        this.pointer,
        h('div', { class: 'muted' }, o.x(near)),
        ...this.series.map(s => {
          const q = s.points.find(p => p[0] === near);
          return q && Number.isFinite(q[1])
            ? h('div', {}, h('i', { class: `line-key ${s.cls}` }), `${s.name} `, h('b', {}, o.y(q[1])))
            : '';
        }),
      );
    }
    el.replaceChildren(svg('svg', { width: w, height: ht, role: 'img', 'aria-label': o.label }, ...kids));
  }
}
export const lineKey = (cls: string, label: string): HTMLElement => h('span', {}, h('i', { class: `line-key ${cls}` }), label);
