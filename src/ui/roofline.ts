/** A roofline diagram: attainable FLOPS against operational intensity, both on log scales. */
import { h, svg, tooltip } from './dom.ts';
import { flops as tera } from './hardware.ts';
import { attainable } from '../core/perf.ts';

/** A workload on the diagram: its upper bound, which lies on the roofline, or a measurement below it. */
export interface Mark {
  label: string;
  intensity: number;
  flops: number;
  measured: boolean;
}
export interface RoofData {
  /** Both ceilings come from the benchmark. */
  bandwidth: number;
  flops: number;
  /** For reference, on the Hardware page only. */
  spec?: { bandwidth: number; flops: number | null } | null;
  sweep?: [number, number][];
  marks?: Mark[];
}

const HEIGHT = 320,
  L = 62,
  R = 14,
  T = 14,
  B = 40;
const near = (v: number) => (v < 10 ? v.toFixed(1) : Math.round(v).toLocaleString('en-US'));

export class Roofline {
  readonly el = h('div', { class: 'plot roofline', style: `height:${HEIGHT}px` });
  private d: RoofData | null = null;
  constructor() {
    new ResizeObserver(() => this.draw()).observe(this.el);
  }
  set(d: RoofData): void {
    this.d = d;
    this.draw();
    // Pages take the diagram out while they build themselves again. Back in place it has the size from before, and the
    // observer reports only changes.
    if (!this.el.isConnected) requestAnimationFrame(() => this.draw());
  }

  keys(): HTMLElement {
    const d = this.d!,
      key = (cls: string, text: string) => h('span', {}, h('i', { class: cls }), text);
    return h(
      'div',
      { class: 'keys' },
      key('line-key roof', 'measured ceilings'),
      d.spec ? key('line-key limit', 'spec sheet, for reference') : null,
      d.sweep ? key('dot-key got', 'measured, matmul with batch 1 to 1,024') : null,
      d.marks?.some(m => !m.measured) ? key('dot-key bound', 'this workload, upper bound') : null,
      d.marks?.some(m => m.measured) ? key('dot-key run', 'last load test, measured') : null,
    );
  }

  private draw(): void {
    const d = this.d,
      w = this.el.clientWidth;
    if (!d || !w) return;
    const marks = d.marks ?? [],
      xs = [1, 1024, ...marks.map(m => m.intensity), ...(d.sweep ?? []).map(p => p[0])],
      x0 = 2 ** Math.floor(Math.log2(Math.min(...xs)) - 0.5),
      x1 = 2 ** Math.ceil(Math.log2(Math.max(...xs)) + 0.3);
    const ys = [attainable(d, x0), ...marks.map(m => m.flops), ...(d.sweep ?? []).map(p => p[1])],
      top = Math.max(d.flops, d.spec?.flops ?? 0) * 1.7,
      low = Math.min(...ys) * 0.7;
    const X = (v: number) => L + (Math.log(v / x0) / Math.log(x1 / x0)) * (w - L - R),
      Y = (v: number) => T + (Math.log(top / v) / Math.log(top / low)) * (HEIGHT - T - B);
    const text = (x: number, y: number, s: string, a = 'start', cls = '') => svg('text', { x, y, 'text-anchor': a, class: cls }, s),
      kids: SVGElement[] = [];
    for (let e = Math.ceil(Math.log10(low)); 10 ** e <= top; e++)
      kids.push(
        svg('line', { x1: L, x2: w - R, y1: Y(10 ** e), y2: Y(10 ** e), class: 'grid-line' }),
        text(L - 8, Y(10 ** e) + 4, `${Number((10 ** (e - 12)).toPrecision(1))}`, 'end'),
      );
    const number = (e: number) => (e < 0 ? `1/${2 ** -e}` : (2 ** e).toLocaleString('en-US')),
      wide = (e: number) => number(e).length * 6.4,
      octave = (w - L - R) / Math.log2(x1 / x0),
      // Every second power of two, or fewer if the numbers would touch.
      step = 2 * Math.ceil((wide(Math.floor(Math.log2(x1))) + 8) / octave / 2);
    for (let e = Math.ceil(Math.log2(x0) / step) * step; 2 ** e <= x1; e += step) {
      const x = X(2 ** e);
      kids.push(svg('line', { x1: x, x2: x, y1: T, y2: HEIGHT - B, class: 'grid-line' }));
      if (x + wide(e) / 2 <= w) kids.push(text(x, HEIGHT - B + 16, number(e), 'middle'));
    }
    kids.push(
      text(L + (w - L - R) / 2, HEIGHT - 6, 'Operational intensity (FLOP/byte)', 'middle'),
      svg('text', { x: 0, y: 0, 'text-anchor': 'middle', transform: `translate(12 ${T + (HEIGHT - T - B) / 2}) rotate(-90)` }, 'TFLOPS'),
    );

    const roof = (bandwidth: number, flops: number, cls: string, flat = true) => {
      const ridge = Math.min(x1, Math.max(x0, flops / bandwidth));
      kids.push(
        svg('path', {
          class: `plot-line ${cls}`,
          d: `M${X(x0)} ${Y(Math.min(flops, bandwidth * x0))}L${X(ridge)} ${Y(Math.min(flops, bandwidth * ridge))}${flat ? `L${X(x1)} ${Y(flops)}` : ''}`,
        }),
      );
    };
    // Without a published compute figure only the bandwidth slope can be compared.
    if (d.spec) roof(d.spec.bandwidth, d.spec.flops ?? d.flops, 'limit', !!d.spec.flops);
    roof(d.bandwidth, d.flops, 'roof');

    const tip = (title: string, i: number, f: number) => (e: PointerEvent) =>
      tooltip(
        e,
        h('strong', {}, title),
        h('div', {}, h('b', {}, tera(f)), ` at ${near(i)} FLOP/byte`),
        h('div', { class: 'muted' }, `${Math.round((f / attainable(d, i)) * 100)}% of the roofline`),
      );
    const dot = (title: string, i: number, f: number, cls: string, r: number) =>
      svg(
        'g',
        { onpointermove: tip(title, i, f), onpointerleave: () => tooltip(null) },
        svg('circle', { cx: X(i), cy: Y(f), r: 13, class: 'hit' }),
        svg('circle', { cx: X(i), cy: Y(f), r, class: `plot-dot ${cls}` }),
      );
    for (const [k, [i, f]] of (d.sweep ?? []).entries())
      kids.push(dot(`Matmul, batch ${(2 ** k).toLocaleString('en-US')}`, i, f, 's1', 4.5));
    for (const m of marks.filter(m => m.measured))
      kids.push(
        svg('line', { x1: X(m.intensity), x2: X(m.intensity), y1: Y(attainable(d, m.intensity)), y2: Y(m.flops), class: 'roof-gap' }),
        dot(m.label, m.intensity, m.flops, 's2', 5),
      );
    const taken: [number, number][] = [];
    for (const m of marks.filter(m => !m.measured)) {
      // Labels go below the roofline, to the right, where nothing is drawn on the slope.
      const x = X(m.intensity),
        wide = m.label.length * 6.4,
        right = x + 12 + wide < w - R;
      let y = Y(m.flops) + 20;
      while (taken.some(([a, b]) => Math.abs(a - x) < wide + 20 && Math.abs(b - y) < 15)) y += 15;
      taken.push([x, y]);
      kids.push(
        dot(m.label, m.intensity, m.flops, 'bound', 5.5),
        text(right ? x + 10 : x - 10, y, m.label, right ? 'start' : 'end', 'mark-label'),
      );
    }
    const slope = Math.sqrt(x0 * Math.min(x1, d.flops / d.bandwidth)),
      angle = (Math.atan2(Y(d.bandwidth * slope * 2) - Y(d.bandwidth * slope), X(slope * 2) - X(slope)) * 180) / Math.PI;
    kids.push(
      svg(
        'text',
        {
          'text-anchor': 'middle',
          class: 'mark-label',
          transform: `translate(${X(slope)} ${Y(d.bandwidth * slope)}) rotate(${angle}) translate(0 -14)`,
        },
        `${near(d.bandwidth / 1e9)} GB/s`,
      ),
      text(w - R - 4, Y(d.flops) - 12, tera(d.flops), 'end', 'mark-label'),
    );
    this.el.replaceChildren(
      svg(
        'svg',
        {
          width: w,
          height: HEIGHT,
          role: 'img',
          'aria-label': `Roofline: ${near(d.bandwidth / 1e9)} GB/s memory bandwidth and ${tera(d.flops)} peak compute`,
        },
        ...kids,
      ),
    );
  }
}
