/** Small SVG charts with hover readouts. */
import { count, num, pct } from '../core/format.ts';
import type { Metric } from '../core/metrics.ts';
import { HIST_BINS, type Stats } from '../core/scan.ts';
import type { Spectrum } from '../core/spectrum.ts';
import { h, svg, tooltip } from './dom.ts';

const W = 300;
const text = (x: number, y: number, s: string, anchor = 'start') => svg('text', { x, y, 'text-anchor': anchor }, s);

function bars(items: { x: number; w: number; v: number; tip: string }[], height: number, log: boolean): SVGElement[] {
  const f = (v: number) => (log ? Math.log10(1 + v) : v),
    max = Math.max(...items.map(i => f(i.v)), 1e-9);
  return items.map(i => {
    const ht = i.v ? Math.max(1, (f(i.v) / max) * height) : 0;
    return svg(
      'g',
      { class: 'bar', onpointermove: (e: PointerEvent) => tooltip(e, i.tip), onpointerleave: () => tooltip(null) },
      svg('rect', { x: i.x, y: 0, width: i.w, height, class: 'hit' }),
      svg('rect', { x: i.x, y: height - ht, width: Math.max(0.6, i.w - (i.w > 4 ? 1 : 0)), height: ht, class: 'mark' }),
    );
  });
}

export function histogram(st: Stats, log: boolean): Element {
  const { hist, min, max } = st,
    bw = (2 * hist.range) / HIST_BINS,
    first = Math.max(0, Math.floor((min + hist.range) / bw)),
    last = Math.min(HIST_BINS - 1, Math.floor((max + hist.range) / bw));
  const step = Math.max(1, Math.ceil((last - first + 1) / 100)),
    n = Math.ceil((last - first + 1) / step),
    H = 116;
  const v = Array.from({ length: n }, (_, i) => {
    let x = 0;
    for (let k = first + i * step; k <= Math.min(last, first + (i + 1) * step - 1); k++) x += hist.bins[k];
    return x;
  });
  const x0 = first * bw - hist.range,
    w = step * bw,
    x1 = x0 + n * w,
    zero = (-x0 / (x1 - x0)) * W,
    total = v.reduce((a, b) => a + b, 0);
  // The same number of values drawn from a bell curve: whatever rises above it in the tails is unusual.
  const normal =
    st.std > 0 && st.std > w / 3
      ? v.map((_, i) => ((total * w) / (st.std * Math.sqrt(2 * Math.PI))) * Math.exp(-0.5 * ((x0 + (i + 0.5) * w - st.mean) / st.std) ** 2))
      : [];
  const f = (y: number) => (log ? Math.log10(1 + y) : y),
    top = Math.max(...v.map(f), ...normal.map(f), 1e-9),
    Y = (y: number) => H - (f(y) / top) * (H - 4);
  const cursor = svg('line', { class: 'cross', y1: 0, y2: H, visibility: 'hidden' });
  const step2 = v
    .map((y, i) => `L${((i * W) / n).toFixed(1)} ${Y(y).toFixed(1)}L${(((i + 1) * W) / n).toFixed(1)} ${Y(y).toFixed(1)}`)
    .join('');
  return svg(
    'svg',
    {
      viewBox: `0 0 ${W} ${H + 18}`,
      class: 'chart',
      role: 'img',
      'aria-label': `Histogram from ${num(min)} to ${num(max)}`,
      onpointermove: (e: PointerEvent) => {
        const b = (e.currentTarget as Element).getBoundingClientRect(),
          i = Math.min(n - 1, Math.max(0, Math.floor(((e.clientX - b.left) / b.width) * n))),
          a = x0 + i * w;
        tooltip(
          e,
          h('div', { class: 'muted' }, `${num(a)} to ${num(a + w)}`),
          h('div', {}, h('b', {}, v[i].toLocaleString('en-US')), ' values'),
          normal.length ? h('div', { class: 'muted' }, `Gaussian: ${count(Math.round(normal[i]))}`) : '',
        );
        for (const k of ['x1', 'x2']) cursor.setAttribute(k, String(((i + 0.5) * W) / n));
        cursor.setAttribute('visibility', 'visible');
      },
      onpointerleave: () => {
        tooltip(null);
        cursor.setAttribute('visibility', 'hidden');
      },
    },
    svg('rect', { x: 0, y: 0, width: W, height: H, class: 'hit' }),
    svg('path', { d: `M0 ${H}${step2}L${W} ${H}Z`, class: 'area' }),
    normal.length
      ? svg('path', {
          d: `M${normal
            .map((y, i) => ({ y, i }))
            .filter(p => f(p.y) > top * 0.01)
            .map(p => `${(((p.i + 0.5) * W) / n).toFixed(1)} ${Y(p.y).toFixed(1)}`)
            .join('L')}`,
          class: 'normal',
        })
      : null,
    svg('line', { x1: 0, x2: W, y1: H, y2: H, class: 'axis' }),
    cursor,
    text(0, H + 14, num(x0)),
    text(W, H + 14, num(x1), 'end'),
    zero > 45 && zero < W - 45 ? text(zero, H + 14, '0', 'middle') : null,
  );
}

/** One metric as a strip of ticks, one per tensor, with this tensor picked out. */
export function standing(m: Metric, all: number[], mine: number): HTMLElement | null {
  const ok = (x: number) => Number.isFinite(x) && (!m.log || x > 0),
    v = all.filter(ok);
  if (!ok(mine) || v.length < 5) return null;
  const f = (x: number) => (m.log ? Math.log(x) : x),
    lo = Math.min(...v.map(f)),
    hi = Math.max(...v.map(f)),
    X = (x: number) => 5 + (hi > lo ? (f(x) - lo) / (hi - lo) : 0.5) * (W - 10);
  const below = v.filter(x => x < mine).length,
    above = v.filter(x => x > mine).length,
    near = Math.min(below, above);
  const place =
    near === 0
      ? above === 0
        ? 'highest'
        : 'lowest'
      : above < below
        ? `higher than ${pct(Number((below / v.length).toFixed(2)))}`
        : `lower than ${pct(Number((above / v.length).toFixed(2)))}`;
  return h(
    'div',
    { class: 'standing' },
    h(
      'div',
      {},
      h('span', {}, m.label.replace(/ \(.*/, '')),
      h('span', { class: 'muted' }, place),
      h('b', { class: 'num' }, m.format(mine)),
    ),
    svg(
      'svg',
      { viewBox: `0 0 ${W} 16`, 'aria-hidden': 'true' },
      svg('path', { d: v.map(x => `M${X(x).toFixed(1)} 4V12`).join(''), class: 'ticks' }),
      svg('path', { d: `M${X(mine).toFixed(1)} 0V16`, class: 'me' }),
    ),
  );
}

const pow2 = (e: number) => `2${String(e).replace(/./g, c => (c === '-' ? '⁻' : '⁰¹²³⁴⁵⁶⁷⁸⁹'[Number(c)]))}`;

/** What fraction of non-zero values a format cannot hold: too small (rounds to zero) or too large. */
const FORMATS: [name: string, minExp: number, maxExp: number][] = [
  ['F16', -25, 15],
  ['FP8 E4M3', -11, 8],
  ['FP8 E5M2', -18, 15],
];

/** Where the values sit on the exponent axis, with the span each format can represent drawn underneath. */
export function exponents(s: Stats): Element {
  const total = s.exponents.reduce((a, b) => a + b, 0);
  if (!total) return h('p', { class: 'muted' }, 'All values are zero.');
  const hi = Math.max(255 - [...s.exponents].reverse().findIndex(x => x > 0), 127 + 16),
    lo = 127 - 28;
  const n = hi - lo + 1,
    H = 64,
    G = 17,
    X = (e: number) => Math.min(W, Math.max(0, ((e + 127 - lo) * W) / n));
  const items = Array.from({ length: n }, (_, i) => {
    let v = s.exponents[lo + i];
    if (!i) for (let k = 0; k < lo; k++) v += s.exponents[k]; // everything smaller is collected in the first bar
    return {
      x: (i * W) / n,
      w: W / n,
      v,
      tip: `|x| ${i ? `from ${pow2(lo + i - 127)}` : 'below'} ${i ? 'to ' : ''}${pow2(lo + i - 126)}: ${pct(v / total)}`,
    };
  });
  const spans = FORMATS.map(([name, a, b], row) => {
    let small = 0,
      big = 0;
    s.exponents.forEach((v, e) => {
      if (e - 127 < a) small += v;
      else if (e - 127 > b) big += v;
    });
    const y = H + 24 + row * G,
      note =
        small + big === 0
          ? 'no loss of range'
          : [small && `${pct(small / total)} underflow`, big && `${pct(big / total)} overflow`].filter(Boolean).join(', ');
    return svg(
      'g',
      {},
      svg('rect', { x: X(a), y, width: X(b + 1) - X(a), height: 13, rx: 3, class: 'span' }),
      text(X(a) + 6, y + 10, `${name}: ${note}`),
    );
  });
  return svg(
    'svg',
    {
      viewBox: `0 0 ${W} ${H + 24 + FORMATS.length * G}`,
      class: 'chart',
      role: 'img',
      'aria-label': 'Size of the values against the range of low-precision formats',
    },
    ...bars(items, H, false),
    svg('line', { x1: 0, x2: W, y1: H, y2: H, class: 'axis' }),
    text(0, H + 14, pow2(lo - 127)),
    text(X(0), H + 14, '1', 'middle'),
    text(W, H + 14, pow2(hi - 126), 'end'),
    ...spans,
  );
}

export interface Point {
  x: number;
  y: number;
  tip: string;
  mark?: boolean;
  onclick?: () => void;
}

export function lineChart(
  pts: Point[],
  o: {
    log?: boolean;
    format: (v: number) => string;
    xLabel: (x: number) => string;
    rule?: { y: number; label: string };
    dots?: boolean;
    label: string;
  },
): Element {
  const H = 96,
    ok = pts.filter(p => Number.isFinite(p.y) && (!o.log || p.y > 0));
  if (ok.length < 2) return h('p', { class: 'muted' }, 'Not enough values to draw.');
  const f = (v: number) => (o.log ? Math.log10(v) : v),
    ys = ok.map(p => f(p.y));
  if (o.rule && o.rule.y > 0) ys.push(f(o.rule.y));
  let lo = Math.min(...ys),
    hi = Math.max(...ys);
  const range = hi - lo < 1e-12 ? o.format(ok[0].y) : `${o.format(o.log ? 10 ** lo : lo)} to ${o.format(o.log ? 10 ** hi : hi)}`;
  if (hi - lo < 1e-12) {
    lo -= 0.5;
    hi += 0.5;
  }
  const x0 = ok[0].x,
    x1 = ok.at(-1)!.x,
    X = (x: number) => 4 + ((x - x0) / (x1 - x0)) * (W - 8),
    Y = (v: number) => 8 + ((hi - f(v)) / (hi - lo)) * (H - 14);
  const cursor = svg('circle', { r: 4, class: 'dot cursor', visibility: 'hidden' });
  const near = (e: MouseEvent) => {
    const b = (e.currentTarget as Element).getBoundingClientRect(),
      x = ((e.clientX - b.left) / b.width) * W;
    return ok.reduce((a, p) => (Math.abs(X(p.x) - x) < Math.abs(X(a.x) - x) ? p : a));
  };
  return svg(
    'svg',
    {
      viewBox: `0 0 ${W} ${H + 18}`,
      class: 'chart',
      role: 'img',
      'aria-label': o.label,
      onpointermove: (e: PointerEvent) => {
        const p = near(e);
        tooltip(e, p.tip);
        cursor.setAttribute('cx', String(X(p.x)));
        cursor.setAttribute('cy', String(Y(p.y)));
        cursor.setAttribute('visibility', 'visible');
      },
      onpointerleave: () => {
        tooltip(null);
        cursor.setAttribute('visibility', 'hidden');
      },
      onclick: (e: MouseEvent) => near(e).onclick?.(),
      style: ok[0].onclick ? 'cursor:pointer' : undefined,
    },
    svg('rect', { x: 0, y: 0, width: W, height: H, class: 'hit' }),
    svg('line', { x1: 0, x2: W, y1: H, y2: H, class: 'axis' }),
    o.rule && o.rule.y > 0
      ? [svg('line', { x1: 0, x2: W, y1: Y(o.rule.y), y2: Y(o.rule.y), class: 'rule' }), text(W, Y(o.rule.y) - 4, o.rule.label, 'end')]
      : [],
    svg('path', { d: ok.map((p, i) => `${i ? 'L' : 'M'}${X(p.x).toFixed(1)} ${Y(p.y).toFixed(1)}`).join(''), class: 'line' }),
    ...ok.filter(p => p.mark).map(p => svg('circle', { cx: X(p.x), cy: Y(p.y), r: 4.5, class: 'dot' })),
    cursor,
    text(0, H + 14, o.xLabel(x0)),
    text(W, H + 14, o.xLabel(x1), 'end'),
    text(W / 2, H + 14, range, 'middle'),
  );
}

export function spectrumChart(s: Spectrum): Element {
  const floor = s.values[0] * 1e-5,
    step = Math.max(1, Math.floor(s.values.length / 300));
  const pts: Point[] = [];
  s.values.forEach((v, i) => {
    if ((i < 20 || i % step === 0) && v > floor) pts.push({ x: i + 1, y: v, tip: `Singular value ${count(i + 1)}: ${num(v)}` });
  });
  return lineChart(pts, {
    log: true,
    format: num,
    xLabel: x => `#${x}`,
    rule: { y: s.noiseEdge, label: 'Marchenko–Pastur edge' },
    label: 'Singular values, largest first',
  });
}
