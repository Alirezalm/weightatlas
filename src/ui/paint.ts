/** How tensors turn into color: flat fills for a metric, or their real texture for magnitudes. */
import { median } from '../core/findings.ts';
import { bytes, num, pct, shape } from '../core/format.ts';
import { isWeights, metricPosition, type Metric } from '../core/metrics.ts';
import type { Tensor } from '../core/model.ts';
import type { Thumb } from '../core/scan.ts';
import { app } from './app.ts';
import { dtypeColor, isDark, lut, ramp, token } from './color.ts';
import { h } from './dom.ts';

export type RGB = [number, number, number];

/** Texture bins for the current lens, or null when the lens is a single number per tensor. */
export function texture(t: Tensor): { thumb: Thumb; gain: number } | null {
  if (!isWeights(t)) return null;
  if (app.metricId === 'rms') {
    const s = app.stats.get(t.name);
    return s && s.rms > 0 ? { thumb: s.thumb, gain: 1 } : null;
  }
  if (app.metricId === 'relative') {
    const d = app.compare?.diff.get(t.name);
    return d && d.rmsDelta > 0 ? { thumb: d.thumb, gain: d.relative / d.rmsDelta } : null;
  }
  return null;
}
export const textured = (): boolean => app.metricId === 'rms' || app.metricId === 'relative';

/** Log2 range of texture bins, trimmed so single extreme bins do not flatten the rest. */
export function textureRange(list: Tensor[]): [number, number] | null {
  const v: number[] = [];
  for (const t of list) {
    const x = texture(t);
    if (!x) continue;
    const step = Math.max(1, Math.floor((x.thumb.rms.length * list.length) / 40000));
    for (let i = 0; i < x.thumb.rms.length; i += step) {
      const y = x.thumb.rms[i] * x.gain;
      if (y > 0 && y < Infinity) v.push(Math.log2(y));
    }
  }
  if (!v.length) return null;
  v.sort((a, b) => a - b);
  let lo = v[Math.floor(v.length * 0.01)],
    hi = v[Math.floor((v.length - 1) * 0.995)];
  if (hi - lo < 0.4) {
    const mid = (hi + lo) / 2;
    lo = mid - 0.2;
    hi = mid + 0.2;
  }
  return [lo, hi];
}

const pictures = new WeakMap<Thumb, { key: string; canvas: HTMLCanvasElement }>();
/** The scan's 64 x 64 overview as an image. Bins that hold NaN are red. */
export function picture(t: Tensor, [lo, hi]: [number, number], turn: boolean): HTMLCanvasElement | null {
  const x = texture(t);
  if (!x) return null;
  const { thumb, gain } = x,
    key = `${isDark()}|${lo}|${hi}|${turn}`,
    hit = pictures.get(thumb);
  if (hit?.key === key) return hit.canvas;
  const c = hit?.canvas ?? document.createElement('canvas');
  c.width = turn ? thumb.rows : thumb.cols;
  c.height = turn ? thumb.cols : thumb.rows;
  const g = c.getContext('2d')!,
    img = g.createImageData(c.width, c.height),
    l = lut('seq'),
    k = 255 / (hi - lo);
  for (let r = 0; r < thumb.rows; r++)
    for (let q = 0; q < thumb.cols; q++) {
      const v = thumb.rms[r * thumb.cols + q],
        at = (turn ? q * thumb.rows + r : r * thumb.cols + q) * 4;
      if (Number.isNaN(v)) {
        img.data.set([237, 38, 191, 255], at);
        continue;
      }
      const i = v > 0 ? Math.min(255, Math.max(0, Math.round((Math.log2(v * gain) - lo) * k))) * 4 : 0;
      img.data[at] = l[i];
      img.data[at + 1] = l[i + 1];
      img.data[at + 2] = l[i + 2];
      img.data[at + 3] = 255;
    }
  g.putImageData(img, 0, 0);
  pictures.set(thumb, { key, canvas: c });
  return c;
}

/** Middle and spread of one row, for coloring each cell against its own row. */
export interface RowScale {
  mid: number;
  spread: number;
}
export function rowScales(rows: Tensor[][], m: Metric): RowScale[] {
  const good = (x: number) => Number.isFinite(x) && (!m.log || x > 0);
  const f = (x: number) => (m.log ? Math.log2(x) : x);
  const mids = rows.map(r => {
    const v = r
      .map(t => app.value(t))
      .filter(good)
      .map(f);
    return v.length ? median(v) : NaN;
  });
  const off = rows
    .flatMap((r, i) =>
      r
        .map(t => app.value(t))
        .filter(good)
        .map(x => Math.abs(f(x) - mids[i])),
    )
    .sort((a, b) => a - b);
  // One spread for all rows, so equal colors mean equal deviations.
  // The floor keeps differences too small to matter from being painted as drama.
  const spread = Math.max(
    off[Math.floor(off.length * 0.97)] ?? 0,
    m.log ? 0.15 : m.id === 'q4' || m.id === 'q8' || m.id === 'sqnr' ? 1 : 0.01,
  );
  return mids.map(mid => ({ mid, spread }));
}
/** Signed distance from the row's middle, in units of the metric's scale. */
export function rowOffset(t: Tensor, s: RowScale, m: Metric): number {
  const x = app.value(t);
  if (Number.isNaN(x) || (m.log && !(x > 0))) return NaN;
  return m.log ? Math.log2(x) - s.mid : Math.min(x, 1e9) - s.mid;
}
export function flatColor(t: Tensor, s?: RowScale): RGB | null {
  const m = app.metric;
  if (!m) return dtypeColor(t.dtype);
  if (!s) {
    const p = metricPosition(m, app.metricRange(), app.value(t));
    return Number.isNaN(p) ? null : ramp('seq', p);
  }
  const o = rowOffset(t, s, m);
  if (Number.isNaN(o)) return null;
  return ramp('div', ((m.invert ? -o : o) / s.spread + 1) / 2);
}

/** Share of the whole model, and how much of a read is cache. */
export function costShare(t: Tensor, m: Metric): string {
  const total = app.model!.tensors.reduce((a, x) => a + (app.value(x, m) || 0), 0),
    c = typeof app.costs === 'string' ? undefined : app.costs.get(t.name);
  return `${pct(Number((app.value(t, m) / total).toPrecision(2)))} of the model${m.id === 'read' && c?.readCache ? `. Weights ${bytes(c.read - c.readCache)}, KV cache ${bytes(c.readCache)}` : ''}`;
}

export function tensorTip(t: Tensor, extra?: string): Node[] {
  const m = app.metric,
    v = app.value(t);
  return [
    h('strong', {}, t.name),
    h('div', { class: 'muted' }, `${t.dtype} · ${shape(t.shape)} · ${bytes(t.bytes)}`),
    ...(m
      ? [
          h(
            'div',
            { class: 'tip-value' },
            `${m.label} `,
            h(
              'b',
              {},
              Number.isNaN(v) ? (!m.cost && (app.progress || !app.scanned) ? 'scanning' : m.cost ? 'none' : 'not applicable') : m.format(v),
            ),
          ),
        ]
      : []),
    ...(m?.cost && !Number.isNaN(v) ? [h('div', { class: 'muted' }, costShare(t, m))] : []),
    ...(extra ? [h('div', {}, extra)] : []),
    h('div', { class: 'muted hint' }, 'Click for details, double-click for the heatmap'),
  ];
}
export const offsetText = (o: number, m: Metric): string =>
  m.log ? `${num(2 ** o)}× the median of its row` : `${o >= 0 ? '+' : '−'}${m.format(Math.abs(o))} against the median of its row`;

/** Severity marks differ in shape as well as color. */
export function severityMark(ctx: CanvasRenderingContext2D, sev: string, cx: number, cy: number, s: number): void {
  ctx.beginPath();
  if (sev === 'critical') {
    ctx.moveTo(cx, cy - s);
    ctx.lineTo(cx + s, cy);
    ctx.lineTo(cx, cy + s);
    ctx.lineTo(cx - s, cy);
  } else {
    ctx.moveTo(cx, cy - s);
    ctx.lineTo(cx + s, cy + s * 0.8);
    ctx.lineTo(cx - s, cy + s * 0.8);
  }
  ctx.closePath();
  ctx.lineWidth = 3;
  ctx.strokeStyle = token('--page');
  ctx.stroke();
  ctx.fillStyle = token(`--${sev}`);
  ctx.fill();
}
