/**
 * The atlas: the model drawn as data flows through it. Depth runs left to right, one band per role,
 * and every matrix is turned so the hidden dimension is vertical. A feature that is strong
 * everywhere therefore shows as a line through the whole picture.
 */
import { shape } from '../core/format.ts';
import { sizeOf, type Tensor } from '../core/model.ts';
import { transposed, type Component, type Row } from '../core/structure.ts';
import { app } from './app.ts';
import { Camera } from './camera.ts';
import { componentColor, css, face, inkOn, ramp, token } from './color.ts';
import { canvasSize, clip, h, icon, tooltip } from './dom.ts';
import {
  flatColor,
  offsetText,
  picture,
  rowOffset,
  rowScales,
  severityMark,
  tensorTip,
  textured,
  textureRange,
  type RGB,
  type RowScale,
} from './paint.ts';

interface Cell {
  list: Tensor[];
  x: number;
  y: number;
  w: number;
  h: number;
  band: number;
  layer: number;
}
interface Band {
  row: Row | null;
  label: string;
  component: Component;
  x: number;
  y: number;
  h: number;
  range: [number, number] | null;
  scale?: RowScale;
}
interface Rect {
  x: number;
  y: number;
  w: number;
  h: number;
}

const NEUTRAL: Record<string, RGB> = { '#182025': [24, 32, 37], '#dde3e4': [221, 227, 228] };
const HEAD = 30,
  GUTTER = 148,
  PAD = 14,
  SIDE_MAX = 10;

export const shortRole = (r: string): string =>
  r
    .replace(/\.(weight|qweight|weight_packed)$/, '')
    .replace(/^attention\.output\./, 'attn.output.')
    .replace(/^(self_attn|self_attention|attention\.self|attention|attn|mlp|feed_forward)\./, '');

export class AtlasView {
  readonly canvas = h('canvas', {
    tabindex: '0',
    role: 'img',
    'aria-label': 'Weights of every layer, one band per role. The Tensors tab holds the same data as text.',
  });
  readonly el: HTMLElement;
  private cam: Camera;
  private cells: Cell[] = [];
  private bands: Band[] = [];
  private titles: { text: string; x: number; y: number; layers: number; cw: number }[] = [];
  private captions: { text: string; x: number; y: number; w: number }[] = [];
  private key = '';
  private hover: { cell: Cell; t: Tensor } | null = null;
  onhover: (t: Tensor | null) => void = () => {};

  constructor() {
    const btn = (name: string, label: string, fn: () => void) =>
      h('button', { class: 'icon-btn', title: label, 'aria-label': label, onclick: fn }, icon(name));
    this.cam = new Camera(this.canvas, {
      draw: () => this.draw(),
      hover: (x, y, e) => {
        const hit = e ? this.at(x, y) : null;
        if (hit?.t !== this.hover?.t) {
          this.hover = hit;
          this.draw();
          this.onhover(hit?.t ?? null);
        }
        tooltip(hit ? e : null, ...(hit ? tensorTip(hit.t, this.against(hit)) : []));
      },
      click: (x, y) => app.set({ selected: this.at(x, y)?.t ?? null }),
      open: (x, y) => {
        const t = this.at(x, y)?.t;
        if (t) app.set({ open: t, selected: t });
      },
      enter: (x, y) => {
        const hit = this.at(x, y);
        if (!hit) return false;
        const r = this.tile(hit.cell, hit.cell.list.indexOf(hit.t));
        if (Math.min((r.w * this.cam.k) / this.cam.w, (r.h * this.cam.k) / this.cam.h) < 0.6) return false;
        this.cam.show(r, false, 0.2);
        app.set({ open: hit.t, selected: hit.t });
        return true;
      },
    });
    this.el = h(
      'div',
      { class: 'stage' },
      this.canvas,
      h(
        'div',
        { class: 'zoom-ctl' },
        btn('plus', 'Zoom in (+)', () => this.cam.by(1.8)),
        btn('minus', 'Zoom out (−)', () => this.cam.by(1 / 1.8)),
        btn('fit', 'Fit (0)', () => this.cam.fit()),
      ),
    );
    this.canvas.addEventListener('keydown', e => {
      if (e.key === 'Enter' && app.selected) app.set({ open: app.selected });
    });
    new ResizeObserver(() => this.render()).observe(this.el);
  }

  private against(hit: { cell: Cell; t: Tensor }): string | undefined {
    const m = app.metric,
      s = this.bands[hit.cell.band].scale;
    if (!m || !s) return;
    const o = rowOffset(hit.t, s, m);
    return Number.isNaN(o) ? undefined : offsetText(o, m);
  }

  show(t: Tensor): void {
    this.layout();
    const c = this.cells.find(x => x.list.includes(t));
    if (c) this.cam.show(this.tile(c, c.list.indexOf(t)), true, 0.3);
  }

  // ---- layout, in the size of the view at zoom 1 ----

  private layout(): boolean {
    const m = app.model,
      w = this.el.clientWidth,
      ht = this.el.clientHeight;
    if (!m || !w || !ht) return false;
    const id = `${m.entry.id}|${m.fingerprint}`,
      key = `${id}|${w}|${ht}`;
    if (key === this.key) return true;
    if (!this.key.startsWith(id)) this.cam.reset();
    this.key = key;
    this.cam.resize(w, ht);
    this.cells = [];
    this.bands = [];
    this.titles = [];
    this.captions = [];
    this.hover = null;
    const s = app.structure;
    if (!s.stacks.length) return true;

    const n = Math.max(...s.stacks.map(x => x.layers));
    const side = Math.min(112, Math.max(56, w * 0.085)),
      left = s.before.length ? side + 10 : 0,
      right = s.after.length ? side + 18 : 0;
    const cw = Math.min(110, (w - PAD * 2 - left - right - GUTTER) / n);
    const x0 = PAD + left + GUTTER,
      y0 = HEAD,
      bottom = ht - PAD;

    // Vectors get a thin band. Matrices share the rest by the square root of their size.
    const rows = s.stacks.flatMap(x => x.rows),
      thin = (r: Row) => (r.flat ? 13 : 0);
    const gaps =
      s.stacks.length * 26 - 26 + s.stacks.reduce((a, x) => a + x.rows.reduce((g, _, i) => g + (i ? gapBefore(x.rows, i) : 0), 0), 0);
    const weight = (r: Row) => (r.flat ? 0 : Math.sqrt(r.size / r.cells.filter(Boolean).length));
    const flex = rows.reduce((a, r) => a + weight(r), 0),
      room = bottom - y0 - gaps - rows.reduce((a, r) => a + thin(r), 0);
    const share = Math.max(0, room) / (flex || 1);
    // Bands that would be too thin take their minimum first; the others share what is left.
    const minimum = Math.min(22, Math.max(4, room / rows.length));
    const small = rows.filter(r => !r.flat && weight(r) * share < minimum),
      rest = flex - small.reduce((a, r) => a + weight(r), 0);
    const per = Math.max(0, room - small.length * minimum) / (rest || 1);
    const squeeze = Math.min(
      1,
      (bottom - y0) / Math.max(1, gaps + rows.reduce((a, r) => a + (r.flat ? thin(r) : small.includes(r) ? minimum : weight(r) * per), 0)),
    );

    let y = y0;
    s.stacks.forEach((stack, si) => {
      if (si) y += 26 * squeeze;
      this.titles.push({ text: stack.name, x: x0, y, layers: stack.layers, cw });
      stack.rows.forEach((row, i) => {
        if (i) y += gapBefore(stack.rows, i) * squeeze;
        const rh = (row.flat ? thin(row) : small.includes(row) ? minimum : weight(row) * per) * squeeze;
        this.bands.push({ row, label: shortRole(row.role), component: row.component, x: x0, y, h: rh, range: null });
        row.cells.forEach((list, layer) => {
          if (list)
            this.cells.push({
              list,
              x: x0 + layer * cw,
              y,
              w: cw - (cw > 12 ? 1.5 : cw > 5 ? 0.6 : 0),
              h: rh,
              band: this.bands.length - 1,
              layer,
            });
        });
        y += rh;
      });
    });
    const column = (list: Tensor[], x: number) => {
      const shown = list.slice(0, SIDE_MAX),
        cap = 15,
        wide = (t: Tensor) => (t.rows > 1 && t.cols > 1 ? Math.sqrt(sizeOf(t)) : 0);
      const total = shown.reduce((a, t) => a + wide(t), 0),
        free = bottom - y0 - shown.length * (cap + 5) - shown.filter(t => !wide(t)).length * 13;
      let at = y0;
      for (const t of shown) {
        const hh = wide(t) ? Math.max(8, (free * wide(t)) / total) : 13;
        this.captions.push({ text: sideName(t), x, y: at, w: side });
        this.bands.push({ row: null, label: '', component: 'embedding', x, y: at + cap, h: hh, range: null });
        this.cells.push({ list: [t], x, y: at + cap, w: side, h: hh, band: this.bands.length - 1, layer: -1 });
        at += cap + hh + 5;
      }
    };
    column(s.before, PAD);
    column(s.after, x0 + n * cw + 16);
    return true;
  }

  render(): void {
    if (this.layout()) {
      this.scales();
      this.draw();
    }
  }

  /** Deviation at the ends of the diverging scale; NaN when rows are not being compared. */
  spread = NaN;

  private scales(): void {
    const lists: Tensor[][] = this.bands.map(() => []);
    for (const c of this.cells) lists[c.band].push(...c.list);
    const m = app.metric,
      row = app.byRow;
    const all = textured() && !row ? textureRange(lists.flat().filter(t => t.rows > 1)) : null;
    const scales = m && row && !textured() ? rowScales(lists, m) : null;
    this.spread = scales?.find(s => !Number.isNaN(s.mid))?.spread ?? NaN;
    this.bands.forEach((b, i) => {
      b.range = textured() ? (all ?? textureRange(lists[i])) : null;
      b.scale =
        scales && lists[i].length > 1 ? scales[i] : textured() && m && lists[i].length > 1 ? rowScales([lists[i]], m)[0] : undefined;
    });
  }

  // ---- hit testing ----

  /** Several tensors in one cell, such as experts, are laid out as a small grid. */
  private tile(c: Cell, i: number): Rect {
    const n = c.list.length;
    if (n === 1) return c;
    const cols = Math.min(n, Math.max(1, Math.round(Math.sqrt((n * c.w) / c.h)))),
      rows = Math.ceil(n / cols),
      w = c.w / cols,
      ht = c.h / rows;
    return { x: c.x + (i % cols) * w, y: c.y + Math.floor(i / cols) * ht, w, h: ht };
  }
  private at(x: number, y: number): { cell: Cell; t: Tensor } | null {
    const { k, tx, ty } = this.cam,
      wx = (x - tx) / k,
      wy = (y - ty) / k;
    if (y < HEAD - 6) return null;
    const cell = this.cells.find(c => wx >= c.x && wx < c.x + c.w + 1 && wy >= c.y && wy < c.y + c.h + 1);
    if (!cell) return null;
    const i = cell.list.findIndex((_, j) => {
      const r = this.tile(cell, j);
      return wx < r.x + r.w && wy < r.y + r.h;
    });
    return { cell, t: cell.list[Math.max(0, i)] };
  }

  // ---- drawing ----

  private draw(): void {
    const { k, tx, ty, w, h: ht } = this.cam;
    if (!w || !app.model) return;
    const ctx = canvasSize(this.canvas, w, ht),
      page = token('--page'),
      ink = token('--ink'),
      muted = token('--ink-2'),
      empty = token('--tile-empty');
    ctx.imageSmoothingQuality = 'high';
    ctx.textBaseline = 'middle';
    if (!this.cells.length) {
      ctx.fillStyle = muted;
      ctx.font = face(14);
      ctx.textAlign = 'center';
      ctx.fillText('This model has no repeated blocks. The Treemap shows all tensors.', w / 2, ht / 2);
      ctx.textAlign = 'left';
      return;
    }
    const hidden = app.structure.hidden,
      outlines: { r: Rect; sel: boolean }[] = [],
      marks: [string, number, number, number][] = [];
    const onScreen = (r: Rect): Rect => ({ x: r.x * k + tx, y: r.y * k + ty, w: r.w * k, h: r.h * k });

    for (const c of this.cells) {
      const s = onScreen(c),
        b = this.bands[c.band];
      if (s.x > w || s.y > ht || s.x + s.w < 0 || s.y + s.h < HEAD - 8) continue;
      c.list.forEach((t, i) => {
        const r = c.list.length === 1 ? s : onScreen(this.tile(c, i));
        ctx.globalAlpha = app.filter && !app.matches(t) ? 0.12 : 1;
        const flat = this.paint(ctx, t, r, b, empty, hidden, c.list.length > 1);
        ctx.globalAlpha = 1;
        const sev = app.severity.get(t.name);
        if (sev && (c.list.length === 1 || r.w > 14))
          marks.push([sev, r.x + r.w / 2, r.y + Math.min(9, r.h / 2), Math.min(5.5, Math.max(3, r.w / 3))]);
        if (t === app.selected || t === this.hover?.t) outlines.push({ r, sel: t === app.selected });
        this.caption(ctx, t, r, flat);
      });
    }
    // Say why a band is empty instead of leaving a hole.
    for (const b of this.bands) {
      if (!b.row) continue;
      const have = b.row.cells.map((c, i) => (c ? i : -1)).filter(i => i >= 0),
        cw = this.titles.find(q => q.x === b.x)!.cw,
        y = b.y * k + ty,
        bh = b.h * k;
      if (bh < 18 || y + bh < HEAD || y > ht) continue;
      const say = (text: string, from: number, to: number) => {
        const a = Math.max(0, (b.x + from * cw) * k + tx),
          z = Math.min(w, (b.x + to * cw) * k + tx);
        ctx.font = face(12);
        ctx.fillStyle = muted;
        ctx.textAlign = 'center';
        if (ctx.measureText(text).width < z - a - 8) ctx.fillText(text, (a + z) / 2, y + bh / 2);
        ctx.textAlign = 'left';
      };
      if (b.row.cells.every(c => !c || c.every(t => t.kind === 'opaque')) && app.metric && app.metric.id !== 'params' && !app.metric.cost)
        say(`${b.row.cells[have[0]][0].dtype}, cannot be decoded yet`, have[0], have.at(-1)! + 1);
      if (have[0] > 2 && !b.row.flat) say('not in these files', 0, have[0]);
    }
    for (const { r, sel } of outlines.sort((a, b) => Number(a.sel) - Number(b.sel))) {
      ctx.lineWidth = sel ? 5 : 3.5;
      ctx.strokeStyle = page;
      ctx.strokeRect(r.x, r.y, r.w, r.h);
      ctx.lineWidth = sel ? 2 : 1.25;
      ctx.strokeStyle = ink;
      ctx.strokeRect(r.x, r.y, r.w, r.h);
    }
    for (const [sev, x, y, s] of marks) severityMark(ctx, sev, x, y, s);

    // Role names sit in the gutter, and stick to the left edge once the gutter has scrolled away.
    let free = -Infinity;
    this.bands.forEach((b, i) => {
      if (!b.row) return;
      const y = b.y * k + ty,
        bh = b.h * k,
        gx = b.x * k + tx - 12,
        stuck = gx < 118,
        mid = Math.min(Math.max(y + bh / 2, Math.min(HEAD + 10, y + bh - 8)), ht - 10);
      if (y + bh < HEAD || y > ht) return;
      const on = this.hover?.cell.band === i || (app.selected !== null && b.row.cells.some(c => c?.includes(app.selected!)));
      if (mid - free < 10.5 && !on) return;
      free = mid;
      ctx.font = face(12, on ? 650 : b.row.flat ? 400 : 500);
      const text = clip(ctx, b.label, 122, 'start'),
        tw = ctx.measureText(text).width,
        x = stuck ? 12 : gx - tw - 9;
      if (stuck) {
        ctx.fillStyle = page;
        ctx.globalAlpha = 0.88;
        ctx.beginPath();
        ctx.roundRect(x - 6, mid - 10, tw + 22, 20, 5);
        ctx.fill();
        ctx.globalAlpha = 1;
      }
      ctx.fillStyle = on ? ink : b.row.flat ? muted : token('--ink-soft');
      ctx.fillText(text, x, mid);
      ctx.fillStyle = componentColor(b.component);
      const bar = stuck ? 12 : Math.max(3, Math.min(bh, ht) - 1);
      ctx.fillRect(x + tw + 6, stuck ? mid - bar / 2 : y + 0.5, 3, bar);
    });

    // Header: layer numbers, always visible.
    const grad = ctx.createLinearGradient(0, HEAD - 8, 0, HEAD);
    grad.addColorStop(0, page);
    grad.addColorStop(1, `${page}00`);
    ctx.fillStyle = page;
    ctx.fillRect(0, 0, w, HEAD - 8);
    if (k > 1) {
      ctx.fillStyle = grad;
      ctx.fillRect(0, HEAD - 8, w, 8);
    }
    ctx.textAlign = 'center';
    this.titles.forEach((t, i) => {
      const y = i || t.y * k + ty > HEAD + 1 ? Math.max(t.y * k + ty - 11, 11) : 11,
        cw = t.cw * k,
        every = [1, 2, 5, 10, 20, 50].find(e => e * cw > 24) ?? 100;
      for (let l = 0; l < t.layers; l++) {
        const on = this.hover?.cell.layer === l || (app.selected?.layer === l && app.selected.stack === t.text),
          x = (t.x + l * t.cw) * k + tx + cw / 2;
        if ((l % every && !on) || x < -20 || x > w + 20) continue;
        ctx.font = face(11, on ? 700 : 400);
        ctx.fillStyle = on ? ink : muted;
        ctx.fillText(String(l), Math.max(Math.min(x, w - 14), 14), y);
      }
      ctx.textAlign = 'right';
      ctx.font = face(11);
      ctx.fillStyle = muted;
      const gx = t.x * k + tx - 12;
      if (gx > 60) ctx.fillText(clip(ctx, this.titles.length > 1 ? `${t.text}, layer` : 'layer', GUTTER - 20), gx, y);
      ctx.textAlign = 'center';
    });
    ctx.textAlign = 'left';
    ctx.font = face(11.5, 500);
    ctx.fillStyle = token('--ink-soft');
    for (const c of this.captions) {
      const x = c.x * k + tx,
        y = c.y * k + ty + 7.5 * Math.min(k, 1.2);
      if (x + c.w * k < 0 || x > w) continue;
      ctx.fillText(clip(ctx, c.text, c.w * k, 'start'), Math.max(x, 6), Math.max(y, 11));
    }
  }

  /** Returns the fill when it is one color, so text on top can pick its ink. */
  private paint(ctx: CanvasRenderingContext2D, t: Tensor, r: Rect, b: Band, empty: string, hidden: number, many: boolean): RGB | null {
    if (textured() && b.range) {
      const p = r.w * r.h > 60 || !many ? picture(t, b.range, transposed(t, hidden)) : null;
      if (p) {
        ctx.imageSmoothingEnabled = r.w < p.width || r.h < p.height;
        ctx.drawImage(p, r.x, r.y, Math.max(r.w, 0.7), Math.max(r.h, 0.7));
        return null;
      }
      const v = app.value(t);
      if (many && v > 0) {
        const c = ramp('seq', (Math.log2(v) - b.range[0]) / (b.range[1] - b.range[0]));
        ctx.fillStyle = css(c);
        ctx.fillRect(r.x, r.y, r.w - (r.w > 4 ? 0.5 : 0), r.h - (r.h > 4 ? 0.5 : 0));
        return c;
      }
    }
    // A lone tensor has no row to be compared with, so it stays neutral and only shows its number.
    const lone = app.metric && app.byRow && !b.scale,
      c = textured() ? null : lone ? (NEUTRAL[token('--tile-empty')] ?? null) : flatColor(t, app.byRow ? b.scale : undefined);
    ctx.fillStyle = c ? css(c) : empty;
    ctx.fillRect(r.x, r.y, Math.max(r.w - (many && r.w > 4 ? 0.5 : 0), 0.7), Math.max(r.h - (many && r.h > 4 ? 0.5 : 0), 0.7));
    return c;
  }

  /** Numbers appear inside cells as soon as there is room for them. */
  private caption(ctx: CanvasRenderingContext2D, t: Tensor, r: Rect, fill: RGB | null): void {
    const m = app.metric,
      v = app.value(t);
    if (r.h < 16 || r.w < 34 || (app.filter && !app.matches(t))) return;
    if (fill) {
      const text = m ? (Number.isNaN(v) ? '' : m.format(v).replace(' dB', '')) : t.dtype;
      ctx.font = face(11, 500);
      ctx.textAlign = 'center';
      if (ctx.measureText(text).width < r.w - 6) {
        ctx.fillStyle = inkOn(fill);
        ctx.fillText(text, r.x + r.w / 2, r.y + r.h / 2);
      }
      ctx.textAlign = 'left';
    } else if (r.w > 130 && r.h > 90 && m && !Number.isNaN(v)) {
      const x = Math.max(r.x, 0) + 8,
        y = Math.min(r.y + r.h, this.cam.h) - 17;
      ctx.font = face(11.5, 500);
      const text = clip(ctx, `${m.format(v)} · ${shape(t.shape)}`, Math.min(r.x + r.w, this.cam.w) - x - 14, 'start'),
        tw = ctx.measureText(text).width;
      if (!text) return;
      ctx.fillStyle = 'rgba(8,14,20,.72)';
      ctx.beginPath();
      ctx.roundRect(x - 3, y - 10, tw + 14, 20, 5);
      ctx.fill();
      ctx.fillStyle = '#fff';
      ctx.fillText(text, x + 4, y);
    }
  }

  /** A small picture of the whole stack for the model list. Null until magnitudes are known. */
  portrait(w: number, ht: number): string | null {
    const s = app.structure.stacks[0];
    if (!s || !app.scanned) return null;
    const c = h('canvas', { width: String(w), height: String(ht) }),
      g = c.getContext('2d')!,
      rows = s.rows.filter(r => !r.flat && r.cells.some(c => c?.some(t => app.stats.get(t.name)?.rms))),
      save = app.metricId;
    app.metricId = 'rms';
    const total = rows.reduce((a, r) => a + Math.sqrt(r.size), 0);
    let y = 0;
    g.fillStyle = token('--tile-empty');
    g.fillRect(0, 0, w, ht);
    for (const r of rows) {
      const range = textureRange(r.cells.flat()),
        rh = (Math.sqrt(r.size) / total) * ht;
      if (range)
        r.cells.forEach((l, i) => {
          const p = l && picture(l[0], range, transposed(l[0], app.structure.hidden));
          if (p) g.drawImage(p, (i * w) / s.layers, y, w / s.layers + 0.5, rh + 0.5);
        });
      y += rh;
    }
    app.metricId = save;
    return rows.length ? c.toDataURL('image/jpeg', 0.8) : null;
  }
}

/** The last part of a name, with its parent when that part alone says nothing. */
function sideName(t: Tensor): string {
  const p = t.name.replace(/\.weight$/, '').split('.');
  return p.slice(/^(dense|bias|proj|linear|\d+)$/.test(p.at(-1)!) ? -2 : -1).join('.');
}

/** Space above a band: wider where attention ends and the MLP begins. */
function gapBefore(rows: Row[], i: number): number {
  const group = (r: Row) => (r.component === 'norm' ? null : r.component),
    prev = rows.slice(0, i).reverse().map(group).find(Boolean),
    next = rows.slice(i).map(group).find(Boolean);
  return prev && next && prev !== next && group(rows[i - 1]) ? 11 : 3;
}
