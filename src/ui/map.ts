/** The size map: a zoomable treemap where area is storage. */
import { shape as fmtShape } from '../core/format.ts';
import { cells, type Tensor } from '../core/model.ts';
import { app } from './app.ts';
import { Camera } from './camera.ts';
import { css, face, inkOn, token } from './color.ts';
import { canvasSize, clip, h, icon, tooltip } from './dom.ts';
import { buildTree, layout, type Node } from './layout.ts';
import { loadNow } from './scenario.ts';
import { flatColor, picture, severityMark, tensorTip, textured, textureRange } from './paint.ts';

export class MapView {
  readonly el: HTMLElement;
  readonly canvas = h('canvas', {
    tabindex: '0',
    role: 'img',
    'aria-label': 'Map of all tensors by size. The Tensors tab holds the same data as text.',
  });
  private root: Node | null = null;
  private key = '';
  private cam: Camera;
  private hover: Tensor | null = null;
  onhover: (t: Tensor | null) => void = () => {};

  constructor() {
    const btn = (name: string, label: string, fn: () => void) =>
      h('button', { class: 'icon-btn', title: label, 'aria-label': label, onclick: fn }, icon(name));
    this.cam = new Camera(this.canvas, {
      draw: () => this.draw(),
      hover: (x, y, e) => {
        const t = e ? this.at(x, y) : null;
        if (t !== this.hover) {
          this.hover = t;
          this.draw();
          this.onhover(t);
        }
        tooltip(t ? e : null, ...(t ? tensorTip(t) : []));
      },
      click: (x, y) => app.set({ selected: this.at(x, y) }),
      open: (x, y) => {
        const t = this.at(x, y);
        if (t) app.set({ open: t, selected: t });
      },
      // Keep zooming into a tensor that already fills the view and you land inside it.
      enter: (x, y) => {
        const n = this.nodeAt(x, y),
          { k, w, h: ht } = this.cam;
        if (!n?.tensor || n.w * k < w * 1.15 || n.h * k < ht * 1.15) return false;
        app.set({ open: n.tensor, selected: n.tensor });
        this.cam.show(n, false);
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
    new ResizeObserver(() => this.render()).observe(this.el);
    this.canvas.addEventListener('keydown', e => {
      if (e.key === 'Enter' && app.selected) app.set({ open: app.selected });
    });
  }

  /** Bring a tensor into view with some of its surroundings. */
  show(t: Tensor): void {
    this.prepare();
    const n = this.find(t);
    if (n) this.cam.show(n);
  }

  private find(t: Tensor, n = this.root): Node | null {
    if (!n) return null;
    if (n.tensor === t) return n;
    for (const c of n.children) {
      const r = this.find(t, c);
      if (r) return r;
    }
    return null;
  }
  private nodeAt(x: number, y: number): Node | null {
    const { k, tx, ty, w, h: ht } = this.cam,
      wx = (x - tx) / k,
      wy = (y - ty) / k;
    let n = this.root;
    if (!n || wx < 0 || wy < 0 || wx >= w || wy >= ht) return null;
    while (n && !n.tensor) n = n.children.find(c => wx >= c.x && wx < c.x + c.w && wy >= c.y && wy < c.y + c.h) ?? null;
    return n;
  }
  private at(x: number, y: number): Tensor | null {
    return this.nodeAt(x, y)?.tensor ?? null;
  }

  private prepare(): void {
    const m = app.model,
      w = this.el.clientWidth,
      ht = this.el.clientHeight;
    if (!m || !w || !ht) return;
    const area = app.area,
      id = [m.fingerprint, m.entry.id].join('|'),
      key = [id, area, area === 'cost' ? `${app.metricId}|${JSON.stringify(loadNow())}` : '', app.groupBy, w, ht].join('|');
    if (key === this.key) return;
    this.cam.resize(w, ht);
    if (!this.key.startsWith(id)) this.cam.reset();
    this.key = key;
    this.root = buildTree(
      m.tensors,
      t => (area === 'cost' ? app.value(t) || 0 : area === 'bytes' ? t.bytes : cells(t) ? 1 : 0),
      t => (app.groupBy === 'shard' && m.entry.files.length > 1 ? [t.shard, ...t.name.split('.')] : t.name.split('.')),
    );
    layout(this.root, 0, 0, w, ht);
  }

  render(): void {
    this.prepare();
    this.draw();
  }

  private draw(): void {
    const { k, w, h: ht, tx, ty } = this.cam;
    if (!this.root || !w) return;
    const ctx = canvasSize(this.canvas, w, ht);
    ctx.textBaseline = 'middle';
    const empty = token('--tile-empty'),
      page = token('--page'),
      ink = token('--ink'),
      muted = token('--ink-2');
    const outlined: { rect: number[]; sel: boolean }[] = [];

    // `pad` is the gap on each side: wider where a tile touches the border of an outer group.
    const visit = (n: Node, depth: number, band: number, pad: [number, number, number, number]): void => {
      const x = n.x * k + tx,
        y = n.y * k + ty,
        nw = n.w * k,
        nh = n.h * k;
      if (x > w || y > ht || x + nw < 0 || y + nh < 0) return;
      if (n.tensor) {
        const rect = this.tile(ctx, n, x, y, nw, nh, band, pad, empty, muted);
        if (rect && (n.tensor === app.selected || n.tensor === this.hover)) outlined.push({ rect, sel: n.tensor === app.selected });
        return;
      }
      let inner = band;
      // "model" and "layers" add nothing when "layers.0", "layers.1"... are labelled right below.
      const numbered = (g: Node) => g.children.length > 0 && /\.\d+(\.|$)/.test(g.children[0].label);
      if (depth > 0 && nw > 70 && nh > band + 44 && !numbered(n) && !n.children.some(numbered) && topHeight(n) * k > band + 17 + 20) {
        ctx.font = face(12, 600);
        // Labels of groups wider than the view stay visible while panning.
        const lx = Math.max(x + pad[3], 0) + 5,
          text = clip(ctx, n.label, Math.min(x + nw, w) - lx - 6, 'start');
        if (text) {
          inner += 17;
          labels.push([text, lx, y + pad[0] + band + 9]);
        }
      }
      const gap = Math.max(1, 3 - depth);
      for (const c of n.children) {
        const near = (a: number, b: number) => Math.abs(a - b) < 1e-6 * Math.max(w, ht);
        const top = near(c.y, n.y);
        visit(c, depth + 1, top ? inner : 0, [
          top ? pad[0] : gap,
          near(c.x + c.w, n.x + n.w) ? pad[1] : gap,
          near(c.y + c.h, n.y + n.h) ? pad[2] : gap,
          near(c.x, n.x) ? pad[3] : gap,
        ]);
      }
    };
    const labels: [string, number, number][] = [];
    visit(this.root, 0, 0, [0, 0, 0, 0]);
    ctx.font = face(12, 600);
    ctx.fillStyle = muted;
    for (const [t, x, y] of labels) ctx.fillText(t, x, y);

    for (const {
      rect: [x, y, rw, rh],
      sel,
    } of outlined.sort((a, b) => Number(a.sel) - Number(b.sel))) {
      for (const [width, color] of [
        [sel ? 5 : 3, page],
        [sel ? 2 : 1, ink],
      ] as const) {
        ctx.lineWidth = width;
        ctx.strokeStyle = color;
        ctx.strokeRect(x, y, Math.max(2, rw), Math.max(2, rh));
      }
    }
  }

  /** Returns the rectangle that was painted. */
  private tile(
    ctx: CanvasRenderingContext2D,
    n: Node,
    x: number,
    y: number,
    w: number,
    ht: number,
    band: number,
    pad: [number, number, number, number],
    empty: string,
    muted: string,
  ): number[] | null {
    const t = n.tensor!,
      small = Math.min(w, ht) < 6;
    const f = small ? 0.25 : 0.5;
    x += pad[3] * f;
    y += pad[0] * f + (ht > band + 6 ? band : 0);
    w -= (pad[1] + pad[3]) * f;
    ht -= (pad[0] + pad[2]) * f + (ht > band + 6 ? band : 0);
    if (w <= 0 || ht <= 0) return null;
    const rect = [x, y, w, ht];
    const color = flatColor(t),
      dim = app.filter && !app.matches(t);
    ctx.globalAlpha = dim ? 0.13 : 1;
    ctx.fillStyle = color ? css(color) : empty;
    if (w > 14 && ht > 14) {
      ctx.beginPath();
      ctx.roundRect(x, y, w, ht, 2);
      ctx.fill();
    } else ctx.fillRect(x, y, Math.max(w, 0.5), Math.max(ht, 0.5));
    if (dim) {
      ctx.globalAlpha = 1;
      return rect;
    }

    if (textured() && w > 150 && ht > 130 && t.rows > 1) {
      const range = textureRange([t]),
        p = range && picture(t, range, false);
      if (p) {
        ctx.imageSmoothingQuality = 'high';
        ctx.imageSmoothingEnabled = w < p.width || ht - 46 < p.height;
        ctx.drawImage(p, x, y + 46, w, ht - 46);
      }
    }

    const sev = app.severity.get(t.name);
    if (sev && w > 10 && ht > 10) {
      const z = Math.min(6, w / 3, ht / 3);
      severityMark(ctx, sev, x + w - z - 4, y + z + 4, z);
    }
    if (w < 26 || ht < 17) return rect;
    ctx.save();
    ctx.beginPath();
    ctx.rect(Math.max(x, 0), y, Math.min(x + w, this.cam.w) - Math.max(x, 0), ht);
    ctx.clip();
    const lx = Math.max(x, 0) + 6,
      room = Math.min(x + w, this.cam.w) - lx - (sev ? 18 : 6);
    ctx.fillStyle = color ? inkOn(color) : muted;
    ctx.font = face(12, 600);
    ctx.fillText(clip(ctx, tileName(n, t), room, 'start'), lx, y + 10);
    ctx.font = face(11.5);
    ctx.globalAlpha = 0.85;
    const m = app.metric,
      v = app.value(t);
    const lines = [m && !Number.isNaN(v) ? m.format(v) : t.dtype, `${t.dtype} · ${fmtShape(t.shape)}`];
    lines.forEach((s, i) => {
      if (ht > 32 + i * 13) {
        const c = clip(ctx, s, room);
        if (c === s) ctx.fillText(c, lx, y + 23 + i * 13);
      }
    });
    ctx.restore();
    return rect;
  }
}

/** Height of the shortest tile along the top edge of a group. A label needs room above it. */
function topHeight(n: Node): number {
  if (n.tensor) return n.h;
  return Math.min(...n.children.filter(c => Math.abs(c.y - n.y) < 1e-6 * Math.max(1, n.h)).map(topHeight));
}

/** "weight" alone says nothing, so such tiles take the name of their module. */
function tileName(n: Node, t: Tensor): string {
  if (n.label === '(self)') return t.name;
  const p = t.name.split('.');
  if (n.label === 'weight' || n.label === 'bias') return `${p.at(-2) ?? ''}${n.label === 'bias' ? '.bias' : ''}`.replace(/_proj/, '');
  return n.label.replace(/\.weight$/, '').replace(/_proj$/, '');
}
