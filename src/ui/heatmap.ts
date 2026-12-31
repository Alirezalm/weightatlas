/** WebGL tensor viewer: loads tiles for the current zoom and draws exact numbers when cells get large. */
import { num } from '../core/format.ts';
import type { TensorRef } from '../core/model.ts';
import type { Marginals } from '../core/scan.ts';
import { TILE, baseLevel, type Tile, type TileKey } from '../core/tiles.ts';
import { app } from './app.ts';
import { face, inkOn, isDark, lut, ramp, token } from './color.ts';
import { canvasSize, h, icon, tooltip } from './dom.ts';
import { Cancelled } from './pool.ts';

export type Channel = 'peak' | 'rms' | 'mean';
const CHANNEL: Record<Channel, number> = { peak: 0, rms: 1, mean: 2 };
const TOP = 40,
  RIGHT = 52,
  LEFT = 46,
  FOOT = 20,
  MAX_TILES = 40;

const VERT = `#version 300 es
in vec2 p; uniform vec4 rect; uniform vec2 uvMax; out vec2 uv;
void main() { uv = p * uvMax; gl_Position = vec4(rect.xy + p * rect.zw, 0, 1); }`;
const FRAG = `#version 300 es
precision highp float;
in vec2 uv; uniform sampler2D tile, ramp; uniform int channel; uniform vec2 range; uniform vec3 bad; out vec4 color;
void main() {
  vec4 c = texture(tile, uv);
  if (c.a > 0.0) { color = vec4(bad, 1); return; }
  float v = channel == 0 ? c.r : channel == 1 ? c.g : c.b;
  color = vec4(texture(ramp, vec2(clamp((v - range.x) / (range.y - range.x), 0.0, 1.0) * 0.99609375 + 0.001953125, 0.5)).rgb, 1);
}`;

interface Loaded {
  key: TileKey;
  tile: Tile;
  tex: WebGLTexture;
  used: number;
}

export class Heatmap {
  readonly el: HTMLElement;
  channel: Channel = 'peak';
  locked = false;
  range: [number, number] = [-1, 1];
  onrange: () => void = () => {};
  marginals: Marginals | null = null;

  private view = h('canvas', { tabindex: '0', role: 'img', 'aria-label': 'Heatmap of tensor values. Use plus, minus, arrows and 0.' });
  private over = h('canvas', { class: 'pass' });
  private top = h('canvas', { class: 'marg-top' });
  private right = h('canvas', { class: 'marg-right' });
  private axisX = h('canvas', { class: 'axis-x' });
  private axisY = h('canvas', { class: 'axis-y' });
  private mini = h('canvas', { class: 'mini', title: 'Where you are in the tensor. Click to move.' });
  private body = h('div', { class: 'heat-body' }, this.view, this.over);
  private message = h('div', { class: 'heat-msg' });
  private gl: WebGL2RenderingContext | null;
  private u: Record<string, WebGLUniformLocation | null> = {};
  private rampTex!: WebGLTexture;
  private tiles = new Map<string, Loaded>();
  private pending = new Set<string>();
  /** Tiles that could not be read; not retried, or a broken file would loop forever. */
  private failed = new Set<string>();
  private a: TensorRef;
  private b: TensorRef | null;
  private x = 0;
  private y = 0;
  private sx = 1;
  private sy = 1;
  private w = 0;
  private h = 0;
  private frame = 0;
  private tick = 0;
  private timer = 0;
  private dead = false;
  private fitted = true;
  private observer = new ResizeObserver(() => this.resize());
  private hover: { r: number; c: number } | null = null;

  constructor(a: TensorRef, b: TensorRef | null) {
    this.a = a;
    this.b = b;
    const btn = (name: string, label: string, fn: () => void) =>
      h('button', { class: 'icon-btn', title: label, 'aria-label': label, onclick: fn }, icon(name));
    this.el = h(
      'div',
      { class: 'heat' },
      this.top,
      this.right,
      this.axisX,
      this.axisY,
      this.body,
      this.message,
      this.mini,
      h(
        'div',
        { class: 'zoom-ctl heat-ctl' },
        btn('plus', 'Zoom in (+)', () => this.zoom(2)),
        btn('minus', 'Zoom out (−)', () => this.zoom(0.5)),
        btn('fit', 'Fit (0)', () => this.fit()),
      ),
    );
    this.gl = this.view.getContext('webgl2', { antialias: false, preserveDrawingBuffer: true });
    if (this.gl) this.setup(this.gl);
    else this.message.textContent = 'This browser has no WebGL2, so the heatmap cannot be drawn. The statistics on the right still work.';
    this.observer.observe(this.body);
    this.events();
    const jump = (e: PointerEvent) => {
      this.x = (e.offsetX / this.mini.clientWidth) * this.a.cols - this.w / 2 / this.sx;
      this.y = (e.offsetY / this.mini.clientHeight) * this.a.rows - this.h / 2 / this.sy;
      this.request();
    };
    this.mini.addEventListener('pointerdown', e => {
      this.mini.setPointerCapture(e.pointerId);
      jump(e);
    });
    this.mini.addEventListener('pointermove', e => {
      if (e.buttons) jump(e);
    });
  }

  destroy(): void {
    this.dead = true;
    this.observer.disconnect();
    clearTimeout(this.timer);
    cancelAnimationFrame(this.frame);
    app.pool.cancel('view');
    this.gl?.getExtension('WEBGL_lose_context')?.loseContext();
  }

  private setup(gl: WebGL2RenderingContext): void {
    const prog = gl.createProgram()!;
    for (const [type, src] of [
      [gl.VERTEX_SHADER, VERT],
      [gl.FRAGMENT_SHADER, FRAG],
    ] as const) {
      const s = gl.createShader(type)!;
      gl.shaderSource(s, src);
      gl.compileShader(s);
      gl.attachShader(prog, s);
    }
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog) ?? 'Shader failed to link');
    gl.useProgram(prog);
    for (const n of ['rect', 'uvMax', 'tile', 'ramp', 'channel', 'range', 'bad']) this.u[n] = gl.getUniformLocation(prog, n);
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([0, 0, 1, 0, 0, 1, 1, 1]), gl.STATIC_DRAW);
    const p = gl.getAttribLocation(prog, 'p');
    gl.enableVertexAttribArray(p);
    gl.vertexAttribPointer(p, 2, gl.FLOAT, false, 0, 0);
    this.rampTex = this.texture(gl);
    gl.uniform1i(this.u.tile, 0);
    gl.uniform1i(this.u.ramp, 1);
    gl.uniform3f(this.u.bad, 0.93, 0.15, 0.75); // magenta, absent from both ramps
  }
  private texture(gl: WebGL2RenderingContext): WebGLTexture {
    const t = gl.createTexture()!;
    gl.bindTexture(gl.TEXTURE_2D, t);
    for (const k of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, k, gl.NEAREST);
    for (const k of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, k, gl.CLAMP_TO_EDGE);
    return t;
  }

  // ---- viewport ----

  /** Fill the view on both axes: cells need not be square, and long tensors would otherwise be slivers. */
  private fitScale(): [number, number] {
    const { rows, cols } = this.a;
    return [Math.min(this.w / cols, 72), Math.min(this.h / rows, rows === 1 ? 140 : 40)];
  }
  private resize(): void {
    const w = this.body.clientWidth,
      ht = this.body.clientHeight;
    if (!w || !ht) return;
    const cx = this.x + this.w / 2 / this.sx,
      cy = this.y + this.h / 2 / this.sy;
    this.w = w;
    this.h = ht;
    if (this.fitted) [this.sx, this.sy] = this.fitScale();
    else {
      this.x = cx - w / 2 / this.sx;
      this.y = cy - ht / 2 / this.sy;
    }
    this.request();
  }
  private clamp(): void {
    const one = (p: number, s: number, n: number, size: number) =>
      n * s <= size ? (n - size / s) / 2 : Math.min(n - size / s, Math.max(0, p));
    this.x = one(this.x, this.sx, this.a.cols, this.w);
    this.y = one(this.y, this.sy, this.a.rows, this.h);
  }
  zoom(f: number, px = this.w / 2, py = this.h / 2): void {
    const [fx, fy] = this.fitScale(),
      c = this.x + px / this.sx,
      r = this.y + py / this.sy;
    // Each axis stops at readable cell size, so stretched tensors settle into normal cells as you go in.
    this.sx = Math.min(Math.max(72, fx), Math.max(fx, this.sx * f));
    this.sy = Math.min(Math.max(this.a.rows === 1 ? 140 : 40, fy), Math.max(fy, this.sy * f));
    this.fitted = this.sx === fx && this.sy === fy;
    this.x = c - px / this.sx;
    this.y = r - py / this.sy;
    this.request();
  }
  fit(): void {
    this.fitted = true;
    [this.sx, this.sy] = this.fitScale();
    this.request();
  }
  goTo(r: number, c: number): void {
    this.sx = 72;
    this.sy = this.a.rows === 1 ? 140 : 40;
    this.fitted = false;
    this.x = c + 0.5 - this.w / 2 / this.sx;
    this.y = r + 0.5 - this.h / 2 / this.sy;
    this.hover = { r, c };
    this.request();
  }

  private events(): void {
    const v = this.view;
    let drag: { x: number; y: number } | null = null;
    v.addEventListener(
      'wheel',
      e => {
        e.preventDefault();
        this.zoom(Math.exp(-Math.max(-60, Math.min(60, e.deltaY)) * (e.ctrlKey ? 0.012 : 0.004)), e.offsetX, e.offsetY);
      },
      { passive: false },
    );
    v.addEventListener('pointerdown', e => {
      drag = { x: e.clientX, y: e.clientY };
      v.setPointerCapture(e.pointerId);
    });
    v.addEventListener('pointerup', () => {
      drag = null;
    });
    v.addEventListener('pointercancel', () => {
      drag = null;
    });
    v.addEventListener('dblclick', e => this.zoom(4, e.offsetX, e.offsetY));
    v.addEventListener('pointerleave', () => {
      this.hover = null;
      tooltip(null);
      this.request();
    });
    v.addEventListener('pointermove', e => {
      if (drag) {
        this.x -= (e.clientX - drag.x) / this.sx;
        this.y -= (e.clientY - drag.y) / this.sy;
        drag = { x: e.clientX, y: e.clientY };
        this.fitted = false;
        tooltip(null);
        this.request();
        return;
      }
      const c = Math.floor(this.x + e.offsetX / this.sx),
        r = Math.floor(this.y + e.offsetY / this.sy);
      this.hover = r >= 0 && c >= 0 && r < this.a.rows && c < this.a.cols ? { r, c } : null;
      tooltip(this.hover ? e : null, ...(this.hover ? this.describe(r, c) : []));
      this.request();
    });
    v.addEventListener('keydown', e => {
      const step = 80,
        move: Record<string, [number, number]> = {
          ArrowLeft: [-step, 0],
          ArrowRight: [step, 0],
          ArrowUp: [0, -step],
          ArrowDown: [0, step],
        };
      if (e.key === '+' || e.key === '=') this.zoom(1.6);
      else if (e.key === '-') this.zoom(1 / 1.6);
      else if (e.key === '0') this.fit();
      else if (move[e.key]) {
        this.x += move[e.key][0] / this.sx;
        this.y += move[e.key][1] / this.sy;
        this.fitted = false;
        this.request();
      } else return;
      e.preventDefault();
    });
  }

  private describe(r: number, c: number): (Node | string)[] {
    const hit = this.lookup(r, c),
      pos =
        this.a.rows === 1 ? `index ${c.toLocaleString('en-US')}` : `row ${r.toLocaleString('en-US')}, column ${c.toLocaleString('en-US')}`;
    if (!hit) return [h('div', { class: 'muted' }, pos), 'loading'];
    const { d, key } = hit;
    if (!key.lr && !key.lc) return [h('div', { class: 'muted' }, pos), h('strong', {}, d[3] ? 'NaN or infinite' : num(d[0], 6))];
    return [
      h('div', { class: 'muted' }, `${pos} · cell covers ${2 ** key.lr} × ${2 ** key.lc} values`),
      h('div', {}, 'Peak ', h('b', {}, num(d[0], 4)), ' · RMS ', h('b', {}, num(d[1], 4)), ' · Mean ', h('b', {}, num(d[2], 4))),
      d[3] ? h('div', {}, 'Contains NaN or infinite values') : '',
    ];
  }
  private lookup(r: number, c: number): { d: Float32Array; key: TileKey } | null {
    const levels = [this.level(), this.base()];
    for (const l of levels) {
      const row = Math.floor(r / 2 ** l.lr),
        col = Math.floor(c / 2 ** l.lc);
      const t = this.tiles.get(id({ ...l, tr: Math.floor(row / TILE), tc: Math.floor(col / TILE) }));
      if (t) {
        const i = ((row % TILE) * t.tile.cols + (col % TILE)) * 4;
        return { d: t.tile.data.subarray(i, i + 4), key: t.key };
      }
    }
    return null;
  }

  // ---- tiles ----

  private base(): { lr: number; lc: number } {
    return { lr: baseLevel(this.a.rows), lc: baseLevel(this.a.cols) };
  }
  private level(): { lr: number; lc: number } {
    const b = this.base(),
      l = (s: number, max: number) => Math.min(max, Math.max(0, Math.ceil(Math.log2(1 / s) - 1e-6)));
    return { lr: l(this.sy, b.lr), lc: l(this.sx, b.lc) };
  }
  private wanted(): TileKey[] {
    const l = this.level(),
      out: TileKey[] = [];
    const hr = TILE * 2 ** l.lr,
      hc = TILE * 2 ** l.lc;
    const r0 = Math.max(0, Math.floor(this.y / hr)),
      r1 = Math.min(this.a.rows - 1, this.y + this.h / this.sy) / hr;
    const c0 = Math.max(0, Math.floor(this.x / hc)),
      c1 = Math.min(this.a.cols - 1, this.x + this.w / this.sx) / hc;
    for (let tr = r0; tr <= r1; tr++) for (let tc = c0; tc <= c1; tc++) out.push({ ...l, tr, tc });
    return out;
  }
  private fetch(): void {
    if (!this.gl) return;
    app.pool.cancel('view');
    const base = { ...this.base(), tr: 0, tc: 0 };
    // Queued last-in-first-out, so the whole-tensor tile goes in last and arrives first.
    for (const key of [...this.wanted(), base]) {
      const k = id(key);
      if (this.tiles.has(k) || this.pending.has(k) || this.failed.has(k)) continue;
      this.pending.add(k);
      app.pool
        .run({ type: 'tile', a: this.a, b: this.b, key }, 'view', true)
        .then(
          tile => {
            if (!this.dead) this.store(key, tile);
          },
          e => {
            if (!this.dead && !(e instanceof Cancelled)) {
              this.failed.add(k);
              this.message.textContent = e.message;
            }
          },
        )
        .finally(() => {
          this.pending.delete(k);
          if (!this.dead) this.request();
        });
    }
  }
  private store(key: TileKey, tile: Tile): void {
    const gl = this.gl!,
      tex = this.texture(gl);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, tile.cols, tile.rows, 0, gl.RGBA, gl.FLOAT, tile.data);
    this.tiles.set(id(key), { key, tile, tex, used: this.tick });
    if (this.tiles.size > MAX_TILES) {
      const base = id({ ...this.base(), tr: 0, tc: 0 });
      const old = [...this.tiles].filter(([k]) => k !== base).sort((a, b) => a[1].used - b[1].used)[0];
      gl.deleteTexture(old[1].tex);
      this.tiles.delete(old[0]);
    }
  }

  // ---- drawing ----

  request(): void {
    if (this.dead || !this.w) return;
    this.clamp();
    cancelAnimationFrame(this.frame);
    this.frame = requestAnimationFrame(() => this.draw());
    clearTimeout(this.timer);
    this.timer = window.setTimeout(
      () => {
        const missing = this.wanted().some(k => !this.tiles.has(id(k)) && !this.pending.has(id(k)) && !this.failed.has(id(k)));
        if (missing) this.fetch();
      },
      this.tiles.size ? 90 : 0,
    );
  }

  private autoRange(shown: Loaded[]): void {
    if (this.locked || !shown.length) return;
    const ch = CHANNEL[this.channel],
      v: number[] = [];
    const total = shown.reduce((s, t) => s + t.tile.data.length / 4, 0),
      step = Math.max(1, Math.floor(total / 12000));
    for (const t of shown) for (let i = 0; i < t.tile.data.length; i += 4 * step) if (!t.tile.data[i + 3]) v.push(t.tile.data[i + ch]);
    if (!v.length) return;
    let next: [number, number];
    if (this.channel === 'rms') {
      v.sort((a, b) => a - b);
      next = [v[Math.floor(v.length * 0.01)], v[Math.floor((v.length - 1) * 0.99)]];
      if (!(next[1] > next[0])) next = [next[0] === 0 ? 0 : next[0] * 0.9, next[0] === 0 ? 1 : next[0] * 1.1];
    } else {
      const m = v.map(Math.abs).sort((a, b) => a - b),
        top = m[Math.floor((m.length - 1) * 0.99)] || m.at(-1)! || 1;
      next = [-top, top];
    }
    if (next[0] !== this.range[0] || next[1] !== this.range[1]) {
      this.range = next;
      this.onrange();
    }
  }

  private draw(): void {
    if (this.dead) return;
    this.tick++;
    const gl = this.gl,
      r = devicePixelRatio || 1,
      W = Math.round(this.w * r),
      H = Math.round(this.h * r);
    const base = this.tiles.get(id({ ...this.base(), tr: 0, tc: 0 }));
    const fine = this.wanted()
      .map(k => this.tiles.get(id(k)))
      .filter(t => t !== undefined);
    if (gl) {
      if (this.view.width !== W || this.view.height !== H) {
        this.view.width = W;
        this.view.height = H;
      }
      gl.viewport(0, 0, W, H);
      gl.clearColor(0, 0, 0, 0);
      gl.clear(gl.COLOR_BUFFER_BIT);
      this.autoRange(fine.length ? fine : base ? [base] : []);
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, this.rampTex);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 256, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, lut(this.channel === 'rms' ? 'seq' : 'div'));
      gl.activeTexture(gl.TEXTURE0);
      gl.uniform1i(this.u.channel, CHANNEL[this.channel]);
      gl.uniform2f(this.u.range, this.range[0], this.range[1]);
      for (const t of new Set([...(base ? [base] : []), ...fine])) {
        t.used = this.tick;
        const sr = 2 ** t.key.lr,
          sc = 2 ** t.key.lc,
          r0 = t.key.tr * TILE * sr,
          c0 = t.key.tc * TILE * sc;
        const nr = Math.min(this.a.rows - r0, TILE * sr),
          nc = Math.min(this.a.cols - c0, TILE * sc);
        const x = (((c0 - this.x) * this.sx) / this.w) * 2 - 1,
          y = 1 - (((r0 - this.y) * this.sy) / this.h) * 2;
        gl.uniform4f(this.u.rect, x, y, ((nc * this.sx) / this.w) * 2, ((-nr * this.sy) / this.h) * 2);
        gl.uniform2f(this.u.uvMax, nc / (t.tile.cols * sc), nr / (t.tile.rows * sr));
        gl.bindTexture(gl.TEXTURE_2D, t.tex);
        gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      }
      if (this.tiles.size) this.message.textContent = '';
      else if (this.pending.size) this.message.textContent = 'Reading values…';
    }
    this.overlay();
    this.strips();
    this.axes();
    this.minimap(base);
  }

  private overlay(): void {
    const ctx = canvasSize(this.over, this.w, this.h),
      { sx, sy } = this,
      l = this.level();
    if (sx >= 40 && sy >= 16 && !l.lr && !l.lc) {
      const c0 = Math.max(0, Math.floor(this.x)),
        c1 = Math.min(this.a.cols, Math.ceil(this.x + this.w / sx));
      const r0 = Math.max(0, Math.floor(this.y)),
        r1 = Math.min(this.a.rows, Math.ceil(this.y + this.h / sy));
      ctx.font = face(sx > 60 ? 12 : 10.5);
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.strokeStyle = isDark() ? 'rgba(0,0,0,.35)' : 'rgba(255,255,255,.6)';
      ctx.lineWidth = 1;
      const kind = this.channel === 'rms' ? 'seq' : 'div',
        [lo, hi] = this.range;
      for (let r = r0; r < r1; r++)
        for (let c = c0; c < c1; c++) {
          const d = this.lookup(r, c);
          if (!d || d.key.lr || d.key.lc) continue;
          const x = (c - this.x) * sx,
            y = (r - this.y) * sy,
            v = d.d[CHANNEL[this.channel]];
          ctx.strokeRect(x, y, sx, sy);
          ctx.fillStyle = d.d[3] ? '#ffffff' : inkOn(ramp(kind, (v - lo) / (hi - lo)));
          ctx.fillText(d.d[3] ? 'NaN/∞' : num(d.d[0], 3), x + sx / 2, y + sy / 2);
        }
    }
    if (this.hover) {
      const w = Math.max(sx * 2 ** l.lc, 3),
        ht = Math.max(sy * 2 ** l.lr, 3);
      const c = Math.floor(this.hover.c / 2 ** l.lc) * 2 ** l.lc,
        r = Math.floor(this.hover.r / 2 ** l.lr) * 2 ** l.lr;
      ctx.lineWidth = 1.5;
      ctx.strokeStyle = token('--ink');
      ctx.strokeRect((c - this.x) * sx, (r - this.y) * sy, w, ht);
    }
  }

  /** Column RMS above and row RMS beside the heatmap, aligned with what is visible. */
  private strips(): void {
    const line = token('--series'),
      grid = token('--line'),
      muted = token('--ink-2');
    const draw = (cv: HTMLCanvasElement, data: Float32Array | undefined, horizontal: boolean) => {
      const len = horizontal ? this.w : this.h,
        thick = (horizontal ? TOP : RIGHT) - 6;
      const ctx = canvasSize(cv, horizontal ? len : thick, horizontal ? thick : len);
      ctx.fillStyle = muted;
      ctx.font = face(11);
      ctx.textBaseline = 'top';
      if (!data && horizontal) ctx.fillText('Reading row and column profiles…', 2, 0);
      if (!data || data.length < 2) return;
      const s = horizontal ? this.sx : this.sy,
        from = horizontal ? this.x : this.y,
        v = new Float32Array(Math.ceil(len)).fill(-1);
      let max = 0;
      for (let p = 0; p < v.length; p++) {
        const a = Math.floor(from + p / s),
          b = Math.max(a + 1, Math.floor(from + (p + 1) / s));
        for (let i = Math.max(0, a); i < Math.min(data.length, b); i++) if (data[i] > v[p]) v[p] = data[i];
        if (v[p] > max) max = v[p];
      }
      ctx.fillStyle = grid;
      horizontal ? ctx.fillRect(0, thick - 1, len, 1) : ctx.fillRect(0, 0, 1, len);
      ctx.fillStyle = line;
      if (max > 0)
        for (let p = 0; p < v.length; p++)
          if (v[p] > 0) {
            const t = (v[p] / max) * (thick - 13);
            horizontal ? ctx.fillRect(p, thick - 1 - t, 1, t) : ctx.fillRect(1, p, t, 1);
          }
      ctx.fillStyle = muted;
      ctx.font = face(11);
      ctx.textBaseline = 'top';
      if (horizontal) ctx.fillText(`Column RMS, up to ${num(max)}`, 2, 0);
      else {
        ctx.save();
        ctx.translate(thick, 2);
        ctx.rotate(Math.PI / 2);
        ctx.fillText(`Row RMS, up to ${num(max)}`, 0, 0);
        ctx.restore();
      }
    };
    draw(this.top, this.marginals?.colRms, true);
    draw(this.right, this.marginals?.rowRms, false);
  }

  /** Row and column numbers at round positions. */
  private axes(): void {
    const muted = token('--ink-2'),
      line = token('--line-2');
    const ticks = (from: number, s: number, len: number, n: number, gap: number): number[] => {
      const raw = gap / s,
        p = 10 ** Math.floor(Math.log10(Math.max(1, raw))),
        step = Math.max(1, [1, 2, 5, 10].map(m => m * p).find(m => m >= raw) ?? raw),
        out: number[] = [];
      for (let i = Math.max(0, Math.ceil(from / step) * step); i < n && (i - from) * s < len; i += step) out.push(i);
      return out;
    };
    const cx = canvasSize(this.axisX, this.w, FOOT),
      cy = canvasSize(this.axisY, LEFT - 4, this.h),
      unit = (s: number) => (s > 14 ? s / 2 : 0);
    cx.font = cy.font = face(11);
    cx.fillStyle = cy.fillStyle = muted;
    cx.strokeStyle = cy.strokeStyle = line;
    cx.textBaseline = 'top';
    cy.textBaseline = 'middle';
    cy.textAlign = 'right';
    for (const c of ticks(this.x, this.sx, this.w - 40, this.a.cols, 90)) {
      const x = (c - this.x) * this.sx + unit(this.sx);
      cx.textAlign = x < 14 ? 'left' : 'center';
      cx.fillRect(x, 0, 1, 4);
      cx.fillText(c.toLocaleString('en-US'), Math.max(0, x), 6);
    }
    cx.textAlign = 'right';
    cx.fillText('column', this.w, 6);
    if (this.a.rows > 1)
      for (const r of ticks(this.y, this.sy, this.h, this.a.rows, 56)) {
        const y = (r - this.y) * this.sy + unit(this.sy);
        cy.fillRect(LEFT - 8, y, 4, 1);
        cy.fillText(r.toLocaleString('en-US'), LEFT - 11, Math.max(6, y));
      }
  }

  /** Once zoomed in, a small copy of the whole tensor shows which part is on screen. */
  private minimap(base: Loaded | undefined): void {
    const { rows, cols } = this.a;
    this.mini.hidden = this.fitted || !base || rows < 8 || cols < 8;
    if (this.mini.hidden) return;
    const w = 148,
      ht = Math.round(Math.min(120, Math.max(48, (w * rows) / cols))),
      ctx = canvasSize(this.mini, w, ht),
      img = ctx.createImageData(w, ht),
      t = base!.tile;
    const l = lut(this.channel === 'rms' ? 'seq' : 'div'),
      ch = CHANNEL[this.channel],
      v = new Float32Array(w * ht),
      all: number[] = [];
    for (let y = 0; y < ht; y++)
      for (let x = 0; x < w; x++) {
        const i =
          Math.min(t.rows - 1, Math.floor(((y + 0.5) / ht) * t.rows)) * t.cols + Math.min(t.cols - 1, Math.floor(((x + 0.5) / w) * t.cols));
        v[y * w + x] = t.data[i * 4 + ch];
        if (!t.data[i * 4 + 3]) all.push(v[y * w + x]);
      }
    all.sort((a, b) => a - b);
    let lo = all[Math.floor(all.length * 0.01)] ?? 0,
      hi = all[Math.floor(all.length * 0.99)] ?? 1;
    if (this.channel !== 'rms') {
      hi = Math.max(Math.abs(lo), Math.abs(hi));
      lo = -hi;
    }
    for (let i = 0; i < v.length; i++) {
      const k = Math.min(255, Math.max(0, Math.round(((v[i] - lo) / (hi - lo || 1)) * 255))) * 4;
      img.data.set([l[k], l[k + 1], l[k + 2], 255], i * 4);
    }
    const tmp = document.createElement('canvas');
    tmp.width = w;
    tmp.height = ht;
    tmp.getContext('2d')!.putImageData(img, 0, 0);
    ctx.drawImage(tmp, 0, 0, w, ht);
    const bw = Math.max(5, (this.w / this.sx / cols) * w),
      bh = Math.max(5, (this.h / this.sy / rows) * ht),
      bx = Math.min(w - bw, Math.max(0, (this.x / cols) * w)),
      by = Math.min(ht - bh, Math.max(0, (this.y / rows) * ht));
    ctx.lineWidth = 3.5;
    ctx.strokeStyle = token('--page');
    ctx.strokeRect(bx, by, bw, bh);
    ctx.lineWidth = 1.5;
    ctx.strokeStyle = token('--ink');
    ctx.strokeRect(bx, by, bw, bh);
  }

  snapshot(): HTMLCanvasElement {
    const c = document.createElement('canvas'),
      r = devicePixelRatio || 1;
    c.width = (LEFT + this.w + RIGHT) * r;
    c.height = (this.h + TOP + FOOT) * r;
    const g = c.getContext('2d')!;
    g.fillStyle = token('--surface');
    g.fillRect(0, 0, c.width, c.height);
    g.drawImage(this.top, LEFT * r, 0);
    g.drawImage(this.axisY, 0, TOP * r);
    g.drawImage(this.view, LEFT * r, TOP * r);
    g.drawImage(this.over, LEFT * r, TOP * r);
    g.drawImage(this.right, (LEFT + this.w + 6) * r, TOP * r);
    g.drawImage(this.axisX, LEFT * r, (TOP + this.h) * r);
    return c;
  }
}

const id = (k: TileKey): string => `${k.lr}/${k.lc}/${k.tr}/${k.tc}`;
