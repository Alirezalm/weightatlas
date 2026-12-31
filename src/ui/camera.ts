/** Pan, zoom and flights over a canvas whose world is the size of the view at zoom 1. */
import { tooltip } from './dom.ts';

const MAX_ZOOM = 4000;

export interface CameraHost {
  draw(): void;
  hover(x: number, y: number, e: PointerEvent | null): void;
  click(x: number, y: number): void;
  open(x: number, y: number): void;
  /** Called while zooming in. Return true when the thing under the pointer took over. */
  enter(x: number, y: number): boolean;
}

export class Camera {
  k = 1;
  tx = 0;
  ty = 0;
  w = 0;
  h = 0;
  private anim = 0;
  private host: CameraHost;

  constructor(c: HTMLCanvasElement, host: CameraHost) {
    this.host = host;
    let drag: { x: number; y: number; moved: boolean } | null = null;
    c.addEventListener('pointerdown', e => {
      if (e.button === 0) {
        drag = { x: e.clientX, y: e.clientY, moved: false };
        c.setPointerCapture(e.pointerId);
      }
    });
    c.addEventListener('pointermove', e => {
      if (!drag) {
        host.hover(e.offsetX, e.offsetY, e);
        return;
      }
      const dx = e.clientX - drag.x,
        dy = e.clientY - drag.y;
      if (!drag.moved && Math.hypot(dx, dy) < 4) return;
      drag = { x: e.clientX, y: e.clientY, moved: true };
      this.stop();
      this.tx += dx;
      this.ty += dy;
      tooltip(null);
      this.redraw();
    });
    c.addEventListener('pointerup', e => {
      if (drag && !drag.moved) host.click(e.offsetX, e.offsetY);
      drag = null;
    });
    c.addEventListener('pointercancel', () => {
      drag = null;
    });
    c.addEventListener('pointerleave', () => {
      tooltip(null);
      host.hover(-1, -1, null);
    });
    c.addEventListener('dblclick', e => {
      tooltip(null);
      host.open(e.offsetX, e.offsetY);
    });
    c.addEventListener(
      'wheel',
      e => {
        e.preventDefault();
        this.stop();
        const f = Math.exp(-Math.max(-60, Math.min(60, e.deltaY)) * (e.ctrlKey ? 0.012 : 0.004));
        if (f > 1 && host.enter(e.offsetX, e.offsetY)) {
          tooltip(null);
          return;
        }
        this.about(f, e.offsetX, e.offsetY);
        this.redraw();
      },
      { passive: false },
    );
    c.addEventListener('keydown', e => {
      if (e.key === '+' || e.key === '=') this.by(1.5);
      else if (e.key === '-') this.by(1 / 1.5);
      else if (e.key === '0') this.fit();
      else return;
      e.preventDefault();
    });
  }

  resize(w: number, h: number): void {
    if (this.w) {
      this.tx *= w / this.w;
      this.ty *= h / this.h;
    }
    this.w = w;
    this.h = h;
    this.clamp();
  }
  private clamp(): void {
    this.tx = Math.min(0, Math.max(this.w - this.w * this.k, this.tx));
    this.ty = Math.min(0, Math.max(this.h - this.h * this.k, this.ty));
  }
  reset(): void {
    this.stop();
    this.k = 1;
    this.tx = this.ty = 0;
  }
  private redraw(): void {
    this.clamp();
    this.host.draw();
  }
  private about(f: number, x: number, y: number): void {
    const k = Math.min(MAX_ZOOM, Math.max(1, this.k * f)),
      r = k / this.k;
    this.tx = x - (x - this.tx) * r;
    this.ty = y - (y - this.ty) * r;
    this.k = k;
  }
  by(f: number): void {
    const k = Math.min(MAX_ZOOM, Math.max(1, this.k * f)),
      r = k / this.k,
      x = this.w / 2,
      y = this.h / 2;
    this.fly(k, x - (x - this.tx) * r, y - (y - this.ty) * r);
  }
  fit(): void {
    this.fly(1, 0, 0);
  }

  /** Bring a world rectangle into view with some of its surroundings. */
  show(n: { x: number; y: number; w: number; h: number }, animate = true, fill = 0.45): void {
    const k = Math.min(MAX_ZOOM, Math.max(1, Math.min(this.w / n.w, this.h / n.h) * fill));
    const tx = this.w / 2 - (n.x + n.w / 2) * k,
      ty = this.h / 2 - (n.y + n.h / 2) * k;
    if (animate) this.fly(k, tx, ty);
    else {
      this.k = k;
      this.tx = tx;
      this.ty = ty;
    }
  }
  private stop(): void {
    cancelAnimationFrame(this.anim);
  }
  private fly(k: number, tx: number, ty: number): void {
    this.stop();
    if (matchMedia('(prefers-reduced-motion: reduce)').matches) {
      this.k = k;
      this.tx = tx;
      this.ty = ty;
      this.redraw();
      return;
    }
    const a = { k: this.k, tx: this.tx, ty: this.ty },
      t0 = performance.now();
    const step = (now: number) => {
      const p = Math.min(1, Math.max(0, (now - t0) / 420)),
        e = 1 - (1 - p) ** 3;
      this.k = a.k * (k / a.k) ** e;
      // Interpolate translation against scale so the target stays on a straight path.
      const s = k === a.k ? e : (this.k - a.k) / (k - a.k);
      this.tx = a.tx + (tx - a.tx) * s;
      this.ty = a.ty + (ty - a.ty) * s;
      this.redraw();
      if (p < 1) this.anim = requestAnimationFrame(step);
    };
    this.anim = requestAnimationFrame(step);
  }
}
