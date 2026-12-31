type Child = Node | string | null | undefined | false;
type Props = Record<string, unknown>;

function build(el: Element, props: Props, kids: (Child | Child[])[]): void {
  for (const [k, v] of Object.entries(props)) {
    if (v === undefined || v === null || v === false) continue;
    if (k.startsWith('on')) el.addEventListener(k.slice(2), v as EventListener);
    else if (k === 'value') (el as HTMLInputElement).value = String(v);
    else el.setAttribute(k, v === true ? '' : String(v));
  }
  for (const c of kids.flat()) if (c) el.append(c);
}

/** Create an element. Text is always inserted as text, so names from files cannot inject markup. */
export function h<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  props: Props = {},
  ...kids: (Child | Child[])[]
): HTMLElementTagNameMap[K] {
  const el = document.createElement(tag);
  build(el, props, kids);
  return el;
}

export function svg(tag: string, props: Props = {}, ...kids: (Child | Child[])[]): SVGElement {
  const el = document.createElementNS('http://www.w3.org/2000/svg', tag);
  build(el, props, kids);
  return el;
}

const PATHS: Record<string, string> = {
  critical: 'M8 1.5 14.5 8 8 14.5 1.5 8ZM8 5v3.5M8 10.8v.2',
  warning: 'M8 2 14.8 13.8H1.2ZM8 6.3v3.6M8 11.8v.2',
  info: 'M8 1.8a6.2 6.2 0 1 0 0 12.4A6.2 6.2 0 0 0 8 1.8ZM8 7.3v3.6M8 5v.2',
  ok: 'M8 1.8a6.2 6.2 0 1 0 0 12.4A6.2 6.2 0 0 0 8 1.8ZM5.2 8.2l2 2 3.6-4',
  plus: 'M8 3v10M3 8h10',
  minus: 'M3 8h10',
  fit: 'M2.5 6V2.5H6M10 2.5h3.5V6M13.5 10v3.5H10M6 13.5H2.5V10',
  back: 'M9.5 3 4.5 8l5 5',
  theme: 'M8 1.8a6.2 6.2 0 1 0 0 12.4ZM8 1.8a6.2 6.2 0 0 1 0 12.4',
  folder: 'M1.8 4a1 1 0 0 1 1-1h3.4l1.6 1.8h5.4a1 1 0 0 1 1 1V12a1 1 0 0 1-1 1H2.8a1 1 0 0 1-1-1Z',
  search: 'M7 2.8a4.2 4.2 0 1 0 0 8.4 4.2 4.2 0 0 0 0-8.4ZM10.2 10.2l3.3 3.3',
  next: 'M6.5 3l5 5-5 5',
  close: 'M4 4l8 8M12 4l-8 8',
  models: 'M2 2.5h6.5v7H2ZM10.5 2.5H14v3.5h-3.5ZM10.5 8H14v5.5h-3.5ZM2 11.5h6.5v2H2Z',
  hardware: 'M4.5 4.5h7v7h-7ZM6.5 2v2.5M9.5 2v2.5M6.5 11.5V14M9.5 11.5V14M2 6.5h2.5M2 9.5h2.5M11.5 6.5H14M11.5 9.5H14',
  speed: 'M2.6 12a6.2 6.2 0 1 1 10.8 0M8 9.5l3-3.6',
  server: 'M2.5 3h11v4h-11ZM2.5 9h11v4h-11ZM5 5v.01M5 11v.01',
  target: 'M8 4.5a3.5 3.5 0 1 0 0 7 3.5 3.5 0 0 0 0-7ZM8 1.5v3M8 11.5v3M1.5 8h3M11.5 8h3',
};
export const icon = (name: string, cls = ''): SVGElement =>
  svg('svg', { viewBox: '0 0 16 16', class: `icon ${cls}`, 'aria-hidden': 'true' }, svg('path', { d: PATHS[name] }));

let tip: HTMLElement | null = null;
/** One shared tooltip that follows the pointer. Pass null to hide it. */
export function tooltip(at: { clientX: number; clientY: number } | null, ...content: (Node | string)[]): void {
  tip ??= document.body.appendChild(h('div', { class: 'tooltip', role: 'status' }));
  tip.hidden = !at;
  if (!at) return;
  tip.replaceChildren(...content);
  const w = tip.offsetWidth,
    ht = tip.offsetHeight;
  tip.style.left = `${Math.max(4, at.clientX + 14 + w > innerWidth ? at.clientX - w - 12 : at.clientX + 14)}px`;
  tip.style.top = `${Math.max(4, at.clientY + 16 + ht > innerHeight ? at.clientY - ht - 10 : at.clientY + 16)}px`;
}

export const rows = (pairs: [string, string][]): HTMLElement =>
  h(
    'dl',
    { class: 'pairs' },
    pairs.flatMap(([k, v]) => [h('dt', {}, k), h('dd', {}, v)]),
  );

export function canvasSize(c: HTMLCanvasElement, w: number, ht: number): CanvasRenderingContext2D {
  const r = devicePixelRatio || 1;
  if (c.width !== Math.round(w * r) || c.height !== Math.round(ht * r)) {
    c.width = Math.round(w * r);
    c.height = Math.round(ht * r);
  }
  c.style.width = `${w}px`;
  c.style.height = `${ht}px`;
  const ctx = c.getContext('2d')!;
  ctx.setTransform(r, 0, 0, r, 0, 0);
  ctx.clearRect(0, 0, w, ht);
  return ctx;
}

const widths = new Map<string, number>();
/** Shorten text to a pixel width, keeping the end (default) or the start. Returns '' when nothing useful fits. */
export function clip(ctx: CanvasRenderingContext2D, text: string, max: number, keep: 'end' | 'start' = 'end'): string {
  const measure = (s: string) => {
    const k = ctx.font + s;
    let w = widths.get(k);
    if (w === undefined) {
      if (widths.size > 20000) widths.clear();
      widths.set(k, (w = ctx.measureText(s).width));
    }
    return w;
  };
  if (measure(text) <= max) return text;
  const cut = (n: number) => (keep === 'end' ? `…${text.slice(-n)}` : `${text.slice(0, n)}…`);
  let lo = 0,
    hi = text.length;
  while (lo < hi) {
    const m = (lo + hi + 1) >> 1;
    if (measure(cut(m)) <= max) lo = m;
    else hi = m - 1;
  }
  return lo > 2 ? cut(lo) : '';
}

export function download(name: string, data: Blob): void {
  const url = URL.createObjectURL(data);
  h('a', { href: url, download: name }).click();
  setTimeout(() => URL.revokeObjectURL(url), 10_000);
}
