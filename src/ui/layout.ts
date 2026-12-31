/** Treemap layout. Numbered children (layers, experts) keep their order; everything else is packed by size. */
import type { Tensor } from '../core/model.ts';

export interface Node {
  label: string;
  size: number;
  children: Node[];
  tensor?: Tensor;
  x: number;
  y: number;
  w: number;
  h: number;
}

export function buildTree(tensors: Tensor[], sizeOf: (t: Tensor) => number, pathOf: (t: Tensor) => string[]): Node {
  interface Raw {
    kids: Map<string, Raw>;
    tensor?: Tensor;
  }
  const root: Raw = { kids: new Map() };
  for (const t of tensors) {
    if (!(sizeOf(t) > 0)) continue;
    let n = root;
    for (const p of pathOf(t)) {
      if (!n.kids.has(p)) n.kids.set(p, { kids: new Map() });
      n = n.kids.get(p)!;
    }
    // A name can be both a tensor and a prefix of others.
    if (n.kids.size || n.tensor) n.kids.set('(self)', { kids: new Map(), tensor: t });
    else n.tensor = t;
  }
  const make = (label: string, r: Raw): Node => {
    if (r.tensor && r.kids.size) {
      r.kids.set('(self)', { kids: new Map(), tensor: r.tensor });
      r.tensor = undefined;
    }
    if (r.kids.size === 1 && !r.tensor) {
      const [k, c] = [...r.kids][0];
      return make(label ? `${label}.${k}` : k, c);
    }
    const children = [...r.kids].map(([k, c]) => make(k, c));
    const size = r.tensor ? sizeOf(r.tensor) : children.reduce((s, c) => s + c.size, 0);
    if (children.length && children.every(c => /^\d+/.test(c.label))) {
      children.sort((a, b) => parseInt(a.label, 10) - parseInt(b.label, 10));
      for (const c of children) c.label = `${label.split('.').at(-1)}.${c.label}`;
    } else children.sort((a, b) => b.size - a.size);
    return { label, size, children, tensor: r.tensor, x: 0, y: 0, w: 0, h: 0 };
  };
  return make('', root);
}

export function layout(n: Node, x: number, y: number, w: number, h: number): void {
  Object.assign(n, { x, y, w, h });
  if (!n.children.length || !(w > 0 && h > 0)) return;
  const ordered = n.children.every(c => /\.\d+(\.|$)/.test(c.label));
  const scale = (w * h) / n.size;
  let i = 0,
    rx = x,
    ry = y,
    rw = w,
    rh = h;
  while (i < n.children.length) {
    // Ordered children always fill left to right, then down, like text.
    const across = ordered ? true : rw < rh,
      side = across ? rw : rh;
    let j = i,
      area = 0,
      best = Infinity;
    while (j < n.children.length) {
      const next = area + n.children[j].size * scale,
        thick = next / side;
      let worst = 0;
      for (let k = i; k <= j; k++) {
        const len = (n.children[k].size * scale) / thick;
        worst = Math.max(worst, len / thick, thick / len);
      }
      if (worst > best) break;
      best = worst;
      area = next;
      j++;
    }
    const last = j === n.children.length,
      thick = last ? (across ? rh : rw) : area / side;
    let at = across ? rx : ry;
    for (let k = i; k < j; k++) {
      const len = ((n.children[k].size * scale) / area) * side;
      if (across) layout(n.children[k], at, ry, len, thick);
      else layout(n.children[k], rx, at, thick, len);
      at += len;
    }
    if (across) {
      ry += thick;
      rh -= thick;
    } else {
      rx += thick;
      rw -= thick;
    }
    i = j;
  }
}
