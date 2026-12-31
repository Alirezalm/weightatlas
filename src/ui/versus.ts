/** Two models side by side: what differs in the design, and what each difference costs. */
import { attentionKind, contrast, costFacts, readParts, tensorCosts, type Fact } from '../core/cost.ts';
import { bytes, count, plural } from '../core/format.ts';
import { sizeOf, type Model, type Tensor } from '../core/model.ts';
import { estimate, type Shape } from '../core/perf.ts';
import { componentOf, flowRank } from '../core/structure.ts';
import { app } from './app.ts';
import { shortRole } from './atlas.ts';
import { componentColor } from './color.ts';
import { h, svg, tooltip } from './dom.ts';
import { block, noSpeed } from './hardware.ts';
import { box } from './machine.ts';
import { bound, hardware, loadNow, shapeNow } from './scenario.ts';
import { readBar, readKeys } from './whatif.ts';

const ratio = (r: number) => {
  const k = Math.max(r, 1 / r);
  return `${Number(k.toPrecision(k < 10 ? 2 : 3))}× ${r > 1 ? 'more' : 'less'}`;
};

export class VersusView {
  readonly el = h('div', { class: 'stage scroll' });
  private key = '';

  render(): void {
    const a = app.model,
      b = app.other;
    if (!a) return;
    const hw = hardware(),
      l = loadNow(),
      key = JSON.stringify([
        a.entry.id,
        a.fingerprint,
        !!app.compare,
        b?.entry.id,
        b?.fingerprint,
        hw ?? [box.machine?.gpus.length, box.bench, box.benching, box.error],
        l,
        document.documentElement.dataset.theme,
      ]);
    if (key === this.key) return;
    this.key = key;
    if (!b) {
      this.el.replaceChildren(
        h(
          'p',
          { class: 'empty' },
          app.entries.length > 1
            ? 'Select a second model at the top to compare architecture and inference cost.'
            : 'Open a folder with a second model to compare it with this one.',
        ),
      );
      return;
    }
    const sa = shapeNow(a),
      sb = shapeNow(b),
      na = app.shortName(a.name),
      nb = app.shortName(b.name),
      top = this.el.scrollTop,
      inner = h('div', { class: 'deck-inner' });
    inner.append(h('header', { class: 'deck-head' }, h('div', {}, h('h1', {}, na, h('span', { class: 'muted' }, ' and '), nb))));
    if (app.compare)
      inner.append(
        h(
          'p',
          { class: 'takeaways' },
          h(
            'button',
            { class: 'link', onclick: () => app.set({ view: 'atlas', metricId: 'relative' }) },
            `${app.compare.pairs.size} tensors match by name and shape. Show the weight diff in the Atlas`,
          ),
        ),
      );
    if (typeof sa !== 'string' && typeof sb !== 'string') {
      inner.append(
        h(
          'ul',
          { class: 'takeaways' },
          contrast(sa, sb, na, nb, hw?.setup ?? null, l).map(x => h('li', {}, x)),
        ),
      );
      const pa = readParts(tensorCosts(a, sa, l)),
        pb = readParts(tensorCosts(b, sb, l)),
        sum = (p: typeof pa) => p.reduce((x, y) => x + y.bytes, 0),
        max = Math.max(sum(pa), sum(pb)),
        limits = hw ? [sa, sb].map(s => estimate(s, hw.setup, l)) : [];
      const line = (n: string, p: typeof pa) =>
        h(
          'div',
          { class: 'versus-read' },
          h('span', {}, h('b', {}, n), h('span', { class: 'num' }, bytes(sum(p)))),
          readBar(p, max),
          readKeys(p),
        );
      inner.append(
        block(
          'Memory traffic per decode step',
          `Batch of ${plural(l.users, 'request')}, same scale for both models. Set the workload below.`,
          line(na, pa),
          line(nb, pb),
        ),
        block(
          'Inference cost',
          hw ? `Throughput is the roofline ${bound('upper', limits.find(e => e.for16Bit) ?? limits[0])} on ${hw.name}.` : '',
          hw ? null : noSpeed(),
          this.facts(costFacts(hw?.setup ?? null, l), sa, sb, na, nb),
        ),
      );
    } else
      inner.append(
        h(
          'p',
          { class: 'takeaways' },
          [
            [sa, na],
            [sb, nb],
          ]
            .filter(x => typeof x[0] === 'string')
            .map(x => `No inference cost for ${x[1]}. ${x[0]}`)
            .join(' '),
        ),
      );
    inner.append(block('Architecture', '', this.design(a, b, sa, sb, na, nb)));
    const ba = blockOf(a),
      bb = blockOf(b);
    if (ba.length && bb.length) {
      const side = Math.max(...[...ba, ...bb].map(x => Math.max(x.rows, x.cols)));
      inner.append(
        block(
          'Transformer block, to scale',
          'All weight matrices of a middle layer. Area is proportional to parameter count, with one scale for both models.',
          ...[
            [na, ba],
            [nb, bb],
          ].map(([n, x]) => h('div', { class: 'to-scale' }, h('h3', {}, n as string), drawBlock(x as Matrix[], side))),
        ),
      );
    }
    this.el.replaceChildren(inner);
    this.el.scrollTop = top;
  }

  private facts(list: Fact[], a: Shape, b: Shape, na: string, nb: string): HTMLElement {
    return h(
      'div',
      { class: 'scroll' },
      h(
        'table',
        { class: 'plain versus' },
        h('thead', {}, h('tr', {}, h('th', {}), h('th', {}, na), h('th', {}, nb), h('th', {}, `${na} has`))),
        h(
          'tbody',
          {},
          list.map(f => {
            const x = f.get(a),
              y = f.get(b),
              max = Math.max(x ?? 0, y ?? 0),
              cell = (v: number | null) =>
                h(
                  'td',
                  {},
                  v === null ? h('span', { class: 'muted' }, '–') : f.format(v),
                  h('i', { class: 'versus-bar', style: `width:${max ? ((v ?? 0) / max) * 100 : 0}%` }),
                );
            return h(
              'tr',
              {},
              h('th', {}, f.label, f.note ? h('small', { class: 'muted' }, f.note) : null),
              cell(x),
              cell(y),
              h('td', {}, x && y && f.comparable?.(a, b) !== false ? (Math.abs(x / y - 1) < 0.02 ? 'the same' : ratio(x / y)) : '–'),
            );
          }),
        ),
      ),
    );
  }

  private design(a: Model, b: Model, sa: Shape | string, sb: Shape | string, na: string, nb: string): HTMLElement {
    const conf = (m: Model) => m.config?.text_config ?? m.config ?? {},
      s = (x: Shape | string, f: (s: Shape) => string) => (typeof x === 'string' ? '–' : f(x));
    const n = (v: unknown) => (typeof v === 'number' ? v.toLocaleString('en-US') : '–');
    const types = (m: Model) => {
      const t = new Map<string, number>();
      for (const x of m.tensors) t.set(x.dtype, (t.get(x.dtype) ?? 0) + x.bytes);
      return [...t].sort((p, q) => q[1] - p[1])[0][0];
    };
    const window = (x: Shape) => {
      const w = x.windows.filter(Number.isFinite);
      return w.length ? `sliding window, ${n(w[0])} tokens in ${w.length} of ${x.layers} layers` : 'full';
    };
    const rows: [string, (m: Model, x: Shape | string) => string][] = [
      ['Parameters', m => (m.params === null ? 'unknown' : count(m.params))],
      ['Dtype', m => `mostly ${types(m)}, ${bytes(m.bytes)}`],
      ['Layers', (m, x) => (typeof x === 'string' ? n(conf(m).num_hidden_layers ?? conf(m).n_layer) : n(x.layers))],
      ['Hidden size', (m, x) => (typeof x === 'string' ? n(conf(m).hidden_size ?? conf(m).n_embd) : n(x.hidden))],
      ['Attention', (_, x) => s(x, y => attentionKind(y))],
      ['Query heads / KV heads', (_, x) => s(x, y => `${y.heads} / ${y.kvHeads}, head dim ${y.headDim}`)],
      ['Attention window', (_, x) => s(x, window)],
      [
        'Feed-forward',
        (m, x) =>
          s(x, y =>
            y.moe
              ? `MoE, ${y.moe.total} experts, top-${y.moe.used}`
              : `dense, intermediate size ${n(conf(m).intermediate_size ?? 4 * y.hidden)}`,
          ),
      ],
      ['Vocabulary size', (m, x) => (typeof x === 'string' ? n(conf(m).vocab_size) : n(x.vocab))],
      ['lm_head', (_, x) => s(x, y => (y.tied ? 'tied to embed_tokens' : 'untied'))],
      ['Max. context', (_, x) => s(x, y => (y.maxContext ? `${n(y.maxContext)} tokens` : '–'))],
    ];
    return h(
      'div',
      { class: 'scroll' },
      h(
        'table',
        { class: 'plain versus' },
        h('thead', {}, h('tr', {}, h('th', {}), h('th', {}, na), h('th', {}, nb))),
        h(
          'tbody',
          {},
          rows.map(([label, f]) => {
            const x = f(a, sa),
              y = f(b, sb);
            return h('tr', { class: x === y ? 'same' : '' }, h('th', {}, label), h('td', {}, x), h('td', {}, y));
          }),
        ),
      ),
    );
  }
}

interface Matrix {
  name: string;
  rows: number;
  cols: number;
  copies: number;
  t: Tensor;
}
/** The matrices of a middle layer. Experts are alike, so one stands for all. */
function blockOf(m: Model): Matrix[] {
  const s = app.model === m ? app.structure.stacks[0]?.name : undefined,
    size = new Map<string, number>();
  for (const t of m.tensors) if (t.layer >= 0) size.set(t.stack, (size.get(t.stack) ?? 0) + sizeOf(t));
  const stack = s ?? [...size].sort((a, b) => b[1] - a[1])[0]?.[0],
    mine = m.tensors.filter(t => t.layer >= 0 && t.stack === stack),
    layer = Math.floor((Math.max(-1, ...mine.map(t => t.layer)) + 1) / 2),
    out = new Map<string, Matrix>();
  for (const t of mine) {
    // Scales have no weights, and without their number the shape of packed weights is unknown.
    if (t.layer !== layer || t.shape.length < 2 || !t.params) continue;
    const [rows, cols] = t.shape.slice(-2),
      have = out.get(t.role),
      copies = t.params / (rows * cols);
    if (Math.min(rows, cols) < 2) continue;
    if (have) have.copies += copies;
    else out.set(t.role, { name: shortRole(t.role).split('.').at(-1)!, rows, cols, copies, t });
  }
  return [...out.values()].sort((a, b) => flowRank(a.t.role) - flowRank(b.t.role));
}
function drawBlock(list: Matrix[], side: number): SVGElement {
  // The long side lies flat, so the widths line up and the heights show what differs.
  const W = 1000,
    GAP = 14,
    S = 230 / side,
    items = list.map(m => ({ m, w: Math.max(2, Math.min(m.rows, m.cols) * S), h: Math.max(2, Math.max(m.rows, m.cols) * S) }));
  let x = 0,
    y = 0,
    row = 0;
  const kids = items.map(({ m, w, h: ht }) => {
    const cell = Math.max(w, 82);
    if (x + cell > W) {
      x = 0;
      y += row + 46;
      row = 0;
    }
    const g = svg(
      'g',
      {
        transform: `translate(${x} ${y})`,
        onpointermove: (e: PointerEvent) =>
          tooltip(
            e,
            h('strong', {}, m.t.role),
            h(
              'div',
              {},
              `${m.rows.toLocaleString('en-US')} × ${m.cols.toLocaleString('en-US')}${m.copies > 1 ? `, ${m.copies} copies` : ''}`,
            ),
            h('div', { class: 'muted' }, `${count(m.rows * m.cols * m.copies)} parameters`),
          ),
        onpointerleave: () => tooltip(null),
      },
      svg('rect', { width: w, height: ht, rx: 2, fill: componentColor(componentOf(m.t)) }),
      svg('text', { y: ht + 14 }, m.name.replace(/_proj$/, '') + (m.copies > 1 ? ` ×${m.copies}` : '')),
      svg('text', { y: ht + 28, class: 'dim' }, `${m.rows}×${m.cols}`),
    );
    x += cell + GAP;
    row = Math.max(row, ht);
    return g;
  });
  return svg(
    'svg',
    { viewBox: `0 0 ${W} ${y + row + 34}`, role: 'img', 'aria-label': 'Weight matrices of one transformer block, to scale' },
    ...kids,
  );
}
