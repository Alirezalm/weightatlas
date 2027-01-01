/** The architecture of a model: one layer as a diagram, with the real tensors and sizes. */
import { layerDiagram, type Branch, type LayerDiagram, type Step } from '../core/diagram.ts';
import type { Model } from '../core/model.ts';
import { componentOf } from '../core/structure.ts';
import { app } from './app.ts';
import { componentColor } from './color.ts';
import { h } from './dom.ts';

const n = (x: number) => x.toLocaleString('en-US');

function step(s: Step): HTMLElement {
  // With one weight for each number, nothing changes the length of the vector.
  const size = s.size && (s.size[0] === s.size[1] && s.tensor?.params === s.size[0] ? n(s.size[0]) : `${n(s.size[0])} → ${n(s.size[1])}`),
    text = [
      h('b', {}, s.label),
      // Long names break after a dot or an underscore.
      s.module
        ? h(
            'span',
            { class: 'net-name' },
            s.module.split(/(?<=[._])/).flatMap((x, i) => (i ? [h('wbr'), x] : [x])),
          )
        : null,
      size ? h('span', { class: 'num' }, size) : null,
    ],
    t = s.tensor;
  if (!t) return h('div', { class: 'net-step plain' }, text);
  return h(
    'button',
    {
      class: 'net-step',
      style: `--c:${componentColor(componentOf(t))}`,
      title: t.name,
      'data-tensor': t.name,
      onclick: () => app.set({ selected: t }),
    },
    text,
  );
}
const wire = (place = '') => h('i', { class: 'net-wire', style: place, 'aria-hidden': 'true' });

/** Steps in lanes. Every step gets a line from the last step above it in each of its lanes. */
function lanes(b: Branch): HTMLElement {
  const grid = h('div', { class: 'net-lanes', style: `grid-template-columns:repeat(${b.lanes},minmax(96px,1fr))` }),
    /** For each lane the row of the last step, and the step itself. Before the first row it is the input. */
    last: [row: number, step: Step | null][] = Array.from({ length: b.lanes }, () => [-1, null]);
  b.rows.forEach((row, r) => {
    for (const s of row) {
      const [first, end] = s.lanes;
      for (let i = first; i < end; ) {
        const [from, above] = last[i];
        let to = i + 1;
        while (to < end && last[to][1] === above) to++;
        grid.append(wire(`grid-area:${2 * from + 3} / ${i + 1} / ${2 * r + 2} / ${to + 1}`));
        i = to;
      }
      for (let i = first; i < end; i++) last[i] = [r, s];
      const el = step(s);
      el.style.gridArea = `${2 * r + 2} / ${first + 1} / auto / ${end + 1}`;
      grid.append(el);
    }
  });
  return grid;
}

function branch(b: Branch): HTMLElement {
  return h(
    'div',
    { class: 'net-branch' },
    h('i', { class: 'net-skip', 'aria-hidden': 'true' }),
    b.before.flatMap(s => [wire(), step(s)]),
    wire(),
    h(
      'section',
      { class: 'net-unit' },
      h('h2', {}, b.title),
      b.facts.length ? h('p', { class: 'muted' }, b.facts.join(' · ')) : null,
      lanes(b),
    ),
    b.after.flatMap(s => [wire(), step(s)]),
    wire(),
    h('span', { class: 'net-add', title: 'The input is added to the result' }, '+'),
  );
}

export class DesignView {
  readonly el = h('div', { class: 'stage scroll' });
  private key = '';
  private model: Model | null = null;
  private layer = 0;
  private followed: unknown = null;
  private known = new Map<number, LayerDiagram | string>();

  render(): void {
    const m = app.model;
    if (!m) return;
    if (m !== this.model) {
      this.model = m;
      this.known.clear();
      this.layer = 0;
      this.followed = null;
    }
    // A tensor that was selected elsewhere shows its own layer.
    const t = app.selected;
    if (t !== this.followed) {
      this.followed = t;
      const now = this.diagram(m);
      const drawn = typeof now === 'string' ? [] : now.branches.flatMap(b => b.rows.flat());
      if (t && t.layer >= 0 && drawn.some(s => s.tensor?.stack === t.stack)) this.layer = t.layer;
    }
    const d = this.diagram(m),
      key = JSON.stringify([m.entry.id, m.fingerprint, this.layer, document.documentElement.dataset.theme]);
    if (key !== this.key) {
      this.key = key;
      const top = this.el.scrollTop;
      this.el.replaceChildren(h('div', { class: 'deck-inner' }, typeof d === 'string' ? this.none(d) : this.draw(m, d)));
      this.el.scrollTop = top;
    }
    for (const x of this.el.querySelectorAll<HTMLElement>('[data-tensor]'))
      x.setAttribute('aria-pressed', String(x.dataset.tensor === app.selected?.name));
  }

  private diagram(m: Model): LayerDiagram | string {
    const had = this.known.get(this.layer);
    if (had !== undefined) return had;
    const d = layerDiagram(m, this.layer);
    this.known.set(this.layer, d);
    return d;
  }

  private none(reason: string): HTMLElement {
    return h('p', { class: 'empty' }, `There is no diagram for this model. ${reason}`);
  }

  private draw(m: Model, d: LayerDiagram): HTMLElement[] {
    const like =
        d.same.length === d.layers
          ? `All ${n(d.layers)} layers are built like this one.`
          : `${d.same.length === 1 ? 'No other layer is' : `${n(d.same.length)} of ${n(d.layers)} layers are`} built like this one. The others differ in size, steps or cache.`,
      select = h(
        'select',
        {
          'aria-label': 'Layer',
          onchange: () => {
            this.layer = Number(select.value);
            this.render();
          },
        },
        Array.from({ length: d.layers }, (_, i) => h('option', { value: String(i) }, `Layer ${i}`)),
      );
    select.value = String(d.layer);
    const outside = (list: Step[]) => list.map(step);
    return [
      h(
        'header',
        { class: 'deck-head' },
        h(
          'div',
          {},
          h('h1', {}, `One layer of ${app.shortName(m.name)}`),
          h(
            'p',
            { class: 'muted' },
            `${like} The numbers are the lengths of the vectors that go in and come out. Select a step to see its weights.`,
          ),
        ),
        select,
      ),
      h(
        'div',
        // A layer with many steps side by side needs more space.
        { class: 'net', style: `--lanes:${Math.max(...d.branches.map(b => b.lanes))}` },
        outside(d.input).flatMap((x, i) => (i ? [wire(), x] : [x])),
        wire(),
        h(
          'div',
          { class: 'net-layer' },
          h('p', { class: 'muted' }, `Layer ${d.layer}, one of ${n(d.layers)}`),
          d.note ? h('p', { class: 'muted' }, d.note) : null,
          d.branches.map(branch),
        ),
        wire(),
        outside(d.output).flatMap((x, i) => (i ? [wire(), x] : [x])),
      ),
    ];
  }
}
