/** Full view of one tensor: toolbar plus heatmap. */
import { num } from '../core/format.ts';
import { cells, type Tensor } from '../core/model.ts';
import { app } from './app.ts';
import { gradient } from './color.ts';
import { h, icon } from './dom.ts';
import { shortRole } from './atlas.ts';
import { Heatmap, type Channel } from './heatmap.ts';
import { seg } from './rail.ts';

type Source = 'a' | 'b' | 'delta';
const HELP: Record<Channel, string> = {
  peak: 'Each cell shows the element with the largest magnitude, signed. Keeps outliers visible at any zoom.',
  rms: 'Each cell shows the RMS of its elements. Best for finding structure.',
  mean: 'Each cell shows the mean of its elements. Mostly near zero for weights; color means a local bias.',
};

export class TensorView {
  readonly el = h('div', { class: 'stage column tensor-view' });
  readonly tensor: Tensor;
  private map: Heatmap | null = null;
  private source: Source;
  private channel: Channel = 'peak';
  private pair: Tensor | undefined;
  private bar = h('div', { class: 'subbar' });
  private legend = h('div', { class: 'legend-inline' });
  private foot = h('div', { class: 'subbar foot' });
  private host = h('div', { class: 'heat-host' });

  constructor(t: Tensor) {
    this.tensor = t;
    this.pair = app.compare?.pairs.get(t.name);
    this.source = this.pair && app.metric?.needsDiff && app.compare!.diff.get(t.name)?.changed !== 0 ? 'delta' : 'a';
    if (Math.min(t.rows, t.cols) > 1 && cells(t) > 1 << 16) this.channel = 'rms';
    this.el.append(this.bar, this.host, this.foot);
    this.load();
  }

  /** True when the comparison changed and this view must be rebuilt. */
  stale(): boolean {
    return this.pair !== app.compare?.pairs.get(this.tensor.name);
  }

  /** The same role in the next or previous layer that has one. */
  neighbour(step: number): Tensor | undefined {
    const t = this.tensor;
    // Indices inside the block, such as an expert number, must stay the same.
    const name = (l: number) => `${t.stack}.${l}.${t.name.slice(`${t.stack}.${t.layer}.`.length)}`;
    return t.layer < 0 ? undefined : app.model!.byName.get(name(t.layer + step));
  }

  private load(): void {
    this.map?.destroy();
    const t = this.tensor,
      p = this.pair;
    const a = this.source === 'b' ? p!.ref : t.ref,
      b = this.source === 'delta' ? p!.ref : null;
    const map = (this.map = new Heatmap(a, b));
    map.channel = this.channel;
    map.onrange = () => this.drawLegend();
    this.host.replaceChildren(map.el);
    app.pool.run({ type: 'marginals', ref: a, b: b ?? undefined }, 'detail', true).then(
      m => {
        map.marginals = m;
        map.request();
      },
      () => {},
    );
    this.drawBar();
  }

  private drawBar(): void {
    const jump = h('input', {
      placeholder: this.tensor.rows === 1 ? 'Go to index' : 'Row, column',
      'aria-label': 'Go to position',
      class: 'jump',
      onkeydown: (e: KeyboardEvent) => {
        if (e.key !== 'Enter') return;
        const n = jump.value
            .split(/[\s,]+/)
            .filter(Boolean)
            .map(Number),
          { rows, cols } = this.tensor;
        const [r, c] = rows === 1 ? [0, n.at(-1)] : [n[0], n[1] ?? 0];
        const ok = Number.isInteger(r) && Number.isInteger(c) && r >= 0 && c! >= 0 && r < rows && c! < cols;
        jump.setAttribute('aria-invalid', String(!ok));
        if (ok) this.map!.goTo(r, c!);
      },
    });
    const lock = h('input', {
      type: 'checkbox',
      checked: this.map!.locked,
      onchange: () => {
        this.map!.locked = lock.checked;
        this.map!.request();
      },
    });
    const t = this.tensor,
      go = (n: number) => this.neighbour(n),
      arrow = (n: number, name: string, label: string) =>
        h(
          'button',
          {
            class: 'icon-btn',
            title: label,
            'aria-label': label,
            disabled: !go(n),
            onclick: () => {
              const x = go(n);
              if (x) app.set({ open: x, selected: x });
            },
          },
          icon(name),
        );
    this.bar.replaceChildren(
      h('button', { class: 'icon-btn', title: 'Back (Esc)', 'aria-label': 'Back', onclick: () => app.set({ open: null }) }, icon('back')),
      h('h2', { class: 'crumb' }, t.layer < 0 ? t.name.replace(/\.weight$/, '') : shortRole(t.role)),
      t.layer < 0
        ? ''
        : h(
            'div',
            { class: 'stepper' },
            arrow(-1, 'back', 'Same matrix, previous layer ( [ )'),
            h('span', { class: 'num' }, `layer ${t.layer}`),
            arrow(1, 'next', 'Same matrix, next layer ( ] )'),
          ),
      h('span', { class: 'spacer' }),
      this.pair
        ? seg(
            'Values to show',
            this.source,
            [
              ['a', 'This model'],
              ['b', 'Compared'],
              ['delta', 'Difference'],
            ],
            v => {
              this.source = v;
              this.load();
            },
          )
        : '',
      seg(
        'Cell value',
        this.channel,
        [
          ['rms', 'RMS'],
          ['peak', 'Signed max'],
          ['mean', 'Mean'],
        ],
        v => {
          this.channel = v;
          this.map!.channel = v;
          this.map!.request();
          this.drawBar();
        },
      ),
      jump,
    );
    this.foot.replaceChildren(
      h('span', { class: 'muted' }, HELP[this.channel]),
      h('span', { class: 'spacer' }),
      this.legend,
      h('label', { class: 'check', title: 'Keep the same color scale while zooming' }, lock, 'Lock scale'),
    );
    this.drawLegend();
  }
  private drawLegend(): void {
    const [lo, hi] = this.map!.range;
    this.legend.replaceChildren(
      num(lo),
      h('span', { class: 'ramp', style: `background:${gradient(this.channel === 'rms' ? 'seq' : 'div')}` }),
      num(hi),
      h('i', { class: 'swatch bad' }),
      'NaN or ∞',
    );
  }
  render(): void {
    this.map?.request();
    this.drawLegend();
  }
  snapshot(): HTMLCanvasElement {
    return this.map!.snapshot();
  }
  destroy(): void {
    this.map?.destroy();
    app.pool.cancel('detail');
  }
}
