import { app } from './app.ts';
import { h, icon } from './dom.ts';

/** Which layers a finding touches, as a row of cells. */
function where(names: string[]): HTMLElement | null {
  const s = app.structure.stacks[0],
    hit = new Map<number, number>();
  for (const n of names) {
    const t = app.model!.byName.get(n);
    if (t && t.layer >= 0 && t.stack === s?.name) hit.set(t.layer, (hit.get(t.layer) ?? 0) + 1);
  }
  if (!hit.size) return null;
  const top = Math.max(...hit.values()),
    list = [...hit.keys()].sort((a, b) => a - b);
  return h(
    'div',
    { class: 'where', title: `Layers ${list.join(', ')}` },
    Array.from({ length: s.layers }, (_, i) =>
      h('i', { class: hit.has(i) ? 'on' : '', style: hit.has(i) ? `opacity:${0.45 + (0.55 * hit.get(i)!) / top}` : undefined }),
    ),
    h('span', { class: 'muted' }, hit.size === s.layers ? 'every layer' : `${hit.size} of ${s.layers} layers`),
  );
}

const LABEL = { critical: 'Critical', warning: 'Warning', info: 'Info' };
const SHOW = 8;

export class FindingsView {
  readonly el = h('div', { class: 'stage scroll page' });
  private expanded = new Set<string>();

  render(): void {
    const top = this.el.scrollTop;
    const items = app.findings.map(f => {
      const hits = f.items.filter(i => !app.filter || (i.tensor ?? i.detail).toLowerCase().includes(app.filter.toLowerCase()));
      if (!hits.length) return null;
      const all = this.expanded.has(f.id);
      return h(
        'article',
        { class: 'finding' },
        h('header', {}, h('span', { class: `sev ${f.severity}` }, icon(f.severity), LABEL[f.severity]), h('h2', {}, f.title)),
        h('p', {}, f.why),
        where(hits.flatMap(i => i.tensor ?? [])),
        h(
          'ul',
          {},
          hits.slice(0, all ? 500 : SHOW).map(i => {
            const t = i.tensor ? app.model!.byName.get(i.tensor) : undefined;
            return h(
              'li',
              {},
              t
                ? h('button', { class: 'link', onclick: () => app.set({ selected: t, open: t.kind === 'opaque' ? null : t }) }, t.name)
                : null,
              h('span', { class: 'muted' }, i.detail),
            );
          }),
        ),
        hits.length > SHOW
          ? h(
              'button',
              {
                onclick: () => {
                  all ? this.expanded.delete(f.id) : this.expanded.add(f.id);
                  this.render();
                },
              },
              all ? 'Show fewer' : `Show all ${hits.length}`,
            )
          : null,
      );
    });
    const shown = items.filter(x => x !== null);
    const n = (s: string) => app.findings.filter(f => f.severity === s).length;
    this.el.replaceChildren(
      h(
        'div',
        { class: 'column-text' },
        shown.length
          ? h(
              'div',
              { class: 'tally' },
              (['critical', 'warning', 'info'] as const).map(s =>
                h('div', { class: n(s) ? '' : 'none' }, h('b', {}, String(n(s))), h('span', { class: `sev ${s}` }, icon(s), LABEL[s])),
              ),
            )
          : null,
        ...(shown.length
          ? shown
          : [
              h(
                'div',
                { class: 'empty' },
                !app.scanned
                  ? 'Findings appear here when the scan finishes.'
                  : app.filter
                    ? 'No finding matches the filter.'
                    : 'No issues found. All weights are finite and no tensor is an outlier.',
              ),
            ]),
      ),
    );
    this.el.scrollTop = top;
  }
}
