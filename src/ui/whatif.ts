/** Under the map: change the load and see what one step reads, how fast it can be, and why. */
import { insights, readParts } from '../core/cost.ts';
import { bytes, count } from '../core/format.ts';
import { estimate } from '../core/perf.ts';
import { app } from './app.ts';
import { h } from './dom.ts';
import { duration, noSpeed } from './hardware.ts';
import { box } from './machine.ts';
import { bound, gpuCount, hardware, loadNow, onlyMemory, precision, put, shapeNow, slider, st, ttft } from './scenario.ts';
import { rateText } from './speed.ts';

const controls = h('div', { class: 'whatif-controls' }),
  out = h('div');
export const whatIf = h('section', { class: 'whatif', 'aria-label': 'Workload', hidden: true }, controls, out);

/** One bar of what a step reads. `scale` is the number of bytes that fills the width. */
export function readBar(parts: ReturnType<typeof readParts>, scale: number): HTMLElement {
  return h(
    'div',
    { class: 'stack reads' },
    parts.map(p =>
      h('span', { class: `p-${p.id}`, style: `flex:0 0 calc(${(p.bytes / scale) * 100}% - 2px)`, title: `${p.label} ${bytes(p.bytes)}` }),
    ),
  );
}
export const readKeys = (parts: ReturnType<typeof readParts>): HTMLElement => {
  const total = parts.reduce((a, p) => a + p.bytes, 0),
    { cache } = loadNow();
  return h(
    'div',
    { class: 'keys' },
    parts
      .filter(p => p.bytes >= total * 0.002)
      .map(p =>
        h(
          'span',
          {},
          h('i', { class: `p-${p.id}` }),
          `${p.label}${p.id === 'kv' && cache !== 'stored' ? `, ${cache}-bit` : ''} `,
          h('b', { class: 'num' }, bytes(p.bytes)),
        ),
      ),
  );
};

let key = '';
export function renderControls(): void {
  void box.load();
  if (controls.querySelector('input[type=range]:active')) return;
  const gpus = gpuCount('w-gpus'),
    now = JSON.stringify([loadNow(), gpus?.textContent, st.gpus]);
  if (now === key) return;
  key = now;
  const act = document.activeElement?.id;
  controls.replaceChildren(
    h('div', { class: 'field' }, h('span', { class: 'muted' }, 'Weight precision'), precision()),
    slider('prompt', 'w-'),
    slider('users', 'w-'),
    gpus ?? '',
  );
  if (act?.startsWith('w-')) document.getElementById(act)?.focus();
}

/** `versus` keeps only the controls, because the page above shows the results of both models. */
export function renderWhatIf(versus: boolean): void {
  renderControls();
  out.hidden = versus;
  if (versus || !app.model || typeof app.costs === 'string') return;
  const s = shapeNow(app.model),
    hw = hardware(),
    l = loadNow(),
    parts = readParts(app.costs),
    total = parts.reduce((a, p) => a + p.bytes, 0);
  if (typeof s === 'string') return;
  const e = hw && estimate(s, hw.setup, l),
    stat = (v: string, text: string) => h('div', {}, h('b', {}, v), h('span', { class: 'muted' }, text));
  out.replaceChildren(
    h(
      'div',
      { class: 'whatif-read' },
      h('span', {}, 'Memory traffic per decode step ', h('b', { class: 'num' }, bytes(total))),
      readBar(parts, total),
      readKeys(parts),
    ),
    h(
      'div',
      { class: 'whatif-result' },
      e
        ? h(
            'div',
            { class: 'whatif-stats' },
            stat(
              e.fits ? `${rateText(e.perUser)} tok/s` : 'Does not fit',
              e.fits
                ? `per request, TTFT included, ${bound('upper', e)}`
                : e.room <= 0
                  ? 'weights exceed GPU memory'
                  : `at most ${e.maxUsers} at the same time`,
            ),
            e.fits ? stat(e.prefill === null ? '–' : duration(e.prefill), ttft(e)) : null,
            e.fits ? stat(count(e.maxUsers), 'max. concurrency, upper bound') : null,
          )
        : noSpeed(),
      hw
        ? h(
            'ul',
            { class: 'whatif-why' },
            [e && onlyMemory(e, s, l), ...insights(s, hw.setup, l)].map(x => x && h('li', {}, x)),
          )
        : null,
    ),
    h(
      'button',
      {
        class: 'link',
        onclick: () => {
          put({ model: app.model!.entry.id });
          app.set({ section: 'speed' });
        },
      },
      'Open in Roofline',
    ),
  );
}
