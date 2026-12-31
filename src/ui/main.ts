import './style.css';
import { fingerprint, type FoundFile, type ModelEntry } from '../core/discover.ts';
import { demoModels } from '../core/demo.ts';
import { bytes, plural } from '../core/format.ts';
import { buildReport, reportMarkdown } from '../core/report.ts';
import { isWeights } from '../core/metrics.ts';
import { NO_ACCESS } from '../core/source.ts';
import { app, type Section, type View } from './app.ts';
import { AtlasView, shortRole } from './atlas.ts';
import { auth, newLink } from './auth.ts';
import { face, token } from './color.ts';
import { DepthView } from './depth.ts';
import { download, h, icon, svg, tooltip } from './dom.ts';
import { pickFolder, pickInput, readDrop } from './files.ts';
import { FindingsView } from './findings.ts';
import { HardwareView } from './hardware.ts';
import { MapView } from './map.ts';
import { renderPanel } from './panel.ts';
import { markLegend, rail, renderLegend, renderRail } from './rail.ts';
import { ServerView } from './server.ts';
import { SpeedView } from './speed.ts';
import { TableView } from './table.ts';
import { TensorView } from './tensor.ts';
import { updateCosts } from './scenario.ts';
import { VersusView } from './versus.ts';
import { renderWhatIf, whatIf } from './whatif.ts';
import { cells, type Tensor } from '../core/model.ts';

const root = document.getElementById('app')!;
const logo = () =>
  svg(
    'svg',
    { viewBox: '0 0 24 24', class: 'logo', 'aria-hidden': 'true' },
    ...[
      [2, 2, 11, 13, 0.95],
      [15, 2, 7, 6, 0.55],
      [15, 10, 7, 12, 0.8],
      [2, 17, 5, 5, 0.4],
      [9, 17, 4, 5, 0.65],
    ].map(([x, y, w, ht, o]) => svg('rect', { x, y, width: w, height: ht, rx: 1.5, opacity: o })),
  );

// ---- theme ----
const stored = localStorage.getItem('theme'),
  system = matchMedia('(prefers-color-scheme: dark)');
const setTheme = (t: string) => {
  document.documentElement.dataset.theme = t;
  app.changed();
};
document.documentElement.dataset.theme = stored ?? (system.matches ? 'dark' : 'light');
system.addEventListener('change', e => {
  if (!localStorage.getItem('theme')) setTheme(e.matches ? 'dark' : 'light');
});
const themeButton = () =>
  h(
    'button',
    {
      class: 'icon-btn',
      title: 'Switch between light and dark',
      'aria-label': 'Switch between light and dark',
      onclick: () => {
        const t = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
        localStorage.setItem('theme', t);
        setTheme(t);
      },
    },
    icon('theme'),
  );

// ---- opening files ----
async function add(get: () => Promise<FoundFile[] | null> | FoundFile[]): Promise<void> {
  try {
    const files = await get();
    if (!files) return;
    const added = app.addFiles(files);
    if (added.length === 1 && !app.model) void app.openModel(added[0]);
  } catch (e) {
    app.set({ error: (e as Error).message });
  }
}
document.addEventListener('dragover', e => {
  e.preventDefault();
  document.body.classList.add('drop');
});
document.addEventListener('dragleave', e => {
  if (!e.relatedTarget) document.body.classList.remove('drop');
});
document.addEventListener('drop', e => {
  e.preventDefault();
  document.body.classList.remove('drop');
  if (e.dataTransfer) {
    const dt = e.dataTransfer;
    void add(() => readDrop(dt));
  }
});

async function demo(): Promise<void> {
  for (const m of demoModels()) if (!app.entries.some(e => e.id === m.id)) app.entries.push(m);
  await app.openModel(app.entries.find(e => e.name === 'demo-base')!);
}

// ---- home ----
const homeError = h('div', { class: 'error', role: 'alert', hidden: true });
const modelList = h('div', { class: 'models' });
const home = h(
  'main',
  { class: 'home' },
  h(
    'div',
    { class: 'home-inner' },
    h('h1', {}, 'Inspect LLM weights and inference cost'),
    h(
      'p',
      { class: 'lead' },
      'Per-tensor statistics, quantization error and weight diffs for .safetensors checkpoints. Roofline estimates of TTFT and throughput for your GPU, checked against a live vLLM server. Runs locally.',
    ),
    h(
      'div',
      { class: 'buttons' },
      h('button', { class: 'primary', onclick: () => add(pickFolder) }, icon('folder'), 'Open folder'),
      h('button', { onclick: () => add(() => pickInput(false)) }, 'Open files'),
      h('button', { onclick: demo }, 'Load demo model'),
    ),
    homeError,
    modelList,
  ),
);

const portraitKey = (e: ModelEntry, theme = document.documentElement.dataset.theme) => `portrait:${theme}:${e.id}`;
/** Stored after the fingerprint, because another model may have been found under the same name. */
function portraitOf(e: ModelEntry): string | null {
  for (const theme of [undefined, 'dark', 'light']) {
    const [owner, src] = localStorage.getItem(portraitKey(e, theme))?.split('\n') ?? [];
    if (src && owner === fingerprint(e)) return src;
  }
  return null;
}

function renderHome(): void {
  homeError.hidden = !app.error;
  homeError.textContent = app.error;
  const q = app.filter.toLowerCase();
  const list = app.entries.filter(e => `${e.name} ${e.location}`.toLowerCase().includes(q));
  if (!app.entries.length) {
    modelList.replaceChildren(h('p', { class: 'muted' }, 'You can also drop a folder anywhere on this page.'));
    return;
  }
  const old = modelList.querySelector('input');
  const search =
    old ??
    h('input', {
      type: 'search',
      placeholder: 'Find a model',
      'aria-label': 'Find a model',
      oninput: (e: Event) => app.set({ filter: (e.target as HTMLInputElement).value }),
    });
  const items = h(
    'ul',
    {},
    list.map(e => {
      const slash = e.name.lastIndexOf('/'),
        src = portraitOf(e);
      return h(
        'li',
        {},
        h(
          'button',
          { disabled: !!app.busy, onclick: () => app.openModel(e) },
          h(
            'span',
            { class: 'portrait' },
            src ? h('img', { src, alt: '' }) : h('span', {}, app.busy === e.id ? 'Opening…' : 'Not scanned'),
          ),
          h('span', { class: 'name', title: e.name }, slash > 0 ? h('small', {}, e.name.slice(0, slash)) : null, e.name.slice(slash + 1)),
          h('span', { class: 'num' }, bytes(e.bytes), e.files.length > 1 ? h('small', {}, `${e.files.length} files`) : null),
        ),
      );
    }),
  );
  if (old) modelList.querySelector('ul')!.replaceWith(items);
  else modelList.replaceChildren(h('div', { class: 'models-head' }, h('h2', {}, plural(app.entries.length, 'model')), search), items);
}

// ---- workspace ----
const views = {
  atlas: new AtlasView(),
  map: new MapView(),
  depth: new DepthView(),
  findings: new FindingsView(),
  table: new TableView(),
  versus: new VersusView(),
};
views.atlas.onhover = views.map.onhover = markLegend;
let tensorView: TensorView | null = null;

const modelName = h('span', { class: 'model-name' });
const compareSelect = h('select', {
  'aria-label': 'Compare with',
  onchange: () => void app.setCompare(app.entries.find(e => e.id === compareSelect.value) ?? null),
});
const TABS: [View, string][] = [
  ['atlas', 'Atlas'],
  ['map', 'Treemap'],
  ['depth', 'Layers'],
  ['findings', 'Findings'],
  ['table', 'Tensors'],
  ['versus', 'Compare'],
];
const tabs = h(
  'nav',
  { class: 'tabs' },
  TABS.map(([v, label]) =>
    h('button', { 'data-view': v, onclick: () => app.set({ view: v, open: null }) }, label, h('span', { class: 'badge', hidden: true })),
  ),
);
const search = h('input', {
  type: 'search',
  placeholder: 'Find a tensor',
  'aria-label': 'Filter tensors',
  title: 'Press / to focus. Enter goes to the first match.',
  oninput: () => app.set({ filter: search.value }),
  onkeydown: (e: KeyboardEvent) => {
    if (e.key !== 'Enter') return;
    const t = app.model?.tensors.find(x => app.matches(x));
    if (t) {
      app.set({ selected: t, open: null });
      if (app.view === 'atlas' || app.view === 'map') views[app.view].show(t);
    }
  },
});
const metricSelect = h('select', {
  'aria-label': 'Color by',
  class: 'narrow-only',
  onchange: () => app.set({ metricId: metricSelect.value }),
});
const exportSelect = h(
  'select',
  {
    'aria-label': 'Export',
    onchange: () => {
      exportAs(exportSelect.value);
      exportSelect.value = '';
    },
  },
  h('option', { value: '' }, 'Export'),
  h('option', { value: 'png' }, 'Image (PNG)'),
  h('option', { value: 'md' }, 'Report (Markdown)'),
  h('option', { value: 'json' }, 'All statistics (JSON)'),
);
const lensHead = h('div', { class: 'lens-head' });
const stageHost = h('div', { class: 'stage-host' });
const panel = h('aside', { class: 'panel', 'aria-label': 'Details' });
const progress = h('div', { class: 'progress', role: 'status', hidden: true }, h('div', { class: 'progress-bar' }), h('span'));
const errorBar = h('div', { class: 'error', role: 'alert', hidden: true });
const workspace = h(
  'div',
  { class: 'workspace' },
  h(
    'header',
    { class: 'topbar' },
    h(
      'button',
      {
        class: 'icon-btn',
        title: 'All models',
        'aria-label': 'All models',
        onclick: () => {
          app.close();
          search.value = '';
        },
      },
      icon('back'),
    ),
    modelName,
    h('label', { class: 'compare' }, h('span', { class: 'muted' }, 'vs'), compareSelect),
    tabs,
    h('span', { class: 'spacer' }),
    search,
    exportSelect,
  ),
  errorBar,
  h('div', { class: 'main' }, rail, h('div', { class: 'center' }, lensHead, stageHost, whatIf), panel),
  progress,
);

/** Title of the lens, what it means, and the two matrices at its ends. */
function renderLensHead(): void {
  const m = app.model!,
    x = app.metric;
  const ranked = x
    ? m.tensors
        .filter(t => (x.cost || isWeights(t)) && t.rows > 1 && !t.name.endsWith('.bias'))
        .map(t => ({ t, v: app.value(t) }))
        .filter(p => Number.isFinite(p.v) && (!x.log || p.v > 0))
        .sort((a, b) => b.v - a.v)
    : [];
  const chip = (label: string, p: { t: Tensor; v: number }) =>
    h(
      'button',
      { class: 'chip', title: p.t.name, onclick: () => app.set({ selected: p.t }) },
      h('span', { class: 'muted' }, label),
      h('b', {}, x!.format(p.v)),
      h('span', {}, p.t.layer >= 0 ? `${p.t.layer} · ${shortRole(p.t.role)}` : p.t.name.replace(/\.weight$/, '')),
    );
  const how = app.view === 'map' ? (app.area === 'cost' ? ' Area uses the same metric.' : ' Area is bytes on disk.') : '';
  lensHead.replaceChildren(
    h(
      'div',
      { class: 'lens-title' },
      h('h2', {}, x?.label ?? 'Data type'),
      h('p', { class: 'muted' }, (x?.help ?? 'Storage dtype of each tensor.') + (app.area === 'equal' && app.view === 'map' ? '' : how)),
    ),
    metricSelect,
    ...(ranked.length > 1 && ranked[0].v !== ranked.at(-1)!.v
      ? [h('div', { class: 'chips' }, chip('Highest', ranked[0]), chip('Lowest', ranked.at(-1)!))]
      : []),
  );
}

let compareKey = '',
  metricKey = '';
function renderWorkspace(): void {
  updateCosts();
  const m = app.model!;
  const slash = m.name.lastIndexOf('/');
  modelName.replaceChildren(slash > 0 ? h('small', {}, m.name.slice(0, slash)) : '', h('b', {}, m.name.slice(slash + 1)));
  modelName.title = m.entry.location;
  errorBar.hidden = !app.error;
  errorBar.replaceChildren(
    app.error,
    h('button', { class: 'icon-btn', 'aria-label': 'Dismiss', onclick: () => app.set({ error: '' }) }, icon('close')),
  );
  if (search.value !== app.filter) search.value = app.filter;

  const others = app.entries.filter(e => e !== m.entry),
    ck = [m.entry.id, ...others.map(e => e.id)].join();
  if (ck !== compareKey) {
    compareKey = ck;
    compareSelect.replaceChildren(
      h('option', { value: '' }, others.length ? 'Compare with…' : 'No other model open'),
      ...others.map(e => h('option', { value: e.id }, `${e.name} (${bytes(e.bytes)})`)),
    );
  }
  if (document.activeElement !== compareSelect || !app.error)
    compareSelect.value = app.other?.entry.id ?? (app.error ? '' : compareSelect.value);

  const offered = app.metrics.filter(x => !x.cost || typeof app.costs !== 'string'),
    mk = offered.map(x => x.id).join();
  if (mk !== metricKey) {
    metricKey = mk;
    metricSelect.replaceChildren(...offered.map(x => h('option', { value: x.id }, x.label)), h('option', { value: 'dtype' }, 'Data type'));
  }
  metricSelect.value = app.metricId;
  for (const b of tabs.children) b.setAttribute('aria-current', String(!app.open && (b as HTMLElement).dataset.view === app.view));
  const urgent = app.findings.filter(f => f.severity !== 'info').length,
    badge = tabs.querySelector<HTMLElement>('[data-view=findings] .badge')!;
  badge.hidden = !urgent;
  badge.textContent = String(urgent);

  const colors = !app.open && (app.view === 'atlas' || app.view === 'map' || app.view === 'depth');
  rail.hidden = !colors;
  lensHead.hidden = !colors;
  lensHead.classList.toggle('wide', app.view === 'depth');
  if (colors) {
    renderRail();
    renderLensHead();
  }

  if (tensorView && (tensorView.tensor !== app.open || tensorView.stale())) {
    tensorView.destroy();
    tensorView = null;
  }
  if (app.open && !tensorView) {
    if (app.open.kind === 'opaque' || !cells(app.open)) app.open = null;
    else tensorView = new TensorView(app.open);
  }
  const current = tensorView ?? views[app.view];
  const versus = !app.open && app.view === 'versus';
  whatIf.hidden = !(colors && app.metric?.cost) && !(versus && app.other);
  if (!whatIf.hidden) renderWhatIf(versus);
  panel.hidden = versus;
  if (stageHost.firstChild !== current.el) {
    tooltip(null);
    stageHost.replaceChildren(current.el);
  }
  current.render();
  if (colors) renderLegend(views.atlas.spread);
  renderPanel(panel);

  const p = app.progress;
  progress.hidden = !p;
  if (p) {
    (progress.firstChild as HTMLElement).style.width = `${p.total ? (p.done / p.total) * 100 : 0}%`;
    progress.lastChild!.textContent = `${p.label} ${bytes(p.done)} of ${bytes(p.total)}`;
  }
}

function exportAs(kind: string): void {
  const m = app.model;
  if (!m || !kind) return;
  const name = (app.open ? `${m.name}-${app.open.name}` : m.name).replace(/[^\w.-]+/g, '_');
  if (kind === 'png') {
    const src = tensorView ? tensorView.snapshot() : app.view === 'atlas' || app.view === 'map' ? views[app.view].canvas : null;
    if (!src) {
      app.set({ error: 'Images can be exported from the Atlas, the Size view and a tensor.' });
      return;
    }
    const c = document.createElement('canvas'),
      r = devicePixelRatio || 1,
      head = 44 * r;
    c.width = src.width;
    c.height = src.height + head;
    const g = c.getContext('2d')!;
    g.fillStyle = token('--page');
    g.fillRect(0, 0, c.width, c.height);
    g.fillStyle = token('--ink');
    g.font = face(15 * r, 650, true);
    g.fillText(app.open ? `${m.name}: ${app.open.name}` : m.name, 12 * r, 19 * r);
    g.fillStyle = token('--ink-2');
    g.font = face(12 * r, 400, true);
    g.fillText(
      [
        app.open ? '' : app.metric ? `Color: ${app.metric.label}` : 'Color: data type',
        app.compare ? `compared with ${app.compare.model.name}` : '',
        'Weight Atlas',
      ]
        .filter(Boolean)
        .join(' · '),
      12 * r,
      35 * r,
    );
    g.drawImage(src, 0, head);
    c.toBlob(b => {
      if (b) download(`${name}.png`, b);
    });
    return;
  }
  const report = buildReport(m, app.stats, app.compare ? { name: app.compare.model.name, stats: app.compare.diff } : undefined);
  if (kind === 'md') download(`${name}.md`, new Blob([reportMarkdown(report)], { type: 'text/markdown' }));
  else
    download(
      `${name}.json`,
      new Blob([JSON.stringify(report, (_, v) => (v === Infinity ? 'Infinity' : v === -Infinity ? '-Infinity' : v), 2)], {
        type: 'application/json',
      }),
    );
}

// ---- sections ----
const pages = { hardware: new HardwareView(), speed: new SpeedView(), server: new ServerView() };
const SECTIONS: [Section, string][] = [
  ['models', 'Models'],
  ['hardware', 'Hardware'],
  ['speed', 'Roofline'],
  ['server', 'Serving'],
];
const nav = h(
  'nav',
  { class: 'sections', 'aria-label': 'Sections' },
  h('span', { class: 'brand', title: 'Weight Atlas' }, logo()),
  SECTIONS.map(([id, label]) => h('button', { 'data-section': id, onclick: () => app.set({ section: id }) }, icon(id), label)),
  h('span', { class: 'spacer' }),
  themeButton(),
);
const pageError = h('div', { class: 'error', role: 'alert', hidden: true }),
  pageHost = h('div', { class: 'page-host' }),
  page = h('div', { class: 'workspace' }, pageError, pageHost);
const content = h('div', { class: 'content' });
root.append(h('div', { class: 'shell' }, nav, content));

document.addEventListener('keydown', e => {
  if (app.section !== 'models') return;
  const typing = (e.target as Element).closest?.('input, select, textarea');
  if (e.key === 'Escape') {
    if (typing) (e.target as HTMLElement).blur();
    else if (app.open) app.set({ open: null });
    else if (app.selected) app.set({ selected: null });
  } else if (!typing && !e.metaKey && !e.ctrlKey && !e.altKey) {
    if (e.key === '/' && app.model) {
      e.preventDefault();
      search.focus();
    }
    const step = e.key === '[' ? -1 : e.key === ']' ? 1 : 0,
      next = step && tensorView?.neighbour(step);
    if (next) app.set({ open: next, selected: next });
    const i = '123456'.indexOf(e.key);
    if (i >= 0 && app.model) app.set({ view: TABS[i][0], open: null });
  }
});

// ---- address bar: keeps model, comparison, view and tensor across reloads ----
let restoring = true;
function writeHash(): void {
  if (restoring || newLink()) return;
  const q = new URLSearchParams();
  if (app.section !== 'models') q.set('p', app.section);
  if (app.model) {
    q.set('m', app.model.entry.id);
    q.set('v', app.view);
    q.set('c', app.metricId);
    if (app.scale !== 'row') q.set('s', app.scale);
    if (app.other) q.set('with', app.other.entry.id);
    if (app.selected) q.set('t', app.selected.name);
    if (app.open) q.set('open', '1');
  }
  const hash = q.size ? `#${q}` : '';
  if (hash !== location.hash) history.replaceState(null, '', hash || location.pathname + location.search);
}
async function restore(): Promise<void> {
  const q = new URLSearchParams(location.hash.slice(1)),
    id = q.get('m'),
    section = q.get('p') as Section;
  if (section in pages) app.set({ section });
  const entry = app.entries.find((e: ModelEntry) => e.id === id);
  if (!entry) return;
  await app.openModel(entry);
  const other = app.entries.find(e => e.id === q.get('with'));
  if (other) void app.setCompare(other).then(() => {});
  const t = app.model?.byName.get(q.get('t') ?? '') ?? null,
    v = q.get('v') as View;
  app.set({ view: v in views ? v : app.view, selected: t, open: q.has('open') ? t : null });
  if (q.get('s') === 'model') app.set({ scale: 'model' });
  const c = q.get('c');
  if ((c && app.metrics.some(m => m.id === c)) || c === 'dtype') app.set({ metricId: c! });
}

let portrayed = '';
app.on(() => {
  const s = app.section,
    now = s !== 'models' ? page : app.model ? workspace : home;
  if (content.firstChild !== now) {
    tooltip(null);
    content.replaceChildren(now);
  }
  for (const b of nav.querySelectorAll<HTMLElement>('[data-section]'))
    b.setAttribute('aria-current', b.dataset.section === s ? 'page' : 'false');
  document.title = [s !== 'models' ? SECTIONS.find(x => x[0] === s)![1] : app.model?.name, 'Weight Atlas'].filter(Boolean).join(' · ');
  if (s !== 'models') {
    pageError.hidden = !app.error;
    pageError.replaceChildren(
      app.error,
      h('button', { class: 'icon-btn', 'aria-label': 'Dismiss', onclick: () => app.set({ error: '' }) }, icon('close')),
    );
    if (pageHost.firstChild !== pages[s].el) pageHost.replaceChildren(pages[s].el);
    pages[s].render();
  } else if (app.model) renderWorkspace();
  else renderHome();
  const done = app.scanned ? app.model : null,
    key = done ? portraitKey(done.entry) : '',
    shown = `${key}|${done?.fingerprint}`;
  if (done && shown !== portrayed) {
    portrayed = shown;
    const p = views.atlas.portrait(280, 80);
    try {
      if (p) localStorage.setItem(key, `${done.fingerprint}\n${p}`);
    } catch {
      /* storage full: the list simply shows no picture */
    }
  }
  writeHash();
});
// Canvas text is measured once, so the typeface must be ready before the first drawing.
await Promise.race([
  Promise.all([400, 500, 600, 700].map(w => document.fonts.load(face(12, w)))).catch(() => {
    /* system font instead */
  }),
  new Promise(r => setTimeout(r, 800)),
]);
app.changed();

// When started through the command line, the server lists the files it found.
const listed = await fetch('/api/files', { headers: auth() })
  .then(r => {
    if (r.status === 401) app.set({ error: NO_ACCESS });
    return r.ok && r.headers.get('content-type')?.includes('json') ? (r.json() as Promise<FoundFile[]>) : [];
  })
  .catch(() => []);
if (listed.length) app.addFiles(listed);
await restore();
restoring = false;
