/** The right-hand panel: model summary, or everything known about the selected tensor. */
import { linearLayers } from '../core/cost.ts';
import { bytes, count, db, num, pct, shape } from '../core/format.ts';
import { isWeights, METRICS } from '../core/metrics.ts';
import { cells, type Scale, type Tensor } from '../core/model.ts';
import { cacheBits, cacheBytes, loadedParams, type Shape } from '../core/perf.ts';
import { byChange } from '../core/report.ts';
import { identical } from '../core/scan.ts';
import { MAX_SIDE, type Spectrum } from '../core/spectrum.ts';
import { COMPONENTS, componentOf } from '../core/structure.ts';
import { app } from './app.ts';
import { componentColor, css, DTYPES, dtypeColor, dtypeLabel } from './color.ts';
import { exponents, histogram, lineChart, spectrumChart, standing } from './charts.ts';
import { h, icon, rows } from './dom.ts';
import { seg } from './rail.ts';
import { loadNow, shapeNow } from './scenario.ts';

const section = (title: string, ...body: (Node | string | null | false)[]) => h('section', {}, h('h3', {}, title), ...body);
const note = (s: string) => h('p', { class: 'muted' }, s);

let logCounts = true;
const spectra = new Map<string, Spectrum | string>();
const plan = { bits: '4' as '16' | '8' | '4', context: 13 };

let shown: Tensor | null = null;

export function renderPanel(el: HTMLElement): void {
  // Redrawing under a slider would drop the drag.
  if (el.querySelector('input[type=range]:active')) return;
  const top = shown === app.selected ? el.scrollTop : 0;
  shown = app.selected;
  el.replaceChildren(...(app.selected ? tensorPanel(app.selected) : modelPanel()));
  el.scrollTop = top;
}

/** Shares of a whole as one bar with a labelled list. */
function shares(items: { label: string; color: string; value: number; text: string }[]): HTMLElement {
  const total = items.reduce((s, i) => s + i.value, 0);
  return h(
    'div',
    {},
    h(
      'div',
      { class: 'stack' },
      items.map(i => h('span', { style: `flex:${i.value / total};background:${i.color}`, title: i.label })),
    ),
    h(
      'div',
      { class: 'list' },
      items.map(i =>
        h(
          'div',
          {},
          h('span', {}, h('i', { class: 'swatch', style: `background:${i.color}` }), i.label),
          h('span', { class: 'num' }, h('span', { class: 'muted' }, i.text), pct(Number((i.value / total).toPrecision(2)))),
        ),
      ),
    ),
  );
}

function modelPanel(): Node[] {
  const m = app.model!,
    conf = m.config?.text_config ?? m.config,
    c = app.compare;
  const arch = m.config?.architectures?.[0] ?? m.config?.model_type;
  const s = shapeNow(m),
    // Without a supported architecture, this also counts layers for speculative decoding.
    layers = typeof s === 'string' ? (app.structure.stacks[0]?.layers ?? 0) : s.layers;
  const facts: [string, unknown][] = [
    ['Architecture', arch],
    ['Layers', layers || null],
    ['Hidden size', conf?.hidden_size ?? conf?.n_embd],
    ['Attention heads', conf?.num_attention_heads ?? conf?.n_head],
    ['KV heads', conf?.num_key_value_heads],
    ['Intermediate size', conf?.intermediate_size],
    ['Vocabulary size', conf?.vocab_size],
    ['Tensors', m.tensors.length],
    ['Files', m.entry.files.length],
  ];
  const out: Node[] = [
    h(
      'section',
      { class: 'hero' },
      h(
        'div',
        { class: 'figures' },
        h('div', {}, h('b', {}, m.params === null ? '–' : count(m.params)), h('span', {}, 'parameters')),
        h('div', {}, h('b', {}, bytes(m.bytes)), h('span', {}, 'on disk')),
      ),
      m.params === null ? note('Some weights are packed in a way that is not supported, so their number is unknown.') : null,
    ),
  ];

  if (app.scanned) {
    const counts = (s: string) => app.findings.filter(f => f.severity === s).length;
    const lead = app.findings.slice(0, 3);
    out.push(
      section(
        'Findings',
        ...(lead.length
          ? [
              ...lead.map(f =>
                h(
                  'button',
                  { class: 'row-btn lead', onclick: () => app.set({ view: 'findings', open: null }) },
                  h('span', { class: `sev ${f.severity}` }, icon(f.severity)),
                  h('span', {}, f.title),
                ),
              ),
              app.findings.length > 3
                ? h(
                    'button',
                    { class: 'link', onclick: () => app.set({ view: 'findings', open: null }) },
                    `All ${app.findings.length} findings`,
                  )
                : null,
            ]
          : [h('span', { class: 'sev ok' }, icon('ok'), 'No issues found')]),
        counts('critical') ? note('Critical findings usually break inference.') : null,
      ),
    );
  }
  if (c) {
    const d = [...c.diff],
      same = d.filter(x => identical(x[1])).length,
      changed = d.filter(x => x[1].changed > 0).length,
      open = d.length - same - changed;
    out.push(
      section(
        `Compared with ${c.model.name}`,
        rows([
          ['Tensors matched', `${c.pairs.size} of ${m.tensors.length}`],
          ['Identical', String(same)],
          ['Changed', String(changed)],
          ...(open ? [['Unknown because of NaN or ∞', String(open)] as [string, string]] : []),
        ]),
        h('h4', { class: 'sub' }, 'Changed most'),
        h(
          'div',
          { class: 'list' },
          byChange(d)
            .slice(0, 5)
            .map(([n, x]) => link(m.byName.get(n)!, pct(x.relative))),
        ),
      ),
    );
  }

  const parts = new Map<string, number>(),
    types = new Map<string, number>();
  for (const t of m.tensors) {
    const k = componentOf(t);
    parts.set(k, (parts.get(k) ?? 0) + (t.params ?? 0));
    types.set(dtypeLabel(t.dtype), (types.get(dtypeLabel(t.dtype)) ?? 0) + t.bytes);
  }
  if (m.params !== null)
    out.push(
      section(
        'Parameters by component',
        shares(
          COMPONENTS.filter(x => parts.get(x.id)).map(x => ({
            label: x.label,
            color: componentColor(x.id),
            value: parts.get(x.id)!,
            text: count(parts.get(x.id)!),
          })),
        ),
      ),
    );
  const loaded = loadedParams(m, s);
  if (loaded !== null) out.push(memory(loaded, s));
  const order = DTYPES.filter(d => types.has(d.label));
  out.push(
    section(
      'Dtype',
      order.length > 1
        ? shares(
            order.map(d => ({
              label: d.label,
              color: css(dtypeColor(m.tensors.find(t => dtypeLabel(t.dtype) === d.label)!.dtype)),
              value: types.get(d.label)!,
              text: bytes(types.get(d.label)!),
            })),
          )
        : h('p', {}, `All ${order[0].label}`),
    ),
  );
  out.push(
    section(
      'Architecture',
      rows(
        facts
          .filter(f => f[1] !== null && f[1] !== undefined)
          .map(([k, v]) => [k, typeof v === 'number' ? v.toLocaleString('en-US') : String(v)]),
      ),
    ),
  );
  const meta = Object.entries(m.metadata);
  if (meta.length) out.push(section('File metadata', rows(meta.slice(0, 12).map(([k, v]) => [k, String(v).slice(0, 160)]))));
  return out;
}

function cacheText(s: Shape): string {
  const bits = cacheBits(s, loadNow().cache);
  return bits === null ? 'KV cache with the precision of the published model' : `${bits}-bit KV cache`;
}

/** Weights plus key-value cache for a chosen precision and context length. Without a shape, only the weights are known. */
function memory(params: number, s: Shape | string): HTMLElement {
  const limit = typeof s === 'string' ? Infinity : s.maxContext,
    max = Math.max(7, Math.min(20, Math.ceil(Math.log2(limit)))),
    short = typeof s === 'string' ? [] : s.windows.filter(Number.isFinite);
  const result = h('div', { class: 'memory' });
  const slider = h('input', {
    type: 'range',
    min: '7',
    max: String(max),
    step: '1',
    value: Math.min(plan.context, max),
    'aria-label': 'Context length',
    oninput: () => {
      plan.context = Number(slider.value);
      draw();
    },
  });
  const ctx = h('span', { class: 'num' });
  const draw = () => {
    const tokens = Math.min(2 ** Number(slider.value), limit),
      w = (params * Number(plan.bits)) / 8,
      kv = typeof s === 'string' ? 0 : cacheBytes(s, tokens, loadNow().cache);
    ctx.textContent = `${tokens.toLocaleString('en-US')} tokens`;
    result.replaceChildren(
      h('div', { class: 'mem-total' }, h('b', {}, bytes(w + kv)), h('span', { class: 'muted' }, kv ? 'weights + KV cache' : 'weights')),
      ...(kv
        ? [
            h(
              'div',
              { class: 'stack' },
              h('span', { class: 'm-w', style: `flex:${w}` }),
              h('span', { class: 'm-kv', style: `flex:${kv}` }),
            ),
            h(
              'div',
              { class: 'list' },
              h('div', {}, h('span', {}, h('i', { class: 'swatch m-w' }), 'Weights'), h('span', { class: 'num' }, bytes(w))),
              h('div', {}, h('span', {}, h('i', { class: 'swatch m-kv' }), 'KV cache'), h('span', { class: 'num' }, bytes(kv))),
            ),
          ]
        : []),
    );
  };
  const bits = h('div');
  const pick = () =>
    bits.replaceChildren(
      seg(
        'Weight precision',
        plan.bits,
        [
          ['16', '16-bit'],
          ['8', '8-bit'],
          ['4', '4-bit'],
        ],
        v => {
          plan.bits = v;
          pick();
          draw();
        },
      ),
    );
  pick();
  draw();
  return section(
    'Inference memory',
    bits,
    typeof s === 'string' ? null : h('label', { class: 'slider' }, h('span', {}, 'Context length', ctx), slider),
    result,
    note(
      `${
        typeof s === 'string'
          ? `No estimate of the KV cache. ${s}`
          : `One sequence, ${cacheText(s)}.${short.length ? ` ${short.length} of ${s.layers} layers have a sliding window of ${short[0].toLocaleString('en-US')} tokens.` : ''}${linearLayers(s) ? ` ${linearLayers(s)} of ${s.layers} layers have linear attention. What they keep has the same size for any context length.` : ''}`
      } Excludes quantization scales, activations and runtime overhead.`,
    ),
    typeof s !== 'string' && s.spare.copy ? note('lm_head is tied to embed_tokens, so it is counted once.') : null,
    typeof s !== 'string' && s.spare.draft
      ? note(`The files hold ${count(s.spare.draft)} more parameters for speculative decoding. Engines load them only if you turn it on.`)
      : null,
    typeof s !== 'string' && s.spare.table
      ? note(
          `The files hold ${count(s.spare.table)} more parameters in lookup tables. Each token needs only a few of their rows, so engines can keep them in main memory.`,
        )
      : null,
  );
}

const readTotal = () => (typeof app.costs === 'string' ? NaN : [...app.costs.values()].reduce((a, c) => a + c.read, 0));

const link = (t: Tensor, value: string) =>
  h(
    'button',
    { class: 'row-btn', onclick: () => app.set({ selected: t }) },
    h('span', { class: 'name', title: t.name }, h('bdi', {}, t.name.replace(/\.weight$/, ''))),
    h('span', { class: 'num' }, value),
  );

function tensorPanel(t: Tensor): Node[] {
  const s = app.stats.get(t.name),
    d = app.compare?.diff.get(t.name),
    c = app.compare;
  const short = t.name.replace(/\.weight$/, '').split('.'),
    comp = componentOf(t);
  const out: Node[] = [
    h(
      'section',
      { class: 'hero' },
      h(
        'div',
        { class: 'tensor-head' },
        h(
          'h2',
          { title: t.name },
          h(
            'small',
            {},
            short.slice(0, -1).flatMap(p => [`${p}.`, h('wbr')]),
          ),
          short.at(-1)!,
        ),
        h(
          'button',
          {
            class: 'icon-btn',
            'aria-label': 'Clear selection',
            title: 'Clear selection',
            onclick: () => app.set({ selected: null, open: null }),
          },
          icon('close'),
        ),
      ),
      h(
        'div',
        { class: 'tags' },
        h('span', {}, h('i', { class: 'swatch', style: `background:${componentColor(comp)}` }), COMPONENTS.find(x => x.id === comp)!.label),
        h('span', {}, t.dtype),
        h('span', {}, shape(t.shape)),
        h('span', {}, bytes(t.bytes)),
      ),
      app.open || t.kind === 'opaque' ? null : h('button', { class: 'primary', onclick: () => app.set({ open: t }) }, 'Look inside'),
    ),
  ];

  const mine = app.findings.flatMap(f => f.items.filter(i => i.tensor === t.name).map(i => ({ f, i })));
  if (mine.length)
    out.push(
      section(
        'Findings',
        ...mine.map(({ f, i }) =>
          h(
            'div',
            { class: 'finding-line' },
            h('span', { class: `sev ${f.severity}` }, icon(f.severity)),
            h('div', {}, i.detail, h('div', { class: 'muted' }, f.why)),
          ),
        ),
      ),
    );

  if (d)
    out.push(
      section(
        `Change to ${c!.model.name}`,
        identical(d)
          ? note('All values are equal.')
          : rows([
              ['Relative change', pct(d.relative)],
              ['SQNR', db(d.sqnr)],
              ['Cosine similarity', d.cosine > 0.9999 && d.cosine < 1 ? `1 − ${num(1 - d.cosine)}` : num(d.cosine, 5)],
              ['Max |Δw|', num(d.maxDelta)],
              ['Values changed', pct(d.changed)],
              ...(d.skipped ? [['Skipped (NaN or ∞)', d.skipped.toLocaleString('en-US')] as [string, string]] : []),
            ]),
      ),
    );
  else if (c && !c.pairs.has(t.name)) out.push(section(`Change to ${c.model.name}`, note('No tensor with this name and shape there.')));

  const cost = typeof app.costs === 'string' ? undefined : app.costs.get(t.name);
  if (cost)
    out.push(
      section(
        'Per decode step',
        cost.read
          ? rows([
              ['Memory traffic', bytes(cost.read)],
              ...(cost.readCache ? [['of which KV cache', bytes(cost.readCache)] as [string, string]] : []),
              ['FLOPs', METRICS.find(m => m.id === 'ops')!.format(cost.ops)],
              ['Share of total traffic', pct(Number((cost.read / readTotal()).toPrecision(2)))],
            ])
          : note('Embedding lookup: one row per token, so it occupies memory but adds almost no traffic.'),
      ),
    );

  if (t.kind === 'opaque') {
    out.push(section('Values', note(`${t.undecoded} Only the size is shown.`)));
    return out;
  }
  if (!s) {
    out.push(section('Values', note(!app.scanned ? 'Scanning…' : 'No statistics for this tensor.')));
    return out;
  }

  out.push(
    section(
      'Distribution',
      Number.isNaN(s.min) ? note('No finite values.') : histogram(s, logCounts),
      h(
        'div',
        { class: 'chart-foot' },
        seg(
          'Count axis',
          logCounts ? 'log' : 'linear',
          [
            ['log', 'Log'],
            ['linear', 'Linear'],
          ],
          v => {
            logCounts = v === 'log';
            app.changed();
          },
        ),
        h('span', { class: 'keys' }, h('span', {}, h('i', { class: 'k-normal' }), 'Gaussian, same σ')),
      ),
      rows([
        ['Mean', num(s.mean)],
        ['Std', num(s.std)],
        ['Range', `${num(s.min)} to ${num(s.max)}`],
        ['Zeros', pct(s.zeros / s.count)],
        ...(s.nan ? [['NaN', s.nan.toLocaleString('en-US')] as [string, string]] : []),
        ...(s.inf ? [['Infinite', s.inf.toLocaleString('en-US')] as [string, string]] : []),
      ]),
    ),
  );

  // Where this tensor stands among all weight matrices, metric by metric.
  if (isWeights(t) && t.rows > 1) {
    const peers = app.model!.tensors.filter(x => isWeights(x) && x.rows > 1);
    const bars = METRICS.filter(m => ['rms', 'peak', 'kurtosis', 'q8', 'q4'].includes(m.id))
      .map(m =>
        standing(
          m,
          peers.map(p => app.value(p, m)),
          app.value(t, m),
        ),
      )
      .filter(x => x !== null);
    if (bars.length && peers.length > 4)
      out.push(
        section(
          'Compared with other matrices',
          ...bars,
          note('Each tick is one matrix. Int4 and int8 SQNR are simulated on weights only; 6 dB is about one bit.'),
        ),
      );
  }

  const peers = t.layer < 0 ? [] : app.model!.tensors.filter(x => x.role === t.role && x.stack === t.stack && !/\*/.test(x.role));
  const m = app.metric;
  // Lenses for weights have no value for scales and other data.
  if (m && peers.length > 2 && peers.some(p => !Number.isNaN(app.value(p))))
    out.push(
      section(
        `${m.label} by layer`,
        lineChart(
          peers.map(p => ({
            x: p.layer,
            y: app.value(p),
            tip: `Layer ${p.layer}: ${m.format(app.value(p))}`,
            mark: p === t,
            onclick: () => app.set({ selected: p, ...(app.open ? { open: p } : {}) }),
          })),
          { format: m.format, xLabel: x => `layer ${x}`, label: `${m.label} by layer` },
        ),
      ),
    );

  if (isWeights(t)) out.push(section('Dynamic range by format', exponents(s)));
  if (isWeights(t) && Math.min(t.rows, t.cols) >= 8) out.push(spectrumSection(t));
  out.push(
    section(
      'Location',
      rows([
        ['File', t.shard],
        ['Matrix view', `${t.rows.toLocaleString('en-US')} × ${t.cols.toLocaleString('en-US')}`],
        ...(t.ref.scale ? [['Scale', scaleText(t, t.ref.scale)] as [string, string]] : []),
      ]),
    ),
  );
  return out;
}

/** The weights are the stored numbers times this. */
const scaleText = (t: Tensor, { rows, cols }: Scale): string =>
  rows >= t.rows && cols >= t.cols
    ? 'one for the whole matrix'
    : rows === 1 && cols >= t.cols
      ? 'one for each row'
      : `one for ${rows} × ${cols} weights`;

function spectrumSection(t: Tensor): HTMLElement {
  const other = app.compare?.pairs.get(t.name),
    changed = app.compare?.diff.get(t.name)?.changed;
  const block = (label: string, b: Tensor | null) => {
    const key = `${app.model!.fingerprint}|${b ? app.compare!.model.fingerprint : ''}|${t.name}`,
      s = spectra.get(key);
    if (typeof s === 'string') return note(s);
    if (s)
      return h(
        'div',
        { class: 'spectrum' },
        h('h4', {}, label),
        spectrumChart(s),
        rows([
          ['Effective rank', num(s.effectiveRank)],
          ['Rank for 90% energy', `${s.rank90} of ${s.values.length}`],
          ['Above noise', `${s.aboveNoise} of ${s.values.length}`],
          ['Largest singular value', num(s.values[0])],
        ]),
        note(
          'Above noise: random noise has no such direction in more than 99% of all cases. Weak directions next to strong ones can be missing.',
        ),
      );
    return h(
      'button',
      {
        onclick: () => {
          spectra.set(key, 'Computing…');
          app.changed();
          app.pool
            .run({ type: 'spectrum', a: t.ref, b: b?.ref ?? null }, 'detail', true)
            .then(
              r => spectra.set(key, r),
              e => spectra.set(key, `Could not compute: ${e.message}`),
            )
            .finally(() => app.changed());
        },
      },
      `Compute SVD of ${label}`,
    );
  };
  if (Math.min(t.rows, t.cols) > MAX_SIDE) return section('Singular values', note(`Available when the short side is at most ${MAX_SIDE}.`));
  return section(
    'Singular values',
    note(
      other ? 'A low-rank delta is the signature of a merged LoRA adapter.' : 'Singular value spectrum and effective rank of the matrix.',
    ),
    // The number of multiplications, which takes 10 seconds or more.
    cells(t) * Math.min(t.rows, t.cols) > 5e10 ? note('This matrix is large, so it can take a few minutes.') : null,
    h('div', { class: 'buttons' }, block('W', null), other && changed !== 0 ? block('ΔW', other) : null),
  );
}
