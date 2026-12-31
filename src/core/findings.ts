/** Automatic checks: turns statistics into a short ranked list of things worth a look. */
import { bytes, num, pct, plural } from './format.ts';
import { isDecoded, isWeights } from './metrics.ts';
import { cells, type Model, type Tensor } from './model.ts';
import type { Stats } from './scan.ts';

export type Severity = 'critical' | 'warning' | 'info';
export interface FindingItem {
  tensor?: string;
  detail: string;
}
export interface Finding {
  id: string;
  severity: Severity;
  title: string;
  why: string;
  items: FindingItem[];
}

const RANK: Record<Severity, number> = { critical: 0, warning: 1, info: 2 };

export const median = (v: number[]): number => {
  const s = [...v].sort((a, b) => a - b),
    m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
};

export function findFindings(model: Model, stats: Map<string, Stats>, unread: Map<string, string> = new Map()): Finding[] {
  const out: Finding[] = [];
  const pairs = model.tensors.flatMap(t => {
    const s = stats.get(t.name);
    return s ? [{ t, s }] : [];
  });
  const weights = pairs.filter(p => isWeights(p.t)),
    // Without its scale, a weight is just as broken.
    decoded = pairs.filter(p => isDecoded(p.t)),
    opaque = model.tensors.filter(t => t.kind === 'opaque');
  const add = (id: string, severity: Severity, title: (n: number) => string, why: string, items: FindingItem[]) => {
    if (items.length) out.push({ id, severity, title: title(items.length), why, items });
  };
  const pick = (test: (s: Stats, t: Tensor) => boolean, detail: (s: Stats, t: Tensor) => string, from = weights) =>
    from.filter(p => test(p.s, p.t)).map(p => ({ tensor: p.t.name, detail: detail(p.s, p.t) }));

  add(
    'files',
    'critical',
    n => plural(n, 'file problem'),
    'Files do not match their safetensors header or shard index. The checkpoint may be incomplete or corrupt.',
    model.issues.filter(x => !x.includes('unused bytes')).map(detail => ({ detail })),
  );
  add(
    'unread',
    'critical',
    n => `${plural(n, 'tensor')} could not be read`,
    'These tensors were not checked, so the other findings are incomplete. Reopen the model to try again.',
    [...unread].map(([tensor, detail]) => ({ tensor, detail })),
  );
  add(
    'unchecked',
    'info',
    n => `${plural(n, 'tensor')} not checked, ${pct(opaque.reduce((n, t) => n + t.bytes, 0) / model.bytes)} of the model`,
    'Their values are unknown, because their format cannot be decoded yet. The other findings do not cover them.',
    opaque.map(t => ({ tensor: t.name, detail: `${t.dtype}, ${bytes(t.bytes)}` })),
  );
  add(
    'index',
    'info',
    () => 'The index is out of date',
    'It names files that do not exist, but their tensors are in other files. vLLM still looks for these files and stops with an error. Without the index, it loads the files that are there.',
    model.outdated.map(detail => ({ detail })),
  );
  add(
    'padding',
    'info',
    () => 'Unused bytes in the file',
    'Harmless, but the space is wasted.',
    model.issues.filter(x => x.includes('unused bytes')).map(detail => ({ detail })),
  );

  add(
    'nonfinite',
    'critical',
    n => `NaN or infinity in ${plural(n, 'tensor')}`,
    'One non-finite weight usually propagates NaN to all logits.',
    pick(
      s => s.nan + s.inf > 0,
      s =>
        [s.nan && `${s.nan.toLocaleString('en-US')} NaN`, s.inf && `${s.inf.toLocaleString('en-US')} infinite`].filter(Boolean).join(', '),
      decoded,
    ),
  );

  add(
    'zero',
    'warning',
    n => `${plural(n, 'tensor')} entirely zero`,
    'Expected for freshly initialized biases and LoRA B matrices. In a trained checkpoint it often means a failed save or an unused module.',
    pick(
      (s, t) => s.zeros === s.count && s.count > 0 && cells(t) > 1,
      (_, t) => t.shape.join(' × '),
      decoded,
    ),
  );

  add(
    'constant',
    'info',
    n => `${plural(n, 'tensor')} constant`,
    'Every value is the same, so this tensor probably never trained.',
    pick(
      (s, t) => s.min === s.max && s.min !== 0 && s.nan + s.inf === 0 && cells(t) > 1,
      s => `all values ${num(s.min)}`,
    ),
  );

  add(
    'dead',
    'warning',
    n => `Zero rows or columns in ${plural(n, 'tensor')}`,
    'Dead units, from structured pruning, padding or a partly written tensor.',
    pick(
      (s, t) => s.zeros < s.count && s.deadRows + s.deadCols > 0 && !/embed|wte|lm_head/.test(t.name),
      (s, t) =>
        [
          s.deadRows && `${plural(s.deadRows, 'row')} of ${t.rows.toLocaleString('en-US')}`,
          s.deadCols && `${plural(s.deadCols, 'column')} of ${t.cols.toLocaleString('en-US')}`,
        ]
          .filter(Boolean)
          .join(', '),
    ),
  );

  const extreme = weights
    .filter(({ t, s }) => t.rows > 1 && s.absMax / s.rms > 60)
    .sort((a, b) => b.s.absMax / b.s.rms - a.s.absMax / a.s.rms);
  add(
    'outliers',
    'warning',
    n => `Extreme outliers in ${plural(n, 'tensor')}`,
    'max |w| is over 60× the RMS. Per-tensor and per-channel quantization will lose precision here.',
    extreme.map(({ t, s }) => ({ tensor: t.name, detail: `max is ${num(s.absMax / s.rms)}× the RMS` })),
  );

  const cols = weights.filter(({ s }) => s.colPeak > 8).sort((a, b) => b.s.colPeak - a.s.colPeak);
  const shared = new Map<string, number>();
  for (const { t, s } of cols) {
    const k = `${s.colPeakIndex}/${t.cols}`;
    shared.set(k, (shared.get(k) ?? 0) + 1);
  }
  const top = [...shared].sort((a, b) => b[1] - a[1])[0];
  add(
    'columns',
    'info',
    n => `Column outliers in ${plural(n, 'tensor')}`,
    top && top[1] >= 3
      ? `One input dimension has over 8× the median column RMS. Column ${top[0].split('/')[0]} leads in ${top[1]} of them, which points to a shared outlier feature dimension.`
      : 'One input dimension has over 8× the median column RMS. Activation-aware quantization such as AWQ helps here.',
    cols.map(({ t, s }) => ({ tensor: t.name, detail: `column ${s.colPeakIndex} at ${num(s.colPeak)}× the median` })),
  );

  add(
    'layers',
    'info',
    n => `${plural(n, 'tensor')} with outlier RMS across layers`,
    'RMS is far from the median of the same tensor in other blocks. Common in the first and last block, sometimes a training problem.',
    layerOutliers(weights),
  );

  const dup = new Map<string, Tensor[]>();
  for (const { t, s } of pairs) {
    if (!s.hash || !t.params || t.params < 1024 || s.min === s.max) continue;
    const k = `${t.dtype}|${t.shape}|${s.hash}`;
    dup.set(k, [...(dup.get(k) ?? []), t]);
  }
  add(
    'duplicates',
    'info',
    n => `${plural(n, 'group')} of duplicate tensors`,
    'Identical bytes stored more than once, usually an lm_head tied to embed_tokens. Dropping the copy saves the space.',
    [...dup.values()]
      .filter(g => g.length > 1)
      .map(g => ({
        tensor: g[0].name,
        detail: `same as ${g
          .slice(1, 3)
          .map(t => t.name)
          .join(', ')}${g.length > 3 ? ` and ${g.length - 3} more` : ''} (${bytes(g[0].bytes * (g.length - 1))} extra)`,
      })),
  );

  const wide = weights.filter(({ s, t }) => s.fitsBf16 && cells(t) >= 1024 && s.min !== s.max);
  if (wide.length) {
    const saved = wide.reduce((a, { t }) => a + t.bytes / 2, 0);
    add(
      'width',
      'info',
      n => `${plural(n, 'F32 tensor')} losslessly representable in BF16`,
      `The low 16 mantissa bits are all zero, so casting to BF16 is lossless and saves ${bytes(saved)}.`,
      wide.map(({ t }) => ({ tensor: t.name, detail: bytes(t.bytes) })),
    );
  }

  add(
    'subnormal',
    'info',
    n => `Subnormal values in ${plural(n, 'tensor')}`,
    'Denormals are flushed to zero on some hardware and slow on others.',
    pick(
      (s, t) => s.subnormal / s.count > 1e-4 && cells(t) > 1024,
      s => pct(s.subnormal / s.count),
    ),
  );

  return out.sort((a, b) => RANK[a.severity] - RANK[b.severity]);
}

function layerOutliers(weights: { t: Tensor; s: Stats }[]): FindingItem[] {
  const roles = new Map<string, { t: Tensor; s: Stats }[]>();
  for (const p of weights) {
    if (p.t.layer < 0 || !(p.s.rms > 0)) continue;
    const k = `${p.t.stack}|${p.t.role}|${p.t.shape}`;
    roles.set(k, [...(roles.get(k) ?? []), p]);
  }
  const out: { r: number; item: FindingItem }[] = [];
  for (const g of roles.values()) {
    if (g.length < 6) continue;
    const logs = g.map(p => Math.log(p.s.rms)),
      mid = median(logs);
    const spread = 1.4826 * median(logs.map(x => Math.abs(x - mid)));
    g.forEach((p, i) => {
      const off = Math.abs(logs[i] - mid);
      if (off > Math.log(2) && off > 5 * spread) {
        out.push({ r: off, item: { tensor: p.t.name, detail: `RMS is ${num(Math.exp(logs[i] - mid))}× the median across layers` } });
      }
    });
  }
  return out.sort((a, b) => b.r - a.r).map(x => x.item);
}
