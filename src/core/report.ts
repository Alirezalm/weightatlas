import { findFindings, type Finding } from './findings.ts';
import { bytes, db, parameters, pct, plural } from './format.ts';
import type { Model } from './model.ts';
import type { DiffStats, Stats } from './scan.ts';

export interface Report {
  tool: string;
  /** `params` is null when the packing of some weights is unknown. */
  model: { name: string; files: string[]; params: number | null; bytes: number; dtypes: Record<string, number> };
  baseline?: string;
  findings: Finding[];
  tensors: Record<string, unknown>[];
}

/** Largest change first, without the tensors whose change is unknown. */
export const byChange = <T>(all: Iterable<[T, DiffStats]>): [T, DiffStats][] =>
  [...all].filter(x => !Number.isNaN(x[1].relative)).sort((a, b) => b[1].relative - a[1].relative);
/** What a comparison could not cover, or an empty text. */
export function notCompared(all: Iterable<DiffStats>): string {
  const some = [...all].filter(d => d.skipped),
    values = some.reduce((sum, d) => sum + d.skipped, 0);
  return values ? `Not compared, because of NaN or infinity: ${plural(values, 'value')} in ${plural(some.length, 'tensor')}.` : '';
}

export function buildReport(model: Model, stats: Map<string, Stats>, diff?: { name: string; stats: Map<string, DiffStats> }): Report {
  const dtypes: Record<string, number> = {};
  for (const t of model.tensors) dtypes[t.dtype] = (dtypes[t.dtype] ?? 0) + t.bytes;
  return {
    tool: 'weightatlas',
    model: { name: model.name, files: model.entry.files.map(f => f.name), params: model.params, bytes: model.bytes, dtypes },
    baseline: diff?.name,
    findings: findFindings(model, stats),
    tensors: model.tensors.map(t => {
      const s = stats.get(t.name),
        d = diff?.stats.get(t.name);
      const { hist: _h, exponents: _e, thumb: _t, ...rest } = s ?? ({} as Stats);
      const { thumb: _dt, ...delta } = d ?? ({} as DiffStats);
      return {
        name: t.name,
        dtype: t.dtype,
        shape: t.shape,
        params: t.params,
        bytes: t.bytes,
        shard: t.shard,
        stats: s ? rest : null,
        ...(diff ? { diff: d ? delta : null } : {}),
      };
    }),
  };
}

export function reportMarkdown(r: Report): string {
  const lines = [
    `# ${r.model.name}`,
    '',
    `${parameters(r.model.params)}, ${bytes(r.model.bytes)} in ${r.model.files.length} file(s).`,
    '',
    '## Findings',
    '',
  ];
  if (!r.findings.length) lines.push('No issues found.');
  for (const f of r.findings) {
    lines.push(`### ${f.severity.toUpperCase()}: ${f.title}`, '', f.why, '');
    for (const i of f.items.slice(0, 20)) lines.push(`- ${i.tensor ? `\`${i.tensor}\`: ` : ''}${i.detail}`);
    if (f.items.length > 20) lines.push(`- and ${f.items.length - 20} more`);
    lines.push('');
  }
  if (r.baseline) {
    const all = r.tensors.filter(t => t.diff).map(t => [t.name, t.diff] as [string, DiffStats]),
      gaps = notCompared(all.map(x => x[1]));
    lines.push(`## Largest changes against ${r.baseline}`, '', '| Tensor | Relative change | SQNR |', '|---|---:|---:|');
    for (const [name, d] of byChange(all).slice(0, 20)) lines.push(`| \`${name}\` | ${pct(d.relative)} | ${db(d.sqnr)} |`);
    lines.push('');
    if (gaps) lines.push(gaps, '');
  }
  return lines.join('\n');
}
