import { findFindings, type Finding } from './findings.ts';
import { bytes, count, db, pct } from './format.ts';
import type { Model } from './model.ts';
import type { DiffStats, Stats } from './scan.ts';

export interface Report {
  tool: string;
  model: { name: string; files: string[]; params: number; bytes: number; dtypes: Record<string, number> };
  baseline?: string;
  findings: Finding[];
  tensors: Record<string, unknown>[];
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
    `${count(r.model.params)} parameters, ${bytes(r.model.bytes)} in ${r.model.files.length} file(s).`,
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
    const d = r.tensors.filter(t => t.diff).map(t => ({ name: t.name as string, ...(t.diff as DiffStats) }));
    lines.push(`## Largest changes against ${r.baseline}`, '', '| Tensor | Relative change | SQNR |', '|---|---:|---:|');
    for (const t of d.sort((a, b) => b.relative - a.relative).slice(0, 20))
      lines.push(`| \`${t.name}\` | ${pct(t.relative)} | ${db(t.sqnr)} |`);
    lines.push('');
  }
  return lines.join('\n');
}
