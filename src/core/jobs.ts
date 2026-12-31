/** The unit of work sent to a worker, shared by the browser and the CLI. */
import type { TensorRef } from './model.ts';
import { diffMarginals, scanDiff, scanTensor, type DiffStats, type Marginals, type Stats } from './scan.ts';
import { computeSpectrum, type Spectrum } from './spectrum.ts';
import { computeTile, type Tile, type TileKey } from './tiles.ts';

export type Job =
  | { type: 'scan'; ref: TensorRef }
  | { type: 'marginals'; ref: TensorRef; b?: TensorRef }
  | { type: 'diff'; a: TensorRef; b: TensorRef }
  | { type: 'tile'; a: TensorRef; b: TensorRef | null; key: TileKey }
  | { type: 'spectrum'; a: TensorRef; b: TensorRef | null };

export interface JobResult {
  scan: Stats;
  marginals: Marginals;
  diff: DiffStats;
  tile: Tile;
  spectrum: Spectrum;
}

export async function runJob<J extends Job>(job: J): Promise<JobResult[J['type']]> {
  switch (job.type) {
    case 'scan':
      return (await scanTensor(job.ref)).stats as any;
    case 'marginals':
      return (job.b ? await diffMarginals(job.ref, job.b) : (await scanTensor(job.ref)).marginals) as any;
    case 'diff':
      return (await scanDiff(job.a, job.b)) as any;
    case 'tile':
      return (await computeTile(job.a, job.b, job.key)) as any;
    case 'spectrum':
      return (await computeSpectrum(job.a, job.b)) as any;
  }
}
