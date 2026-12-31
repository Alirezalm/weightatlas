/** Application state and the background work that fills it. Views subscribe and redraw. */
import type { Cost } from '../core/cost.ts';
import { byName, groupModels, recognisable, tellApart, type FoundFile, type ModelEntry } from '../core/discover.ts';
import { findFindings, type Finding, type Severity } from '../core/findings.ts';
import { METRICS, metricById, metricRange, type Metric } from '../core/metrics.ts';
import { cells, loadModel, matchTensors, sizeOf, type Model, type Tensor } from '../core/model.ts';
import type { DiffStats, Stats } from '../core/scan.ts';
import { structure, type Structure } from '../core/structure.ts';
import { cacheGet, cachePut } from './cache.ts';
import { Cancelled, Pool } from './pool.ts';

export type View = 'atlas' | 'map' | 'depth' | 'findings' | 'table' | 'versus' | 'design';
export type Section = 'models' | 'hardware' | 'speed';
export interface Compare {
  model: Model;
  pairs: Map<string, Tensor>;
  diff: Map<string, DiffStats>;
}

/** Bump when Stats or DiffStats change shape or meaning. */
const CACHE = 'v7';

class App {
  entries: ModelEntry[] = [];
  model: Model | null = null;
  stats = new Map<string, Stats>();
  /** Weights compared value by value. Null when the other model has no tensors that match. */
  compare: Compare | null = null;
  /** The model chosen to compare with, whatever its design. */
  other: Model | null = null;
  /** What each tensor costs under the current load, or why that is unknown. */
  costs: Map<string, Cost> | string = '';
  findings: Finding[] = [];
  severity = new Map<string, Severity>();
  /** Finished and total bytes of the running scan; null when idle. */
  progress: { label: string; done: number; total: number } | null = null;
  /** True once every tensor was looked at; until then "no problems" must not be claimed. */
  scanned = false;
  section: Section = 'models';
  view: View = 'atlas';
  /** Compare each cell with its own row, or with the whole model. */
  scale: 'row' | 'model' = 'row';
  metricId = 'rms';
  sizeBy: 'bytes' | 'equal' | 'cost' = 'bytes';
  groupBy: 'module' | 'shard' = 'module';
  selected: Tensor | null = null;
  open: Tensor | null = null;
  filter = '';
  error = '';
  busy = '';
  readonly pool = new Pool();
  private shape: { model: Model; value: Structure } | null = null;
  private listeners: (() => void)[] = [];
  private queued = false;
  private gen = 0;
  private diffGen = 0;
  private range: [number, number] | null = null;
  private unread = new Map<string, string>();

  on(fn: () => void): void {
    this.listeners.push(fn);
  }

  /** Redraw once on the next frame, however many changes arrive before it. */
  changed(): void {
    this.range = null;
    if (this.queued) return;
    this.queued = true;
    // A timer as well, because frames pause in background tabs while scans continue.
    const go = () => {
      if (!this.queued) return;
      this.queued = false;
      for (const f of this.listeners) f();
    };
    requestAnimationFrame(go);
    setTimeout(go, 250);
  }
  set(
    patch: Partial<Pick<App, 'section' | 'view' | 'scale' | 'metricId' | 'sizeBy' | 'groupBy' | 'selected' | 'open' | 'filter' | 'error'>>,
  ): void {
    Object.assign(this, patch);
    this.changed();
  }

  get structure(): Structure {
    if (this.shape?.model !== this.model) this.shape = { model: this.model!, value: structure(this.model!) };
    return this.shape!.value;
  }
  get metric(): Metric | null {
    return this.metricId === 'dtype' ? null : (metricById(this.metricId) ?? null);
  }
  /** Costs are compared across the whole model, because within a row they are nearly equal. */
  get byRow(): boolean {
    return this.scale === 'row' && !this.metric?.cost;
  }
  /** Area follows the cost only while a cost lens is active. */
  get area(): 'bytes' | 'equal' | 'cost' {
    return this.sizeBy === 'cost' && !this.metric?.cost ? 'bytes' : this.sizeBy;
  }
  get metrics(): Metric[] {
    return METRICS.filter(m => !m.needsDiff || this.compare);
  }

  value(t: Tensor, m = this.metric): number {
    return m
      ? m.get(
          t,
          this.stats.get(t.name),
          this.compare?.diff.get(t.name),
          typeof this.costs === 'string' ? undefined : this.costs.get(t.name),
        )
      : NaN;
  }
  metricRange(): [number, number] {
    return (this.range ??=
      this.metric && this.model
        ? metricRange(
            this.metric,
            this.model.tensors.map(t => ({ value: this.value(t), weight: sizeOf(t) })),
          )
        : [0, 1]);
  }
  matches(t: Tensor): boolean {
    return this.filter
      .toLowerCase()
      .split(/\s+/)
      .every(w => t.name.toLowerCase().includes(w));
  }

  /** The name without its folders, unless another listed model would then look the same. */
  shortName(name: string): string {
    const end = (x: string) => x.slice(x.lastIndexOf('/') + 1).trim();
    return this.entries.some(e => e.name !== name && end(e.name) === end(name)) ? name : end(name);
  }

  async addFiles(files: FoundFile[]): Promise<ModelEntry[]> {
    const added = await groupModels(files);
    // The same names, sizes and times mean that the same folder was opened again. Its old entries are replaced.
    const look = (e: ModelEntry) => JSON.stringify([e.location, e.files.map(f => [f.name, f.size, f.mtime])]),
      again = new Set(added.map(look)),
      others = this.entries.filter(e => !again.has(look(e)));
    tellApart(added, others);
    this.entries = [...others, ...added].sort(byName);
    this.error = added.length
      ? ''
      : 'No .safetensors files found there. If this is a Hugging Face cache folder, start with "weightatlas <folder>" instead: browsers may not follow its symbolic links.';
    this.changed();
    return added;
  }

  close(): void {
    this.gen++;
    this.diffGen++;
    this.pool.cancel('scan');
    this.pool.cancel('diff');
    this.pool.cancel('view');
    Object.assign(this, {
      model: null,
      compare: null,
      other: null,
      costs: '',
      open: null,
      selected: null,
      progress: null,
      scanned: false,
      filter: '',
      error: '',
      findings: [],
    });
    this.stats = new Map();
    this.severity = new Map();
    this.unread = new Map();
    this.changed();
  }

  async openModel(entry: ModelEntry): Promise<void> {
    this.close();
    const gen = this.gen;
    this.busy = entry.id;
    if (metricById(this.metricId)?.needsDiff) this.metricId = 'rms';
    try {
      const model = await loadModel(entry);
      if (gen !== this.gen) return;
      this.model = model;
      // Without repeated blocks there is no depth to draw, so start from the size map.
      if (this.view === 'atlas' && !this.structure.stacks.length) this.view = 'map';
      else if (this.view === 'map' && this.structure.stacks.length) this.view = 'atlas';
    } catch (e) {
      if (gen === this.gen) this.error = (e as Error).message;
      return;
    } finally {
      if (gen === this.gen) {
        this.busy = '';
        this.changed();
      }
    }
    void this.scan(gen);
  }

  private async scan(gen: number): Promise<void> {
    const model = this.model!;
    await this.batch({
      key: `${CACHE}|scan|${model.fingerprint}`,
      lasting: recognisable(model.entry),
      label: 'Scanning',
      group: 'scan',
      into: this.stats,
      alive: () => gen === this.gen,
      items: model.tensors.filter(t => t.kind !== 'opaque' && cells(t) > 0),
      job: t => this.pool.run({ type: 'scan', ref: t.ref }, 'scan'),
    });
    if (gen === this.gen) {
      // A lens kept from the last model may not apply to this one.
      const m = this.metric;
      if (m && !m.needsDiff && !m.cost && !model.tensors.some(t => !Number.isNaN(this.value(t, m)))) this.metricId = 'rms';
      this.scanned = true;
      this.refreshFindings();
    }
  }

  async setCompare(entry: ModelEntry | null): Promise<void> {
    const gen = ++this.diffGen;
    this.pool.cancel('diff');
    this.compare = null;
    this.other = null;
    if (metricById(this.metricId)?.needsDiff) this.metricId = 'rms';
    this.changed();
    if (!entry || !this.model) return;
    try {
      const a = this.model,
        b = await loadModel(entry);
      if (gen !== this.diffGen) return;
      const pairs = matchTensors(a, b),
        diff = new Map<string, DiffStats>();
      this.other = b;
      // Different designs have no weights to subtract, but their shapes and costs still compare.
      if (!pairs.size) {
        this.view = 'versus';
        this.open = null;
        this.changed();
        return;
      }
      this.compare = { model: b, pairs, diff };
      if (this.view !== 'versus' && !this.metric?.cost) this.metricId = 'relative';
      this.changed();
      await this.batch({
        key: `${CACHE}|diff|${a.fingerprint}|${b.fingerprint}`,
        lasting: recognisable(a.entry) && recognisable(b.entry),
        label: 'Comparing',
        group: 'diff',
        into: diff,
        alive: () => gen === this.diffGen,
        items: a.tensors.filter(t => pairs.has(t.name)),
        job: t => this.pool.run({ type: 'diff', a: t.ref, b: pairs.get(t.name)!.ref }, 'diff'),
      });
    } catch (e) {
      if (gen === this.diffGen) {
        this.error = (e as Error).message;
        this.changed();
      }
    }
  }

  private async batch<R>(o: {
    key: string;
    lasting: boolean;
    label: string;
    group: string;
    into: Map<string, R>;
    items: Tensor[];
    alive: () => boolean;
    job: (t: Tensor) => Promise<R>;
  }): Promise<void> {
    const hit = await cacheGet<Map<string, R>>(o.key);
    if (!o.alive()) return;
    if (hit) {
      for (const [k, v] of hit) o.into.set(k, v);
      this.changed();
      return;
    }
    const progress = (this.progress = { label: o.label, done: 0, total: o.items.reduce((s, t) => s + t.bytes, 0) });
    let failed = 0;
    await Promise.all(
      [...o.items]
        .sort((a, b) => b.bytes - a.bytes)
        .map(async t => {
          try {
            const r = await o.job(t);
            if (!o.alive()) return;
            o.into.set(t.name, r);
          } catch (e) {
            if (e instanceof Cancelled || !o.alive()) return;
            failed++;
            this.error = `${t.name}: ${(e as Error).message}`;
            if (o.group === 'scan') this.unread.set(t.name, (e as Error).message);
          }
          progress.done += t.bytes;
          this.changed();
        }),
    );
    if (this.progress === progress) this.progress = null;
    if (!o.alive()) return;
    if (!failed) void cachePut(o.key, o.into, o.lasting);
    this.changed();
  }

  private refreshFindings(): void {
    this.findings = findFindings(this.model!, this.stats, this.unread);
    this.severity = new Map();
    for (const f of this.findings) {
      if (f.severity === 'info') continue;
      for (const i of f.items) if (i.tensor && !this.severity.has(i.tensor)) this.severity.set(i.tensor, f.severity);
    }
    this.changed();
  }
}

export const app = new App();
