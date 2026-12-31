/** The machine the launcher runs on: facts, benchmark and recent readings. Shared by the pages that need it. */
import type { Bench, Live, Machine } from '../core/hardware.ts';
import type { Setup } from '../core/perf.ts';
import { app } from './app.ts';
import { auth } from './auth.ts';

export async function api<T>(path: string, body: unknown = {}): Promise<T> {
  let r: Response;
  try {
    r = await fetch(`/api/${path}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...auth() },
      body: JSON.stringify(body),
    });
  } catch {
    throw new Error('Weight Atlas has stopped. Start it again in the terminal.');
  }
  if (!r.headers.get('content-type')?.includes('json'))
    throw new Error('This page needs the weightatlas command running on the machine you want to look at.');
  const d = await r.json();
  if (!r.ok) throw new Error(d.error ?? `HTTP ${r.status}`);
  return d as T;
}

/** Three minutes of readings. */
export const KEEP = 180;

class MachineStore {
  machine: Machine | null = null;
  bench: Bench | null = null;
  live: Live[] = [];
  error = '';
  benching = false;
  private ticks: ((l: Live) => void)[] = [];
  private loading = false;

  onTick(fn: (l: Live) => void): void {
    this.ticks.push(fn);
  }
  get last(): Live | null {
    return this.live.at(-1) ?? null;
  }

  async load(): Promise<void> {
    if (this.machine || this.loading || this.error) return;
    this.loading = true;
    try {
      const r = await api<{ machine: Machine; bench: Bench | null }>('machine');
      this.machine = r.machine;
      const kept = localStorage.getItem(this.key());
      this.bench = r.bench ?? (kept ? JSON.parse(kept) : null);
      void this.poll();
      // Slow facts, such as the Wi-Fi rate, arrive a little later.
      setTimeout(
        () =>
          void api<{ machine: Machine }>('machine').then(
            x => {
              this.machine = x.machine;
              app.changed();
            },
            () => {},
          ),
        12000,
      );
    } catch (e) {
      this.error = (e as Error).message;
    } finally {
      this.loading = false;
      app.changed();
    }
  }
  private key(): string {
    const m = this.machine!;
    return `bench:${m.cpu.name}:${m.gpus.map(g => g.name).join()}`;
  }

  private async poll(): Promise<void> {
    for (;;) {
      if (!document.hidden && (app.section === 'hardware' || app.section === 'server')) {
        try {
          const l = await api<Live>('live');
          if (this.error) {
            this.error = '';
            app.changed();
          }
          if (l.t !== this.last?.t) {
            this.live.push(l);
            if (this.live.length > KEEP) this.live.shift();
            for (const f of this.ticks) f(l);
          }
        } catch (e) {
          if (!this.error) {
            this.error = (e as Error).message;
            app.changed();
          }
        }
      }
      await new Promise(r => setTimeout(r, 1000));
    }
  }
  async measure(): Promise<void> {
    this.benching = true;
    app.changed();
    try {
      this.bench = await api<Bench>('bench');
      localStorage.setItem(this.key(), JSON.stringify(this.bench));
    } catch (e) {
      app.set({ error: (e as Error).message });
    } finally {
      this.benching = false;
      app.changed();
    }
  }
  /** What the speed estimate should assume for this machine. Measured numbers win over the specification. */
  setup(): (Setup & { source: string }) | null {
    const g = this.machine?.gpus[0],
      n = this.machine?.gpus.filter(x => x.name === g?.name).length ?? 0,
      b = this.bench;
    if (!g) return null;
    const one = b?.gpuBandwidth ?? g.spec?.bandwidth,
      flops = b?.gpuFlops ?? g.spec?.flops ?? null;
    if (!one) return null;
    return {
      bandwidth: one * n,
      flops: flops && flops * n,
      memory: g.memory * n,
      usable: g.vendor === 'apple' ? (b?.gpuUsable ?? g.memory * 0.74) / g.memory : 0.9,
      source: b?.gpuBandwidth ? 'measured' : 'from the spec sheet',
    };
  }
}
export const box = new MachineStore();
