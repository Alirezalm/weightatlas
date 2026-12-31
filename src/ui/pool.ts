import type { Job, JobResult } from '../core/jobs.ts';

interface Task {
  job: Job;
  group: string;
  ok: (r: any) => void;
  no: (e: Error) => void;
}
export class Cancelled extends Error {}

/** Worker pool. Urgent tasks (what the user is looking at) jump ahead of background scans. */
export class Pool {
  private idle: Worker[] = [];
  private queue: Task[] = [];

  constructor(size = Math.max(2, Math.min(8, (navigator.hardwareConcurrency || 4) - 1))) {
    for (let i = 0; i < size; i++) this.idle.push(new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' }));
  }

  run<J extends Job>(job: J, group: string, urgent = false): Promise<JobResult[J['type']]> {
    return new Promise((ok, no) => {
      const t = { job, group, ok, no };
      if (urgent) this.queue.unshift(t);
      else this.queue.push(t);
      this.next();
    });
  }

  /** Drop tasks that have not started. Running ones finish and their callers ignore the result. */
  cancel(group: string): void {
    const drop = this.queue.filter(t => t.group === group);
    this.queue = this.queue.filter(t => t.group !== group);
    for (const t of drop) t.no(new Cancelled('cancelled'));
  }

  private next(): void {
    while (this.idle.length && this.queue.length) {
      const w = this.idle.pop()!,
        t = this.queue.shift()!;
      const done = () => {
        w.onmessage = w.onerror = null;
        this.idle.push(w);
        this.next();
      };
      w.onmessage = e => {
        done();
        e.data.error ? t.no(new Error(e.data.error)) : t.ok(e.data.result);
      };
      w.onerror = e => {
        done();
        t.no(new Error(e.message || 'Worker failed'));
      };
      w.postMessage(t.job);
    }
  }
}
