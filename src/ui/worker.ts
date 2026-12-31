import { runJob, type Job } from '../core/jobs.ts';

const scope = self as unknown as { onmessage: ((e: MessageEvent) => void) | null; postMessage(m: unknown): void };
scope.onmessage = async (e: MessageEvent<Job>) => {
  try {
    scope.postMessage({ result: await runJob(e.data) });
  } catch (err) {
    scope.postMessage({ error: String((err as Error).message ?? err) });
  }
};
