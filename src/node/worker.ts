import { parentPort } from 'node:worker_threads';
import { runJob, type Job } from '../core/jobs.ts';
import './fs-source.ts';

parentPort!.on('message', async ({ id, job }: { id: number; job: Job }) => {
  try {
    parentPort!.postMessage({ id, result: await runJob(job) });
  } catch (e) {
    parentPort!.postMessage({ id, error: String((e as Error).message ?? e) });
  }
});
