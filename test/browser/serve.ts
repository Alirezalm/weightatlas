/** Model files on disk, and the built command line serving them on a free port. */
import { spawn } from 'node:child_process';
import { mkdir, mkdtemp, rm, utimes, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { encodeSafetensors } from '../../src/core/demo.ts';

export const TENSOR = 'model.layers.0.self_attn.q_proj.weight';

/** One 32 × 32 matrix filled with `value`, so its RMS is known. Size and time are the same for every file. */
export async function writeModel(folder: string, value: number, seconds = 1e9, config?: object): Promise<void> {
  await mkdir(folder, { recursive: true });
  if (config) await writeFile(join(folder, 'config.json'), JSON.stringify(config));
  const file = join(folder, 'model.safetensors');
  await writeFile(file, encodeSafetensors([{ name: TENSOR, shape: [32, 32], data: new Float32Array(32 * 32).fill(value) }]));
  await utimes(file, seconds, seconds);
}

export interface Served {
  /** Holds the models. Removed at the end. */
  folder: string;
  /** What the command line prints for the user to open. It holds the access token. */
  link: string;
  close(): Promise<void>;
}

/** `write` fills an empty folder and returns the arguments for the command line. */
export async function serve(write: (folder: string) => Promise<string[]>): Promise<Served> {
  const folder = await mkdtemp(join(tmpdir(), 'weightatlas-')),
    args = await write(folder);
  const child = spawn(process.execPath, ['dist/cli.mjs', '--no-open', '--port', '0', ...args], { stdio: ['ignore', 'pipe', 'inherit'] });
  const link = await new Promise<string>((ok, no) => {
    let out = '';
    child.stdout.on('data', d => {
      out += d;
      const at = /running at (\S+)/.exec(out);
      if (at) ok(at[1]);
    });
    child.on('exit', code => no(new Error(`The command line stopped with code ${code}: ${out}`)));
  });
  return {
    folder,
    link,
    async close() {
      child.kill();
      await rm(folder, { recursive: true });
    },
  };
}
