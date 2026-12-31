/** Shared by all browser tests: they run the built app, so run `npm run build` first. */
import { test as base, expect, type Locator, type Page } from '@playwright/test';
import { gpuSoftware, type Bench, type Gpu, type GpuBench, type Measured } from '../../src/core/hardware.ts';
import { serve, TENSOR, type Served } from './serve.ts';

export { expect, type Page };

export const Q8 = 'model.layers.8.self_attn.q_proj.weight';

/** Every test also fails on a console error, an uncaught exception, or an error message in the app. */
export const test = base.extend<{ serve: typeof serve }>({
  // biome-ignore lint/correctness/noEmptyPattern: Playwright reads the names of the fixtures from this pattern.
  serve: async ({}, use) => {
    const started: Served[] = [];
    await use(async write => {
      const s = await serve(write);
      started.push(s);
      return s;
    });
    for (const s of started) await s.close();
  },
  // It needs `serve` only for the order: servers stop after the page was checked, because a lost request is an error.
  page: async ({ page, serve: _ }, use) => {
    const errors: string[] = [];
    page.on('console', m => {
      if (m.type() === 'error') errors.push(`console: ${m.text()}`);
    });
    page.on('pageerror', e => errors.push(`uncaught: ${e.message}`));
    await use(page);
    await page.unrouteAll({ behavior: 'ignoreErrors' });
    for (const text of await page.locator('.error:visible').allInnerTexts()) errors.push(`shown in the app: ${text}`);
    expect(errors).toEqual([]);
  },
});

export const tab = (page: Page, name: string) => page.locator('.tabs').getByRole('button', { name });
export const section = (page: Page, name: string) => page.getByRole('navigation', { name: 'Sections' }).getByRole('button', { name });

/** Scanning the demo model takes a second here, but slow machines that do other work too can need much longer. */
const SCAN = { timeout: 45_000 };

/** The app that `playwright.config.ts` has started, without any models. */
export const openApp = (page: Page) => page.goto(process.env.APP_LINK!);

export async function openDemo(page: Page): Promise<void> {
  await openApp(page);
  await page.getByRole('button', { name: 'Load demo model' }).click();
  await expect(page).toHaveTitle('demo-base · Weight Atlas');
  // The badge counts critical findings and warnings, so it reaches 3 only when the scan has found all planted defects.
  await expect(page.locator('[data-view=findings] .badge')).toHaveText('3', SCAN);
  await expect(page.getByRole('status')).toBeHidden(SCAN);
}

export async function compareWithTuned(page: Page): Promise<void> {
  await page.getByLabel('Compare with').selectOption({ label: 'demo-finetuned (49.3 MB)' });
  await expect(page.getByLabel('Color by').locator('option', { hasText: 'Relative change' })).toHaveCount(1, SCAN);
  await expect(page.getByRole('status')).toBeHidden(SCAN);
}

export const GPU: Gpu = { index: 0, name: 'Test GPU', vendor: 'nvidia', memory: 80e9, spec: null };
const steady = (best: number): Measured => ({ best, median: best * 0.98, runs: 15 });
export const reached = (index: number, bandwidth: number, flops: number): GpuBench => ({
  index,
  bandwidth: steady(bandwidth),
  flops: steady(flops),
  busy: { util: 3, memUsed: 1e9, programs: [] },
});
export const BENCH: Bench = { at: 0, software: '', gpus: [reached(0, 100e9, 1e12)], notes: [] };
/** Replaces the GPU of this machine, so estimates can be tested on any machine. Everything else is read as usual. */
export async function pretendGpu(page: Page, gpus: Gpu[], bench: Bench | null, unified = false): Promise<void> {
  await page.route('**/api/machine', async route => {
    const response = await route.fetch();
    const { machine } = await response.json();
    await route.fulfill({
      response,
      json: {
        machine: { ...machine, gpus, memory: { ...machine.memory, unified } },
        bench: bench && { ...bench, software: gpuSoftware(machine) },
      },
    });
  });
}

/** Loads the page again as if it had kept this from an earlier visit. */
export async function reloadWith(page: Page, key: string, value: object): Promise<void> {
  await page.evaluate(([key, value]) => localStorage.setItem(key, value), [key, JSON.stringify(value)]);
  await page.reload();
}

/** The table cell of one tensor in the column with this title. */
export async function cell(page: Page, tensor: string, column: string): Promise<Locator> {
  await page.getByLabel('Filter tensors').fill(tensor);
  const titles = page.locator('thead th');
  await expect(titles.filter({ hasText: column })).toHaveCount(1);
  const at = (await titles.allInnerTexts()).findIndex(t => t.includes(column));
  return page.locator('tbody tr', { hasText: tensor }).locator('th, td').nth(at);
}

/** The list of models, for the files that `writeModel` makes. */
export const back = (page: Page) => page.getByRole('button', { name: 'All models' }).click();
export const model = (page: Page, name: string) => page.locator('.models').getByRole('button', { name });
export async function rms(page: Page): Promise<Locator> {
  await tab(page, 'Tensors').click();
  return cell(page, TENSOR, 'Magnitude (RMS)');
}

/** A canvas that failed to draw is one flat color. */
export const colors = (canvas: Locator) =>
  canvas.evaluate((c: HTMLCanvasElement) => {
    const copy = document.createElement('canvas');
    copy.width = c.width;
    copy.height = c.height;
    const g = copy.getContext('2d')!;
    g.drawImage(c, 0, 0);
    return new Set(new Uint32Array(g.getImageData(0, 0, c.width, c.height).data.buffer)).size;
  });
