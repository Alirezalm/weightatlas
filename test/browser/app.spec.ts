/** Runs the built app in a real browser. Run `npm run build` first. */
import { test as base, expect, type Locator, type Page } from '@playwright/test';
import type { Bench, Gpu } from '../../src/core/hardware.ts';

const Q8 = 'model.layers.8.self_attn.q_proj.weight';

/** Every test also fails on a console error, an uncaught exception, or an error message in the app. */
const test = base.extend({
  page: async ({ page }, use) => {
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

const tab = (page: Page, name: string) => page.locator('.tabs').getByRole('button', { name });
const section = (page: Page, name: string) => page.getByRole('navigation', { name: 'Sections' }).getByRole('button', { name });

async function openDemo(page: Page): Promise<void> {
  await page.goto('/');
  await page.getByRole('button', { name: 'Load demo model' }).click();
  await expect(page).toHaveTitle('demo-base · Weight Atlas');
  // The badge counts critical findings and warnings, so it reaches 3 only when the scan has found all planted defects.
  await expect(page.locator('[data-view=findings] .badge')).toHaveText('3');
  await expect(page.getByRole('status')).toBeHidden();
}

async function compareWithTuned(page: Page): Promise<void> {
  await page.getByLabel('Compare with').selectOption({ label: 'demo-finetuned (49.3 MB)' });
  await expect(page.getByLabel('Color by').locator('option', { hasText: 'Relative change' })).toHaveCount(1);
  await expect(page.getByRole('status')).toBeHidden();
}

/** Replaces the GPU of this machine, so estimates can be tested on any machine. Everything else is read as usual. */
async function pretendGpu(page: Page, gpus: Gpu[], bench: Bench | null): Promise<void> {
  await page.route('**/api/machine', async route => {
    const response = await route.fetch();
    const { machine } = await response.json();
    await route.fulfill({ response, json: { machine: { ...machine, gpus }, bench } });
  });
}

/** The table cell of one tensor in the column with this title. */
async function cell(page: Page, tensor: string, column: string): Promise<Locator> {
  await page.getByLabel('Filter tensors').fill(tensor);
  const titles = page.locator('thead th');
  await expect(titles.filter({ hasText: column })).toHaveCount(1);
  const at = (await titles.allInnerTexts()).findIndex(t => t.includes(column));
  return page.locator('tbody tr', { hasText: tensor }).locator('th, td').nth(at);
}

/** A canvas that failed to draw is one flat color. */
const colors = (canvas: Locator) =>
  canvas.evaluate((c: HTMLCanvasElement) => {
    const copy = document.createElement('canvas');
    copy.width = c.width;
    copy.height = c.height;
    const g = copy.getContext('2d')!;
    g.drawImage(c, 0, 0);
    return new Set(new Uint32Array(g.getImageData(0, 0, c.width, c.height).data.buffer)).size;
  });

test('home page', async ({ page }) => {
  await page.goto('/');
  await expect(page.getByRole('heading', { level: 1 })).toHaveText('Inspect LLM weights and inference cost');
  await expect(page.getByRole('button', { name: 'Open folder' })).toBeEnabled();
});

test('every view of a model', async ({ page }) => {
  await openDemo(page);
  for (const name of ['Atlas', 'Treemap']) {
    await tab(page, name).click();
    await expect.poll(() => colors(page.locator('.stage-host canvas').first()), { message: `${name} is drawn` }).toBeGreaterThan(20);
  }

  await tab(page, 'Layers').click();
  await expect(page.locator('.stage-host')).toContainText('q_proj');

  await tab(page, 'Findings').click();
  const findings = page.locator('.stage-host');
  await expect(findings).toContainText('NaN or infinity in 1 tensor');
  await expect(findings).toContainText(/model\.layers\.7\.self_attn\.v_proj\.weight\s*16 NaN/);
  await expect(findings).toContainText('Zero rows or columns in 1 tensor');
  await expect(findings).toContainText('Extreme outliers in 1 tensor');

  await tab(page, 'Tensors').click();
  await expect(await cell(page, Q8, 'Magnitude (RMS)')).toHaveText('0.0363');

  await tab(page, 'Compare').click();
  await expect(page.locator('.stage-host')).toContainText('Select a second model');
});

test('comparing two models', async ({ page }) => {
  await openDemo(page);
  await compareWithTuned(page);
  await tab(page, 'Compare').click();
  await expect(page.getByRole('heading', { level: 1 })).toHaveText('demo-base and demo-finetuned');
  await expect(page.locator('.stage-host')).toContainText('111 tensors match by name and shape');

  // The demo adapter changes the q and o projections from layer 6 on, and nothing else.
  await tab(page, 'Tensors').click();
  await expect(await cell(page, Q8, 'Relative change')).toHaveText(/^[1-9][\d.]*%$/);
  await expect(await cell(page, 'model.layers.8.self_attn.k_proj.weight', 'Relative change')).toHaveText('0%');
  await expect(await cell(page, 'model.layers.5.self_attn.q_proj.weight', 'Relative change')).toHaveText('0%');
});

test('looking inside a tensor', async ({ page }) => {
  await openDemo(page);
  await page.getByLabel('Filter tensors').fill(Q8);
  await page.getByLabel('Filter tensors').press('Enter');
  await page.getByRole('button', { name: 'Look inside' }).click();
  const heatmap = page.getByLabel('Heatmap of tensor values');
  await expect.poll(() => colors(heatmap), { message: 'the heatmap is drawn' }).toBeGreaterThan(20);
  await expect(page.locator('.stepper')).toHaveText('layer 8');

  await heatmap.press(']');
  await expect(page.locator('.stepper')).toHaveText('layer 9');
  await expect.poll(() => colors(heatmap), { message: 'the next heatmap is drawn' }).toBeGreaterThan(20);

  await heatmap.press('Escape');
  await expect(heatmap).toBeHidden();
});

test('every section', async ({ page }) => {
  await openDemo(page);
  const title = page.getByRole('heading', { level: 1 });

  await section(page, 'Hardware').click();
  await expect(page).toHaveTitle('Hardware · Weight Atlas');
  await expect(title).toHaveText(/\S/);
  await expect(page.getByRole('heading', { name: 'Bandwidth hierarchy' })).toBeVisible();

  await section(page, 'Roofline').click();
  await expect(page.getByLabel('Prompt tokens')).toBeVisible();

  await section(page, 'Serving').click();
  await expect(title).toHaveText('Inference server');
  await expect(page.getByRole('button', { name: 'Connect' })).toBeVisible();

  await section(page, 'Models').click();
  await expect(page).toHaveTitle('demo-base · Weight Atlas');
});

test('speed limit from a measured GPU', async ({ page }) => {
  const gpu: Gpu = { index: 0, name: 'Test GPU', vendor: 'nvidia', memory: 80e9, spec: null };
  await pretendGpu(page, [gpu], { gpuBandwidth: 100e9, gpuFlops: 1e12, at: 0, notes: [] });
  await openDemo(page);
  await section(page, 'Roofline').click();
  await expect(page.getByRole('heading', { level: 1 })).toHaveText('demo-base');
  const result = page.locator('.page-host');
  await expect(result).toContainText('Memory bandwidth 100 GB/s, measured.');
  // By hand, for 1,024 prompt and 256 output tokens: a step reads all weights except the embedding table, 45,114,368 bytes,
  // and the KV cache of 1,152 tokens on average, 12,288 bytes each. The sum divided by 100 GB/s is 593 µs.
  await expect(result).toContainText('the slower one sets the step time: 590 µs, memory-bound');
});

test('no speed limit without a GPU', async ({ page }) => {
  await pretendGpu(page, [], null);
  await openDemo(page);
  await section(page, 'Roofline').click();
  const result = page.locator('.page-host');
  await expect(result).toContainText('Run the benchmark in Hardware');
  await expect(result).not.toContainText('tokens/s');
});
