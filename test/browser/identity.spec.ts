/** Statistics must belong to the model on the page, whatever its files are called. */
import { join } from 'node:path';
import { summarise } from '../../src/core/serving.ts';
import { BENCH, cell, expect, GPU, openDemo, pretendGpu, Q8, section, tab, test, type Page } from './app.ts';
import { TENSOR, writeModel } from './serve.ts';

const back = (page: Page) => page.getByRole('button', { name: 'All models' }).click();
const model = (page: Page, name: string) => page.locator('.models').getByRole('button', { name });
const rms = async (page: Page) => {
  await tab(page, 'Tensors').click();
  return cell(page, TENSOR, 'Magnitude (RMS)');
};

test('the second demo model shows its own numbers', async ({ page }) => {
  await openDemo(page);
  await back(page);
  await model(page, 'demo-finetuned').click();
  await tab(page, 'Tensors').click();
  await expect(await cell(page, Q8, 'Magnitude (RMS)')).toHaveText('0.0375');
});

test('files with equal names, sizes and times in different folders', async ({ page, serve }) => {
  const s = await serve(async folder => {
    await writeModel(join(folder, 'first'), 1);
    await writeModel(join(folder, 'second'), 2);
    return [folder];
  });
  await page.goto(s.url);
  await model(page, 'first').click();
  await expect(await rms(page)).toHaveText('1');
  await back(page);
  // Only the model that was scanned has a picture.
  await expect(model(page, 'first').locator('img')).toBeVisible();
  await expect(model(page, 'second')).toContainText('Not scanned');
  await model(page, 'second').click();
  await expect(await rms(page)).toHaveText('2');
});

test('two folders with the same name on the command line', async ({ page, serve }) => {
  const s = await serve(async folder => {
    await writeModel(join(folder, 'run1/ckpt'), 1);
    await writeModel(join(folder, 'run2/ckpt'), 2);
    return [join(folder, 'run1/ckpt'), join(folder, 'run2/ckpt')];
  });
  await page.goto(s.url);
  await expect(page.locator('.models li .name')).toHaveText(['run1ckpt', 'run2ckpt']);
  await model(page, 'run2').click();
  await expect(page).toHaveTitle('run2/ckpt · Weight Atlas');
  await expect(await rms(page)).toHaveText('2');
  await back(page);
  await model(page, 'run1').click();
  await expect(await rms(page)).toHaveText('1');
  // The other one can be told apart in the comparison as well.
  await page.getByLabel('Compare with').selectOption({ label: 'run2/ckpt (4.22 KB)' });
  await expect(page.getByLabel('Color by').locator('option', { hasText: 'Relative change' })).toHaveCount(1);
  await tab(page, 'Compare').click();
  await expect(page.locator('.stage')).toContainText('run1/ckpt');
  await expect(page.locator('.stage')).toContainText('run2/ckpt');
});

test('two folders with the same name opened from the page', async ({ page }, info) => {
  // The folder picker of Chrome cannot be automated. Without it, the page uses the one that all browsers have.
  await page.addInitScript(() => {
    delete (window as { showDirectoryPicker?: unknown }).showDirectoryPicker;
  });
  const open = async (name: string) => {
    const chooser = page.waitForEvent('filechooser');
    await page.getByRole('button', { name: 'Open folder' }).click();
    await (await chooser).setFiles(info.outputPath(name));
  };
  await writeModel(info.outputPath('run1/ckpt'), 1, 1e9);
  await writeModel(info.outputPath('run2/ckpt'), 2, 2e9);
  await page.goto('/');
  await open('run1/ckpt');
  await expect(await rms(page)).toHaveText('1');
  await back(page);
  await open('run2/ckpt');
  await expect(await rms(page)).toHaveText('2');
  await back(page);
  await expect(page.locator('.models li .name')).toHaveText(['ckpt', 'ckpt (2)']);
  // Opening the same folder again does not list it twice.
  await open('run1/ckpt');
  await expect(await rms(page)).toHaveText('1');
  await back(page);
  await expect(page.locator('.models li .name')).toHaveText(['ckpt', 'ckpt (2)']);
});

test('a file that changes while the server runs is read again', async ({ page, serve }) => {
  const s = await serve(async folder => {
    await writeModel(join(folder, 'latest'), 1);
    return [folder];
  });
  await page.goto(s.url);
  await model(page, 'latest').click();
  await expect(await rms(page)).toHaveText('1');

  await writeModel(join(s.folder, 'latest'), 3, 2e9);
  await page.reload();
  await expect(await rms(page)).toHaveText('3');
});

test('an unchanged model is not scanned twice', async ({ page, serve }) => {
  const s = await serve(async folder => {
    await writeModel(join(folder, 'only'), 1);
    return [folder];
  });
  await page.goto(s.url);
  await model(page, 'only').click();
  await expect(await rms(page)).toHaveText('1');
  await expect(page.getByRole('status')).toBeHidden();

  const reads: string[] = [];
  page.on('request', r => {
    if (r.url().includes('/api/file/')) reads.push(r.headers().range);
  });
  await page.reload();
  await expect(await rms(page)).toHaveText('1');
  // The length of the header and the header itself, but none of the weights.
  expect(reads).toHaveLength(2);
});

test('a load test belongs to the files it ran with, not to their name', async ({ page, serve }) => {
  await pretendGpu(page, [GPU], BENCH);
  // The tool is started twice, each time with one folder called "ckpt".
  const start = () =>
    serve(async folder => {
      await writeModel(join(folder, 'ckpt'), 1, 1e9, { num_hidden_layers: 1, num_attention_heads: 2, hidden_size: 32 });
      return [join(folder, 'ckpt')];
    });
  const first = await start(),
    second = await start(),
    roofline = page.locator('.page-host');
  const request = { ok: true, start: 0, first: 1, end: 2, prompt: 1024, output: 256, gaps: [0.004] };
  const run = {
    plan: { url: 'http://localhost:8000', model: 'served', prompt: 1024, output: 256, users: [1], vocab: 100 },
    levels: [summarise(1, [request], [])],
    before: null,
    after: null,
    at: 0,
    engine: 'vLLM',
  };
  await page.goto(first.url);
  await page.evaluate(x => localStorage.setItem('run', x), JSON.stringify(run));
  await page.reload();
  await section(page, 'Serving').click();
  await page.getByLabel('Model files').selectOption({ label: 'ckpt' });
  await section(page, 'Roofline').click();
  await expect(roofline).toContainText('measured in your last load test');
  await expect(roofline).toContainText('last load test, measured');

  // Normally both starts use the same address, so the browser still has the load test.
  const kept = await page.evaluate(() => Object.entries(localStorage));
  await page.goto(second.url);
  await page.evaluate(all => {
    for (const [k, v] of all) localStorage.setItem(k, v);
  }, kept);
  await page.reload();
  await section(page, 'Roofline').click();
  await expect(roofline).toContainText('Throughput vs. concurrency');
  await expect(roofline).not.toContainText('load test');
});
