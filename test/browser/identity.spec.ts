/** Statistics must belong to the model on the page, whatever its files are called. */
import { join } from 'node:path';
import { cell, expect, openDemo, Q8, tab, test, type Page } from './app.ts';
import { serve, TENSOR, writeModel } from './serve.ts';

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

test('files with equal names, sizes and times in different folders', async ({ page }) => {
  const s = await serve(async folder => {
    await writeModel(join(folder, 'first'), 1);
    await writeModel(join(folder, 'second'), 2);
    return [folder];
  });
  try {
    await page.goto(s.url);
    await model(page, 'first').click();
    await expect(await rms(page)).toHaveText('1');
    await back(page);
    // Only the model that was scanned has a picture.
    await expect(model(page, 'first').locator('img')).toBeVisible();
    await expect(model(page, 'second')).toContainText('Not scanned');
    await model(page, 'second').click();
    await expect(await rms(page)).toHaveText('2');
  } finally {
    await s.close();
  }
});

test('a file that changes while the server runs is read again', async ({ page }) => {
  const s = await serve(async folder => {
    await writeModel(join(folder, 'latest'), 1);
    return [folder];
  });
  try {
    await page.goto(s.url);
    await model(page, 'latest').click();
    await expect(await rms(page)).toHaveText('1');

    await writeModel(join(s.folder, 'latest'), 3, 2e9);
    await page.reload();
    await expect(await rms(page)).toHaveText('3');
  } finally {
    await s.close();
  }
});

test('an unchanged model is not scanned twice', async ({ page }) => {
  const s = await serve(async folder => {
    await writeModel(join(folder, 'only'), 1);
    return [folder];
  });
  try {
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
  } finally {
    await s.close();
  }
});
