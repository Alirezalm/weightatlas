import { join } from 'node:path';
import {
  BENCH,
  cell,
  colors,
  compareWithTuned,
  expect,
  GPU,
  model,
  openApp,
  openDemo,
  pretendGpu,
  Q8,
  reached,
  section,
  tab,
  test,
} from './app.ts';
import { writeLlama } from './serve.ts';

test('home page', async ({ page }) => {
  await openApp(page);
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

  // The demo adapter changes the q and o projections from layer 6 on, and nothing else. One tensor holds 16 NaN.
  const details = page.getByLabel('Details');
  await tab(page, 'Atlas').click();
  await expect(details).toContainText('Identical98');
  await expect(details).toContainText('Changed12');
  await expect(details).toContainText('Unknown because of NaN or ∞1');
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

test('singular values of a matrix', async ({ page }) => {
  await openDemo(page);
  await compareWithTuned(page);
  const select = async (tensor: string) => {
      await page.getByLabel('Filter tensors').fill(tensor);
      await page.getByLabel('Filter tensors').press('Enter');
    },
    details = page.getByLabel('Details');
  // The demo adapter adds four directions to this matrix, and nothing else.
  await select(Q8);
  await details.getByRole('button', { name: 'Compute SVD of ΔW' }).click();
  await expect(details).toContainText('Rank for 90% energy4 of 256');
  await expect(details).toContainText('Above noise edge4');

  await select('model.layers.7.self_attn.v_proj.weight');
  await details.getByRole('button', { name: 'Compute SVD of W', exact: true }).click();
  await expect(details).toContainText('16 values are NaN or infinity, so the matrix has no singular values');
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
  await pretendGpu(page, [GPU], BENCH);
  await openDemo(page);
  await section(page, 'Roofline').click();
  await expect(page.getByRole('heading', { level: 1 })).toHaveText('demo-base');
  const result = page.locator('.page-host');
  await expect(result).toContainText('Memory bandwidth 100 GB/s and compute 1.0 TFLOPS, measured.');
  // By hand, for 1,024 prompt and 256 output tokens: a step reads all weights except the embedding table, 45,114,368 bytes,
  // and the KV cache of 1,152 tokens on average, 12,288 bytes each. The sum divided by 100 GB/s is 593 µs.
  await expect(result).toContainText('the slower one sets the step time: 590 µs, memory-bound');
  // The prompt takes 1,024 × 26,751,488 operations, 27.4 ms at 1 TFLOPS, and yields the first token. 255 steps follow.
  await expect(result).toContainText('179 msend-to-end latency for 256 output tokens, lower bound');
  await expect(result).toContainText('1,434 tokens/sper request, TTFT included, upper bound');
});

test('speed limits need a benchmark, a spec sheet is not enough', async ({ page }) => {
  await pretendGpu(page, [{ ...GPU, spec: { bandwidth: 3350e9, flops: 989.5e12 } }], null);
  await page.route('**/api/bench', route => route.fulfill({ json: BENCH }));
  await openDemo(page);
  await page.getByLabel('Lenses').getByText('Memory traffic').click();
  const workload = page.getByLabel('Workload');
  await expect(workload.getByRole('button', { name: 'Run benchmark' })).toBeVisible();
  await expect(workload).not.toContainText('tok/s');

  await section(page, 'Roofline').click();
  const result = page.locator('.page-host');
  // What the model needs is the same on every machine. A step reads 45,114,368 bytes of weights and 1,152 × 12,288 bytes of cache.
  await expect(result).toContainText('Read for each decode stepone token45.1 MB14.2 MB59.3 MB');
  await expect(result).not.toContainText('tokens/s');
  await expect(result).not.toContainText('other GPUs');
  await expect(page.getByRole('combobox')).toHaveCount(1); // The model. There is no list of GPUs.
  await result.getByRole('button', { name: 'Run benchmark' }).click();
  await expect(result).toContainText('1,434 tokens/s');
  await expect(result.getByRole('button', { name: 'Run benchmark' })).toHaveCount(0);

  await section(page, 'Models').click();
  await expect(workload).toContainText('1,434 tok/s');
});

test('a benchmark that could not measure the GPU says why', async ({ page }) => {
  await pretendGpu(page, [GPU], { ...BENCH, gpus: [], notes: ['The GPU benchmark needs PyTorch.'] });
  await openDemo(page);
  await section(page, 'Roofline').click();
  const result = page.locator('.page-host');
  await expect(result).toContainText('The GPU benchmark needs PyTorch.');
  await expect(result.getByRole('button', { name: 'Rerun benchmark' })).toBeVisible();
  await expect(result).not.toContainText('tokens/s');
});

test('each GPU has its own result, and the user chooses how many serve the model', async ({ page }) => {
  await pretendGpu(
    page,
    [0, 1, 2].map(index => ({ ...GPU, index })),
    { ...BENCH, gpus: [reached(0, 100e9, 1e12), reached(1, 80e9, 1.2e12), { index: 2, problem: 'It is full.' }] },
  );
  await openDemo(page);
  await section(page, 'Roofline').click();
  const result = page.locator('.page-host');
  await expect(result).toContainText('on 2 × Test GPU. Memory bandwidth 180 GB/s and compute 2.2 TFLOPS, measured.');
  await expect(result).toContainText('GPU 2 was not measuredIt is full. The limits leave it out.');
  // A limit for one GPU must hold for each of them, so it takes the higher value of both numbers.
  await page.getByLabel('GPUs').selectOption('1');
  await expect(result).toContainText('on Test GPU. Memory bandwidth 100 GB/s and compute 1.2 TFLOPS, measured.');

  await section(page, 'Models').click();
  await page.getByLabel('Lenses').getByText('Memory traffic').click();
  await expect(page.getByLabel('Workload').getByLabel('GPUs')).toHaveValue('1');

  await section(page, 'Hardware').click();
  const rows = page.getByRole('table', { name: 'GPU benchmark' }).locator('tbody tr');
  await expect(rows).toHaveText([/^0100 GB\/smedian 98.0 GB\/s1.0 TFLOPS/, /^180.0 GB\/s.*1.2 TFLOPS/, /^2not measured$/]);
});

test('a disturbed benchmark is reported next to the limits', async ({ page }) => {
  const [ok] = BENCH.gpus,
    disturbed = {
      ...ok,
      bandwidth: { ...ok.bandwidth!, median: 40e9 },
      busy: { util: 88, memUsed: 30e9, programs: ['python3 (30.0 GB)'] },
    };
  await pretendGpu(page, [GPU], { ...BENCH, gpus: [disturbed] });
  await openDemo(page);
  for (const name of ['Roofline', 'Hardware'] as const) {
    await section(page, name).click();
    const text = page.locator('.page-host');
    await expect(text).toContainText('The benchmark of the GPU was disturbed');
    await expect(text).toContainText('The GPU was already 88% busy before the benchmark');
    await expect(text).toContainText('such as python3 (30.0 GB)');
  }
});

test('no speed limit without a GPU', async ({ page }) => {
  await pretendGpu(page, [], null);
  await openDemo(page);
  await section(page, 'Roofline').click();
  const result = page.locator('.page-host');
  await expect(result).toContainText('No supported GPU was found');
  await expect(result.getByRole('button', { name: 'Run benchmark' })).toHaveCount(0);
  await expect(result).not.toContainText('tokens/s');
});

test('a model that is not supported has no speed limit, and the reason is shown', async ({ page, serve }) => {
  await pretendGpu(page, [GPU], BENCH);
  const s = await serve(async folder => {
    await writeLlama(join(folder, 'known'));
    await writeLlama(join(folder, 'other'), { model_type: 'mystery_with_a_name_that_needs_two_lines' });
    return [folder];
  });
  const reason = 'The architecture mystery_with_a_name_that_needs_two_lines is not supported.';
  await page.goto(s.link);
  await model(page, 'other').click();
  const lenses = page.getByLabel('Lenses');
  await expect(lenses).toContainText(`No estimate for this model. ${reason}`);
  await expect(lenses).not.toContainText('Memory traffic');
  expect(await lenses.getByText(reason).evaluate(p => p.scrollWidth <= p.clientWidth)).toBe(true);
  const compare = page.getByLabel('Compare with');
  await compare.selectOption({ label: await compare.locator('option', { hasText: 'known' }).innerText() });
  await tab(page, 'Compare').click();
  await expect(page.locator('.stage-host')).toContainText(`No inference cost for other. ${reason}`);
  await section(page, 'Roofline').click();
  const result = page.locator('.page-host');
  await expect(result).toContainText(`No estimate for this model. ${reason}`);
  await expect(result).not.toContainText('tokens/s');
  // The same files with a known type.
  await page.getByLabel('Weights').selectOption({ label: 'known' });
  await expect(result).toContainText('tokens/s');
});

test('the side panel counts the cache like the estimate, and does not guess it for other models', async ({ page, serve }) => {
  const s = await serve(async folder => {
    await writeLlama(join(folder, 'full'), { max_position_embeddings: 8192 });
    await writeLlama(join(folder, 'window'), { model_type: 'mistral', num_key_value_heads: 2, sliding_window: 512 });
    await writeLlama(join(folder, 'other'), { model_type: 'mystery' });
    return [folder];
  });
  await page.goto(s.link);
  const details = page.getByLabel('Details');
  // 2 heads of 16 for keys and for values, 2 bytes each: 128 bytes per token in the only layer.
  for (const [name, cache] of [
    ['full', '1.05 MB'],
    ['window', '65.5 KB'],
  ]) {
    await model(page, name).click();
    await expect(details).toContainText('8,192 tokens');
    await expect(details).toContainText(`KV cache${cache}`);
    await page.getByRole('button', { name: 'All models' }).click();
  }
  await model(page, 'other').click();
  await expect(details).toContainText('No estimate of the KV cache. The architecture mystery is not supported.');
  await expect(details.getByLabel('Context length')).toHaveCount(0);
});
