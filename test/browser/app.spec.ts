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
  reloadWith,
  section,
  tab,
  test,
} from './app.ts';
import { TENSOR, writeLlama, writeQuantized } from './serve.ts';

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
  await expect(details).toContainText('Above noise4 of 256');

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

test('the roofline diagram follows the workload', async ({ page }) => {
  await pretendGpu(page, [GPU], BENCH);
  await openDemo(page);
  await section(page, 'Roofline').click();
  const diagram = page.locator('.roofline svg'),
    prompt = page.getByLabel('Prompt tokens');
  await expect(diagram).toContainText('prefill');
  await expect(diagram).not.toContainText('65,536');
  // The size of the diagram is known by then, and it stays the same.
  await page.evaluate(() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done))));
  // Each token of the prompt takes 26,751,488 operations, and the pass reads 45,114,368 bytes of weights. For 131,072 tokens
  // these are more than 77,000 operations for each byte.
  await prompt.fill((await prompt.getAttribute('max'))!);
  await expect(diagram).toContainText('65,536');
  await prompt.fill('0');
  await expect(diagram).not.toContainText('65,536');
});

test('all texts of the roofline diagram can be read, whatever its width', async ({ page }) => {
  await pretendGpu(page, [GPU], BENCH);
  await openDemo(page);
  await section(page, 'Roofline').click();
  const longest = page.getByLabel('Prompt tokens');
  await longest.fill((await longest.getAttribute('max'))!);
  await expect(page.locator('.page-host')).toContainText('131,072');
  for (const width of [1280, 1000, 800, 620, 480]) {
    await page.setViewportSize({ width, height: 900 });
    const unreadable = () =>
      page.locator('.roofline svg').evaluate(diagram => {
        const area = diagram.getBoundingClientRect(),
          all = [...diagram.querySelectorAll('text')].map(t => ({ text: t.textContent, box: t.getBoundingClientRect() })),
          problems = all.filter(x => x.box.left < area.left || x.box.right > area.right).map(x => `${x.text} is cut off`),
          // The numbers below the diagram stand in one line.
          axis = all.filter(x => /^[\d,/]+$/.test(x.text!) && x.box.top > area.bottom - 45).sort((a, b) => a.box.left - b.box.left);
        axis.forEach((x, i) => {
          if (i && x.box.left < axis[i - 1].box.right + 4) problems.push(`${axis[i - 1].text} touches ${x.text}`);
        });
        return axis.length < 3 ? ['no axis'] : problems;
      });
    await expect.poll(unreadable, { message: `${width} pixels` }).toEqual([]);
  }
});

test('the KV cache precision counts on every page', async ({ page }) => {
  await pretendGpu(page, [GPU], BENCH);
  await openDemo(page);
  await section(page, 'Roofline').click();
  const cache = page.getByRole('group', { name: 'KV cache precision' }),
    result = page.locator('.page-host');
  await expect(cache.getByRole('button', { pressed: true })).toHaveText('16');
  await expect(result).toContainText('TTFT, lower bound');
  await expect(result).not.toContainText('16-bit arithmetic');
  await cache.getByRole('button', { name: '8', exact: true }).click();
  // By hand: with half the cache of the test above, a step reads 45,114,368 + 1,152 × 6,144 bytes in 522 µs. 27.4 ms for the
  // prompt and 255 steps are 160 ms for 256 tokens. Some engines also calculate with 8 bits then, and the benchmark did not.
  await expect(result).toContainText('1,595 tokens/sper request, TTFT included, upper bound for 16-bit arithmetic');
  await expect(result).toContainText('160 msend-to-end latency for 256 output tokens, lower bound for 16-bit arithmetic');

  await section(page, 'Models').click();
  await page.getByLabel('Lenses').getByText('Memory traffic').click();
  await expect(page.getByLabel('Workload')).toContainText('KV cache, 8-bit 7.08 MB');
  await expect(page.getByLabel('Workload')).toContainText('1,595 tok/s');
  await expect(page.getByLabel('Details')).toContainText('One sequence, 8-bit KV cache.');
});

test('FP8 weights appear with their scale, and packed ones as not checked', async ({ page, serve }) => {
  const s = await serve(async folder => {
    await writeQuantized(join(folder, 'fp8'));
    return [folder];
  });
  await page.goto(s.link);
  await model(page, 'fp8').click();
  await tab(page, 'Findings').click();
  // 39 of 78 bytes: the FP8 matrix has 15 numbers and 6 scales of 4 bytes.
  await expect(page.locator('.stage-host')).toContainText('1 tensor not checked, 50% of the model');
  await page.getByLabel('Filter tensors').fill(TENSOR);
  await page.getByLabel('Filter tensors').press('Enter');
  const details = page.getByLabel('Details');
  // The stored numbers go from -2 to 4, and the largest ones share the scale 1000.
  await expect(details).toContainText('Range−2000 to 3000');
  await expect(details).toContainText('Scaleone for 2 × 2 weights');
});

test('says what does not fit in memory', async ({ page, serve }) => {
  const s = await serve(async folder => {
      await writeLlama(join(folder, 'llama'));
      return [folder];
    }),
    result = page.locator('.page-host');
  await page.goto(s.link);
  await expect(model(page, 'llama')).toBeVisible();
  // The weights are 13,664 numbers of 4 bytes, 54,656 bytes. The cache of a request holds 1,279 tokens of 128 bytes, 163,712 bytes.
  for (const [memory, users, text] of [
    [40e3, 1, 'Out of memory: the weights need 54.7 KB, and only 40.0 KB are available.'],
    [100e3, 1, 'Out of memory: the weights fit, but not the KV cache of a request of this length.'],
    [250e3, 1, 'At most 1 request of this length fits in GPU memory.'],
    [250e3, 2, 'Out of memory at concurrency 2: at most 1 request of this length fits.'],
    [600e3, 4, 'Out of memory at concurrency 4: at most 3 requests of this length fit.'],
  ] as const) {
    await page.unrouteAll();
    await pretendGpu(page, [{ ...GPU, memory }], BENCH);
    await reloadWith(page, 'speed', { users });
    await section(page, 'Roofline').click();
    await expect(result).toContainText(text);
  }
});

test('a checkpoint that engines compute with 8 bits has no limit for compute', async ({ page, serve }) => {
  await pretendGpu(page, [GPU], BENCH);
  const s = await serve(async folder => {
    await writeLlama(join(folder, 'fp8'), { quantization_config: { quant_method: 'fp8' } });
    return [folder];
  });
  await page.goto(s.link);
  await section(page, 'Roofline').click();
  const result = page.locator('.page-host');
  await expect(result).toContainText('TTFT, unknown');
  await expect(result).toContainText('The limits count only memory traffic. Engines compute this checkpoint with fewer than 16 bits');
  await expect(result.getByRole('heading', { name: 'Roofline' })).toHaveCount(0); // No diagram without a ceiling for compute.
  await page.getByRole('group', { name: 'Weight precision' }).getByRole('button', { name: '16' }).click();
  await expect(result).toContainText('TTFT, lower bound');
  await expect(result.getByRole('heading', { name: 'Roofline' })).toBeVisible();
});

test('the roofline of a server uses the KV cache that the server reports', async ({ page, serve }) => {
  await pretendGpu(page, [GPU], BENCH);
  const s = await serve(async folder => {
    await writeLlama(join(folder, 'llama'));
    return [folder];
  });
  /** The page after a load test with this cache type. The server is not needed for that. */
  const results = async (cache: string | null) => {
    const p = (x: number) => ({ p50: x, p95: x }),
      gpu = { util: 90, memUtil: null, power: null, memUsed: null, slowed: [] },
      size = { prompt: 512, output: 128 };
    await reloadWith(page, 'run', {
      plan: { url: 'http://localhost:8000', model: 'llama', ...size, users: [1], vocab: 100 },
      levels: [{ users: 1, requests: 8, failed: 0, seconds: 5, ...size, total: 637_500, ttft: p(1e-5), itl: p(2e-6), perToken: 2e-6, gpu }],
      before: { t: 0, engine: 'vLLM', config: cache === null ? {} : { cache_dtype: cache }, preemptions: null },
      after: null,
      at: 0,
      engine: 'vLLM',
      files: '',
    });
    await section(page, 'Serving').click();
    await page.getByLabel('Model files').selectOption({ label: 'llama' });
  };
  const host = page.locator('.page-host'),
    share = host.locator('tbody td').nth(2);
  await page.goto(s.link);
  await expect(model(page, 'llama')).toBeVisible();
  // By hand. A pass reads 10,464 weights of 4 bytes. The 127 steps after the prompt read 576 tokens on average, 128 bytes each
  // with 16 bits. With the 24.2 µs that 1 TFLOPS needs for the prompt, 128 tokens take 171 µs.
  await results('auto');
  await expect(host).toContainText('KV cache: 16-bit, the server reports auto');
  await expect(share).toHaveText('85.1%');
  // With half of the cache and without a limit for compute: 128 × 41,856 + 127 × 36,864 bytes, 100 µs.
  await results('fp8');
  await expect(host).toContainText('KV cache: 8-bit, the server reports fp8');
  await expect(host).toContainText('The limits count only memory traffic. With this KV cache, engines can compute with fewer than 16 bits');
  await expect(share).toHaveText('50%');

  await results('octave_k3v4');
  await expect(host).toContainText('No roofline, because the KV cache type octave_k3v4 is not supported.');
  await expect(share).toHaveText('–');
  // Other servers do not report it, so the user has to say what it is.
  await results(null);
  await expect(share).toHaveText('85.1%');
  await page.getByRole('group', { name: 'KV cache precision' }).getByRole('button', { name: '4-bit' }).click();
  await expect(share).toHaveText('38.3%');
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
  // 2 heads of 16 for keys and for values, 2 bytes each: 128 bytes per token in the only layer. With a window of 512 tokens, the
  // next token needs 511 earlier ones.
  for (const [name, cache] of [
    ['full', '1.05 MB'],
    ['window', '65.4 KB'],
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
