import assert from 'node:assert/strict';
import { test } from 'node:test';
import {
  appleSpec,
  machineAdvice,
  parseBench,
  nvidiaGpus,
  nvidiaLive,
  nvidiaSpec,
  parseCpuinfo,
  parseIoreg,
  parseMeminfo,
  parseNetstat,
  parseTopology,
  parseVmStat,
  type Machine,
} from '../src/core/hardware.ts';
import { attainable, cacheBytes, estimate, loadedParams, modelShape, weightBytes, type Precision, type Shape } from '../src/core/perf.ts';
import {
  bestWithin,
  diagnose,
  histoMean,
  modelBase,
  parsePrometheus,
  rate,
  readServer,
  summarise,
  type RequestResult,
} from '../src/core/serving.ts';

test('reads nvidia-smi, including values a card does not report', () => {
  const { gpus, driver } = nvidiaGpus(
    '0, NVIDIA H100 80GB HBM3, 81559, 550.54.15, 1980, 2619, 700.00, 5, 16, Disabled, Enabled, Disabled, Default\n1, NVIDIA L4, 23034, 550.54.15, 2040, 6251, 72.00, 4, 16, Enabled, [N/A], [N/A], Default\n',
  );
  assert.equal(driver, '550.54.15');
  assert.equal(gpus[0].memory, 81559 * 2 ** 20);
  assert.equal(gpus[0].spec!.bandwidth, 3350e9);
  assert.equal(gpus[1].spec!.bandwidth, 300e9);
  assert.deepEqual(
    gpus[1].modes!.map(m => m[0]),
    ['Persistence', 'Compute mode'],
  );
  const live = nvidiaLive(
    '0, 98, 61, 70000, 695.12, 1500, 71, 5, 8, 0x0000000000000024\n1, 0, 0, 5, [N/A], 210, 33, 1, 16, 0x0000000000000001',
  );
  assert.deepEqual(live[0].slowed, ['power limit', 'software thermal slowdown']);
  assert.deepEqual(live[1].slowed, []); // idle is not a slowdown
  assert.equal(live[1].power, null);
  const m = { gpus, cpu: { numa: [] }, memory: {} } as unknown as Machine;
  const titles = machineAdvice(m, { gpus: live, swapUsed: 0 } as any, null).map(a => a.title);
  assert.ok(titles.includes('GPU 0 uses 8 of 16 PCIe lanes'));
  assert.ok(!titles.some(t => t.includes('GPU 1') && t.includes('generation'))); // low generation at idle is normal
});

test('matches GPU names to the right specification', () => {
  for (const [name, bw] of [
    ['NVIDIA A100-SXM4-80GB', 2039],
    ['NVIDIA A100 80GB PCIe', 1935],
    ['NVIDIA A10G', null],
    ['NVIDIA L40S', 864],
    ['NVIDIA L40', null],
    ['NVIDIA H100 PCIe', null],
    ['NVIDIA H200 NVL', 4800],
    ['NVIDIA GeForce RTX 4090', null],
  ] as const)
    assert.equal(nvidiaSpec(name)?.bandwidth ?? null, bw ? bw * 1e9 : null, name);
  assert.equal(appleSpec('Apple M5 Pro', 16)!.bandwidth, 307.2e9);
  assert.equal(appleSpec('Apple M4 Max', 32)!.bandwidth, 410e9);
  assert.equal(appleSpec('Apple M4 Max', 40)!.bandwidth, 546e9);
  assert.equal(appleSpec('Intel', 0), null);
});

test('reads topology, /proc and macOS tools', () => {
  const t = parseTopology(
    '\t\x1b[4mGPU0\tGPU1\tNIC0\tCPU Affinity\tNUMA Affinity\x1b[0m\nGPU0\t X \tNV18\tPIX\t0-31\t0\nGPU1\tNV18\t X \tSYS\t32-63\t1\nNIC0\tPIX\tSYS\t X \n\nLegend:\n',
  );
  assert.deepEqual(t, {
    labels: ['GPU0', 'GPU1', 'NIC0'],
    cells: [
      ['X', 'NV18', 'PIX'],
      ['NV18', 'X', 'SYS'],
      ['PIX', 'SYS', 'X'],
    ],
  });
  const cpu = parseCpuinfo(
    'processor\t: 0\nmodel name\t: Xeon\nphysical id\t: 0\ncore id\t: 0\nflags\t: avx2 avx512f amx_tile\n\nprocessor\t: 1\nmodel name\t: Xeon\nphysical id\t: 0\ncore id\t: 0\nflags\t: avx2\n',
  );
  assert.deepEqual(cpu, { name: 'Xeon', features: ['AVX2', 'AVX-512', 'AMX'], physical: 1, logical: 2 });
  assert.equal(parseMeminfo('MemTotal:       1000 kB\nMemAvailable:    400 kB\n').MemAvailable, 409600);
  assert.equal(
    parseIoreg(
      '"PerformanceStatistics" = {"Device Utilization %"=14,"In use system memory (driver)"=0,"In use system memory"=1154433024}\n"gpu-core-count" = 16',
    ).memUsed,
    1154433024,
  );
  assert.equal(
    parseVmStat(
      '(page size of 16384 bytes)\nPages wired down: 2.\nPages purgeable: 1.\nAnonymous pages: 4.\nPages occupied by compressor: 3.\n',
    ),
    8 * 16384,
  );
  assert.deepEqual(
    parseNetstat(
      'en0 1500 <Link#5> aa:bb 10 0 1000 20 0 2000 0\nutun0 1500 <Link#9> 1 0 30 2 0 40 0\nen0 1500 10.0/8 10.0.0.1 10 - 1000 20 - 2000 -',
    ),
    { en0: { rx: 1000, tx: 2000 }, utun0: { rx: 30, tx: 40 } },
  );
});

const shape: Shape = {
  name: 'x',
  layers: 2,
  hidden: 8,
  heads: 2,
  headDim: 4,
  vocab: 100,
  maxContext: null,
  kvPerLayerToken: 10,
  kvHeads: 2,
  tied: false,
  windows: [Infinity, 100],
  dense: 1000,
  head: 100,
  experts: 0,
  moe: null,
  stored: { dense: 2, head: 2, experts: 0 },
  resident: { params: 50, bytes: 100 },
};
test('speed limits follow from bytes and operations', () => {
  assert.equal(weightBytes(shape, 'stored'), 2300);
  assert.equal(weightBytes(shape, 4), 575);
  assert.equal(cacheBytes(shape, 300), (300 + 100) * 10); // the second layer keeps only its window
  const hw = { bandwidth: 1000, flops: null, memory: 20000, usable: 0.9 },
    e = estimate(shape, hw, { precision: 'stored', prompt: 100, output: 100, users: 1 });
  assert.equal(e.bytesPerStep, 2200 + (150 + 100) * 10); // the embedding table is not read
  assert.equal(e.step, 4.7);
  assert.equal(e.prefill, null);
  assert.equal(e.limit, 'memory bandwidth');
  assert.equal(e.maxUsers, Math.floor((18000 - 2300) / 3000));
  assert.equal(estimate(shape, { ...hw, flops: 1 }, { precision: 'stored', prompt: 100, output: 100, users: 1 }).limit, 'compute');
  const moe = { ...shape, experts: 8000, moe: { total: 8, used: 1 }, stored: { dense: 2, head: 2, experts: 2 } };
  const one = estimate(moe, hw, { precision: 'stored', prompt: 100, output: 100, users: 1 }).bytesPerStep,
    many = estimate(moe, hw, { precision: 'stored', prompt: 100, output: 100, users: 64 }).bytesPerStep;
  assert.equal(one, 4700 + 2000); // one of eight experts
  assert.ok(many - 64 * 2500 - 2200 > 15900); // nearly all of them
});

test('a prompt reads the weights its tokens need, and never the embedding table', () => {
  const read = (s: Shape, precision: Precision, prompt: number) =>
    estimate(s, { bandwidth: 1000, flops: 1e5, memory: 1e6, usable: 1 }, { precision, prompt, output: 1, users: 1 }).prefillBytes;
  // 1000 parameters in the layers and 100 in the output layer. The 50 of the embedding table are looked up, not read.
  assert.equal(read(shape, 'stored', 10), 2200);
  assert.equal(read(shape, 16, 10), 2200);
  assert.equal(read(shape, 4, 10), 550);
  // Every prompt needs all of these 1100. Only the experts depend on its length: 1/8 for one token, 1 - (7/8)² for two.
  const moe: Shape = { ...shape, experts: 8000, moe: { total: 8, used: 1 }, stored: { dense: 2, head: 2, experts: 2 } };
  assert.equal(read(moe, 'stored', 1), 2200 + 2000);
  assert.equal(read(moe, 'stored', 2), 2200 + 3750);
  assert.equal(read(moe, 4, 1), 550 + 500);
  assert.ok(Math.abs(read(moe, 'stored', 1000) - 18200) < 1e-9);
});

test('attention and cache equal the sum over every single token', () => {
  const windows = [Infinity, 100, 7],
    s: Shape = { ...shape, layers: 3, windows };
  // A token attends to itself and to the earlier tokens that are still in the window of the layer.
  const lookBack = (from: number, to: number) => {
    let sum = 0;
    for (let i = from; i <= to; i++) for (const w of windows) sum += Math.min(w, i);
    return sum;
  };
  const near = (a: number, b: number, what: string) => assert.ok(Math.abs(a - b) <= 1e-9 * b, `${what}: ${a} is not ${b}`);
  // The windows are left during the prompt, during the reply, or not at all.
  for (const [prompt, output] of [
    [1, 1],
    [3, 2],
    [50, 30],
    [90, 41],
    [250, 100],
    [300, 1],
  ])
    for (const users of [1, 5]) {
      const e = estimate(s, { bandwidth: 1000, flops: 1e5, memory: 1e6, usable: 1 }, { precision: 'stored', prompt, output, users }),
        // The pass over the prompt yields the first token. With one output token, the numbers describe the step after it.
        steps = Math.max(1, output - 1),
        used = lookBack(prompt + 1, prompt + steps) / steps,
        name = `${prompt} + ${output}, ${users} users`;
      near(e.prefillOps, prompt * 2 * 1000 + 2 * 100 + lookBack(1, prompt) * 4 * 8, `${name}, prompt operations`);
      near(e.cachePerStep, users * used * 10, `${name}, cache`);
      near(e.bytesPerStep, 2200 + users * used * 10, `${name}, bytes per step`);
      near(e.opsPerStep, users * (2 * 1100 + used * 4 * 8), `${name}, operations per step`);
    }
});

test('a request takes one pass over its prompt and one step for each further token', () => {
  const at = (users: number, flops: number | null) =>
    estimate(shape, { bandwidth: 1000, flops, memory: 1e6, usable: 1 }, { precision: 'stored', prompt: 100, output: 101, users });
  // By hand. Prompt: 100 tokens × 2 × 1000, plus 2 layers × 5050 attended tokens × 4 × 8, plus 2 × 100 for the output
  // layer, which only the last token needs. That is 523,400 operations, 5.234 s at 1e5 per second.
  // Step: 2200 bytes of weights and (150.5 + 100) × 10 bytes of cache per user, 1000 per second.
  const one = at(1, 1e5);
  assert.equal(one.prefill, 5.234);
  assert.ok(Math.abs(one.step - 4.705) < 1e-9);
  assert.ok(Math.abs(one.latency - (5.234 + 100 * 4.705)) < 1e-9, `${one.latency}`);
  assert.ok(Math.abs(one.perUser - 101 / one.latency) < 1e-9);
  // Two users wait for both prompts and share every step.
  const two = at(2, 1e5);
  assert.ok(Math.abs(two.latency - (2 * 5.234 + 100 * 7.21)) < 1e-9, `${two.latency}`);
  assert.ok(Math.abs(two.total - (2 * 101) / two.latency) < 1e-9);
  // Without a compute speed, the prompt still has to read the weights once.
  assert.equal(at(1, null).prefill, null);
  assert.ok(Math.abs(at(1, null).latency - (2.2 + 100 * 4.705)) < 1e-9);
});

test('roofline: ceilings, workload intensity and benchmark output agree', () => {
  const hw = { bandwidth: 100, flops: 1000, memory: 1e6, usable: 1 },
    l = { precision: 'stored', prompt: 100, output: 100, users: 4 } as const,
    e = estimate(shape, hw, l);
  assert.equal(attainable(hw, 2), 200);
  assert.equal(attainable(hw, 10), 1000);
  assert.equal(attainable(hw, 50), 1000);
  // Work divided by the attainable speed is the step time, whichever ceiling applies.
  assert.ok(Math.abs(e.opsPerStep / attainable(hw, e.opsPerStep / e.bytesPerStep) - e.step) < 1e-9);
  assert.ok(Math.abs(e.prefillOps / attainable(hw, e.prefillOps / e.prefillBytes) - e.prefill!) < 1e-9);
  assert.deepEqual(parseBench('usable 5\nnoise here now\nsweep 1.0 2e11\nsweep 2 4e11\nsweep 3 nan\nbandwidth 2.9e11\nflops 0\n'), {
    usable: 5,
    bandwidth: 2.9e11,
    sweep: [
      [1, 2e11],
      [2, 4e11],
    ],
  });
  assert.equal(parseBench('bandwidth 1').sweep, undefined);
});

test('model shape: tied copies are counted once, unsuitable models say why', () => {
  const t = (name: string, params: number, layer = -1) => ({ name, params, bytes: params * 2, layer, role: name });
  const m = (config: any, issues: string[] = []) =>
    ({
      name: 'm',
      issues,
      config,
      tensors: [t('model.embed_tokens.weight', 100), t('lm_head.weight', 100), t('mlp.up_proj.weight', 1000, 0)],
    }) as any;
  const c = { num_hidden_layers: 1, num_attention_heads: 2, hidden_size: 8 };
  assert.equal(weightBytes(modelShape(m({ ...c, tie_word_embeddings: true })) as Shape, 'stored'), 2200);
  assert.equal(weightBytes(modelShape(m({ ...c, tie_word_embeddings: false })) as Shape, 'stored'), 2400);
  assert.equal(loadedParams(m({ ...c, tie_word_embeddings: true })), 1100);
  assert.equal(loadedParams(m({ ...c, tie_word_embeddings: false })), 1200);
  assert.equal(loadedParams({ ...m(null), params: 1200 }), 1200);
  for (const bad of [m(null), m({ ...c, model_type: 'bert' }), m({ ...c, kv_lora_rank: 1 }), m(c, ['Missing shard: a'])])
    assert.equal(typeof modelShape(bad), 'string');
});

const METRICS = `# HELP x
vllm:num_requests_running{engine="0",model_name="Qwen/Qwen3-8B"} 3.0
vllm:num_requests_running{engine="1",model_name="Qwen/Qwen3-8B"} 2.0
vllm:num_requests_waiting{engine="0",model_name="Qwen/Qwen3-8B"} 1.0
vllm:kv_cache_usage_perc{engine="0"} 0.5
vllm:generation_tokens_total{engine="0"} 1000.0
vllm:iteration_tokens_total_sum{engine="0"} 7.0
vllm:time_to_first_token_seconds_bucket{engine="0",le="0.1"} 0.0
vllm:time_to_first_token_seconds_bucket{engine="0",le="0.2"} 10.0
vllm:time_to_first_token_seconds_bucket{engine="0",le="+Inf"} 10.0
vllm:time_to_first_token_seconds_count{engine="0"} 10.0
vllm:time_to_first_token_seconds_sum{engine="0"} 1.5
vllm:cache_config_info{block_size="16",gpu_memory_utilization="0.9"} 1.0`;
test('reads vLLM metrics', () => {
  const s = readServer(parsePrometheus(METRICS), 0);
  assert.deepEqual(
    [s.engine, s.model, s.running, s.waiting, s.kvUsage, s.generated, s.config.block_size],
    ['vLLM', 'Qwen/Qwen3-8B', 5, 1, 0.5, 1000, '16'],
  );
  assert.equal(histoMean(s.ttft, null), 0.15);
  assert.equal(histoMean({ sum: 3.5, count: 14 }, s.ttft), 0.5); // only what is new
  assert.equal(histoMean(s.ttft, s.ttft), null);
  assert.equal(rate(10, 20, 1), null); // server restarted
  assert.equal(modelBase('/x/models--mlx-community--Qwen3-0.6B-4bit/snapshots/73e3'), 'qwen3-0.6b-4bit');
  assert.equal(modelBase('Qwen/Qwen3-8B'), modelBase('/data/Qwen3-8B/'));
});

test('load test summary and diagnosis', () => {
  const r = (start: number, output = 11): RequestResult => ({
    ok: true,
    start,
    first: start + 0.5,
    end: start + 1.5,
    prompt: 100,
    output,
    gaps: Array(10).fill(0.1),
  });
  const a = summarise(1, [r(0)], []),
    b = summarise(4, [r(0), r(0), r(0), { ...r(0), ok: false, error: 'HTTP 500' }], []);
  assert.ok(Math.abs(a.total - 11 / 1.5) < 1e-9);
  assert.ok(Math.abs(a.perToken - 0.1) < 1e-9);
  assert.equal(b.failed, 1);
  assert.equal(bestWithin([a, b], { ttft: 1, perToken: 0.2 }), a);
  assert.equal(bestWithin([a], { ttft: 0.1, perToken: 0.2 }), null);
  const est = (step: number) => () => ({ step, limit: 'memory bandwidth' }) as any;
  assert.match(
    diagnose([a, b], est(0.08), null, null, null)
      .map(x => x.title)
      .join('|'),
    /1 request failed.*80% of the memory bandwidth bound/,
  );
  assert.match(diagnose([a], est(0.2), null, null, null)[0].title, /exceeds the roofline/);
  const at = (users: number, ms: number) => ({ ...a, users, itl: { p50: ms, p95: ms } }),
    limits: Record<number, number> = { 1: 0.0015, 4: 0.003, 16: 0.0053 };
  assert.match(
    diagnose([at(1, 0.003), at(4, 0.0044), at(16, 0.0068)], u => ({ step: limits[u], limit: 'memory bandwidth' }) as any, null, null, null)
      .map(x => x.title)
      .join('|'),
    /Fixed overhead of about 1\.[45] ms/,
  );
  assert.match(diagnose([a], est(0.01), null, null, null)[0].title, /only 10%/);
});
