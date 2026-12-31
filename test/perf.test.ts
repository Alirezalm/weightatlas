import assert from 'node:assert/strict';
import { test } from 'node:test';
import {
  appleSpec,
  machineAdvice,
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
import { attainable, cacheBytes, estimate, modelShape, weightBytes, type Load, type Shape } from '../src/core/perf.ts';
import { published, SUPPORTED } from './models/load.ts';
import {
  bestWithin,
  cacheType,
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

test('a measurement is compared with the spec sheet, in both directions', () => {
  const spec = { bandwidth: 300e9, flops: null },
    m = { gpus: [{ index: 0, spec }], cpu: { numa: [] }, memory: {}, software: [], os: 'Linux' } as unknown as Machine,
    titles = (best: number) =>
      machineAdvice(m, null, {
        at: 0,
        software: 'Linux',
        gpus: [{ index: 0, bandwidth: { best, median: best, runs: 1 } }],
        notes: [],
      }).map(a => a.title);
  assert.deepEqual(titles(180e9), ['Measured bandwidth of the GPU is 60% of the spec sheet']);
  assert.deepEqual(titles(270e9), []);
  assert.deepEqual(titles(330e9), ['Measured bandwidth of the GPU is 110% of the spec sheet']);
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
  maxContext: 4096,
  kvPerToken: 5,
  kvBits: 16,
  intermediate: null,
  kvHeads: 2,
  tied: false,
  windows: [Infinity, 100],
  dense: 1000,
  head: 100,
  experts: 0,
  matrices: { dense: 1000, head: 100, experts: 0 },
  quantizedMath: false,
  moe: null,
  stored: { dense: 2, head: 2, experts: 0 },
  resident: { params: 50, bytes: 100 },
  roles: new Map(),
};
const MOE: Shape = {
  ...shape,
  experts: 8000,
  matrices: { dense: 1000, head: 100, experts: 8000 },
  moe: { total: 8, used: 1 },
  stored: { dense: 2, head: 2, experts: 2 },
};
const load = (more: Partial<Load> = {}): Load => ({ precision: 'stored', cache: 'stored', prompt: 100, output: 100, users: 1, ...more });

test('speed limits follow from bytes and operations', () => {
  assert.equal(weightBytes(shape, 'stored'), 2300);
  assert.equal(weightBytes(shape, 4), 575);
  // The next token sees itself and 99 earlier ones in the second layer. Each token needs 5 numbers of 2 bytes in a layer.
  assert.equal(cacheBytes(shape, 300, 'stored'), (300 + 99) * 10);
  assert.deepEqual([cacheBytes(shape, 300, 8), cacheBytes(shape, 300, 4)], [(300 + 99) * 5, (300 + 99) * 2.5]);
  assert.equal(cacheBytes({ ...shape, kvBits: 8 }, 300, 'stored'), (300 + 99) * 5);
  const hw = { bandwidth: 1000, flops: null, memory: 18000 },
    e = estimate(shape, hw, load());
  assert.equal(e.bytesPerStep, 2200 + (150 + 100) * 10); // the embedding table is not read
  assert.equal(e.step, 4.7);
  assert.equal(e.prefill, null);
  assert.equal(e.limit, 'memory bandwidth');
  // The last of the 200 tokens is never processed, so 199 are in the cache.
  assert.equal(e.cachePerUser, (199 + 99) * 10);
  assert.equal(e.maxUsers, Math.floor((18000 - 2300) / 2980));
  assert.equal(estimate(shape, { ...hw, flops: 1 }, load()).limit, 'compute');
});

test('a pass reads all weights but the embedding table, and at least the experts of one token', () => {
  const read = (s: Shape, more: Partial<Load>) => {
    const e = estimate(s, { bandwidth: 1000, flops: 1e5, memory: 1e6 }, load(more));
    return [e.weightsPerPass, e.mostPerPass];
  };
  // 1000 parameters in the layers and 100 in the output layer. The 50 of the embedding table are looked up, not read.
  assert.deepEqual(read(shape, {}), [2200, 2200]);
  assert.deepEqual(read(shape, { precision: 4 }), [550, 550]);
  // One of eight experts, 2000 bytes, is enough if all requests are routed to it. Three requests can need three.
  assert.deepEqual(read(MOE, {}), [2200 + 2000, 2200 + 2000]);
  assert.deepEqual(read(MOE, { users: 3 }), [2200 + 2000, 2200 + 6000]);
  assert.deepEqual(read(MOE, { users: 64 }), [2200 + 2000, 2200 + 16000]);
  assert.deepEqual(read(MOE, { users: 64, precision: 4 }), [550 + 500, 550 + 4000]);
  // The work of a token is known exactly: one expert, whichever it is.
  const ops = (s: Shape) => estimate(s, { bandwidth: 1000, flops: 1e5, memory: 1e6 }, load()).opsPerStep;
  assert.equal(ops(MOE) - ops(shape), 2 * 1000);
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
      const e = estimate(s, { bandwidth: 1000, flops: 1e5, memory: 1e6 }, load({ prompt, output, users })),
        // The pass over the prompt yields the first token. With one output token, the numbers describe the step after it.
        steps = Math.max(1, output - 1),
        used = lookBack(prompt + 1, prompt + steps) / steps,
        name = `${prompt} + ${output}, ${users} users`;
      near(e.prefillOps, prompt * 2 * 1000 + 2 * 100 + lookBack(1, prompt) * 4 * 8, `${name}, prompt operations`);
      near(e.cachePerStep, users * used * 10, `${name}, cache`);
      near(e.bytesPerStep, 2200 + users * used * 10, `${name}, bytes per step`);
      near(e.opsPerStep, users * (2 * 1100 + used * 4 * 8), `${name}, operations per step`);
      // The cache keeps what the token after the last processed one would attend to, without that token itself.
      near(e.cachePerUser, (lookBack(prompt + output, prompt + output) - windows.length) * 10, `${name}, memory for the cache`);
    }
});

test('a request takes one pass over its prompt and one step for each further token', () => {
  const at = (users: number, flops: number | null) =>
    estimate(shape, { bandwidth: 1000, flops, memory: 1e6 }, load({ output: 101, users }));
  // By hand. Prompt: 100 tokens × 2 × 1000, plus 2 layers × 5050 attended tokens × 4 × 8, plus 2 × 100 for the output
  // layer, which only the last token needs. That is 523,400 operations, 5.234 s at 1e5 per second.
  // Step: 2200 bytes of weights and (150.5 + 100) × 10 bytes of cache per user, 1000 per second.
  const one = at(1, 1e5);
  assert.equal(one.prefill, 5.234);
  assert.ok(Math.abs(one.step - 4.705) < 1e-9);
  assert.ok(Math.abs(one.latency - (5.234 + 100 * 4.705)) < 1e-9, `${one.latency}`);
  assert.ok(Math.abs(one.perUser - 101 / one.latency) < 1e-9);
  // While a request makes its 101 passes over 2200 bytes of weights, both users read the cache 100 times. The engine can put
  // the prompts into the same passes, and memory needs longer than compute, so the prompts cost no extra time.
  const two = at(2, 1e5);
  assert.ok(Math.abs(two.latency - (101 * 2.2 + 2 * 100 * 2.505)) < 1e-9, `${two.latency}`);
  assert.ok(Math.abs(two.total - (2 * 101) / two.latency) < 1e-9);
  // With little compute the operations decide: 523,400 for the prompt and 100 times 2 × 1100 + 250.5 × 4 × 8.
  assert.ok(Math.abs(at(2, 1e3).latency - (2 * (523_400 + 100 * 10_216)) / 1e3) < 1e-9);
  // Without a compute speed, the prompt still has to read the weights once.
  assert.equal(at(1, null).prefill, null);
  assert.ok(Math.abs(at(1, null).latency - (2.2 + 100 * 4.705)) < 1e-9);
});

test('compute measured with 16 bits is no limit for checkpoints that are computed with fewer', async () => {
  const hw = { bandwidth: 1e12, flops: 1e14, memory: 1e11 },
    limited = async (name: string, more: Partial<Load> = {}) => {
      const e = estimate(modelShape(await published(name)) as Shape, hw, load(more));
      assert.equal(e.prefill === null, e.stepCompute === null);
      return e.stepCompute !== null;
    };
  // These quantize the activations too, as their config says.
  for (const name of ['qwen3-0.6b-fp8', 'llama-3.2-1b-w8a8', 'llama-3.1-8b-nvfp4', 'tinyllama-bnb-8bit'])
    assert.equal(await limited(name), false, name);
  // In all other formats only the weights are packed, and engines unpack them to 16 bits.
  const others = SUPPORTED.filter(x => !/fp8|w8a8|nvfp4|bnb-8bit/.test(x));
  assert.ok(others.length > 20);
  for (const name of others) assert.equal(await limited(name), true, name);
  // The user asks what the weights would need with 16 bits.
  assert.equal(await limited('qwen3-0.6b-fp8', { precision: 16 }), true);
  // Without this config nobody knows whether engines unpack int8 weights or calculate with them.
  const unclear = modelShape(await published('llama-3.2-1b-w8a8', p => delete p.config.quantization_config)) as Shape;
  assert.equal(estimate(unclear, hw, load({})).stepCompute, null);
});

test('a checkpoint can ask for a KV cache with 8 bits', async () => {
  const half = await published('llama-3.2-1b-w8a8', p => {
      p.config.quantization_config.kv_cache_scheme = { num_bits: 8, type: 'float', strategy: 'tensor', dynamic: false, symmetric: true };
    }),
    full = modelShape(await published('llama-3.2-1b-w8a8')) as Shape;
  assert.equal(full.kvBits, 16);
  assert.equal(cacheBytes(modelShape(half) as Shape, 100, 'stored'), cacheBytes(full, 100, 'stored') / 2);
  // Older files of ModelOpt have only a name for it.
  const named = async (algorithm: unknown) => {
    const s = modelShape(await published('llama-3.2-1b-w8a8', p => (p.config.quantization_config.kv_cache_quant_algo = algorithm)));
    return typeof s === 'string' ? s : s.kvBits;
  };
  assert.deepEqual([await named(null), await named('FP8'), await named('NVFP4')], [16, 8, 4]);
  assert.equal(await named('FP3'), 'The config asks for a KV cache of type FP3, which is not supported.');
  const broken = await published('llama-3.2-1b-w8a8', p => (p.config.quantization_config.kv_cache_scheme = { num_bits: 'eight' }));
  assert.equal(modelShape(broken), 'The config asks for a KV cache of type eight, which is not supported.');
});

test('with fewer than 16 bits, the limits say that they are for 16-bit arithmetic', async () => {
  const s = modelShape(await published('qwen3-0.6b')) as Shape,
    fp8 = modelShape(await published('qwen3-0.6b-fp8')) as Shape,
    hw = { bandwidth: 1e12, flops: 1e14, memory: 1e11 },
    only = (x: Shape, more: Partial<Load>, flops: number | null = 1e14) => estimate(x, { ...hw, flops }, load(more)).for16Bit;
  assert.equal(only(s, {}), false);
  assert.equal(only(s, { precision: 16, cache: 16 }), false);
  // Engines unpack GPTQ to 16 bits, but calculate with FP8 weights or an FP8 cache directly. Nobody knows which one the user means.
  assert.equal(only(s, { precision: 8 }), true);
  assert.equal(only(s, { cache: 8 }), true);
  assert.equal(only({ ...s, kvBits: 8 }, {}), true);
  // Without a limit for compute, only the memory counts, and that holds for any arithmetic.
  assert.equal(only(s, { precision: 8 }, null), false);
  assert.equal(only(fp8, {}), false);
  assert.equal(only(fp8, { precision: 4 }), true);
});

test('what limits several requests together can differ from what limits a decode step', () => {
  const at = (more: Partial<Load>) => estimate(shape, { bandwidth: 1000, flops: 2e4, memory: 1e6 }, load({ users: 8, ...more }));
  // By hand, for 8 requests of 100 + 100 tokens. A step reads 2200 + 8 × 2500 bytes, 22.2 s, and does 8 × (2200 + 250 × 32)
  // operations, 4.08 s. All steps and prompts together read 100 × 2200 + 8 × 99 × 2500 bytes, 2200 s, and do
  // 8 × (523,400 + 99 × 10,200) operations, 613 s.
  assert.deepEqual([at({}).limit, at({}).limitTogether], ['memory bandwidth', 'memory bandwidth']);
  // With long prompts and short replies, compute decides although each decode step waits for memory.
  const long = at({ prompt: 1000, output: 2 });
  assert.deepEqual([long.limit, long.limitTogether], ['memory bandwidth', 'compute']);
});

test('roofline: the ceilings and the intensity of a workload agree with the times', () => {
  const hw = { bandwidth: 100, flops: 1000, memory: 1e6 },
    e = estimate(shape, hw, load({ users: 4 }));
  assert.equal(attainable(hw, 2), 200);
  assert.equal(attainable(hw, 10), 1000);
  assert.equal(attainable(hw, 50), 1000);
  // Work divided by the attainable speed is the step time, whichever ceiling applies.
  assert.ok(Math.abs(e.opsPerStep / attainable(hw, e.opsPerStep / e.bytesPerStep) - e.step) < 1e-9);
  assert.ok(Math.abs(e.prefillOps / attainable(hw, e.prefillOps / e.weightsPerPass) - e.prefill!) < 1e-9);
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
  const est = (step: number) => (users: number) => ({ step, total: users / step, limit: 'memory bandwidth' }) as any;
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
    diagnose([at(1, 0.003), at(4, 0.0044), at(16, 0.0068)], u => est(limits[u])(u), null, null, null)
      .map(x => x.title)
      .join('|'),
    /Fixed overhead of about 1\.[45] ms/,
  );
  // More requests to an MoE model can need more experts, so the time above the limit is not only overhead.
  assert.doesNotMatch(
    diagnose(
      [at(1, 0.003), at(4, 0.0044), at(16, 0.0068)],
      u => ({ ...est(limits[u])(u), weightsPerPass: 1, mostPerPass: u }),
      null,
      null,
      null,
    )
      .map(x => x.title)
      .join('|'),
    /Fixed overhead/,
  );
  assert.match(diagnose([a], est(0.01), null, null, null)[0].title, /only 10%/);
});

test('a server that queues requests does not exceed the roofline', () => {
  const requests = (output: number, wait: number, perToken: number): RequestResult[] =>
      Array.from({ length: 8 }, () => ({
        ok: true,
        start: 0,
        first: wait,
        end: wait + (output - 1) * perToken,
        prompt: 100,
        output,
        gaps: Array(output - 1).fill(perToken),
      })),
    titles = (output: number, wait: number, perToken: number) =>
      // One step for all 8 requests needs at least 80 ms, and one for a single request 10 ms.
      diagnose(
        [summarise(8, requests(output, wait, perToken), [])],
        users => ({ step: 0.01 * users, total: 100, limit: 'memory bandwidth' }) as any,
        null,
        null,
        null,
      ).map(x => x.title);
  // It serves one request after another, so each one is fast once it is its turn. 8 × 100 tokens in 9 s are 89 per second.
  assert.deepEqual(titles(100, 8, 0.0101), []);
  // No order of the work allows 8 × 100 tokens in 2 s.
  assert.deepEqual(titles(100, 1, 0.0101), ['Measured throughput exceeds the roofline (400%)']);
});

test('replies of one token say nothing about the time between tokens', () => {
  const one = { ok: true, start: 0, first: 0.5, end: 0.5, prompt: 100, output: 1, gaps: [] };
  assert.deepEqual(
    diagnose([summarise(1, [one], [])], () => ({ step: 0.01, total: 100, limit: 'memory bandwidth' }) as any, null, null, null),
    [],
  );
});

test('reads the type of the KV cache that vLLM reports', () => {
  const reported = readServer(parsePrometheus('vllm:cache_config_info{block_size="16",cache_dtype="fp8_e4m3"} 1.0'), 0);
  assert.equal(cacheType(reported.config.cache_dtype), 8);
  assert.deepEqual(['auto', 'bfloat16', 'fp8', 'int8_per_token_head', 'nvfp4_4over6', 'int4_per_token_head'].map(cacheType), [
    'stored',
    16,
    8,
    8,
    4,
    4,
  ]);
  // Keys and values have different numbers of bits in some of these, and others are not known here.
  assert.deepEqual(['turboquant_4bit_nc', 'octave_k3v4', 'fp8x', ''].map(cacheType), [null, null, null, null]);
});
