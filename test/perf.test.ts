import assert from 'node:assert/strict';
import { test } from 'node:test';
import {
  appleSpec,
  machineAdvice,
  NV_LIVE,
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
import type { Cache } from '../src/core/arch.ts';
import { attainable, cacheBytes, estimate, modelShape, weightBytes, type Load, type Shape } from '../src/core/perf.ts';
import { published, SUPPORTED } from './models/load.ts';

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

test('what a Jetson does not report is unknown, not zero', () => {
  // The real output on an Orin NX with JetPack 6.
  const { gpus } = nvidiaGpus(
      '0, Orin (nvgpu), [N/A], 540.5.0, [N/A], [N/A], [N/A], [N/A], [N/A], [N/A], [N/A], [N/A], [N/A], b1daf7fc-9537-5e5e-a079-0f55914fb847\n',
    ),
    live = nvidiaLive('0, [N/A], [N/A], [N/A], [N/A], [N/A], [N/A], [N/A], [N/A]\n', NV_LIVE.slice(0, -1));
  assert.deepEqual([gpus[0].name, gpus[0].memory, gpus[0].modes], ['Orin (nvgpu)', null, []]);
  assert.deepEqual([live[0].util, live[0].memUsed, live[0].clock, live[0].temp], [null, null, null, null]);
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

/** Keys and values with 5 numbers for each token, in 2 heads of size 4. */
const kv = (window: number, more: Partial<Cache> = {}): Cache => ({
  ...{ kind: 'kv', from: ['self_attn.k_proj', 'self_attn.v_proj'], numbers: 5, tokens: 1, window, reads: Infinity, ops: 4 * 8 },
  ...more,
});
const shape: Shape = {
  name: 'x',
  layers: 2,
  hidden: 8,
  heads: 2,
  headDim: 4,
  vocab: 100,
  maxContext: 4096,
  attention: 'Multi-head',
  kvBits: 16,
  intermediate: null,
  kvHeads: 2,
  tied: false,
  windows: [Infinity, 100],
  caches: [[kv(Infinity)], [kv(100)]],
  dense: 1000,
  head: 100,
  experts: 0,
  matrices: { dense: 1000, head: 100, experts: 0 },
  quantizedMath: false,
  moe: null,
  stored: { dense: 2, head: 2, experts: 0 },
  resident: { params: 50, bytes: 100 },
  spare: { copy: 0, draft: 0, table: 0 },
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
    s: Shape = { ...shape, layers: 3, windows, caches: windows.map(w => [kv(w)]) };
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

test('caches that share, select or compress entries equal the sum over every single token, too', () => {
  // Four tokens share an entry and an index selects 20 of them. The keys of the index have 3 numbers with 40 bits in total.
  const shared = kv(Infinity, { tokens: 4, reads: 20 }),
    index = kv(Infinity, { kind: 'index', numbers: 3, bits: 40, tokens: 4, ops: 6, selects: 20 }),
    // Another layer has read the same entries in this step, and keeps them.
    again = kv(Infinity, { tokens: 4, reads: 50, numbers: 0 }),
    near = kv(30, { reads: 9 }),
    // A state that every token changes, with 7 numbers of 32 bits, and the last 3 inputs of a convolution.
    state = kv(2, { kind: 'state', numbers: 7, bits: 7 * 32, reads: 1, ops: 11 }),
    last = kv(4, { kind: 'state', numbers: 3, bits: 3 * 16, ops: 0 }),
    layers = [[shared, index], [near], [again], [state, last]],
    s: Shape = { ...shape, layers: 4, caches: layers };
  /** The entries that token number `i` reads, one by one. An entry is complete when all of its tokens are there. */
  const entries = (c: Cache, i: number) => {
    const all: number[] = [];
    for (let e = 0; (e + 1) * c.tokens <= i; e++) if (i - e * c.tokens <= c.window) all.push(e);
    // Without a choice, nobody has to read the index. The last token of an entry still writes it.
    if (c.selects && all.length <= c.selects) return i % c.tokens === 0 ? 1 : 0;
    return Math.min(all.length, c.reads);
  };
  const sum = (from: number, to: number, f: (c: Cache) => number) => {
    let total = 0;
    for (let i = from; i <= to; i++) for (const c of layers.flat()) total += entries(c, i) * f(c);
    return total;
  };
  const equal = (a: number, b: number, what: string) => assert.ok(Math.abs(a - b) <= 1e-9 * b, `${what}: ${a} is not ${b}`),
    bytes = (c: Cache) => (c.bits ? c.bits / 8 : c.numbers * 2),
    ops = (keysAndValues: boolean) => (c: Cache) => ((c.kind === 'kv') === keysAndValues ? c.ops : 0);
  for (const [prompt, output] of [
    [1, 1],
    [3, 2],
    [50, 30],
    [79, 6],
    [82, 3],
    [90, 41],
    [250, 100],
  ]) {
    const e = estimate(s, { bandwidth: 1000, flops: 1e5, memory: 1e6 }, load({ prompt, output, users: 3 })),
      steps = Math.max(1, output - 1),
      step = (f: (c: Cache) => number) => (3 * sum(prompt + 1, prompt + steps, f)) / steps,
      name = `${prompt} + ${output}`;
    equal(e.cachePerStep, step(bytes), `${name}, cache`);
    equal(e.opsPerStep, 3 * 2 * 1100 + step(ops(true)), `${name}, operations per step`);
    equal(e.prefillOps, prompt * 2 * 1000 + 2 * 100 + sum(1, prompt, ops(true)), `${name}, prompt operations`);
    equal(e.otherOps.step, step(ops(false)), `${name}, index and state per step`);
    equal(e.otherOps.prompt, sum(1, prompt, ops(false)), `${name}, index and state per prompt`);
    // Everything stays in memory, also what no token reads at the moment. After the last processed token, 29 are in the window.
    const end = prompt + output - 1;
    assert.equal(
      e.cachePerUser,
      Math.floor(end / 4) * (10 + 5) + Math.min(end, 29) * 10 + 28 + Math.min(end, 3) * 6,
      `${name}, memory for the cache`,
    );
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
  // These quantize the activations too, as their config says. Some authors publish their models only in FP8.
  const fewer = /fp8|w8a8|nvfp4|bnb-8bit|^(minimax-m2|deepseek-v3(\.2)?|deepseek-v4(\.1)?-flash|glm-5\.3)$/;
  for (const name of SUPPORTED.filter(x => fewer.test(x))) assert.equal(await limited(name), false, name);
  // In all other formats only the weights are packed, and engines unpack them to 16 bits.
  const others = SUPPORTED.filter(x => !fewer.test(x));
  assert.ok(others.length > 20);
  for (const name of others) assert.equal(await limited(name), true, name);
  // The user asks what the weights would need with 16 bits.
  assert.equal(await limited('qwen3-0.6b-fp8', { precision: 16 }), true);
  // Qwen3.6 has a state with 32 bits next to keys and values with 16. DeepSeek V4 was trained with fewer.
  const only16 = async (name: string, more: Partial<Load>) => estimate(modelShape(await published(name)) as Shape, hw, load(more)).for16Bit;
  assert.deepEqual(
    [
      await only16('qwen3.6-35b-a3b', {}),
      await only16('qwen3.6-35b-a3b', { cache: 8 }),
      await only16('deepseek-v4-flash', { precision: 16 }),
    ],
    [false, true, true],
  );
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
