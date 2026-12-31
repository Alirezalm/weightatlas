/** What a machine is made of, and parsers for the tools that describe it. No I/O here. */
import type { Setup } from './perf.ts';

/** What the vendor states. It is only shown next to a measurement, to tell whether that is plausible. Estimates never use it. */
export interface Spec {
  /** Bytes per second. */
  bandwidth: number;
  /** Dense FP16/BF16 operations per second; null when the vendor does not state it. */
  flops: number | null;
}
export interface Gpu {
  index: number;
  name: string;
  vendor: 'nvidia' | 'apple';
  /** Bytes the GPU can use. Null if the system does not say, which happens when the GPU shares the memory of the CPU. */
  memory: number | null;
  cores?: number;
  uuid?: string;
  spec: Spec | null;
  maxClock?: number;
  maxMemClock?: number;
  powerLimit?: number;
  pcie?: { gen: number; width: number };
  modes?: [string, string][];
}
export interface GpuLive {
  index: number;
  util: number | null;
  memUtil: number | null;
  memUsed: number | null;
  power: number | null;
  clock: number | null;
  temp: number | null;
  slowed: string[];
  pcie: { gen: number; width: number } | null;
}
export interface Nic {
  name: string;
  kind: string /** Bits per second. */;
  speed: number | null;
  up: boolean;
  rdma?: boolean;
}
export interface Machine {
  os: string;
  cpu: {
    name: string;
    physical: number;
    logical: number;
    clusters: { name: string; count: number }[];
    features: string[];
    numa: { id: number; cpus: string; memory: number }[];
    governor?: string;
    limit?: number;
  };
  memory: { total: number; unified: boolean; limit?: number };
  shm?: number;
  gpus: Gpu[];
  nics: Nic[];
  software: [string, string][];
  topology: { labels: string[]; cells: string[][] } | null;
  /** Things that could not be read, and why. */
  notes: string[];
}
export interface Live {
  t: number;
  cores: number[];
  memUsed: number;
  swapUsed: number;
  pressure: string | null;
  gpus: GpuLive[];
  net: Record<string, { rx: number; tx: number }>;
  thermal: string | null;
}
/** What the runs of one kernel reached. The best one is the limit, because something held back every slower one. */
export interface Measured {
  best: number;
  median: number;
  runs: number;
}
export interface GpuBench {
  index: number;
  /** Bytes per second. */
  bandwidth?: Measured;
  /** FP16 or BF16 operations per second. */
  flops?: Measured;
  /** Points along the roofline: operational intensity in FLOP per byte, and FLOPS reached there. */
  sweep?: [intensity: number, flops: number][];
  /** Bytes that the system recommends to use at most. */
  usable?: number;
  /** Bytes of memory, as the benchmark program sees them. */
  memory?: number;
  /** Just before the start: lowest utilization in percent, bytes in use, and the programs that use them. */
  busy?: { util: number | null; memUsed: number | null; programs: string[] };
  /** Why there is no result. Then none of the numbers above is given. */
  problem?: string;
}
export interface Bench {
  at: number;
  /** See `gpuSoftware`. */
  software: string;
  gpus: GpuBench[];
  cpuBandwidth?: number;
  disk?: number;
  notes: string[];
}
function median(v: number[]): number {
  const s = [...v].sort((a, b) => a - b),
    i = (s.length - 1) / 2;
  return (s[Math.floor(i)] + s[Math.ceil(i)]) / 2;
}
/** What can change the speed of the same GPU: its driver, or the system that contains the driver. */
export const gpuSoftware = (m: Machine): string => m.software.find(([k]) => k === 'NVIDIA driver')?.join(' ') ?? m.os;

/**
 * Output of the GPU benchmark programs. After "gpu <index>" comes one line "run <kernel> <operations> <bytes> <seconds> ..." for
 * every round of a kernel, or "skip <reason>".
 */
export function parseBench(out: string): { gpus: GpuBench[]; disk?: number } {
  const gpus: { gpu: GpuBench; kernels: Map<string, { ops: number; bytes: number; seconds: number[] }> }[] = [],
    positive = (x: number) => x > 0 && Number.isFinite(x);
  let disk: number | undefined;
  for (const line of out.split('\n')) {
    const [key, ...rest] = line.trim().split(/\s+/),
      now = gpus.at(-1);
    if (key === 'disk' && positive(Number(rest[0]))) disk = Number(rest[0]);
    else if (key === 'gpu' && /^\d+$/.test(rest[0])) gpus.push({ gpu: { index: Number(rest[0]) }, kernels: new Map() });
    else if (!now) continue;
    else if ((key === 'usable' || key === 'memory') && positive(Number(rest[0]))) now.gpu[key] = Number(rest[0]);
    else if (key === 'skip') now.gpu.problem = rest.join(' ');
    else if (key === 'run') {
      const id = rest.slice(0, 3).join(),
        [ops, bytes, ...seconds] = rest.slice(1).map(Number);
      if (!now.kernels.has(id)) now.kernels.set(id, { ops, bytes, seconds: [] });
      now.kernels.get(id)!.seconds.push(...seconds.filter(positive));
    }
  }
  for (const { gpu, kernels } of gpus) {
    const done = [...kernels.values()].filter(k => k.seconds.length),
      measured = (what: 'ops' | 'bytes') =>
        done
          .filter(k => k[what] > 0)
          .map((k): Measured => {
            const speeds = k.seconds.map(t => k[what] / t);
            return { best: Math.max(...speeds), median: median(speeds), runs: speeds.length };
          })
          .sort((a, b) => b.best - a.best)[0] as Measured | undefined;
    if (!done.length) gpu.problem ??= 'The benchmark printed no results.';
    // A few runs before a failure are not enough to call the best one a limit.
    if (gpu.problem) continue;
    gpu.bandwidth = measured('bytes');
    gpu.flops = measured('ops');
    // Only the kernels of the sweep state both. For each batch size, libraries favor one side of the product.
    const sweep = new Map<number, number>();
    for (const k of done)
      if (k.ops > 0 && k.bytes > 0) sweep.set(k.ops / k.bytes, Math.max(sweep.get(k.ops / k.bytes) ?? 0, k.ops / Math.min(...k.seconds)));
    if (sweep.size) gpu.sweep = [...sweep].sort((a, b) => a[0] - b[0]);
  }
  return { gpus: gpus.map(g => g.gpu), disk };
}

/** Less than this is read too fast to tell the speed. */
export const DISK_MIN = 100e6;

/** Sentences on what could not be measured. */
export const benchProblems = (m: Machine, b: Bench): string[] => [
  ...b.gpus.flatMap(g => (g.problem ? [m.gpus.length > 1 ? `GPU ${g.index}: ${g.problem}` : g.problem] : [])),
  ...b.notes,
];

/** What the GPUs of a machine reach together: the sum of what each of them reached. Null until one has been measured. */
export function measuredSetup(m: Machine, b: Bench | null, count = Infinity): (Setup & { gpus: Gpu[] }) | null {
  const all = m.gpus
    .flatMap(gpu => {
      const r = b?.gpus.find(x => x.index === gpu.index),
        memory = r?.usable ?? gpu.memory ?? r?.memory;
      return r?.bandwidth && memory ? [{ gpu, bandwidth: r.bandwidth.best, flops: r.flops?.best ?? null, memory }] : [];
    })
    .sort((x, y) => y.bandwidth - x.bandwidth);
  if (!all.length) return null;
  // A limit for some of the GPUs must hold for every choice, so each number is the sum of the highest ones. macOS recommends how
  // much memory the GPU should use at most. Otherwise all of it counts, because how much an engine takes is up to its settings.
  const top = (v: number[]) =>
    v
      .sort((x, y) => y - x)
      .slice(0, count)
      .reduce((x, y) => x + y, 0);
  return {
    gpus: all.slice(0, count).map(x => x.gpu),
    bandwidth: top(all.map(x => x.bandwidth)),
    flops: all.every(x => x.flops !== null) ? top(all.map(x => x.flops!)) : null,
    memory: top(all.map(x => x.memory)),
  };
}

const G = 1e9,
  T = 1e12;
/** From NVIDIA's product pages. Compute stated "with sparsity" there is halved. Order matters: first match wins. */
const NVIDIA_SPECS: [name: RegExp, bandwidth: number, flops: number | null][] = [
  [/B200/i, 8000, null],
  [/H200 NVL/i, 4800, 835.5],
  [/H200/i, 4800, 989.5],
  [/H100 NVL/i, 3900, 835.5],
  [/H100(?!.*PCIe)/i, 3350, 989.5],
  [/A100-SXM\d?-80/i, 2039, 312],
  [/A100.*80/i, 1935, 312],
  [/L40S/i, 864, 362],
  [/\bA10\b/i, 600, 125],
  [/\bL4\b/i, 300, 121],
];
export function nvidiaSpec(name: string): Spec | null {
  const hit = NVIDIA_SPECS.find(([test]) => test.test(name));
  return hit ? { bandwidth: hit[1] * G, flops: hit[2] && hit[2] * T } : null;
}

/** Unified memory bandwidth in GB/s. Max chips depend on the GPU core count. Apple does not publish FP16 compute. */
export function appleSpec(name: string, cores: number): Spec | null {
  const m = /Apple M(\d)(?: (Pro|Max|Ultra))?/.exec(name);
  if (!m) return null;
  const gen = Number(m[1]),
    tier = m[2] ?? '';
  const table: Record<string, number[]> = {
    '': [68.3, 102.4, 102.4, 120, 153.6],
    Pro: [204.8, 204.8, 153.6, 273, 307.2],
    Max: [409.6, 409.6, 409.6, 546, 614.4],
    Ultra: [819.2, 819.2, 819.2, NaN, 1228.8],
  };
  let bw = table[tier][gen - 1];
  if (tier === 'Max' && gen === 3 && cores <= 30) bw = 307.2;
  if (tier === 'Max' && gen === 4 && cores <= 32) bw = 410;
  if (tier === 'Max' && gen === 5 && cores <= 32) bw = 460.8;
  return bw > 0 ? { bandwidth: bw * G, flops: null } : null;
}

// ---- nvidia-smi ----

export const NV_STATIC = [
  'index',
  'name',
  'memory.total',
  'driver_version',
  'clocks.max.sm',
  'clocks.max.mem',
  'power.limit',
  'pcie.link.gen.max',
  'pcie.link.width.max',
  'persistence_mode',
  'ecc.mode.current',
  'mig.mode.current',
  'compute_mode',
  'uuid',
];
export const NV_LIVE = [
  'index',
  'utilization.gpu',
  'utilization.memory',
  'memory.used',
  'power.draw',
  'clocks.sm',
  'temperature.gpu',
  'pcie.link.gen.current',
  'pcie.link.width.current',
  'clocks_throttle_reasons.active',
];

/** One object per line of `--format=csv,noheader,nounits` output. Values a card does not support become undefined. */
export function parseNvidia(csv: string, fields: string[]): Record<string, string | undefined>[] {
  return csv
    .trim()
    .split('\n')
    .filter(Boolean)
    .map(line => {
      const v = line.split(',').map(x => x.trim());
      return Object.fromEntries(
        fields.map((f, i) => [
          f,
          !v[i] || /^\[?(N\/A|Not Supported|Unknown Error|Insufficient Permissions)\]?$/i.test(v[i]) ? undefined : v[i],
        ]),
      );
    });
}
const n = (x: string | undefined): number | null => (x === undefined || Number.isNaN(Number(x)) ? null : Number(x)),
  /** nvidia-smi states memory in MiB. */
  mib = (x: string | undefined): number | null => (n(x) === null ? null : n(x)! * 2 ** 20);

export function nvidiaGpus(csv: string, fields = NV_STATIC): { gpus: Gpu[]; driver?: string } {
  const list = parseNvidia(csv, fields);
  return {
    driver: list[0]?.driver_version,
    gpus: list.map((r, i) => {
      const gen = n(r['pcie.link.gen.max']),
        width = n(r['pcie.link.width.max']);
      return {
        index: n(r.index) ?? i,
        name: r.name ?? 'NVIDIA GPU',
        uuid: r.uuid,
        vendor: 'nvidia',
        memory: mib(r['memory.total']),
        spec: nvidiaSpec(r.name ?? ''),
        maxClock: n(r['clocks.max.sm']) ?? undefined,
        maxMemClock: n(r['clocks.max.mem']) ?? undefined,
        powerLimit: n(r['power.limit']) ?? undefined,
        pcie: gen && width ? { gen, width } : undefined,
        modes: (
          [
            ['Persistence', r.persistence_mode],
            ['ECC', r['ecc.mode.current']],
            ['MIG', r['mig.mode.current']],
            ['Compute mode', r.compute_mode],
          ] as [string, string | undefined][]
        ).filter((x): x is [string, string] => !!x[1]),
      };
    }),
  };
}

/** Reasons from nvml.h that mean the GPU is held back. Idle and user-set clocks are left out. */
const SLOW: [bit: number, text: string][] = [
  [0x4, 'power limit'],
  [0x8, 'hardware slowdown'],
  [0x20, 'software thermal slowdown'],
  [0x40, 'hardware thermal slowdown'],
  [0x80, 'power brake'],
];
export function slowReasons(hex: string | undefined): string[] {
  const mask = Number(hex ?? 0);
  return Number.isFinite(mask) ? SLOW.filter(([b]) => (mask & b) !== 0).map(x => x[1]) : [];
}
export function nvidiaLive(csv: string, fields = NV_LIVE): GpuLive[] {
  return parseNvidia(csv, fields).map((r, i) => {
    const gen = n(r['pcie.link.gen.current']),
      width = n(r['pcie.link.width.current']);
    return {
      index: n(r.index) ?? i,
      util: n(r['utilization.gpu']),
      memUtil: n(r['utilization.memory']),
      memUsed: mib(r['memory.used']),
      power: n(r['power.draw']),
      clock: n(r['clocks.sm']),
      temp: n(r['temperature.gpu']),
      slowed: slowReasons(r['clocks_throttle_reasons.active']),
      pcie: gen && width ? { gen, width } : null,
    };
  });
}
/** The matrix printed by `nvidia-smi topo -m`. */
export function parseTopology(text: string): Machine['topology'] {
  // biome-ignore lint/suspicious/noControlCharactersInRegex: nvidia-smi prints ANSI escape codes
  const lines = text.replace(/\x1b\[[0-9;]*m/g, '').split('\n'),
    at = lines.findIndex(l => /\bGPU0\b/.test(l));
  if (at < 0) return null;
  const labels = lines[at]
      .trim()
      .split(/\s+/)
      .filter(x => /^(GPU|NIC|mlx)/.test(x)),
    cells: string[][] = [];
  for (const l of lines.slice(at + 1)) {
    const p = l.trim().split(/\s+/);
    if (!labels.includes(p[0])) continue;
    cells.push(p.slice(1, labels.length + 1));
  }
  return cells.length === labels.length && labels.length > 1 ? { labels, cells } : null;
}
/** Usable bytes per second in one direction, after line coding. */
export const pcieRate = (gen: number, width: number): number => ([0, 0.25, 0.5, 0.985, 1.969, 3.938, 7.563][gen] ?? 0) * width * G;

// ---- Linux ----

/** Instruction sets that change inference speed on a CPU. */
export function cpuFeatures(flags: string): string[] {
  const has = new Set(flags.toLowerCase().split(/[\s:]+/)),
    list: [string, string][] = [
      ['avx2', 'AVX2'],
      ['avx512f', 'AVX-512'],
      ['avx512_vnni', 'AVX-512 VNNI'],
      ['avx_vnni', 'AVX VNNI'],
      ['avx512_bf16', 'AVX-512 BF16'],
      ['amx_tile', 'AMX'],
      ['amx_bf16', 'AMX BF16'],
      ['amx_int8', 'AMX INT8'],
      ['asimd', 'NEON'],
      ['asimddp', 'DotProd'],
      ['i8mm', 'I8MM'],
      ['bf16', 'BF16'],
      ['sve', 'SVE'],
      ['sve2', 'SVE2'],
      ['sme', 'SME'],
    ];
  return list.filter(([k]) => has.has(k)).map(x => x[1]);
}
export function parseCpuinfo(text: string): { name: string; features: string[]; physical: number; logical: number } {
  const get = (k: string) => new RegExp(`^${k}\\s*:\\s*(.+)$`, 'mi').exec(text)?.[1]?.trim();
  const logical = (text.match(/^processor\s*:/gim) ?? []).length,
    seen = new Set<string>();
  for (const b of text.split(/\n\n+/)) {
    const s = /^physical id\s*:\s*(\d+)/m.exec(b)?.[1],
      c = /^core id\s*:\s*(\d+)/m.exec(b)?.[1];
    if (s && c) seen.add(`${s}/${c}`);
  }
  return {
    name: get('model name') ?? get('Hardware') ?? 'CPU',
    features: cpuFeatures(get('flags') ?? get('Features') ?? ''),
    physical: seen.size || logical,
    logical,
  };
}
export function parseMeminfo(text: string): Record<string, number> {
  return Object.fromEntries([...text.matchAll(/^(?:Node \d+ )?(\w+)[^:]*:\s+(\d+) kB/gm)].map(m => [m[1], Number(m[2]) * 1024]));
}

// ---- macOS ----

export function parseIoreg(text: string): { util: number | null; memUsed: number; cores: number; model: string } {
  const num = (k: string) => {
    const m = new RegExp(`"${k}"\\s*=\\s*(\\d+)`).exec(text);
    return m ? Number(m[1]) : null;
  };
  return {
    util: num('Device Utilization %'),
    memUsed: num('In use system memory') ?? 0,
    cores: num('gpu-core-count') ?? 0,
    model: /"model" = "([^"]+)"/.exec(text)?.[1] ?? 'GPU',
  };
}
export function parseVmStat(text: string): number {
  const page = Number(/page size of (\d+)/.exec(text)?.[1] ?? 4096),
    num = (k: string) => Number(new RegExp(`${k}:\\s+(\\d+)`).exec(text)?.[1] ?? 0);
  // What Activity Monitor calls "memory used": app memory, wired and compressed.
  return (
    Math.max(0, num('Anonymous pages') - num('Pages purgeable') + num('Pages wired down') + num('Pages occupied by compressor')) * page
  );
}
/** Received and sent bytes per interface from `netstat -ibn`. */
export function parseNetstat(text: string): Record<string, { rx: number; tx: number }> {
  const out: Record<string, { rx: number; tx: number }> = {};
  for (const l of text.split('\n')) {
    const p = l.trim().split(/\s+/);
    if (!p[2]?.startsWith('<Link#')) continue;
    // The address column is empty for some interfaces, so count from the end.
    out[p[0].replace('*', '')] = { rx: Number(p.at(-5)), tx: Number(p.at(-2)) };
  }
  return out;
}

// ---- advice ----

export interface Advice {
  severity: 'critical' | 'warning' | 'info';
  title: string;
  why: string;
}
/** Reasons not to trust a benchmark, and the GPUs that it could not measure. */
export function benchAdvice(m: Machine, b: Bench): Advice[] {
  const out: Advice[] = [];
  for (const { index, bandwidth, flops, busy, problem } of b.gpus) {
    const who = m.gpus.length > 1 ? `GPU ${index}` : 'the GPU',
      steady = Math.min(...[bandwidth, flops].map(x => (x ? x.median / x.best : 1)));
    if (problem) {
      out.push({
        severity: 'warning',
        title: `${who.replace('the', 'The')} was not measured`,
        why: b.gpus.some(g => g.bandwidth) ? `${problem} The limits leave it out.` : problem,
      });
      continue;
    }
    // On an M5 Pro the median was at 94% or more when nothing else ran, and at 29% when another program used the GPU now and then.
    if (steady < 0.9)
      out.push({
        severity: 'warning',
        title: `The benchmark of ${who} was disturbed`,
        why: `Half of its runs reached less than ${Math.ceil(steady * 100)}% of the best one, so another program probably used the GPU. The limits use the best run. Stop other programs and rerun the benchmark to be sure.`,
      });
    if ((busy?.util ?? 0) > 30)
      out.push({
        severity: 'warning',
        title: `${who.replace('the', 'The')} was already ${Math.round(busy!.util!)}% busy before the benchmark`,
        why: `The limits may be too low. Stop other programs that use the GPU${busy!.programs.length ? `, such as ${busy!.programs.join(' and ')},` : ''} and rerun the benchmark.`,
      });
  }
  if (b.software !== gpuSoftware(m) && b.gpus.some(g => g.bandwidth))
    out.push({
      severity: 'info',
      title: 'The benchmark ran with other software',
      why: `It was measured with ${b.software}. This machine now has ${gpuSoftware(m)}, which can be faster or slower. Rerun the benchmark.`,
    });
  return out;
}
export function machineAdvice(m: Machine, live: Live | null, bench: Bench | null): Advice[] {
  const out: Advice[] = [],
    add = (severity: Advice['severity'], title: string, why: string) => out.push({ severity, title, why });
  for (const g of m.gpus) {
    const l = live?.gpus.find(x => x.index === g.index),
      who = m.gpus.length > 1 ? `GPU ${g.index}` : 'The GPU';
    if (l?.pcie && g.pcie && l.pcie.width < g.pcie.width)
      add(
        'warning',
        `${who} uses ${l.pcie.width} of ${g.pcie.width} PCIe lanes`,
        'Model loading and KV cache offload will be slower. Check the slot, riser or BIOS settings.',
      );
    // Links drop to a low generation when idle, so only judge them under load.
    if (l?.pcie && g.pcie && l.pcie.gen < g.pcie.gen && (l.util ?? 0) > 50)
      add(
        'warning',
        `${who} runs its PCIe link at generation ${l.pcie.gen} of ${g.pcie.gen} under load`,
        'The host may support only the older generation, or the link has trained down.',
      );
    if (l?.slowed.length)
      add(
        'warning',
        `${who} is throttled by ${l.slowed.join(' and ')}`,
        l.slowed.every(s => s === 'power limit')
          ? 'Normal at full load, but a higher power limit would give higher clocks.'
          : 'Clocks are reduced. Check cooling and power supply.',
      );
    if (g.modes?.some(([k, v]) => k === 'Persistence' && /disabled/i.test(v)))
      add(
        'info',
        `Persistence mode is off on ${who.toLowerCase()}`,
        'The driver unloads when idle, which adds a delay to the first request.',
      );
    const got = bench?.gpus.find(x => x.index === g.index)?.bandwidth?.best,
      reached = got && g.spec ? got / g.spec.bandwidth : 1;
    if (reached < 0.7 || reached > 1.05)
      add(
        'warning',
        `Measured bandwidth of ${who.replace('The', 'the')} is ${Math.round(reached * 100)}% of the spec sheet`,
        reached < 1
          ? 'Below 70% usually means another process was using the GPU, or clocks were throttled. Stop other processes and rerun the benchmark.'
          : 'More than the spec sheet states should not be possible. Rerun the benchmark. If the number stays, please report it with the name of the GPU.',
      );
  }
  if (bench) out.push(...benchAdvice(m, bench));
  if (live && live.swapUsed > 1e9 && live.pressure && live.pressure !== 'normal')
    add('warning', 'Memory pressure: the system is swapping', 'Throughput collapses when model weights are paged to swap.');
  else if (live && m.memory.unified && live.swapUsed > 2e9)
    add(
      'info',
      `${(live.swapUsed / 1e9).toFixed(1)} GB of swap in use`,
      'Other processes hold a lot of memory. Stopping some leaves more unified memory for the model.',
    );
  if (m.cpu.governor && !/performance/.test(m.cpu.governor))
    add(
      'info',
      `CPU governor is "${m.cpu.governor}"`,
      'Setting it to "performance" lowers tokenization and scheduling latency, which can matter for small models.',
    );
  if (m.shm !== undefined && m.shm < 1e9 && m.gpus.length > 1)
    add(
      'warning',
      `/dev/shm is only ${Math.round(m.shm / 1e6)} MB`,
      'vLLM workers share data there when a model spans several GPUs. In Docker, use --ipc=host or a larger --shm-size.',
    );
  if (m.cpu.limit && m.cpu.limit < 4)
    add(
      'warning',
      `This container may use only ${m.cpu.limit} CPU cores`,
      'vLLM needs cores for the API server, the scheduler and each GPU worker. Too few cores starve the GPU.',
    );
  if (m.cpu.numa.length > 1 && m.gpus.length)
    add('info', `${m.cpu.numa.length} NUMA nodes`, 'Pin each server to the NUMA node of its GPU, for example with numactl.');
  if (live?.thermal) add('warning', live.thermal, 'Thermal throttling is active.');
  const rank = { critical: 0, warning: 1, info: 2 };
  return out.sort((a, b) => rank[a.severity] - rank[b.severity]);
}
