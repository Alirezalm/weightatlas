/** What a machine is made of, and parsers for the tools that describe it. No I/O here. */

export interface Spec {
  /** Bytes per second. */ bandwidth: number /** Dense FP16/BF16 operations per second; null when the vendor does not state it. */;
  flops: number | null;
  memory?: number;
  note?: string;
}
export interface Gpu {
  index: number;
  name: string;
  vendor: 'nvidia' | 'apple' /** Bytes the GPU can use. */;
  memory: number;
  cores?: number;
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
  memUsed: number;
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
export interface Bench {
  gpuBandwidth?: number;
  gpuFlops?: number;
  gpuUsable?: number;
  /** Measured roofline of one GPU: operational intensity in FLOP per byte, and FLOPS reached there. */
  sweep?: [intensity: number, flops: number][];
  cpuBandwidth?: number;
  disk?: number;
  at: number;
  notes: string[];
}

/** Output of the GPU benchmark programs: "name value" lines, and one "sweep intensity flops" line per batch size. */
export function parseBench(out: string): {
  bandwidth?: number;
  flops?: number;
  usable?: number;
  disk?: number;
  sweep?: [number, number][];
} {
  const lines = out
    .split('\n')
    .map(l => l.trim().split(/\s+/))
    .filter(p => p.length > 1 && p.slice(1).every(v => Number(v) > 0 && Number.isFinite(Number(v))));
  const sweep = lines.filter(p => p[0] === 'sweep' && p.length === 3).map(p => [Number(p[1]), Number(p[2])] as [number, number]);
  return { ...Object.fromEntries(lines.filter(p => p.length === 2).map(([k, v]) => [k, Number(v)])), ...(sweep.length ? { sweep } : {}) };
}

const G = 1e9,
  T = 1e12,
  GB = 1e9;
/** NVIDIA figures are from its product pages. Compute stated "with sparsity" there is halved. Order matters: first match wins. */
export const GPU_SPECS: { name: string; test: RegExp; spec: Spec }[] = [
  {
    name: 'B200',
    test: /B200/i,
    spec: { bandwidth: 8000 * G, flops: 2250 * T, memory: 180 * GB, note: 'Compute figure is from a secondary source.' },
  },
  { name: 'H200 NVL', test: /H200 NVL/i, spec: { bandwidth: 4800 * G, flops: 835.5 * T, memory: 141 * GB } },
  { name: 'H200', test: /H200/i, spec: { bandwidth: 4800 * G, flops: 989.5 * T, memory: 141 * GB } },
  { name: 'H100 NVL', test: /H100 NVL/i, spec: { bandwidth: 3900 * G, flops: 835.5 * T, memory: 94 * GB } },
  { name: 'H100 SXM', test: /H100(?!.*PCIe)/i, spec: { bandwidth: 3350 * G, flops: 989.5 * T, memory: 80 * GB } },
  { name: 'A100 80GB SXM', test: /A100-SXM\d?-80/i, spec: { bandwidth: 2039 * G, flops: 312 * T, memory: 80 * GB } },
  { name: 'A100 80GB PCIe', test: /A100.*80/i, spec: { bandwidth: 1935 * G, flops: 312 * T, memory: 80 * GB } },
  { name: 'L40S', test: /L40S/i, spec: { bandwidth: 864 * G, flops: 362 * T, memory: 48 * GB } },
  { name: 'A10', test: /\bA10\b/i, spec: { bandwidth: 600 * G, flops: 125 * T, memory: 24 * GB } },
  { name: 'L4', test: /\bL4\b/i, spec: { bandwidth: 300 * G, flops: 121 * T, memory: 24 * GB } },
];
export const nvidiaSpec = (name: string): Spec | null => GPU_SPECS.find(s => s.test.test(name))?.spec ?? null;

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
const n = (x: string | undefined): number | null => (x === undefined || Number.isNaN(Number(x)) ? null : Number(x));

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
        vendor: 'nvidia',
        memory: (n(r['memory.total']) ?? 0) * 2 ** 20,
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
      memUsed: (n(r['memory.used']) ?? 0) * 2 ** 20,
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
    if (bench?.gpuBandwidth && g.spec && bench.gpuBandwidth < g.spec.bandwidth * 0.7)
      add(
        'warning',
        `Measured GPU bandwidth is ${Math.round((bench.gpuBandwidth / g.spec.bandwidth) * 100)}% of the spec sheet`,
        'Below 70% usually means another process was using the GPU, or clocks were throttled. Stop other processes and rerun the benchmark.',
      );
  }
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
