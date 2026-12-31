/** Collects hardware facts and live readings from the operating system. Needs no admin rights. */
import { execFile } from 'node:child_process';
import { readdir, readFile, statfs } from 'node:fs/promises';
import { cpus, freemem, platform, release, totalmem } from 'node:os';
import {
  appleSpec,
  NV_LIVE,
  NV_STATIC,
  nvidiaGpus,
  nvidiaLive,
  parseCpuinfo,
  parseIoreg,
  parseMeminfo,
  parseNetstat,
  parseTopology,
  parseVmStat,
  type Gpu,
  type GpuLive,
  type Live,
  type Machine,
  type Nic,
} from '../core/hardware.ts';

export const run = (cmd: string, args: string[], timeout = 8000, cwd?: string): Promise<string> =>
  new Promise((ok, no) => {
    execFile(cmd, args, { timeout, cwd, maxBuffer: 1 << 24, env: { ...process.env, LC_ALL: 'C' } }, (e, out, err) =>
      e ? no(Object.assign(new Error(String(err || out || e.message).trim()), { code: e.code })) : ok(out),
    );
  });
export const tryRun = (cmd: string, args: string[], timeout?: number) => run(cmd, args, timeout).catch(() => '');
export const text = (p: string) =>
  readFile(p, 'utf8').then(
    s => s.trim(),
    () => '',
  );

/** nvidia-smi rejects a whole query over one unknown field, so drop fields that this version does not know. */
async function smi(fields: string[]): Promise<{ csv: string; fields: string[] }> {
  let left = fields;
  for (;;) {
    try {
      return { csv: await run('nvidia-smi', [`--query-gpu=${left.join(',')}`, '--format=csv,noheader,nounits']), fields: left };
    } catch (e) {
      const bad = /Field "([^"]+)" is not a valid field/.exec((e as Error).message)?.[1];
      if (!bad || !left.includes(bad)) throw e;
      left = left.filter(f => f !== bad);
    }
  }
}

let nvFields = NV_LIVE,
  hasNvidia = false,
  jetson: JetsonFiles | null = null;

/** Where the kernel states what nvidia-smi does not know on a Jetson. */
interface JetsonFiles {
  load: string;
  clock: string;
  temp: string | null;
}
async function jetsonFiles(): Promise<{ files: JetsonFiles; maxClock?: number } | null> {
  const freq = '/sys/class/devfreq',
    zones = '/sys/class/thermal',
    // Such as 17000000.gpu, or 17000000.gv11b with the name of the chip on older ones.
    gpu = (await readdir(freq).catch(() => [])).find(x => /\.(gpu|g[a-z]\d\db)$/.test(x));
  if (!gpu) return null;
  let temp: string | null = null;
  for (const z of await readdir(zones).catch(() => []))
    if (/^gpu-therm/i.test(await text(`${zones}/${z}/type`))) temp = `${zones}/${z}/temp`;
  return {
    files: { load: `${freq}/${gpu}/device/load`, clock: `${freq}/${gpu}/cur_freq`, temp },
    maxClock: Number(await text(`${freq}/${gpu}/max_freq`)) / 1e6 || undefined,
  };
}
/** Adds what the kernel knows to a reading of nvidia-smi. The load is in tenths of a percent, the others in Hz and 0.001 °C. */
async function jetsonLive(g: GpuLive, f: JetsonFiles): Promise<GpuLive> {
  const [util, clock, temp] = await Promise.all(
    [f.load, f.clock, f.temp].map(async (p, i) => {
      const v = p && (await text(p));
      return v ? Number(v) / [10, 1e6, 1000][i] : null;
    }),
  );
  return { ...g, util: g.util ?? util, clock: g.clock ?? clock, temp: g.temp ?? temp };
}

export async function readMachine(): Promise<Machine> {
  const mac = platform() === 'darwin',
    notes: string[] = [];
  const base = mac ? await macMachine(notes) : platform() === 'linux' ? await linuxMachine(notes) : other(notes);
  const nv = await smi(NV_STATIC).catch(e => {
    if (!mac && e.code !== 'ENOENT') notes.push(`nvidia-smi failed: ${e.message.split('\n')[0]}`);
    return null;
  });
  if (nv) {
    const { gpus, driver } = nvidiaGpus(nv.csv, nv.fields);
    hasNvidia = gpus.length > 0;
    if (base.memory.unified && gpus.length === 1) {
      const found = await jetsonFiles();
      gpus[0].memory ??= base.memory.total;
      gpus[0].maxClock ??= found?.maxClock;
      jetson = found?.files ?? null;
    }
    base.gpus.push(...gpus);
    base.topology = gpus.length > 1 ? parseTopology(await tryRun('nvidia-smi', ['topo', '-m'])) : null;
    if (driver) base.software.push(['NVIDIA driver', driver]);
    const cuda = /CUDA (?:UMD )?Version\s*:\s*([\d.]+)/.exec(await tryRun('nvidia-smi', []))?.[1];
    if (cuda) base.software.push(['CUDA supported', cuda]);
    nvFields = (await smi(NV_LIVE).catch(() => ({ fields: NV_LIVE }))).fields;
    for (const g of gpus) if (!g.spec) notes.push(`No spec sheet on file for ${g.name}, so there is no reference for the benchmark.`);
  } else if (!mac && !base.gpus.length) notes.push('No NVIDIA GPU was found (nvidia-smi is not available).');
  // Loads all of PyTorch first, so it is filled in later.
  void tryRun('vllm', ['--version'], 30000).then(s => {
    const v = /^\d+\.\d\S*$/m.exec(s)?.[0];
    if (v) base.software.push(['vLLM', v]);
  });
  base.software.push(['Node.js', process.versions.node]);
  return base;
}

function other(notes: string[]): Machine {
  notes.push('Detailed CPU and network information is available on macOS and Linux.');
  const c = cpus();
  return {
    os: `${platform()} ${release()}`,
    cpu: { name: c[0]?.model ?? 'CPU', physical: c.length, logical: c.length, clusters: [], features: [], numa: [] },
    memory: { total: totalmem(), unified: false },
    gpus: [],
    nics: [],
    software: [],
    topology: null,
    notes,
  };
}

async function macMachine(notes: string[]): Promise<Machine> {
  const keys = ['machdep.cpu.brand_string', 'hw.physicalcpu', 'hw.logicalcpu', 'hw.memsize', 'hw.model'];
  const [sys, levels, feats, io, os, ports, ifc] = await Promise.all([
    tryRun('sysctl', keys),
    tryRun('sysctl', [
      'hw.nperflevels',
      'hw.perflevel0.name',
      'hw.perflevel0.physicalcpu',
      'hw.perflevel1.name',
      'hw.perflevel1.physicalcpu',
    ]),
    tryRun('sysctl', ['hw.optional.arm']),
    tryRun('ioreg', ['-r', '-d', '1', '-w', '0', '-c', 'IOAccelerator']),
    tryRun('sw_vers', ['-productVersion']),
    tryRun('networksetup', ['-listallhardwareports']),
    tryRun('ifconfig', ['-a']),
  ]);
  const get = (s: string, k: string) => new RegExp(`^${k.replace(/\./g, '\\.')}: (.+)$`, 'm').exec(s)?.[1] ?? '';
  const on = (k: string) => get(feats, `hw.optional.arm.FEAT_${k}`) === '1',
    total = Number(get(sys, 'hw.memsize')) || totalmem(),
    g = parseIoreg(io);
  const gpus: Gpu[] = io
    ? [{ index: 0, name: g.model, vendor: 'apple', memory: total, cores: g.cores, spec: appleSpec(g.model, g.cores) }]
    : [];
  const nics: Nic[] = [];
  for (const m of ports.matchAll(/Hardware Port: (.+)\nDevice: (\S+)/g)) {
    const block = ifc.split(/\n(?=\S)/).find(b => b.startsWith(`${m[2]}:`)) ?? '',
      up = /status: active/.test(block),
      base = /media:.*?\(?(\d+)(G)?base/i.exec(block);
    if (/^bridge/.test(m[2])) continue;
    nics.push({ name: m[2], kind: m[1].replace(/ \(en\d+\)/, ''), up, speed: up && base ? Number(base[1]) * (base[2] ? 1e9 : 1e6) : null });
  }
  // The only source for the Wi-Fi rate takes several seconds, so it is filled in later.
  const wifi = nics.find(n => n.up && n.kind === 'Wi-Fi');
  if (wifi)
    void tryRun('system_profiler', ['SPAirPortDataType', '-json'], 20000).then(s => {
      const r = Number(/"spairport_network_rate"\s*:\s*(\d+)/.exec(s)?.[1]);
      if (r) wifi.speed = r * 1e6;
    });
  notes.push('macOS shows GPU power, clocks and temperature only to administrators, so they are left out.');
  return {
    os: `macOS ${os.trim()}`,
    topology: null,
    notes,
    gpus,
    nics: nics.sort((a, b) => Number(b.up) - Number(a.up)),
    software: [['Machine', get(sys, 'hw.model')]],
    memory: { total, unified: true },
    cpu: {
      name: get(sys, 'machdep.cpu.brand_string') || cpus()[0]?.model,
      physical: Number(get(sys, 'hw.physicalcpu')),
      logical: Number(get(sys, 'hw.logicalcpu')),
      numa: [],
      clusters: [0, 1]
        .map(i => ({ name: get(levels, `hw.perflevel${i}.name`), count: Number(get(levels, `hw.perflevel${i}.physicalcpu`)) }))
        .filter(c => c.count),
      features: [
        ['AdvSIMD', 'NEON'],
        ['DotProd', 'DotProd'],
        ['I8MM', 'I8MM'],
        ['BF16', 'BF16'],
        ['SME', 'SME'],
        ['SME2', 'SME2'],
      ]
        .filter(([k]) => on(k) || get(feats, `hw.optional.arm.${k}`) === '1')
        .map(x => x[1]),
    },
  };
}

async function linuxMachine(notes: string[]): Promise<Machine> {
  const [info, mem, osr, governor, nodes, nets, ibs, maxMem, maxCpu, chip, model] = await Promise.all([
    text('/proc/cpuinfo'),
    text('/proc/meminfo'),
    text('/etc/os-release'),
    text('/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor'),
    readdir('/sys/devices/system/node').catch(() => []),
    readdir('/sys/class/net').catch(() => []),
    readdir('/sys/class/infiniband').catch(() => []),
    text('/sys/fs/cgroup/memory.max'),
    text('/sys/fs/cgroup/cpu.max'),
    text('/proc/device-tree/compatible'),
    text('/proc/device-tree/model'),
  ]);
  const cpu = parseCpuinfo(info),
    total = parseMeminfo(mem).MemTotal ?? totalmem();
  const numa = await Promise.all(
    nodes
      .filter(n => /^node\d+$/.test(n))
      .map(async n => ({
        id: Number(n.slice(4)),
        cpus: await text(`/sys/devices/system/node/${n}/cpulist`),
        memory: parseMeminfo(await text(`/sys/devices/system/node/${n}/meminfo`)).MemTotal ?? 0,
      })),
  );
  const nics: Nic[] = [];
  for (const n of nets) {
    // Only interfaces backed by a device: leaves out loopback, bridges and container links.
    const dir = `/sys/class/net/${n}`;
    if (
      !(await readdir(`${dir}/device`).then(
        () => true,
        () => false,
      ))
    )
      continue;
    const speed = Number(await text(`${dir}/speed`)),
      wireless = await readdir(`${dir}/wireless`).then(
        () => true,
        () => false,
      );
    nics.push({
      name: n,
      kind: wireless ? 'Wi-Fi' : 'Ethernet',
      speed: speed > 0 ? speed * 1e6 : null,
      up: (await text(`${dir}/operstate`)) === 'up',
    });
  }
  for (const d of ibs)
    for (const p of await readdir(`/sys/class/infiniband/${d}/ports`).catch(() => [])) {
      const dir = `/sys/class/infiniband/${d}/ports/${p}`,
        gbit = Number.parseFloat(await text(`${dir}/rate`));
      nics.push({
        name: `${d} port ${p}`,
        kind: (await text(`${dir}/link_layer`)) === 'Ethernet' ? 'RDMA over Ethernet' : 'InfiniBand',
        speed: gbit ? gbit * 1e9 : null,
        up: /ACTIVE/.test(await text(`${dir}/state`)),
        rdma: true,
      });
    }
  const [quota, period] = maxCpu.split(' ').map(Number),
    shm = await statfs('/dev/shm').then(
      s => s.blocks * s.bsize,
      () => undefined,
    );
  return {
    os: /PRETTY_NAME="([^"]+)"/.exec(osr)?.[1] ?? `Linux ${release()}`,
    topology: null,
    notes,
    gpus: [],
    nics: nics.sort((a, b) => Number(b.up) - Number(a.up)),
    software: [...(model ? [['Machine', model.replaceAll('\0', '')] as [string, string]] : []), ['Kernel', release()]],
    shm,
    // In the chips of a Jetson, CPU and GPU share the memory.
    memory: { total, unified: chip.includes('nvidia,tegra'), limit: Number(maxMem) < total ? Number(maxMem) || undefined : undefined },
    cpu: {
      ...cpu,
      clusters: [],
      numa: numa.sort((a, b) => a.id - b.id),
      governor: governor || undefined,
      limit: quota > 0 && period > 0 ? quota / period : undefined,
    },
  };
}

// ---- live ----

let before = cpus().map(c => c.times),
  last: Live | null = null,
  pending: Promise<Live> | null = null;
/** At most one reading per 800 ms, shared by everyone who asks. */
export function readLive(): Promise<Live> {
  if (last && Date.now() - last.t < 800) return Promise.resolve(last);
  return (pending ??= sample().finally(() => {
    pending = null;
  }));
}

async function sample(): Promise<Live> {
  const now = cpus().map(c => c.times);
  const cores = now.map((c, i) => {
    const b = before[i] ?? c,
      all = c.user + c.nice + c.sys + c.idle + c.irq - (b.user + b.nice + b.sys + b.idle + b.irq);
    return all > 0 ? 1 - (c.idle - b.idle) / all : (last?.cores[i] ?? 0);
  });
  before = now;
  let gpus: GpuLive[] = [],
    memUsed = totalmem() - freemem(),
    swapUsed = 0,
    pressure: string | null = null,
    thermal: string | null = null,
    net: Live['net'] = {};
  const nv = hasNvidia
    ? run('nvidia-smi', [`--query-gpu=${nvFields.join(',')}`, '--format=csv,noheader,nounits']).then(
        s => Promise.all(nvidiaLive(s, nvFields).map(g => (jetson ? jetsonLive(g, jetson) : g))),
        () => [],
      )
    : Promise.resolve([]);
  if (platform() === 'darwin') {
    const [io, vm, sys, ns, th] = await Promise.all([
      tryRun('ioreg', ['-r', '-d', '1', '-w', '0', '-c', 'IOAccelerator']),
      tryRun('vm_stat', []),
      tryRun('sysctl', ['vm.swapusage', 'kern.memorystatus_vm_pressure_level']),
      tryRun('netstat', ['-ibn']),
      tryRun('pmset', ['-g', 'therm']),
    ]);
    if (vm) memUsed = parseVmStat(vm);
    if (io) {
      const g = parseIoreg(io);
      gpus = [{ index: 0, util: g.util, memUtil: null, memUsed: g.memUsed, power: null, clock: null, temp: null, slowed: [], pcie: null }];
    }
    swapUsed = Number(/used = ([\d.]+)M/.exec(sys)?.[1] ?? 0) * 2 ** 20;
    pressure =
      ({ 1: 'normal', 2: 'warning', 4: 'critical' } as Record<string, string>)[/pressure_level: (\d)/.exec(sys)?.[1] ?? ''] ?? null;
    net = parseNetstat(ns);
    const limit = Number(/CPU_Speed_Limit\s*=\s*(\d+)/.exec(th)?.[1] ?? 100);
    if (limit < 100) thermal = `CPU limited to ${limit}% speed by heat`;
  } else if (platform() === 'linux') {
    const m = parseMeminfo(await text('/proc/meminfo'));
    memUsed = (m.MemTotal ?? 0) - (m.MemAvailable ?? 0);
    swapUsed = (m.SwapTotal ?? 0) - (m.SwapFree ?? 0);
    pressure = m.MemAvailable / m.MemTotal < 0.05 ? 'critical' : m.MemAvailable / m.MemTotal < 0.1 ? 'warning' : 'normal';
    for (const l of (await text('/proc/net/dev')).split('\n').slice(2)) {
      const [n, r] = l.split(':'),
        v = r?.trim().split(/\s+/);
      if (v) net[n.trim()] = { rx: Number(v[0]), tx: Number(v[8]) };
    }
  }
  return (last = { t: Date.now(), cores, memUsed, swapUsed, pressure, gpus: [...gpus, ...(await nv)], net, thermal });
}
