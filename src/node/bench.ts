/** Short benchmarks of the numbers that bound inference speed. Each takes a few seconds. */
import { createHash } from 'node:crypto';
import { constants } from 'node:fs';
import { mkdir, mkdtemp, open, readFile, rm, writeFile } from 'node:fs/promises';
import { cpus, homedir, hostname, platform, tmpdir } from 'node:os';
import { basename, dirname, join, resolve } from 'node:path';
import { Worker } from 'node:worker_threads';
import { bytes } from '../core/format.ts';
import {
  benchProblems,
  DISK_MIN,
  gpuSoftware,
  parseBench,
  type Bench,
  type Gpu,
  type GpuBench,
  type Live,
  type Machine,
} from '../core/hardware.ts';
import { readLive, run, text, tryRun } from './machine.ts';

// Both programs print every run, and `parseBench` evaluates them. Three rounds make it likely that some runs are undisturbed.
const SWIFT = `
import Foundation
import Metal
import MetalPerformanceShaders
let args = CommandLine.arguments
if args.count > 1 {
  let fd = open(args[1], O_RDONLY), size = Int(lseek(fd, 0, SEEK_END))
  // What is in the file cache would come from memory, so the cached pages are dropped first. Reads do not add new ones.
  if size >= ${DISK_MIN}, let map = mmap(nil, size, PROT_READ, MAP_SHARED, fd, 0), map != MAP_FAILED {
    var pages = [CChar](repeating: 0, count: size / Int(getpagesize()) + 1)
    if msync(map, size, MS_INVALIDATE) == 0 && mincore(map, size, &pages) == 0 && !pages.contains(where: { $0 & 1 != 0 }) {
      _ = fcntl(fd, F_NOCACHE, 1); lseek(fd, 0, SEEK_SET)
      let n = 16 << 20, buf = UnsafeMutableRawPointer.allocate(byteCount: n, alignment: 16384), t0 = Date()
      var got = 0
      while Date().timeIntervalSince(t0) < 1.0 { let r = read(fd, buf, n); if r <= 0 { break }; got += r }
      if got >= ${DISK_MIN} { print("disk \\(Double(got) / Date().timeIntervalSince(t0))") }
    }
  }
}
guard let dev = MTLCreateSystemDefaultDevice(), let q = dev.makeCommandQueue() else { exit(0) }
print("gpu 0")
print("usable \\(dev.recommendedMaxWorkingSetSize)")
// Prints the operations, the bytes, and the seconds of each run. The first run pays for setup and rising clocks, so it is left out.
func run(_ kernel: String, _ ops: Double, _ bytes: Double, _ n: Int, _ encode: (MTLCommandBuffer) -> Void) {
  var t: [Double] = []
  for i in 0...n {
    let cb = q.makeCommandBuffer()!
    encode(cb); cb.commit(); cb.waitUntilCompleted()
    if i > 0 && cb.status == .completed { t.append(cb.gpuEndTime - cb.gpuStartTime) }
  }
  print("run \\(kernel) \\(ops) \\(bytes) " + t.map { "\\($0)" }.joined(separator: " "))
}
let src = """
#include <metal_stdlib>
using namespace metal;
kernel void readAll(device const uint4* a [[buffer(0)]], device uint4* o [[buffer(1)]], uint i [[thread_position_in_grid]]) {
  uint4 s = 0; device const uint4* p = a + ulong(i) * 256;
  for (uint k = 0; k < 256; k += 8) s ^= p[k] ^ p[k+1] ^ p[k+2] ^ p[k+3] ^ p[k+4] ^ p[k+5] ^ p[k+6] ^ p[k+7];
  if (all(s == uint4(123456789))) o[0] = s;
}
"""
let lib = try! dev.makeLibrary(source: src, options: nil), pipe = try! dev.makeComputePipelineState(function: lib.makeFunction(name: "readAll")!)
let size = 1 << 30, a = dev.makeBuffer(length: size, options: .storageModeShared)!, o = dev.makeBuffer(length: 16, options: .storageModeShared)!
memset(a.contents(), 7, size)
let n = 4096, d = MPSMatrixDescriptor(rows: n, columns: n, rowBytes: n * 2, dataType: .float16)
let x = MPSMatrix(buffer: a, offset: 0, descriptor: d), y = MPSMatrix(buffer: a, offset: n * n * 2, descriptor: d), z = MPSMatrix(buffer: a, offset: n * n * 4, descriptor: d)
let mul = MPSMatrixMultiplication(device: dev, resultRows: n, resultColumns: n, interiorColumns: n)
let N = 16384, w = MPSMatrix(buffer: a, offset: 0, descriptor: MPSMatrixDescriptor(rows: N, columns: N, rowBytes: N * 2, dataType: .float16))
for _ in 1...3 {
  run("read", 0, 4 * Double(size), 5) { cb in
    let e = cb.makeComputeCommandEncoder()!
    e.setComputePipelineState(pipe); e.setBuffer(a, offset: 0, index: 0); e.setBuffer(o, offset: 0, index: 1)
    for _ in 0..<4 { e.dispatchThreads(MTLSize(width: size / 4096, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)) }
    e.endEncoding()
  }
  run("square", 2 * pow(Double(n), 3), 0, 5) { mul.encode(commandBuffer: $0, leftMatrix: x, rightMatrix: y, resultMatrix: z) }
  // The kernel of an LLM decode step: a weight matrix far larger than any cache times a batch of k vectors.
  // The batch size sets the operational intensity, so the sweep walks along the roofline.
  for p in 0...10 {
    let k = 1 << p
    // Libraries favor one side or the other at some sizes, so both are tried.
    for left in [true, false] {
      let d = left ? MPSMatrixDescriptor(rows: N, columns: k, rowBytes: k * 2, dataType: .float16) : MPSMatrixDescriptor(rows: k, columns: N, rowBytes: N * 2, dataType: .float16)
      let v = MPSMatrix(buffer: a, offset: 1 << 29, descriptor: d), r = MPSMatrix(buffer: a, offset: 3 << 28, descriptor: d)
      let m = MPSMatrixMultiplication(device: dev, resultRows: left ? N : k, resultColumns: left ? k : N, interiorColumns: N)
      run(left ? "left" : "right", 2 * Double(N * N * k), 2 * Double(N * N) + 4 * Double(N * k), 5) { m.encode(commandBuffer: $0, leftMatrix: left ? w : v, rightMatrix: left ? v : w, resultMatrix: r) }
    }
  }
}
`;

const TORCH = `
import math, time, torch
if not torch.cuda.is_available():
    try: torch.cuda.init(); why = ""
    except Exception as e: why = ": " + str(e).split(". ")[0]
    raise SystemExit("PyTorch cannot use the GPU" + why)
def seconds(f, repeat):
    torch.cuda.synchronize(); s = time.perf_counter()
    for _ in range(repeat): f()
    torch.cuda.synchronize(); return (time.perf_counter() - s) / repeat
# Prints the operations, the bytes, and the seconds of each run. The first run pays for setup and rising clocks, so it is left out.
# Short operations are repeated within a run. From 20 ms on, the time for starting them does not matter any more.
def run(kernel, ops, size, f, n, most=1):
    seconds(f, 1); repeat = max(1, min(most, math.ceil(0.02 / max(seconds(f, 1), 1e-9))))
    print("run", kernel, ops, size, *[seconds(f, repeat) for _ in range(n)], flush=True)
def measure(dev):
    free, total = torch.cuda.mem_get_info(dev)
    print("memory", total, flush=True)
    if free < 3e9: raise Exception("Less than 3 GB of its memory is free. Stop the server that uses it and measure again.")
    n, k, N = int(min(4e9, free * 0.3)) // 4, 8192, 16384
    # Before Ampere, GPUs only emulate BF16, and vLLM uses FP16 there.
    half = torch.bfloat16 if torch.cuda.get_device_capability(dev)[0] >= 8 else torch.float16
    for _ in range(3):
        a = torch.empty(n, dtype=torch.float32, device=dev).fill_(1); b = torch.empty_like(a)
        run("copy", 0, 2 * n * 4, lambda: b.copy_(a), 5)
        run("read", 0, n * 4, lambda: a.sum(), 5)
        del a, b; torch.cuda.empty_cache()
        x = torch.randn(k, k, dtype=half, device=dev); y = torch.randn_like(x)
        run("square", 2 * k ** 3, 0, lambda: x @ y, 5)
        del x, y; torch.cuda.empty_cache()
        # The kernel of an LLM decode step: a weight matrix far larger than any cache times a batch of vectors.
        # The batch size sets the operational intensity, so the sweep walks along the roofline.
        w = torch.randn(N, N, dtype=half, device=dev)
        for p in range(11):
            c = 2 ** p; ops = 2 * N * N * c; traffic = 2 * N * N + 4 * N * c
            v = torch.randn(N, c, dtype=half, device=dev); r = torch.empty_like(v); vt = v.T.contiguous(); rt = torch.empty_like(vt)
            # Libraries favor one side or the other at some sizes, so both are tried.
            run("left", ops, traffic, lambda: torch.mm(w, v, out=r), 4, 8)
            run("right", ops, traffic, lambda: torch.mm(vt, w, out=rt), 4, 8)
        del w; torch.cuda.empty_cache()
for g in range(torch.cuda.device_count()):
    print("gpu", g, flush=True)
    try:
        torch.cuda.set_device(g); measure(g)
    except Exception as e:
        print("skip", (str(e).strip() or type(e).__name__).splitlines()[0], flush=True)
`;

/** Copy speed of main memory over all cores, counting reads and writes. Buffers stay small enough not to cause swapping. */
async function cpuBandwidth(threads: number): Promise<number> {
  const code = `const {parentPort:p,workerData:w}=require('node:worker_threads');const f=new Int32Array(w.flag),n=1<<25;const a=new Uint8Array(n).fill(1),b=new Uint8Array(n).fill(2);
    Atomics.add(f,1,1);Atomics.notify(f,1);Atomics.wait(f,0,0);const t=performance.now();let c=0;while(performance.now()-t<700){b.set(a);c++}p.postMessage(2*n*c/((performance.now()-t)/1000));`;
  const flag = new SharedArrayBuffer(8),
    f = new Int32Array(flag),
    list = Array.from({ length: threads }, () => new Worker(code, { eval: true, workerData: { flag } }));
  try {
    const done = Promise.all(
      list.map(
        w =>
          new Promise<number>((ok, no) => {
            w.once('message', ok);
            w.once('error', no);
          }),
      ),
    );
    done.catch(() => {});
    // All threads must have touched their memory before any of them starts the clock.
    for (let i = 0; i < 100 && Atomics.load(f, 1) < threads; i++) await new Promise(r => setTimeout(r, 50));
    Atomics.store(f, 0, 1);
    Atomics.notify(f, 0);
    return (await done).reduce((a, b) => a + b, 0);
  } finally {
    for (const w of list) void w.terminate();
  }
}

/**
 * Bytes per second when a file is read around the file cache, or nothing if the file is too small to tell. Not done with `dd`,
 * because the one of Ubuntu 26.04 cannot read directly from some kinds of disks.
 */
export async function linuxDisk(file: string, flags = constants.O_DIRECT): Promise<number | undefined> {
  // Many disks need memory that starts at a multiple of 512 or 4096 bytes. Buffers of Node.js may not, but WebAssembly memory always
  // does. It is filled once, because the first use of new memory takes time.
  const block = new Uint8Array(new WebAssembly.Memory({ initial: 256 }).buffer).fill(1);
  try {
    const f = await open(file, constants.O_RDONLY | flags);
    try {
      const t0 = performance.now();
      let got = 0,
        seconds = 0;
      while (got < 64 * block.length && seconds < 30) {
        const { bytesRead } = await f.read(block, 0, block.length, got);
        got += bytesRead;
        seconds = (performance.now() - t0) / 1000;
        // The file ends here. Another read would not start at a full block, which direct reads do not allow.
        if (bytesRead < block.length) break;
      }
      return got >= DISK_MIN ? got / seconds : undefined;
    } finally {
      await f.close();
    }
  } catch (e) {
    // The message of Node.js contains the path, which must not reach the browser.
    throw new Error(`The file cannot be read around the file cache (${(e as NodeJS.ErrnoException).code}).`);
  }
}
const NO_DISK = `The storage was not measured. It needs a model file of at least ${bytes(DISK_MIN)} that is not in use.`;

/** The GPUs that the user allows. On shared servers people hide the GPUs of others, and the benchmark must not touch those. */
export function allowedGpus(gpus: Gpu[], allowed = process.env.CUDA_VISIBLE_DEVICES): Gpu[] {
  if (allowed === undefined) return gpus;
  const out: Gpu[] = [];
  for (const x of allowed.split(',').map(x => x.trim())) {
    const g = gpus.find(g => (/^\d+$/.test(x) ? g.index === Number(x) : x && g.uuid?.startsWith(x)));
    if (!g) break; // CUDA ignores everything after the first unknown entry too.
    out.push(g);
  }
  return out;
}

/** What uses the GPUs before the benchmark does. */
async function busyNow(gpus: Gpu[]): Promise<Map<number, GpuBench['busy']>> {
  const seen: Live[] = [];
  for (let i = 0; i < 3; i++) {
    if (i) await new Promise(r => setTimeout(r, 850)); // Readings are kept for 800 ms.
    seen.push(await readLive());
  }
  const apps = gpus.some(g => g.vendor === 'nvidia')
    ? (await tryRun('nvidia-smi', ['--query-compute-apps=gpu_uuid,process_name,used_memory', '--format=csv,noheader,nounits'])).split('\n')
    : [];
  return new Map(
    gpus.map(g => {
      const live = seen.flatMap(l => l.gpus.filter(x => x.index === g.index)),
        util = live.flatMap(x => (x.util === null ? [] : [x.util]));
      return [
        g.index,
        {
          // The first reading can still contain an earlier benchmark. A program that keeps the GPU busy is in all of them.
          util: util.length ? Math.min(...util) : null,
          memUsed: live.at(-1)?.memUsed ?? null,
          programs: apps
            .map(l => l.split(',').map(x => x.trim()))
            // A Jetson always lists one program without a name, even if none is running.
            .filter(([uuid, name]) => uuid && uuid === g.uuid && name !== '[N/A]')
            // In a container, programs outside of it have no name but one like "[Not Found]".
            .map(
              ([, name, used]) =>
                `${name.startsWith('[') ? 'an unknown program' : basename(name)}${Number(used) > 0 ? ` (${bytes(Number(used) * 2 ** 20)})` : ''}`,
            ),
        },
      ];
    }),
  );
}

/** Measures these GPUs with PyTorch. `dir` is an empty folder that only this user can write to. */
export async function torchBench(gpus: Gpu[], dir: string): Promise<string> {
  const src = join(dir, 'bench.py'),
    given = process.env.WEIGHTATLAS_PYTHON ?? 'python3',
    python = given.includes('/') ? resolve(given) : given,
    // PyTorch numbers the GPUs in the order of this list. The indices of nvidia-smi only mean the same with this device order.
    // On a Jetson, the UUID has no "GPU-" in front, and CUDA does not find the GPU by it.
    only = `CUDA_VISIBLE_DEVICES=${gpus.map(g => (g.uuid?.startsWith('GPU-') ? g.uuid : g.index))}`;
  await writeFile(src, TORCH);
  // PyTorch can be on PYTHONPATH. An empty entry in it means the current folder, and Python would run what a model contains.
  return run('env', ['CUDA_DEVICE_ORDER=PCI_BUS_ID', only, python, src], 120000 + 30000 * gpus.length, dir);
}

export async function runBench(m: Machine, file: string | null): Promise<Bench> {
  const notes: string[] = [],
    out: Bench = { at: Date.now(), software: gpuSoftware(m), gpus: [], notes },
    dir = await mkdtemp(join(tmpdir(), 'weightatlas-')),
    apple = m.gpus.filter(g => g.vendor === 'apple'),
    nvidia = m.gpus.filter(g => g.vendor === 'nvidia');
  const fail = (what: string) => (e: Error) => {
    notes.push(`${what}: ${e.message.split('\n').filter(Boolean).at(-1)}`);
  };
  // One after another, because they compete for the same memory.
  try {
    const busy = await busyNow(m.gpus),
      add = (list: Gpu[], results: GpuBench[]) =>
        out.gpus.push(
          ...results.flatMap(r => (list[r.index] ? [{ ...r, index: list[r.index].index, busy: busy.get(list[r.index].index) }] : [])),
        );
    if (apple.length) {
      const src = join(dir, 'bench.swift');
      await writeFile(src, SWIFT);
      await run('xcrun', ['swiftc', '-O', '-o', join(dir, 'bench'), src], 90000)
        .then(() => run(join(dir, 'bench'), file ? [file] : [], 60000))
        .then(s => {
          const r = parseBench(s);
          add(apple, r.gpus);
          out.disk = r.disk;
          if (file && !out.disk) notes.push(NO_DISK);
        })
        .catch(e =>
          e.code === 'ENOENT' || /xcode|xcrun/i.test(e.message)
            ? notes.push('The GPU benchmark needs the Xcode command line tools: xcode-select --install')
            : fail('GPU benchmark')(e),
        );
    } else if (file && platform() === 'linux') {
      await linuxDisk(file)
        .then(x => {
          out.disk = x;
          if (!x) notes.push(NO_DISK);
        })
        .catch(fail('Storage benchmark'));
    }
    const allowed = allowedGpus(nvidia),
      split = allowed.filter(g => g.modes?.some(([k, v]) => k === 'MIG' && v === 'Enabled')),
      seen = allowed.filter(g => !split.includes(g));
    out.gpus.push(...split.map(g => ({ index: g.index, problem: 'It is split into instances (MIG), which are not supported.' })));
    if (seen.length) {
      await torchBench(seen, dir)
        .then(s => add(seen, parseBench(s).gpus))
        .catch(e =>
          /No module named 'torch'|No such file/.test(e.message)
            ? notes.push(
                'The GPU benchmark needs PyTorch. Start the tool from the environment where vLLM is installed, or set WEIGHTATLAS_PYTHON.',
              )
            : fail('GPU benchmark')(e),
        );
    } else if (nvidia.length && !allowed.length) notes.push('CUDA_VISIBLE_DEVICES hides all GPUs of this machine, so none was measured.');
    out.gpus.sort((a, b) => a.index - b.index);
    await cpuBandwidth(Math.max(1, Math.min(32, Math.floor(m.cpu.limit ?? m.cpu.physical), cpus().length)))
      .then(x => {
        out.cpuBandwidth = x;
      })
      .catch(fail('Memory benchmark'));
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
  return out;
}

// ---- keeping the result ----

/** Changes when older results cannot be used any more. */
const VERSION = 1;

/**
 * One file for each machine, because several servers can share a home folder. Other GPUs in the same machine get another
 * file too. The name is a hash, so it does not reveal serial numbers.
 */
async function fileFor(m: Machine): Promise<string> {
  const mac = platform() === 'darwin',
    system = mac
      ? /"IOPlatformUUID" = "([^"]+)"/.exec(await tryRun('ioreg', ['-rd1', '-c', 'IOPlatformExpertDevice']))?.[1]
      : await text('/etc/machine-id'),
    id = JSON.stringify([system || hostname(), m.gpus.map(g => [g.name, g.memory, g.cores, g.uuid])]),
    folder = process.env.XDG_STATE_HOME || (mac ? join(homedir(), 'Library/Application Support') : join(homedir(), '.local/state'));
  return join(folder, 'weightatlas', `benchmark-${createHash('sha256').update(id).digest('hex').slice(0, 16)}.json`);
}
export async function saveBench(m: Machine, bench: Bench): Promise<void> {
  const file = await fileFor(m);
  await mkdir(dirname(file), { recursive: true });
  await writeFile(file, JSON.stringify({ version: VERSION, bench }));
}
/** The last result of this machine, or null when there is none that can be read. */
export async function loadBench(m: Machine): Promise<Bench | null> {
  try {
    const kept = JSON.parse(await readFile(await fileFor(m), 'utf8'));
    return kept.version === VERSION ? kept.bench : null;
  } catch {
    return null;
  }
}
/** Runs the benchmark and keeps the result. One that measured no GPU does not replace an earlier one. */
export async function renewBench(m: Machine, file: string | null, earlier: Bench | null): Promise<Bench> {
  const now = await runBench(m, file),
    good = (b: Bench | null) => b?.gpus.some(g => g.bandwidth);
  if (good(now))
    await saveBench(m, now).catch(e => {
      now.notes.push(`The result could not be saved, so it is lost when Weight Atlas stops: ${e.message}`);
    });
  else if (good(earlier)) throw new Error(`The GPU could not be measured, so the earlier result stays. ${benchProblems(m, now).join(' ')}`);
  return now;
}
