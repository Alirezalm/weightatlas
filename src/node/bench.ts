/** Short benchmarks of the numbers that bound inference speed. Each takes a second or two. */
import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import { cpus, platform, tmpdir } from 'node:os';
import { join } from 'node:path';
import { Worker } from 'node:worker_threads';
import { parseBench, type Bench, type Machine } from '../core/hardware.ts';
import { run } from './machine.ts';

const SWIFT = `
import Foundation
import Metal
import MetalPerformanceShaders
func emit(_ k: String, _ v: Double) { print("\\(k) \\(v)") }
let args = CommandLine.arguments
if args.count > 1 {
  // Reads around the file cache. Parts that are already cached still come from memory.
  let fd = open(args[1], O_RDONLY)
  if fd >= 0 {
    _ = fcntl(fd, F_NOCACHE, 1)
    let n = 16 << 20, buf = UnsafeMutableRawPointer.allocate(byteCount: n, alignment: 16384), t0 = Date()
    var got = 0
    while Date().timeIntervalSince(t0) < 1.0 { let r = read(fd, buf, n); if r <= 0 { break }; got += r }
    if got > 100 << 20 { emit("disk", Double(got) / Date().timeIntervalSince(t0)) }
    close(fd)
  }
}
guard let dev = MTLCreateSystemDefaultDevice(), let q = dev.makeCommandQueue() else { exit(0) }
emit("usable", Double(dev.recommendedMaxWorkingSetSize))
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
var best = 0.0
for _ in 0..<12 {
  let cb = q.makeCommandBuffer()!, e = cb.makeComputeCommandEncoder()!
  e.setComputePipelineState(pipe); e.setBuffer(a, offset: 0, index: 0); e.setBuffer(o, offset: 0, index: 1)
  for _ in 0..<4 { e.dispatchThreads(MTLSize(width: size / 4096, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)) }
  e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
  best = max(best, 4 * Double(size) / (cb.gpuEndTime - cb.gpuStartTime))
}
let n = 4096, d = MPSMatrixDescriptor(rows: n, columns: n, rowBytes: n * 2, dataType: .float16)
let x = MPSMatrix(buffer: a, offset: 0, descriptor: d), y = MPSMatrix(buffer: a, offset: n * n * 2, descriptor: d), z = MPSMatrix(buffer: a, offset: n * n * 4, descriptor: d)
let mul = MPSMatrixMultiplication(device: dev, resultRows: n, resultColumns: n, interiorColumns: n)
var fl = 0.0
for _ in 0..<6 {
  let cb = q.makeCommandBuffer()!
  mul.encode(commandBuffer: cb, leftMatrix: x, rightMatrix: y, resultMatrix: z)
  cb.commit(); cb.waitUntilCompleted()
  fl = max(fl, 2 * pow(Double(n), 3) / (cb.gpuEndTime - cb.gpuStartTime))
}
// The kernel of an LLM decode step: a weight matrix far larger than any cache times a batch of k vectors.
// The batch size sets the operational intensity, so the sweep walks along the roofline.
let N = 16384, w = MPSMatrix(buffer: a, offset: 0, descriptor: MPSMatrixDescriptor(rows: N, columns: N, rowBytes: N * 2, dataType: .float16))
for p in 0...10 {
  let k = 1 << p, ops = 2 * Double(N * N * k), traffic = 2 * Double(N * N) + 4 * Double(N * k)
  var t = Double.infinity
  // Libraries favor one side or the other at some sizes, so both are tried.
  for left in [true, false] {
    let d = left ? MPSMatrixDescriptor(rows: N, columns: k, rowBytes: k * 2, dataType: .float16) : MPSMatrixDescriptor(rows: k, columns: N, rowBytes: N * 2, dataType: .float16)
    let v = MPSMatrix(buffer: a, offset: 1 << 29, descriptor: d), r = MPSMatrix(buffer: a, offset: 3 << 28, descriptor: d)
    let m = MPSMatrixMultiplication(device: dev, resultRows: left ? N : k, resultColumns: left ? k : N, interiorColumns: N)
    for _ in 0..<5 {
      let cb = q.makeCommandBuffer()!
      m.encode(commandBuffer: cb, leftMatrix: left ? w : v, rightMatrix: left ? v : w, resultMatrix: r)
      cb.commit(); cb.waitUntilCompleted()
      if cb.status == .completed { t = min(t, cb.gpuEndTime - cb.gpuStartTime) }
    }
  }
  if t < .infinity { print("sweep \\(ops / traffic) \\(ops / t)"); best = max(best, traffic / t); fl = max(fl, ops / t) }
}
emit("bandwidth", best)
emit("flops", fl)
`;

const TORCH = `
import time, torch
assert torch.cuda.is_available(), "PyTorch cannot use the GPU"
free, total = torch.cuda.mem_get_info(0)
assert free > 3e9, "Less than 3 GB of GPU memory is free. Stop the running server and measure again."
n = int(min(4e9, free * 0.3)) // 4
a = torch.empty(n, dtype=torch.float32, device="cuda:0").fill_(1); b = torch.empty_like(a)
def best(f, r=12):
    t = 1e9
    for _ in range(r):
        torch.cuda.synchronize(); s = time.perf_counter(); f(); torch.cuda.synchronize(); t = min(t, time.perf_counter() - s)
    return t
bandwidth = 2 * n * 4 / best(lambda: b.copy_(a))
del a, b; torch.cuda.empty_cache()
k = 8192; x = torch.randn(k, k, dtype=torch.bfloat16, device="cuda:0"); y = torch.randn_like(x)
flops = 2 * k ** 3 / best(lambda: x @ y)
del x, y; torch.cuda.empty_cache()
# The kernel of an LLM decode step: a weight matrix far larger than any cache times a batch of k vectors.
# The batch size sets the operational intensity, so the sweep walks along the roofline.
N, REPS = 16384, 8
w = torch.randn(N, N, dtype=torch.bfloat16, device="cuda:0")
def repeat(f):
    def g():
        for _ in range(REPS): f()
    return g
for p in range(11):
    k = 2 ** p; ops = 2 * N * N * k; traffic = 2 * N * N + 4 * N * k
    v = torch.randn(N, k, dtype=torch.bfloat16, device="cuda:0"); r = torch.empty_like(v); vt = v.T.contiguous(); rt = torch.empty_like(vt)
    t = min(best(repeat(lambda: torch.mm(w, v, out=r)), 4), best(repeat(lambda: torch.mm(vt, w, out=rt)), 4)) / REPS
    print("sweep", ops / traffic, ops / t)
    bandwidth = max(bandwidth, traffic / t); flops = max(flops, ops / t)
print("bandwidth", bandwidth)
print("flops", flops)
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

export async function runBench(m: Machine, file: string | null): Promise<Bench> {
  const notes: string[] = [],
    out: Bench = { at: Date.now(), notes },
    dir = await mkdtemp(join(tmpdir(), 'weightatlas-'));
  const fail = (what: string) => (e: Error) => {
    notes.push(`${what}: ${e.message.split('\n').filter(Boolean).at(-1)}`);
  };
  // One after another, because they compete for the same memory.
  try {
    if (platform() === 'darwin') {
      const src = join(dir, 'bench.swift');
      await writeFile(src, SWIFT);
      await run('xcrun', ['swiftc', '-O', '-o', join(dir, 'bench'), src], 90000)
        .then(() => run(join(dir, 'bench'), file ? [file] : [], 40000))
        .then(s => {
          const r = parseBench(s);
          out.sweep = r.sweep;
          out.gpuBandwidth = r.bandwidth;
          out.gpuFlops = r.flops;
          out.gpuUsable = r.usable;
          out.disk = r.disk;
        })
        .catch(e =>
          e.code === 'ENOENT' || /xcode|xcrun/i.test(e.message)
            ? notes.push('The GPU benchmark needs the Xcode command line tools: xcode-select --install')
            : fail('GPU benchmark')(e),
        );
    } else {
      if (m.gpus.some(g => g.vendor === 'nvidia')) {
        const src = join(dir, 'bench.py');
        await writeFile(src, TORCH);
        await run(process.env.WEIGHTATLAS_PYTHON ?? 'python3', ['-I', src], 90000)
          .then(s => {
            const r = parseBench(s);
            out.sweep = r.sweep;
            out.gpuBandwidth = r.bandwidth;
            out.gpuFlops = r.flops;
          })
          .catch(e =>
            /No module named 'torch'|ENOENT/.test(e.message)
              ? notes.push(
                  'The GPU benchmark needs PyTorch. Start the tool from the environment where vLLM is installed, or set WEIGHTATLAS_PYTHON.',
                )
              : fail('GPU benchmark')(e),
          );
      }
      if (file) {
        const t = performance.now(),
          size = 1 << 30;
        // Direct reads skip the file cache.
        await run('dd', [`if=${file}`, 'of=/dev/null', 'bs=16M', 'count=64', 'iflag=direct'], 30000)
          .then(() => {
            out.disk = size / ((performance.now() - t) / 1000);
          })
          .catch(fail('Disk benchmark'));
      }
    }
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
