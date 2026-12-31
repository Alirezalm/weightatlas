/** Reading an inference server's metrics, summarising load tests, and explaining the result. */
import type { Advice, Live, Machine } from './hardware.ts';
import type { Estimate, Precision } from './perf.ts';

export interface Sample {
  name: string;
  labels: Record<string, string>;
  value: number;
}
export function parsePrometheus(text: string): Sample[] {
  const out: Sample[] = [];
  for (const line of text.split('\n')) {
    const m = /^([a-zA-Z_:][\w:]*)(?:\{(.*)\})?\s+(\S+)/.exec(line);
    if (!m) continue;
    const labels: Record<string, string> = {};
    for (const l of (m[2] ?? '').matchAll(/([a-zA-Z_]\w*)="((?:[^"\\]|\\.)*)"/g))
      labels[l[1]] = l[2].replace(/\\(.)/g, (_, c) => (c === 'n' ? '\n' : c));
    out.push({ name: m[1], labels, value: m[3] === '+Inf' ? Infinity : Number(m[3]) });
  }
  return out;
}

export interface Histo {
  sum: number;
  count: number;
}
export interface ServerState {
  t: number;
  engine: 'vLLM' | 'llama.cpp' | 'unknown';
  model: string | null;
  running: number | null;
  waiting: number | null;
  kvUsage: number | null;
  prompt: number | null;
  generated: number | null;
  prefixQueries: number | null;
  prefixHits: number | null;
  preemptions: number | null;
  ttft: Histo | null;
  itl: Histo | null;
  queue: Histo | null;
  config: Record<string, string>;
}

export function readServer(samples: Sample[], t: number): ServerState {
  // Counters gain "_total" when exposed; older versions used other names for a few metrics. Values are summed over engines.
  const sum = (...names: string[]): number | null => {
    for (const n of names) {
      const s = samples.filter(x => x.name === n || x.name === `${n}_total`);
      if (s.length) return s.reduce((a, x) => a + x.value, 0);
    }
    return null;
  };
  const mean = (...names: string[]) => {
    for (const n of names) {
      const s = samples.filter(x => x.name === n);
      if (s.length) return s.reduce((a, x) => a + x.value, 0) / s.length;
    }
    return null;
  };
  const histo = (...names: string[]): Histo | null => {
    for (const n of names) {
      const total = sum(`${n}_sum`),
        many = sum(`${n}_count`);
      if (total !== null && many !== null) return { sum: total, count: many };
    }
    return null;
  };
  const vllm = samples.some(s => s.name.startsWith('vllm:')),
    llama = samples.some(s => s.name.startsWith('llamacpp:'));
  return {
    t,
    engine: vllm ? 'vLLM' : llama ? 'llama.cpp' : 'unknown',
    model: samples.find(s => s.labels.model_name)?.labels.model_name ?? null,
    running: sum('vllm:num_requests_running', 'llamacpp:requests_processing'),
    waiting: sum('vllm:num_requests_waiting', 'llamacpp:requests_deferred'),
    kvUsage: mean('vllm:kv_cache_usage_perc', 'vllm:gpu_cache_usage_perc', 'llamacpp:kv_cache_usage_ratio'),
    prompt: sum('vllm:prompt_tokens', 'llamacpp:prompt_tokens'),
    generated: sum('vllm:generation_tokens', 'llamacpp:tokens_predicted'),
    prefixQueries: sum('vllm:prefix_cache_queries', 'vllm:gpu_prefix_cache_queries'),
    prefixHits: sum('vllm:prefix_cache_hits', 'vllm:gpu_prefix_cache_hits'),
    preemptions: sum('vllm:num_preemptions'),
    ttft: histo('vllm:time_to_first_token_seconds'),
    itl: histo('vllm:inter_token_latency_seconds', 'vllm:time_per_output_token_seconds'),
    queue: histo('vllm:request_queue_time_seconds'),
    config: samples.find(s => s.name === 'vllm:cache_config_info')?.labels ?? {},
  };
}

/** The short name of a model id, which may be a repository, a folder or a path inside the Hugging Face cache. */
export const modelBase = (id: string): string =>
  modelName(id)
    .split('/')
    .at(-1)!
    .toLowerCase()
    .replace(/\.gguf$/, '');
export function modelName(id: string): string {
  const repo = /models--([^/]+?)--([^/]+)/.exec(id);
  if (repo) return `${repo[1]}/${repo[2]}`;
  const p = id.replace(/\/+$/, '').split('/');
  return p.length > 2 ? p.at(-1)! : p.join('/');
}

/** Average of what was added between two readings. Exact, unlike quantiles read from coarse buckets. Null when nothing happened. */
export function histoMean(now: Histo | null, before: Histo | null): number | null {
  if (!now) return null;
  const same = before && before.count <= now.count,
    n = now.count - (same ? before.count : 0);
  return n > 0 ? (now.sum - (same ? before.sum : 0)) / n : null;
}
/** Per-second rate of a counter. Null after a restart or without two readings. */
export const rate = (now: number | null, before: number | null, dt: number): number | null =>
  now === null || before === null || now < before || !(dt > 0) ? null : (now - before) / dt;

// ---- load test ----

export interface RequestResult {
  ok: boolean;
  error?: string;
  start: number;
  first: number;
  end: number;
  prompt: number;
  output: number;
  gaps: number[];
}
export interface Level {
  users: number;
  requests: number;
  failed: number;
  error?: string;
  seconds: number;
  prompt: number;
  output: number;
  /** Output tokens per second over all users. */ total: number;
  ttft: { p50: number; p95: number };
  itl: { p50: number; p95: number } /** Mean time per output token of a request. */;
  perToken: number;
  gpu: { util: number | null; memUtil: number | null; power: number | null; memUsed: number | null; slowed: string[] };
}
export interface LoadPlan {
  url: string;
  model: string;
  key?: string;
  prompt: number;
  output: number;
  users: number[];
  vocab: number;
}
export interface Run {
  id: string;
  at: number;
  plan: Omit<LoadPlan, 'key'>;
  engine: string;
  hardware: string;
  levels: Level[];
}

export function quantile(v: number[], q: number): number {
  if (!v.length) return NaN;
  const s = [...v].sort((a, b) => a - b),
    x = q * (s.length - 1),
    i = Math.floor(x);
  return s[i] + ((s[i + 1] ?? s[i]) - s[i]) * (x - i);
}
export function summarise(users: number, all: RequestResult[], live: Live[]): Level {
  const r = all.filter(x => x.ok),
    t0 = Math.min(...r.map(x => x.start)),
    t1 = Math.max(...r.map(x => x.end)),
    out = r.reduce((s, x) => s + x.output, 0);
  const each = r.filter(x => x.output > 1).map(x => (x.end - x.first) / (x.output - 1)),
    avg = (v: (number | null)[]) => {
      const o = v.filter(x => x !== null);
      return o.length ? o.reduce((a, b) => a + b, 0) / o.length : null;
    };
  const g = live.flatMap(l => l.gpus),
    ttft = r.map(x => x.first - x.start),
    gaps = r.flatMap(x => x.gaps);
  return {
    users,
    requests: all.length,
    failed: all.length - r.length,
    error: all.find(x => !x.ok)?.error,
    seconds: r.length ? t1 - t0 : 0,
    total: r.length ? out / (t1 - t0) : 0,
    prompt: r.length ? r.reduce((s, x) => s + x.prompt, 0) / r.length : 0,
    output: r.length ? out / r.length : 0,
    ttft: { p50: quantile(ttft, 0.5), p95: quantile(ttft, 0.95) },
    itl: { p50: quantile(gaps, 0.5), p95: quantile(gaps, 0.95) },
    perToken: each.length ? each.reduce((a, b) => a + b, 0) / each.length : NaN,
    gpu: {
      util: avg(g.map(x => x.util)),
      memUtil: avg(g.map(x => x.memUtil)),
      power: avg(g.map(x => x.power)),
      memUsed: g.length ? Math.max(...g.map(x => x.memUsed)) : null,
      slowed: [...new Set(g.flatMap(x => x.slowed))],
    },
  };
}
export interface Target {
  ttft: number;
  perToken: number;
}
/** The most users served while both limits hold at the 95th percentile. */
export const bestWithin = (levels: Level[], t: Target): Level | null =>
  levels.filter(l => !l.failed && l.ttft.p95 <= t.ttft && l.itl.p95 <= t.perToken).sort((a, b) => b.total - a.total)[0] ?? null;

/**
 * Bits of the KV cache by the name that vLLM reports. "auto" follows the checkpoint. Null for a name that is unknown here.
 * Some layers can have more bits than the name says. Then the limit is too high, but still a limit.
 */
export function cacheType(name: string): Precision | null {
  if (name === 'auto') return 'stored';
  if (/^b?float16$/.test(name)) return 16;
  if (/^(fp8|int8)(_|$)/.test(name)) return 8;
  return /^(nvfp4|int4)(_|$)/.test(name) ? 4 : null;
}

/** Compare a load test with the limits for the same model and hardware. */
export function diagnose(
  levels: Level[],
  est: (users: number, prompt: number, output: number) => Estimate | null,
  m: Machine | null,
  before: ServerState | null,
  after: ServerState | null,
): Advice[] {
  const out: Advice[] = [],
    add = (severity: Advice['severity'], title: string, why: string) => out.push({ severity, title, why }),
    good = levels.filter(l => l.total > 0);
  if (!good.length) {
    if (levels.length) add('critical', 'Every request failed', levels[0].error ?? 'The server returned no output.');
    return out;
  }
  const lost = levels.reduce((s, l) => s + l.failed, 0),
    p = (x: number) => `${Math.round(x * 100)}%`;
  if (lost) add('critical', `${lost} request${lost > 1 ? 's' : ''} failed`, levels.find(l => l.error)!.error!);
  const first = good[0],
    limits = good.map(l => est(l.users, l.prompt, l.output)),
    // With several requests, a server can be faster than one step for all of them, because some can wait. The total has a limit.
    decode = first.users === 1 && first.perToken > 0 && limits[0] ? limits[0].step / first.perToken : 0,
    most = Math.max(decode, ...good.map((l, i) => l.total / (limits[i]?.total ?? Infinity)));
  if (most > 1.1)
    add(
      'warning',
      `Measured throughput exceeds the roofline (${p(most)})`,
      'The selected model or hardware does not match the server. Check the checkpoint, its precision and the number of GPUs.',
    );
  else if (decode) {
    const got = decode,
      e1 = limits[0]!;
    if (got > 0.65)
      add(
        'info',
        `Single-request decode reaches ${p(got)} of the ${e1.limit} bound`,
        'Close to the hardware limit. Higher single-request throughput needs fewer bytes per token: weight quantization, a smaller model, or speculative decoding.',
      );
    else if (got > 0.35)
      add(
        'info',
        `Single-request decode reaches ${p(got)} of the ${e1.limit} bound`,
        'Part of the step time is overhead. Check the engine version, kernels for this precision, and CPU overhead between steps.',
      );
    else
      add(
        'warning',
        `Single-request decode reaches only ${p(got)} of the ${e1.limit} bound`,
        first.gpu.util !== null && first.gpu.util < 70
          ? `The GPU was ${Math.round(first.gpu.util)}% utilized, so it was stalled on something else. Check CPU load, tokenization and streaming overhead.`
          : 'GPU utilization was high but efficiency low. Check clocks, other processes on the GPU, and whether the engine has optimized kernels for this precision.',
      );
  }
  // The same loss at every batch size is a fixed cost per step, not a slow computation. This leaves out an MoE, because its
  // steps can also take longer when more requests need more experts.
  const known = (e: Estimate | null) => e && e.mostPerPass === e.weightsPerPass,
    gaps = good.flatMap((l, i) => (known(limits[i]) && l.itl.p50 > 0 ? [l.itl.p50 - limits[i]!.step] : [])),
    shortest = Math.min(...gaps),
    longest = Math.max(...gaps);
  if (gaps.length >= 3 && shortest > 0.15 * first.itl.p50 && longest < 2 * shortest)
    add(
      'info',
      `Fixed overhead of about ${((shortest + longest) * 500).toFixed(1)} ms per step, independent of concurrency`,
      'Points to work between steps, such as scheduling, sampling and kernel launch. Larger models and batches amortize it.',
    );
  const peak = good.reduce((a, l) => (l.total > a.total ? l : a)),
    last = good.at(-1)!;
  if (good.length > 1) {
    const gain = peak.total / first.total,
      by = peak.users / first.users;
    if (by > 1 && gain < 1.3)
      add(
        'warning',
        'Throughput does not scale with concurrency',
        `From concurrency ${first.users} to ${peak.users}, output throughput grew only ${gain.toFixed(1)}×. The server may cap concurrent sequences (--max-num-seqs in vLLM), or it does not batch.`,
      );
    else
      add(
        'info',
        `Batching raises output throughput ${gain.toFixed(1)}×`,
        `Peak: ${Math.round(peak.total).toLocaleString('en-US')} tok/s at concurrency ${peak.users}.`,
      );
    if (last.users > peak.users && last.total < peak.total * 0.95)
      add(
        'warning',
        `Throughput degrades beyond concurrency ${peak.users}`,
        'Past this point requests compete for KV cache or compute. Cap concurrent sequences there (--max-num-seqs in vLLM).',
      );
    if (last.ttft.p95 > 5 * first.ttft.p95 && last.ttft.p95 > 1)
      add(
        'warning',
        `p95 TTFT grows to ${last.ttft.p95.toFixed(1)} s at concurrency ${last.users}`,
        'Requests are queueing, or long prefills block each other. More replicas, chunked prefill or lower concurrency help.',
      );
  }
  const pre = after?.preemptions !== null && before?.preemptions !== null && after && before ? after.preemptions! - before.preemptions! : 0;
  if (pre > 0)
    add(
      'warning',
      `${pre} request${pre > 1 ? 's were' : ' was'} preempted`,
      'The KV cache was exhausted, so sequences were evicted and recomputed. Raise --gpu-memory-utilization, lower --max-num-seqs, or shorten the sequences.',
    );
  const slow = [...new Set(good.flatMap(l => l.gpu.slowed))];
  if (slow.length)
    add(
      slow.every(s => s === 'power limit') ? 'info' : 'warning',
      `The GPU was throttled by ${slow.join(' and ')}`,
      'Throughput would be higher at full clocks.',
    );
  if (m && last.gpu.util !== null && last.gpu.util < 60 && last.users > 1)
    add(
      'warning',
      `GPU utilization was only ${Math.round(last.gpu.util)}% at concurrency ${last.users}`,
      'The bottleneck is outside the GPU: CPU scheduling, tokenization, or no batching.',
    );
  const rank = { critical: 0, warning: 1, info: 2 };
  return out.sort((a, b) => rank[a.severity] - rank[b.severity]);
}
