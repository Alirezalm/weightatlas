import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import type { AddressInfo } from 'node:net';
import { join } from 'node:path';
import { test } from 'node:test';
import { readLive, readMachine } from '../src/node/machine.ts';
import { makeServer } from '../src/node/server.ts';
import { baseUrl, LoadTest, readMetrics } from '../src/node/serving.ts';

process.env.PATH = `${join(import.meta.dirname, 'fixtures')}:${process.env.PATH}`;

test('reads this machine, with eight NVIDIA GPUs added', async () => {
  const m = await readMachine(),
    nv = m.gpus.filter(g => g.vendor === 'nvidia');
  assert.ok(m.cpu.name && m.cpu.physical > 0 && m.cpu.logical >= m.cpu.physical, JSON.stringify(m.cpu));
  assert.ok(m.memory.total > 1e9);
  assert.equal(nv.length, 8);
  assert.equal(m.topology!.cells[0][1], 'NV18');
  assert.ok(m.software.some(([k, v]) => k === 'CUDA supported' && v === '12.4'));
  const l = await readLive(),
    g = l.gpus.find(x => x.power !== null && x.index === 3)!;
  assert.deepEqual([g.util, g.memUtil, g.power, g.slowed], [93, 53, 653.12, []]); // works without the field this version lacks
  assert.ok(l.memUsed > 0 && l.memUsed <= m.memory.total);
  assert.ok(l.cores.length > 0 && l.cores.every(c => c >= 0 && c <= 1));
  assert.ok(Object.keys(l.net).length > 0 || !['linux', 'darwin'].includes(process.platform));
});

/** Behaves like vLLM: token prompts, streamed chunks, usage at the end, and metrics. */
const mock = (o: { textOnly?: boolean } = {}) => {
  let made = 0,
    seen = 0;
  const s = createServer(async (req, res) => {
    if (req.url === '/metrics')
      return void res.end(
        `vllm:num_requests_running{engine="0",model_name="m"} 0.0\nvllm:generation_tokens_total{engine="0"} ${made}.0\nvllm:num_preemptions_total{engine="0"} 2.0\n`,
      );
    if (req.url === '/v1/models') return void res.end('{"data":[{"id":"org/m"}]}');
    let b = '';
    for await (const c of req) b += c;
    const q = JSON.parse(b);
    if (o.textOnly && typeof q.prompt !== 'string') return void res.writeHead(400).end('{"error":"prompt must be str"}');
    seen++;
    res.writeHead(200, { 'Content-Type': 'text/event-stream' });
    for (let i = 0; i < q.max_tokens; i++) {
      await new Promise(r => setTimeout(r, 2));
      made++;
      res.write(`data: {"choices":[{"text":"${i % 3 ? 'x' : ''}","finish_reason":null}]}\n\n`);
    }
    res.end(`data: {"choices":[],"usage":{"prompt_tokens":${q.prompt.length},"completion_tokens":${q.max_tokens}}}\n\ndata: [DONE]\n\n`);
  });
  return new Promise<{ url: string; close: () => void; seen: () => number }>(ok =>
    s.listen(0, '127.0.0.1', () =>
      ok({
        url: `http://127.0.0.1:${(s.address() as AddressInfo).port}`,
        close: () => {
          s.closeAllConnections();
          s.close();
        },
        seen: () => seen,
      }),
    ),
  );
};
const until = async (f: () => boolean) => {
  for (let i = 0; i < 400 && !f(); i++) await new Promise(r => setTimeout(r, 25));
  assert.ok(f(), 'took too long');
};

test('load test measures a vLLM-like server, and can be stopped', async () => {
  const s = await mock(),
    t = new LoadTest(),
    plan = { url: `${s.url}/v1/`, model: 'org/m', prompt: 50, output: 12, users: [2], vocab: 1000 };
  try {
    const r = await readMetrics(s.url);
    assert.deepEqual([r.models, r.state!.engine, r.state!.preemptions], [['org/m'], 'vLLM', 2]);
    t.start(plan);
    assert.throws(() => t.start(plan), /already running/);
    await until(() => !t.state.running);
    const l = t.state.levels[0];
    assert.equal(t.state.error, undefined);
    assert.deepEqual([l.failed, l.output, l.prompt], [0, 12, 50]); // chunks with empty text still count
    assert.ok(l.requests >= 4 && l.total > 0 && l.itl.p50 > 0.001 && l.ttft.p50 > 0);
    assert.ok(t.state.after!.generated! > t.state.before!.generated!);
    t.start({ ...plan, users: [1, 2, 4, 8] });
    await until(() => t.state.done > 0);
    t.cancel();
    await until(() => !t.state.running);
    assert.equal(t.state.levels.length, 0);
  } finally {
    s.close();
  }
});

test('load test falls back to text, and reports a server that refuses everything', async () => {
  const s = await mock({ textOnly: true }),
    t = new LoadTest(),
    plan = { url: s.url, model: 'org/m', prompt: 5, output: 4, users: [1], vocab: 1000 };
  try {
    t.start(plan);
    await until(() => !t.state.running);
    assert.equal(t.state.levels[0].failed, 0);
  } finally {
    s.close();
  }
  t.start({ ...plan, url: s.url });
  await until(() => !t.state.running);
  assert.match(t.state.error!, /ECONNREFUSED/);
  assert.throws(() => t.start({ ...plan, users: [100000] }), /Concurrency must be/);
  assert.throws(() => baseUrl('http://a:b@host'), /credentials/);
});

test('actions need the access token', async () => {
  const server = makeServer('/nowhere', [], 'secret').listen(0, '127.0.0.1');
  await new Promise(r => server.once('listening', r));
  const url = `http://127.0.0.1:${(server.address() as AddressInfo).port}/api/`,
    right = { 'X-Weight-Atlas': 'secret' },
    post = (path: string, headers: Record<string, string>, body = '{}') => fetch(url + path, { method: 'POST', headers, body });
  try {
    const refused = await post('load/state', {});
    assert.equal(refused.status, 401);
    assert.match((await refused.json()).error, /Open the link that Weight Atlas printed in the terminal/);
    assert.equal((await post('load/state', right)).status, 200);
    // Browsers ask first when another website wants to send this header. Without a permission in the answer they refuse.
    const asked = await fetch(`${url}load/state`, {
      method: 'OPTIONS',
      headers: { Origin: 'https://evil.example', 'Access-Control-Request-Headers': 'x-weight-atlas' },
    });
    assert.equal(asked.ok, false);
    assert.equal(asked.headers.get('access-control-allow-origin'), null);
    assert.equal((await post('constructor', right)).status, 405);
    assert.equal((await post('load/start', right, 'not json')).status, 400);
  } finally {
    server.close();
  }
});
