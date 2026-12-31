import assert from 'node:assert/strict';
import type { AddressInfo } from 'node:net';
import { join } from 'node:path';
import { test } from 'node:test';
import { readLive, readMachine } from '../src/node/machine.ts';
import { makeServer } from '../src/node/server.ts';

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

test('actions need the access token', async () => {
  const server = makeServer('/nowhere', [], 'secret').listen(0, '127.0.0.1');
  await new Promise(r => server.once('listening', r));
  const url = `http://127.0.0.1:${(server.address() as AddressInfo).port}/api/`,
    right = { 'X-Weight-Atlas': 'secret' },
    post = (path: string, headers: Record<string, string>) => fetch(url + path, { method: 'POST', headers });
  try {
    const refused = await post('machine', {});
    assert.equal(refused.status, 401);
    assert.match((await refused.json()).error, /Open the link that Weight Atlas printed in the terminal/);
    assert.equal((await post('machine', right)).status, 200);
    // Browsers ask first when another website wants to send this header. Without a permission in the answer they refuse.
    const asked = await fetch(`${url}machine`, {
      method: 'OPTIONS',
      headers: { Origin: 'https://evil.example', 'Access-Control-Request-Headers': 'x-weight-atlas' },
    });
    assert.equal(asked.ok, false);
    assert.equal(asked.headers.get('access-control-allow-origin'), null);
    assert.equal((await post('constructor', right)).status, 405);
  } finally {
    server.close();
  }
});
