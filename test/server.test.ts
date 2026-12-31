import assert from 'node:assert/strict';
import { mkdtemp, mkdir, rm, symlink, utimes, writeFile } from 'node:fs/promises';
import { request } from 'node:http';
import type { AddressInfo } from 'node:net';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { fingerprint, groupModels, type FoundFile } from '../src/core/discover.ts';
import { readBytes } from '../src/core/source.ts';
import { findFiles } from '../src/node/fs-source.ts';
import { makeServer } from '../src/node/server.ts';

test('serves ranges of discovered files only, to local hosts only', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'wa-'));
  await mkdir(join(dir, 'snap'));
  await mkdir(join(dir, 'blobs'));
  await writeFile(join(dir, 'blobs/x'), '0123456789');
  await writeFile(join(dir, 'secret.txt'), 'secret');
  await writeFile(join(dir, 'index.html'), 'app');
  await symlink('../blobs/x', join(dir, 'snap/model.safetensors'));
  const files = await findFiles(dir);
  assert.equal(files.length, 1); // reached through the symlink
  const server = makeServer(join(dir, 'snap'), files).listen(0, '127.0.0.1');
  await new Promise(r => server.once('listening', r));
  const port = (server.address() as AddressInfo).port;
  const get = (path: string, headers = {}) =>
    new Promise<{ status: number; body: string }>((ok, no) => {
      request({ port, host: '127.0.0.1', path, headers }, res => {
        let body = '';
        res
          .on('data', d => {
            body += d;
          })
          .on('end', () => ok({ status: res.statusCode!, body }));
      })
        .on('error', no)
        .end();
    });
  try {
    const url = JSON.parse((await get('/api/files')).body)[0].desc.url;
    assert.deepEqual(await get(url, { Range: 'bytes=2-4' }), { status: 206, body: '234' });
    assert.equal((await get(url, { Range: 'bytes=50-60' })).status, 416);
    assert.equal((await get('/api/file/1')).status, 404);
    assert.equal((await get('/api/files', { Host: 'evil.example' })).status, 403);
    assert.notEqual((await get('/..%2fsecret.txt')).status, 200);
    assert.equal((await get('/api/unknown')).status, 404); // must not stop the server
    assert.equal((await get('//')).status, 400);
    assert.ok(!(await get('/api/files')).body.includes(dir)); // no absolute paths leak
  } finally {
    server.close();
    await rm(dir, { recursive: true });
  }
});

test('results of one file are never reused for another', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'wa-')),
    path = (name: string) => join(dir, name, 'model.safetensors');
  // Same name, size and time, as after unpacking an archive.
  const write = async (name: string, text: string, seconds = 1e9) => {
    await mkdir(join(dir, name), { recursive: true });
    await writeFile(path(name), text);
    await utimes(path(name), seconds, seconds);
  };
  await write('run1', 'aaaa');
  await write('run2', 'bbbb');
  await symlink('run1', join(dir, 'latest'));
  const key = async (name: string) => fingerprint(groupModels(await findFiles(path(name)))[0]);
  const files = await findFiles(dir),
    server = makeServer(dir, files).listen(0, '127.0.0.1');
  await new Promise(r => server.once('listening', r));
  const base = `http://127.0.0.1:${(server.address() as AddressInfo).port}`,
    list = async (): Promise<FoundFile[]> => {
      const found: FoundFile[] = await (await fetch(`${base}/api/files`)).json();
      // Node.js needs a full address, a page does not.
      for (const f of found) if (f.desc.kind === 'http') f.desc.url = base + f.desc.url;
      return found.sort((a, b) => a.path.localeCompare(b.path));
    },
    read = async (f: FoundFile) => new TextDecoder().decode(await readBytes(f.desc, 0, 4));
  try {
    assert.notEqual(await key('run1'), await key('run2'));
    assert.equal(await key('run1'), await key('run1'));
    assert.equal(await key('latest'), await key('run1'));
    await rm(join(dir, 'latest'));
    await symlink('run2', join(dir, 'latest'));
    assert.equal(await key('latest'), await key('run2'));

    const before = await list();
    assert.deepEqual(await Promise.all(before.map(read)), ['aaaa', 'bbbb']);
    assert.notEqual(before[0].desc.id, before[1].desc.id);

    // Training overwrites a checkpoint while the server runs.
    await write('run1', 'cccc', 2e9);
    await assert.rejects(read(before[0]), /model\.safetensors has changed on disk\. Reload the page/);
    const after = await list();
    assert.equal(await read(after[0]), 'cccc');
    assert.notEqual(fingerprint(groupModels([after[0]])[0]), fingerprint(groupModels([before[0]])[0]));

    await rm(path('run2'));
    assert.deepEqual(
      (await list()).map(f => f.path),
      [before[0].path],
    );
    await assert.rejects(read(before[1]), /404/);
  } finally {
    server.close();
    await rm(dir, { recursive: true });
  }
});
