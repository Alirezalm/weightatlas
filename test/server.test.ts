import assert from 'node:assert/strict';
import { mkdtemp, mkdir, rm, symlink, writeFile } from 'node:fs/promises';
import { request } from 'node:http';
import type { AddressInfo } from 'node:net';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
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
    assert.deepEqual(await get('/api/file/0', { Range: 'bytes=2-4' }), { status: 206, body: '234' });
    assert.equal((await get('/api/file/0', { Range: 'bytes=50-60' })).status, 416);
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
