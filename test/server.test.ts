import assert from 'node:assert/strict';
import { mkdtemp, mkdir, rm, symlink, utimes, writeFile } from 'node:fs/promises';
import { request, type Server } from 'node:http';
import type { AddressInfo } from 'node:net';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { fingerprint, groupModels, type FoundFile } from '../src/core/discover.ts';
import { readBytes } from '../src/core/source.ts';
import { findFiles } from '../src/node/fs-source.ts';
import { makeServer } from '../src/node/server.ts';

const TOKEN = 'the-access-token';
/** Unlike `fetch`, this sends the path exactly as it is written. */
const ask = (server: Server, path: string, o: { method?: string; headers?: Record<string, string> } = {}) =>
  new Promise<{ status: number; body: string }>((ok, no) => {
    request({ port: (server.address() as AddressInfo).port, host: '127.0.0.1', path, ...o }, res => {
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

test('serves ranges of discovered files only, to local hosts only', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'wa-'));
  await mkdir(join(dir, 'snap'));
  await mkdir(join(dir, 'blobs'));
  await writeFile(join(dir, 'blobs/x'), '0123456789');
  await writeFile(join(dir, 'secret.txt'), 'secret');
  await writeFile(join(dir, 'index.html'), 'app');
  await symlink('../blobs/x', join(dir, 'snap/model.safetensors'));
  const files = await findFiles([dir]);
  assert.equal(files.length, 1); // reached through the symlink
  const server = makeServer(join(dir, 'snap'), files, TOKEN).listen(0, '127.0.0.1');
  await new Promise(r => server.once('listening', r));
  const get = (path: string, headers = {}) => ask(server, path, { headers: { 'X-Weight-Atlas': TOKEN, ...headers } });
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

test('nothing below /api answers without the access token', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'wa-'));
  await writeFile(join(dir, 'model.safetensors'), 'weights');
  await writeFile(join(dir, 'index.html'), 'app');
  const server = makeServer(dir, await findFiles([dir]), TOKEN).listen(0, '127.0.0.1');
  await new Promise(r => server.once('listening', r));
  const right = { 'X-Weight-Atlas': TOKEN };
  try {
    const { desc } = JSON.parse((await ask(server, '/api/files', { headers: right })).body)[0],
      file: string = desc.url;
    assert.equal((await ask(server, file, { headers: right })).body, 'weights');
    // A page that is still open after the tool was started again has an old token.
    desc.url = `http://127.0.0.1:${(server.address() as AddressInfo).port}${file}`;
    assert.equal(new TextDecoder().decode(await readBytes(desc, 0, 7)), 'weights');
    await assert.rejects(readBytes({ ...desc, token: 'old' }, 0, 7), /Open the link that Weight Atlas printed in the terminal/);
    // The same address can be written in several ways.
    const paths = ['/api/files', '/x/../api/files', '/x/%2e%2e/api/files', '/./api/files', 'http://localhost/api/files'];
    for (const path of [...paths, file, `/x/..${file}`, '/api/load/state', '/api/unknown'])
      for (const method of ['GET', 'HEAD', 'POST', 'OPTIONS'])
        for (const given of [undefined, '', '1', TOKEN.slice(1), `${TOKEN}x`, TOKEN.toUpperCase()]) {
          const r = await ask(server, path, { method, headers: given === undefined ? {} : { 'X-Weight-Atlas': given } });
          assert.equal(r.status, 401, `${method} ${path} with ${given}`);
          assert.doesNotMatch(r.body, /weights|safetensors/);
        }
    // It is not accepted in the address either, because addresses end up in logs.
    assert.equal((await ask(server, `/api/files?token=${TOKEN}`)).status, 401);
    // The app itself needs no token, so that it can say how to get access.
    assert.deepEqual(await ask(server, '/'), { status: 200, body: 'app' });
  } finally {
    server.close();
    await rm(dir, { recursive: true });
  }
});

test('finds the models of several folders and files, each of them once', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'wa-'));
  const all = ['run1/ckpt/model', 'run2/ckpt/model', 'run1/part-00001-of-00002', 'run2/part-00002-of-00002'];
  for (const p of [...all, 'm/a/model', 'x/m/a/model', 'y/a/model']) {
    await mkdir(join(dir, p, '..'), { recursive: true });
    await writeFile(join(dir, `${p}.safetensors`), p);
  }
  const find = async (...roots: string[]) =>
    (await groupModels(await findFiles(roots.map(r => join(dir, r))))).map(m => `${m.name}: ${m.files.length}`);
  try {
    assert.deepEqual(await find('run1/ckpt'), ['ckpt: 1']);
    assert.deepEqual(await find('run1/ckpt', 'run2/ckpt'), ['run1/ckpt: 1', 'run2/ckpt: 1']);
    assert.deepEqual(await find('run1/ckpt', 'run1/ckpt/', 'run1/ckpt/model.safetensors'), ['ckpt: 1']);
    assert.deepEqual(await find('run1/ckpt/model.safetensors'), ['model: 1']);
    assert.deepEqual(await find('run1/ckpt/model.safetensors', 'run2/ckpt/model.safetensors'), [
      'run1/ckpt/model: 1',
      'run2/ckpt/model: 1',
    ]);
    assert.deepEqual(await find('run1', 'run1/ckpt'), ['ckpt: 1', 'run1: 1']);
    // Shards from different folders belong to different models, even when their numbers fit together.
    assert.deepEqual(await find('run1/part-00001-of-00002.safetensors', 'run2/part-00002-of-00002.safetensors'), [
      'run1/part: 1',
      'run2/part: 1',
    ]);
    // "a" below the first folder and the second folder itself would both be shown as "m/a".
    assert.deepEqual(await find('m', 'x/m/a', 'y/a'), ['m/a: 1', 'm/a (2): 1', 'y/a: 1']);
    await assert.rejects(findFiles([join(dir, 'missing')]), /ENOENT/);
  } finally {
    await rm(dir, { recursive: true });
  }
});

test('a file that is given directly is read with the config.json next to it', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'wa-')),
    at = (name: string) => join(dir, name);
  for (const folder of ['one', 'two', 'none']) await mkdir(at(folder));
  for (const file of ['one/model.safetensors', 'one/config.json', 'one/model.safetensors.index.json', 'none/c.safetensors'])
    await writeFile(at(file), file);
  for (const file of ['two/a.safetensors', 'two/b.safetensors', 'two/config.json']) await writeFile(at(file), file);
  const find = async (...paths: string[]) => {
    const files = await findFiles(paths.map(at));
    assert.equal(new Set(files.map(f => f.path)).size, files.length, 'every file is listed once');
    return (await groupModels(files)).map(m => [m.name, m.config && files.find(f => f.desc === m.config)?.path, m.index?.name]);
  };
  try {
    assert.deepEqual(await find('one/model.safetensors'), [['model', 'one/config.json', undefined]]);
    assert.deepEqual(await find('two/a.safetensors', 'two/b.safetensors'), [
      ['a', 'two/config.json', undefined],
      ['b', 'two/config.json', undefined],
    ]);
    assert.deepEqual(await find('none/c.safetensors'), [['c', undefined, undefined]]);
    assert.deepEqual(await find('one/model.safetensors', 'one'), [['one', 'one/config.json', 'model.safetensors.index.json']]);
  } finally {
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
  const print = async (files: FoundFile[]) => fingerprint((await groupModels(files))[0]),
    key = async (name: string) => print(await findFiles([path(name)]));
  const files = await findFiles([dir]),
    server = makeServer(dir, files, TOKEN).listen(0, '127.0.0.1');
  await new Promise(r => server.once('listening', r));
  const base = `http://127.0.0.1:${(server.address() as AddressInfo).port}`,
    list = async (): Promise<FoundFile[]> => {
      const found: FoundFile[] = await (await fetch(`${base}/api/files`, { headers: { 'X-Weight-Atlas': TOKEN } })).json();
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
    assert.notEqual(await print([after[0]]), await print([before[0]]));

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
