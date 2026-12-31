/** Results that the browser keeps in memory. The ones in its database are tested in `browser/cache.spec.ts`. */
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { cacheGet, cachePut } from '../src/ui/cache.ts';

/** A result of this size. The memory is never written, so it is not really used. */
const result = (bytes: number) => new Map([['a.weight', { count: 1, hist: { range: 1, bins: new Uint8Array(bytes) } }]]);
const kept = async (...keys: string[]) => {
  const found = [];
  for (const k of keys) if (await cacheGet(k)) found.push(k);
  return found;
};

test('results in memory make room for newer ones when they are too large together', async () => {
  await cachePut('a', result(400e6), false);
  await cachePut('b', result(400e6), false);
  assert.deepEqual(await kept('a', 'b'), ['a', 'b']);
  await cachePut('c', result(400e6), false);
  assert.deepEqual(await kept('a', 'b', 'c'), ['b', 'c']);
});

test('a result that is too large on its own does not push out the others', async () => {
  await cachePut('small', result(1000), false);
  await cachePut('huge', result(1.1e9), false);
  assert.deepEqual(await kept('small', 'huge'), ['small']);
});
