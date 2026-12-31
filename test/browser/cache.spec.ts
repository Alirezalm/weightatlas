/** Scan results are kept in the browser. Losing one only costs time, but the app must never wait for them. */
import { join } from 'node:path';
import { back, expect, model, rms, test, type Page } from './app.ts';
import { writeModel } from './serve.ts';

const only = async (folder: string) => {
  await writeModel(join(folder, 'only'), 1);
  return [folder];
};

/** The names of all stored results. */
const kept = (page: Page) =>
  page.evaluate(async () => {
    // Opening a database that does not exist would create an empty one.
    if (!(await indexedDB.databases()).some(d => d.name === 'weightatlas')) return [];
    return new Promise<string[]>((ok, no) => {
      const r = indexedDB.open('weightatlas');
      r.onerror = () => no(r.error);
      r.onsuccess = () => {
        const all = r.result.transaction('scans').objectStore('scans').getAllKeys();
        all.onsuccess = () => ok(all.result as string[]);
        r.result.close();
      };
    });
  });

/** Stores empty results, each a little older than the one before. `size` is what they claim to take. */
const plant = (page: Page, names: string[], size: number) =>
  page.evaluate(
    ([names, size]) =>
      new Promise<void>((ok, no) => {
        const r = indexedDB.open('weightatlas');
        r.onerror = () => no(r.error);
        r.onsuccess = () => {
          const t = r.result.transaction('scans', 'readwrite');
          for (const [i, name] of names.entries()) t.objectStore('scans').put({ data: new Map(), at: 1000 - i, size }, name);
          t.oncomplete = () => ok();
          r.result.close();
        };
      }),
    [names, size] as const,
  );

/** Two models, so that opening the second one stores another result. */
const two = async (folder: string) => {
  await writeModel(join(folder, 'first'), 1);
  await writeModel(join(folder, 'second'), 2);
  return [folder];
};

/** An empty page with the same address as the app, so it shares the database. */
async function neighbour(page: Page, link: string): Promise<Page> {
  await page.context().route('**/neighbour', route => route.fulfill({ contentType: 'text/html', body: '<title>Neighbour</title>' }));
  const other = await page.context().newPage();
  await other.goto(new URL('/neighbour', link).href);
  return other;
}

test('the oldest results are removed when there are too many', async ({ page, serve }) => {
  await page.goto((await serve(two)).link);
  await model(page, 'first').click();
  await expect.poll(() => kept(page)).toHaveLength(1);
  const [first] = await kept(page);

  // 60 results that are older than the first one. The later the name, the older the result.
  const old = Array.from({ length: 60 }, (_, i) => `old${String(i).padStart(2, '0')}`);
  await plant(page, old, 0);
  await back(page);
  await model(page, 'second').click();
  await expect.poll(async () => (await kept(page)).filter(k => !old.includes(k))).toHaveLength(2);
  // 40 are kept: both scans and the 38 newest of the others.
  const all = await kept(page);
  expect(all).toContain(first);
  expect(all.filter(k => old.includes(k))).toEqual(old.slice(0, 38));
});

test('the oldest results are removed when they take too much space', async ({ page, serve }) => {
  await page.goto((await serve(two)).link);
  await model(page, 'first').click();
  await expect.poll(() => kept(page)).toHaveLength(1);
  // Together 1.2 GB, as much as the results of a few models with thousands of experts.
  await plant(page, ['old0', 'old1', 'old2'], 400e6);
  await back(page);
  await model(page, 'second').click();
  await expect.poll(async () => (await kept(page)).filter(k => !k.startsWith('old'))).toHaveLength(2);
  expect((await kept(page)).filter(k => k.startsWith('old'))).toEqual(['old0', 'old1']);
});

test('an older version of the app in another tab does not stop a scan', async ({ page, serve }) => {
  const s = await serve(only),
    tab = await neighbour(page, s.link);
  // It has the first version of the database open and ignores requests to close it.
  await tab.evaluate(
    () =>
      new Promise<void>((ok, no) => {
        const r = indexedDB.open('weightatlas', 1);
        r.onupgradeneeded = () => r.result.createObjectStore('scans');
        r.onerror = () => no(r.error);
        r.onsuccess = () => {
          Object.assign(window, { held: r.result });
          ok();
        };
      }),
  );
  await page.goto(s.link);
  await model(page, 'only').click();
  await expect(await rms(page)).toHaveText('1');
});

test('an open page does not block a later version of the app', async ({ page, serve }) => {
  const s = await serve(only);
  await page.goto(s.link);
  await model(page, 'only').click();
  await expect.poll(() => kept(page)).toHaveLength(1);
  const upgrade = await (await neighbour(page, s.link)).evaluate(
    () =>
      new Promise<string>(ok => {
        const r = indexedDB.open('weightatlas', 99);
        r.onblocked = () => ok('blocked');
        r.onsuccess = () => ok('upgraded');
      }),
  );
  expect(upgrade).toBe('upgraded');
});
