/** Scan results kept in IndexedDB so a model opens instantly the second time. */
const DB = 'weightatlas',
  STORE = 'scans',
  VERSION = 3,
  KEEP = 40;
/** Results of files that cannot be recognised once the page is closed. */
const memory = new Map<string, { data: unknown; size: number }>(),
  KEEP_IN_MEMORY = 8;
/** Bytes, for the database and for the memory. A matrix takes 26 KB, so the experts of one model can take several hundred MB. */
const LIMIT = 1e9;

/** Nearly all of a result is histograms and thumbnails, so the rest is only counted roughly. */
function sizeOf(x: unknown): number {
  if (ArrayBuffer.isView(x)) return x.byteLength;
  if (typeof x === 'string') return x.length;
  if (typeof x !== 'object' || !x) return 8;
  let sum = 0;
  for (const [k, v] of x instanceof Map ? x : Object.entries(x)) sum += sizeOf(k) + sizeOf(v);
  return sum;
}

/** To be asked about every result, from the newest to the oldest: can it stay? */
function room(most: number): (size: number) => boolean {
  let n = 0,
    total = 0;
  return size => ++n <= most && (total += size) <= LIMIT;
}

function open(): Promise<IDBDatabase> {
  return new Promise((ok, no) => {
    const r = indexedDB.open(DB, VERSION);
    r.onupgradeneeded = () => {
      if (r.result.objectStoreNames.contains(STORE)) r.result.deleteObjectStore(STORE);
      // With the size in the index, the results themselves do not have to be read to add them up.
      r.result.createObjectStore(STORE).createIndex('at', ['at', 'size']);
    };
    r.onsuccess = () => {
      // A later version of the app in another tab cannot open the database until this connection is closed.
      r.result.onversionchange = () => r.result.close();
      ok(r.result);
    };
    r.onerror = () => no(r.error);
    // The same the other way round: do not wait until the user closes a tab with an older version.
    r.onblocked = () => no(new Error('The database is open in another tab.'));
  });
}
const wait = <T>(r: IDBRequest<T>) =>
  new Promise<T>((ok, no) => {
    r.onsuccess = () => ok(r.result);
    r.onerror = () => no(r.error);
  });

/** The cache is only a speed-up: any failure (private mode, full disk) reads as a miss. */
export async function cacheGet<T>(key: string): Promise<T | undefined> {
  if (memory.has(key)) return memory.get(key)!.data as T;
  try {
    return (await wait((await open()).transaction(STORE).objectStore(STORE).get(key)))?.data;
  } catch {
    return undefined;
  }
}

export async function cachePut(key: string, data: unknown, lasting: boolean): Promise<void> {
  const size = sizeOf(data);
  // It would push out all others and then itself.
  if (size > LIMIT) return;
  if (!lasting) {
    memory.set(key, { data, size });
    const fits = room(KEEP_IN_MEMORY);
    for (const [k, v] of [...memory].reverse()) if (!fits(v.size)) memory.delete(k);
    return;
  }
  try {
    const store = (await open()).transaction(STORE, 'readwrite').objectStore(STORE);
    await wait(store.put({ data, at: Date.now(), size }, key));
    const newestFirst = store.index('at').openKeyCursor(null, 'prev'),
      fits = room(KEEP);
    newestFirst.onsuccess = () => {
      const c = newestFirst.result;
      if (!c) return;
      if (!fits((c.key as [at: number, size: number])[1])) store.delete(c.primaryKey);
      c.continue();
    };
  } catch {
    /* see above */
  }
}
