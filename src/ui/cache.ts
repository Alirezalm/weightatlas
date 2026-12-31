/** Scan results kept in IndexedDB so a model opens instantly the second time. */
const DB = 'weightatlas',
  STORE = 'scans',
  VERSION = 2,
  KEEP = 40;
/** Results of files that cannot be recognised once the page is closed. */
const memory = new Map<string, unknown>(),
  KEEP_IN_MEMORY = 8;

function open(): Promise<IDBDatabase> {
  return new Promise((ok, no) => {
    const r = indexedDB.open(DB, VERSION);
    r.onupgradeneeded = () => {
      if (r.result.objectStoreNames.contains(STORE)) r.result.deleteObjectStore(STORE);
      r.result.createObjectStore(STORE).createIndex('at', 'at');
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
  if (memory.has(key)) return memory.get(key) as T;
  try {
    return (await wait((await open()).transaction(STORE).objectStore(STORE).get(key)))?.data;
  } catch {
    return undefined;
  }
}

export async function cachePut(key: string, data: unknown, lasting: boolean): Promise<void> {
  if (!lasting) {
    memory.set(key, data);
    if (memory.size > KEEP_IN_MEMORY) memory.delete(memory.keys().next().value!);
    return;
  }
  try {
    const store = (await open()).transaction(STORE, 'readwrite').objectStore(STORE);
    await wait(store.put({ data, at: Date.now() }, key));
    const oldestFirst = await wait(store.index('at').getAllKeys());
    for (const k of oldestFirst.slice(0, -KEEP)) await wait(store.delete(k));
  } catch {
    /* see above */
  }
}
