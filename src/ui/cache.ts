/** Scan results kept in IndexedDB so a model opens instantly the second time. */
const DB = 'weightatlas',
  STORE = 'scans',
  VERSION = 1,
  KEEP = 40;
/** Results of files that cannot be recognised once the page is closed. */
const memory = new Map<string, unknown>(),
  KEEP_IN_MEMORY = 8;

function open(): Promise<IDBDatabase> {
  return new Promise((ok, no) => {
    const r = indexedDB.open(DB, VERSION);
    r.onupgradeneeded = () => {
      if (r.result.objectStoreNames.contains(STORE)) r.result.deleteObjectStore(STORE);
      r.result.createObjectStore(STORE);
    };
    r.onsuccess = () => ok(r.result);
    r.onerror = () => no(r.error);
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
    const keys = await wait(store.getAllKeys());
    if (keys.length > KEEP) await wait(store.delete(keys.find(k => k !== key)!));
  } catch {
    /* see above */
  }
}
