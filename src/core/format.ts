export function num(x: number, digits = 3): string {
  if (Number.isNaN(x)) return '–';
  if (!Number.isFinite(x)) return x > 0 ? '∞' : '−∞';
  if (x === 0) return '0';
  const a = Math.abs(x);
  const s = a >= 1e5 || a < 1e-3 ? x.toExponential(Math.max(0, digits - 1)) : String(Number(x.toPrecision(digits)));
  return s.replace('-', '−').replace('e+', 'e');
}

export function bytes(n: number): string {
  const u = ['B', 'KB', 'MB', 'GB', 'TB'];
  let i = 0;
  while (n >= 1000 && i < u.length - 1) {
    n /= 1000;
    i++;
  }
  return `${n >= 100 || i === 0 ? n.toFixed(0) : n.toFixed(n >= 10 ? 1 : 2)} ${u[i]}`;
}

export function count(n: number): string {
  if (n < 1e4) return n.toLocaleString('en-US');
  const [d, u] = n >= 1e12 ? [1e12, 'T'] : n >= 1e9 ? [1e9, 'B'] : n >= 1e6 ? [1e6, 'M'] : [1e3, 'K'];
  return `${Number((n / d).toPrecision(3))}${u}`;
}

/** Null means that the number is unknown. */
export const parameters = (n: number | null): string => (n === null ? 'Unknown number of parameters' : `${count(n)} parameters`);

export const pct = (x: number): string =>
  Number.isNaN(x)
    ? '–'
    : x === 0
      ? '0%'
      : x === 1
        ? '100%'
        : x < 1e-4
          ? '<0.01%'
          : x > 0.9999 && x < 1
            ? '>99.99%'
            : `${Number((x * 100).toPrecision(3))}%`;

export const db = (x: number): string => (Number.isNaN(x) ? '–' : x === Infinity ? 'exact' : `${x.toFixed(1)} dB`);
export const shape = (s: number[]): string => (s.length ? s.join(' × ') : 'scalar');
export const plural = (n: number, word: string): string => `${n.toLocaleString('en-US')} ${word}${n === 1 ? '' : 's'}`;

export const times = (r: number): string => `${Number(r.toPrecision(r < 10 ? 2 : 3))}×`;
/** Compares `x` with `y`: in percent within a factor of two, because a small difference is not "1×". */
export function moreOrLess(x: number, y: number): string {
  if (x === y) return 'the same';
  const r = x / y;
  if (r > 0.5 && r < 2) return `${pct(Math.abs(r - 1))} ${r > 1 ? 'more' : 'less'}`;
  return r > 1 ? `${times(r)} as much` : `${times(1 / r)} less`;
}
