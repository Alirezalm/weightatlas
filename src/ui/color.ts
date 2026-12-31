/** Colors for canvas and WebGL. The same tokens live in style.css for HTML and SVG. */
import type { Component } from '../core/structure.ts';
type RGB = [number, number, number];
const rgb = (hex: string): RGB => [1, 3, 5].map(i => parseInt(hex.slice(i, i + 2), 16)) as RGB;

/** Hypsometric tints, sea floor to snow line. Lightness rises evenly, so order survives any color vision. */
const TERRAIN = ['#0d1a2b', '#123a58', '#17606f', '#2f8577', '#6ea77b', '#b3c384', '#e8dba3', '#fdf7e6'];
const SEQ = { light: [...TERRAIN].reverse(), dark: TERRAIN };
const DIV = {
  light: ['#0f4d66', '#2f8fa8', '#a3d0d8', '#eeefee', '#f0b79c', '#d0603a', '#7c2a12'],
  dark: ['#a9e2ea', '#3c9fb5', '#1d5363', '#2c3336', '#7d3f29', '#dd7449', '#fbd0ba'],
};
const COMPONENT: Record<Component, { light: string; dark: string }> = {
  attention: { light: '#257de0', dark: '#338ced' },
  mlp: { light: '#f47230', dark: '#e76624' },
  embedding: { light: '#00b894', dark: '#00a888' },
  norm: { light: '#6a4ce2', dark: '#9887ef' },
  other: { light: '#f2a600', dark: '#d28e05' },
};
export const componentColor = (c: Component): string => COMPONENT[c][mode()];
export const DTYPES: { label: string; light: string; dark: string; test: (d: string) => boolean }[] = [
  { label: 'BF16', light: '#257de0', dark: '#338ced', test: d => d === 'BF16' },
  { label: 'F32 / F64', light: '#f47230', dark: '#e76624', test: d => d === 'F32' || d === 'F64' },
  { label: 'F16', light: '#00b894', dark: '#00a888', test: d => d === 'F16' },
  { label: 'Quantized', light: '#6a4ce2', dark: '#9887ef', test: d => d.startsWith('Q') || d === 'packed' },
  { label: 'F8', light: '#f2a600', dark: '#d28e05', test: d => d.startsWith('F8') },
  { label: 'Integer', light: '#ee7fac', dark: '#e24d8b', test: d => /^[IUB]/.test(d) },
  { label: 'Other', light: '#8a8a8a', dark: '#7c7c7c', test: () => true },
];

export const isDark = (): boolean => document.documentElement.dataset.theme === 'dark';
const mode = () => (isDark() ? 'dark' : 'light');

function lerp(stops: string[], t: number): RGB {
  const x = Math.min(1, Math.max(0, t)) * (stops.length - 1),
    i = Math.min(stops.length - 2, Math.floor(x));
  const a = rgb(stops[i]),
    b = rgb(stops[i + 1]);
  return a.map((v, k) => Math.round(v + (b[k] - v) * (x - i))) as RGB;
}

const luts = new Map<string, Uint8Array>();
/** 256 RGBA entries. */
export function lut(kind: 'seq' | 'div'): Uint8Array {
  const k = kind + mode();
  let l = luts.get(k);
  if (!l) {
    l = new Uint8Array(1024);
    for (let i = 0; i < 256; i++) l.set([...lerp((kind === 'seq' ? SEQ : DIV)[mode()], i / 255), 255], i * 4);
    luts.set(k, l);
  }
  return l;
}
export function ramp(kind: 'seq' | 'div', t: number): RGB {
  const l = lut(kind),
    i = Math.round(Math.min(1, Math.max(0, t)) * 255) * 4;
  return [l[i], l[i + 1], l[i + 2]];
}
export const css = (c: RGB): string => `rgb(${c[0]},${c[1]},${c[2]})`;
export const gradient = (kind: 'seq' | 'div'): string =>
  `linear-gradient(90deg, ${Array.from({ length: 9 }, (_, i) => css(ramp(kind, i / 8))).join(', ')})`;
export const dtypeColor = (d: string): RGB => rgb(DTYPES.find(x => x.test(d))![mode()]);
export const dtypeLabel = (d: string): string => DTYPES.find(x => x.test(d))!.label;
/** Black or white, whichever reads better on this fill. */
export const inkOn = ([r, g, b]: RGB): string => (0.299 * r + 0.587 * g + 0.114 * b > 140 ? '#0b0b0b' : '#ffffff');
export const token = (name: string): string => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

/** Archivo has a width axis; canvas text uses its condensed cut so more labels fit. */
export const FONT = '"Archivo Variable", system-ui, -apple-system, "Segoe UI", sans-serif';
export const face = (px: number, weight = 400, wide = false): string => `${wide ? '' : 'semi-condensed '}${weight} ${px}px ${FONT}`;
