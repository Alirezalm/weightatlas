/** What this machine has, how fast data moves in it, and what it is doing right now. */
import { bytes, plural } from '../core/format.ts';
import {
  benchProblems,
  machineAdvice,
  pcieRate,
  type Advice,
  type Gpu,
  type GpuBench,
  type GpuLive,
  type Live,
  type Measured,
} from '../core/hardware.ts';
import { app } from './app.ts';
import { css, isDark, ramp } from './color.ts';
import { canvasSize, h, icon, rows, svg, tooltip } from './dom.ts';
import { box, KEEP } from './machine.ts';
import { Plot } from './plot.ts';
import { Roofline } from './roofline.ts';

export const speed = (b: number): string => `${bytes(b)}/s`;
const link = (bits: number) => (bits >= 1e9 ? `${Number((bits / 1e9).toFixed(1))} Gbit/s` : `${Math.round(bits / 1e6)} Mbit/s`);
export const flops = (f: number) => `${(f / 1e12).toFixed(f < 1e14 ? 1 : 0)} TFLOPS`;
export const duration = (s: number): string =>
  s === 0
    ? '0'
    : s < 0.0009995
      ? `${Number((s * 1e6).toPrecision(2))} µs`
      : s < 0.9995
        ? `${(s * 1000).toFixed(s < 0.00995 ? 1 : 0)} ms`
        : s < 60
          ? `${s.toFixed(s < 9.95 ? 1 : 0)} s`
          : s < 5400
            ? `${(s / 60).toFixed(s < 600 ? 1 : 0)} min`
            : `${(s / 3600).toFixed(1)} h`;
export const advice = (list: Advice[]): HTMLElement =>
  h(
    'ul',
    { class: 'advice' },
    list.map(a =>
      h(
        'li',
        {},
        h('span', { class: `sev ${a.severity}` }, icon(a.severity)),
        h('div', {}, h('b', {}, a.title), h('p', { class: 'muted' }, a.why)),
      ),
    ),
  );
export const block = (title: string, note: string, ...kids: (Node | null)[]): HTMLElement =>
  h('section', { class: 'block' }, h('header', {}, h('h2', {}, title), note ? h('p', { class: 'muted' }, note) : null), ...kids);

const benchButton = () =>
  h(
    'button',
    { class: 'primary', disabled: box.benching, onclick: () => void box.measure() },
    box.benching ? 'Running benchmark…' : box.bench ? 'Rerun benchmark' : 'Run benchmark',
  );
/** Stands where a speed would be if this machine had been measured: says what is missing, and gets it. */
export function noSpeed(): HTMLElement {
  const gpu = box.machine?.gpus.length,
    text = box.error
      ? box.error
      : !box.machine
        ? 'Reading the hardware…'
        : !gpu
          ? 'No supported GPU was found, so there is no speed limit for this machine.'
          : box.bench
            ? `The benchmark could not measure ${gpu > 1 ? 'any GPU' : 'the GPU'}. ${benchProblems(box.machine, box.bench).join(' ')}`
            : gpu > 1
              ? 'Speed limits need the bandwidth and compute that these GPUs really reach. The benchmark measures them at full load, one after another.'
              : 'Speed limits need the bandwidth and compute that this GPU really reaches. The benchmark measures both at full load.';
  return h('div', { class: 'no-speed' }, h('p', {}, text), gpu && !box.error ? benchButton() : null);
}

export const gpuNames = (g: Gpu[]): string =>
  [...new Set(g.map(x => x.name))]
    .map(n => {
      const k = g.filter(x => x.name === n).length;
      return k > 1 ? `${k} × ${n}` : n;
    })
    .join(' + ');

interface Gauge {
  el: HTMLElement;
  update: () => void;
}
function gauge(label: string, get: (l: Live) => number | null, max: number | undefined, format: (v: number) => string, of = ''): Gauge {
  const now = h('b', { class: 'num' }),
    plot = new Plot({ height: 74, label, y: format, x: v => (v === 0 ? 'now' : `${Math.round(-v)} s ago`), max, domain: [-KEEP, 0] });
  return {
    el: h(
      'div',
      { class: 'gauge' },
      h(
        'div',
        { class: 'gauge-head' },
        h('span', { class: 'muted' }, label),
        h('span', {}, now, of ? h('span', { class: 'muted' }, ` of ${of}`) : null),
      ),
      plot.el,
    ),
    update: () => {
      const t = box.last?.t ?? 0,
        v = box.last && get(box.last);
      now.textContent = v === null ? '–' : format(v);
      plot.set([{ name: label, cls: 's1', area: true, points: box.live.map(l => [(l.t - t) / 1000, get(l) ?? NaN]) }]);
    },
  };
}

/** One row per core, one column per second. */
function coreMap(): Gauge {
  const c = h('canvas', { role: 'img', 'aria-label': 'Load of each CPU core over the last three minutes' }),
    host = h('div', { class: 'core-map' }, c),
    n = () => box.last?.cores.length ?? 1;
  const update = () => {
    const w = host.clientWidth;
    if (!w) return;
    const row = Math.max(2, Math.min(13, Math.floor(190 / n()))),
      g = canvasSize(c, w, row * n()),
      cw = w / KEEP;
    box.live.forEach((l, i) => {
      const x = (KEEP - box.live.length + i) * cw;
      l.cores.forEach((v, k) => {
        g.fillStyle = css(ramp('seq', v));
        g.fillRect(x, k * row, cw + 0.6, row - (row > 4 ? 1 : 0));
      });
    });
  };
  host.addEventListener('pointermove', e => {
    const b = c.getBoundingClientRect(),
      i = Math.floor(((e.clientX - b.left) / b.width) * KEEP) - (KEEP - box.live.length),
      k = Math.min(n() - 1, Math.floor(((e.clientY - b.top) / b.height) * n())),
      v = box.live[i]?.cores[k];
    tooltip(v === undefined ? null : e, `Core ${k}: ${Math.round((v ?? 0) * 100)}%`);
  });
  host.addEventListener('pointerleave', () => tooltip(null));
  new ResizeObserver(update).observe(host);
  return { el: host, update };
}

export class HardwareView {
  readonly el = h('div', { class: 'deck' });
  private gauges: Gauge[] = [];
  private key = '';
  private tips = h('div');
  private tipKey = '';
  private net = h('tbody');
  private roof = new Roofline();

  constructor() {
    box.onTick(() => {
      if (this.el.isConnected) this.tick();
    });
  }

  render(): void {
    void box.load();
    const m = box.machine;
    if (!m) {
      this.key = '';
      this.el.replaceChildren(h('p', { class: 'empty' }, box.error || 'Reading the hardware…'));
      return;
    }
    const key = JSON.stringify([m, box.bench, box.benching, box.error, app.model?.name, document.documentElement.dataset.theme]);
    if (key === this.key) return;
    this.key = key;
    this.gauges = [];
    this.tipKey = '';
    const add = (g: Gauge) => {
        this.gauges.push(g);
        return g.el;
      },
      c = m.cpu;
    this.el.replaceChildren(
      h(
        'div',
        { class: 'deck-inner' },
        h(
          'header',
          { class: 'deck-head' },
          h(
            'div',
            {},
            h('h1', {}, m.gpus.length ? gpuNames(m.gpus) : c.name),
            h(
              'p',
              { class: 'muted' },
              [
                m.gpus.length && m.gpus[0].name !== c.name ? c.name : '',
                `${bytes(m.memory.total)} ${m.memory.unified ? 'shared by CPU and GPU' : 'main memory'}`,
                m.os,
              ]
                .filter(Boolean)
                .join(' · '),
            ),
          ),
          benchButton(),
        ),
        box.error ? h('div', { class: 'error', role: 'alert' }, box.error) : null,
        this.tips,
        block(
          'Bandwidth hierarchy',
          `Each decode step reads the active weights from GPU memory, so its bandwidth bounds decode throughput. ${box.bench ? '' : 'Run the benchmark to measure the bandwidth and compute that this machine reaches.'}`,
          this.ladder(),
        ),
        this.benchmark(),
        this.roofline(),
        block(
          m.gpus.length > 1 ? 'GPUs' : 'GPU',
          'Utilization is the fraction of time any kernel was running. It does not measure compute efficiency.',
          m.gpus.length > 2
            ? this.gpuTable(m.gpus, add)
            : m.gpus.length
              ? h(
                  'div',
                  { class: 'gpus' },
                  m.gpus.map(g => this.gpu(g, add)),
                )
              : h('p', { class: 'muted' }, 'No supported GPU detected.'),
        ),
        block(
          'CPU',
          `${c.clusters.length ? c.clusters.map(x => `${x.count} ${x.name} cores`).join(', ') : `${plural(c.physical, 'core')}, ${plural(c.logical, 'thread')}`}. One row per ${c.logical > c.physical ? 'thread' : 'core'}; ${isDark() ? 'brighter' : 'darker'} means higher utilization, newest on the right.`,
          add(coreMap()),
          h(
            'div',
            { class: 'cols' },
            add(
              gauge(
                'Utilization',
                l => (l.cores.reduce((a, b) => a + b, 0) / l.cores.length) * 100,
                100,
                v => `${Math.round(v)}%`,
              ),
            ),
            add(gauge('Memory used', l => l.memUsed, m.memory.total, bytes, bytes(m.memory.total))),
            rows([
              ['Instruction sets', c.features.join(', ') || '–'],
              ...(c.governor ? [['Governor', c.governor] as [string, string]] : []),
              ...(c.limit ? [['Container limit', `${Number(c.limit.toFixed(1))} cores`] as [string, string]] : []),
              ...(m.memory.limit ? [['Container memory', bytes(m.memory.limit)] as [string, string]] : []),
              ...(m.shm !== undefined ? [['Shared memory (/dev/shm)', bytes(m.shm)] as [string, string]] : []),
              ...c.numa.map(n => [`NUMA node ${n.id}`, `${bytes(n.memory)}, CPUs ${n.cpus}`] as [string, string]),
            ]),
          ),
        ),
        m.topology
          ? block(
              'GPU interconnect topology',
              'As in nvidia-smi topo -m. NV#: NVLink with # links. PIX, PXB: PCIe switches. PHB, NODE, SYS: through the CPU host bridge, slower.',
              this.topology(m.topology),
            )
          : null,
        block(
          'Network',
          '',
          h(
            'div',
            { class: 'scroll' },
            h(
              'table',
              { class: 'plain' },
              h(
                'thead',
                {},
                h(
                  'tr',
                  {},
                  ['Interface', 'Type', 'Link rate', 'RX', 'TX'].map(x => h('th', {}, x)),
                ),
              ),
              this.net,
            ),
          ),
        ),
        block('Software', '', rows(m.software)),
        m.notes.length || box.bench?.notes.length
          ? h(
              'ul',
              { class: 'notes muted' },
              [...m.notes, ...(box.bench?.notes ?? [])].map(n => h('li', {}, n)),
            )
          : null,
      ),
    );
    this.tick();
  }

  private tick(): void {
    const m = box.machine;
    if (!m) return;
    for (const g of this.gauges) g.update();
    const list = machineAdvice(m, box.last, box.bench),
      k = JSON.stringify(list);
    if (k !== this.tipKey) {
      this.tipKey = k;
      this.tips.replaceChildren(...(list.length ? [advice(list)] : []));
    }
    const a = box.live.at(-2),
      b = box.last,
      rate = (name: string, way: 'rx' | 'tx') => {
        const x = a?.net[name],
          y = b?.net[name];
        return x && y && y[way] >= x[way] ? speed((y[way] - x[way]) / ((b!.t - a!.t) / 1000)) : '–';
      };
    const up = m.nics.filter(n => n.up),
      down = m.nics.filter(n => !n.up);
    this.net.replaceChildren(
      ...up.map(n =>
        h(
          'tr',
          {},
          h('td', {}, n.name),
          h('td', {}, n.kind),
          h('td', {}, n.speed ? link(n.speed) : 'not reported'),
          h('td', {}, n.rdma ? '–' : rate(n.name, 'rx')),
          h('td', {}, n.rdma ? '–' : rate(n.name, 'tx')),
        ),
      ),
      ...(down.length
        ? [h('tr', { class: 'muted' }, h('td', { colspan: 5 }, `Not connected: ${down.map(n => `${n.kind} (${n.name})`).join(', ')}`))]
        : []),
    );
  }

  /** The first GPU with a result stands for the others in the diagrams. The table shows all of them. */
  private first(): { gpu: Gpu; result: GpuBench } | null {
    const result = box.bench?.gpus.find(g => g.bandwidth),
      gpu = box.machine!.gpus.find(g => g.index === result?.index);
    return result && gpu ? { gpu, result } : null;
  }
  private get many(): boolean {
    return box.machine!.gpus.length > 1;
  }

  /** Shows how good the measurement is, because every limit depends on it. */
  private benchmark(): HTMLElement | null {
    const b = box.bench;
    if (!b || !this.first()) return null;
    const cell = (x: Measured | undefined, unit: (v: number) => string) =>
        h('td', {}, x ? h('b', {}, unit(x.best)) : 'not measured', x ? h('small', { class: 'muted' }, `median ${unit(x.median)}`) : null),
      before = ({ busy }: GpuBench) =>
        busy
          ? `${busy.util === null ? '' : `${Math.round(busy.util)}% busy, `}${busy.memUsed === null ? 'memory in use unknown' : `${bytes(busy.memUsed)} in use`}${busy.programs.length ? ` by ${busy.programs.join(', ')}` : ''}`
          : '–',
      runs = Math.max(...b.gpus.map(g => g.bandwidth?.runs ?? 0));
    return block(
      'GPU benchmark',
      `${new Date(b.at).toLocaleString()}, ${b.software}. The best of ${runs} runs is the limit, because other programs can only make a run slower. The closer the median is to it, the less the benchmark was disturbed.`,
      h(
        'div',
        { class: 'scroll' },
        h(
          'table',
          { class: 'plain bench', 'aria-label': 'GPU benchmark' },
          h(
            'thead',
            {},
            h(
              'tr',
              {},
              [...(this.many ? ['GPU'] : []), 'Memory bandwidth', 'Compute (FP16/BF16)', 'Before the benchmark'].map(x => h('th', {}, x)),
            ),
          ),
          h(
            'tbody',
            {},
            b.gpus.map(g =>
              h(
                'tr',
                {},
                this.many ? h('th', {}, String(g.index)) : null,
                g.problem
                  ? h('td', { colspan: 3 }, 'not measured')
                  : [cell(g.bandwidth, speed), cell(g.flops, flops), h('td', {}, before(g))],
              ),
            ),
          ),
        ),
      ),
    );
  }

  private roofline(): HTMLElement | null {
    const x = this.first(),
      bw = x?.result.bandwidth?.best,
      peak = x?.result.flops?.best;
    if (!bw || !peak) return null;
    this.roof.set({ bandwidth: bw, flops: peak, spec: x.gpu.spec, sweep: x.result.sweep });
    return block(
      'Measured roofline',
      `Matrix multiplication with a 512 MB FP16 weight matrix and batches of 1 to 1,024 vectors, the core operation of LLM inference. Left of the ridge at ${Math.round(peak / bw)} FLOP/byte a kernel is memory-bound, right of it compute-bound.${this.many ? ` This is GPU ${x.gpu.index}.` : ''}`,
      this.roof.el,
      this.roof.keys(),
    );
  }

  /** Measurement and reference of each path on one logarithmic axis. The reference is a spec sheet, or the rate of a link. */
  private ladder(): HTMLElement {
    const m = box.machine!,
      b = box.bench,
      first = this.first(),
      g = first?.gpu ?? m.gpus[0],
      peak = first?.result.flops?.best,
      list: { name: string; spec?: number; link?: number; got?: number }[] = [];
    if (g)
      list.push({
        name: this.many ? `Memory of GPU ${g.index}` : 'GPU memory',
        spec: g.spec?.bandwidth,
        got: first?.result.bandwidth?.best,
      });
    list.push({ name: m.memory.unified ? 'Unified memory (CPU)' : 'Host memory', got: b?.cpuBandwidth });
    if (g?.pcie) list.push({ name: `PCIe ${g.pcie.gen}.0 ×${g.pcie.width}`, link: pcieRate(g.pcie.gen, g.pcie.width) });
    list.push({ name: 'Model storage', got: b?.disk });
    for (const n of m.nics.filter(n => n.up && n.speed).slice(0, 6)) list.push({ name: `${n.kind} (${n.name})`, link: n.speed! / 8 });
    const lo = 6,
      hi = 13,
      X = (v: number) => `${Math.min(100, Math.max(0, ((Math.log10(v) - lo) / (hi - lo)) * 100))}%`,
      size = app.model?.bytes ?? 10e9;
    return h(
      'div',
      { class: 'ladder' },
      h(
        'div',
        { class: 'ladder-row head muted' },
        h('span', {}),
        h(
          'span',
          { class: 'axis' },
          [6, 7, 8, 9, 10, 11, 12, 13].map(e => h('i', { style: `left:${X(10 ** e)}` }, `${bytes(10 ** e).replace(/\.0+ /, ' ')}/s`)),
        ),
        h('span', { class: 'r' }, 'Reference'),
        h('span', { class: 'r' }, 'Measured'),
        h('span', { class: 'r' }, `Transfer time, ${app.model ? 'this model' : '10 GB'}`),
      ),
      ...list.map(x => {
        // A spec sheet is no reason to promise a time.
        const v = x.got ?? x.link,
          ref = x.spec ?? x.link;
        return h(
          'div',
          { class: 'ladder-row' },
          h('span', {}, x.name),
          h(
            'span',
            { class: 'track' },
            ref && x.got
              ? h('i', { class: 'gap', style: `left:${X(Math.min(ref, x.got))};right:calc(100% - ${X(Math.max(ref, x.got))})` })
              : null,
            ref ? h('i', { class: 'spec', style: `left:${X(ref)}` }) : null,
            x.got ? h('i', { class: 'got', style: `left:${X(x.got)}` }) : null,
          ),
          h('span', { class: 'r num' }, ref ? speed(ref) : '–'),
          h('span', { class: 'r num' }, x.got ? h('b', {}, speed(x.got)) : '–'),
          h('span', { class: 'r num' }, v ? duration(size / v) : '–'),
        );
      }),
      h(
        'div',
        { class: 'keys' },
        h('span', {}, h('i', { class: 'dot-key spec' }), 'spec sheet or link rate, for reference only'),
        h('span', {}, h('i', { class: 'dot-key got' }), 'measured'),
        peak || g?.spec?.flops
          ? h(
              'span',
              {},
              `GPU compute (FP16/BF16): ${[
                peak ? `${flops(peak)} measured` : '',
                g?.spec?.flops ? `${flops(g.spec.flops)} on the spec sheet` : '',
              ]
                .filter(Boolean)
                .join(', ')}`,
            )
          : null,
      ),
    );
  }

  private gpu(g: Gpu, add: (g: Gauge) => HTMLElement): HTMLElement {
    const at = (l: Live) => l.gpus.find(x => x.index === g.index),
      nv = g.vendor === 'nvidia',
      jetson = nv && box.machine!.memory.unified,
      whole = (u: string) => (v: number) => `${Math.round(v)}${u}`;
    const facts: [string, string][] = [];
    if (g.cores) facts.push(['Cores', String(g.cores)]);
    if (g.maxClock) facts.push(['Max. clock', `${g.maxClock} MHz`]);
    if (g.pcie) facts.push(['PCIe', `${g.pcie.gen}.0 ×${g.pcie.width}`]);
    facts.push(...(g.modes ?? []));
    return h(
      'div',
      { class: 'gpu' },
      this.many ? h('h3', {}, `GPU ${g.index}`) : null,
      h(
        'div',
        { class: 'cols' },
        add(gauge('Utilization', l => at(l)?.util ?? null, 100, whole('%'))),
        // A Jetson does not say what the GPU uses of the shared memory. The gauge of the CPU shows the use of all of it.
        jetson
          ? null
          : add(gauge('Memory used', l => at(l)?.memUsed ?? null, g.memory ?? undefined, bytes, g.memory ? bytes(g.memory) : '')),
        nv && !jetson ? add(gauge('Memory controller utilization', l => at(l)?.memUtil ?? null, 100, whole('%'))) : null,
        nv && g.powerLimit
          ? add(gauge('Power', l => at(l)?.power ?? null, g.powerLimit, whole(' W'), `${Math.round(g.powerLimit)} W`))
          : null,
        nv && g.maxClock ? add(gauge('SM clock (MHz)', l => at(l)?.clock ?? null, g.maxClock, whole(''))) : null,
        nv ? add(gauge('Temperature', l => at(l)?.temp ?? null, 100, whole(' °C'))) : null,
        facts.length ? rows(facts) : null,
      ),
    );
  }

  /** One line per GPU, so that eight of them can be compared at a glance. */
  private gpuTable(list: Gpu[], add: (g: Gauge) => HTMLElement): HTMLElement {
    const whole = (u: string) => (v: number) => `${Math.round(v)}${u}`,
      cols: [string, (l: GpuLive) => number | null, (g: Gpu) => number, (v: number) => string][] = [
        ['Utilization', l => l.util, () => 100, whole('%')],
        ['Memory controller', l => l.memUtil, () => 100, whole('%')],
        ['Memory used', l => l.memUsed, g => g.memory ?? 0, bytes],
        ['Power', l => l.power, g => g.powerLimit ?? 1000, whole(' W')],
        ['SM clock', l => l.clock, g => g.maxClock ?? 3000, whole(' MHz')],
        ['Temperature', l => l.temp, () => 100, whole(' °C')],
      ];
    const cell = (g: Gpu, [label, get, max, format]: (typeof cols)[number]): Gauge => {
      const now = h('b', {}),
        line = svg('path', { class: 'plot-line s1' }),
        fill = svg('path', { class: 'plot-area s1' }),
        W = 96,
        H = 24;
      return {
        el: h(
          'td',
          { title: `${label}, last three minutes. Full height is ${format(max(g))}.` },
          now,
          svg(
            'svg',
            { viewBox: `0 0 ${W} ${H}`, class: 'mini-line', 'aria-hidden': 'true' },
            svg('line', { x1: 0, x2: W, y1: H - 0.5, y2: H - 0.5, class: 'grid-line' }),
            fill,
            line,
          ),
        ),
        update: () => {
          const t = box.last?.t ?? 0,
            pts = box.live
              .flatMap(l => {
                const x = l.gpus.find(y => y.index === g.index),
                  v = x ? get(x) : null;
                return v === null ? [] : [[W + ((l.t - t) / 1000 / KEEP) * W, H - 1 - Math.min(1, v / max(g)) * (H - 3), v]];
              })
              .filter(p => p[0] >= 0);
          now.textContent = pts.length ? format(pts.at(-1)![2]) : '–';
          const d = pts.map((p, i) => `${i ? 'L' : 'M'}${p[0].toFixed(1)} ${p[1].toFixed(1)}`).join('');
          line.setAttribute('d', d);
          fill.setAttribute('d', pts.length ? `${d}L${W} ${H}L${pts[0][0].toFixed(1)} ${H}Z` : '');
        },
      };
    };
    const g = list.at(-1)!,
      facts: [string, string][] = [
        ['Memory per GPU', g.memory === null ? 'unknown' : bytes(g.memory)],
        ...(g.pcie ? [['PCIe', `${g.pcie.gen}.0 ×${g.pcie.width}`] as [string, string]] : []),
        ...(g.modes ?? []),
      ];
    return h(
      'div',
      {},
      h(
        'div',
        { class: 'scroll' },
        h(
          'table',
          { class: 'plain gpu-table' },
          h(
            'thead',
            {},
            h(
              'tr',
              {},
              h('th', {}, 'GPU'),
              cols.map(x => h('th', {}, x[0])),
            ),
          ),
          h(
            'tbody',
            {},
            list.map(x =>
              h(
                'tr',
                {},
                h('th', { title: x.name }, String(x.index)),
                cols.map(k => add(cell(x, k))),
              ),
            ),
          ),
        ),
      ),
      h(
        'div',
        { class: 'tags' },
        facts.map(([k, v]) => h('span', {}, h('span', { class: 'muted' }, `${k} `), v)),
      ),
    );
  }

  private topology(t: { labels: string[]; cells: string[][] }): HTMLElement {
    const kind = (x: string) => (x === 'X' ? 'self' : /^NV/.test(x) ? 'nv' : /^PI|^PX/.test(x) ? 'pix' : 'sys');
    return h(
      'div',
      { class: 'scroll' },
      h(
        'table',
        { class: 'topo' },
        h(
          'tr',
          {},
          h('th', {}),
          t.labels.map(l => h('th', {}, l)),
        ),
        t.cells.map((r, i) =>
          h(
            'tr',
            {},
            h('th', {}, t.labels[i]),
            r.map(x => h('td', { class: kind(x) }, x === 'X' ? '' : x)),
          ),
        ),
      ),
    );
  }
}
