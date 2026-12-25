import '@fontsource-variable/archivo/wdth.css';
import demo from '../docs/demo.webp';
import './style.css';
import { airFor, cells, WIND, type Grid } from './lattice.ts';
import { bounds, multiply, rotation, STILL, transform, Z_UP, type Mesh, type Turn } from './mesh.ts';
import { readModel } from './readers.ts';
import { meshOf, SHAPES } from './shapes.ts';
import { fits, openDevice, Tunnel } from './tunnel.ts';
import { Scene, type Camera, type Look } from './view.ts';
import { place } from './voxels.ts';

const $ = <T extends HTMLElement = HTMLElement>(id: string): T => document.getElementById(id) as T;
const DETAILS: Record<string, Grid> = {
  Quick: { nx: 128, ny: 56, nz: 64 }, Normal: { nx: 256, ny: 104, nz: 120 }, Fine: { nx: 384, ny: 152, nz: 176 },
};
const AIR = { density: 1.225, viscosity: 1.5e-5 };

interface Subject { key: string; name: string; raw: Mesh; turn: Turn; /** Real metres for one unit of the model. */ unit: number; ground: boolean; speed: number }
const look: Look = { smoke: 'lines', pressure: true, slice: false, ground: true };
const camera: Camera = { yaw: -0.6, pitch: 0.2, distance: 1, target: [0, 0, 0] };
const tried = new Map<string, { name: string; cd: number }>();
let subject: Subject;
let yaw = 0;
let detail = 'Quick';
let run: { tunnel: Tunnel; metre: number; from: number; samples: { step: number; drag: number; lift: number }[] } | null = null;
let device: GPUDevice;
let scene: Scene;
let job = 0;

const say = (text: string): void => { $('message').textContent = text; $('message').hidden = !text; };
const short = (v: number, digits = 3): string => (Number.isFinite(v) ? Number(v.toPrecision(digits)).toLocaleString('en', { maximumFractionDigits: 6 }) : '...');
const speed = (): number => Number($<HTMLInputElement>('speed').value) / 3.6;
const reynolds = (metres2: number): number => (speed() * Math.sqrt(metres2)) / AIR.viscosity;

async function build(rough = false): Promise<void> {
  const mine = ++job;
  say('');
  $('state').textContent = 'Setting up';
  // Let the page show what was clicked before the work starts.
  await new Promise((r) => setTimeout(r, 20));
  if (mine !== job) return;
  try {
    const grid = DETAILS[detail]!;
    const turned = transform(subject.raw, multiply(rotation(1, yaw), subject.turn));
    const body = place(turned, grid, subject.ground);
    if (!body.links.count) throw new Error('This model is too thin for the grid. Turn it or pick more detail.');
    const metre = subject.unit / body.scale;
    let area = 0;
    { const seen = new Set<number>(); body.solid.forEach((s, n) => { if (s) seen.add(Math.floor(n / grid.nx)); }); area = seen.size; }
    const flow = airFor(reynolds(area * metre * metre));
    if (rough) flow.smagorinsky = 0.22;
    const tunnel = await Tunnel.create(device, grid, flow, body.solid, body.links);
    if (mine !== job) { tunnel.destroy(); return; }
    run?.tunnel.destroy();
    run = { tunnel, metre, from: (1.4 * grid.nx) / WIND, samples: [] };
    const { min, max } = bounds(body.mesh);
    const size = Math.max(max[0] - min[0], (max[1] - min[1]) * 1.9, (max[2] - min[2]) * 1.4);
    camera.target = [(min[0] + max[0]) / 2 + size * 0.26, (min[1] + max[1]) / 2, (min[2] + max[2]) / 2];
    camera.distance = size * 3.7;
    look.ground = subject.ground;
    scene.show(tunnel, body.mesh);
    const long = $<HTMLInputElement>('long');
    long.value = String(Number((body.size[0] * subject.unit).toPrecision(3)));
    long.dataset.size = String(body.size[0]);
    $('what').textContent = `${subject.name} in ${$<HTMLInputElement>('speed').value} km/h of wind`;
  } catch (e) {
    say((e as Error).message);
    $('state').textContent = '';
  }
}

function choose(key: string): void {
  const s = SHAPES[key]!;
  subject = { key, name: s.name, raw: meshOf(s), turn: STILL, unit: 1, ground: s.ground, speed: s.speed };
  begin();
}

async function open(file: File): Promise<void> {
  try {
    const raw = readModel(file.name, new Uint8Array(await file.arrayBuffer()));
    // CAD draws in millimetres with z up. The long side goes along the wind.
    const { min, max } = bounds(raw);
    const turn = max[1] - min[1] > max[0] - min[0] ? multiply(rotation(1, 90), Z_UP) : Z_UP;
    subject = { key: file.name, name: file.name.replace(/\.\w+$/, ''), raw, turn, unit: 0.001, ground: false, speed: 100 };
    begin();
  } catch (e) { say(`${file.name}: ${(e as Error).message}`); }
}

function begin(): void {
  yaw = 0;
  $<HTMLInputElement>('yaw').value = '0';
  $<HTMLInputElement>('speed').value = String(subject.speed);
  $<HTMLInputElement>('ground').checked = subject.ground;
  labels();
  for (const b of $('shapes').children) b.setAttribute('aria-pressed', String((b as HTMLElement).dataset.key === subject.key));
  document.querySelector('.drop strong')!.textContent = subject.key in SHAPES ? 'Your own model' : subject.key;
  void build();
}

function labels(): void {
  $('yaw-out').textContent = `${yaw}°`;
  $('speed-out').textContent = `${$<HTMLInputElement>('speed').value} km/h`;
}

function results(): void {
  if (!run) return;
  const { tunnel, metre, samples, from } = run;
  const settled = samples.filter((s) => s.step > from);
  const pass = tunnel.grid.nx / WIND;
  const last = settled.length ? settled : samples.slice(-12);
  const mean = (k: 'drag' | 'lift'): number => last.reduce((a, s) => a + s[k], 0) / last.length;
  const area = tunnel.area * metre * metre, push = 0.5 * AIR.density * speed() ** 2 * area;
  const cd = tunnel.coefficient(mean('drag')), cl = tunnel.coefficient(mean('lift'));
  const force = cd * push;
  $('newton').textContent = last.length ? short(force, force < 10 ? 2 : 3) : '...';
  const watt = force * speed();
  $('power').textContent = last.length ? `It takes ${watt >= 1000 ? `${short(watt / 1000, 2)} kW` : `${short(watt, 2)} W`} to keep that up.` : '';
  $('cd').textContent = last.length ? cd.toFixed(2) : '...';
  $('area').textContent = area < 0.01 ? `${short(area * 1e4)} cm²` : `${short(area)} m²`;
  $('lift-name').textContent = cl < 0 ? 'Pushed down by' : 'Lifted by';
  $('lift').textContent = last.length ? `${short(Math.abs(cl * push), 2)} N` : '...';
  $('state').textContent = settled.length
    ? `Averaged over ${((tunnel.steps - from) / pass).toFixed(1)} fills of the tunnel`
    : `The air is settling, ${Math.round((100 * tunnel.steps) / from)} %`;
  if (tunnel.steps > from + pass * 0.5) {
    const key = `${subject.key} ${yaw} ${JSON.stringify(subject.turn)} ${subject.ground} ${tunnel.flow.slip}`;
    const extra = [yaw ? `${yaw}°` : '', subject.key in SHAPES && SHAPES[subject.key]!.ground && !subject.ground ? 'in the air' : '', subject.key === 'sphere' ? (tunnel.flow.slip ? 'fast' : 'slow') : ''].filter(Boolean).join(', ');
    tried.set(key, { name: subject.name + (extra ? `, ${extra}` : ''), cd });
    bars(key);
  }
  trace(samples, from, cd);
}

function bars(now: string): void {
  const list = [...tried].sort((a, b) => a[1].cd - b[1].cd);
  const most = Math.max(...list.map(([, t]) => t.cd), 0.01);
  $('tried').hidden = list.length < 2;
  $('bars').replaceChildren(...list.map(([key, t]) => {
    const li = document.createElement('li'), name = document.createElement('span'), value = document.createElement('span'), bar = document.createElement('i');
    name.textContent = t.name; value.textContent = t.cd.toFixed(2); bar.style.width = `${Math.max(1, (100 * t.cd) / most)}%`;
    if (key === now) li.setAttribute('aria-current', 'true');
    li.append(name, value, bar);
    return li;
  }));
}

/** Drag over time, so you can see whether it has settled. */
function trace(samples: { step: number; drag: number }[], from: number, cd: number): void {
  const c = $<HTMLCanvasElement>('trace'), x = c.getContext('2d')!, w = (c.width = c.clientWidth * devicePixelRatio), h = (c.height = 44 * devicePixelRatio);
  if (samples.length < 3 || !run) return;
  const end = Math.max(samples.at(-1)!.step, from * 1.5), top = Math.max(cd * 1.7, 0.05);
  const px = (s: number): number => (s / end) * w, py = (v: number): number => h - 2 - (Math.min(Math.max(v / top, 0), 1)) * (h - 4);
  x.fillStyle = '#ffffff0d';
  x.fillRect(0, 0, px(from), h);
  x.strokeStyle = '#ff6a2b';
  x.lineWidth = 1.5 * devicePixelRatio;
  x.beginPath();
  for (const s of samples) x.lineTo(px(s.step), py(run.tunnel.coefficient(s.drag)));
  x.stroke();
}

function controls(): void {
  for (const [key, s] of Object.entries(SHAPES)) {
    const b = document.createElement('button');
    b.type = 'button'; b.textContent = s.name; b.dataset.key = key;
    b.onclick = () => choose(key);
    $('shapes').append(b);
  }
  for (const key of Object.keys(DETAILS)) {
    if (!fits(device, DETAILS[key]!)) continue;
    const b = document.createElement('button');
    b.type = 'button'; b.textContent = key;
    b.title = `${(cells(DETAILS[key]!) / 1e6).toFixed(1)} million cells`;
    b.onclick = () => { detail = key; pressed(); void build(); };
    $('detail').append(b);
  }
  $('turns').addEventListener('click', (e) => {
    const { axis, by } = (e.target as HTMLElement).dataset;
    if (axis) { subject.turn = multiply(rotation(Number(axis) as 0 | 1 | 2, Number(by)), subject.turn); void build(); }
  });
  $<HTMLInputElement>('ground').onchange = (e) => { subject.ground = (e.target as HTMLInputElement).checked; void build(); };
  $<HTMLInputElement>('yaw').oninput = (e) => { yaw = Number((e.target as HTMLInputElement).value); labels(); };
  $<HTMLInputElement>('yaw').onchange = () => void build();
  $<HTMLInputElement>('speed').oninput = () => { labels(); results(); $('what').textContent = `${subject.name} in ${$<HTMLInputElement>('speed').value} km/h of wind`; };
  $<HTMLInputElement>('speed').onchange = () => settle();
  $<HTMLInputElement>('long').onchange = (e) => {
    const input = e.target as HTMLInputElement, long = Number(input.value), size = Number(input.dataset.size);
    if (!(long > 0) || !run) return;
    run.metre *= long / size / subject.unit;
    subject.unit = long / size;
    settle();
    results();
  };
  $('controls').addEventListener('change', () => {
    look.smoke = document.querySelector<HTMLInputElement>('input[name=smoke]:checked')!.value as Look['smoke'];
    look.pressure = $<HTMLInputElement>('pressure').checked;
    look.slice = $<HTMLInputElement>('slice').checked;
    if (run) scene.clearSmokeIfChanged(look.smoke);
  });
  $<HTMLInputElement>('file').onchange = (e) => { const f = (e.target as HTMLInputElement).files?.[0]; if (f) void open(f); (e.target as HTMLInputElement).value = ''; };
  addEventListener('dragover', (e) => { e.preventDefault(); document.body.classList.add('dragging'); });
  addEventListener('dragleave', () => document.body.classList.remove('dragging'));
  addEventListener('drop', (e) => { e.preventDefault(); document.body.classList.remove('dragging'); const f = e.dataTransfer?.files[0]; if (f) void open(f); });
}
const pressed = (): void => { for (const b of $('detail').children) b.setAttribute('aria-pressed', String(b.textContent === detail)); };

/** A new speed or size can change how the air holds on to the surface. Then the average starts again. */
function settle(): void {
  if (!run) return;
  const slip = airFor(reynolds(run.tunnel.area * run.metre ** 2)).slip;
  if (slip === run.tunnel.flow.slip) return;
  run.tunnel.setSlip(slip);
  run.from = run.tunnel.steps + (1.4 * run.tunnel.grid.nx) / WIND;
}

let touched = matchMedia('(prefers-reduced-motion: reduce)').matches;
function handling(canvas: HTMLCanvasElement): void {
  const fingers = new Map<number, [number, number]>();
  const zoom = (k: number): void => { touched = true; const g = run?.tunnel.grid; camera.distance = Math.min(Math.max(camera.distance * k, 12), g ? g.nx * 3 : 900); };
  const turn = (x: number, y: number): void => { touched = true; camera.yaw -= x; camera.pitch = Math.min(1.5, Math.max(look.ground ? 0.03 : -1.5, camera.pitch + y)); };
  canvas.onpointerdown = (e) => { canvas.setPointerCapture(e.pointerId); fingers.set(e.pointerId, [e.clientX, e.clientY]); };
  canvas.onpointerup = canvas.onpointercancel = (e) => { fingers.delete(e.pointerId); };
  canvas.onpointermove = (e) => {
    const was = fingers.get(e.pointerId);
    if (!was) return;
    if (fingers.size === 1) turn((e.clientX - was[0]) * 0.007, (e.clientY - was[1]) * 0.007);
    else {
      const other = [...fingers].find(([id]) => id !== e.pointerId)![1];
      zoom(Math.hypot(was[0] - other[0], was[1] - other[1]) / Math.max(20, Math.hypot(e.clientX - other[0], e.clientY - other[1])));
    }
    fingers.set(e.pointerId, [e.clientX, e.clientY]);
  };
  canvas.addEventListener('wheel', (e) => { e.preventDefault(); zoom(Math.exp(e.deltaY * 0.001)); }, { passive: false });
  canvas.onkeydown = (e) => {
    const k = { ArrowLeft: () => turn(0.1, 0), ArrowRight: () => turn(-0.1, 0), ArrowUp: () => turn(0, 0.08), ArrowDown: () => turn(0, -0.08), '+': () => zoom(0.9), '=': () => zoom(0.9), '-': () => zoom(1.1) }[e.key];
    if (k) { e.preventDefault(); k(); }
  };
}

let waiting = 0, steps = 4, painted = 0;
function frame(now: number): void {
  requestAnimationFrame(frame);
  // Never queue more than two frames, or the page stops answering on slow cards.
  if (!run || waiting >= 2) return;
  const { tunnel, samples } = run, mine = run;
  const encoder = device.createCommandEncoder();
  tunnel.run(encoder, Math.round(steps));
  const read = tunnel.measure(encoder);
  const canvas = $<HTMLCanvasElement>('view'), ratio = Math.min(devicePixelRatio, 2);
  const w = Math.max(1, Math.round(canvas.clientWidth * ratio)), h = Math.max(1, Math.round(canvas.clientHeight * ratio));
  if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
  const sway = touched ? 0 : 0.22 * Math.sin(now / 7000);
  scene.draw(encoder, { ...camera, yaw: camera.yaw + sway }, look, Math.max(steps, 12) * WIND);
  device.queue.submit([encoder.finish()]);
  waiting++;
  const sent = performance.now();
  void device.queue.onSubmittedWorkDone().then(() => {
    waiting--;
    // As many steps as fit into a frame, with some time left for everything else.
    const ms = performance.now() - sent;
    steps = Math.min(48, Math.max(1, steps * Math.min(1.08, Math.max(0.7, 13 / ms))));
  });
  void read?.().then((f) => {
    if (mine !== run) return;
    const cd = tunnel.coefficient(f.drag);
    if (f.step > 60 && (!Number.isFinite(cd) || Math.abs(cd) > 25 || f.drag === 0)) {
      // The air blew up. Once more with stronger brakes on the small eddies.
      run = null;
      if (tunnel.flow.smagorinsky < 0.2) void build(true); else say('The air got out of hand around this shape. Try more detail or another position.');
      return;
    }
    samples.push(f);
    if (samples.length > 4000) samples.splice(0, 1000);
  }).catch(() => undefined);
  if (now - painted > 250) { painted = now; results(); }
}

/** Runs the small tunnel for a moment and picks the detail this card can move at a good pace. */
async function pace(): Promise<void> {
  const g = DETAILS.Quick!, body = place(meshOf({ ...SHAPES.cube!, cell: 0.1 }), g, false);
  const t = await Tunnel.create(device, g, airFor(0), body.solid, body.links);
  const go = async (n: number): Promise<number> => {
    const e = device.createCommandEncoder(), from = performance.now();
    t.run(e, n);
    device.queue.submit([e.finish()]);
    await device.queue.onSubmittedWorkDone();
    return performance.now() - from;
  };
  await go(4);
  const perSecond = (cells(g) * 60) / ((await go(60)) / 1000);
  t.destroy();
  const wanted = new URLSearchParams(location.search).get('detail');
  detail = wanted && DETAILS[wanted] ? wanted : perSecond / cells(DETAILS.Normal!) > 200 && fits(device, DETAILS.Normal!) ? 'Normal' : 'Quick';
}

async function start(): Promise<void> {
  if (!navigator.gpu) throw new Error('This page needs WebGPU: a current Chrome, Edge or Safari, or Firefox on Windows and Mac.');
  device = await openDevice(navigator.gpu);
  void device.lost.then((l) => { if (l.reason !== 'destroyed') { run = null; say('The graphics card stopped answering. Reload the page and pick less detail.'); } });
  scene = new Scene(device, $<HTMLCanvasElement>('view'), navigator.gpu.getPreferredCanvasFormat());
  await pace();
  controls();
  pressed();
  handling($<HTMLCanvasElement>('view'));
  const asked = new URLSearchParams(location.search).get('body');
  choose(asked && asked in SHAPES ? asked : 'car');
  requestAnimationFrame(frame);
}
start().catch((e: Error) => {
  say(e.message);
  const picture = new Image();
  picture.src = demo; picture.alt = 'What it looks like when it runs';
  $('message').append(picture);
});
// For tests and for whoever likes the console.
Object.assign(window, { tunnel: () => run, camera, look, ready: () => run !== null && run.tunnel.steps > run.from });
