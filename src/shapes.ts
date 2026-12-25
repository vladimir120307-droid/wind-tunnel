// The shapes that come with the page. Each is a distance function (negative inside), meshed with surface nets.
import type { Mesh, Vec } from './mesh.ts';

type Field = (x: number, y: number, z: number) => number;
export interface Shape {
  name: string;
  /** Metres. The mesh comes out at real size. */
  low: Vec; high: Vec; cell: number;
  inside: Field;
  ground: boolean;
  /** Speed to quote the force at, km/h. */
  speed: number;
  /** What books give for it, with the source. */
  book?: { cd: number; from: string };
}

const clamp = (v: number, a: number, b: number): number => Math.min(b, Math.max(a, v));
/** Union with a soft seam of width k. */
const join = (a: number, b: number, k: number): number => {
  const h = Math.max(k - Math.abs(a - b), 0) / k;
  return Math.min(a, b) - (h * h * k) / 4;
};
const cut = (a: number, b: number, k: number): number => -join(-a, -b, k);
const capsule = (a: Vec, b: Vec, ra: number, rb = ra): Field => {
  const d: Vec = [b[0] - a[0], b[1] - a[1], b[2] - a[2]], l = d[0] ** 2 + d[1] ** 2 + d[2] ** 2;
  return (x, y, z) => {
    const t = clamp(((x - a[0]) * d[0] + (y - a[1]) * d[1] + (z - a[2]) * d[2]) / l, 0, 1);
    return Math.hypot(x - a[0] - d[0] * t, y - a[1] - d[1] * t, z - a[2] - d[2] * t) - (ra + (rb - ra) * t);
  };
};
/** Wheel across the wind. */
const wheel = (cx: number, cy: number, z0: number, z1: number, r: number): Field => (x, y, z) => {
  const a = Math.hypot(x - cx, y - cy) - r, b = Math.abs(z - (z0 + z1) / 2) - (z1 - z0) / 2;
  return Math.min(Math.max(a, b), 0) + Math.hypot(Math.max(a, 0), Math.max(b, 0));
};
const polygon = (points: [number, number][]) => (x: number, y: number): number => {
  let d = Infinity, inside = false;
  for (let i = 0, j = points.length - 1; i < points.length; j = i++) {
    const [ax, ay] = points[i]!, [bx, by] = points[j]!;
    const ex = bx - ax, ey = by - ay, wx = x - ax, wy = y - ay;
    const t = clamp((wx * ex + wy * ey) / (ex * ex + ey * ey), 0, 1);
    d = Math.min(d, Math.hypot(wx - ex * t, wy - ey * t));
    if (ay > y !== by > y && x < ((bx - ax) * (y - ay)) / (by - ay) + ax) inside = !inside;
  }
  return inside ? -d : d;
};

/** A body on wheels: side view, half width by height and length, four wheels. */
function vehicle(side: [number, number][], half: (x: number, y: number) => number, wheels: { x: [number, number]; r: number; track: number; w: number }): Field {
  const profile = polygon(side);
  return (x, y, z) => {
    const az = Math.abs(z);
    let d = cut(profile(x, y) - 0.05, az - half(x, y), 0.16);
    for (const wx of wheels.x) {
      d = cut(d, -wheel(wx, wheels.r, wheels.track - wheels.w - 0.03, 2, wheels.r + 0.05)(x, y, az), 0.03);
      d = Math.min(d, wheel(wx, wheels.r, wheels.track - wheels.w, wheels.track, wheels.r)(x, y, az));
    }
    return d;
  };
}

function cyclist(tucked: boolean): Field {
  // Side view in metres, front wheel on the left because the wind comes from there.
  const hip: Vec = [0.24, 0.96, 0.09], shoulder: Vec = tucked ? [-0.31, 1.13, 0.17] : [-0.13, 1.42, 0.2];
  const elbow: Vec = tucked ? [-0.36, 0.86, 0.1] : [-0.3, 1.17, 0.27], hand: Vec = tucked ? [-0.66, 0.93, 0.06] : [-0.48, 1.0, 0.24];
  const head: Vec = tucked ? [-0.52, 1.18, 0] : [-0.27, 1.66, 0];
  const both = (a: Vec, b: Vec, ra: number, rb?: number): Field => { const c = capsule(a, b, ra, rb); return (x, y, z) => c(x, y, Math.abs(z)); };
  const soft: Field[] = [
    capsule([hip[0], hip[1] + 0.03, 0], [shoulder[0] + 0.05, shoulder[1] - 0.04, 0], 0.14, 0.15),
    both([hip[0], hip[1], 0.07], shoulder, 0.11, 0.075),
    both(shoulder, elbow, 0.055, 0.042), both(elbow, hand, 0.042, 0.032),
    capsule([shoulder[0], shoulder[1], 0], head, 0.075, 0.07),
    capsule([head[0] - 0.02, head[1], 0], [head[0] + 0.07, head[1] + (tucked ? 0.03 : 0.02), 0], 0.115, 0.11),
  ];
  // One leg down, one leg up.
  const leg = (z: number, knee: [number, number], foot: [number, number]): Field[] => [
    capsule([hip[0], hip[1] - 0.02, z], [knee[0], knee[1], z], 0.09, 0.062), capsule([knee[0], knee[1], z], [foot[0], foot[1], z], 0.058, 0.042),
    capsule([foot[0], foot[1], z], [foot[0] - 0.17, foot[1] - 0.03, z], 0.042, 0.032),
  ];
  soft.push(...leg(0.115, [-0.03, 0.62], [0.12, 0.2]), ...leg(-0.115, [-0.17, 0.83], [-0.02, 0.46]));
  const bar: Vec = [-0.44, 0.93, 0], crank: Vec = [0.03, 0.29, 0], seat: Vec = [0.21, 0.85, 0];
  const hard: Field[] = [
    wheel(-0.56, 0.34, -0.016, 0.016, 0.34), wheel(0.45, 0.34, -0.016, 0.016, 0.34),
    capsule([-0.56, 0.34, 0], bar, 0.02), capsule([-0.46, 0.8, 0], crank, 0.024), capsule([-0.44, 0.86, 0], seat, 0.02),
    capsule(crank, seat, 0.02), capsule(crank, [0.45, 0.34, 0], 0.016), capsule(seat, [0.45, 0.34, 0], 0.014),
    capsule([bar[0], bar[1], -0.2], [bar[0], bar[1], 0.2], 0.018),
  ];
  return (x, y, z) => {
    let d = 9;
    for (const s of soft) d = join(d, s(x, y, z), 0.05);
    for (const h of hard) d = Math.min(d, h(x, y, z));
    return d;
  };
}

const hoerner = 'Hoerner, Fluid-Dynamic Drag, 1965';
export const SHAPES: Record<string, Shape> = {
  car: {
    name: 'Car', low: [-2.4, -0.05, -1.05], high: [2.4, 1.6, 1.05], cell: 0.03, ground: true, speed: 100,
    inside: vehicle(
      [[-2.06, 0.24], [-2.16, 0.42], [-2.12, 0.6], [-1.9, 0.73], [-1.0, 0.9], [-0.22, 1.37], [0.5, 1.41], [1.0, 1.31], [1.62, 1.03], [2.08, 1.0], [2.14, 0.7], [2.05, 0.36], [1.7, 0.2], [-1.8, 0.2]],
      (x, y) => (0.9 - 0.09 * (x / 2.2) ** 4) * (y < 0.8 ? 1 : 1 - 0.42 * (y - 0.8)) - 0.16 * Math.max(0, Math.abs(x) - 1.7),
      { x: [-1.32, 1.32], r: 0.32, track: 0.86, w: 0.2 },
    ),
  },
  van: {
    name: 'Van', low: [-2.9, -0.05, -1.15], high: [2.9, 2.5, 1.15], cell: 0.04, ground: true, speed: 100,
    inside: vehicle(
      [[-2.6, 0.28], [-2.68, 0.6], [-2.62, 0.95], [-2.1, 1.22], [-1.45, 2.1], [-1.2, 2.24], [2.55, 2.3], [2.62, 2.2], [2.62, 0.32], [2.5, 0.26]],
      (x, y) => 0.98 - 0.06 * Math.max(0, y - 1) - 0.2 * Math.max(0, -x - 2.1),
      { x: [-1.75, 1.7], r: 0.34, track: 0.95, w: 0.22 },
    ),
  },
  upright: { name: 'Cyclist, upright', low: [-1, -0.03, -0.4], high: [0.9, 1.85, 0.4], cell: 0.0125, ground: true, speed: 35, inside: cyclist(false) },
  tucked: { name: 'Cyclist, tucked', low: [-1, -0.03, -0.4], high: [0.9, 1.45, 0.4], cell: 0.0125, ground: true, speed: 35, inside: cyclist(true) },
  sphere: {
    name: 'Ball', low: [-0.13, -0.13, -0.13], high: [0.13, 0.13, 0.13], cell: 0.004, ground: false, speed: 100,
    inside: (x, y, z) => Math.hypot(x, y, z) - 0.11, book: { cd: 0.47, from: hoerner },
  },
  cube: {
    name: 'Cube', low: [-0.6, -0.6, -0.6], high: [0.6, 0.6, 0.6], cell: 0.025, ground: false, speed: 100,
    inside: (x, y, z) => Math.max(Math.abs(x), Math.abs(y), Math.abs(z)) - 0.5, book: { cd: 1.05, from: hoerner },
  },
  drop: {
    name: 'Drop', low: [-1.1, -0.4, -0.4], high: [1.5, 0.4, 0.4], cell: 0.02, ground: false, speed: 100,
    // Round nose, long tail, length four times the width.
    inside: (x, y, z) => { const t = clamp((x + 1) / 2.4, 0, 1), r = 0.3 * 2.6 * Math.sqrt(t) * (1 - t) ** 1.05 * 1.0; return (Math.hypot(y, z) - r) * 0.8 + Math.max(0, -1 - x, x - 1.4); },
    book: { cd: 0.05, from: hoerner },
  },
};

/** Surface nets: one point per cell that the surface crosses, one quad per grid edge that it cuts. */
export function meshOf(s: Shape): Mesh {
  const n = [0, 1, 2].map((a) => Math.ceil((s.high[a]! - s.low[a]!) / s.cell) + 1) as Vec;
  const at = (i: number, j: number, k: number): number => i + n[0] * (j + n[1] * k);
  const d = new Float32Array(n[0] * n[1] * n[2]);
  for (let k = 0; k < n[2]; k++) for (let j = 0; j < n[1]; j++) for (let i = 0; i < n[0]; i++) {
    d[at(i, j, k)] = s.inside(s.low[0] + i * s.cell, s.low[1] + j * s.cell, s.low[2] + k * s.cell);
  }
  const point = new Map<number, Vec>();
  const corners = [0, 1, 2, 3, 4, 5, 6, 7].map((c) => [c & 1, (c >> 1) & 1, c >> 2] as Vec);
  for (let k = 0; k < n[2] - 1; k++) for (let j = 0; j < n[1] - 1; j++) for (let i = 0; i < n[0] - 1; i++) {
    let inside = 0;
    for (const c of corners) if (d[at(i + c[0], j + c[1], k + c[2])]! < 0) inside++;
    if (inside === 0 || inside === 8) continue;
    let count = 0;
    const p: Vec = [0, 0, 0];
    for (let a = 0; a < 8; a++) for (const bit of [1, 2, 4]) {
      if (a & bit) continue;
      const ca = corners[a]!, cb = corners[a | bit]!;
      const da = d[at(i + ca[0], j + ca[1], k + ca[2])]!, db = d[at(i + cb[0], j + cb[1], k + cb[2])]!;
      if (da < 0 === db < 0) continue;
      const t = da / (da - db);
      for (let q = 0; q < 3; q++) p[q]! += ca[q]! + (cb[q]! - ca[q]!) * t;
      count++;
    }
    point.set(at(i, j, k), [i + p[0] / count, j + p[1] / count, k + p[2] / count].map((v, q) => s.low[q]! + v * s.cell) as Vec);
  }
  const out: number[] = [];
  const quad = (a: number, b: number, c: number, e: number, flip: boolean): void => {
    const q = [a, b, c, e].map((v) => point.get(v)!);
    if (flip) q.reverse();
    out.push(...q[0]!, ...q[1]!, ...q[2]!, ...q[0]!, ...q[2]!, ...q[3]!);
  };
  for (let k = 1; k < n[2] - 1; k++) for (let j = 1; j < n[1] - 1; j++) for (let i = 1; i < n[0] - 1; i++) {
    const here = d[at(i, j, k)]! < 0;
    if (here !== d[at(i + 1, j, k)]! < 0) quad(at(i, j - 1, k - 1), at(i, j, k - 1), at(i, j, k), at(i, j - 1, k), !here);
    if (here !== d[at(i, j + 1, k)]! < 0) quad(at(i - 1, j, k - 1), at(i - 1, j, k), at(i, j, k), at(i, j, k - 1), !here);
    if (here !== d[at(i, j, k + 1)]! < 0) quad(at(i - 1, j - 1, k), at(i, j - 1, k), at(i, j, k), at(i - 1, j, k), !here);
  }
  return new Float32Array(out);
}
