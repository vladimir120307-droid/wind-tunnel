// The same physics as the shader, written the way textbooks do it: two copies of everything, one loop per direction.
// Slow, but there is nothing clever in it that could be wrong.
import { cells, DIRS, index, opposite, Q, SPONGE, STICKS, WEIGHTS, type Flow, type Grid, type Links } from '../src/lattice.ts';

export const equilibrium = (rho: number, u: number[], i: number): number => {
  const cu = DIRS[i]![0] * u[0]! + DIRS[i]![1] * u[1]! + DIRS[i]![2] * u[2]!, uu = u[0]! ** 2 + u[1]! ** 2 + u[2]! ** 2;
  return WEIGHTS[i]! * rho * (1 + 3 * cu + 4.5 * cu * cu - 1.5 * uu);
};

const MOMENTS = [
  [0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [2, 0, 0], [0, 2, 0], [0, 0, 2], [1, 1, 0], [1, 0, 1], [0, 1, 1],
  [2, 1, 0], [2, 0, 1], [1, 2, 0], [0, 2, 1], [1, 0, 2], [0, 1, 2], [2, 2, 0], [2, 0, 2], [0, 2, 2],
];
const power = (d: readonly number[], u: number[], e: readonly number[]): number => (d[0]! - u[0]!) ** e[0]! * (d[1]! - u[1]!) ** e[1]! * (d[2]! - u[2]!) ** e[2]!;

function solve(a: number[][], b: number[]): number[] {
  const n = b.length;
  for (let c = 0; c < n; c++) {
    let best = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(a[r]![c]!) > Math.abs(a[best]![c]!)) best = r;
    [a[c], a[best]] = [a[best]!, a[c]!]; [b[c], b[best]] = [b[best]!, b[c]!];
    for (let r = 0; r < n; r++) {
      const k = r === c ? 0 : a[r]![c]! / a[c]![c]!;
      if (k === 0) continue;
      for (let i = c; i < n; i++) a[r]![i]! -= k * a[c]![i]!;
      b[r]! -= k * b[c]!;
    }
  }
  return b.map((v, i) => v / a[i]![i]!);
}

export function simulate(g: Grid, flow: Flow, solid: Uint8Array, links: Links, steps: number): { field: Float64Array; force: number[] } {
  const N = cells(g);
  const wind = [flow.speed, 0, 0];
  let out = new Float64Array(N * Q), next = new Float64Array(N * Q);
  for (let n = 0; n < N; n++) for (let i = 0; i < Q; i++) out[n * Q + i] = equilibrium(1, wind, i);
  const field = new Float64Array(N * 4);
  const wrap = (v: number, n: number): number => (v + n) % n;
  const from = Math.round(g.nx * (1 - SPONGE)), length = Math.round(g.nx * SPONGE);
  /** What comes back to cell n from a wall in direction i. */
  const real = new Float32Array(links.data.buffer);
  const walls = new Map(Array.from({ length: links.count }, (_, k) => [links.data[6 * k]! * Q + (links.data[6 * k + 1]! % STICKS), 6 * k]));
  const bounce = (n: number, x: number, y: number, z: number, i: number): number => {
    const [cx, cy, cz] = DIRS[i]!, k = walls.get(n * Q + i)!, q = Math.abs(real[k + 2]!), normal = real.subarray(k + 3, k + 6), behind = index(g, x - cx, y - cy, z - cz);
    let f = out[n * Q + i]!;
    if (q >= 0.5) f = f / (2 * q) + ((2 * q - 1) / (2 * q)) * out[n * Q + opposite(i)]!;
    else if (!solid[behind]) f = 2 * q * f + (1 - 2 * q) * out[behind * Q + i]!;
    if (links.data[k + 1]! >= STICKS) return f;
    const own = DIRS.map((_, e) => out[n * Q + e]!), rho = own.reduce((a, b) => a + b, 0);
    const u = [0, 1, 2].map((a) => own.reduce((s, v, e) => s + v * DIRS[e]![a]!, 0) / rho);
    const into = u[0]! * normal[0]! + u[1]! * normal[1]! + u[2]! * normal[2]!;
    const moving = u.map((v, a) => flow.slip * (v - into * normal[a]!));
    return f - (6 * WEIGHTS[i]! * rho * (cx * moving[0]! + cy * moving[1]! + cz * moving[2]!)) / Math.max(1, 2 * q);
  };
  for (let t = 0; t < steps; t++) {
    for (let z = 0; z < g.nz; z++) for (let y = 0; y < g.ny; y++) for (let x = 0; x < g.nx; x++) {
      const n = index(g, x, y, z);
      if (solid[n]) continue;
      const f = DIRS.map(([cx, cy, cz], i) => {
        const from = index(g, wrap(x - cx, g.nx), wrap(y - cy, g.ny), wrap(z - cz, g.nz));
        return solid[from] && t > 0 ? bounce(n, x, y, z, opposite(i)) : out[from * Q + i]!;
      });
      const edge = x === 0 || y === 0 || z === 0 || x === g.nx - 1 || y === g.ny - 1 || z === g.nz - 1;
      if (edge) { for (let i = 0; i < Q; i++) next[n * Q + i] = equilibrium(1, wind, i); field.set([...wind, 0], n * 4); continue; }
      const rho = f.reduce((a, b) => a + b, 0);
      const u = [0, 1, 2].map((a) => f.reduce((s, v, i) => s + v * DIRS[i]![a]!, 0) / rho);
      // What the moments of this cell are, seen from the moving air.
      const moment = (e: readonly number[]): number => f.reduce((s, v, i) => s + v * power(DIRS[i]!, u, e), 0);
      const q = [0, 1, 2].map((a) => [0, 1, 2].map((b) => moment([0, 1, 2].map((c) => +(c === a) + +(c === b))) - (a === b ? rho / 3 : 0)));
      const mean = (q[0]![0]! + q[1]![1]! + q[2]![2]!) / 3;
      for (let a = 0; a < 3; a++) q[a]![a]! -= mean;
      const tau0 = 3 * flow.viscosity + 0.5;
      const tau = (tau0 + Math.sqrt(tau0 ** 2 + (18 * flow.smagorinsky ** 2 * Math.sqrt(2 * q.flat().reduce((s, v) => s + v * v, 0))) / rho)) / 2;
      // What they should be after the collision. 19 moments, 19 unknown populations: solve.
      const wanted = MOMENTS.map((e) => {
        const order = e[0]! + e[1]! + e[2]!;
        if (order === 0) return rho;
        if (order === 4) return rho / 9;
        if (order !== 2) return 0;
        const [a, b] = e.flatMap((n, i) => Array<number>(n).fill(i)) as [number, number];
        return (1 - 1 / tau) * q[a]![b]! + (a === b ? rho / 3 : 0);
      });
      const after = solve(MOMENTS.map((e) => DIRS.map((d) => power(d, u, e))), wanted);
      const depth = Math.max(0, (x - from) / length), calm = 0.2 * depth * depth;
      for (let i = 0; i < Q; i++) next[n * Q + i] = after[i]! + calm * (equilibrium(1, wind, i) - after[i]!);
      field.set([...u, 0.88 * field[n * 4 + 3]! + 0.12 * (rho - 1)], n * 4);
    }
    [out, next] = [next, out];
  }
  // What left towards the body in the last step and what is about to come back.
  const force = [0, 0, 0];
  for (let z = 1; z < g.nz - 1; z++) for (let y = 1; y < g.ny - 1; y++) for (let x = 1; x < g.nx - 1; x++) {
    const n = index(g, x, y, z);
    if (solid[n]) continue;
    for (let i = 1; i < Q; i++) {
      const [cx, cy, cz] = DIRS[i]!;
      if (!solid[index(g, x + cx, y + cy, z + cz)]) continue;
      for (let a = 0; a < 3; a++) force[a]! += (out[n * Q + i]! + bounce(n, x, y, z, i) - 2 * WEIGHTS[i]!) * DIRS[i]![a]!;
    }
  }
  return { field, force };
}
