// Turns a mesh into cells of the grid and finds a place for it in the tunnel.
import { cells, DIRS, findLinks, index, Q, type Grid, type Links, type Wall } from './lattice.ts';
import { bounds, normalOf, transform, STILL, type Mesh, type Vec } from './mesh.ts';

/**
 * Finds where the surface crosses the lines that run through the cell centres in one direction of the lattice.
 * Slanted directions become straight ones by shearing the mesh. `hit` gets the two numbers that name the line, the
 * depth along it, which way the surface faces and the triangle. Cell centres are at whole numbers here.
 */
function crossings(m: Mesh, dir: Vec, nudge: number, hit: (u: number, v: number, depth: number, side: number, triangle: number) => void): void {
  const k = dir.findIndex((c) => c !== 0), u = (k + 1) % 3, v = (k + 2) % 3;
  const du = 0.5 + 1.37 * nudge, dv = 0.5 + 2.71 * nudge;
  const cu = dir[u]!, cv = dir[v]!;
  // Without the nudge a line can run along the edge between two triangles. Better to meet both than none.
  const least = nudge ? 0 : -1e-5;
  for (let i = 0; i < m.length; i += 9) {
    const ad = m[i + k]! - 0.5, bd = m[i + 3 + k]! - 0.5, ed = m[i + 6 + k]! - 0.5;
    const au = m[i + u]! - du - cu * ad, av = m[i + v]! - dv - cv * ad;
    const bu = m[i + 3 + u]! - du - cu * bd, bv = m[i + 3 + v]! - dv - cv * bd;
    const eu = m[i + 6 + u]! - du - cu * ed, ev = m[i + 6 + v]! - dv - cv * ed;
    const area = (bu - au) * (ev - av) - (bv - av) * (eu - au);
    if (Math.abs(area) < 1e-12) continue;
    const u1 = Math.floor(Math.max(au, bu, eu)), v1 = Math.floor(Math.max(av, bv, ev));
    for (let q = Math.ceil(Math.min(av, bv, ev)); q <= v1; q++) for (let p = Math.ceil(Math.min(au, bu, eu)); p <= u1; p++) {
      const wa = ((bu - p) * (ev - q) - (bv - q) * (eu - p)) / area;
      const wb = ((eu - p) * (av - q) - (ev - q) * (au - p)) / area;
      if (wa < least || wb < least || wa + wb > 1 - least) continue;
      hit(p, q, wa * ad + wb * bd + (1 - wa - wb) * ed, area > 0 ? 1 : -1, i);
    }
  }
}

/**
 * Cells whose centre is inside the mesh. Lines run along x, y and z and count how often the surface turns towards them,
 * so parts that overlap are fine. Two of the three have to agree, which closes the small holes real files have.
 */
export function voxelize(m: Mesh, g: Grid): Uint8Array {
  const size: Vec = [g.nx, g.ny, g.nz];
  const votes = new Uint8Array(cells(g));
  for (const axis of [0, 1, 2] as const) {
    const u = (axis + 1) % 3, v = (axis + 2) % 3, nu = size[u]!, nv = size[v]!;
    const lines: number[][] = Array.from({ length: nu * nv }, () => []);
    // A nudge off the middle keeps the lines away from edges and corners that sit exactly on the grid.
    crossings(m, [0, 1, 2].map((a) => +(a === axis)) as Vec, 1e-4, (p, q, depth, side) => {
      if (p >= 0 && q >= 0 && p < nu && q < nv) lines[p + nu * q]!.push(depth, side);
    });
    const at: Vec = [0, 0, 0];
    lines.forEach((list, l) => {
      if (!list.length) return;
      const order = Array.from({ length: list.length / 2 }, (_, k) => k).sort((a, b) => list[2 * a]! - list[2 * b]!);
      let winding = 0, k = 0;
      at[u] = l % nu; at[v] = Math.floor(l / nu);
      for (let d = 0; d < size[axis]; d++) {
        while (k < order.length && list[2 * order[k]!]! < d) winding += list[2 * order[k++]! + 1]!;
        if (winding !== 0 && k < order.length) { at[axis] = d; votes[index(g, at[0], at[1], at[2])]!++; }
      }
    });
  }
  return votes.map((v) => +(v >= 2));
}

/**
 * Fills holes that are only a cell wide, like the gap between a wheel and the body at low detail. Air in there gets faster and
 * faster until the whole tunnel blows up. In the inner corner of a box 12 of the 18 neighbours are wall, more than that is a hole.
 */
export function fillHoles(solid: Uint8Array, g: Grid): Uint8Array {
  const steps = DIRS.slice(1).map(([x, y, z]) => x + g.nx * (y + g.ny * z));
  const walls = new Uint8Array(solid.length), holes: number[] = [];
  const fill = (n: number): void => { for (const s of steps) if (!solid[n + s] && ++walls[n + s]! === 13) holes.push(n + s); };
  solid.forEach((s, n) => { if (s) fill(n); });
  for (let n = holes.pop(); n !== undefined; n = holes.pop()) { solid[n] = 1; fill(n); }
  return solid;
}

/** Where the wall is, seen from a cell in a direction that meets it. */
export function findWalls(m: Mesh, g: Grid): (cell: number, dir: number) => Wall {
  const near = new Map<number, [far: number, triangle: number]>();
  for (let a = 1; a < Q; a += 2) {
    const dir = DIRS[a] as Vec, k = dir.findIndex((c) => c !== 0), u = (k + 1) % 3, v = (k + 2) % 3;
    const at: Vec = [0, 0, 0];
    const keep = (step: number, p: number, q: number, i: number, far: number, triangle: number): void => {
      at[k] = step; at[u] = p + dir[u]! * step; at[v] = q + dir[v]! * step;
      if (at[0] < 0 || at[1] < 0 || at[2] < 0 || at[0] >= g.nx || at[1] >= g.ny || at[2] >= g.nz) return;
      const key = index(g, at[0], at[1], at[2]) * Q + i;
      if (far < (near.get(key)?.[0] ?? 2)) near.set(key, [far, triangle]);
    };
    crossings(m, dir, 0, (p, q, depth, _, triangle) => {
      const step = Math.floor(depth);
      keep(step, p, q, a, depth - step, triangle);
      keep(step + 1, p, q, a + 1, step + 1 - depth, triangle);
    });
  }
  return (cell, dir) => {
    const hit = near.get(cell * Q + dir);
    if (hit) return [hit[0], ...normalOf(m, hit[1])];
    const d = DIRS[dir]!, step = d[0] + g.nx * (d[1] + g.ny * d[2]);
    // The surface runs right through the centre of one of the two cells and was put down to the other side of it.
    const next = near.get((cell + step) * Q + dir), last = near.get((cell - step) * Q + dir);
    if (next && next[0] < 0.1) return [1, ...normalOf(m, next[1])];
    if (last && last[0] > 0.9) return [0, ...normalOf(m, last[1])];
    // The surface has a hole here, or the cell next door was one and is filled now. Halfway is a fair guess.
    const l = Math.hypot(...d);
    return [0.5, d[0] / l, d[1] / l, d[2] / l];
  };
}

export interface Placed { mesh: Mesh; solid: Uint8Array; links: Links; /** cells per unit of the model */ scale: number; size: Vec }

/** Scales the body to the box: long enough to show detail, small enough to leave the air room to go round. */
export function place(m: Mesh, g: Grid, ground: boolean, blocked = 0.06): Placed {
  const { min, max } = bounds(m);
  const size: Vec = [max[0] - min[0], max[1] - min[1], max[2] - min[2]];
  if (!(Math.max(...size) > 0)) throw new Error('The model is empty');
  const scale = Math.min(
    (0.3 * g.nx) / size[0], (0.45 * g.ny) / size[1], (0.45 * g.nz) / size[2],
    Math.sqrt((blocked * g.ny * g.nz) / (size[1] * size[2])),
  );
  const front = Math.max(0.12 * g.nx, 0.3 * g.nx - (size[0] * scale) / 2);
  const mesh = transform(m, STILL, scale, [
    Math.round(front) - min[0] * scale,
    // On the ground it stands right on the lowest layer of cells, which moves with the wind like a road.
    ground ? 1 - min[1] * scale : g.ny / 2 - ((min[1] + max[1]) / 2) * scale,
    g.nz / 2 - ((min[2] + max[2]) / 2) * scale,
  ]);
  const solid = fillHoles(voxelize(mesh, g), g);
  return { mesh, solid, links: findLinks(g, solid, findWalls(mesh, g)), scale, size };
}
