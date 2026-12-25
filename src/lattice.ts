// The D3Q19 lattice: air can stay in its cell or move to one of 18 neighbours.
// Directions come in opposite pairs (1, 2), (3, 4) and so on. The in-place scheme in shaders.ts relies on that.
export const DIRS: readonly (readonly [number, number, number])[] = [
  [0, 0, 0],
  [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1],
  [1, 1, 0], [-1, -1, 0], [1, 0, 1], [-1, 0, -1], [0, 1, 1], [0, -1, -1],
  [1, -1, 0], [-1, 1, 0], [1, 0, -1], [-1, 0, 1], [0, 1, -1], [0, -1, 1],
];
export const Q = DIRS.length;
export const WEIGHTS: readonly number[] = DIRS.map(([x, y, z]) => [1 / 3, 1 / 18, 1 / 36][x * x + y * y + z * z]!);

export interface Grid { nx: number; ny: number; nz: number }
export const cells = (g: Grid): number => g.nx * g.ny * g.nz;
export const index = (g: Grid, x: number, y: number, z: number): number => x + g.nx * (y + g.ny * z);

export interface Flow {
  /** Wind speed in cells per step. Keep it near 0.1, air has to stay well below the speed of sound (0.577). */
  speed: number;
  /** Viscosity in cells² per step. */
  viscosity: number;
  /** Smagorinsky constant: how hard eddies smaller than a cell brake the flow. 0 switches the model off. */
  smagorinsky: number;
  /** How much of its speed the air keeps where it touches the surface: 0 sticks, 1 slides freely. */
  slip: number;
}

export const WIND = 0.09;
/**
 * What the tunnel runs with. The air is as thin as the grid can take.
 *
 * At a high Reynolds number the layer of slow air on a smooth surface is turbulent and much thinner than a cell, so the
 * air nearly slides. At a low one the layer is thick and lets go early, so the air sticks. A ball shows the switch best:
 * its drag drops to a third or less around 400,000.
 */
export const airFor = (reynolds: number): Flow => ({ speed: WIND, viscosity: 2e-4, smagorinsky: 0.12, slip: reynolds > 4e5 ? 0.8 : 0 });

/** Viscosity that gives a Reynolds number for a body of this many cells. */
export const viscosityFor = (reynolds: number, length: number, speed: number): number => (speed * length) / reynolds;

/** The last part of the tunnel calms the wake down so that nothing bounces back from the outlet. */
export const SPONGE = 0.12;

export const opposite = (i: number): number => (i === 0 ? 0 : i % 2 ? i + 1 : i - 1);

/** Distance to the wall as a part of the way to the next cell, and the way the wall faces. */
export type Wall = readonly [far: number, nx: number, ny: number, nz: number];

/**
 * Places where air meets the body, six numbers each: the cell, the direction towards the wall (plus STICKS where the
 * surface bends sharply), the distance (negative where there is no air on the other side of the cell) and the normal.
 */
export interface Links { count: number; data: Uint32Array<ArrayBuffer> }

/** Air can't follow a surface round a sharp edge. There it has to come off, and for that it has to stick. */
export const STICKS = 32;

export function findLinks(g: Grid, solid: Uint8Array, wall: (cell: number, dir: number) => Wall): Links {
  const at: number[] = [], walls: number[] = [];
  for (let z = 1; z < g.nz - 1; z++) for (let y = 1; y < g.ny - 1; y++) for (let x = 1; x < g.nx - 1; x++) {
    const n = index(g, x, y, z);
    if (solid[n]) continue;
    for (let i = 1; i < Q; i++) {
      const [cx, cy, cz] = DIRS[i]!;
      if (!solid[index(g, x + cx, y + cy, z + cz)]) continue;
      const [far, ...normal] = wall(n, i);
      at.push(n, i);
      walls.push(Math.max(far, 1e-3) * (solid[index(g, x - cx, y - cy, z - cz)] ? -1 : 1), ...normal);
    }
  }
  const sharp = sharpCells(g, at, walls);
  for (let k = 0; k < at.length; k += 2) if (sharp.has(at[k]!)) at[k + 1]! += STICKS;
  const count = at.length / 2, data = new Uint32Array(count * 6), real = new Float32Array(data.buffer);
  for (let k = 0; k < count; k++) {
    data.set([at[2 * k]!, at[2 * k + 1]!], 6 * k);
    real.set(walls.slice(4 * k, 4 * k + 4), 6 * k + 2);
  }
  return { count, data };
}

/** Cells next to a part of the surface that turns by more than 45 degrees within two cells. */
function sharpCells(g: Grid, at: number[], walls: number[]): Set<number> {
  const facing = new Map<number, [number, number, number]>();
  for (let k = 0; k < at.length / 2; k++) {
    const n = at[2 * k]!, sum = facing.get(n) ?? [0, 0, 0];
    for (let a = 0; a < 3; a++) sum[a]! += walls[4 * k + 1 + a]!;
    facing.set(n, sum);
  }
  for (const v of facing.values()) { const l = Math.hypot(...v) || 1; for (let a = 0; a < 3; a++) v[a]! /= l; }
  const around: number[] = [];
  for (let z = -2; z <= 2; z++) for (let y = -2; y <= 2; y++) for (let x = -2; x <= 2; x++) {
    if (x * x + y * y + z * z <= 6) around.push(x + g.nx * (y + g.ny * z));
  }
  const sharp = new Set<number>();
  for (const [n, a] of facing) for (const o of around) {
    const b = facing.get(n + o);
    if (b && a[0] * b[0] + a[1] * b[1] + a[2] * b[2] < Math.SQRT1_2) { sharp.add(n); break; }
  }
  return sharp;
}

/** Cells hidden behind the body when you look along the wind: the frontal area. */
export function frontalArea(g: Grid, solid: Uint8Array): number {
  let area = 0;
  for (let z = 0; z < g.nz; z++) for (let y = 0; y < g.ny; y++) {
    for (let x = 0; x < g.nx; x++) if (solid[index(g, x, y, z)]) { area++; break; }
  }
  return area;
}
