// A mesh is a plain list of triangles, nine numbers each.
export type Mesh = Float32Array<ArrayBuffer>;
export type Vec = [number, number, number];
/** Rows of a 3 x 3 matrix. */
export type Turn = [Vec, Vec, Vec];

export function bounds(m: Mesh): { min: Vec; max: Vec } {
  const min: Vec = [Infinity, Infinity, Infinity], max: Vec = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < m.length; i++) {
    const a = i % 3, v = m[i]!;
    if (v < min[a]!) min[a] = v;
    if (v > max[a]!) max[a] = v;
  }
  return { min, max };
}

export function transform(m: Mesh, t: Turn, scale = 1, move: Vec = [0, 0, 0]): Mesh {
  const out = new Float32Array(m.length);
  for (let i = 0; i < m.length; i += 3) {
    const x = m[i]!, y = m[i + 1]!, z = m[i + 2]!;
    for (let a = 0; a < 3; a++) out[i + a] = (t[a]![0] * x + t[a]![1] * y + t[a]![2] * z) * scale + move[a]!;
  }
  return out;
}

export const STILL: Turn = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
/** Printers and CAD use z for up, the tunnel uses y. */
export const Z_UP: Turn = [[1, 0, 0], [0, 0, 1], [0, -1, 0]];
export const multiply = (a: Turn, b: Turn): Turn =>
  a.map((row) => [0, 1, 2].map((c) => row[0] * b[0][c]! + row[1] * b[1][c]! + row[2] * b[2][c]!)) as Turn;
export function rotation(axis: 0 | 1 | 2, degrees: number): Turn {
  const r = (degrees * Math.PI) / 180;
  // Quarter turns stay exact.
  const c = Math.round(Math.cos(r) * 1e12) / 1e12, s = Math.round(Math.sin(r) * 1e12) / 1e12;
  if (axis === 0) return [[1, 0, 0], [0, c, -s], [0, s, c]];
  if (axis === 1) return [[c, 0, s], [0, 1, 0], [-s, 0, c]];
  return [[c, -s, 0], [s, c, 0], [0, 0, 1]];
}

/** Unit normal of the triangle that starts at number i. */
export function normalOf(m: Mesh, i: number): Vec {
  const ux = m[i + 3]! - m[i]!, uy = m[i + 4]! - m[i + 1]!, uz = m[i + 5]! - m[i + 2]!;
  const vx = m[i + 6]! - m[i]!, vy = m[i + 7]! - m[i + 1]!, vz = m[i + 8]! - m[i + 2]!;
  const n: Vec = [uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx], l = Math.hypot(...n) || 1;
  return [n[0] / l, n[1] / l, n[2] / l];
}

/** Normals for drawing: smooth over soft bends, sharp over edges steeper than 40 degrees. */
export function normals(m: Mesh): Mesh {
  const faces = m.length / 9;
  const flat = new Float32Array(faces * 3), area = new Float32Array(faces);
  const { min, max } = bounds(m);
  const step = Math.max(max[0] - min[0], max[1] - min[1], max[2] - min[2], 1e-9) / 1e5;
  const at = new Map<string, number[]>();
  const keys: string[] = new Array(faces * 3);
  for (let t = 0; t < faces; t++) {
    const o = t * 9;
    const ux = m[o + 3]! - m[o]!, uy = m[o + 4]! - m[o + 1]!, uz = m[o + 5]! - m[o + 2]!;
    const vx = m[o + 6]! - m[o]!, vy = m[o + 7]! - m[o + 1]!, vz = m[o + 8]! - m[o + 2]!;
    const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
    const l = Math.hypot(nx, ny, nz) || 1;
    flat.set([nx / l, ny / l, nz / l], t * 3);
    area[t] = l;
    for (let c = 0; c < 3; c++) {
      const i = o + c * 3;
      const key = `${Math.round((m[i]! - min[0]) / step)},${Math.round((m[i + 1]! - min[1]) / step)},${Math.round((m[i + 2]! - min[2]) / step)}`;
      keys[t * 3 + c] = key;
      const list = at.get(key);
      if (list) list.push(t); else at.set(key, [t]);
    }
  }
  const out = new Float32Array(m.length);
  const limit = Math.cos((40 * Math.PI) / 180);
  for (let t = 0; t < faces; t++) for (let c = 0; c < 3; c++) {
    let x = 0, y = 0, z = 0;
    const fx = flat[t * 3]!, fy = flat[t * 3 + 1]!, fz = flat[t * 3 + 2]!;
    for (const o of at.get(keys[t * 3 + c]!)!) {
      const ox = flat[o * 3]!, oy = flat[o * 3 + 1]!, oz = flat[o * 3 + 2]!;
      if (fx * ox + fy * oy + fz * oz < limit) continue;
      x += ox * area[o]!; y += oy * area[o]!; z += oz * area[o]!;
    }
    const l = Math.hypot(x, y, z) || 1;
    out.set([x / l, y / l, z / l], t * 9 + c * 3);
  }
  return out;
}
