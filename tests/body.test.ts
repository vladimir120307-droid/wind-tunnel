import { strToU8, zipSync } from 'fflate';
import { expect, test } from 'vitest';
import { cells, DIRS, frontalArea, index, Q, type Grid } from '../src/lattice.ts';
import { bounds, multiply, normals, rotation, STILL, transform, Z_UP, type Mesh, type Vec } from '../src/mesh.ts';
import { readModel } from '../src/readers.ts';
import { meshOf, SHAPES } from '../src/shapes.ts';
import { fillHoles, findWalls, place, voxelize } from '../src/voxels.ts';

const volume = (m: Mesh): number => {
  let v = 0;
  for (let i = 0; i < m.length; i += 9) {
    v += m[i]! * (m[i + 4]! * m[i + 8]! - m[i + 5]! * m[i + 7]!) + m[i + 1]! * (m[i + 5]! * m[i + 6]! - m[i + 3]! * m[i + 8]!) + m[i + 2]! * (m[i + 3]! * m[i + 7]! - m[i + 4]! * m[i + 6]!);
  }
  return v / 6;
};
const count = (s: Uint8Array): number => s.reduce((a, b) => a + b, 0);
const g: Grid = { nx: 64, ny: 40, nz: 44 };
const middle: Vec = [32.3, 20.1, 21.6];
const radius = 13;
const ball = transform(meshOf(SHAPES.sphere!), STILL, radius / 0.11, middle);

for (const [key, shape] of Object.entries(SHAPES)) {
  test(`${shape.name} is a closed body that faces outwards`, () => {
    const m = meshOf(shape), edges = new Map<string, number>();
    const at = (i: number): string => `${m[i]!.toFixed(5)},${m[i + 1]!.toFixed(5)},${m[i + 2]!.toFixed(5)}`;
    for (let i = 0; i < m.length; i += 9) for (const [a, b] of [[0, 3], [3, 6], [6, 0]] as const) {
      const p = at(i + a), q = at(i + b);
      if (p === q) continue;
      // Every edge has to be walked once each way.
      if (p < q) edges.set(p + '|' + q, (edges.get(p + '|' + q) ?? 0) + 1);
      else edges.set(q + '|' + p, (edges.get(q + '|' + p) ?? 0) - 1);
    }
    expect([...edges.values()].filter((v) => v !== 0)).toEqual([]);
    expect(volume(m), key).toBeGreaterThan(0);
    if (shape.ground) expect(Math.abs(bounds(m).min[1])).toBeLessThan(0.05);
  });
}

test('a ball fills the cells whose centres are inside', () => {
  const solid = voxelize(ball, g);
  let wrong = 0;
  for (let z = 0; z < g.nz; z++) for (let y = 0; y < g.ny; y++) for (let x = 0; x < g.nx; x++) {
    const d = Math.hypot(x + 0.5 - middle[0], y + 0.5 - middle[1], z + 0.5 - middle[2]) - radius;
    if (Math.abs(d) > 0.05 && solid[index(g, x, y, z)] !== +(d < 0)) wrong++;
  }
  expect(wrong).toBe(0);
  expect(count(solid) / volume(ball)).toBeCloseTo(1, 1);
  expect(frontalArea(g, solid) / (Math.PI * radius ** 2)).toBeCloseTo(1, 1);
});

test('holes and overlapping parts do not matter', () => {
  const whole = count(voxelize(ball, g));
  const holes = new Float32Array([...ball].filter((_, i) => Math.floor(i / 9) % 97 !== 5));
  expect(Math.abs(count(voxelize(holes, g)) / whole - 1)).toBeLessThan(0.01);
  const twice = new Float32Array([...ball, ...transform(ball, STILL, 1, [6, 0, 0])]);
  const both = voxelize(twice, g);
  expect(both[index(g, 35, 20, 21)]).toBe(1);
  expect(count(both)).toBeGreaterThan(whole * 1.3);
});

test('the wall is where the ball really ends, in all 18 directions', () => {
  const wall = findWalls(ball, g), solid = voxelize(ball, g);
  let links = 0;
  for (let n = 0; n < cells(g); n++) {
    if (solid[n]) continue;
    const p: Vec = [(n % g.nx) + 0.5 - middle[0], (Math.floor(n / g.nx) % g.ny) + 0.5 - middle[1], Math.floor(n / g.nx / g.ny) + 0.5 - middle[2]];
    for (let i = 1; i < Q; i++) {
      const d = DIRS[i]!, next = n + d[0] + g.nx * (d[1] + g.ny * d[2]);
      if (!solid[next]) continue;
      const a = d[0] ** 2 + d[1] ** 2 + d[2] ** 2, b = p[0] * d[0] + p[1] * d[1] + p[2] * d[2], c = p[0] ** 2 + p[1] ** 2 + p[2] ** 2 - radius ** 2;
      const [far, ...normal] = wall(n, i), exact = (-b - Math.sqrt(b * b - a * c)) / a;
      const hit = p.map((v, k) => (v + exact * d[k]!) / radius);
      // Measured square to the wall: a line that only grazes it can't be exact.
      expect(Math.abs((far - exact) * (hit[0]! * d[0] + hit[1]! * d[1] + hit[2]! * d[2]))).toBeLessThan(0.02);
      expect(normal[0]! * hit[0]! + normal[1]! * hit[1]! + normal[2]! * hit[2]!).toBeGreaterThan(0.99);
      links++;
    }
  }
  expect(links).toBeGreaterThan(5000);
});

test('holes a cell wide are filled, everything wider stays open', () => {
  const box: Grid = { nx: 20, ny: 20, nz: 20 }, solid = new Uint8Array(cells(box));
  const paint = (value: number, [x0, x1]: number[], [y0, y1]: number[], [z0, z1]: number[]): void => {
    for (let z = z0!; z <= z1!; z++) for (let y = y0!; y <= y1!; y++) for (let x = x0!; x <= x1!; x++) solid[index(box, x, y, z)] = value;
  };
  paint(1, [4, 15], [4, 15], [4, 15]);
  // A corner cut out, a hole two cells wide and a slot between two plates that is open on all sides.
  paint(0, [10, 15], [10, 15], [10, 15]);
  paint(0, [6, 7], [12, 13], [4, 15]);
  paint(1, [4, 15], [17, 17], [4, 15]);
  const open = solid.slice();
  paint(0, [12, 12], [6, 6], [4, 15]);
  expect(count(open) - count(solid)).toBe(12);
  expect(fillHoles(solid, box)).toEqual(open);
});

test('bodies fit into the tunnel and stand on the road', () => {
  const box: Grid = { nx: 128, ny: 56, nz: 64 };
  for (const s of Object.values(SHAPES)) {
    const p = place(meshOf({ ...s, cell: s.cell * 1.5 }), box, s.ground), { min, max } = bounds(p.mesh);
    expect(min[0]).toBeGreaterThan(8);
    expect(max[0]).toBeLessThan(box.nx * 0.75);
    if (s.ground) expect(min[1]).toBeCloseTo(1, 3);
    expect(frontalArea(box, p.solid) / (box.ny * box.nz)).toBeLessThan(0.08);
    expect(p.links.count).toBeGreaterThan(100);
  }
});

test('STL, OBJ and 3MF give the same model', () => {
  const m = new Float32Array([0, 0, 0, 0, 2, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 3, 0, 0, 0, 0, 0, 3, 0, 2, 0, 1, 0, 0, 0, 2, 0, 0, 0, 3]);
  const binary = new Uint8Array(84 + 4 * 50), view = new DataView(binary.buffer);
  binary.set(strToU8('solid but binary'));
  view.setUint32(80, 4, true);
  for (let t = 0; t < 4; t++) for (let i = 0; i < 9; i++) view.setFloat32(84 + t * 50 + 12 + i * 4, m[t * 9 + i]!, true);
  const corner = (i: number): string => `${m[i]} ${m[i + 1]} ${m[i + 2]}`;
  const faces = [0, 9, 18, 27];
  const text = `solid x\n${faces.map((f) => `facet normal 0 0 0\nouter loop\nvertex ${corner(f)}\nvertex ${corner(f + 3)}\n vertex ${corner(f + 6)}\nendloop\nendfacet`).join('\n')}\nendsolid`;
  const obj = `# comment\nv 0 0 0\nv 1 0 0\nv 0 2 0\nv 0 0 3\nf 1/1/1 3/2/1 2/3/1\nf 1 2 4\nf 1 4 3\nf -3 -2 -1\n`;
  expect(readModel('a.STL', binary)).toEqual(m);
  expect(readModel('a.stl', strToU8(text))).toEqual(m);
  expect(readModel('a.obj', strToU8(obj))).toEqual(m);
  // The part sits in another file, doubled in size and moved, the way slicers save it.
  const part = `<model><resources><object id="1" type="model"><mesh><vertices>${[[0, 0, 0], [1, 0, 0], [0, 2, 0], [0, 0, 3]].map((v) => `<vertex x="${v[0]}" y="${v[1]}" z="${v[2]}"/>`).join('')}</vertices><triangles><triangle v1="0" v2="2" v3="1"/><triangle v1="0" v2="1" v3="3"/><triangle v1="0" v2="3" v3="2"/><triangle v1="1" v2="2" v3="3"/></triangles></mesh></object></resources></model>`;
  const main = `<model><resources><object id="7"><components><component p:path="/3D/parts/a.model" objectid="1" transform="2 0 0 0 2 0 0 0 2 0 0 0"/></components></object></resources><build><item objectid="7" transform="1 0 0 0 1 0 0 0 1 5 6 7"/></build></model>`;
  const zip = zipSync({ '3D/3dmodel.model': strToU8(main), '3D/parts/a.model': strToU8(part) });
  expect(readModel('a.3mf', zip)).toEqual(transform(m, STILL, 2, [5, 6, 7]));
  expect(() => readModel('a.stl', strToU8('hello'))).toThrow('not an STL');
});

test('turning keeps the shape', () => {
  const car = meshOf({ ...SHAPES.car!, cell: 0.08 }), full = multiply(rotation(1, 90), multiply(rotation(0, 90), Z_UP));
  expect(volume(transform(car, full)) / volume(car)).toBeCloseTo(1, 5);
  const n = normals(ball);
  for (let i = 0; i < ball.length; i += 333 * 3) {
    const out = [0, 1, 2].map((a) => (ball[i + a]! - middle[a as 0]!) / radius);
    expect(out[0]! * n[i]! + out[1]! * n[i + 1]! + out[2]! * n[i + 2]!).toBeGreaterThan(0.98);
  }
});
