import { afterAll, expect, test } from 'vitest';
import { airFor, cells, DIRS, findLinks, index, STICKS, viscosityFor, type Flow, type Grid, type Wall } from '../src/lattice.ts';
import { multiply, rotation, STILL, transform } from '../src/mesh.ts';
import { meshOf, SHAPES } from '../src/shapes.ts';
import { Tunnel } from '../src/tunnel.ts';
import { place } from '../src/voxels.ts';
import { average, close, open, read } from './gpu.ts';
import { simulate } from './plain.ts';

afterAll(close);

/** A ball with its exact surface, no mesh involved. */
function ball(g: Grid, radius: number): { solid: Uint8Array; wall: (cell: number, dir: number) => Wall } {
  const from = (n: number): number[] => [
    (n % g.nx) + 0.5 - g.nx * 0.3, (Math.floor(n / g.nx) % g.ny) + 0.5 - g.ny / 2, Math.floor(n / g.nx / g.ny) + 0.5 - g.nz / 2,
  ];
  return {
    solid: Uint8Array.from({ length: cells(g) }, (_, n) => +(Math.hypot(...from(n)) < radius)),
    wall: (n, i) => {
      const p = from(n), d = DIRS[i]!;
      const a = d[0] ** 2 + d[1] ** 2 + d[2] ** 2, b = p[0]! * d[0] + p[1]! * d[1] + p[2]! * d[2], c = p[0]! ** 2 + p[1]! ** 2 + p[2]! ** 2 - radius ** 2;
      const far = (-b - Math.sqrt(b * b - a * c)) / a;
      return [far, ...([0, 1, 2].map((k) => (p[k]! + far * d[k]!) / radius) as [number, number, number])];
    },
  };
}

const cases: [string, number, number][] = [['one step', 1, 0], ['two steps', 2, 0], ['one step, sliding', 1, 0.7], ['25 steps, sliding', 25, 0.7]];
for (const [name, steps, slip] of cases) {
  test(`the shader and the plain version agree: ${name}`, async () => {
    const g: Grid = { nx: 64, ny: 15, nz: 14 };
    const flow: Flow = { speed: 0.09, viscosity: 0.004, smagorinsky: 0.14, slip };
    const { solid, wall: round } = ball(g, 5);
    // Tilted walls at odd distances and an extra block make sure that nothing depends on symmetry. The gap next to the
    // block is one cell wide.
    solid[index(g, 26, 7, 6)] = 1;
    const wall = (n: number, d: number): Wall => {
      const [, x, y, z] = round(n, d), v = Number.isFinite(x) ? [x + 0.1, y - 0.06, z + 0.03] : [0.6, 0.8, 0], l = Math.hypot(...v);
      return [(((n * 7 + d * 13) % 19) + 0.5) / 20, v[0]! / l, v[1]! / l, v[2]! / l];
    };
    const links = findLinks(g, solid, wall);
    const sticky = links.data.filter((v, i) => i % 6 === 1 && v >= STICKS).length;
    expect(sticky).toBeGreaterThan(50);
    expect(links.count - sticky).toBeGreaterThan(300);
    const slow = simulate(g, flow, solid, links, steps);
    const t = await Tunnel.create(await open(), g, flow, solid, links);
    const encoder = t.device.createCommandEncoder();
    // Single steps, because the plain version smooths the pressure on every one of them.
    for (let i = 0; i < steps; i++) t.run(encoder, 1);
    const get = t.measure(encoder)!;
    t.device.queue.submit([encoder.finish()]);
    const force = await get();
    const fast = await read(t);
    let worst = 0;
    for (let n = 0; n < cells(g); n++) if (!solid[n]) for (let c = 0; c < 4; c++) worst = Math.max(worst, Math.abs(fast[n * 4 + c]! - slow.field[n * 4 + c]!));
    expect(worst).toBeLessThan(2e-6);
    expect(force.drag).toBeCloseTo(slow.force[0]!, 4);
    expect(force.lift).toBeCloseTo(slow.force[1]!, 4);
    expect(force.side).toBeCloseTo(slow.force[2]!, 4);
    t.destroy();
  });
}

test('a ball in slow, thick air has the drag that experiments give', async () => {
  // Reynolds number 100: the flow is steady and the answer is known well, 1.09 (Clift, Grace and Weber, 1978).
  const g: Grid = { nx: 128, ny: 80, nz: 80 }, diameter = 16;
  const flow = { speed: 0.08, viscosity: viscosityFor(100, diameter, 0.08), smagorinsky: 0, slip: 0 };
  const { solid, wall } = ball(g, diameter / 2);
  const t = await Tunnel.create(await open(), g, flow, solid, findLinks(g, solid, wall));
  const { drag, lift, side, swing } = await average(t, 3000, 600);
  console.log(`ball, Re 100: drag ${drag.toFixed(3)}, swing ${swing.toFixed(4)}`);
  expect(Math.abs(drag / 1.09 - 1)).toBeLessThan(0.08);
  expect(Math.abs(lift)).toBeLessThan(0.01);
  expect(Math.abs(side)).toBeLessThan(0.01);
  expect(swing).toBeLessThan(0.02);
  t.destroy();
}, 240_000);

test('the car stays calm in the smallest tunnel', async () => {
  // The gaps around its wheels are one cell wide here. Air in them got faster and faster, until the car was pushed
  // forwards or the whole tunnel blew up.
  const g: Grid = { nx: 128, ny: 56, nz: 64 };
  for (const wind of [0, 5]) {
    const { solid, links } = place(transform(meshOf(SHAPES.car!), multiply(rotation(1, wind), STILL)), g, true);
    const t = await Tunnel.create(await open(), g, airFor(3e6), solid, links);
    const { drag } = await average(t, 500, 300);
    console.log(`car, wind from ${wind} degrees: drag ${drag.toFixed(3)}`);
    expect(drag).toBeGreaterThan(0.5);
    expect(drag).toBeLessThan(0.8);
    t.destroy();
  }
}, 240_000);
