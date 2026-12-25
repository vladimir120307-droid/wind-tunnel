// Puts bodies with known drag into the tunnel and compares. Needs a graphics card, takes a few minutes.
import { airFor, cells, WIND, type Grid } from '../src/lattice.ts';
import { meshOf, SHAPES, type Shape } from '../src/shapes.ts';
import { Tunnel } from '../src/tunnel.ts';
import { place } from '../src/voxels.ts';
import { average, open } from '../tests/gpu.ts';

const box = (r: number, inside: Shape['inside']): Shape => ({ name: '', low: [-r, -r, -r], high: [r, r, r], cell: r / 40, inside, ground: false, speed: 0 });
const ball = SHAPES.sphere!.inside;
// Drag of simple bodies at high Reynolds numbers: White, Fluid Mechanics, table 7.3; Hoerner, Fluid-Dynamic Drag, 1965.
const list: [string, Shape, number, string][] = [
  ['Round plate, face on', box(0.6, (x, y, z) => Math.max(Math.hypot(y, z) - 0.5, Math.abs(x) - 0.045)), 1e5, '1.17'],
  ['Half ball, flat side first', box(0.6, (x, y, z) => Math.max(Math.hypot(x, y, z) - 0.5, -x)), 1e5, '1.17'],
  ['Cube, face on', SHAPES.cube!, 1e5, '1.05-1.07'],
  ['Cube, edge on', box(0.8, (x, y, z) => Math.max(Math.abs(x + y) / Math.SQRT2, Math.abs(x - y) / Math.SQRT2, Math.abs(z)) - 0.5), 1e5, '0.81'],
  ['Cone of 60 degrees, tip first', box(0.6, (x, y, z) => Math.max(x - 0.43, Math.hypot(y, z) * 0.866 - (x + 0.43) * 0.5)), 1e5, '0.80'],
  ['Ball, slow (Re 100,000)', { ...SHAPES.sphere!, inside: ball }, 1e5, '0.47'],
  ['Half ball, round side first', box(0.6, (x, y, z) => Math.max(Math.hypot(x, y, z) - 0.5, x)), 1e5, '0.42'],
  ['Ball, fast (Re 1,000,000)', SHAPES.sphere!, 1e6, '0.1-0.2'],
  ['Drop, 4 times as long as wide', SHAPES.drop!, 1e6, '0.04-0.05'],
];
const [nx, ny, nz] = (process.argv[2] ?? '256x144x144').split('x').map(Number) as [number, number, number];
const g: Grid = { nx, ny, nz };
console.log(`Box of ${nx} x ${ny} x ${nz} = ${(cells(g) / 1e6).toFixed(1)} million cells\n\n| Body | In the books | Here | Swing | Cells across |\n| --- | --- | --- | --- | --- |`);
for (const [name, shape, reynolds, book] of list) {
  const body = place(meshOf(shape), g, false, 0.035);
  const t = await Tunnel.create(await open(), g, airFor(reynolds), body.solid, body.links);
  const steps = Math.round(nx / WIND / 40) * 40;
  const { drag, swing } = await average(t, 2 * steps, 4 * steps);
  console.log(`| ${name} | ${book} | ${drag.toFixed(2)} | ${swing.toFixed(2)} | ${(body.size[1] * body.scale).toFixed(0)} |`);
  t.destroy();
}
process.exit(0);
