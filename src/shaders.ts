// WGSL for the air. The code is written out by TypeScript, one line per direction, because compilers keep up better
// with straight code than with loops over tables.
import { DIRS, Q, SPONGE, STICKS, WEIGHTS, cells, type Grid } from './lattice.ts';

const f = (v: number): string => { const s = String(v); return /[.e]/.test(s) ? s : s + '.0'; };
const pairs = Array.from({ length: (Q - 1) / 2 }, (_, k) => 2 * k + 1);
const axis = (name: string): 0 | 1 | 2 => 'xyz'.indexOf(name) as 0 | 1 | 2;
const planes = ['xx', 'yy', 'zz', 'xy', 'xz', 'yz'].map((p) => [p[0]!, p[1]!] as const);
const sides = planes.slice(3);
/** The one population that a set of moments leaves for a direction, as text. */
function population(i: number): string {
  const d = DIRS[i]!, on = ['x', 'y', 'z'].filter((a) => d[axis(a)] !== 0);
  const sign = (v: number): string => (v > 0 ? '+' : '-');
  if (on.length === 1) {
    const a = on[0]!, [b, c] = ['x', 'y', 'z'].filter((o) => o !== a) as [string, string];
    const two = (o: string): string => (a < o ? `m${a}${a}${o}${o}` : `m${o}${o}${a}${a}`);
    const three = (o: string): string => (a < o ? `m${a}${o}${o}` : `m${o}${o}${a}`);
    return `0.5 * (m${a}${a} - ${two(b)} - ${two(c)} ${sign(d[axis(a)])} (rho * u${a} - ${three(b)} - ${three(c)}))`;
  }
  const [a, b] = on as [string, string], sa = d[axis(a)], sb = d[axis(b)];
  return `0.25 * (m${a}${a}${b}${b} ${sign(sa)} m${a}${b}${b} ${sign(sb)} m${a}${a}${b} ${sign(sa * sb)} m${a}${b})`;
}
const sum = (weight: (i: number) => number, name: (i: number) => string): string => {
  let s = '';
  for (let i = 0; i < Q; i++) { const w = weight(i); if (w) s += ` ${w > 0 ? '+' : '-'} ${name(i)}`; }
  return s.replace(/^ \+ /, '');
};

export const PARAMS = /* wgsl */ `
struct Params {
  speed: f32,        // wind, cells per step
  tau0: f32,         // relaxation time of the air itself
  smagorinsky2: f32, // constant of the subgrid model, squared
  odd: u32,          // parity of the step
}`;

/**
 * One step for every cell, in place: a single copy of the 19 populations instead of the usual two.
 *
 * Even steps read a population from one slot of a pair and write to the other, odd steps do it the other way round
 * ("Esoteric Pull", M. Lehmann, Computation 2022, 10(6), 92). No two cells touch the same number within a step, so the
 * order doesn't matter. Cells of the body are never updated. The memory they have holds what is on its way to the wall.
 *
 * Collision in central moments: seen from the moving air, everything of third order and up goes straight to equilibrium
 * and only the shear is relaxed. That stays calm in air as thin as this one, where the simpler rules blow up. The
 * Smagorinsky model on top stands in for eddies smaller than a cell. Populations are kept as differences from air at
 * rest, which leaves more digits for the part that matters.
 */
export function stepShader(g: Grid, save: boolean): string {
  const N = cells(g);
  const neighbour = (a: number): string => {
    const [x, y, z] = DIRS[a]!;
    const pick = (c: number, name: string): string => (c === 0 ? name : c > 0 ? name + 'p' : name + 'm');
    return `${pick(x, 'x')} + ${g.nx}u * (${pick(y, 'y')} + ${g.ny}u * ${pick(z, 'z')})`;
  };
  return /* wgsl */ `
${PARAMS}
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read_write> pop: array<f32>;
@group(0) @binding(2) var<storage, read> body: array<u32>;
${save ? '@group(0) @binding(3) var<storage, read_write> field: array<vec4f>;' : ''}

@compute @workgroup_size(64)
fn step(@builtin(global_invocation_id) id: vec3u) {
  let x = id.x; let y = id.y; let z = id.z;
  let n = x + ${g.nx}u * (y + ${g.ny}u * z);
  if (((body[n >> 5u] >> (n & 31u)) & 1u) == 1u) { return; }
  let xp = select(x + 1u, 0u, x == ${g.nx - 1}u); let xm = select(x - 1u, ${g.nx - 1}u, x == 0u);
  let yp = select(y + 1u, 0u, y == ${g.ny - 1}u); let ym = select(y - 1u, ${g.ny - 1}u, y == 0u);
  let zp = select(z + 1u, 0u, z == ${g.nz - 1}u); let zm = select(z - 1u, ${g.nz - 1}u, z == 0u);
  let odd = p.odd == 1u;
${pairs.map((a) => `  let n${a} = ${neighbour(a)};
  let own${a} = n + select(${(a + 1) * N}u, ${a * N}u, odd); let next${a} = n${a} + select(${a * N}u, ${(a + 1) * N}u, odd);`).join('\n')}

  // Free stream. The outer faces of the box are always filled with it.
  let w = p.speed;
${Array.from({ length: Q }, (_, i) => {
    const cx = DIRS[i]![0];
    return `  let g${i} = ${f(WEIGHTS[i]!)} * w * (${f(3 * cx)} + ${f(4.5 * cx * cx - 1.5)} * w);`;
  }).join('\n')}
  if (x == 0u || y == 0u || z == 0u || x == ${g.nx - 1}u || y == ${g.ny - 1}u || z == ${g.nz - 1}u) {
    pop[n] = g0;
${pairs.map((a) => `    pop[next${a}] = g${a}; pop[own${a}] = g${a + 1};`).join('\n')}
${save ? '    field[n] = vec4f(w, 0.0, 0.0, 0.0);' : ''}
    return;
  }

  var f0 = pop[n];
${pairs.map((a) => `  var f${a} = pop[own${a}]; var f${a + 1} = pop[next${a}];`).join('\n')}

  let dr = ${sum(() => 1, (i) => 'f' + i)};
  let rho = 1.0 + dr;
  let ux = (${sum((i) => DIRS[i]![0], (i) => 'f' + i)}) / rho;
  let uy = (${sum((i) => DIRS[i]![1], (i) => 'f' + i)}) / rho;
  let uz = (${sum((i) => DIRS[i]![2], (i) => 'f' + i)}) / rho;

  // Second moments, as seen from the moving air, minus what they are in equilibrium.
${planes.map(([a, b]) => `  var q${a}${b} = ${sum((i) => DIRS[i]![axis(a)]! * DIRS[i]![axis(b)]!, (i) => 'f' + i)}${a === b ? ' - dr / 3.0' : ''} - rho * u${a} * u${b};`).join('\n')}
  let mean = (qxx + qyy + qzz) / 3.0;
  qxx -= mean; qyy -= mean; qzz -= mean;

  // Shear in this cell tells how strong the eddies are that the grid can't show.
  let shear = sqrt(2.0 * (qxx * qxx + qyy * qyy + qzz * qzz + 2.0 * (qxy * qxy + qxz * qxz + qyz * qyz)));
  let tau = 0.5 * (p.tau0 + sqrt(p.tau0 * p.tau0 + 18.0 * p.smagorinsky2 * shear / rho));
  let left = 1.0 - 1.0 / tau;
${planes.map(([a, b]) => `  q${a}${b} *= left;`).join(' ')}

  // Back to moments seen from the grid, and from those to populations.
${['x', 'y', 'z'].map((a) => `  let k${a} = rho / 3.0 + q${a}${a}; let m${a}${a} = dr / 3.0 + q${a}${a} + rho * u${a} * u${a};`).join('\n')}
${sides.map(([a, b]) => `  let m${a}${b} = q${a}${b} + rho * u${a} * u${b};
  let m${a}${b}${b} = u${a} * k${b} + 2.0 * u${b} * q${a}${b} + rho * u${a} * u${b} * u${b};
  let m${a}${a}${b} = u${b} * k${a} + 2.0 * u${a} * q${a}${b} + rho * u${a} * u${a} * u${b};
  let m${a}${a}${b}${b} = dr / 9.0 + u${a} * u${a} * k${b} + u${b} * u${b} * k${a} + 4.0 * u${a} * u${b} * q${a}${b} + rho * u${a} * u${a} * u${b} * u${b};`).join('\n')}
  f0 = dr - mxx - myy - mzz + mxxyy + mxxzz + myyzz;
${Array.from({ length: Q - 1 }, (_, k) => `  f${k + 1} = ${population(k + 1)};`).join('\n')}

  // The sponge pulls the air back to the free stream before it reaches the outlet.
  let depth = max(0.0, (f32(x) - ${f(Math.round(g.nx * (1 - SPONGE)))}) / ${f(Math.round(g.nx * SPONGE))});
  let calm = 0.2 * depth * depth;
  pop[n] = f0 + calm * (g0 - f0);
${pairs.map((a) => `  pop[next${a}] = f${a} + calm * (g${a} - f${a}); pop[own${a}] = f${a + 1} + calm * (g${a + 1} - f${a + 1});`).join('\n')}
${save ? `
  // Speed as it is, pressure smoothed over the last frames.
  field[n] = vec4f(ux, uy, uz, mix(field[n].w, dr, 0.12));` : ''}
}`;
}

/** Fills the box with the free stream. Works for both parities, so the first step can be either. */
export function startShader(g: Grid): string {
  const N = cells(g);
  return /* wgsl */ `
${PARAMS}
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read_write> pop: array<f32>;
@group(0) @binding(2) var<storage, read> body: array<u32>;
@group(0) @binding(3) var<storage, read_write> field: array<vec4f>;
@compute @workgroup_size(64)
fn start(@builtin(global_invocation_id) id: vec3u) {
  let n = id.x + ${g.nx}u * (id.y + ${g.ny}u * id.z);
  let solid = ((body[n >> 5u] >> (n & 31u)) & 1u) == 1u;
  let w = p.speed;
  field[n] = select(vec4f(w, 0.0, 0.0, 0.0), vec4f(0.0, 0.0, 0.0, ${f(SOLID)}), solid);
  pop[n] = ${f(WEIGHTS[0]!)} * -1.5 * w * w;
${pairs.map((a) => {
    // The first step is an even one: it reads direction a from slot a + 1 and direction a + 1 from slot a.
    const eq = (i: number): string => `${f(WEIGHTS[i]!)} * w * (${f(3 * DIRS[i]![0])} + ${f(4.5 * DIRS[i]![0] ** 2 - 1.5)} * w)`;
    return `  pop[n + ${(a + 1) * N}u] = ${eq(a)}; pop[n + ${a * N}u] = ${eq(a + 1)};`;
  }).join('\n')}
}`;
}

/** Marks a cell of the body in the field that the pictures are drawn from. */
export const SOLID = -9;

/** Where a step leaves the population that moves from cell n in direction d, and where the next one looks for its return. */
const linkCode = (g: Grid): string => /* wgsl */ `
struct Info { count: u32, odd: u32, slip: f32 }
const DIRS = array<vec3f, ${Q}>(${DIRS.map((d) => `vec3f(${d.map(f).join(', ')})`).join(', ')});
const OFFSET = array<i32, ${Q}>(${DIRS.map(([x, y, z]) => x + g.nx * (y + g.ny * z)).join(', ')});
fn other(d: u32) -> u32 { return select(d - 1u, d + 1u, (d & 1u) == 1u); }
fn cellOf(n: u32, d: u32) -> u32 { return select(n, u32(i32(n) + OFFSET[d]), (d & 1u) == 1u); }
fn left(n: u32, d: u32, odd: u32) -> u32 { return cellOf(n, d) + ${cells(g)}u * select(d, other(d), odd == 1u); }
fn back(n: u32, d: u32, odd: u32) -> u32 { return cellOf(n, d) + ${cells(g)}u * select(other(d), d, odd == 1u); }`;

/**
 * Throws the air back from where the wall really is, not from the edge of a cell (Bouzidi, Firdaouss and Lallemand,
 * Physics of Fluids 13, 2001). Without this every curved surface is a staircase, and stairs have a lot of drag.
 *
 * At real speeds the layer of slow air on a surface is far thinner than a cell. So the wall slides along with the air
 * next to it and holds it back only by the friction such a layer has.
 */
export const wallShader = (g: Grid): string => /* wgsl */ `
${linkCode(g)}
@group(0) @binding(0) var<uniform> info: Info;
@group(0) @binding(1) var<storage, read_write> pop: array<f32>;
@group(0) @binding(2) var<storage, read> links: array<array<u32, 6>>;
@compute @workgroup_size(64)
fn wall(@builtin(global_invocation_id) id: vec3u) {
  for (var i = id.x * 16u; i < min(info.count, id.x * 16u + 16u); i++) {
    let n = links[i][0]; let d = links[i][1] % ${STICKS}u; let far = bitcast<f32>(links[i][2]); let q = abs(far);
    var f = pop[left(n, d, info.odd)];
    if (q >= 0.5) {
      f = (f + (2.0 * q - 1.0) * pop[left(n, other(d), info.odd)]) / (2.0 * q);
    } else if (far > 0.0) {
      f = 2.0 * q * f + (1.0 - 2.0 * q) * pop[left(u32(i32(n) - OFFSET[d]), d, info.odd)];
    }
    if (info.slip > 0.0 && links[i][1] < ${STICKS}u) {
      var rho = 1.0 + pop[n]; var flow = vec3f(0.0);
      for (var e = 1u; e < ${Q}u; e++) { let v = pop[left(n, e, info.odd)]; rho += v; flow += v * DIRS[e]; }
      let normal = vec3f(bitcast<f32>(links[i][3]), bitcast<f32>(links[i][4]), bitcast<f32>(links[i][5]));
      let slide = (flow - dot(flow, normal) * normal) / rho;
      let weight = select(${f(6 * WEIGHTS[1]!)}, ${f(6 * WEIGHTS[7]!)}, d > 6u) * rho / max(1.0, 2.0 * q);
      f -= weight * info.slip * dot(DIRS[d], slide);
    }
    pop[back(n, d, info.odd)] = f;
  }
}`;

/** Adds up what the air hands over to the body: what flies into the wall and what comes back, both push. */
export const FORCE_SCALE = 2 ** 23;
export const forceShader = (g: Grid): string => /* wgsl */ `
${linkCode(g)}
@group(0) @binding(0) var<uniform> info: Info;
@group(0) @binding(1) var<storage, read> pop: array<f32>;
@group(0) @binding(2) var<storage, read> links: array<array<u32, 6>>;
@group(0) @binding(3) var<storage, read_write> total: array<atomic<i32>, 3>;
var<workgroup> part: array<vec3f, 64>;
@compute @workgroup_size(64)
fn force(@builtin(global_invocation_id) id: vec3u, @builtin(local_invocation_index) me: u32) {
  var push = vec3f(0.0);
  for (var i = id.x * 16u; i < min(info.count, id.x * 16u + 16u); i++) {
    let n = links[i][0]; let d = links[i][1] % ${STICKS}u;
    push += (pop[left(n, d, info.odd)] + pop[back(n, d, info.odd)]) * DIRS[d];
  }
  part[me] = push;
  workgroupBarrier();
  if (me == 0u) {
    var s = vec3f(0.0);
    for (var i = 0u; i < 64u; i++) { s += part[i]; }
    let whole = vec3i(round(s * ${f(FORCE_SCALE)}));
    atomicAdd(&total[0], whole.x); atomicAdd(&total[1], whole.y); atomicAdd(&total[2], whole.z);
  }
}`;
