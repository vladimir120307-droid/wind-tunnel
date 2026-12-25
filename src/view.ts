// Draws the body, the smoke and the road. Everything is in cells of the simulation.
import { bounds, normals, type Mesh, type Vec } from './mesh.ts';
import { SOLID } from './shaders.ts';
import type { Tunnel } from './tunnel.ts';

export interface Look { smoke: 'lines' | 'sheet' | 'off'; pressure: boolean; slice: boolean; ground: boolean }
export interface Camera { yaw: number; pitch: number; distance: number; target: Vec }

const PARTICLES = 220_000;

const COMMON = /* wgsl */ `
struct View {
  matrix: mat4x4f,
  eye: vec4f,
  box: vec4f,     // size of the grid, wind speed
  low: vec4f,     // corner of the body, 1 if the surface shows pressure
  high: vec4f,    // other corner, 1 if it stands on the road
  time: vec4f,    // cells the air has moved since the last frame, seed, cells it has moved in total, 1 for a sheet
}
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var<storage, read> field: array<vec4f>;

fn cell(c: vec3i) -> vec4f {
  let size = vec3i(view.box.xyz);
  let q = clamp(c, vec3i(0), size - 1);
  return field[u32(q.x + size.x * (q.y + size.y * q.z))];
}
/** Speed and pressure between cells. Cells of the body count as still air for speed and don't count for pressure. */
fn sample(at: vec3f) -> vec4f {
  let p = at - 0.5; let base = floor(p); let t = p - base;
  var speed = vec3f(0.0); var pressure = 0.0; var weight = 1e-6;
  for (var i = 0; i < 8; i++) {
    let o = vec3i(i & 1, (i >> 1) & 1, i >> 2);
    let v = cell(vec3i(base) + o);
    let w = mix(1.0 - t.x, t.x, f32(o.x)) * mix(1.0 - t.y, t.y, f32(o.y)) * mix(1.0 - t.z, t.z, f32(o.z));
    if (v.w > ${SOLID + 1}.0) { speed += v.xyz * w; pressure += v.w * w; weight += w; }
  }
  return vec4f(speed, pressure / weight);
}
/** One scale for both: slow air presses (warm), fast air sucks (blue). 0 is the undisturbed wind. */
fn tint(cp: f32) -> vec3f {
  let calm = vec3f(0.80, 0.83, 0.85);
  let warm = mix(calm, vec3f(1.0, 0.36, 0.10), smoothstep(0.05, 0.95, cp));
  return mix(warm, vec3f(0.10, 0.45, 1.0), smoothstep(0.05, 1.1, -cp));
}
fn hash(n: u32) -> f32 {
  var x = n * 747796405u + 2891336453u;
  x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
  return f32((x >> 22u) ^ x) / 4294967295.0;
}`;

const MOVE = /* wgsl */ `
${COMMON}
@group(0) @binding(2) var<storage, read_write> smoke: array<vec4f>;
@compute @workgroup_size(64)
fn drift(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= ${PARTICLES}u) { return; }
  var p = smoke[id.x];
  let dt = view.time.x / view.box.w;
  let first = sample(p.xyz).xyz;
  let v = sample(p.xyz + first * dt * 0.5).xyz;
  // Every particle has its turn at the nozzle once per round, so the smoke comes out evenly. Until then it may wait
  // outside, and what is still going round behind the body by that time goes.
  let round = view.box.x * 1.5;
  let left = any(p.xyz < vec3f(0.5)) || any(p.xyz > view.box.xyz - 1.5);
  p = select(vec4f(p.xyz + v * dt, p.w + view.time.x), vec4f(-9.0, -9.0, -9.0, p.w + view.time.x), left);
  if (p.w > round) {
    let r = id.x * 4u + u32(view.time.y) * 9781u;
    let middle = (view.low.yz + view.high.yz) * 0.5;
    let half = (view.high.yz - view.low.yz) * 0.5;
    // Lines come out of five upright rakes, most of them in the middle.
    let rows = 15.0;
    var y = (floor(hash(r) * rows) + 0.5) / rows * 2.0 - 1.0;
    var z = (floor(hash(r + 1u) * 5.0) - 2.0) / 2.0 * 0.92;
    if (hash(r + 2u) < 0.25) { z = 0.0; }
    if (view.time.w > 0.5) { y = hash(r) * 2.0 - 1.0; z = 0.0; }
    var at = middle + vec2f(y, z) * half * vec2f(1.35, 1.25);
    if (view.high.w > 0.5) { at.x = mix(2.0, view.high.y + half.x * 0.5, y * 0.5 + 0.5); }
    let a = hash(r + 3u) * 6.2832; let b = sqrt(hash(r + 5u)) * 0.22;
    p = vec4f(1.0 + hash(r + 7u) * view.time.x, at.x + cos(a) * b, at.y + sin(a) * b, p.w - round);
  }
  smoke[id.x] = p;
}`;

const DRAW = /* wgsl */ `
${COMMON}
@group(0) @binding(2) var<storage, read> smoke: array<vec4f>;

struct Body { @builtin(position) pos: vec4f, @location(0) at: vec3f, @location(1) normal: vec3f }
@vertex fn bodyVertex(@location(0) at: vec3f, @location(1) normal: vec3f) -> Body {
  return Body(view.matrix * vec4f(at, 1.0), at, normal);
}
@fragment fn bodyColour(b: Body, @builtin(front_facing) front: bool) -> @location(0) vec4f {
  let look = normalize(view.eye.xyz - b.at);
  var n = normalize(b.normal);
  if (dot(n, look) < 0.0) { n = -n; }
  var base = vec3f(0.62, 0.65, 0.67);
  if (view.low.w > 0.5) {
    // The first cell on the wall is noisy, so look a little further out as well.
    let p = 0.5 * (sample(b.at + n * 1.1).w + sample(b.at + n * 2.0).w);
    base = tint(p / 1.5 / (view.box.w * view.box.w));
  }
  let key = max(dot(n, normalize(vec3f(-0.45, 0.8, 0.5))), 0.0);
  let fill = max(dot(n, normalize(vec3f(0.6, 0.25, -0.7))), 0.0);
  let sky = 0.5 + 0.5 * n.y;
  let edge = pow(1.0 - max(dot(n, look), 0.0), 3.0);
  let shine = pow(max(dot(n, normalize(look + normalize(vec3f(-0.45, 0.8, 0.5)))), 0.0), 50.0) * 0.22;
  let near = select(1.0, smoothstep(-2.0, 7.0, b.at.y - 1.0) * 0.5 + 0.5, view.high.w > 0.5);
  let c = base * base * (0.16 + 0.2 * sky + 0.85 * key + 0.16 * fill) * near + vec3f(shine) + edge * vec3f(0.05, 0.07, 0.09);
  return vec4f(sqrt(c), 1.0);
}
@vertex fn shadowVertex(@location(0) at: vec3f) -> @builtin(position) vec4f {
  let flat = vec3f(at.x + (at.y - 1.0) * 0.18, 1.01, at.z - (at.y - 1.0) * 0.2);
  return view.matrix * vec4f(flat, 1.0);
}
@fragment fn shadowColour() -> @location(0) vec4f { return vec4f(0.0, 0.0, 0.0, 0.42); }

struct Road { @builtin(position) pos: vec4f, @location(0) at: vec2f }
@vertex fn roadVertex(@builtin(vertex_index) i: u32) -> Road {
  let corner = vec2f(f32(i & 1u), f32(i >> 1u)) * 2.0 - 1.0;
  let at = view.box.xz * 0.5 + corner * view.box.x * 1.6;
  return Road(view.matrix * vec4f(at.x, 1.0, at.y, 1.0), at);
}
@fragment fn roadColour(r: Road) -> @location(0) vec4f {
  let step = view.box.x / 16.0;
  let moved = vec2f(r.at.x - view.time.z, r.at.y - view.box.z * 0.5) / step;
  let line = abs(fract(moved - 0.5) - 0.5) / fwidth(moved);
  let grid = 1.0 - min(min(line.x, line.y), 1.0);
  let away = length((r.at - view.box.xz * vec2f(0.42, 0.5)) / view.box.x);
  let fade = 1.0 - smoothstep(0.25, 1.05, away);
  return vec4f(mix(vec3f(0.075, 0.09, 0.1), vec3f(0.3, 0.36, 0.4), grid * 0.55), fade * 0.92);
}

struct Puff { @builtin(position) pos: vec4f, @location(0) uv: vec2f, @location(1) colour: vec4f }
@vertex fn smokeVertex(@builtin(vertex_index) i: u32, @builtin(instance_index) k: u32) -> Puff {
  let p = smoke[k];
  let v = sample(p.xyz);
  let speed = length(v.xyz) / view.box.w;
  let look = normalize(view.eye.xyz - p.xyz);
  let along = normalize(v.xyz + vec3f(1e-5, 0.0, 0.0));
  let across = normalize(cross(along, look));
  let corner = vec2f(f32(i & 1u), f32(i >> 1u)) * 2.0 - 1.0;
  let size = 0.2 * view.box.x / 256.0;
  let at = p.xyz + along * corner.x * size * (1.0 + 2.2 * speed) + across * corner.y * size;
  let shown = smoothstep(0.0, 6.0, p.x) * smoothstep(0.0, view.box.x * 0.12, view.box.x - p.x);
  // Undisturbed air stays faint, so that the places where something happens stand out.
  let cp = 1.0 - speed * speed;
  let busy = smoothstep(0.04, 0.6, abs(cp));
  return Puff(view.matrix * vec4f(at, 1.0), corner, vec4f(mix(tint(cp), vec3f(1.0), 0.12), mix(0.085, 0.34, busy) * shown));
}
@fragment fn smokeColour(p: Puff) -> @location(0) vec4f {
  let r = dot(p.uv, p.uv);
  let a = p.colour.a * (1.0 - smoothstep(0.1, 1.0, r));
  return vec4f(p.colour.rgb * a, a * 0.85);
}

struct Slice { @builtin(position) pos: vec4f, @location(0) at: vec3f }
@vertex fn sliceVertex(@builtin(vertex_index) i: u32) -> Slice {
  let corner = vec2f(f32(i & 1u), f32(i >> 1u));
  let at = vec3f(corner.x * view.box.x, 1.0 + corner.y * (view.box.y - 2.0), view.box.z * 0.5);
  return Slice(view.matrix * vec4f(at, 1.0), at);
}
@fragment fn sliceColour(s: Slice) -> @location(0) vec4f {
  let v = length(sample(s.at).xyz) / view.box.w;
  let edge = smoothstep(0.0, 0.12, s.at.x / view.box.x) * smoothstep(0.0, 0.2, 1.0 - s.at.x / view.box.x) * smoothstep(0.0, 0.25, 1.0 - s.at.y / view.box.y);
  return vec4f(tint(1.0 - v * v) * 0.8, edge * (0.18 + 0.6 * smoothstep(0.02, 0.5, abs(1.0 - v * v))));
}`;

/** Column-major view and projection in one. */
function matrix(c: Camera, aspect: number): { matrix: Float32Array; eye: Vec } {
  const cp = Math.cos(c.pitch), sp = Math.sin(c.pitch), cy = Math.cos(c.yaw), sy = Math.sin(c.yaw);
  const back: Vec = [sy * cp, sp, cy * cp], right: Vec = [cy, 0, -sy];
  const up: Vec = [back[1] * right[2] - back[2] * right[1], back[2] * right[0] - back[0] * right[2], back[0] * right[1] - back[1] * right[0]];
  const eye = c.target.map((v, i) => v + back[i]! * c.distance) as Vec;
  const dot = (a: Vec): number => -(a[0] * eye[0] + a[1] * eye[1] + a[2] * eye[2]);
  const fov = 1 / Math.tan((26 * Math.PI) / 360), near = c.distance * 0.05, far = c.distance * 8;
  // A tall window looks from the width instead, so that the body still fits.
  const fy = aspect > 1.25 ? fov : (fov * aspect) / 1.25, fx = fy / aspect, a = far / (near - far), b = near * a;
  return {
    eye,
    matrix: new Float32Array([
      right[0] * fx, up[0] * fy, back[0] * a, -back[0], right[1] * fx, up[1] * fy, back[1] * a, -back[1],
      right[2] * fx, up[2] * fy, back[2] * a, -back[2], dot(right) * fx, dot(up) * fy, dot(back) * a + b, -dot(back),
    ]),
  };
}

export class Scene {
  private device: GPUDevice;
  private context: GPUCanvasContext;
  private uniform: GPUBuffer;
  private smoke: GPUBuffer;
  private pipes: Record<'body' | 'shadow' | 'road' | 'smoke' | 'slice', GPURenderPipeline>;
  private move: GPUComputePipeline;
  private layout: { draw: GPUBindGroupLayout; move: GPUBindGroupLayout };
  private targets?: { colour: GPUTexture; depth: GPUTexture };
  private body?: { points: GPUBuffer; normals: GPUBuffer; count: number; low: Vec; high: Vec };
  private groups?: { draw: GPUBindGroup; move: GPUBindGroup };
  private tunnel?: Tunnel;
  private travelled = 0;
  private frame = 0;

  constructor(device: GPUDevice, canvas: HTMLCanvasElement, format: GPUTextureFormat) {
    this.device = device;
    this.context = canvas.getContext('webgpu')!;
    this.context.configure({ device, format, alphaMode: 'opaque' });
    this.uniform = device.createBuffer({ size: 144, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.smoke = device.createBuffer({ size: PARTICLES * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const V = GPUShaderStage.VERTEX, F = GPUShaderStage.FRAGMENT, C = GPUShaderStage.COMPUTE;
    const layout = (a: number, kind: GPUBufferBindingType): GPUBindGroupLayout => device.createBindGroupLayout({ entries: [
      { binding: 0, visibility: a, buffer: { type: 'uniform' } }, { binding: 1, visibility: a, buffer: { type: 'read-only-storage' } },
      { binding: 2, visibility: a === C ? C : V, buffer: { type: kind } },
    ] });
    this.layout = { draw: layout(V | F, 'read-only-storage'), move: layout(C, 'storage') };
    const module = device.createShaderModule({ code: DRAW });
    const over: GPUBlendState = { color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha' }, alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' } };
    const glow: GPUBlendState = { color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' }, alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' } };
    const pipe = (name: string, blend: GPUBlendState | undefined, write: boolean, strip: boolean, slots: number): GPURenderPipeline => device.createRenderPipeline({
      layout: device.createPipelineLayout({ bindGroupLayouts: [this.layout.draw] }),
      vertex: { module, entryPoint: name + 'Vertex', buffers: Array.from({ length: slots }, (_, i) => ({ arrayStride: 12, attributes: [{ shaderLocation: i, offset: 0, format: 'float32x3' as const }] })) },
      fragment: { module, entryPoint: name + 'Colour', targets: [{ format, ...(blend ? { blend } : {}) }] },
      primitive: { topology: strip ? 'triangle-strip' : 'triangle-list' },
      depthStencil: { format: 'depth24plus', depthWriteEnabled: write, depthCompare: name === 'shadow' ? 'less' : 'less-equal' },
      multisample: { count: 4 },
    });
    this.pipes = {
      body: pipe('body', undefined, true, false, 2), shadow: pipe('shadow', over, true, false, 1), road: pipe('road', over, true, true, 0),
      smoke: pipe('smoke', glow, false, true, 0), slice: pipe('slice', over, false, true, 0),
    };
    this.move = device.createComputePipeline({
      layout: device.createPipelineLayout({ bindGroupLayouts: [this.layout.move] }), compute: { module: device.createShaderModule({ code: MOVE }) },
    });
  }

  /** Shows another body in another tunnel. */
  show(tunnel: Tunnel, mesh: Mesh): void {
    this.tunnel = tunnel;
    this.body?.points.destroy();
    this.body?.normals.destroy();
    const buffer = (data: Mesh): GPUBuffer => {
      const b = this.device.createBuffer({ size: data.byteLength, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
      this.device.queue.writeBuffer(b, 0, data);
      return b;
    };
    const { min, max } = bounds(mesh);
    this.body = { points: buffer(mesh), normals: buffer(normals(mesh)), count: mesh.length / 3, low: min, high: max };
    const group = (layout: GPUBindGroupLayout): GPUBindGroup => this.device.createBindGroup({
      layout, entries: [this.uniform, tunnel.field, this.smoke].map((b, binding) => ({ binding, resource: { buffer: b } })),
    });
    this.groups = { draw: group(this.layout.draw), move: group(this.layout.move) };
    this.clearSmoke();
  }

  /** Spreads the particles over time so that the nozzles start one after another. */
  clearSmoke(): void {
    const start = new Float32Array(PARTICLES * 4);
    const round = this.tunnel!.grid.nx * 1.5;
    for (let i = 0; i < PARTICLES; i++) start.set([-9, -9, -9, round * Math.random()], i * 4);
    this.device.queue.writeBuffer(this.smoke, 0, start);
  }

  private kind: Look['smoke'] = 'lines';
  clearSmokeIfChanged(kind: Look['smoke']): void {
    if (kind !== this.kind && kind !== 'off') { this.kind = kind; this.clearSmoke(); }
  }

  draw(encoder: GPUCommandEncoder, camera: Camera, look: Look, moved: number): void {
    const t = this.tunnel, body = this.body, groups = this.groups;
    if (!t || !body || !groups) return;
    const texture = this.context.getCurrentTexture(), { width, height } = texture;
    if (this.targets?.colour.width !== width || this.targets.colour.height !== height) {
      this.targets?.colour.destroy();
      this.targets?.depth.destroy();
      const make = (format: GPUTextureFormat): GPUTexture => this.device.createTexture({ size: [width, height], format, sampleCount: 4, usage: GPUTextureUsage.RENDER_ATTACHMENT });
      this.targets = { colour: make(texture.format), depth: make('depth24plus') };
    }
    this.travelled = (this.travelled + moved) % (t.grid.nx / 16);
    const m = matrix(camera, width / height);
    const { nx, ny, nz } = t.grid;
    this.device.queue.writeBuffer(this.uniform, 0, new Float32Array([
      ...m.matrix, ...m.eye, 0, nx, ny, nz, t.flow.speed, ...body.low, +look.pressure, ...body.high, +look.ground, moved, ++this.frame % 65536, this.travelled, +(look.smoke === 'sheet'),
    ]));
    if (moved > 0) {
      const pass = encoder.beginComputePass();
      pass.setPipeline(this.move);
      pass.setBindGroup(0, groups.move);
      pass.dispatchWorkgroups(Math.ceil(PARTICLES / 64));
      pass.end();
    }
    const pass = encoder.beginRenderPass({
      colorAttachments: [{ view: this.targets.colour.createView(), resolveTarget: texture.createView(), clearValue: { r: 0.052, g: 0.062, b: 0.07, a: 1 }, loadOp: 'clear', storeOp: 'discard' }],
      depthStencilAttachment: { view: this.targets.depth.createView(), depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'discard' },
    });
    pass.setBindGroup(0, groups.draw);
    if (look.ground) {
      pass.setPipeline(this.pipes.road);
      pass.draw(4);
      pass.setPipeline(this.pipes.shadow);
      pass.setVertexBuffer(0, body.points);
      pass.draw(body.count);
    }
    pass.setPipeline(this.pipes.body);
    pass.setVertexBuffer(0, body.points);
    pass.setVertexBuffer(1, body.normals);
    pass.draw(body.count);
    if (look.slice) { pass.setPipeline(this.pipes.slice); pass.draw(4); }
    if (look.smoke !== 'off') { pass.setPipeline(this.pipes.smoke); pass.draw(4, PARTICLES); }
    pass.end();
  }
}
