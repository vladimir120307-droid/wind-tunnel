// The simulation on the GPU: buffers, steps and the force on the body.
import { cells, frontalArea, Q, type Flow, type Grid, type Links } from './lattice.ts';
import { FORCE_SCALE, forceShader, startShader, stepShader, wallShader } from './shaders.ts';

export interface Force { step: number; drag: number; lift: number; side: number }

/** Asks for the big buffers this needs. The defaults stop at 128 MB. */
export async function openDevice(gpu: GPU): Promise<GPUDevice> {
  const adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) throw new Error('No graphics card that WebGPU can use');
  const { maxBufferSize, maxStorageBufferBindingSize } = adapter.limits;
  return adapter.requestDevice({ requiredLimits: { maxBufferSize, maxStorageBufferBindingSize } });
}

export const fits = (device: GPUDevice, g: Grid): boolean =>
  cells(g) * Q * 4 <= Math.min(device.limits.maxBufferSize, device.limits.maxStorageBufferBindingSize);

type Pipes = Record<'start' | 'step' | 'save' | 'wall' | 'force', GPUComputePipeline>;

export class Tunnel {
  readonly device: GPUDevice;
  readonly grid: Grid;
  readonly flow: Flow;
  readonly area: number;
  /** Speed (x, y, z) and pressure for every cell, as of the last run. */
  readonly field: GPUBuffer;
  steps = 0;
  private buffers: GPUBuffer[] = [];
  private groups: { step: GPUBindGroup[]; save: GPUBindGroup[]; wall: GPUBindGroup[]; force: GPUBindGroup[] };
  private free: GPUBuffer[] = [];
  private total: GPUBuffer;
  private links: number;
  private gone = false;
  private info: GPUBuffer[];
  private pipes: Pipes;

  private constructor(device: GPUDevice, grid: Grid, flow: Flow, solid: Uint8Array, links: Links, pipes: Pipes) {
    this.device = device; this.grid = grid; this.flow = flow; this.pipes = pipes;
    const N = cells(grid);
    const make = (size: number, usage: number): GPUBuffer => {
      const b = device.createBuffer({ size, usage });
      this.buffers.push(b);
      return b;
    };
    const fill = (data: Uint32Array<ArrayBuffer>, usage: number): GPUBuffer => {
      const b = make(Math.max(16, data.byteLength), usage | GPUBufferUsage.COPY_DST);
      device.queue.writeBuffer(b, 0, data);
      return b;
    };
    const S = GPUBufferUsage.STORAGE;
    const pop = make(N * Q * 4, S);
    this.field = make(N * 16, S | GPUBufferUsage.COPY_SRC);
    const bits = new Uint32Array(Math.ceil(N / 32));
    for (let n = 0; n < N; n++) if (solid[n]) bits[n >> 5]! |= 1 << (n & 31);
    const body = fill(bits, S);
    this.links = links.count;
    this.area = frontalArea(grid, solid);
    const walls = fill(links.data, S);
    this.total = make(16, S | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST);
    for (let i = 0; i < 3; i++) this.free.push(make(16, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ));

    const params = [0, 1].map((odd) => {
      const b = new ArrayBuffer(16);
      new Float32Array(b).set([flow.speed, 3 * flow.viscosity + 0.5, flow.smagorinsky ** 2]);
      new Uint32Array(b)[3] = odd;
      return fill(new Uint32Array(b), GPUBufferUsage.UNIFORM);
    });
    const info = this.info = [0, 1].map((odd) => {
      const b = new Uint32Array([links.count, odd, 0, 0]);
      new Float32Array(b.buffer)[2] = flow.slip;
      return fill(b, GPUBufferUsage.UNIFORM);
    });
    const group = (pipe: GPUComputePipeline, ...list: GPUBuffer[]): GPUBindGroup => device.createBindGroup({
      layout: pipe.getBindGroupLayout(0), entries: list.map((buffer, binding) => ({ binding, resource: { buffer } })),
    });
    this.groups = {
      step: params.map((p) => group(pipes.step, p, pop, body)),
      save: params.map((p) => group(pipes.save, p, pop, body, this.field)),
      wall: info.map((i) => group(pipes.wall, i, pop, walls)),
      force: info.map((i) => group(pipes.force, i, pop, walls, this.total)),
    };
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipes.start);
    pass.setBindGroup(0, group(pipes.start, params[0]!, pop, body, this.field));
    pass.dispatchWorkgroups(grid.nx / 64, grid.ny, grid.nz);
    pass.end();
    device.queue.submit([encoder.finish()]);
  }

  static async create(device: GPUDevice, grid: Grid, flow: Flow, solid: Uint8Array, links: Links): Promise<Tunnel> {
    if (grid.nx % 64) throw new Error('The length of the box has to be a multiple of 64 cells');
    if (!fits(device, grid)) throw new Error('This graphics card has no room for so many cells');
    const pipe = (code: string): Promise<GPUComputePipeline> =>
      device.createComputePipelineAsync({ layout: 'auto', compute: { module: device.createShaderModule({ code }) } });
    const [start, step, save, wall, force] = await Promise.all(
      [startShader(grid), stepShader(grid, false), stepShader(grid, true), wallShader(grid), forceShader(grid)].map(pipe),
    );
    return new Tunnel(device, grid, flow, solid, links, { start: start!, step: step!, save: save!, wall: wall!, force: force! });
  }

  private get wallGroups(): number { return Math.max(1, Math.ceil(this.links / 1024)); }

  /** Records steps. The last one also saves the field for the pictures. */
  run(encoder: GPUCommandEncoder, count: number): void {
    const { nx, ny, nz } = this.grid;
    const pass = encoder.beginComputePass();
    for (let i = 0; i < count; i++) {
      const kind = i === count - 1 ? 'save' : 'step', odd = this.steps++ & 1;
      pass.setPipeline(this.pipes[kind]);
      pass.setBindGroup(0, this.groups[kind][odd]!);
      pass.dispatchWorkgroups(nx / 64, ny, nz);
      pass.setPipeline(this.pipes.wall);
      pass.setBindGroup(0, this.groups.wall[odd]!);
      pass.dispatchWorkgroups(this.wallGroups);
    }
    pass.end();
  }

  /** Records a measurement of the force and returns a function to call once the commands are submitted. */
  measure(encoder: GPUCommandEncoder): (() => Promise<Force>) | null {
    const out = this.free.pop();
    if (!out || !this.steps) { if (out) this.free.push(out); return null; }
    const step = this.steps;
    encoder.clearBuffer(this.total);
    const pass = encoder.beginComputePass();
    pass.setPipeline(this.pipes.force);
    pass.setBindGroup(0, this.groups.force[(step - 1) & 1]!);
    pass.dispatchWorkgroups(this.wallGroups);
    pass.end();
    encoder.copyBufferToBuffer(this.total, 0, out, 0, 16);
    return async () => {
      await out.mapAsync(GPUMapMode.READ);
      const [x, y, z] = Array.from(new Int32Array(out.getMappedRange().slice(0, 12)), (v) => v / FORCE_SCALE);
      out.unmap();
      if (!this.gone) this.free.push(out);
      return { step, drag: x!, lift: y!, side: z! };
    };
  }

  /** Force to coefficient: divided by the push of the wind on the frontal area. */
  coefficient(force: number): number {
    return force / (0.5 * this.flow.speed ** 2 * this.area);
  }

  /** How many times the air has crossed the whole box. */
  get passes(): number { return (this.steps * this.flow.speed) / this.grid.nx; }

  /** Changes how the air holds on to the surface while the wind blows. */
  setSlip(slip: number): void {
    this.flow.slip = slip;
    for (const b of this.info) this.device.queue.writeBuffer(b, 8, new Float32Array([slip]));
  }

  destroy(): void {
    this.gone = true;
    for (const b of this.buffers) b.destroy();
  }
}
