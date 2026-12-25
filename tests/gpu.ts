// WebGPU inside Node, the same implementation (Dawn) that Chrome has.
import { create, globals } from 'webgpu';
import { openDevice, Tunnel } from '../src/tunnel.ts';

Object.assign(globalThis, globals);
let device: Promise<GPUDevice> | undefined;
let keep: GPU;
export const open = (): Promise<GPUDevice> => (device ??= openDevice((keep = create([]))).then((d) => {
  d.addEventListener('uncapturederror', (e) => { throw (e as GPUUncapturedErrorEvent).error; });
  return d;
}));
export const close = async (): Promise<void> => { (await device)?.destroy(); device = undefined; void keep; };

export async function read(t: Tunnel): Promise<Float32Array> {
  const out = t.device.createBuffer({ size: t.field.size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const encoder = t.device.createCommandEncoder();
  encoder.copyBufferToBuffer(t.field, 0, out, 0, t.field.size);
  t.device.queue.submit([encoder.finish()]);
  await out.mapAsync(GPUMapMode.READ);
  const copy = new Float32Array(out.getMappedRange().slice(0));
  out.destroy();
  return copy;
}

/** Runs the tunnel and averages the force over the second part. */
export async function average(t: Tunnel, settle: number, collect: number): Promise<{ drag: number; lift: number; side: number; swing: number }> {
  const batch = 40;
  const list: number[][] = [];
  while (t.steps < settle + collect) {
    const encoder = t.device.createCommandEncoder();
    t.run(encoder, batch);
    const get = t.steps > settle ? t.measure(encoder) : null;
    t.device.queue.submit([encoder.finish()]);
    if (get) { const f = await get(); list.push([f.drag, f.lift, f.side].map((v) => t.coefficient(v))); }
    else await t.device.queue.onSubmittedWorkDone();
  }
  const mean = (a: number): number => list.reduce((s, v) => s + v[a]!, 0) / list.length;
  const drag = mean(0);
  return { drag, lift: mean(1), side: mean(2), swing: Math.sqrt(list.reduce((s, v) => s + (v[0]! - drag) ** 2, 0) / list.length) };
}
