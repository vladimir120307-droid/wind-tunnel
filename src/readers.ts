// STL, OBJ and 3MF. All of them end up as a list of triangles.
import { strFromU8, unzipSync } from 'fflate';
import type { Mesh, Turn, Vec } from './mesh.ts';

export function readModel(name: string, data: Uint8Array): Mesh {
  const kind = name.toLowerCase().split('.').pop();
  const mesh = kind === 'obj' ? readObj(strFromU8(data)) : kind === '3mf' ? read3mf(data) : readStl(data);
  if (mesh.length === 0) throw new Error('There are no triangles in this file');
  for (const v of mesh) if (!Number.isFinite(v)) throw new Error('This file has broken numbers in it');
  return mesh;
}

export function readStl(data: Uint8Array): Mesh {
  const view = new DataView(data.buffer, data.byteOffset, data.byteLength);
  // Some binary files start with the word "solid" too, so the length decides.
  const count = data.length >= 84 ? view.getUint32(80, true) : 0;
  if (count > 0 && data.length >= 84 + count * 50) {
    const out = new Float32Array(count * 9);
    for (let t = 0; t < count; t++) for (let i = 0; i < 9; i++) out[t * 9 + i] = view.getFloat32(84 + t * 50 + 12 + i * 4, true);
    return out;
  }
  const text = strFromU8(data);
  if (!/^\s*solid/i.test(text)) throw new Error('This is not an STL file');
  const out: number[] = [];
  for (const m of text.matchAll(/vertex\s+(\S+)\s+(\S+)\s+(\S+)/gi)) out.push(+m[1]!, +m[2]!, +m[3]!);
  return new Float32Array(out.slice(0, out.length - (out.length % 9)));
}

export function readObj(text: string): Mesh {
  const points: Vec[] = [];
  const out: number[] = [];
  for (const line of text.split('\n')) {
    const part = line.trim().split(/\s+/);
    if (part[0] === 'v') points.push([+part[1]!, +part[2]!, +part[3]!]);
    else if (part[0] === 'f') {
      const ids = part.slice(1).map((p) => { const i = parseInt(p, 10); return points[i < 0 ? points.length + i : i - 1]; });
      for (let i = 2; i < ids.length; i++) if (ids[0] && ids[i - 1] && ids[i]) out.push(...ids[0], ...ids[i - 1]!, ...ids[i]!);
    }
  }
  return new Float32Array(out);
}

/** 3MF keeps parts in objects, places them with matrices and may spread them over several files. */
export function read3mf(data: Uint8Array): Mesh {
  const files = unzipSync(data, { filter: (f) => f.name.toLowerCase().endsWith('.model') });
  const attr = (tag: string, name: string): string | undefined => new RegExp(`(?:^|\\s)(?:\\w+:)?${name}="([^"]*)"`).exec(tag)?.[1];
  type Move = { turn: Turn; to: Vec };
  const move = (text?: string): Move => {
    const v = (text ?? '1 0 0 0 1 0 0 0 1 0 0 0').trim().split(/\s+/).map(Number);
    return { turn: [[v[0]!, v[3]!, v[6]!], [v[1]!, v[4]!, v[7]!], [v[2]!, v[5]!, v[8]!]], to: [v[9]!, v[10]!, v[11]!] };
  };
  const apply = (m: Move, p: Vec): Vec => m.turn.map((r, i) => r[0] * p[0] + r[1] * p[1] + r[2] * p[2] + m.to[i]!) as Vec;
  const objects = new Map<string, { mesh: number[]; parts: { id: string; move: Move }[] }>();
  const builds: { id: string; move: Move }[] = [];
  const key = (path: string, id: string): string => path.replace(/^\//, '').toLowerCase() + '#' + id;
  for (const [path, bytes] of Object.entries(files)) {
    const xml = strFromU8(bytes);
    for (const o of xml.matchAll(/<object\b([^>]*)>([\s\S]*?)<\/object>/g)) {
      const points = [...o[2]!.matchAll(/<vertex\b([^>]*)>/g)].map((v) => ['x', 'y', 'z'].map((a) => Number(attr(v[1]!, a))) as Vec);
      const mesh: number[] = [];
      for (const t of o[2]!.matchAll(/<triangle\b([^>]*)>/g)) {
        for (const a of ['v1', 'v2', 'v3']) mesh.push(...(points[Number(attr(t[1]!, a))] ?? [NaN, NaN, NaN]));
      }
      const parts = [...o[2]!.matchAll(/<component\b([^>]*)>/g)].map((c) => ({ id: key(attr(c[1]!, 'path') ?? path, attr(c[1]!, 'objectid')!), move: move(attr(c[1]!, 'transform')) }));
      objects.set(key(path, attr(o[1]!, 'id')!), { mesh, parts });
    }
    for (const i of xml.matchAll(/<item\b([^>]*)>/g)) builds.push({ id: key(attr(i[1]!, 'path') ?? path, attr(i[1]!, 'objectid')!), move: move(attr(i[1]!, 'transform')) });
  }
  const out: number[] = [];
  const add = (id: string, moves: Move[], depth: number): void => {
    const o = objects.get(id);
    if (!o || depth > 8) return;
    for (let i = 0; i < o.mesh.length; i += 3) {
      let p: Vec = [o.mesh[i]!, o.mesh[i + 1]!, o.mesh[i + 2]!];
      for (const m of moves) p = apply(m, p);
      out.push(...p);
    }
    for (const c of o.parts) add(c.id, [c.move, ...moves], depth + 1);
  };
  for (const b of builds) add(b.id, [b.move], 0);
  return new Float32Array(out);
}
