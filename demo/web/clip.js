// One analysed clip: what the pipeline measured, at any time in the video.

const mix = (a, b, u) => (a == null || b == null ? (u < .5 ? a : b) : a + (b - a) * u);

/** Between two processed frames: positions are interpolated, everything else comes from the nearer one. */
function between(a, b, u) {
  const near = u < .5 ? a : b, later = new Map(b.objects.map(o => [o.id, o]));
  const objects = [];
  for (const o of a.objects) {
    const p = later.get(o.id);
    later.delete(o.id);
    if (!p) { if (u < .5) objects.push(o); continue; }
    objects.push({ ...(u < .5 ? o : p), box: o.box.map((v, k) => mix(v, p.box[k], u)), x: mix(o.x, p.x, u), z: mix(o.z, p.z, u) });
  }
  if (u >= .5) objects.push(...later.values());
  const lead = near.lead && a.lead?.id === b.lead?.id ? { ...near.lead, z: mix(a.lead.z, b.lead.z, u), ttc: mix(a.lead.ttc, b.lead.ttc, u) } : near.lead;
  const cam = Object.fromEntries(Object.keys(a.cam).map(k => [k, mix(a.cam[k], b.cam[k], u)]));
  const road = a.road.length === b.road.length ? a.road.map((r, i) => r.map((v, k) => mix(v, b.road[i][k], u))) : near.road;
  return { ...near, objects, lead, cam, road };
}

export class Clip {
  constructor(data) {
    Object.assign(this, data);
    this.dt = this.stride / this.fps;                    // seconds between processed frames
    // Our own hood takes a few frames to be found, but it was there from the start
    const found = this.frames.findIndex(f => f.hood != null);
    for (let i = 0; i < found; i++) this.frames[i].hood = this.frames[found].hood;
  }
  get duration() { return Math.max(this.frames.length - 1, 1) * this.dt; }
  at(t) {
    const p = Math.min(Math.max(t / this.dt, 0), this.frames.length - 1), i = Math.floor(p), u = p - i;
    const a = this.frames[i], b = this.frames[i + 1];
    return !b || u < .02 ? a : between(a, b, u);
  }
  /** Stretches at a raised level: [{level, from, to}], in seconds. */
  alerts() {
    const out = [];
    this.frames.forEach((f, i) => {
      if (f.level === 'clear') return;
      const last = out.at(-1), from = i * this.dt, to = from + this.dt;
      if (last && last.level === f.level && Math.abs(last.to - from) < this.dt / 2) last.to = to;
      else out.push({ level: f.level, from, to });
    });
    return out;
  }
}

export const COLOR = { clear: '#00694b', caution: '#ffc72c', warning: '#bf1e2e', ink: '#17191a' };
export const FONT = 'Overpass, "Helvetica Neue", Arial, sans-serif';
export const metres = z => `${z < 9.5 ? z.toFixed(1) : Math.round(z)} m`;

/** Size a canvas to its box at the screen's resolution; returns its context, scaled to CSS pixels. */
export function fit(canvas) {
  const r = Math.min(window.devicePixelRatio || 1, 2), w = canvas.clientWidth, h = canvas.clientHeight;
  if (canvas.width !== Math.round(w * r) || canvas.height !== Math.round(h * r)) {
    canvas.width = Math.round(w * r);
    canvas.height = Math.round(h * r);
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(r, 0, 0, r, 0, 0);
  ctx.clearRect(0, 0, w, h);
  return { ctx, w, h };
}
