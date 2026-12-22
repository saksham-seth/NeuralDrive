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
    objects.push({ ...(u < .5 ? o : p), box: o.box.map((v, k) => mix(v, p.box[k], u)), x: mix(o.x, p.x, u), z: mix(o.z, p.z, u), at: o.at && p.at && o.at.map((v, k) => mix(v, p.at[k], u)) });
  }
  if (u >= .5) objects.push(...later.values());
  return { ...near, objects, sides: a.sides && b.sides ? a.sides.map((v, k) => mix(v, b.sides[k], u)) : near.sides };
}

const median = v => { const s = v.filter(x => x != null).sort((a, b) => a - b); return s[s.length >> 1]; };
const HOLD = .5;       // seconds a number stays on screen before it is updated
const PLAIN = [-5.4, 5.4, -5.4, 5.4];

/** The road's edges in one frame: left and right, 10 to 20 m ahead and then 20 to 35 m; null where it was not seen. */
const sides = ({ road }) => [[10, 20, 1], [10, 20, 2], [20, 35, 1], [20, 35, 2]].map(([from, to, k]) => median(road.filter(r => r[0] >= from && r[0] <= to).map(r => r[k])) ?? null);
/** Kept to a sane width, and to a bend that can be drawn with straight edges. */
const sane = ([l, r, fl, fr]) => { l = Math.max(-11, Math.min(-3, l)); r = Math.min(11, Math.max(3, r)); return [l, r, Math.max(l - 2, Math.min(l + 2, fl)), Math.max(r - 2, Math.min(r + 2, fr))]; };

export class Clip {
  constructor(data) {
    Object.assign(this, data);
    this.dt = this.stride / this.fps;                    // seconds between processed frames
    if (this.frames.length) this.settle();
  }

  /**
   * The estimates move a little in every frame. For a finished clip, what is drawn from them is calmed
   * down: a road that follows the real one over seconds, one camera and one hood per clip, and smoothed
   * places for the vehicles in 3D. The warning, the boxes and the distances are the pipeline's own.
   */
  settle() {
    const { frames, dt } = this, late = frames.slice(frames.length >> 1), near = Math.round(HOLD / dt);
    this.hood = median(frames.map(f => f.hood)) ?? null;
    this.cam = Object.fromEntries(Object.keys(frames[0].cam).map(k => [k, median(late.map(f => f.cam[k]))]));

    // Edges: the median of the 3 s around a frame drops a passing car or side street, a 2 s average rounds off the steps
    const seen = frames.map(sides), window = (list, i, s) => list.slice(Math.max(0, i - Math.round(s / dt)), i + Math.round(s / dt) + 1);
    const steady = frames.map((_, i) => PLAIN.map((d, k) => median(window(seen, i, 1.5).map(e => e[k])) ?? median(seen.map(e => e[k])) ?? d));
    frames.forEach((f, i) => { const w = window(steady, i, 1); f.sides = sane(PLAIN.map((_, k) => w.reduce((s, e) => s + e[k], 0) / w.length)); });

    const tracks = new Map();
    frames.forEach((f, i) => { for (const o of f.objects) if (o.z != null && !o.bound) (tracks.get(o.id) ?? tracks.set(o.id, []).get(o.id)).push([i, o]); });
    for (const seen of tracks.values()) {
      const whole = seen[0][0] > 0 && seen.at(-1)[0] < frames.length - 1;
      if (whole && seen.length < near) continue;           // a glimpse: too short to place
      for (const [i, o] of seen) {
        const around = seen.filter(([j]) => Math.abs(j - i) <= near).map(([, p]) => p);
        o.at = ['x', 'z'].map(k => around.reduce((s, p) => s + p[k], 0) / around.length);
      }
    }

    // While all is clear, the vehicle ahead is the one that was ahead for most of the second around it
    const ahead = frames.map((f, i) => {
      if (f.level !== 'clear') return f.lead;
      const votes = new Map();
      for (const g of frames.slice(Math.max(0, i - near), i + near + 1)) votes.set(g.lead?.id, (votes.get(g.lead?.id) ?? 0) + 1);
      const [id] = [...votes].sort((a, b) => b[1] - a[1])[0], o = f.objects.find(p => p.id === id && p.z != null);
      return o ? { id, cls: o.cls, z: o.z, ttc: null } : null;
    });
    let shown = null, since = 0;
    frames.forEach((f, i) => {
      f.lead = ahead[i];
      const same = shown && f.lead?.id === shown.lead?.id && f.level === shown.level;
      if (!same || i - since >= near) { shown = { level: f.level, lead: f.lead }; since = i; }
      f.shown = shown.lead;                                // the numbers on screen, updated twice a second
    });
  }
  /** The next frame of a clip that is still being analysed: the road eases towards what was just seen. */
  add(frame) {
    const last = this.frames.at(-1)?.sides ?? PLAIN, now = sides(frame);
    frame.sides = sane(last.map((v, k) => v + .06 * ((now[k] ?? v) - v)));
    this.frames.push(frame);
  }
  get duration() { return Math.max(this.frames.length - 1, 1) * this.dt; }
  at(t) {
    const p = Math.min(Math.max(t / this.dt, 0), this.frames.length - 1), i = Math.floor(p), u = p - i;
    const a = this.frames[i], b = this.frames[i + 1];
    return !b || u < .02 ? a : between(a, b, u);
  }
  /** The clip as stretches of one level: [{level, from, to}], in seconds. */
  levels() {
    const out = [];
    this.frames.forEach(({ level }, i) => {
      const last = out.at(-1), to = Math.min(i + 1, Math.max(this.frames.length - 1, 1)) * this.dt;
      if (last?.level === level) last.to = to; else out.push({ level, from: i * this.dt, to });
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
