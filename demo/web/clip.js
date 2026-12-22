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
  const next = new Map(b.things.map(o => [o.id, o])), things = a.things.map(o => {
    const p = next.get(o.id);
    next.delete(o.id);
    return p ? { ...o, x: mix(o.x, p.x, u), z: mix(o.z, p.z, u), turn: mix(o.turn, p.turn, u), alpha: mix(o.alpha, p.alpha, u) } : { ...o, alpha: o.alpha * (1 - u) };
  });
  for (const p of next.values()) things.push({ ...p, alpha: p.alpha * u });
  return { ...near, objects, things, sides: a.sides && b.sides ? a.sides.map((v, k) => mix(v, b.sides[k], u)) : near.sides };
}

const median = v => { const s = v.filter(x => x != null).sort((a, b) => a - b); return s[s.length >> 1]; };
const HOLD = .5;       // seconds a number stays on screen before it is updated
const PLAIN = [-5.4, 5.4, -5.4, 5.4];

/** The road's edges in one frame: left and right, 10 to 20 m ahead and then 20 to 35 m; null where it was not seen. */
const sides = ({ road }) => [[10, 20, 1], [10, 20, 2], [20, 35, 1], [20, 35, 2]].map(([from, to, k]) => median(road.filter(r => r[0] >= from && r[0] <= to).map(r => r[k])) ?? null);
/**
 * Kept to a sane width, the same all the way. A bend moves both edges to the same side, by as much as the one that
 * moves less; edges that move apart are a junction or a side road.
 */
const sane = ([l, r, fl, fr]) => {
  const [a, b] = [fl - l, fr - r], bend = a * b > 0 ? Math.sign(a) * Math.min(Math.abs(a), Math.abs(b), 2.5) : 0;
  l = Math.max(-9, Math.min(-3, l)); r = Math.min(9, Math.max(3, r));
  return [l, r, l + bend, r + bend];
};
/** How far the road has bent at a distance: 1 where the far edges are measured, 27 m ahead. */
export const bent = z => Math.max(0, z / 27) ** 2;

// ---- which vehicles are drawn, and where. A track is a list of [frame, object].

const clamp = v => Math.max(0, Math.min(1, v));
const placed = o => o.z != null && !o.bound;
/** Large and near enough to be worth a box on the video. */
/** A lens that bends the picture (models/lens.py): a point of the picture where a pinhole camera would have it, and back. */
const moved = (cam, u, v, stretch) => {
  const x = u - cam.cx, y = v - (cam.cy ?? 128), s = stretch((cam.bend ?? 0) * (x * x + y * y) / 65536);
  return [cam.cx + s * x, (cam.cy ?? 128) + s * y];
};
export const flatten = (cam, u, v) => moved(cam, u, v, k => 1 / Math.max(1 + k, .25));
export const distort = (cam, u, v) => moved(cam, u, v, k => 2 / (1 + Math.sqrt(Math.max(0, 1 - 4 * k))));

export const large = o => o.z != null && o.z < 60 && o.box[2] - o.box[0] > 5;
const most = values => { const n = new Map(); for (const v of values) n.set(v, (n.get(v) ?? 0) + 1); return [...n].sort((a, b) => b[1] - a[1])[0][0]; };
const MEMORY = 1.5;                  // seconds the tracker remembers a vehicle it cannot see
const BLINK = .35;                   // seconds without a detection that a box is drawn through
const STAY = { box: .5, road: .8, beside: 2.5 };   // shortest stay, in seconds, that is drawn: as a box, in 3D on our road, in 3D beside it
const EASE = .4;                     // seconds a vehicle takes to come in or go in 3D

/** The stays in a track: parts with no gap of more than `gap` frames. */
const stays = (track, gap) => track.reduce((out, p) => { if (out.length && p[0] - out.at(-1).at(-1)[0] <= gap + 1) out.at(-1).push(p); else out.push([p]); return out; }, []);
/** One entry for every frame of a stay, the missing ones interpolated by `join(a, b, u)`. */
const fill = (stay, join) => stay.flatMap(([i, a], k) => {
  const [j, b] = stay[k + 1] ?? [i + 1];
  return Array.from({ length: j - i }, (_, n) => [i + n, n ? join(a, b, n / (j - i)) : a]);
});
/** 1 close by, 0 where the drawn road has faded out. */
const visible = ({ x, z }) => clamp((52 - z) / 16) * clamp((17 - Math.abs(x)) / 3);
/** Metres outside the drawn road. */
const beside = ({ x, z }, [l, r, fl, fr]) => { const u = bent(z); return Math.max(mix(l, fl, u) - x, x - mix(r, fr, u)); };

// ---- which way a vehicle is turned, from the outline of its box: from behind it is about as wide as tall, from the side three times

const LONG = new Set(['car', 'truck', 'bus']), RIGHT = Math.PI / 2;
/** Width over height, unless the picture's edge cuts the box. */
const outline = ({ cls, box: [x0, y0, x1, y1] }) => LONG.has(cls) && x0 > 3 && x1 < 509 ? (x1 - x0) / Math.max(y1 - y0, 1) : null;
/** How far it is turned from the way we look at it. */
const seenTurned = shape => RIGHT * clamp((shape - 1.45) / 1.15);
const bearing = ({ x, z }) => Math.atan2(x, z + 2.2);
/** Its direction on the road, 0 = along it, positive = to the right. A small angle is the outline's error, and is drawn as 0. */
const direction = (p, shape, side) => { const a = bearing(p) + side * seenTurned(shape); return Math.sign(a) * RIGHT * clamp((Math.abs(a) - .52) / .7); };
/** What to draw a vehicle as: detectors call vans trucks too, and the measured height tells them apart. */
const shapeOf = (cls, height) => cls === 'truck' && height < 2.3 ? 'van' : cls;
const tall = (o, cam) => {
  const u = (o.box[0] + o.box[2]) / 2;
  return (flatten(cam, u, o.box[3])[1] - flatten(cam, u, o.box[1])[1]) * o.z / cam.f;
};
/** Whether two vehicles would be drawn inside each other. */
const collide = (a, b) => {
  const reach = ({ turn }) => [Math.abs(Math.cos(turn)) * .8 + Math.abs(Math.sin(turn)) * 2, Math.abs(Math.cos(turn)) * 2 + Math.abs(Math.sin(turn)) * .8];
  const [aw, al] = reach(a), [bw, bl] = reach(b);
  return Math.abs(a.x - b.x) < aw + bw && Math.abs(a.z + al - b.z - bl) < al + bl;
};

export class Clip {
  constructor(data) {
    Object.assign(this, data);
    this.dt = this.stride / this.fps;                    // seconds between processed frames
    if (this.frames.length) this.settle();
  }

  /**
   * The estimates move a little in every frame. For a finished clip, what is drawn from them is calmed
   * down: a road that follows the real one over seconds, one camera and one hood per clip, and vehicles
   * that do not blink. The warning, the distances and every detected box are the pipeline's own.
   */
  settle() {
    const { frames, dt } = this, late = frames.slice(frames.length >> 1), near = Math.round(HOLD / dt);
    this.hood = median(frames.map(f => f.hood)) ?? null;
    this.cam = Object.fromEntries(Object.keys(frames[0].cam).map(k => [k, median(late.map(f => f.cam[k]))]));

    // Edges: the median of the 3 s around a frame drops a passing car or side street, a 2 s average rounds off the steps
    const seen = frames.map(sides), window = (list, i, s) => list.slice(Math.max(0, i - Math.round(s / dt)), i + Math.round(s / dt) + 1);
    const steady = frames.map((_, i) => PLAIN.map((d, k) => median(window(seen, i, 1.5).map(e => e[k])) ?? median(seen.map(e => e[k])) ?? d));
    frames.forEach((f, i) => { const w = window(steady, i, 1); f.sides = sane(PLAIN.map((_, k) => w.reduce((s, e) => s + e[k], 0) / w.length)); });

    const tracks = new Map(), last = frames.length - 1;
    frames.forEach((f, i) => { f.things = []; for (const o of f.objects) (tracks.get(o.id) ?? tracks.set(o.id, []).get(o.id)).push([i, o]); });
    const warned = (i, id) => frames[i].level !== 'clear' && frames[i].lead?.id === id;
    const parts = [];
    for (const [id, track] of tracks) {
      this.boxes(track, id, warned, near, last);
      parts.push(...this.things(track.filter(([, o]) => placed(o)), id, warned, near, last));
    }

    // While all is clear, the vehicle ahead is the one that was ahead for most of the second around it,
    // unless another one, seen there more than twice, is much nearer: a car that crosses in front
    const ahead = frames.map((f, i) => {
      if (f.level !== 'clear') return f.lead;
      const votes = new Map();
      for (const g of frames.slice(Math.max(0, i - near), i + near + 1)) votes.set(g.lead?.id, (votes.get(g.lead?.id) ?? 0) + 1);
      const [id] = [...votes].sort((a, b) => b[1] - a[1])[0], find = k => f.objects.find(p => p.id === k && p.z != null);
      const now = votes.get(f.lead?.id) > 2 ? find(f.lead?.id) : null;
      let o = find(id);
      if (now && !(o && o.z * .6 < now.z)) o = now;
      return o ? { id: o.id, cls: o.cls, z: o.z, ttc: null } : null;
    });

    // Where two would be drawn inside each other, one distance is wrong. The farther one's is the less certain, and it is left out
    const leads = ({ id, path }) => path.filter(([i]) => ahead[i]?.id === id).length * 4 > path.length, order = p => (p.warned ? 0 : leads(p) ? 1 : 2);
    parts.sort((a, b) => order(a) - order(b) || median(a.path.map(([, p]) => p.z)) - median(b.path.map(([, p]) => p.z)));
    for (const { id, path, warned } of parts) {
      const inside = path.filter(([i, p]) => frames[i].things.some(q => collide(p, q))).length;
      if (warned || inside * 4 < path.length) for (const [i, p] of path) frames[i].things.push({ id, ...p });
    }
    let shown = null, since = 0;
    frames.forEach((f, i) => {
      f.lead = ahead[i];
      const same = shown && f.lead?.id === shown.lead?.id && f.level === shown.level;
      if (!same || i - since >= near) { shown = { level: f.level, lead: f.lead }; since = i; }
      f.shown = shown.lead;                                // the numbers on screen, updated twice a second
    });
  }
  /** Boxes do not blink: short gaps are drawn through, and a vehicle that is large enough for a moment only gets none. */
  boxes(track, id, warned, near, last) {
    const { frames, dt } = this, join = (a, b, u) => ({ ...a, box: a.box.map((v, k) => mix(v, b.box[k], u)), x: mix(a.x, b.x, u), z: mix(a.z, b.z, u), filled: true });
    for (const stay of stays(track, Math.round(BLINK / dt))) {
      const path = fill(stay, join);
      for (const [i, o] of path) { o.boxed = warned(i, id); if (o.filled) frames[i].objects.push(o); }
      const mostly = k => { const w = path.slice(Math.max(0, k - near), k + near + 1); return w.filter(([, p]) => large(p)).length * 2 > w.length; };
      for (const part of stays(path.filter((_, k) => mostly(k)), 0)) {
        const [from, to] = [part[0][0], part.at(-1)[0]];
        if ((to - from + 1) * dt >= STAY.box || from === 0 || to === last) for (const [, o] of part) o.boxed = true;
      }
    }
  }
  /**
   * The vehicles in the 3D road: averaged places, carried through gaps the tracker bridged, and only those
   * that stay long enough to follow. One beside the road, such as traffic behind a barrier, has to stay longer.
   */
  things(track, id, warned, near, last) {
    const { frames, dt } = this, out = [];
    if (!track.length) return out;
    const cls = shapeOf(most(track.map(([, o]) => o.cls)), median(track.map(([, o]) => tall(o, this.cam))));
    const join = (a, b, u) => ({ x: mix(a.x, b.x, u), z: mix(a.z, b.z, u) });
    for (const stay of stays(track, Math.round(MEMORY / dt))) {
      // Averaged as seen in the picture (1 / distance), where a far vehicle's error is as small as a near one's,
      // and over less time the nearer it is, so that a passing car is not drawn late
      const path = fill(stay, join), around = k => median(path.slice(Math.max(0, k - near), k + near + 1).map(([, p]) => p.z));
      const width = path.map((_, k) => Math.max(1, Math.round(near * clamp(around(k) / 30))));
      const mean = (list, k) => { const w = list.slice(Math.max(0, k - width[k]), k + width[k] + 1); return w.reduce((s, v) => s + v, 0) / w.length; };
      const smooth = list => [0, 1].reduce(l => l.map((_, k) => mean(l, k)), list);
      const inv = smooth(path.map(([, p]) => 1 / Math.max(p.z, 1))), slope = smooth(path.map(([, p]) => p.x / Math.max(p.z, 1)));
      const calm = path.map(([i], k) => [i, { cls, x: slope[k] / inv[k], z: 1 / inv[k] }]);
      this.turn(calm, stay, near);
      for (const part of stays(calm.filter(([i, p]) => visible(p) > 0 || warned(i, id)), 0)) {
        const [from, to] = [part[0][0], part.at(-1)[0]], off = median(part.map(([i, p]) => beside(p, frames[i].sides))) > 1.5;
        const cut = !off && (from === 0 || to === last);    // on screen when the clip starts or ends
        if ((to - from + 1) * dt < (off ? STAY.beside : STAY.road) && !cut && !part.some(([i]) => warned(i, id))) continue;
        for (const [i, p] of part) {
          const ease = Math.min(from === 0 ? 1 : (i - from + 1) * dt / EASE, to === last ? 1 : (to - i + 1) * dt / EASE, 1);
          p.alpha = warned(i, id) ? 1 : visible(p) * ease;
        }
        out.push({ id, path: part, warned: part.some(([i]) => warned(i, id)) });
      }
    }
    return out;
  }
  /** The direction of a vehicle along a stay: `turn` for every place in `calm`, from the outlines in `stay`, slowly. */
  turn(calm, stay, near) {
    const start = calm[0][0], shapes = calm.map(() => null);
    for (const [i, o] of stay) shapes[i - start] = outline(o);
    const around = (list, k, n) => list.slice(Math.max(0, k - n), k + n + 1), whole = median(shapes);
    const shape = calm.map((_, k) => median(around(shapes, k, 3 * near)) ?? whole ?? 1);
    // Left or right: the way it moves across, or else the side that turns it least
    const crossed = calm.at(-1)[1].x - calm[0][1].x, least = side => median(calm.map(([, p], k) => Math.abs(bearing(p) + side * seenTurned(shape[k]))));
    const side = Math.abs(crossed) > 5 ? Math.sign(crossed) : least(1) <= least(-1) ? 1 : -1;
    const raw = calm.map(([, p], k) => {
      // One that is driving across is turned at least as far as it drives
      const w = around(calm, k, near), [, a] = w[0], [, b] = w.at(-1), [dx, dz] = [Math.abs(b.x - a.x), Math.abs(b.z - a.z)];
      const moving = clamp((dx / Math.max((w.length - 1) * this.dt, .3) - 1.5) / 2);
      return side * Math.max(side * direction(p, shape[k], side), moving * Math.atan2(dx, dz));
    });
    calm.forEach(([, p], k) => { const w = around(raw, k, 2 * near); p.turn = w.reduce((s, v) => s + v, 0) / w.length; });
  }
  /** The same while the clip is still being analysed, from the past alone. */
  follow({ objects, sides, level, lead, cam }) {
    const live = this.live ??= new Map(), step = 1 / 3;
    for (const p of live.values()) p.missed++;
    for (const o of objects.filter(placed)) {
      const p = live.get(o.id) ?? live.set(o.id, { id: o.id, x: o.x, z: o.z, alpha: 0, seen: 0 }).get(o.id);
      Object.assign(p, { cls: o.cls, x: mix(p.x, o.x, .5), z: mix(p.z, o.z, .5), missed: 0, seen: p.seen + 1 });
      p.shape = mix(p.shape ?? outline(o), outline(o) ?? p.shape, .15) ?? null;
      p.height = mix(p.height ?? tall(o, cam), tall(o, cam), .15);
      const [right, left] = [1, -1].map(side => direction(p, p.shape ?? 1, side));
      const turn = (Math.abs(p.turn ?? 0) > .5 ? p.turn > 0 : Math.abs(right) <= Math.abs(left)) ? right : left;    // no flipping round
      p.turn = mix(p.turn ?? turn, turn, .15);
    }
    for (const p of live.values()) {
      const wanted = level !== 'clear' && lead?.id === p.id ? 1 : p.seen > 4 && p.missed <= 4 && beside(p, sides) < 1.5 ? visible(p) : 0;
      p.alpha += Math.max(-step, Math.min(step, wanted - p.alpha));
      if (p.missed * this.dt > MEMORY) live.delete(p.id);
    }
    const shown = [];
    for (const p of [...live.values()].filter(p => p.alpha > 0).sort((a, b) => (b.id === lead?.id) - (a.id === lead?.id) || a.z - b.z)) {
      if (!shown.some(q => collide(p, q))) shown.push({ ...p, cls: shapeOf(p.cls, p.height) });
    }
    return shown;
  }
  /** The next frame of a clip that is still being analysed: the road eases towards what was just seen. */
  add(frame) {
    const last = this.frames.at(-1)?.sides ?? PLAIN, now = sides(frame);
    frame.sides = sane(last.map((v, k) => v + .06 * ((now[k] ?? v) - v)));
    frame.things = this.follow(frame);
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
