// The road ahead in 3D, drawn on a plain 2D canvas: x right, y up, z forward, in metres from the camera.
import { COLOR, FONT, fit, metres } from './clip.js';

const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const LIGHT = [-.42, .84, -.34], NEAR = .8, HOME = { yaw: 0, pitch: .5, dist: 24 };

/** A solid from its side view: points [z, y, half width], in order round the outline. */
function solid(outline) {
  const L = outline.map(([z, y, w]) => [-w, y, z]), R = outline.map(([z, y, w]) => [w, y, z]), n = outline.length;
  const faces = [L, R, ...outline.map((_, i) => [L[i], L[(i + 1) % n], R[(i + 1) % n], R[i]])];
  const mid = [0, ...[1, 0].map(k => outline.reduce((s, p) => s + p[k], 0) / n)];
  return faces.map(points => {
    let m = cross(sub(points[1], points[0]), sub(points[2], points[0]));
    const len = Math.hypot(...m) || 1;
    m = m.map(v => v / len);
    return { points, normal: dot(m, sub(points[0], mid)) < 0 ? m.map(v => -v) : m };
  });
}
const box = (z0, z1, y0, y1, w) => solid([[z0, y0, w], [z0, y1, w], [z1, y1, w], [z1, y0, w]]);
const wheel = (z, w) => Array.from({ length: 12 }, (_, i) => [w, .34 + .34 * Math.sin(i * Math.PI / 6), z + .34 * Math.cos(i * Math.PI / 6)]);

// [part, is glass]; z = 0 is the end nearest the camera, where the distance is measured to
const car = { size: [.9, 4.4], wheels: [.85, 3.55], parts: [
  [solid([[0, .4, .86], [0, .86, .9], [.25, .98, .88], [3.25, .96, .88], [4.3, .74, .84], [4.4, .42, .8], [4.2, .24, .84], [.2, .24, .86]]), 0],
  [solid([[.2, .97, .82], [.95, 1.46, .64], [2.3, 1.46, .64], [3.2, .96, .8]]), 1]] };
export const MODELS = {
  car,
  truck: { size: [1.25, 7.6], wheels: [1, 2, 6.6], parts: [[box(0, 5.5, .7, 3, 1.25), 0], [solid([[5.7, .5, 1.15], [5.7, 2.5, 1.1], [6.9, 2.5, 1.1], [7.5, 1.5, 1.15], [7.6, .5, 1.15]]), 0]] },
  bus: { size: [1.25, 11], wheels: [2, 8.6], parts: [[box(0, 11, .4, 1.3, 1.25), 0], [box(0, 11, 1.3, 2.4, 1.22), 1], [box(0, 11, 2.4, 3, 1.25), 0]] },
  train: { size: [1.4, 14], wheels: [], parts: [[box(0, 14, .4, 3.4, 1.4), 0]] },
  motorcycle: { size: [.3, 2], wheels: [.35, 1.65], parts: [[solid([[.2, .5, .12], [.3, .85, .16], [1.3, .95, .16], [1.7, .5, .12]]), 0], [solid([[.5, .85, .2], [.45, 1.5, .24], [.8, 1.6, .22], [1.05, .9, .18]]), 1]] },
  bicycle: { size: [.22, 1.7], wheels: [.34, 1.36], parts: [[solid([[.4, .6, .04], [.45, .95, .06], [1.2, .95, .06], [1.3, .5, .04]]), 0], [solid([[.45, .9, .16], [.45, 1.55, .2], [.75, 1.65, .18], [.9, .95, .15]]), 1]] },
  person: { size: [.26, .4], wheels: [], parts: [[solid([[.08, 0, .16], [.05, .8, .22], [.08, 1.42, .22], [.32, 1.42, .22], [.35, .8, .22], [.3, 0, .16]]), 0], [solid([[.1, 1.48, .1], [.08, 1.62, .12], [.14, 1.76, .1], [.26, 1.76, .1], [.32, 1.62, .12], [.28, 1.48, .1]]), 0]] },
};

/**
 * The road as two straight edges, z -> [left, right]. The measured edges are noisy (a parked car or a
 * side street moves them by metres), so each side is a least-squares line, kept within a sane width.
 */
function straight(road) {
  const line = k => {
    const n = road.length, mz = road.reduce((s, r) => s + r[0], 0) / n, mx = road.reduce((s, r) => s + r[k], 0) / n;
    const slope = road.reduce((s, r) => s + (r[0] - mz) * (r[k] - mx), 0) / Math.max(road.reduce((s, r) => s + (r[0] - mz) ** 2, 0), 1);
    return z => mx + Math.max(-.12, Math.min(.12, slope)) * (z - mz);
  };
  if (road.length < 3) return () => [-5, 5];
  const l = line(1), r = line(2);
  return z => [Math.max(-14, Math.min(-2.4, l(z))), Math.min(14, Math.max(2.4, r(z)))];
}

const rgb = hex => [1, 3, 5].map(i => parseInt(hex.slice(i, i + 2), 16));
const shade = (color, k) => `rgb(${color.map(v => Math.round(Math.min(255, v * k))).join(' ')})`;

export class World {
  constructor(canvas, redraw) {
    this.canvas = canvas;
    Object.assign(this, HOME);
    this.hits = [];
    this.above = 118;                                    // px kept free at the top, for the sign
    let grip = null;
    canvas.addEventListener('pointerdown', e => { grip = { x: e.clientX, y: e.clientY, yaw: this.yaw, pitch: this.pitch }; canvas.setPointerCapture(e.pointerId); });
    canvas.addEventListener('pointermove', e => {
      if (!grip) return;
      this.yaw = Math.max(-1.35, Math.min(1.35, grip.yaw + (e.clientX - grip.x) * .006));
      this.pitch = Math.max(.12, Math.min(1.5, grip.pitch + (e.clientY - grip.y) * .005));
      redraw();
    });
    for (const type of ['pointerup', 'pointercancel']) canvas.addEventListener(type, () => { grip = null; });
    canvas.addEventListener('dblclick', () => { Object.assign(this, HOME); redraw(); });
    this.dragging = () => !!grip;
  }

  look(w, h) {
    const [sy, cy, sp, cp] = [Math.sin(this.yaw), Math.cos(this.yaw), Math.sin(this.pitch), Math.cos(this.pitch)], tz = 8;
    this.eye = [-this.dist * cp * sy, this.dist * sp, tz - this.dist * cp * cy];
    this.axes = [[cy, 0, -sy], [sp * sy, cp, sp * cy], [cp * sy, -sp, cp * cy]];
    // Fit the road from the back of our car to 46 m ahead between the sign and the bottom edge
    const slope = z => { const d = [0, -this.dist * sp, z - tz + this.dist * cp]; return (d[1] * cp + d[2] * sp) / (d[2] * cp - d[1] * sp); };
    const top = Math.min(this.above, h * .4), low = slope(-3), high = slope(46);
    this.focal = Math.min((h - 14 - top) / Math.max(high - low, .01), w * 1.9);
    this.cx = w / 2; this.cy = h - 14 + this.focal * low;
  }
  view(p) { const d = sub(p, this.eye); return this.axes.map(a => dot(d, a)); }
  screen([x, y, z]) { return [this.cx + this.focal * x / z, this.cy - this.focal * y / z]; }
  point(p) { const v = this.view(p); return v[2] > NEAR ? this.screen(v) : null; }

  /** Path of a polygon, cut at the near plane. */
  trace(points, close = true) {
    const v = points.map(p => this.view(p)), out = [];
    v.forEach((a, i) => {
      if (a[2] > NEAR) out.push(a);
      const b = v[i + 1] ?? (close ? v[0] : null);
      if (b && (a[2] > NEAR) !== (b[2] > NEAR)) { const u = (NEAR - a[2]) / (b[2] - a[2]); out.push(a.map((c, k) => c + (b[k] - c) * u)); }
    });
    this.ctx.beginPath();
    out.forEach(p => this.ctx.lineTo(...this.screen(p)));
    if (close) this.ctx.closePath();
    return out.length;
  }

  draw(frame, half, focus, probe) {
    const { ctx, w, h } = fit(this.canvas);
    this.ctx = ctx; this.hits = [];
    this.look(w, h);
    ctx.fillStyle = '#dce0de'; ctx.fillRect(0, 0, w, h);
    if (!frame) return;
    const sides = straight(frame.road), end = 60, edge = side => [-14, 0, 15, 30, 45, end].map(z => [sides(z)[side < 0 ? 0 : 1], 0, z]);
    const from = this.point([0, 0, end * .45]), to = this.point([0, 0, end]);
    const fade = (color, a) => {
      if (!from || !to) return color + a;
      const g = ctx.createLinearGradient(...from, ...to);
      g.addColorStop(0, color + a); g.addColorStop(1, color + '00');
      return g;
    };
    if (this.trace([...edge(-1), ...edge(1).reverse()])) { ctx.fillStyle = fade('#b4bbb8', 'ff'); ctx.fill(); }
    ctx.lineWidth = 2; ctx.strokeStyle = fade('#ffffff', 'ff');
    for (const side of [-1, 1]) { this.trace(edge(side), false); ctx.stroke(); }

    // Every ten metres, across the road
    for (let z = 10; z <= 40 && z <= end; z += 10) {
      const [l, r] = sides(z), far = 1 - z / 65;
      this.trace([[l, 0, z], [r, 0, z]], false); ctx.strokeStyle = `rgb(255 255 255 / ${far * .8})`; ctx.lineWidth = 1.25; ctx.stroke();
    }

    // The lane the warning watches
    const stop = frame.lead ? frame.lead.z : 45, c = COLOR[frame.level];
    if (this.trace([[-half, 0, 1.5], [-half, 0, stop], [half, 0, stop], [half, 0, 1.5]])) { ctx.fillStyle = frame.lead ? c + (frame.level === 'clear' ? '66' : 'b0') : fade(c, '66'); ctx.fill(); }
    if (probe) { this.trace([[-5, 0, probe.z], [5, 0, probe.z]], false); ctx.strokeStyle = COLOR.ink; ctx.lineWidth = 2; ctx.stroke(); }

    const things = frame.objects.filter(o => o.z != null && !o.bound && o.z < 65 && Math.abs(o.x) < 30).map(o => ({ ...o, model: MODELS[o.cls] ?? car, color: o.id === frame.lead?.id && frame.level !== 'clear' ? rgb(c) : [250, 251, 250] }));
    things.push({ id: 'ego', x: 0, z: -2.6, model: car, color: [58, 64, 62] });
    const away = o => { const v = this.view([o.x, 0, o.z + o.model.size[1] / 2]); return v[2]; };
    things.sort((a, b) => away(b) - away(a));
    for (const o of things) this.shadow(o);
    for (const o of things) this.thing(o, o.id === focus);
    ctx.font = `600 13px ${FONT}`; ctx.textAlign = 'left'; ctx.textBaseline = 'middle';
    for (let z = 10; z <= 40; z += 10) {
      const p = this.point([half + .6, 0, z - .9]);
      const under = ({ id, lo, hi }) => {                  // a car, or the distance written above it
        const tag = id === focus || id === frame.lead?.id, mid = (lo[0] + hi[0]) / 2, side = tag ? Math.max(30, (hi[0] - lo[0]) / 2) : (hi[0] - lo[0]) / 2;
        return p[0] + 34 > mid - side && p[0] < mid + side && p[1] + 8 > lo[1] - (tag ? 32 : 0) && p[1] - 8 < hi[1];
      };
      if (!p || this.hits.some(under)) continue;
      ctx.fillStyle = `rgb(70 77 74 / ${1.25 - z / 65})`; ctx.fillText(`${z} m`, ...p);
    }
    for (const o of things) if (o.id === focus || (o.id === frame.lead?.id && o.id !== 'ego')) this.label(o, o.id === frame.lead?.id ? frame.level : null);
  }

  shadow({ x, z, model: { size: [w, len] } }) {
    const n = 20, ring = Array.from({ length: n }, (_, i) => {
      const a = i / n * 2 * Math.PI, sq = v => Math.sign(v) * Math.abs(v) ** .45;
      return [x + .12 + sq(Math.cos(a)) * (w + .22), 0, z + len / 2 + sq(Math.sin(a)) * (len / 2 + .22)];
    });
    if (this.trace(ring)) { this.ctx.fillStyle = '#17191a30'; this.ctx.fill(); }
  }

  thing({ id, x, z, model, color }, on) {
    const { ctx } = this, move = p => [p[0] + x, p[1], p[2] + z], rel = sub(this.eye, [x, 0, z]), fog = Math.max(0, Math.min(1, (z - 38) / 30));
    let lo = [1e9, 1e9], hi = [-1e9, -1e9];
    ctx.globalAlpha = 1 - fog * .75; ctx.lineJoin = 'round';
    const wheels = side => { for (const wz of model.wheels) if (this.trace(wheel(wz, side * model.size[0] * .99).map(move))) { ctx.fillStyle = '#2b2f2e'; ctx.fill(); } };
    model.parts.forEach(([faces, glass], part) => {
      for (const f of faces) {
        if (dot(f.normal, sub(rel, f.points[0])) <= 0) continue;
        if (!this.trace(f.points.map(move))) continue;
        const roof = f.normal[1] > .9, k = .74 + .3 * Math.max(0, dot(f.normal, LIGHT));
        ctx.fillStyle = ctx.strokeStyle = glass && !roof ? shade([64, 72, 72], .7 + k * .5) : shade(color, k);
        ctx.fill(); ctx.lineWidth = .7; ctx.stroke();                      // the stroke hides the seams between faces
        for (const p of f.points) { const q = this.point(move(p)); if (q) { lo = lo.map((v, i) => Math.min(v, q[i])); hi = hi.map((v, i) => Math.max(v, q[i])); } }
      }
      if (part === 0) wheels(rel[0] < 0 ? -1 : 1);
    });
    ctx.globalAlpha = 1;
    if (id !== 'ego') this.hits.push({ id, lo, hi });
    if (on) { ctx.strokeStyle = COLOR.ink; ctx.lineWidth = 2; ctx.beginPath(); ctx.roundRect(lo[0] - 5, lo[1] - 5, hi[0] - lo[0] + 10, hi[1] - lo[1] + 10, 5); ctx.stroke(); }
  }

  label(o, level) {
    const hit = this.hits.find(t => t.id === o.id), { ctx } = this;
    if (!hit || hit.lo[0] > hit.hi[0] || hit.lo[1] < this.above - 8) return;       // else it would sit behind the sign
    const text = metres(o.z), x = (hit.lo[0] + hit.hi[0]) / 2, y = hit.lo[1] - 12;
    ctx.font = `700 16px ${FONT}`; ctx.textAlign = 'center'; ctx.textBaseline = 'alphabetic';
    const w = ctx.measureText(text).width + 14;
    ctx.fillStyle = level ? COLOR[level] : COLOR.ink; ctx.beginPath(); ctx.roundRect(x - w / 2, y - 18, w, 23, 4); ctx.fill();
    ctx.fillStyle = level === 'caution' ? COLOR.ink : '#fff'; ctx.fillText(text, x, y - 1);
  }

  pick(_, x, y) {
    const pad = 6, hit = this.hits.findLast(({ lo, hi }) => x > lo[0] - pad && x < hi[0] + pad && y > lo[1] - pad && y < hi[1] + pad);
    return hit ? { id: hit.id } : {};
  }
}
