// The road ahead in 3D, drawn on a plain 2D canvas: x right, y up, z forward, in metres from the camera.
import { COLOR, FONT, bent, fit } from './clip.js';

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

// [part, is glass], from the back to the front; z = 0 is the back
const car = { size: [.9, 4.4], wheels: [.85, 3.55], parts: [
  [solid([[0, .4, .86], [0, .86, .9], [.25, .98, .88], [3.25, .96, .88], [4.3, .74, .84], [4.4, .42, .8], [4.2, .24, .84], [.2, .24, .86]]), 0],
  [solid([[.2, .97, .82], [.95, 1.46, .64], [2.3, 1.46, .64], [3.2, .96, .8]]), 1]] };
const MODELS = {
  car,
  van: { size: [.98, 5], wheels: [.95, 4.05], parts: [
    [solid([[0, .4, .94], [0, 1.15, .97], [4.2, 1.1, .96], [4.9, .95, .9], [5, .45, .88], [4.8, .28, .9], [.2, .28, .94]]), 0],
    [solid([[.03, 1.15, .95], [.12, 1.98, .84], [3.1, 1.98, .84], [4.15, 1.1, .92]]), 1]] },
  truck: { size: [1.25, 7.6], inLine: true, wheels: [1, 2, 6.6], parts: [[box(0, 5.5, .7, 3, 1.25), 0], [solid([[5.7, .5, 1.15], [5.7, 2.5, 1.1], [6.9, 2.5, 1.1], [7.5, 1.5, 1.15], [7.6, .5, 1.15]]), 0]] },
  bus: { size: [1.25, 11], wheels: [2, 8.6], parts: [[box(0, 11, .4, 1.3, 1.25), 0], [box(0, 11, 1.3, 2.4, 1.22), 1], [box(0, 11, 2.4, 3, 1.25), 0]] },
  train: { size: [1.4, 14], wheels: [], parts: [[box(0, 14, .4, 3.4, 1.4), 0]] },
  motorcycle: { size: [.3, 2], wheels: [.35, 1.65], parts: [[solid([[.2, .5, .12], [.3, .85, .16], [1.3, .95, .16], [1.7, .5, .12]]), 0], [solid([[.5, .85, .2], [.45, 1.5, .24], [.8, 1.6, .22], [1.05, .9, .18]]), 1]] },
  bicycle: { size: [.22, 1.7], wheels: [.34, 1.36], parts: [[solid([[.4, .6, .04], [.45, .95, .06], [1.2, .95, .06], [1.3, .5, .04]]), 0], [solid([[.45, .9, .16], [.45, 1.55, .2], [.75, 1.65, .18], [.9, .95, .15]]), 1]] },
  person: { size: [.26, .4], wheels: [], parts: [[solid([[.08, 0, .16], [.05, .8, .22], [.08, 1.42, .22], [.32, 1.42, .22], [.35, .8, .22], [.3, 0, .16]]), 0], [solid([[.1, 1.48, .1], [.08, 1.62, .12], [.14, 1.76, .1], [.26, 1.76, .1], [.32, 1.62, .12], [.28, 1.48, .1]]), 0]] },
};

const rgb = hex => [1, 3, 5].map(i => parseInt(hex.slice(i, i + 2), 16));
const shade = (color, k) => `rgb(${color.map(v => Math.round(Math.min(255, v * k))).join(' ')})`;

export class World {
  constructor(canvas, redraw) {
    this.canvas = canvas;
    Object.assign(this, HOME);
    this.hits = [];
    this.above = 118;                                    // px kept free at the top for the sign (main.js)
    let grip = null;
    canvas.addEventListener('pointerdown', e => { grip = { x: e.clientX, y: e.clientY, yaw: this.yaw, pitch: this.pitch }; canvas.setPointerCapture(e.pointerId); });
    canvas.addEventListener('pointermove', e => {
      if (!grip) return;
      this.yaw = Math.max(-1.35, Math.min(1.35, grip.yaw + (e.clientX - grip.x) * .006));
      this.pitch = Math.max(.12, Math.min(1.5, grip.pitch + (e.clientY - grip.y) * .005));
      redraw();
    });
    for (const type of ['pointerup', 'pointercancel']) canvas.addEventListener(type, () => { grip = null; });
    canvas.addEventListener('dblclick', () => { this.home(); redraw(); });
    this.dragging = () => !!grip;
  }

  home() { Object.assign(this, HOME); }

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

  draw(frame, clip, focus) {
    const { ctx, w, h } = fit(this.canvas);
    this.ctx = ctx; this.hits = [];
    this.look(w, h);
    ctx.fillStyle = '#dce0de'; ctx.fillRect(0, 0, w, h);
    if (!frame) return;
    const half = clip.lane_half_width, [left, right, farLeft, farRight] = frame.sides, end = 60;
    const at = (a, b, z) => a + (b - a) * bent(z), edge = (a, b) => [-14, 0, 5, 10, 15, 20, 25, 30, 35, 40, 50, end].map(z => [at(a, b, z), 0, z]);
    const from = this.point([0, 0, end * .45]), to = this.point([0, 0, end]);
    const fade = (color, a) => {
      if (!from || !to) return color + a;
      const g = ctx.createLinearGradient(...from, ...to);
      g.addColorStop(0, color + a); g.addColorStop(1, color + '00');
      return g;
    };
    // Every ten metres, a line over the whole ground, so that a car beside the road stands on something too
    const tens = [10, 20, 30, 40], across = (from, to, z, a) => { if (this.trace([[from, 0, z], [to, 0, z]], false)) { ctx.strokeStyle = `rgb(255 255 255 / ${a})`; ctx.lineWidth = 1.25; ctx.stroke(); } };
    for (const z of tens) across(-150, 150, z, .55);
    if (this.trace([...edge(left, farLeft), ...edge(right, farRight).reverse()])) { ctx.fillStyle = fade('#b4bbb8', 'ff'); ctx.fill(); }
    ctx.lineWidth = 2; ctx.strokeStyle = fade('#ffffff', 'ff');
    for (const e of [edge(left, farLeft), edge(right, farRight)]) { this.trace(e, false); ctx.stroke(); }
    ctx.font = `600 13px ${FONT}`; ctx.textAlign = 'right'; ctx.textBaseline = 'bottom'; ctx.fillStyle = '#5d6365';
    for (const z of tens) {
      across(at(left, farLeft, z), at(right, farRight, z), z, .8 - z / 80);
      const p = this.point([0, 0, z]), q = this.point([1, 0, z]);         // where the line leaves the picture
      if (p && q && q[0] - p[0] > 1) ctx.fillText(`${z} m`, w - 12, p[1] + (q[1] - p[1]) / (q[0] - p[0]) * (w - 12 - p[0]) - 2);
    }

    // The lane the warning watches
    const c = COLOR[frame.level], warned = o => frame.level !== 'clear' && o.id === frame.lead?.id;
    const lead = frame.lead && (frame.things.find(o => o.id === frame.lead.id) ?? frame.lead), stop = Math.min(lead?.z ?? 45, 45);
    if (this.trace([[-half, 0, 1.5], [-half, 0, stop], [half, 0, stop], [half, 0, 1.5]])) { ctx.fillStyle = frame.level === 'clear' ? fade(c, '66') : c + 'b0'; ctx.fill(); }

    const things = frame.things.map(o => ({ ...o, model: MODELS[o.cls] ?? car, color: warned(o) ? rgb(c) : [250, 251, 250] }));
    things.push({ id: 'ego', x: 0, z: -2.6, alpha: 1, model: car, color: [52, 58, 56], glass: [142, 154, 154] });
    for (const o of things) {                              // turned about its middle, its nearest end at the measured distance
      const [w, len] = o.model.size, sin = Math.sin(o.turn ?? 0), cos = Math.cos(o.turn ?? 0);
      Object.assign(o, { sin, cos, mid: [o.x, 0, o.z + (len * Math.abs(cos) + 2 * w * Math.abs(sin)) / 2] });
    }
    const away = o => this.view(o.mid)[2];
    things.sort((a, b) => away(b) - away(a));
    for (const o of things) this.shadow(o);
    for (const o of things) this.thing(o, o.id === focus);
  }

  /** From a vehicle's own axes to the road's, and a point on the road seen from the vehicle. */
  place({ sin, cos, mid, model: { size: [, len] } }, [x, y, z]) { z -= len / 2; return [mid[0] + x * cos + z * sin, y, mid[2] + z * cos - x * sin]; }
  within({ sin, cos }, [x, y, z]) { return [x * cos - z * sin, y, x * sin + z * cos]; }

  shadow(o) {
    const [w, len] = o.model.size, n = 20, sq = v => Math.sign(v) * Math.abs(v) ** .45;
    const ring = Array.from({ length: n }, (_, i) => {
      const a = i / n * 2 * Math.PI, p = this.place(o, [sq(Math.cos(a)) * (w + .22), 0, len / 2 + sq(Math.sin(a)) * (len / 2 + .22)]);
      return [p[0] + .12, 0, p[2]];
    });
    if (this.trace(ring)) { this.ctx.fillStyle = `rgb(23 25 26 / ${.19 * o.alpha})`; this.ctx.fill(); }
  }

  thing(o, on) {
    const { ctx } = this, { id, alpha, model, color } = o, move = p => this.place(o, p), light = this.within(o, LIGHT);
    const eye = this.within(o, sub(this.eye, o.mid));
    eye[2] += model.size[1] / 2;
    let lo = [1e9, 1e9], hi = [-1e9, -1e9];
    ctx.globalAlpha = alpha; ctx.lineJoin = 'round';
    const wheels = side => { for (const wz of model.wheels) if (this.trace(wheel(wz, side * model.size[0] * .99).map(move))) { ctx.fillStyle = '#2b2f2e'; ctx.fill(); } };
    const parts = model.inLine && eye[2] < model.size[1] / 2 ? [...model.parts].reverse() : model.parts;    // the far one first
    parts.forEach(([faces, glass], part) => {
      for (const f of faces) {
        if (dot(f.normal, sub(eye, f.points[0])) <= 0) continue;
        if (!this.trace(f.points.map(move))) continue;
        const roof = f.normal[1] > .9, k = .74 + .3 * Math.max(0, dot(f.normal, light));
        ctx.fillStyle = ctx.strokeStyle = glass && !roof ? shade(o.glass ?? [64, 72, 72], .7 + k * .5) : shade(color, k);
        ctx.fill(); ctx.lineWidth = .7; ctx.stroke();                      // the stroke hides the seams between faces
        for (const p of f.points) { const q = this.point(move(p)); if (q) { lo = lo.map((v, i) => Math.min(v, q[i])); hi = hi.map((v, i) => Math.max(v, q[i])); } }
      }
      if (part === 0) wheels(eye[0] < 0 ? -1 : 1);
    });
    ctx.globalAlpha = 1;
    if (id !== 'ego' && alpha > .3) this.hits.push({ id, lo, hi });
    if (on) { ctx.strokeStyle = COLOR.ink; ctx.lineWidth = 2; ctx.beginPath(); ctx.roundRect(lo[0] - 5, lo[1] - 5, hi[0] - lo[0] + 10, hi[1] - lo[1] + 10, 5); ctx.stroke(); }
  }

  pick(_, x, y) {
    const pad = 6, hit = this.hits.findLast(({ lo, hi }) => x > lo[0] - pad && x < hi[0] + pad && y > lo[1] - pad && y < hi[1] + pad);
    return hit ? { id: hit.id } : {};
  }
}
