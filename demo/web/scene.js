// Everything drawn over the footage: the map layers, the lane, the boxes and their distances.
import { COLOR, FONT, fit, metres } from './clip.js';

// Where each map sits in the strip under the scene (visualization/web.py)
const MAP = { classes: 0, depth: 512, uncertainty: 1024 };

export const KEYS = {
  camera: '',
  classes: [['Road', '#3e7cb1'], ['Sidewalk', '#e9a33b'], ['Vehicle', '#d64949'], ['Person', '#ffffff'], ['Building', '#8e857e'],
    ['Vegetation', '#569952'], ['Sky', '#bad7e9'], ['Sign, pole', '#f5e164']].map(([n, c]) => `<span><i style="background:${c}"></i>${n}</span>`).join(''),
  depth: '<span>Far<i class="ramp" style="background:linear-gradient(90deg,#091826,#184469,#3d7ead,#8fbfde,#ecf6fc)"></i>Near</span>',
  uncertainty: '<span>Sure<i class="ramp" style="background:linear-gradient(90deg,#2a2e2d,#ffc72c)"></i>Unsure</span>',
};

const overlaps = (a, b) => a[0] < b[2] && b[0] < a[2] && a[1] < b[3] && b[1] < a[3];

export class Scene {
  constructor(canvas) { this.canvas = canvas; this.view = 'camera'; this.split = .4; }

  clear() { fit(this.canvas); this.s = 0; }

  /** source: the clip's <video>, or a still <img> of the scene alone while a clip is being analysed. */
  draw(frame, source, lane, focus, probe) {
    const { ctx, w, h } = fit(this.canvas), s = w / 512;
    this.s = s;
    const still = source instanceof HTMLImageElement;
    if (still) ctx.drawImage(source, 0, 0, w, h);
    else if (this.view !== 'camera' && source.readyState > 1) this.map(ctx, source, w, h, this.view === 'depth' ? h : (frame?.hood ?? 256) * s);
    if (!frame) return;
    this.lane(ctx, frame, lane, s);
    if (probe) this.probe(ctx, frame, probe, s, w);
    this.boxes(ctx, frame, focus, s, w, h);
  }

  /** The chosen map, right of the divider and above our own hood (which is not labelled). */
  map(ctx, video, w, h, bottom) {
    const x = this.split * w;
    ctx.save();
    ctx.beginPath(); ctx.rect(x, 0, w - x, bottom); ctx.clip();
    ctx.globalAlpha = { classes: .62, depth: .94, uncertainty: .8 }[this.view];
    ctx.drawImage(video, MAP[this.view] + 1, 769, 510, 254, 0, 0, w, h);
    ctx.restore();
  }

  /** The strip of road the warning watches, up to the vehicle in it. On a flat road x metres to the side at image row v is x (v - horizon) / height pixels. */
  lane(ctx, { cam, lead, hood, level }, half, s) {
    const bottom = hood ?? 256, top = cam.horizon + cam.f * cam.height / (lead ? Math.max(lead.z, 3) : 45);
    if (top >= bottom - 2) return;
    const at = (side, v) => [(cam.cx + side * half * (v - cam.horizon) / cam.height) * s, v * s];
    const g = ctx.createLinearGradient(0, bottom * s, 0, top * s), c = COLOR[level];
    g.addColorStop(0, c + 'a0'); g.addColorStop(1, c + (lead ? '80' : '00'));
    ctx.beginPath();
    for (const [side, v] of [[-1, bottom], [-1, top], [1, top], [1, bottom]]) ctx.lineTo(...at(side, v));
    ctx.closePath(); ctx.fillStyle = g; ctx.fill();
    ctx.lineWidth = 2; ctx.strokeStyle = '#ffffffd0';
    for (const side of [-1, 1]) { ctx.beginPath(); ctx.moveTo(...at(side, bottom)); ctx.lineTo(...at(side, top)); ctx.stroke(); }
  }

  boxes(ctx, frame, focus, s, w, h) {
    const leadId = frame.lead?.id, rank = o => (o.id === focus ? -2 : o.id === leadId ? -1 : o.z ?? 999), placed = [];
    const order = [...frame.objects].sort((a, b) => rank(a) - rank(b));
    for (const o of [...order].reverse()) {
      const [x1, y1, x2, y2] = o.box.map(v => v * s), main = o.id === leadId && frame.level !== 'clear', strong = main || o.id === focus;
      ctx.strokeStyle = '#0006'; ctx.lineWidth = strong ? 5 : 3; ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
      ctx.strokeStyle = main ? COLOR[frame.level] : '#fff'; ctx.lineWidth = strong ? 3 : 1.25; ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    }
    const size = Math.max(12, Math.min(17, w / 52));
    ctx.textBaseline = 'alphabetic'; ctx.textAlign = 'center';
    for (const o of order) {
      if (o.z == null || o.z > 60 || o.box[2] - o.box[0] < 5) continue;
      const main = o.id === leadId, em = main ? size * 1.2 : size, text = (o.bound ? 'under ' : '') + metres(o.z);
      ctx.font = `700 ${em}px ${FONT}`;
      const tw = ctx.measureText(text).width + 10, cx = Math.min(Math.max((o.box[0] + o.box[2]) / 2 * s, tw / 2 + 3), w - tw / 2 - 3), y = o.box[3] * s + 4;
      const rect = [cx - tw / 2, y, cx + tw / 2, y + em * 1.25];
      if (rect[3] > h || placed.some(r => overlaps(rect, r))) continue;
      placed.push(rect);
      ctx.fillStyle = main ? COLOR[frame.level] : '#17191acc';
      ctx.beginPath(); ctx.roundRect(rect[0], rect[1], tw, em * 1.25, 3); ctx.fill();
      ctx.fillStyle = main && frame.level === 'caution' ? COLOR.ink : '#fff';
      ctx.fillText(text, cx, y + em * .98);
    }
  }

  /** The distance of the road under the cursor. */
  probe(ctx, { cam }, { u, v, z }, s, w) {
    const y = v * s, half = 5 * (v - cam.horizon) / cam.height * s;
    ctx.strokeStyle = '#0007'; ctx.lineWidth = 4; ctx.beginPath(); ctx.moveTo(u * s - half, y); ctx.lineTo(u * s + half, y); ctx.stroke();
    ctx.strokeStyle = '#fff'; ctx.lineWidth = 2; ctx.stroke();
    const text = metres(z), size = Math.max(14, Math.min(18, w / 48));
    ctx.font = `700 ${size}px ${FONT}`; ctx.textAlign = 'center';
    const tw = ctx.measureText(text).width + 14;
    ctx.fillStyle = '#fff'; ctx.beginPath(); ctx.roundRect(u * s - tw / 2, y - size * 1.9, tw, size * 1.45, 4); ctx.fill();
    ctx.fillStyle = COLOR.ink; ctx.fillText(text, u * s, y - size * .8);
  }

  /** What is under a point of the canvas: {id} of an object, {probe} for a spot on the road, or {}. */
  pick(frame, x, y) {
    if (!frame || !this.s) return {};
    const u = x / this.s, v = y / this.s, pad = 4 / this.s;
    const hit = frame.objects.filter(({ box: b }) => u > b[0] - pad && u < b[2] + pad && v > b[1] - pad && v < b[3] + pad)
      .sort((a, b) => (a.box[2] - a.box[0]) - (b.box[2] - b.box[0]))[0];
    if (hit) return { id: hit.id };
    const { cam } = frame, z = cam.f * cam.height / (v - cam.horizon);
    return v > cam.horizon + 1 && v < (frame.hood ?? 256) && z < 60 ? { probe: { u, v, z } } : {};
  }
}
