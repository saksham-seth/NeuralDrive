// Everything drawn over the footage: the map layers, the lane, the boxes and their distances.
import { COLOR, FONT, covered, distort, fit, flatten, large, metres } from './clip.js';

// Where each map sits in the strip under the scene (visualization/web.py)
const MAP = { classes: 0, depth: 512, uncertainty: 1024 };

export const KEYS = {
  camera: '',
  classes: [['Road', '#3e7cb1'], ['Sidewalk', '#e9a33b'], ['Vehicle', '#d64949'], ['Person', '#ffffff'], ['Building', '#8e857e'],
    ['Vegetation', '#569952'], ['Sky', '#bad7e9'], ['Sign, pole', '#f5e164']].map(([n, c]) => `<span><i style="background:${c}"></i>${n}</span>`).join(''),
  depth: '<span>Far<i class="ramp" style="background:linear-gradient(90deg,#091826,#184469,#3d7ead,#8fbfde,#ecf6fc)"></i>Near</span>',
  uncertainty: '<span>Sure<i class="ramp" style="background:linear-gradient(90deg,#2a2e2d,#ffc72c)"></i>Unsure</span>',
};

/** The objects that get a box: settled for a finished clip, by their size while one is coming in. */
const boxed = ({ objects, lead }) => objects.filter(o => o.boxed ?? (o.id === lead?.id || (large(o) && !covered(o, objects))));

export class Scene {
  constructor(canvas) { this.canvas = canvas; this.view = 'camera'; }

  clear() { fit(this.canvas); this.s = 0; }

  /** source: the clip's <video>, or a still <img> of the scene alone while a clip is being analysed. */
  draw(frame, clip, source, focus) {
    const { ctx, w, h } = fit(this.canvas), s = w / 512;
    this.s = s;
    const still = source instanceof HTMLImageElement;
    const cam = frame?.cam, hood = clip.hood ?? frame?.hood ?? 256;
    if (still) ctx.drawImage(source, 0, 0, w, h);
    else if (this.view !== 'camera') return this.map(ctx, source, w, h, (clip.outline ?? [hood, hood]).map(v => v * s));
    if (!frame) return;
    const early = !clip.cam && !frame.hood && clip.frames.length < 6;       // still finding out where our own hood is
    if (!early) {
      ctx.save();
      for (const { box: [x1, y1, x2, y2] } of boxed(frame)) {       // the lane is on the road, not on what stands on it
        ctx.beginPath(); ctx.rect(0, 0, w, h); ctx.rect(x1 * s, y1 * s, (x2 - x1) * s, (y2 - y1) * s); ctx.clip('evenodd');
      }
      this.lane(ctx, frame, cam, hood, clip.lane_half_width, s);
      ctx.restore();
    }
    this.boxes(ctx, frame, focus, s, w, h);
  }

  /** The chosen map over the whole picture but our own hood. edge: its first row, at even steps from left to right. */
  map(ctx, video, w, h, edge) {
    ctx.save();
    ctx.beginPath(); ctx.moveTo(0, 0);
    edge.forEach((v, i) => ctx.lineTo(i / (edge.length - 1) * w, v));
    ctx.lineTo(w, 0); ctx.clip();
    ctx.globalAlpha = { classes: .68, depth: .9, uncertainty: .88 }[this.view];
    ctx.drawImage(video, MAP[this.view] + 1, 769, 510, 254, 0, 0, w, h);
    ctx.restore();
  }

  /**
   * The strip of road the warning watches, 45 m of it, or up to the wheels of the vehicle it warns about.
   * On a flat road x metres to the side at image row v is x (v - horizon) / height pixels. A camera that is not level
   * sees all of it sloping by `tilt` rows per column, and a lens that bends the picture bends the strip with it.
   */
  lane(ctx, { lead, level, objects }, cam, bottom, half, s) {
    const target = level !== 'clear' && objects.find(o => o.id === lead?.id), tilt = cam.tilt ?? 0;
    const [u, v0] = target ? flatten(cam, (target.box[0] + target.box[2]) / 2, target.box[3]) : [cam.cx, cam.horizon + cam.f * cam.height / 45];
    const top = v0 - tilt * (u - cam.cx), low = flatten(cam, cam.cx, bottom)[1];
    if (top >= low - 2) return;
    const at = (side, v) => { const x = side * half * (v - cam.horizon) / cam.height; return distort(cam, cam.cx + x, v + tilt * x).map(p => p * s); };
    const line = side => Array.from({ length: 13 }, (_, i) => at(side, low + (top - low) * i / 12)), left = line(-1), right = line(1);
    const g = ctx.createLinearGradient(0, bottom * s, 0, at(0, top)[1]), c = COLOR[level];
    g.addColorStop(0, c + 'a0'); g.addColorStop(1, c + (target ? '80' : '00'));
    ctx.beginPath();
    for (const p of [...left, ...right.reverse()]) ctx.lineTo(...p);
    ctx.closePath(); ctx.fillStyle = g; ctx.fill();
    if (!target) return;
    ctx.lineWidth = 2; ctx.strokeStyle = '#ffffffd0';
    for (const side of [left, right]) { ctx.beginPath(); for (const p of side) ctx.lineTo(...p); ctx.stroke(); }
  }

  /** A thin box on every vehicle followed; the distance only on the one ahead. */
  boxes(ctx, frame, focus, s, w, h) {
    const { objects, lead, level, shown } = frame, main = o => o.id === lead?.id;
    for (const o of boxed(frame).sort((a, b) => main(a) - main(b))) {
      const [x1, y1, x2, y2] = o.box.map(v => v * s), strong = main(o) || o.id === focus;
      ctx.strokeStyle = '#0005'; ctx.lineWidth = strong ? 5 : 2.5; ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
      ctx.strokeStyle = main(o) && level !== 'clear' ? COLOR[level] : strong ? '#fff' : '#ffffffb0'; ctx.lineWidth = strong ? 3 : 1; ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    }
    const o = objects.find(main);
    if (!o) return;
    const em = Math.max(15, Math.min(22, w / 42)), text = metres((shown ?? lead).z);
    ctx.font = `700 ${em}px ${FONT}`; ctx.textBaseline = 'alphabetic'; ctx.textAlign = 'center';
    const tw = ctx.measureText(text).width + 12, x = Math.min(Math.max((o.box[0] + o.box[2]) / 2 * s, tw / 2 + 3), w - tw / 2 - 3), y = Math.min(o.box[3] * s + 5, h - em * 1.25);
    ctx.fillStyle = COLOR[level]; ctx.beginPath(); ctx.roundRect(x - tw / 2, y, tw, em * 1.25, 3); ctx.fill();
    ctx.fillStyle = level === 'caution' ? COLOR.ink : '#fff'; ctx.fillText(text, x, y + em * .98);
  }

  /** What is under a point of the canvas: {id} of an object, or {}. */
  pick(frame, x, y) {
    if (!frame || !this.s || this.view !== 'camera') return {};
    const u = x / this.s, v = y / this.s, pad = 4 / this.s;
    const hit = boxed(frame).filter(({ box: b }) => u > b[0] - pad && u < b[2] + pad && v > b[1] - pad && v < b[3] + pad)
      .sort((a, b) => (a.box[2] - a.box[0]) - (b.box[2] - b.box[0]))[0];
    return hit ? { id: hit.id } : {};
  }
}
