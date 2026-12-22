// How the distance is measured, seen from the side, with the numbers of the frame on screen.
// The gap between the cars is squeezed to fit the page; heights are to scale.
import { COLOR, FONT, fit, metres } from './clip.js';
import { MODELS } from './world.js';

const FAR = 45;

export class Side {
  constructor(canvas) { this.canvas = canvas; }

  draw(frame, focus) {
    const { ctx, w, h } = fit(this.canvas);
    if (!frame) return;
    const m = Math.min(31, w / 17), ground = h - 40, eye = [2.55 * m, ground - frame.cam.height * m], start = eye[0] + 2 * m;
    const o = frame.objects.find(p => p.id === focus && p.z != null && !p.bound) ?? frame.objects.find(p => p.id === frame.lead?.id);
    const x = z => start + Math.min(z, FAR) / FAR * (w - start - 4.5 * m);
    const line = (a, b, dash = []) => { ctx.setLineDash(dash); ctx.beginPath(); ctx.moveTo(...a); ctx.lineTo(...b); ctx.stroke(); ctx.setLineDash([]); };
    const note = (text, px, py, align = 'center', back = null) => {
      ctx.textAlign = align;
      if (back) { const tw = ctx.measureText(text).width; ctx.fillStyle = back; ctx.fillRect(px - tw / 2 - 6, py - 14, tw + 12, 20); }
      ctx.fillStyle = COLOR.ink; ctx.fillText(text, px, py);
    };
    ctx.font = `600 15px ${FONT}`; ctx.textBaseline = 'alphabetic'; ctx.lineJoin = 'round';

    ctx.fillStyle = '#b4bbb8'; ctx.fillRect(0, ground, w, 3);
    this.car(ctx, MODELS.car, 0, ground, m, '#3a403e');
    ctx.strokeStyle = '#5d6365'; ctx.lineWidth = 1.5; line(eye, [w, eye[1]], [5, 5]);
    ctx.font = `500 14px ${FONT}`; ctx.fillStyle = '#5d6365'; ctx.textAlign = 'right'; ctx.fillText('horizon', w, eye[1] - 8);
    ctx.font = `600 15px ${FONT}`;
    note(`camera ${frame.cam.height.toFixed(2)} m up${frame.cam.known > .5 ? '' : ' (assumed)'}`, 0, eye[1] - 32, 'left');

    if (o) {
      const lead = o.id === frame.lead?.id, foot = [x(o.z), ground], model = MODELS[o.cls] ?? MODELS.car;
      this.car(ctx, model, foot[0], ground, m, lead && frame.level !== 'clear' ? COLOR[frame.level] : '#a9b1ae');
      ctx.strokeStyle = COLOR.ink; ctx.lineWidth = 2; line(eye, foot);
      const angle = Math.atan(frame.cam.height / o.z) * 180 / Math.PI, y = ground + 22;
      note(`${angle.toFixed(1)}°`, (eye[0] + foot[0]) / 2, eye[1] - 8);
      ctx.lineWidth = 1.5; line([eye[0], y], [foot[0], y]);
      for (const e of [eye[0], foot[0]]) line([e, y - 6], [e, y + 6]);
      note(metres(o.z), (eye[0] + foot[0]) / 2, y + 5, 'center', '#fff');
    }
    ctx.fillStyle = COLOR.ink; ctx.beginPath(); ctx.arc(...eye, 5, 0, 7); ctx.fill();
    ctx.strokeStyle = '#fff'; ctx.lineWidth = 1.5; ctx.stroke();
  }

  car(ctx, { parts, wheels }, x, ground, m, color) {
    parts.forEach(([faces, glass]) => {
      ctx.beginPath();
      for (const [, y, z] of faces[0].points) ctx.lineTo(x + z * m, ground - y * m);
      ctx.closePath(); ctx.fillStyle = glass ? '#59615e' : color; ctx.fill();
    });
    ctx.fillStyle = '#2b2f2e';
    for (const z of wheels) { ctx.beginPath(); ctx.arc(x + z * m, ground - .34 * m, .34 * m, 0, 7); ctx.fill(); }
  }
}
