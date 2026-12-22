// The clip as one strip, coloured and labelled by the warning level. Drag it to move through the clip.
import { COLOR, FONT, fit } from './clip.js';

const PAD = 6, NAMES = { clear: 'Clear', caution: 'Caution', warning: 'Warning' };

export class Timeline {
  constructor(canvas, { seek }) {
    this.canvas = canvas;
    const time = e => { const r = canvas.getBoundingClientRect(); return Math.max(0, Math.min(1, (e.clientX - r.left - PAD) / (r.width - 2 * PAD))) * this.duration; };
    let held = false;
    canvas.addEventListener('pointerdown', e => { held = true; canvas.setPointerCapture(e.pointerId); seek(time(e), true); });
    canvas.addEventListener('pointermove', e => { if (held) seek(time(e), true); });
    for (const type of ['pointerup', 'pointercancel']) canvas.addEventListener(type, () => { if (held) seek(null, false); held = false; });
  }

  draw(clip, t, duration = clip.duration) {
    this.duration = duration;
    const { ctx, w, h } = fit(this.canvas), x = s => PAD + s / duration * (w - 2 * PAD);
    ctx.save();
    ctx.beginPath(); ctx.roundRect(PAD, PAD, w - 2 * PAD, h - 2 * PAD, 5); ctx.clip();
    ctx.fillStyle = '#dce0de'; ctx.fillRect(0, 0, w, h);
    ctx.font = `600 15px ${FONT}`; ctx.textAlign = 'left'; ctx.textBaseline = 'middle';
    for (const { level, from, to } of clip.levels()) {
      const a = x(from), b = x(to);
      ctx.fillStyle = COLOR[level]; ctx.fillRect(a, PAD, b - a + .5, h - 2 * PAD);
      if (ctx.measureText(NAMES[level]).width + 20 > b - a) continue;
      ctx.fillStyle = level === 'caution' ? COLOR.ink : '#fff'; ctx.fillText(NAMES[level], a + 10, h / 2 + 1);
    }
    ctx.restore();
    ctx.fillStyle = '#fff'; ctx.beginPath(); ctx.roundRect(x(t) - 5, 0, 10, h, 4); ctx.fill();
    ctx.fillStyle = COLOR.ink; ctx.beginPath(); ctx.roundRect(x(t) - 3, 1, 6, h - 2, 3); ctx.fill();
  }
}
