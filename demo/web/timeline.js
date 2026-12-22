// The clip at a glance: distance to whatever is ahead in the lane, and when the warning was on.
import { COLOR, FONT, fit, metres } from './clip.js';

const TOP = 36, BOTTOM = 20, LEFT = 40, MAX = 60;

export class Timeline {
  constructor(canvas, { seek }) {
    this.canvas = canvas; this.hover = null;
    const time = e => { const r = canvas.getBoundingClientRect(); return Math.max(0, Math.min(1, (e.clientX - r.left - LEFT) / (r.width - LEFT))) * this.duration; };
    let held = false;
    canvas.addEventListener('pointerdown', e => { held = true; canvas.setPointerCapture(e.pointerId); seek(time(e), true); });
    canvas.addEventListener('pointermove', e => { this.hover = time(e); if (held) seek(this.hover, true); this.changed?.(); });
    for (const type of ['pointerup', 'pointercancel']) canvas.addEventListener(type, () => { if (held) seek(null, false); held = false; });
    canvas.addEventListener('pointerleave', () => { this.hover = null; this.changed?.(); });
  }

  draw(clip, t, duration = clip.duration) {
    this.duration = duration;
    const { ctx, w, h } = fit(this.canvas), x = s => LEFT + s / duration * (w - LEFT), y = z => h - BOTTOM - Math.min(z, MAX) / MAX * (h - TOP - BOTTOM);
    for (const a of clip.alerts()) {
      ctx.fillStyle = COLOR[a.level] + (a.level === 'caution' ? '' : 'e6');
      ctx.fillRect(x(a.from), TOP, Math.max(2, x(a.to) - x(a.from)), h - TOP - BOTTOM);
    }
    ctx.font = `500 13px ${FONT}`; ctx.textBaseline = 'middle'; ctx.fillStyle = '#5d6365'; ctx.lineWidth = 1;
    ctx.textAlign = 'right';
    for (const z of [0, 30, 60]) {
      ctx.strokeStyle = '#17191a1f'; ctx.beginPath(); ctx.moveTo(LEFT, y(z)); ctx.lineTo(w, y(z)); ctx.stroke();
      ctx.fillText(z ? z : '0 m', LEFT - 8, y(z) + 1);
    }
    ctx.textAlign = 'center';
    const step = duration > 9 ? 2 : 1;
    for (let s = step; s < duration - .3; s += step) ctx.fillText(`${s} s`, x(s), h - 7);
    ctx.textAlign = 'left'; ctx.font = `600 14px ${FONT}`; ctx.fillStyle = COLOR.ink;
    ctx.fillText('Distance to the vehicle ahead', LEFT, 11);

    // One line per vehicle: it breaks where the vehicle ahead changes
    ctx.strokeStyle = COLOR.ink; ctx.lineWidth = 2.25; ctx.lineJoin = 'round'; ctx.beginPath();
    let last = null;
    clip.frames.forEach((f, i) => {
      if (f.lead) ctx[last === f.lead.id ? 'lineTo' : 'moveTo'](x(i * clip.dt), y(f.lead.z));
      last = f.lead?.id ?? null;
    });
    ctx.stroke();

    ctx.fillStyle = COLOR.ink; ctx.fillRect(x(t) - 1.25, TOP - 6, 2.5, h - TOP - BOTTOM + 6);
    ctx.beginPath(); ctx.roundRect(x(t) - 6, TOP - 12, 12, 12, 3); ctx.fill();
    if (this.hover != null && this.hover <= clip.duration) this.tip(ctx, clip.at(this.hover), this.hover, x, y, w);
  }

  tip(ctx, frame, s, x, y, w) {
    const { lead } = frame, text = `${s.toFixed(1)} s` + (lead ? `, ${lead.cls} at ${metres(lead.z)}` : ', lane empty') + (lead?.ttc && frame.level !== 'clear' ? `, ${lead.ttc.toFixed(1)} s to collision` : '');
    ctx.fillStyle = '#17191a66'; ctx.fillRect(x(s) - .5, TOP, 1, y(0) - TOP);
    if (lead) { ctx.fillStyle = COLOR.ink; ctx.strokeStyle = '#fff'; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(x(s), y(lead.z), 4.5, 0, 7); ctx.fill(); ctx.stroke(); }
    ctx.font = `600 14px ${FONT}`; ctx.textAlign = 'right'; ctx.fillStyle = COLOR.ink; ctx.fillText(text, w, 11);
  }
}
