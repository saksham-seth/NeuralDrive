import { Clip, metres } from './clip.js';
import { KEYS, Scene } from './scene.js';
import { Side } from './side.js';
import { Timeline } from './timeline.js';
import { World } from './world.js';

const CLIENT = 'https://cdn.jsdelivr.net/npm/@gradio/client@2.3.1/dist/index.min.js';
const SAMPLES = [['vid2', 'Closing on a slower car'], ['vid3', 'Suburban street'], ['vid1', 'Busy highway']];

const $ = id => document.getElementById(id);
const video = $('video'), calm = matchMedia('(prefers-reduced-motion: reduce)').matches;
const state = { clip: null, t: 0, hover: {}, pinned: null, job: null, live: null };

// ---- drawing: one pass per video frame, or per frame of the screen while something is being dragged

let queued = false;
const redraw = () => { if (!queued) { queued = true; requestAnimationFrame(() => { queued = false; draw(); }); } };
const scene = new Scene($('overlay')), world = new World($('world'), redraw), side = new Side($('side'));
const timeline = new Timeline($('timeline'), { seek });
timeline.changed = redraw;

function draw() {
  const { clip, live, t } = state;
  if (!clip) return;
  const frame = state.frame = live ? clip.frames.at(-1) : clip.at(t), focus = state.hover.id ?? state.pinned, half = clip.lane_half_width;
  const picture = live ? live.still : video.readyState > 1 && video;          // nothing to draw on until it has loaded
  if (picture) scene.draw(frame, picture, half, focus, state.hover.probe); else scene.clear();
  world.draw(frame, half, focus, state.hover.probe);
  side.draw(frame, focus);
  timeline.draw(clip, live ? (clip.frames.length - 1) * clip.dt : t, live ? Math.max(1, live.total - 1) * clip.dt : undefined);
  sign(frame);
  detail(frame, focus);
}

function sign(frame) {
  if (!frame) return;
  const { lead, level } = frame, closing = level !== 'clear' && lead?.ttc != null;
  $('sign').dataset.level = level;
  $('sign-title').textContent = level[0].toUpperCase() + level.slice(1);
  $('sign-value').textContent = closing ? `${lead.ttc.toFixed(1)} s` : lead ? metres(lead.z) : '';
  $('sign-note').textContent = closing ? `to collision with the ${lead.cls} ${metres(lead.z)} ahead` : lead ? `to the ${lead.cls} ahead` : 'Nothing ahead in the lane';
}

function detail(frame, id) {
  const o = frame?.objects.find(p => p.id === id), box = $('detail');
  box.hidden = !o;
  if (!o) return;
  const rows = [];
  if (o.z != null) {
    rows.push(['Distance', (o.bound ? 'under ' : '') + metres(o.z)]);
    if (o.between) rows.push(['90% between', `${Math.round(o.between[0])} and ${Math.round(o.between[1])} m`]);
    rows.push(['To the side', Math.abs(o.x) < .5 ? 'straight ahead' : `${Math.abs(o.x).toFixed(1)} m ${o.x < 0 ? 'left' : 'right'}`]);
  } else rows.push(['Distance', 'unknown']);
  if (o.vz != null) rows.push([o.vz < 0 ? 'Closing at' : 'Pulling away at', `${Math.abs(o.vz).toFixed(1)} m/s`]);
  if (o.ttc != null) rows.push(['To collision', `${o.ttc.toFixed(1)} s`]);
  const make = (tag, text, name) => Object.assign(document.createElement(tag), { textContent: text, className: name ?? '' });
  box.replaceChildren(make('dt', `${o.cls[0].toUpperCase()}${o.cls.slice(1)} ${o.id}`, 'name'), ...rows.flatMap(([k, v]) => [make('dt', k), make('dd', v)]));
  const s = scene.s, W = $('scene').clientWidth, H = $('scene').clientHeight, w = box.offsetWidth, h = box.offsetHeight;
  const right = o.box[2] * s + 12, x = right + w < W - 6 ? right : Math.max(6, o.box[0] * s - w - 12);
  box.style.transform = `translate(${Math.round(x)}px, ${Math.round(Math.max(6, Math.min(H - h - 6, o.box[1] * s)))}px)`;
}

// ---- playback

if ('requestVideoFrameCallback' in video) {
  // The exact time of the frame on screen, so that boxes never lag the picture
  const step = (_, meta) => { state.t = meta.mediaTime; if (!state.live) draw(); video.requestVideoFrameCallback(step); };
  video.requestVideoFrameCallback(step);
} else {
  const step = () => { if (!state.live && state.t !== video.currentTime) { state.t = video.currentTime; draw(); } requestAnimationFrame(step); };
  requestAnimationFrame(step);
}
video.addEventListener('loadeddata', redraw);

const paused = () => { const p = video.paused && !resume; $('play').classList.toggle('paused', p); $('play').setAttribute('aria-label', p ? 'Play' : 'Pause'); };
let resume = false, target = null;
video.addEventListener('play', paused);
video.addEventListener('pause', paused);
const toggle = () => { if (!state.live) video.paused ? video.play() : video.pause(); };
$('play').onclick = toggle;

/** Scrub: pause while held, one seek at a time, always ending on the last place asked for. */
function seek(t, held) {
  if (state.live) return;
  if (held && !video.paused) { resume = true; video.pause(); }
  if (t != null) { target = Math.min(t, state.clip.duration); if (!video.seeking) video.currentTime = target; }
  if (!held && resume) { resume = false; video.play(); }
}
video.addEventListener('seeked', () => { redraw(); if (target != null && Math.abs(video.currentTime - target) > .02) video.currentTime = target; else target = null; });

const SPEEDS = [1, .5, .25];
const speed = v => { video.playbackRate = v; $('speed').textContent = `${v}x`; };
$('speed').onclick = () => speed(SPEEDS[(SPEEDS.indexOf(video.playbackRate) + 1) % SPEEDS.length]);

addEventListener('keydown', e => {
  if (e.target.closest('input, dialog, [role=slider].divider') || e.metaKey || e.ctrlKey || !state.clip) return;
  if (e.key === ' ' && !e.target.closest('button')) { e.preventDefault(); toggle(); }
  else if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') { e.preventDefault(); video.pause(); seek(Math.max(0, state.t + (e.key === 'ArrowLeft' ? -1 : 1) * state.clip.dt), false); }
});

// ---- map layers and the divider

const divider = $('divider');
function split(x) { scene.split = Math.max(0, Math.min(1, x)); divider.style.left = `${scene.split * 100}%`; divider.setAttribute('aria-valuenow', Math.round(scene.split * 100)); redraw(); }
$('views').onchange = e => {
  scene.view = e.target.value;
  $('key').innerHTML = KEYS[scene.view];
  divider.hidden = scene.view === 'camera';
  split(scene.split);
};
divider.addEventListener('pointerdown', e => divider.setPointerCapture(e.pointerId));
divider.addEventListener('pointermove', e => { if (divider.hasPointerCapture(e.pointerId)) { const r = $('scene').getBoundingClientRect(); split((e.clientX - r.left) / r.width); } });
divider.addEventListener('keydown', e => { const d = { ArrowLeft: -.02, ArrowRight: .02 }[e.key]; if (d) { e.preventDefault(); split(scene.split + d); } });

// ---- pointing at things: the same vehicle lights up in both views

for (const [canvas, view] of [[$('overlay'), scene], [$('world'), world]]) {
  const at = e => { const r = canvas.getBoundingClientRect(); return view.pick(state.frame, e.clientX - r.left, e.clientY - r.top); };
  canvas.addEventListener('pointermove', e => { if (e.pointerType === 'mouse' && !world.dragging()) { state.hover = at(e); canvas.style.cursor = state.hover.id != null ? 'pointer' : ''; redraw(); } });
  canvas.addEventListener('pointerleave', () => { state.hover = {}; redraw(); });
}
$('overlay').addEventListener('click', e => {
  const r = e.target.getBoundingClientRect(), { id } = scene.pick(state.frame, e.clientX - r.left, e.clientY - r.top);
  if (id != null) state.pinned = state.pinned === id ? null : id;
  else if (state.pinned != null) state.pinned = null;
  else toggle();
  redraw();
});

// ---- clips

const cache = {};
const load = name => cache[name] ??= fetch(`samples/${name}.json`).then(r => { if (!r.ok) throw Error(`samples/${name}.json: ${r.status}`); return r.json(); }).then(d => new Clip(d));

function show(clip, src, poster) {
  Object.assign(state, { clip, live: null, t: 0, pinned: null, hover: {} });
  target = null; resume = false;
  $('progress').hidden = true; $('bar').classList.remove('live');
  video.hidden = false; video.poster = poster ?? ''; video.src = src;
  speed(1);
  if (calm) paused(); else video.play().catch(paused);
  redraw();
}

function press(name) { for (const b of $('samples').children) b.setAttribute('aria-pressed', b.dataset.name === name); }
async function sample(name) {
  state.job?.cancel(); state.job = null; state.want = name;
  press(name); fail(null);
  try { const clip = await load(name); if (state.want === name) show(clip, `samples/${name}.mp4`, `samples/${name}.jpg`); }
  catch { fail('This clip did not load. Check your connection and try again.'); }
}

for (const [name, title] of SAMPLES) {
  const b = document.createElement('button');
  b.className = 'clip'; b.dataset.name = name; b.onclick = () => sample(name);
  b.innerHTML = `<img src="samples/${name}.jpg" alt="" width="960" height="480"><svg viewBox="0 0 100 1" preserveAspectRatio="none" aria-hidden="true"></svg>`;
  b.append(title);
  $('samples').append(b);
}
/** Under each thumbnail: when its warning is on. */
function stripes() {
  for (const b of $('samples').children) load(b.dataset.name).then(clip => {
    b.querySelector('svg').innerHTML = clip.alerts().map(a => `<rect x="${a.from / clip.duration * 100}" width="${(a.to - a.from) / clip.duration * 100}" height="1" fill="var(--${a.level})"/>`).join('');
  }).catch(() => {});
}

function fail(message) { $('error').hidden = !message; $('error').textContent = message ?? ''; if (message) $('error').scrollIntoView({ block: 'nearest' }); }

// ---- your own clip

$('pick').onclick = () => $('file').click();
$('file').onchange = e => { const [f] = e.target.files; e.target.value = ''; if (f) ask(f); };
let depth = 0;
addEventListener('dragenter', e => { if (e.dataTransfer?.types.includes('Files')) { depth++; document.body.classList.add('drop'); } });
addEventListener('dragleave', () => { if (depth && !--depth) document.body.classList.remove('drop'); });
addEventListener('dragover', e => e.preventDefault());
addEventListener('drop', e => { e.preventDefault(); depth = 0; document.body.classList.remove('drop'); const f = e.dataTransfer?.files[0]; if (f) ask(f); });

function ask(file) {
  $('file-name').textContent = file.name;
  $('dialog').returnValue = '';
  $('dialog').onclose = () => { if ($('dialog').returnValue === 'go') analyse(file, Number($('lens').value) || null); };
  $('dialog').showModal();
  $('go').focus();
}

const say = text => { $('progress').hidden = false; $('progress-text').textContent = text; };

/** Send a clip off and draw each frame's result as it comes back; then play the finished video. */
async function analyse(file, lens) {
  state.job?.cancel();
  let over = false;
  const job = state.job = { cancel() { over = true; this.stop?.(); } };
  const back = state.want ?? SAMPLES[0][0];
  const end = message => { if (state.job === job) { state.job = null; $('progress').hidden = true; if (state.live) sample(back); if (message) fail(message); } };
  $('cancel').onclick = () => { job.cancel(); end(); };
  fail(null); say('Uploading');
  try {
    const { Client, handle_file } = await import(CLIENT);
    const app = await Client.connect(new URL('.', location.href).href, { events: ['data', 'status'] });
    if (over) return;
    const run = app.submit('/analyse', { video: Object.assign(handle_file(file), { orig_name: file.name }), lens_deg: lens });
    job.stop = () => run.cancel();
    for await (const m of run) {
      if (over) return;
      if (m.type === 'status') {
        if (m.stage === 'error') throw Error(m.message || 'The server stopped');
        if (m.stage === 'pending' && !state.live) say(m.position > 0 ? `${m.position} ahead of you in the queue` : 'Waiting to start');
      } else if (m.type === 'data') await update(m.data[0], over);
      if (m.type === 'data' && m.data[0].video) { state.job = null; return; }
    }
    throw Error('The server stopped before it was done');
  } catch (e) {
    if (!over) end(reason(String(e?.message ?? e)));
  }
}

async function update(m) {
  if (m.error) throw Error(m.error);
  if (m.frame) {
    if (!state.live) {
      Object.assign(state, { clip: new Clip({ ...m.clip, frames: [] }), live: { total: m.total, still: null }, pinned: null, hover: {} });
      $('bar').classList.add('live');
      scrollTo(0, 0);
      video.pause(); video.hidden = true; press(null); scene.view = 'camera'; divider.hidden = true; $('key').innerHTML = '';
      document.querySelector('[name=view][value=camera]').checked = true;
    }
    state.clip.frames.push(m.frame);
    if (m.image) { const still = new Image(); still.src = m.image; await still.decode().catch(() => {}); if (state.live) state.live.still = still; }
    say(`Frame ${m.done} of ${m.total}`);
    redraw();
  } else if (m.video) {
    show(new Clip({ ...m.clip, frames: m.frames }), m.video);
  } else if (m.step) say(m.step);
}

function reason(text) {
  text = new DOMParser().parseFromString(text, 'text/html').body.textContent.trim();
  if (/quota/i.test(text)) return "Today's free GPU time on Hugging Face is used up. The sample clips still play.";
  if (/no gpu|gpu was available|gpu task aborted/i.test(text)) return 'No GPU was free just now. Try again in a minute.';
  return text.length > 5 ? text : 'That did not work. Try again, or try another clip.';
}

// ---- start

for (const c of ['scene', 'world', 'timeline', 'side']) new ResizeObserver(redraw).observe($(c));
document.fonts?.ready.then(redraw);
fetch('setup').then(r => r.json()).then(s => { $('max-seconds').textContent = s.max_seconds; $('history').hidden = !s.history; }).catch(() => {});
sample(SAMPLES[0][0]).then(stripes);
