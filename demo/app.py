"""
Gradio demo: upload a dashcam clip or pick a sample, get the annotated video.

    python demo/app.py          # http://localhost:7860

On a Hugging Face Space (SPACE_ID is set there) the page is public, so it
stores nothing about a visitor's clip and has no History or Analytics tab.
There the GPU is ZeroGPU: only the function marked @gpu has one, and it runs in
a process of its own.
"""
import hashlib
import os
import sys
import tempfile
import threading
import time

ZERO_GPU = bool(os.environ.get('SPACES_ZERO_GPU'))
if ZERO_GPU:
    # _analyse runs in a fork of this process, and thread pools do not survive a
    # fork: using one there crashes or hangs. So: no CPU thread pools. The
    # libraries read these when they load, so this has to come first.
    for _var in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
        os.environ[_var] = '1'

try:
    import spaces                    # ZeroGPU; has to be imported before torch
    gpu = spaces.GPU
except ImportError:
    def gpu(**_):
        return lambda fn: fn

os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)

import cv2
import torch
import pandas as pd
import gradio as gr

from inference.engine import DriveEngine
from inference.fcw    import warning_episodes
from inference.video  import MAX_FRAMES, iter_video, sampling, write_video

PUBLIC = bool(os.environ.get('SPACE_ID'))
if ZERO_GPU:
    cv2.setNumThreads(0)             # OpenCV has its own pool

if not PUBLIC:
    # History/Analytics tabs reuse the platform's storage layer (platform/api)
    sys.path.insert(1, os.path.join(_ROOT, 'platform'))
    from api.demo_db      import init_demo_db
    from api.demo_storage import save_analysis, get_history, get_video_events, get_analytics

# ── Config ────────────────────────────────────────────────────────────────────

CHECKPOINT = os.environ.get('MODEL_PATH', 'checkpoints/best_model.pt')
DEVICE     = os.environ.get('NEURALDRIVE_DEVICE') or (
             'mps'  if torch.backends.mps.is_available() else
             'cuda' if torch.cuda.is_available()         else 'cpu')
# Frames analysed per upload, at ~10 Hz from the start. A CPU takes ~2 s a
# frame (M3 Pro), so it gets 6 s of video.
LIVE_FRAMES = int(os.environ.get('NEURALDRIVE_MAX_FRAMES', MAX_FRAMES if DEVICE != 'cpu' else 60))
# ZeroGPU: the longest one analysis may ask the GPU for
GPU_SECONDS = int(os.environ.get('NEURALDRIVE_GPU_SECONDS', 60))

# Sample clips, with their results from scripts/precompute_demos.py --force
SAMPLES = [
    ('vid2', 'Closing on a slower car',
     'The car closes on a slower one: a caution first, then a warning at 2.5 s to collision.'),
    ('vid3', 'Suburban street', 'Parked cars on both sides and a queue ahead. No warning.'),
    ('vid1', 'Busy highway', 'Dense traffic, nothing closing fast ahead. No warning.'),
]
SAMPLE_NOTE = ('\n\n*This sample was analysed in advance. Its camera is unknown, so distances assume a '
               '90° field of view and come without intervals.*')


def _clip(name):
    return f'demo/sample_clips/{name}.mp4'


def _result(name):
    return f'demo/precomputed/{name}_output.mp4'


def _fingerprint(path):
    """SHA-256 of the file: Gradio hands over example clips from its own cache
    folder, so the path can't identify them."""
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


PRECOMPUTED = {_fingerprint(_clip(name)): (_result(name), text + SAMPLE_NOTE)
               for name, _, text in SAMPLES
               if os.path.exists(_clip(name)) and os.path.exists(_result(name))}

# ── Startup ───────────────────────────────────────────────────────────────────

if not PUBLIC:
    print("Initialising database...")
    init_demo_db()

print(f"Loading NeuralDrive on {DEVICE}...")
_engine = DriveEngine(checkpoint_path=CHECKPOINT, device=torch.device(DEVICE))
# The engine holds per-video state (tracker, horizon, EMAs), so two clips must
# never run through it at once. The Analyse button's concurrency_limit=1 makes
# Gradio queue requests; this lock is the backstop if anything else calls in.
_engine_lock = threading.Lock()
print("Ready.")


# ── Core processing ───────────────────────────────────────────────────────────

def _gpu_seconds(video_path, hfov_deg=None):
    """GPU time to ask for, with a margin: ~0.16 s per analysed frame there, plus
    decoding, plus the first call moving the models over. ZeroGPU serves short
    requests first, and long ones may never get a GPU."""
    cap = cv2.VideoCapture(video_path)
    stride, n = sampling(cap.get(cv2.CAP_PROP_FPS) or 30.0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
                         max_frames=LIVE_FRAMES)
    megapixels = cap.get(cv2.CAP_PROP_FRAME_WIDTH) * cap.get(cv2.CAP_PROP_FRAME_HEIGHT) / 1e6
    cap.release()
    return int(min(GPU_SECONDS, 12 + 0.2 * n + 0.003 * megapixels * n * stride))


@gpu(duration=_gpu_seconds)
def _analyse(video_path, hfov_deg):
    """All the model work: yields ('progress', (done, total)) after each frame
    and ('done', (results, source fps, stride)) at the end. On ZeroGPU this is
    another process: it sees _engine as it was at startup, and only what it
    yields comes back (a generator's return value is dropped)."""
    _engine.set_hfov(hfov_deg)
    steps = iter_video(video_path, _engine, max_frames=LIVE_FRAMES)
    while True:
        try:
            step = next(steps)
        except StopIteration as stop:
            yield 'done', stop.value
            return
        yield 'progress', step


def _readable(video_path):
    """Whether a first frame can be read. Checked before asking for a GPU."""
    cap = cv2.VideoCapture(video_path)
    ok = cap.isOpened() and cap.read()[0]
    cap.release()
    return ok


def _warning_text(results, dt):
    episodes = warning_episodes(results, dt)
    if not episodes:
        return "**No collision warning** in this clip."
    lines = [f"**{len(episodes)} collision warning{'s' if len(episodes) > 1 else ''}:**"]
    for e in episodes:
        ttc = f", shortest time to collision {e['min_ttc_s']:.1f} s" if e['min_ttc_s'] is not None else ""
        lines.append(f"- {e['start_s']:.1f} s to {e['end_s']:.1f} s{ttc}")
    return "\n".join(lines)


def process(video_path, hfov_deg=None, progress=gr.Progress()):
    """
    Analyse a clip. hfov_deg: the camera's horizontal FOV if known; then
    distances get calibrated 90% intervals (the collision warning works
    without it). Yields once: output video path, summary text. (A generator so
    that the video is deleted here once Gradio has copied it to its cache.)
    """
    if video_path is None:
        yield None, "Upload a clip or pick a sample first."
        return

    pre = PRECOMPUTED.get(_fingerprint(video_path))
    if pre is not None:
        yield pre
        return

    if not _readable(video_path):
        yield None, "This file could not be read as a video."
        return

    progress(0.02, desc="Loading video...")
    hfov = float(hfov_deg) if hfov_deg and hfov_deg > 0 else None
    t0 = time.time()
    with _engine_lock:
        for kind, value in _analyse(video_path, hfov):
            if kind == 'done':
                results, src_fps, stride = value
            else:
                done, total = value
                progress(0.05 + 0.72 * (done / max(total, 1)), desc=f"Analysing frame {done}/{total}...")
    print(f"Analysed {len(results)} frames in {time.time() - t0:.0f} s", flush=True)

    dt = stride / src_fps
    text = _warning_text(results, dt)
    if len(results) >= LIVE_FRAMES:
        text += (f"\n\n*Only the first {len(results) * dt:.0f} s were analysed, at {1 / dt:.0f} frames "
                 f"per second.*")
    if hfov is None:
        text += ("\n\n*Distances assume a 90° field of view. If your camera's is different they are off by "
                 "a constant factor. The time to collision barely changes.*")
    if not PUBLIC:
        video_id, events = save_analysis(os.path.basename(video_path), video_path, results, src_fps, stride)
        text += f"\n\n*Stored as clip #{video_id} with {len(events)} events: see the History tab.*"

    progress(0.80, desc="Rendering output...")
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "output.mp4")
        write_video(video_path, results, stride, path)
        yield path, text


# ── History tab ───────────────────────────────────────────────────────────────

def load_history():
    rows = get_history(limit=30)
    if not rows:
        return pd.DataFrame(columns=['ID','Clip','Duration','Warning',
                                     'Events','Analyzed'])
    return pd.DataFrame(rows)


def load_events_for_video(history_df: pd.DataFrame, evt: gr.SelectData):
    """Called when a row in the history table is clicked."""
    try:
        video_id = int(history_df.iloc[evt.index[0]]['ID'])
        events   = get_video_events(video_id)
        if not events:
            return pd.DataFrame(columns=['Type','Severity','Start',
                                         'End','Duration','Peak']), \
                   "No events for this clip."
        label = f"Events for clip #{video_id}"
        return pd.DataFrame(events), label
    except Exception as e:
        return pd.DataFrame(), f"Error: {e}"


# ── Analytics tab ─────────────────────────────────────────────────────────────

def load_analytics():
    a = get_analytics()

    # Stats markdown
    total = a['total_clips']
    if total == 0:
        stats_md = "No clips analysed yet."
        chart_df = pd.DataFrame({'Event Type': [], 'Count': []})
        return stats_md, chart_df

    stats_md = (
        f"### Totals\n\n"
        f"| Metric | Value |\n"
        f"|--------|-------|\n"
        f"| Clips analysed | **{total}** |\n"
        f"| Total footage | **{a['total_duration_hours']} hrs** |\n"
        f"| Frames with a collision warning | **{100 * a['warning_frame_share']:.1f}%** |\n"
        f"| Total events detected | "
        f"**{sum(a['events_by_type'].values())}** |"
    )

    # Events bar chart data
    event_labels = {
        'FCW_WARNING'     : 'Collision Warning',
        'CLOSE_FOLLOWING' : 'Close Following',
        'PEDESTRIAN_ALERT': 'Pedestrian Alert',
    }
    chart_data = [
        {'Event Type': event_labels.get(k, k), 'Count': v}
        for k, v in a['events_by_type'].items()
    ]
    chart_df = pd.DataFrame(chart_data) if chart_data else \
               pd.DataFrame({'Event Type': ['No events yet'], 'Count': [0]})

    return stats_md, chart_df


# ── CSS ───────────────────────────────────────────────────────────────────────

CSS = """
.gradio-container { max-width: 1200px !important; margin: 0 auto !important; }
.panel-key { font-size: .85rem; opacity: .75; }
"""

# ── Interface ─────────────────────────────────────────────────────────────────

THEME = gr.themes.Default(primary_hue="blue", neutral_hue="slate")

INTRO = """
# NeuralDrive

Collision warning from a single dashcam. It tracks the vehicles and people ahead, estimates their
distance from the geometry of the road, and warns when the time to collision drops below 2.5 s.
[Code, method and evaluation](https://github.com/saksham-seth/NeuralDrive)
"""
UPLOAD_NOTE = (f"Up to {LIVE_FRAMES / 10:.0f} s of a clip are analysed, from its start. "
               "This is a research demo, not a safety device.")
if PUBLIC:
    UPLOAD_NOTE += (" Uploads share a free GPU with a daily limit per visitor; being logged in to Hugging "
                    "Face raises it. The samples always work."
                    "\n\nClips are processed on Hugging Face's servers. This app does not log or publish them, "
                    "and deletes them after about an hour.")

# delete_cache: every 10 min, remove uploads and results older than 1 h (samples are kept)
with gr.Blocks(title="NeuralDrive", delete_cache=(600, 3600)) as demo:

    gr.Markdown(INTRO)

    with gr.Tabs():

        # ──────────────────────────────────────────────────────────────────────
        with gr.Tab("Analyse a clip"):
            with gr.Row():
                with gr.Column(scale=1, min_width=300):
                    video_in = gr.Video(label="Dashcam clip", height=200, sources=["upload"])
                    samples_at = gr.Column()
                    fov_in   = gr.Number(
                        label="Camera's horizontal field of view, in degrees",
                        value=0, minimum=0, maximum=170,
                        info="Optional, 0 if unknown. With it, distances are to scale and get 90% intervals.")
                    run_btn  = gr.Button("Analyse", variant="primary")
                    gr.Markdown(UPLOAD_NOTE, elem_classes=["panel-key"])

                with gr.Column(scale=2):
                    video_out = gr.Video(
                        label="Result", autoplay=True, height=480, interactive=False,
                        value=_result(SAMPLES[0][0]) if PRECOMPUTED else None)
                    text_out = gr.Markdown(SAMPLES[0][2] + SAMPLE_NOTE if PRECOMPUTED else "")
                    gr.Markdown(
                        "**Top left:** the scene, with distances and the warning. "
                        "**Top right:** bird's-eye view. "
                        "**Bottom left:** relative depth (display only). "
                        "**Bottom right:** where the segmentation is uncertain.",
                        elem_classes=["panel-key"])

            with samples_at:
                gr.Examples(
                    examples=[[_clip(name)] for name, _, _ in SAMPLES],
                    example_labels=[label for _, label, _ in SAMPLES],
                    inputs=video_in, outputs=[video_out, text_out], fn=process,
                    run_on_click=True, cache_examples=False, label="Samples")

            run_btn.click(
                fn=process,
                inputs=[video_in, fov_in],
                outputs=[video_out, text_out],
                concurrency_limit=1,   # one shared engine: queue, don't overlap
            )

        if not PUBLIC:
            # ──────────────────────────────────────────────────────────────────────
            with gr.Tab("History"):
                gr.Markdown(
                    "Every clip you analyse is stored here, on this machine. "
                    "Click any row to see its safety events."
                )

                with gr.Row():
                    refresh_hist = gr.Button("Refresh", size="sm", variant="secondary")

                history_table = gr.DataFrame(
                    value=load_history,
                    label="Analysed clips",
                    interactive=False,
                    wrap=True,
                )

                with gr.Row():
                    events_label = gr.Markdown("*Click a row above to see its events.*")

                events_table = gr.DataFrame(
                    label="Safety Events",
                    interactive=False,
                    visible=True,
                )

                # Wire up row click → events panel
                history_table.select(
                    fn=load_events_for_video,
                    inputs=[history_table],
                    outputs=[events_table, events_label],
                )

                refresh_hist.click(fn=load_history, outputs=[history_table])

            # ──────────────────────────────────────────────────────────────────────
            with gr.Tab("Statistics"):
                gr.Markdown(
                    "Totals over all analysed clips. Close following and pedestrian alerts are simple "
                    "rules that have not been checked against ground truth."
                )

                with gr.Row():
                    refresh_analytics = gr.Button("Refresh", size="sm",
                                                  variant="secondary")

                with gr.Row():
                    with gr.Column(scale=1):
                        stats_md = gr.Markdown(value="Click **Refresh** to load statistics.")

                    with gr.Column(scale=2):
                        events_chart = gr.BarPlot(
                            value=pd.DataFrame({'Event Type': [], 'Count': []}),
                            x="Event Type",
                            y="Count",
                            title="Safety Events by Type",
                            color="Event Type",
                            y_lim=[0, None],
                            height=300,
                        )

                refresh_analytics.click(
                    fn=load_analytics,
                    outputs=[stats_md, events_chart],
                )

                # Also load on tab open
                demo.load(fn=load_analytics, outputs=[stats_md, events_chart])

    # Auto-loop all video elements
    demo.load(
        None,
        js="""() => {
            const loop = () => {
                document.querySelectorAll('video').forEach(v => {
                    v.loop = true; v.muted = true;
                });
            };
            loop();
            setInterval(loop, 2000);
        }""",
    )


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False, theme=THEME, css=CSS,
                max_file_size="200mb")
