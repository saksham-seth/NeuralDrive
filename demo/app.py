"""
The demo: pick a sample or upload a dashcam clip and watch the warning work.

    python demo/app.py          # http://localhost:7860

The page (demo/web) is plain HTML and JavaScript. It gets a video and, for every
analysed frame, the numbers the pipeline measured, and draws the rest itself.
Gradio's server runs the queue and the uploads.

On a Hugging Face Space (SPACE_ID is set there) the page is public, so nothing
about a visitor's clip is stored. There the GPU is ZeroGPU: only the function
marked @gpu has one, and it runs in a process of its own.
"""
import os
import sys
import tempfile
import threading
import time
import uuid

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
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import cv2
import torch
import gradio as gr
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from gradio.utils import get_upload_folder

from demo.files import forget_old, uploaded_path
from inference.engine import DriveEngine
from inference.video import MAX_FRAMES, iter_video, sampling
from visualization.web import ClipPacker, clip_info, preview_jpeg, source_size, write_clip_video

PUBLIC = bool(os.environ.get('SPACE_ID'))
if ZERO_GPU:
    cv2.setNumThreads(0)             # OpenCV has its own pool

DEVICE = os.environ.get('NEURALDRIVE_DEVICE') or ('mps' if torch.backends.mps.is_available() else
                                                  'cuda' if torch.cuda.is_available() else 'cpu')
# Frames analysed per upload, at ~10 Hz from the start. A CPU takes ~2 s a
# frame (M3 Pro), so it gets 6 s of video.
LIVE_FRAMES = int(os.environ.get('NEURALDRIVE_MAX_FRAMES', MAX_FRAMES if DEVICE != 'cpu' else 60))
# ZeroGPU: the longest one analysis may ask the GPU for
GPU_SECONDS = int(os.environ.get('NEURALDRIVE_GPU_SECONDS', 60))
KEEP_RESULTS_S = 3600                # finished videos are deleted after this long
MAX_UPLOAD = '200mb'

WEB = os.path.join(ROOT, 'demo', 'web')
SAMPLES = os.path.join(ROOT, 'demo', 'precomputed')    # from scripts/precompute_demos.py
RESULTS = tempfile.mkdtemp(prefix='neuraldrive-')

print(f"Loading NeuralDrive on {DEVICE}...")
_engine = DriveEngine(device=torch.device(DEVICE))
# The engine holds per-video state (tracker, horizon, EMAs), so two clips must
# never run through it at once. concurrency_limit=1 below queues requests; this
# lock is the backstop if anything else calls in.
_engine_lock = threading.Lock()
print("Ready.")


def _gpu_seconds(video_path, hfov_deg=None):
    """GPU time to ask for, with a margin: ~0.16 s per analysed frame there, plus
    decoding, plus the first call moving the models over and the look at the lens. ZeroGPU serves short
    requests first, and long ones may never get a GPU."""
    cap = cv2.VideoCapture(video_path)
    stride, n = sampling(cap.get(cv2.CAP_PROP_FPS) or 30.0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
                         max_frames=LIVE_FRAMES)
    megapixels = cap.get(cv2.CAP_PROP_FRAME_WIDTH) * cap.get(cv2.CAP_PROP_FRAME_HEIGHT) / 1e6
    cap.release()
    return int(min(GPU_SECONDS, 15 + 0.2 * n + 0.003 * megapixels * n * stride))


class _Watch:
    """The engine, with each frame's result packed for the page as it passes."""

    def __init__(self, engine):
        self.engine, self.packer = engine, ClipPacker()

    def measure_bend(self, frames):
        return self.engine.measure_bend(frames)

    def reset(self, frame_dt, bend):
        self.engine.reset(frame_dt=frame_dt, bend=bend)

    def process_frame(self, rgb):
        result = self.engine.process_frame(rgb)
        self.frame, self.image = self.packer.pack(result), preview_jpeg(rgb)
        return result


@gpu(duration=_gpu_seconds)
def _analyse(video_path, hfov_deg):
    """All the model work: yields ('frame', (done, total, packed frame, jpeg))
    after each frame and ('done', (results, source fps, stride)) at the end. On
    ZeroGPU this is another process: it sees _engine as it was at startup, and
    only what it yields comes back (a generator's return value is dropped)."""
    _engine.set_hfov(hfov_deg)
    watch = _Watch(_engine)
    steps = iter_video(video_path, watch, max_frames=LIVE_FRAMES)
    while True:
        try:
            done, total = next(steps)
        except StopIteration as stop:
            yield 'done', stop.value
            return
        yield 'frame', (done, total, watch.frame, watch.image)


def _readable(video_path):
    """Whether a first frame can be read. Checked before asking for a GPU."""
    cap = cv2.VideoCapture(video_path)
    ok = cap.isOpened() and cap.read()[0]
    cap.release()
    return ok


app = gr.Server(title='NeuralDrive')


@app.api(name='analyse', concurrency_limit=1)
def analyse(video: gr.FileData, lens_deg: float | None = None) -> dict:
    """
    Analyse an uploaded clip. lens_deg is the camera's horizontal field of view;
    with it, distances are to scale and get 90% intervals. Yields each frame's
    result, then the finished video's URL and all frames.
    """
    path = uploaded_path(video, get_upload_folder())
    if path is None:
        yield {'error': 'The upload did not arrive. Try again.'}
        return
    try:
        if not _readable(path):
            yield {'error': 'That file could not be read as a video.'}
            return
        hfov = float(lens_deg) if lens_deg and 10 <= lens_deg <= 175 else None
        size, frames, t0, info, total = source_size(path), [], time.time(), None, 0
        with _engine_lock:
            for kind, value in _analyse(path, hfov):
                if kind == 'done':
                    results, fps, stride = value
                    continue
                done, total, frame, image = value
                frames.append(frame)
                if info is None:
                    cap_fps = cv2.VideoCapture(path).get(cv2.CAP_PROP_FPS) or 30.0
                    info = clip_info(cap_fps, sampling(cap_fps, 0)[0], hfov or 90.0, hfov is not None, size)
                yield {'done': done, 'total': total, 'frame': frame, 'image': image, 'clip': info}
        print(f"Analysed {len(results)} frames in {time.time() - t0:.0f} s", flush=True)

        yield {'step': 'Writing the video'}
        forget_old(RESULTS, KEEP_RESULTS_S)
        name = f'{uuid.uuid4().hex}.mp4'
        write_clip_video(path, results, stride, os.path.join(RESULTS, name))
        if not PUBLIC:
            history.save(video.get('orig_name') or os.path.basename(path), path, results, fps, stride)
        yield {'video': f'results/{name}', 'clip': info, 'frames': frames}
    finally:
        if PUBLIC:
            os.remove(path)


@app.get('/', include_in_schema=False)
def page():
    return FileResponse(os.path.join(WEB, 'index.html'), headers={'Cache-Control': 'no-cache'})


@app.get('/setup', include_in_schema=False)
def setup():
    """What the page has to know about this server."""
    return {'max_seconds': LIVE_FRAMES // 10, 'history': not PUBLIC}


class CheckedFiles(StaticFiles):
    """Browsers may keep these files but have to ask if they changed: after an
    update, the new page with an old script or an old sample does not work."""

    def file_response(self, *args, **kwargs):
        response = super().file_response(*args, **kwargs)
        response.headers['Cache-Control'] = 'no-cache'
        return response


app.mount('/web', CheckedFiles(directory=WEB))
app.mount('/samples', CheckedFiles(directory=SAMPLES))
app.mount('/results', StaticFiles(directory=RESULTS))

if not PUBLIC:
    # Clips analysed on this machine are kept in a small database (platform/api)
    from demo import history

    @app.get('/history', include_in_schema=False)
    def history_page():
        return FileResponse(os.path.join(WEB, 'history.html'), headers={'Cache-Control': 'no-cache'})

    @app.get('/history/data', include_in_schema=False)
    def history_data():
        return history.data()


if __name__ == '__main__':
    app.launch(server_name='0.0.0.0', server_port=int(os.environ.get('PORT', 7860)), max_file_size=MAX_UPLOAD,
               show_error=True)
