import os
import cv2
import numpy as np
from tqdm import tqdm
import subprocess


# KITTI tracking's rate, where the time to collision and the warning were
# evaluated. Sampling by clip length instead (the old total // 80) processed a
# one-minute upload at ~1 Hz, too slow for the range and scale filters.
TARGET_HZ = 10.0
MAX_FRAMES = 150          # 15 s at 10 Hz; longer videos are cut, not thinned
LENS_FRAMES = 8           # looked at first, for the lens, the hood and a first calibration


def sampling(src_fps, total_frames, target_hz=TARGET_HZ, max_frames=MAX_FRAMES):
    """(stride, frames to process): every stride-th frame, as near target_hz as
    the source frame rate allows, and at most max_frames of them."""
    stride = max(1, round(src_fps / target_hz))
    n = (total_frames + stride - 1) // stride if total_frames > 0 else max_frames
    return stride, min(max_frames, n)


def source_size(video_path):
    """(width, height) of a video, (0, 0) if it cannot be read."""
    cap = cv2.VideoCapture(video_path)
    size = tuple(max(0, int(cap.get(k))) for k in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return size


def spread_frames(cap, end, n):
    """n frames (RGB) spread evenly over the first `end` ones."""
    for i in np.unique(np.linspace(0, max(end - 1, 0), n).astype(int)):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, bgr = cap.read()
        if ok:
            yield cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def iter_video(video_path, engine, max_frames=MAX_FRAMES, target_hz=TARGET_HZ):
    """
    Run the engine on every stride-th frame (see `sampling`) from the start of
    the video. Yields (frames done, frames to do) after each one and returns
    (results, source fps, stride); write_video uses the stride to fill in the
    frames between.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    src_fps  = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total    = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    stride, n_to_proc = sampling(src_fps, total, target_hz, max_frames)

    ahead = engine.look_ahead(list(spread_frames(cap, stride * n_to_proc, LENS_FRAMES)))
    cap.release()
    cap = cv2.VideoCapture(video_path)
    # Seconds between processed frames: needed to turn per-frame motion into m/s
    engine.reset(frame_dt=stride / src_fps, **ahead)
    results   = []
    frame_num = 0

    pbar = tqdm(total=n_to_proc, desc="Processing frames")

    while cap.isOpened() and len(results) < n_to_proc:
        ret, bgr = cap.read()
        if not ret:
            break
        if frame_num % stride == 0:
            rgb    = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            result = engine.process_frame(rgb)
            results.append(result)
            pbar.update(1)
            yield len(results), n_to_proc
        frame_num += 1

    pbar.close()
    cap.release()
    return results, src_fps, stride


def process_video(video_path, engine, max_frames=MAX_FRAMES, progress_callback=None,
                  target_hz=TARGET_HZ):
    """iter_video run to the end: (results, source fps, stride)."""
    steps = iter_video(video_path, engine, max_frames, target_hz)
    while True:
        try:
            done, total = next(steps)
        except StopIteration as stop:
            return stop.value
        if progress_callback:
            progress_callback(done, total)


def interpolate_result(a, b, t, rgb):
    """
    The dashboard state at fraction t (0 < t < 1) of the way from processed
    result a to the next one, b, drawn over rgb, the real source frame at that
    time (model frame).

    Boxes of tracks seen in both are interpolated linearly, with their range
    and lateral position; a track seen in only one of the two is shown during
    the half nearer to it. Depth and entropy are blended. Segmentation, the
    warning and the bird's-eye view come from the nearer result: they are only
    known at processed frames.
    """
    near = a if t < 0.5 else b
    later = {d['track_id']: d for d in b['detections'] if d.get('track_id') is not None}
    dets = []
    for d in a['detections']:
        e = later.get(d.get('track_id'))
        if e is None:
            if t < 0.5:
                dets.append(d)
            continue
        m = dict(d if t < 0.5 else e)
        m['box'] = [int(round((1 - t) * p + t * q)) for p, q in zip(d['box'], e['box'])]
        for k in ('world_x', 'world_z'):
            if d.get(k) is not None and e.get(k) is not None:
                m[k] = (1 - t) * d[k] + t * e[k]
        dets.append(m)
    if t >= 0.5:
        earlier = {d.get('track_id') for d in a['detections'] if d.get('track_id') is not None}
        dets += [e for e in b['detections']
                 if e.get('track_id') is None or e['track_id'] not in earlier]

    def blend(key):
        x, y = a.get(key), b.get(key)
        if x is None or y is None:
            return near.get(key)
        return ((1 - t) * x + t * y).astype(np.float32)

    out = dict(near)
    out.update(rgb=rgb, detections=dets, depth=blend('depth'), uncertainty=blend('uncertainty'))
    return out


def source_frames(video_path, results, stride):
    """
    (source frame as RGB, dashboard state) for every frame of the video from the
    first processed one to the last. Processed frames come with their own
    result, the ones between with an interpolated one (interpolate_result).
    """
    from inference.engine import to_model_frame

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")
    try:
        for k in range((len(results) - 1) * stride + 1):
            ok, bgr = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            i, j = divmod(k, stride)
            yield rgb, (results[i] if j == 0 else
                        interpolate_result(results[i], results[i + 1], j / stride, to_model_frame(rgb)))
    finally:
        cap.release()


def encode(frames, fps, path, crf=23, keyint=None):
    """Write RGB frames (all the same, even size) as an H.264 mp4, straight through
    a pipe. keyint: frames between keyframes; small makes seeking fast."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    ffmpeg = None
    for frame in frames:
        if ffmpeg is None:
            h, w = frame.shape[:2]
            ffmpeg = subprocess.Popen(
                ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                 "-r", f"{fps:.6f}", "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf),
                 *(["-g", str(keyint)] if keyint else []),
                 "-pix_fmt", "yuv420p", "-movflags", "+faststart", path], stdin=subprocess.PIPE)
        ffmpeg.stdin.write(np.ascontiguousarray(frame).tobytes())
    if ffmpeg is None:
        raise ValueError("no frames to write")
    ffmpeg.stdin.close()
    if ffmpeg.wait() != 0:
        raise RuntimeError(f"ffmpeg could not write {path}")


def video_fps(video_path):
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()
    return fps


def write_video(video_path, results, stride, path, compose=None):
    """
    Write the 2x2 dashboard video at the source frame rate. The frames between
    processed ones are the real source frames with interpolated annotations, not
    a cross-fade of two dashboards: that showed every box and label twice.
    """
    if not results:
        return
    if compose is None:
        from visualization.composer import make_combined_frame as compose
    encode((compose(state) for _, state in source_frames(video_path, results, stride)),
           video_fps(video_path), path)
