import os
import cv2
import numpy as np
from tqdm import tqdm
import subprocess
import tempfile


def process_video(video_path, engine, max_frames=80, progress_callback=None):
    """
    Sample the video at uniform stride to stay within max_frames, then
    return both results and the stride so the writer can reconstruct
    smooth full-framerate output.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    src_fps  = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total    = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    stride   = max(1, total // max_frames)

    # Seconds between processed frames: needed to turn per-frame motion into m/s
    engine.reset(frame_dt=stride / src_fps)
    results   = []
    frame_num = 0
    n_to_proc = min(max_frames, (total + stride - 1) // stride)

    pbar = tqdm(total=n_to_proc, desc="Processing frames")

    while cap.isOpened() and len(results) < max_frames:
        ret, bgr = cap.read()
        if not ret:
            break
        if frame_num % stride == 0:
            rgb    = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            result = engine.process_frame(rgb)
            results.append(result)
            pbar.update(1)
            if progress_callback:
                progress_callback(len(results), n_to_proc)
        frame_num += 1

    pbar.close()
    cap.release()
    return results, src_fps, stride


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


def write_video(video_path, results, stride, path, compose=None):
    """
    Write the dashboard video at the source frame rate, from the first to the
    last processed frame. Processed frames show their own results. Every frame
    in between is the real source frame with interpolated annotations
    (interpolate_result), not a cross-fade of two dashboards: that showed
    every box and label twice.
    """
    if not results:
        return
    if compose is None:
        from visualization.composer import make_combined_frame as compose
    from inference.engine import to_model_frame

    os.makedirs(os.path.dirname(os.path.abspath(path)) or '.', exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        tmp_path = tmp.name
    writer = None
    last = (len(results) - 1) * stride
    try:
        for k in range(last + 1):
            ok, bgr = cap.read()
            if not ok:
                break
            i, j = divmod(k, stride)
            if j == 0:
                frame = compose(results[i])
            else:
                rgb = to_model_frame(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                frame = compose(interpolate_result(results[i], results[i + 1], j / stride, rgb))
            if writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(tmp_path, cv2.VideoWriter_fourcc(*"mp4v"), src_fps, (w, h))
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    finally:
        cap.release()
        if writer is not None:
            writer.release()

    subprocess.run(
        ["ffmpeg", "-y", "-i", tmp_path, "-c:v", "libx264", "-pix_fmt", "yuv420p",
         "-movflags", "+faststart", path],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    os.remove(tmp_path)
