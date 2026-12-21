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


def write_video_smooth(frames, src_fps, stride, path):
    """
    Write processed frames to MP4 at the original video framerate.

    Between each pair of processed frames we generate (stride - 1) intermediate
    frames using linear blending. This gives the output the same duration and
    speed as the source clip at full framerate — no slow motion, no choppiness.

    Why linear blending works here:
    - Camera view: segmentation colours between adjacent frames blend naturally
      since scene elements don't move much across 4 source frames
    - BEV: vehicle positions glide smoothly between sampled positions
    - Depth / uncertainty: smooth gradient transitions

    The only visual artifact is slight motion blur on fast-moving text labels,
    which is imperceptible at normal playback speed.
    """
    if not frames:
        return

    os.makedirs(os.path.dirname(os.path.abspath(path)) or '.', exist_ok=True)

    h, w    = frames[0].shape[:2]
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        tmp_path = tmp.name

    writer = cv2.VideoWriter(
        tmp_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        src_fps,
        (w, h),
    )

    for i, frame in enumerate(frames):
        # Write the processed frame
        writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))

        # Fill the gap to the next processed frame with blended intermediates
        if i < len(frames) - 1 and stride > 1:
            curr_f = frame.astype(np.float32)
            next_f = frames[i + 1].astype(np.float32)

            for j in range(1, stride):
                t       = j / stride   # 0 < t < 1
                blended = (curr_f * (1.0 - t) + next_f * t).clip(0, 255).astype(np.uint8)
                writer.write(cv2.cvtColor(blended, cv2.COLOR_RGB2BGR))

    writer.release()

    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i", tmp_path,
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            path,
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    os.remove(tmp_path)