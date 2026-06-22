import os
import cv2
import numpy as np
from tqdm import tqdm


def process_video(video_path, engine, max_frames=300):
    """
    Run the inference engine on every frame of a video file.

    video_path : path to the input video
    engine     : DriveEngine instance (already loaded)
    max_frames : stop after this many frames (keeps demo videos short)

    Returns list of result dicts, one per frame.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    fps         = cap.get(cv2.CAP_PROP_FPS) or 20.0
    total       = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    n_frames    = min(total, max_frames)

    engine.reset()
    results = []

    with tqdm(total=n_frames, desc="Processing frames") as pbar:
        while cap.isOpened() and len(results) < max_frames:
            ret, bgr_frame = cap.read()
            if not ret:
                break

            # OpenCV loads BGR, our engine expects RGB
            rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
            result    = engine.process_frame(rgb_frame)
            results.append(result)
            pbar.update(1)

    cap.release()
    return results, fps


def save_side_by_side_video(results, fps, output_path):
    """
    Save a 2x2 grid video showing all four outputs side by side.
    Layout:
        [ camera + seg overlay ]  [ BEV map ]
        [ depth map            ]  [ uncertainty ]

    Each cell is 256x512 except BEV which we resize to 256x320
    then pad to 256x512.
    """
    if not results:
        return

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    # Determine output frame size
    sample = results[0]
    H, W   = sample['rgb'].shape[:2]       # 256, 512
    bev_h  = sample['bev_rgb'].shape[0]    # 400

    # We'll resize BEV to H x W for a uniform grid
    cell_h, cell_w = H, W
    grid_h = cell_h * 2
    grid_w = cell_w * 2

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(output_path, fourcc, fps, (grid_w, grid_h))

    for r in results:
        # Top-left: camera with detection boxes drawn
        cam = r['rgb'].copy()
        for det in r['detections']:
            x1, y1, x2, y2 = det['box']
            cv2.rectangle(cam, (x1, y1), (x2, y2), (0, 255, 0), 1)

        # Top-right: BEV map resized to cell size
        bev = cv2.resize(r['bev_rgb'], (cell_w, cell_h), interpolation=cv2.INTER_NEAREST)

        # Bottom-left: depth map colourised
        depth_rgb = _colorise_depth(r['depth'])

        # Bottom-right: uncertainty (or black if not computed yet)
        if r['uncertainty'] is not None:
            unc_rgb = _colorise_uncertainty(r['uncertainty'])
        else:
            unc_rgb = np.zeros((cell_h, cell_w, 3), dtype=np.uint8)

        # Assemble grid
        top    = np.hstack([cam, bev])
        bottom = np.hstack([depth_rgb, unc_rgb])
        grid   = np.vstack([top, bottom])

        # OpenCV expects BGR
        writer.write(cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))

    writer.release()
    print(f"Saved video: {output_path}")


def save_frame_videos(results, fps, out_dir):
    """
    Save four separate video files (one per output type).
    Gradio can display these in separate tabs.

    Returns dict mapping output name to file path.
    """
    os.makedirs(out_dir, exist_ok=True)

    keys = {
        'camera':      _make_camera_frames,
        'bev':         _make_bev_frames,
        'depth':       _make_depth_frames,
        'uncertainty': _make_uncertainty_frames,
    }

    paths = {}
    for name, frame_fn in keys.items():
        frames     = frame_fn(results)
        out_path   = os.path.join(out_dir, f"{name}.mp4")
        _write_video(frames, fps, out_path)
        paths[name] = out_path

    return paths


# -------------------------------------------------------
# Internal frame-building helpers
# -------------------------------------------------------

def _colorise_depth(depth_map):
    """Turbo-like colourmap: blue=far, red=near."""
    d   = np.clip(depth_map, 0, 1)
    rgb = np.zeros((*d.shape, 3), dtype=np.uint8)
    rgb[:, :, 0] = (d * 255).astype(np.uint8)           # red = near
    rgb[:, :, 2] = ((1 - d) * 255).astype(np.uint8)     # blue = far
    return rgb


def _colorise_uncertainty(unc_map):
    """Yellow-red colourmap: darker = certain, bright red = uncertain."""
    u   = np.clip(unc_map, 0, 1)
    rgb = np.zeros((*u.shape, 3), dtype=np.uint8)
    rgb[:, :, 0] = (u * 255).astype(np.uint8)         # red channel
    rgb[:, :, 1] = ((1 - u) * 180).astype(np.uint8)   # green dims with uncertainty
    return rgb


def _make_camera_frames(results):
    frames = []
    for r in results:
        frame = r['rgb'].copy()
        for det in r['detections']:
            x1, y1, x2, y2 = det['box']
            label = f"{det['class_name']} #{det['track_id']} {det['confidence']:.2f}"
            cv2.rectangle(frame, (x1, y1), (x2, y2), (50, 255, 50), 1)
            cv2.putText(frame, label, (x1, max(y1 - 4, 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (50, 255, 50), 1)
        # Risk score overlay
        risk = r['risk_score']
        color = (50, 200, 50) if risk < 40 else (255, 165, 0) if risk < 70 else (255, 50, 50)
        cv2.putText(frame, f"Risk: {risk:.0f}%", (8, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        frames.append(frame)
    return frames


def _make_bev_frames(results):
    # Resize BEV to match camera output size
    h, w = results[0]['rgb'].shape[:2]
    frames = []
    for r in results:
        bev = cv2.resize(r['bev_rgb'], (w, h), interpolation=cv2.INTER_NEAREST)
        frames.append(bev)
    return frames


def _make_depth_frames(results):
    return [_colorise_depth(r['depth']) for r in results]


def _make_uncertainty_frames(results):
    h, w = results[0]['rgb'].shape[:2]
    frames = []
    for r in results:
        if r['uncertainty'] is not None:
            frames.append(_colorise_uncertainty(r['uncertainty']))
        else:
            frames.append(np.zeros((h, w, 3), dtype=np.uint8))
    return frames


def _write_video(frames, fps, path):
    if not frames:
        return
    h, w = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(path, fourcc, fps, (w, h))
    for frame in frames:
        writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    writer.release()