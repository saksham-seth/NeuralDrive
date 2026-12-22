"""
Tracking report on dashcam clips that have no tracking ground truth.

Runs the pipeline's detector, ground-plane geometry and tracker on the frames
the demo processes (as inference/video.py samples them: ~10 Hz) and
reports PROXY metrics. They show fragmentation and noise, not accuracy:

  IDs            distinct confirmed track IDs (fewer = less fragmentation)
  mean track     mean lifetime of a track, seconds
  shown/conf     boxes displayed / confident detections (>= 0.5); below 1
                 because a new track is shown from its second sighting
  |dv| / frame   median frame-to-frame change of a track's velocity (m/s)
  NIS            normalised innovation squared of the range Kalman filter.
                 Mean 2 = the noise model fits; the 99.9% bound is 13.8.

Usage:
  python scripts/tracking_report.py                      # the three sample clips
  python scripts/tracking_report.py my_clip.mp4 --out results/tracking
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from inference.engine import to_model_frame
from inference.pipeline import MIN_SCORE, WarningPipeline, measure_bend
from inference.video import LENS_FRAMES, MAX_FRAMES, sampling, spread_frames
from models.detector import Detector, is_ego_vehicle
from models.geometry import MODEL_H, MODEL_W, compute_crop
from models.prediction import tracker as tracker_mod
from models.segformer_module import SegFormerModule

SAMPLE_CLIPS = [f'demo/sample_clips/vid{i}.mp4' for i in (1, 2, 3)]


def detect(detector, rgb):
    crop = compute_crop(*rgb.shape[:2], MODEL_H, MODEL_W)
    return detector.detect(rgb[crop.y0:crop.y0 + crop.crop_h, crop.x0:crop.x0 + crop.crop_w],
                           (MODEL_H, MODEL_W), score_threshold=MIN_SCORE)


def run_clip(path, detector, max_frames=MAX_FRAMES, segformer=None):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    stride, n_frames = sampling(fps, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), max_frames=max_frames)
    looked_at = list(spread_frames(cap, stride * n_frames, LENS_FRAMES))
    cap.release()
    cap = cv2.VideoCapture(path)
    pipe = WarningPipeline()
    pipe.reset(frame_dt=stride / fps, bend=measure_bend(looked_at, [detect(detector, f) for f in looked_at]))
    nis = []
    orig = tracker_mod.RangeKF.update

    def logged(self, xz, sigma):               # record NIS with the range it came from
        v = orig(self, xz, sigma)
        nis.append((float(xz[1]), v))
        return v

    tracker_mod.RangeKF.update = logged
    frames, k = [], 0
    try:
        while len(frames) < n_frames:
            ok, bgr = cap.read()
            if not ok:
                break
            if k % stride == 0:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                H, W = rgb.shape[:2]
                dets = detect(detector, rgb)
                seg = None
                if segformer is not None:
                    with torch.no_grad():
                        seg = segformer.predict(to_model_frame(rgb)).argmax(0).numpy()
                confident = sum(d['confidence'] >= pipe.tracker.high_thresh
                                and not is_ego_vehicle(d['box'], MODEL_H, MODEL_W) for d in dets)
                frames.append((confident, pipe.track_frame(dets, seg, H, W)[0]))
            k += 1
    finally:
        tracker_mod.RangeKF.update = orig
        cap.release()
    return frames, stride / fps, nis


def summarise(frames, dt, nis):
    lengths, last, jitter = {}, {}, []
    for _, out in frames:
        for d in out:
            t = d['track_id']
            lengths[t] = lengths.get(t, 0) + 1
            if d['velocity_sigma'] is not None:
                if t in last:
                    jitter.append(abs(d['velocity'] - last[t]))
                last[t] = d['velocity']
    L = np.array(list(lengths.values()) or [0]) * dt
    z = np.array([n[0] for n in nis]); v = np.array([n[1] for n in nis])
    near, far = v[z < 20], v[z >= 20]
    return {
        'frames': len(frames), 'frame_dt_s': dt, 'ids': len(lengths),
        'mean_track_s': float(L.mean()), 'share_tracks_ge_2s': float((L >= 2).mean()),
        'shown_per_confident': sum(len(o) for _, o in frames) / max(1, sum(c for c, _ in frames)),
        'median_dv_per_frame': float(np.median(jitter)) if jitter else None,
        'nis_mean': float(v.mean()) if len(v) else None,
        'nis_median': float(np.median(v)) if len(v) else None,
        'nis_mean_under_20m': float(near.mean()) if len(near) else None,
        'nis_mean_20m_plus': float(far.mean()) if len(far) else None,
        'nis_share_over_999': float((v > 13.8).mean()) if len(v) else None,
        'range_updates': int(len(v)),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('videos', nargs='*', default=SAMPLE_CLIPS)
    ap.add_argument('--max-frames', type=int, default=MAX_FRAMES)
    ap.add_argument('--out', default='results/tracking')
    ap.add_argument('--device', default='mps' if torch.backends.mps.is_available() else 'cpu')
    ap.add_argument('--no-seg', action='store_true',
                    help='skip SegFormer: no occluder test on box bottoms (the engine has it)')
    args = ap.parse_args()

    det = Detector(device=torch.device(args.device))
    segformer = None if args.no_seg else SegFormerModule(torch.device(args.device))
    res = {}
    for v in args.videos:
        res[os.path.basename(v)] = summarise(*run_clip(v, det, args.max_frames, segformer=segformer))

    f = lambda x, p=2: 'n/a' if x is None else f"{x:.{p}f}"
    lines = ["| Clip | IDs | Mean track | Tracks >= 2 s | Shown / confident | Median abs. dv per frame "
             "| NIS mean (<20 m / 20 m+) | NIS median | NIS > 99.9% bound |",
             "|---|---|---|---|---|---|---|---|---|"]
    for name, r in res.items():
        lines.append(f"| {name} | {r['ids']} | {f(r['mean_track_s'], 1)} s | {100 * r['share_tracks_ge_2s']:.0f}% "
                     f"| {f(r['shown_per_confident'])} | {f(r['median_dv_per_frame'])} m/s "
                     f"| {f(r['nis_mean'])} ({f(r['nis_mean_under_20m'])} / {f(r['nis_mean_20m_plus'])}) "
                     f"| {f(r['nis_median'])} | {100 * r['nis_share_over_999']:.1f}% |")
    md = "\n".join(lines) + "\n"
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, 'tracking_report.json'), 'w') as fh:
        json.dump(res, fh, indent=2)
    with open(os.path.join(args.out, 'tracking_report.md'), 'w') as fh:
        fh.write(md)
    print(md)


if __name__ == '__main__':
    main()
