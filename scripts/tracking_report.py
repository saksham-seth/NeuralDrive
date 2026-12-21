"""
Tracking report on dashcam clips that have no tracking ground truth.

Runs the pipeline's detector, ground-plane geometry and tracker on the frames
the demo processes (as inference/video.py samples them: ~10 Hz) and
reports PROXY metrics. They show fragmentation and noise, not accuracy:

  IDs            distinct confirmed track IDs (fewer = less fragmentation)
  mean track     mean lifetime of a track, seconds
  shown/conf     boxes displayed / confident detections (>= 0.5); above 1
                 means low-confidence boxes kept tracks alive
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

from inference.engine import MODEL_H, MODEL_W
from models.detector import Detector, is_ego_vehicle
from models.geometry import (CameraModel, HoodEstimator, HorizonEstimator, box_edge_sigma_px, compute_crop,
                             contact_offset_m, contact_visible)
from models.prediction import tracker as tracker_mod
from models.prediction.tracker import Tracker
from inference.video import MAX_FRAMES, sampling
from inference.engine import to_model_frame
from models.segformer_module import SegFormerModule

SAMPLE_CLIPS = [f'demo/sample_clips/vid{i}.mp4' for i in (1, 2, 3)]


def run_clip(path, detector, max_frames=MAX_FRAMES, hfov=90.0, cam_h=1.35, segformer=None):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    stride, n_frames = sampling(fps, total, max_frames=max_frames)
    dt = stride / fps
    tr = Tracker(frame_dt=dt, new_track_thresh=0.5)
    nis = []
    orig = tracker_mod.RangeKF.update

    def logged(self, xz, sigma):               # record NIS with the range it came from
        v = orig(self, xz, sigma)
        nis.append((float(xz[1]), v))
        return v

    tracker_mod.RangeKF.update = logged
    cam = hor = None
    hood = HoodEstimator()
    frames, k = [], 0
    try:
        while len(frames) < n_frames:
            ok, bgr = cap.read()
            if not ok:
                break
            if k % stride == 0:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                crop = compute_crop(*rgb.shape[:2], MODEL_H, MODEL_W)
                if cam is None:
                    cam = CameraModel.from_prior(crop, hfov, cam_h)
                    hor = HorizonEstimator(cam.horizon_v, cam_h, fit_height=True)   # as the engine
                dets = detector.detect(rgb[crop.y0:crop.y0 + crop.crop_h, crop.x0:crop.x0 + crop.crop_w],
                                       (MODEL_H, MODEL_W), score_threshold=tr.low_thresh)
                hood_row = hood.update([d['box'] for d in dets if is_ego_vehicle(d['box'], MODEL_H, MODEL_W)])
                seg = None
                if segformer is not None:                  # as the engine: boxes ending on an occluder
                    with torch.no_grad():
                        seg = segformer.predict(to_model_frame(rgb)).argmax(0).numpy()
                dets = [d for d in dets if not is_ego_vehicle(d['box'], MODEL_H, MODEL_W)]
                confident = [d for d in dets if d['confidence'] >= tr.high_thresh]
                h_old, v_old = cam.height_m, cam.horizon_v
                cam.horizon_v = hor.update(confident)
                cam.height_m = hor.height_m
                tr.apply_camera_change(cam.fy, h_old, v_old, cam.height_m, cam.horizon_v)
                for d in dets:
                    off = contact_offset_m(d['class_name'])                       # as the engine
                    wx, wz, sz, valid = cam.box_to_world(d['box'], offset_m=off)
                    d.update(world_x=wx, world_z=wz, range_sigma=sz, range_valid=valid, range_offset_m=off,
                             contact_visible=contact_visible(d['box'], hood_row, seg=seg),
                             lateral_sigma=cam.lateral_sigma(wx, wz, sz, box_edge_sigma_px(d['box'])))
                frames.append((len(confident), tr.update(dets)))
            k += 1
    finally:
        tracker_mod.RangeKF.update = orig
        cap.release()
    return frames, dt, nis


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
