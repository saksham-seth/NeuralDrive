"""
KITTI tracking-benchmark helpers for evaluating time to collision (TTC).

The tracking labels follow each object through a drive: per frame, its track
id and 3D box in the camera frame (x right, y down, z forward, metres; the
camera moves with the car, so motion is relative to the ego car, as the
pipeline's is). That gives ground-truth closing speed, hence TTC, with no
images: the 2D boxes in the labels go through the pipeline's geometry and
tracker exactly as the distance evaluation does with the object labels.

Ground truth, per object and frame:
  z_near : forward distance to the nearest bottom corner (what box-bottom
           ranging measures; see evaluation/kitti.py);
  vz     : forward velocity, the slope of a least-squares line through the box
           centre's z over +-VZ_HALF_WINDOW frames (the corner can switch as
           the object turns; the centre moves smoothly);
  ttc    : z_near / closing speed, inf when closing at MIN_CLOSING_MPS or
           less (the pipeline's own threshold), None when vz is unknown.
This is constant-velocity TTC, the quantity the pipeline estimates. KITTI has
no near-collisions; its short TTCs come from braking traffic, oncoming lanes
and turns, where constant velocity does not hold for long.

Layout expected under the root (the tracking benchmark's "training labels"
and "camera calibration" downloads; the GPS/IMU data is not needed):
    training/label_02/0000.txt
    training/calib/0000.txt
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass

import numpy as np

from evaluation.kitti import (KittiObject, calib_group_key, inside_crop, nearest_range,
                              parse_calib_file, to_model_box)
from inference.fcw import MIN_CLOSING_MPS
from models.geometry import CropGeometry

FRAME_DT_S = 0.1          # KITTI is recorded at 10 Hz
VZ_HALF_WINDOW = 3        # ground-truth velocity: line fit over +-3 frames (0.7 s)
VZ_MIN_POINTS = 5

# KITTI type -> pipeline class. COCO has no rider: a cyclist is a bicycle to the
# pipeline (detector.CLASS_GROUP 'two_wheeler'). 'Misc' and 'DontCare' are skipped.
TRACKING_TO_PIPELINE = {'Car': 'car', 'Van': 'car', 'Truck': 'truck', 'Tram': 'train',
                        'Pedestrian': 'person', 'Person_sitting': 'person', 'Cyclist': 'bicycle'}
PIPELINE_CLASS_ID = {n: i for i, n in enumerate(
    ['person', 'rider', 'car', 'truck', 'bus', 'train', 'motorcycle', 'bicycle'])}

TTC_BINS = ((0.0, 2.0), (2.0, 4.0), (4.0, 8.0))
DEFAULT_IMAGE_SIZE = (1242, 375)


@dataclass
class TrackLabel:
    frame: int
    track_id: int
    obj: KittiObject


def parse_tracking_labels(path) -> list[TrackLabel]:
    """All labelled objects of a sequence (DontCare and Misc left out)."""
    out = []
    with open(path) as fh:
        for line in fh:
            p = line.split()
            if len(p) < 17 or p[2] not in TRACKING_TO_PIPELINE:
                continue
            out.append(TrackLabel(int(p[0]), int(p[1]), KittiObject(
                type=p[2], truncated=float(p[3]), occluded=int(float(p[4])), alpha=float(p[5]),
                box=tuple(float(v) for v in p[6:10]), dims=tuple(float(v) for v in p[10:13]),
                location=tuple(float(v) for v in p[13:16]), rotation_y=float(p[16]))))
    return out


def all_boxes(path):
    """Every 2D box in a label file, DontCare included (they reach the image edges)."""
    with open(path) as fh:
        return [tuple(float(v) for v in line.split()[6:10]) for line in fh if len(line.split()) >= 10]


def gt_motion(labels, dt=FRAME_DT_S, half_window=VZ_HALF_WINDOW, min_points=VZ_MIN_POINTS) -> dict:
    """(frame, track_id) -> {z_near, x, vz, ttc} for every label; see the module doc."""
    tracks = {}
    for lab in labels:
        tracks.setdefault(lab.track_id, []).append(lab)
    out = {}
    for tid, labs in tracks.items():
        labs.sort(key=lambda l: l.frame)
        fr = np.array([l.frame for l in labs], dtype=float)
        zc = np.array([l.obj.location[2] for l in labs])
        for k, lab in enumerate(labs):
            w = np.abs(fr - fr[k]) <= half_window
            vz = None
            if w.sum() >= min_points and np.ptp(fr[w]) >= min_points - 1:
                vz = float(np.polyfit(fr[w] * dt, zc[w], 1)[0])
            z = nearest_range(lab.obj)
            ttc = None if vz is None else (z / -vz if -vz > MIN_CLOSING_MPS else math.inf)
            out[lab.frame, tid] = {'z_near': z, 'x': lab.obj.location[0], 'vz': vz, 'ttc': ttc}
    return out


def model_box(box, crop: CropGeometry, min_frac=0.5):
    """Source-pixel box -> model-frame box clipped to the pipeline's 2:1 crop, as
    a detector would see it; None if less than min_frac of its width is inside."""
    if not inside_crop(box, crop, min_frac=min_frac):
        return None
    x1, y1, x2, y2 = to_model_box(box, crop)
    w, h = crop.crop_w * crop.scale, crop.crop_h * crop.scale
    return [max(0.0, x1), max(0.0, y1), min(w - 0.5, x2), min(h - 0.5, y2)]


def sequence_image_sizes(root, seqs, default=DEFAULT_IMAGE_SIZE) -> dict:
    """(W, H) per sequence, without the images: the largest label box edge
    over all sequences sharing a calibration (as kitti.image_sizes_from_labels)."""
    groups = {}
    for s in seqs:
        P2 = parse_calib_file(os.path.join(root, 'training', 'calib', s + '.txt'))
        g = groups.setdefault(calib_group_key(P2), {'seqs': [], 'x2': 0.0, 'y2': 0.0})
        g['seqs'].append(s)
        for b in all_boxes(os.path.join(root, 'training', 'label_02', s + '.txt')):
            g['x2'], g['y2'] = max(g['x2'], b[2]), max(g['y2'], b[3])
    sizes = {}
    for g in groups.values():
        W, H = int(round(g['x2'])) + 1, int(round(g['y2'])) + 1
        if not (W >= 0.97 * default[0] and H >= 0.97 * default[1]):
            W, H = default
        sizes.update({s: (W, H) for s in g['seqs']})
    return sizes


def ttc_error_summary(gt, pred, bins=TTC_BINS) -> dict:
    """
    TTC estimates against ground truth, per ground-truth TTC bin (s).

    available : share of object-frames with an estimate
    abs_rel   : median |pred - gt| / gt over those
    bias_rel  : median (pred - gt) / gt; negative = warns early
    within_25 : share of estimates within 25% of the ground truth
    """
    gt = np.asarray(gt, dtype=float)
    has = np.array([p is not None for p in pred])
    p = np.array([v if v is not None else np.nan for v in pred], dtype=float)
    res = {}
    for lo, hi in bins:
        m = (gt >= lo) & (gt < hi)
        n = int(m.sum())
        r = {'n': n}
        if n:
            mh = m & has
            r['available'] = float(mh.sum() / n)
            if mh.any():
                e = (p[mh] - gt[mh]) / gt[mh]
                r.update(abs_rel=float(np.median(np.abs(e))), bias_rel=float(np.median(e)),
                         within_25=float(np.mean(np.abs(e) <= 0.25)))
        res[f"{lo:g}-{hi:g} s"] = r
    return res


def runs(flags) -> list[tuple[int, int]]:
    """Inclusive (start, end) index ranges of the True runs in a boolean sequence."""
    out, start = [], None
    for i, f in enumerate(list(flags) + [False]):
        if f and start is None:
            start = i
        elif not f and start is not None:
            out.append((start, i - 1))
            start = None
    return out


def warning_agreement(gt_levels, pred_levels, dt=FRAME_DT_S, tolerance_s=0.5) -> dict:
    """
    The pipeline's warning against the same rule applied to ground truth, for
    one sequence (lists of 'clear' / 'caution' / 'warning' per frame).

    gt_episodes  : runs of ground-truth 'warning' frames; hit if the pipeline
                   shows 'warning' in the run, also extended by tolerance_s
                   either side; delay_s = first pipeline warning frame minus
                   the run's start (s, negative = early).
    pred_episodes: runs of pipeline 'warning'; 'false' if ground truth is
                   'clear' throughout the run +- tolerance_s, 'caution' if it
                   reaches caution but not warning there, else 'true'.
    """
    tol = int(round(tolerance_s / dt))
    n = len(gt_levels)
    gt_w = [g == 'warning' for g in gt_levels]
    pr_w = [p == 'warning' for p in pred_levels]
    out = {'frames': n, 'gt_episodes': [], 'pred_episodes': [],
           'confusion': {g: {p: 0 for p in ('clear', 'caution', 'warning')}
                         for g in ('clear', 'caution', 'warning')}}
    for g, p in zip(gt_levels, pred_levels):
        out['confusion'][g][p] += 1
    for s, e in runs(gt_w):
        lo, hi = max(0, s - tol), min(n - 1, e + tol)
        first = next((i for i in range(lo, hi + 1) if pr_w[i]), None)
        out['gt_episodes'].append({'start': s, 'end': e, 'hit': first is not None,
                                   'delay_s': None if first is None else (first - s) * dt})
    rank = {'clear': 0, 'caution': 1, 'warning': 2}
    for s, e in runs(pr_w):
        lo, hi = max(0, s - tol), min(n - 1, e + tol)
        top = max(rank[gt_levels[i]] for i in range(lo, hi + 1))
        out['pred_episodes'].append({'start': s, 'end': e,
                                     'kind': ('false', 'caution', 'true')[top]})
    return out
