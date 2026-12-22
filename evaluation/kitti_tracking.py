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
  vx     : sideways velocity, fitted in the same way;
  ttc    : z_near / closing speed, inf when closing at MIN_CLOSING_MPS or
           less (the pipeline's own threshold), None when vz is unknown.
A ground-truth warning is the pipeline's rule applied to these: an object in the
ego lane, close in time, that will not have passed sideways by then.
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

from evaluation.kitti import (VEHICLE_TYPES, KittiObject, calib_group_key, camera_from_calib,
                              camera_from_road_plane, fit_road_plane, inside_crop, nearest_range,
                              parse_calib_file, to_model_box)
from inference.fcw import (CAUTION_TTC_S, CLEAR_OF_US_M, IN_PATH_HALF_WIDTH_M, MIN_CLOSING_MPS, ForwardCollisionWarning,
                           agreed_ttc, annotate_ttc, level_for_ttc)
from models.geometry import (MAX_RANGE_M, MODEL_H, MODEL_W, CameraModel, CropGeometry, HorizonEstimator,
                             box_edge_sigma_px, compute_crop, contact_visible)
from models.prediction.tracker import Tracker

FRAME_DT_S = 0.1          # KITTI is recorded at 10 Hz
VZ_HALF_WINDOW = 3        # ground-truth velocity: line fit over +-3 frames (0.7 s)
VZ_MIN_POINTS = 5

# KITTI type -> pipeline class. COCO has no rider: a cyclist is a bicycle to the
# pipeline (detector.CLASS_GROUP 'two_wheeler'). 'Misc' and 'DontCare' are skipped.
# The devkit calls seated people 'Person_sitting'; the label files say 'Person'.
TRACKING_TO_PIPELINE = {'Car': 'car', 'Van': 'car', 'Truck': 'truck', 'Tram': 'train',
                        'Pedestrian': 'person', 'Person': 'person', 'Person_sitting': 'person',
                        'Cyclist': 'bicycle'}
PIPELINE_CLASS_ID = {n: i for i, n in enumerate(
    ['person', 'rider', 'car', 'truck', 'bus', 'train', 'motorcycle', 'bicycle'])}

TTC_BINS = ((0.0, 2.0), (2.0, 4.0), (4.0, 8.0))
DEFAULT_IMAGE_SIZE = (1242, 375)


@dataclass
class TrackLabel:
    frame: int
    track_id: int
    obj: KittiObject


def parse_tracking_labels(path, types=tuple(TRACKING_TO_PIPELINE)) -> list[TrackLabel]:
    """All labelled objects of a sequence (DontCare and Misc left out by default)."""
    out = []
    with open(path) as fh:
        for line in fh:
            p = line.split()
            if len(p) < 17 or p[2] not in types:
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
    """(frame, track_id) -> {z_near, x, vx, vz, ttc} for every label; see the module doc."""
    tracks = {}
    for lab in labels:
        tracks.setdefault(lab.track_id, []).append(lab)
    out = {}
    for tid, labs in tracks.items():
        labs.sort(key=lambda l: l.frame)
        fr = np.array([l.frame for l in labs], dtype=float)
        xc, zc = (np.array([l.obj.location[i] for l in labs]) for i in (0, 2))
        for k, lab in enumerate(labs):
            w = np.abs(fr - fr[k]) <= half_window
            vx = vz = None
            if w.sum() >= min_points and np.ptp(fr[w]) >= min_points - 1:
                vx, vz = (float(v) for v in np.polyfit(fr[w] * dt, np.stack([xc[w], zc[w]], 1), 1)[0])
            z = nearest_range(lab.obj)
            ttc = None if vz is None else (z / -vz if -vz > MIN_CLOSING_MPS else math.inf)
            out[lab.frame, tid] = {'z_near': z, 'x': lab.obj.location[0], 'vx': vx, 'vz': vz, 'ttc': ttc}
    return out


def model_box(box, crop: CropGeometry, min_frac=0.5):
    """Source-pixel box -> model-frame box clipped to the pipeline's 2:1 crop, as
    a detector would see it; None if less than min_frac of its width is inside."""
    if not inside_crop(box, crop, min_frac=min_frac):
        return None
    x1, y1, x2, y2 = to_model_box(box, crop)
    w, h = crop.crop_w * crop.scale, crop.crop_h * crop.scale
    return [max(0.0, x1), max(0.0, y1), min(w - 0.5, x2), min(h - 0.5, y2)]


def scored_box(obj: KittiObject, crop: CropGeometry):
    """Model-frame box of an object that counts in the evaluations: at most
    partly occluded, tall enough, and at least half inside the crop; else None."""
    if obj.occluded > MAX_OCCLUDED or obj.height_px < MIN_HEIGHT_PX:
        return None
    return model_box(obj.box, crop)


def ttc_if_in_lane(g):
    """Ground-truth TTC of an object in the ego lane and in range, else None."""
    in_lane = abs(g['x']) < IN_PATH_HALF_WIDTH_M and 0.0 < g['z_near'] < MAX_RANGE_M
    return g['ttc'] if in_lane else None


def ttc_if_in_path(g):
    """The same, but None if the object only crosses the lane (inference.fcw.only_crosses)."""
    ttc = ttc_if_in_lane(g)
    return None if ttc is None or (math.isfinite(ttc) and abs(g['x'] + ttc * g['vx']) > CLEAR_OF_US_M) else ttc


def level_of(ttcs):
    """The level for the shortest of these TTCs (None = does not count)."""
    return level_for_ttc(min((t for t in ttcs if t is not None), default=None))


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


# ── The pipeline on one sequence (used by scripts/evaluate_kitti_ttc.py) ─────

MODES = ('oracle', 'truefov_selfcal', 'prior_selfcal')
# Warning rules: the shipped one, and each cue alone (ablation, truefov_selfcal runs only)
RULES = {'agreed': agreed_ttc,
         'range_rate_only': lambda d: d.get('ttc_s'),
         'box_expansion_only': lambda d: d.get('ttc_scale_s')}
PRIOR_HFOV, PRIOR_HEIGHT = 90.0, 1.35
MIN_HEIGHT_PX = 15.0          # source pixels (~10 px in the model frame)
MAX_OCCLUDED = 1
ROAD_PLANE_Z = (3.0, 80.0)
VULNERABLE = ('Pedestrian', 'Person', 'Person_sitting', 'Cyclist')
RANGE_BINS = ((0.0, 10.0), (10.0, 20.0), (20.0, 40.0), (40.0, math.inf))


def _camera(mode, P2, crop, labels):
    """(camera, horizon estimator or None, note) for one sequence."""
    if mode == 'oracle':
        pts = [(l.obj.location[1], l.obj.location[2]) for l in labels
               if l.obj.type in VEHICLE_TYPES and ROAD_PLANE_Z[0] < l.obj.location[2] < ROAD_PLANE_Z[1]]
        if len(pts) >= 30:
            return camera_from_road_plane(P2, crop, *fit_road_plane(*np.array(pts).T)), None, 'road plane'
        return camera_from_calib(P2, crop), None, 'level (too few labels for a road plane)'
    prior = CameraModel.from_prior(crop, PRIOR_HFOV, PRIOR_HEIGHT)
    base = camera_from_calib(P2, crop) if mode == 'truefov_selfcal' else prior
    cam = CameraModel(**{**base.__dict__, 'height_m': PRIOR_HEIGHT})
    return cam, HorizonEstimator(prior.horizon_v, PRIOR_HEIGHT, fit_height=True), 'self-calibrated'


def run_sequence(root, seq, size, mode, noisy, seed=0, rules=('agreed',)):
    """records (one per matched object-frame), {rule: warning agreement}, calibration note."""
    labels = parse_tracking_labels(os.path.join(root, 'training', 'label_02', seq + '.txt'))
    P2 = parse_calib_file(os.path.join(root, 'training', 'calib', seq + '.txt'))
    motion = gt_motion(labels)
    W, H = size
    crop = compute_crop(H, W, MODEL_H, MODEL_W)
    cam, hor, note = _camera(mode, P2, crop, labels)
    rng = np.random.default_rng([seed, int(seq)])
    by_frame = {}
    for lab in labels:
        by_frame.setdefault(lab.frame, []).append(lab)
    n_frames = max(by_frame) + 1 if by_frame else 0

    tr = Tracker(new_track_thresh=0.5)
    tr.reset(frame_dt=FRAME_DT_S)
    fcws = {r: ForwardCollisionWarning(ttc_fn=RULES[r]) for r in rules}
    records, gt_levels, lane_levels = [], [], []
    pred_levels, raw_levels = {r: [] for r in rules}, {r: [] for r in rules}
    for f in range(n_frames):
        dets, gt_ttcs, lane_ttcs = [], [], []
        for lab in by_frame.get(f, []):
            o = lab.obj
            box = scored_box(o, crop)
            if box is None:
                continue
            if noisy:
                s = box_edge_sigma_px(box)
                box = [v + rng.normal(0.0, s) for v in box]
                box = [max(0.0, box[0]), max(0.0, box[1]),
                       min(MODEL_W - 0.5, max(box[2], box[0] + 1)), min(MODEL_H - 0.5, max(box[3], box[1] + 1))]
            cls = TRACKING_TO_PIPELINE[o.type]
            dets.append({'box': box, 'class_name': cls, 'class_id': PIPELINE_CLASS_ID[cls],
                         'confidence': 1.0, 'gt_id': lab.track_id, 'gt_frame': f, 'gt_type': o.type})
            gt_ttcs.append(ttc_if_in_path(motion[f, lab.track_id]))
            lane_ttcs.append(ttc_if_in_lane(motion[f, lab.track_id]))
        if hor is not None:                      # as the engine: every confident box votes
            h_old, v_old, t_old = cam.height_m, cam.horizon_v, cam.tilt
            hor.calibrate(cam, dets, FRAME_DT_S)
            tr.apply_camera_change(cam.fy, h_old, v_old, cam.height_m, hor.last_value, cam.tilt - t_old)
        for d in dets:
            # No contact offset: the label boxes are projected 3D boxes, whose
            # bottom is the nearest corner already
            wx, wz, sz, ok = cam.box_to_world(d['box'])
            d.update(world_x=wx, world_z=wz, range_sigma=sz, range_valid=ok, range_offset_m=0.0,
                     contact_visible=contact_visible(d['box']),
                     lateral_sigma=cam.lateral_sigma(wx, wz, sz, box_edge_sigma_px(d['box'])))
        tracked = annotate_ttc(tr.update(dets))
        for r, fcw in fcws.items():
            out = fcw.update(tracked, t_s=f * FRAME_DT_S)
            pred_levels[r].append(out['level'])
            raw_levels[r].append(out['raw_level'])
        gt_levels.append(level_of(gt_ttcs))
        lane_levels.append(level_of(lane_ttcs))
        for d in tracked:
            if d.get('gt_frame') != f:
                continue
            g = motion[f, d['gt_id']]
            if g['vz'] is None:
                continue
            records.append({
                'seq': seq, 'frame': f, 'gt_id': d['gt_id'],
                'group': 'vulnerable' if d['gt_type'] in VULNERABLE else 'vehicle',
                'z_gt': g['z_near'], 'x_gt': g['x'], 'vz_gt': g['vz'], 'ttc_gt': g['ttc'],
                'in_path_gt': abs(g['x']) < IN_PATH_HALF_WIDTH_M,
                'z': d['world_z'], 'range_valid': bool(d.get('range_valid')),
                'vz': d['velocity'] if d.get('velocity_sigma') is not None else None,
                'ttc_range': d.get('ttc_s'), 'ttc_scale': d.get('ttc_scale_s'), 'ttc': agreed_ttc(d)})
    agree = {}
    for r in rules:
        agree[r] = warning_agreement(gt_levels, pred_levels[r])
        agree[r]['raw_confusion'] = warning_agreement(gt_levels, raw_levels[r])['confusion']
        agree[r]['lane_episodes'] = warning_agreement(lane_levels, pred_levels[r])['gt_episodes']
    return records, agree, note


def warning_summary(agreements):
    """Warning numbers over all sequences, for one rule."""
    gt_eps = [e for a in agreements for e in a['gt_episodes']]
    pr_eps = [e for a in agreements for e in a['pred_episodes']]
    frames = sum(a['frames'] for a in agreements)
    delays = [e['delay_s'] for e in gt_eps if e['hit']]
    levels = ('clear', 'caution', 'warning')
    conf = {g: {p: sum(a['confusion'][g][p] for a in agreements) for p in levels} for g in levels}
    raw = {g: {p: sum(a['raw_confusion'][g][p] for a in agreements) for p in levels} for g in levels}
    hours = frames * FRAME_DT_S / 3600
    n_false = sum(e['kind'] == 'false' for e in pr_eps)
    return {
        'frames': frames, 'hours': hours,
        'gt_episodes': len(gt_eps), 'hits': sum(e['hit'] for e in gt_eps),
        'hit_rate': sum(e['hit'] for e in gt_eps) / len(gt_eps) if gt_eps else None,
        'lane_episodes': sum(len(a['lane_episodes']) for a in agreements),      # cars that only cross count too
        'lane_hits': sum(e['hit'] for a in agreements for e in a['lane_episodes']),
        'median_delay_s': float(np.median(delays)) if delays else None,
        'pred_episodes': len(pr_eps),
        'pred_true': sum(e['kind'] == 'true' for e in pr_eps),
        'pred_at_gt_caution': sum(e['kind'] == 'caution' for e in pr_eps),
        'pred_false': n_false, 'false_per_hour': n_false / hours if hours else None,
        'confusion_shown': conf, 'confusion_raw': raw}


def summarise(records, agreements):
    """All numbers for one (mode, noise) run; agreements = [{rule: agreement}] per sequence."""
    out = {}
    for group in ('vehicle', 'vulnerable'):
        R = [r for r in records if r['group'] == group]
        closing = [r for r in R if r['ttc_gt'] is not None and math.isfinite(r['ttc_gt'])]
        g = {'object_frames': len(R)}
        for name, sel in (('all', closing), ('in_path', [r for r in closing if r['in_path_gt']])):
            gt = [r['ttc_gt'] for r in sel]
            g[f'ttc_{name}'] = {k: ttc_error_summary(gt, [r[key] for r in sel])
                                for k, key in (('agreed', 'ttc'), ('range_rate', 'ttc_range'),
                                               ('box_expansion', 'ttc_scale'))}
        # Objects not closing (or slower than 0.5 m/s): a TTC that would raise a caution is spurious
        still = [r for r in R if r['ttc_gt'] is not None and math.isinf(r['ttc_gt'])]
        g['not_closing'] = {
            'n': len(still),
            'spurious_caution': {k: float(np.mean([r[key] is not None and r[key] <= CAUTION_TTC_S
                                                   for r in still])) if still else None
                                 for k, key in (('agreed', 'ttc'), ('range_rate', 'ttc_range'),
                                                ('box_expansion', 'ttc_scale'))}}
        # Closing-speed error by ground-truth range (m/s)
        sp = {}
        for lo, hi in RANGE_BINS:
            sel = [r for r in R if lo <= r['z_gt'] < hi]
            v = [r for r in sel if r['vz'] is not None]
            key = f"{lo:g}-{hi:g} m" if math.isfinite(hi) else f"{lo:g}+ m"
            sp[key] = {'n': len(sel), 'available': len(v) / len(sel) if sel else None,
                       'median_abs_err_mps': float(np.median([abs(r['vz'] - r['vz_gt']) for r in v])) if v else None}
        g['closing_speed'] = sp
        out[group] = g

    out['warning'] = {r: warning_summary([a[r] for a in agreements]) for r in agreements[0]}
    return out
