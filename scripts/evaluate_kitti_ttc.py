"""
Time to collision (TTC) and the collision warning against KITTI tracking ground truth.

    python scripts/evaluate_kitti_ttc.py --root data/kitti/tracking

Needs only the tracking benchmark's labels and calibration (10 MB, see
evaluation/kitti_tracking.py), not the images: each frame's labelled 2D
boxes go through the pipeline's geometry, tracker and warning as detections
would, and the TTCs it estimates are compared with ground-truth TTC from the
3D tracks.

So this measures the geometry, the two Kalman filters and the warning logic,
with the detector replaced by the labels: an upper bound on the detector side.
The `noisy` runs add independent Gaussian noise to every box edge at the
level the filters assume (models.geometry.box_edge_sigma_px: 0.5 px + 4% of
box height), fitted to D-FINE's frame-to-frame jitter on the sample clips.

Objects fed to the tracker: occlusion level <= 1 ("fully" or "partly
visible"), at least MIN_HEIGHT_PX tall, at least half inside the pipeline's
2:1 crop (clipped to it). Calibration, one estimator per sequence (= video):
  oracle          true focal length + the sequence's road plane fitted to its
                  3D labels (no online calibration);
  truefov_selfcal true focal length, online horizon + camera height (the demo
                  with the FOV given);
  prior_selfcal   90 deg FOV prior, online horizon + height (FOV unknown).

The warning is scored against the same rule applied to ground truth (an
object with |x| < 1.8 m and constant-velocity TTC <= 2.5 s), as KITTI has no
near-collisions: it says whether the pipeline's estimates reach the rule's
decision, not whether the rule predicts crashes.

Writes results/phase3/ttc_kitti_tracking.{json,md}.
"""
import argparse
import json
import math
import os
import sys
import time
from datetime import datetime, timezone

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluation.kitti import (VEHICLE_TYPES, camera_from_calib, camera_from_road_plane, fit_road_plane,
                              parse_calib_file)
from evaluation.kitti_tracking import (FRAME_DT_S, PIPELINE_CLASS_ID, TRACKING_TO_PIPELINE, gt_motion,
                                       model_box, parse_tracking_labels, sequence_image_sizes,
                                       ttc_error_summary, warning_agreement)
from inference.fcw import (CAUTION_TTC_S, IN_PATH_HALF_WIDTH_M, ForwardCollisionWarning, agreed_ttc,
                           annotate_ttc, level_for_ttc)
from models.geometry import (MAX_RANGE_M, MODEL_H, MODEL_W, CameraModel, HorizonEstimator, box_edge_sigma_px, compute_crop,
                             contact_visible)
from models.prediction.tracker import Tracker

MODES = ('oracle', 'truefov_selfcal', 'prior_selfcal')
# Warning rules: the shipped one, and each cue alone (ablation, truefov_selfcal runs only)
RULES = {'agreed': agreed_ttc,
         'range_rate_only': lambda d: d.get('ttc_s'),
         'box_expansion_only': lambda d: d.get('ttc_scale_s')}
PRIOR_HFOV, PRIOR_HEIGHT = 90.0, 1.35
MIN_HEIGHT_PX = 15.0          # source pixels (~10 px in the model frame)
MAX_OCCLUDED = 1
ROAD_PLANE_Z = (3.0, 80.0)
VULNERABLE = ('Pedestrian', 'Person_sitting', 'Cyclist')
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
    records, gt_levels = [], []
    pred_levels, raw_levels = {r: [] for r in rules}, {r: [] for r in rules}
    for f in range(n_frames):
        dets, gt_ttc_in_path = [], []
        for lab in by_frame.get(f, []):
            o = lab.obj
            if o.occluded > MAX_OCCLUDED or o.height_px < MIN_HEIGHT_PX:
                continue
            box = model_box(o.box, crop)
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
            g = motion[f, lab.track_id]
            if (g['ttc'] is not None and abs(g['x']) < IN_PATH_HALF_WIDTH_M
                    and 0.0 < g['z_near'] < MAX_RANGE_M):
                gt_ttc_in_path.append(g['ttc'])
        if hor is not None:                      # as the engine: every confident box votes
            h_old, v_old = cam.height_m, cam.horizon_v
            cam.horizon_v = hor.update(dets)
            cam.height_m = hor.height_m
            tr.apply_camera_change(cam.fy, h_old, v_old, cam.height_m, cam.horizon_v)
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
        gt_levels.append(level_for_ttc(min(gt_ttc_in_path) if gt_ttc_in_path else None))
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


def _pct(v):
    return '-' if v is None else f"{100 * v:.0f}%"


def to_markdown(res):
    L = ["# Time to collision and the warning vs KITTI tracking ground truth", "",
         f"Generated {res['generated']} by `scripts/evaluate_kitti_ttc.py`. "
         f"{res['n_sequences']} training sequences, {res['n_frames']} frames at 10 Hz "
         f"({res['n_frames'] * FRAME_DT_S / 60:.1f} min). Label boxes as detections (no detector); "
         "`noisy` adds box-edge noise at the level the filters assume. Ground-truth TTC = nearest-corner "
         "range / closing speed (line fit over 0.7 s), constant velocity, as the pipeline estimates it.", ""]
    for group, title in (('vehicle', 'Vehicles'), ('vulnerable', 'Pedestrians and cyclists')):
        L += [f"## {title}: TTC error by ground-truth TTC", "",
              "Closing objects (ground truth closing faster than 0.5 m/s). `agreed` = the TTC the warning "
              "uses (the later of range rate and box expansion, both required). Available = share of "
              "object-frames with an estimate; error = median |TTC - GT| / GT; bias = median signed "
              "(negative = early); within 25% of GT.", "",
              "| Run | Cue | Objects | 0-2 s: avail / error / bias / ±25% | 2-4 s | 4-8 s |",
              "|---|---|---|---|---|---|"]
        for run, r in res['runs'].items():
            for scope in ('all', 'in_path'):
                for cue, s in r[group][f'ttc_{scope}'].items():
                    if scope == 'in_path' and cue != 'agreed':
                        continue
                    cells = []
                    for b in ('0-2 s', '2-4 s', '4-8 s'):
                        x = s[b]
                        cells.append('-' if not x.get('available') else
                                     f"{_pct(x['available'])} / {_pct(x['abs_rel'])} / "
                                     f"{100 * x['bias_rel']:+.0f}% / {_pct(x['within_25'])} (n={x['n']})")
                    L.append(f"| {run} | {cue} | {'in path' if scope == 'in_path' else 'all'} | " +
                             " | ".join(cells) + " |")
        L += ["", f"Objects NOT closing (ground truth slower than 0.5 m/s, or opening): share of "
                  f"object-frames with a TTC <= {CAUTION_TTC_S:g} s, i.e. a spurious caution if in path.", "",
              "| Run | Object-frames | agreed | range rate | box expansion |", "|---|---|---|---|---|"]
        for run, r in res['runs'].items():
            nc = r[group]['not_closing']
            s = nc['spurious_caution']
            L.append(f"| {run} | {nc['n']} | {_pct(s['agreed'])} | {_pct(s['range_rate'])} | "
                     f"{_pct(s['box_expansion'])} |")
        L += ["", "Closing-speed error (median |v - v_GT|, m/s) by ground-truth range; share with a speed:", "",
              "| Run | 0-10 m | 10-20 m | 20-40 m | 40+ m |", "|---|---|---|---|---|"]
        for run, r in res['runs'].items():
            cells = []
            for b, x in r[group]['closing_speed'].items():
                cells.append('-' if x['median_abs_err_mps'] is None else
                             f"{x['median_abs_err_mps']:.2f} ({_pct(x['available'])})")
            L.append(f"| {run} | " + " | ".join(cells) + " |")
        L.append("")
    L += ["## Collision warning vs the same rule on ground truth", "",
          "Ground-truth warning episode = consecutive frames with an in-path object (|x| < 1.8 m) at "
          "ground-truth TTC <= 2.5 s. Hit = the pipeline shows 'warning' within the episode +- 0.5 s; "
          "delay = first pipeline warning - episode start. A pipeline warning episode is false if ground "
          "truth stays 'clear' over it +- 0.5 s ('at GT caution' if it reaches caution only).", "",
          "Rule `agreed` is the shipped one; `range_rate_only` and `box_expansion_only` drive the same "
          "warning with one cue (ablation).", "",
          "| Run | Rule | GT episodes | Hit | Median delay | Pipeline episodes | True | At GT caution | False | "
          "False / hour |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for run, r in res['runs'].items():
        for rule, w in r['warning'].items():
            delay = '-' if w['median_delay_s'] is None else f"{w['median_delay_s']:+.1f} s"
            L.append(f"| {run} | {rule} | {w['gt_episodes']} | {w['hits']} ({_pct(w['hit_rate'])}) | "
                     f"{delay} | "
                     f"{w['pred_episodes']} | {w['pred_true']} | {w['pred_at_gt_caution']} | {w['pred_false']} | "
                     f"{w['false_per_hour']:.1f} |")
    L += ["", "Frame-level confusion of the shipped rule (rows ground truth, columns the level shown, "
              "after the 1 s hold), per run:", ""]
    for run, r in res['runs'].items():
        c = r['warning']['agreed']['confusion_shown']
        L += [f"**{run}**", "", "| GT \\ shown | clear | caution | warning |", "|---|---|---|---|"]
        L += [f"| {g} | " + " | ".join(str(c[g][p]) for p in ('clear', 'caution', 'warning')) + " |"
              for g in ('clear', 'caution', 'warning')]
        L.append("")
    if res.get('notes'):
        L += ["## Notes", ""] + [f"- {n}" for n in res['notes']]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    ap.add_argument('--root', default='data/kitti/tracking')
    ap.add_argument('--out', default='results/phase3')
    ap.add_argument('--modes', nargs='+', default=list(MODES), choices=MODES)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--limit', type=int, default=None, help='first N sequences only')
    args = ap.parse_args()

    label_dir = os.path.join(args.root, 'training', 'label_02')
    seqs = sorted(f[:-4] for f in os.listdir(label_dir) if f.endswith('.txt'))[:args.limit]
    sizes = sequence_image_sizes(args.root, seqs)
    res = {'generated': datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC'),
           'n_sequences': len(seqs), 'image_sizes': {s: list(sizes[s]) for s in seqs}, 'runs': {},
           'notes': []}
    n_frames = 0
    t0 = time.time()
    for mode in args.modes:
        for noisy in (False, True):
            run = f"{mode}{' noisy' if noisy else ''}"
            recs, agrees, notes = [], [], set()
            for s in seqs:
                rules = tuple(RULES) if mode == 'truefov_selfcal' else ('agreed',)
                r, a, note = run_sequence(args.root, s, sizes[s], mode, noisy, seed=args.seed, rules=rules)
                recs += r
                agrees.append(a)
                if note != 'road plane' and mode == 'oracle':
                    notes.add(f"sequence {s}: {note}")
            n_frames = sum(a['agreed']['frames'] for a in agrees)
            res['runs'][run] = summarise(recs, agrees)
            res['notes'] += sorted(notes - set(res['notes']))
            print(f"  {run}: {len(recs)} object-frames, {time.time() - t0:.0f} s", flush=True)
    res['n_frames'] = n_frames
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, 'ttc_kitti_tracking.json'), 'w') as fh:
        json.dump(res, fh, indent=1)
    md = to_markdown(res)
    with open(os.path.join(args.out, 'ttc_kitti_tracking.md'), 'w') as fh:
        fh.write(md)
    print(md)


if __name__ == '__main__':
    main()
