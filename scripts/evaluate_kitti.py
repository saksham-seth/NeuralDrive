"""
How accurate is the pipeline's metric range? (KITTI object benchmark)

Ground truth: forward distance to each object's nearest bottom corner (the
point that box-bottom ranging measures; see evaluation/kitti.py). Objects:
KITTI "moderate" (box >= 25 px tall, occlusion <= 1, truncation <= 0.3),
inside the pipeline's 2:1 centre crop (KITTI frames are 3.3:1).

Modes, all through the pipeline's crop and 256x512 model frame:
  oracle          GT boxes, true focal length, and each camera set-up's road
                  plane (horizon and camera height) fitted to the 3D labels of
                  its vehicles. The floor of flat-road ranging: what is left is
                  local slope and objects off the road surface.
  level           GT boxes, true focal length, nominal camera height (1.65 m),
                  horizon at the principal point: calibrated, assumed level.
                  KITTI's cameras are tilted -1.1 to +0.3 deg against the road
                  depending on the recording day, so this is not the floor.
  prior           GT boxes, the demo's uncalibrated prior (HFOV 90 deg,
                  height 1.35 m, horizon at the image centre).
  prior_horizon   As prior, plus the online horizon estimate from car boxes,
                  camera height fixed at the prior.
  prior_selfcal   As prior, plus the joint online fit of horizon AND camera
                  height from car boxes (models/geometry.HorizonEstimator,
                  fit_height=True). What the demo does on any video.
  truefov_horizon True focal length, prior height, online horizon.
  truefov_selfcal True focal length, joint fit of horizon and height. Range
                  error left here comes from the assumed car height and the
                  flat-road model, not from the camera prior.
  detected        D-FINE boxes (the pipeline's detector), matched to GT at
                  IoU >= 0.5, under prior_selfcal: the end-to-end number.

KITTI training images are used: nothing here was trained on KITTI.

Data: training/{label_2,calib} (20 MB) run every mode but 'detected'; that
one also needs training/image_2 (12 GB). Without the images, each frame's
image size is read off its calibration group's label boxes
(evaluation/kitti.image_sizes_from_labels).

Usage:
  python scripts/evaluate_kitti.py --root data/kitti [--limit 500] [--modes oracle prior_selfcal]
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluation.kitti import (KITTI_CAMERA_HEIGHT_M, VEHICLE_TYPES,
                              calib_group_key, camera_from_road_plane, fit_road_plane, fit_side_slope,
                              image_sizes_from_labels, load_drive_mapping,
                              camera_from_calib, hfov_deg, inside_crop, is_moderate,
                              list_frames, nearest_range, parse_calib_file, parse_label_file,
                              range_error_summary, to_model_box)
from inference.engine import MODEL_H, MODEL_W
from models.detector import CLASS_GROUP
from models.geometry import CameraModel, HorizonEstimator, compute_crop, contact_offset_m
from models.prediction.tracker import greedy_match, iou_matrix

MODES = ('oracle', 'level', 'prior', 'prior_horizon', 'prior_selfcal', 'truefov_horizon',
         'truefov_selfcal', 'detected')
ROAD_PLANE_Z = (3.0, 80.0)     # vehicles used to fit the oracle's road plane (bottom-centre depth, m)
DRIVE_PLANE_MIN = 30           # vehicle labels a drive needs for its own road plane (else its day's)
SIDE_SLOPE_MIN = 60            # and for the road's sideways slope, with the vehicles spread over
SIDE_SLOPE_SPREAD_M = 5.0      # this many metres (10th to 90th percentile)
SELFCAL = {'prior_selfcal', 'truefov_selfcal', 'detected'}
PRIOR_HFOV, PRIOR_HEIGHT = 90.0, 1.35
GROUPS = {'vehicle': VEHICLE_TYPES, 'pedestrian': ('Pedestrian',)}


def _horizon_votes(objs, crop):
    """GT car boxes as detection dicts for the horizon estimator (Vans are taller: no vote)."""
    return [{'class_name': 'car', 'box': to_model_box(o.box, crop)}
            for o in objs if o.type == 'Car' and o.truncated <= 0.3 and o.occluded <= 1]


def vehicle_positions(root, frames, unit_of):
    """{unit: [(X, Y, Z)]} of the labelled vehicles, bottom centre in the camera
    frame. unit_of(fid, P2) names a frame's unit (camera set-up or drive)."""
    pts = {}
    for fid in frames:
        P2 = parse_calib_file(os.path.join(root, 'training', 'calib', fid + '.txt'))
        for o in parse_label_file(os.path.join(root, 'training', 'label_2', fid + '.txt')):
            if o.type in VEHICLE_TYPES and ROAD_PLANE_Z[0] < o.location[2] < ROAD_PLANE_Z[1]:
                pts.setdefault(unit_of(fid, P2), []).append(o.location)
    return {k: np.array(v) for k, v in pts.items()}


def road_planes(positions, min_points=20):
    """(h0, t) of the road plane per unit, fitted to the 3D labels of its vehicles."""
    return {k: fit_road_plane(p[:, 1], p[:, 2]) for k, p in positions.items() if len(p) >= min_points}


def side_slopes(positions):
    """The road's sideways slope per drive, where enough vehicles are spread across it."""
    return {k: fit_side_slope(*p.T) for k, p in positions.items() if len(p) >= SIDE_SLOPE_MIN
            and np.subtract(*np.percentile(p[:, 0], [90, 10])) >= SIDE_SLOPE_SPREAD_M}


def evaluate(root, frames, modes, device=None, return_records=False, drives=None):
    """Summary dict; with return_records, also the per-object records:
    records[mode][group] = lists of gt, pred, sigma, valid, setup (camera
    set-up index, as in out['camera_setups']), drive and frame id.

    drives: frame id -> (date, drive, raw frame), from load_drive_mapping.
    With it, the online calibration runs per drive, over the drive's frames
    in time order: the demo's setting (one video, one estimator). The
    oracle uses each drive's own road plane where it has enough labels.
    Without it, both work per camera set-up (recording day)."""
    records = {m: {g: {k: [] for k in ('gt', 'pred', 'sigma', 'valid', 'setup', 'drive', 'frame')}
                   for g in GROUPS} for m in modes}
    if drives is not None:
        frames = sorted(frames, key=lambda f: (drives[f][1], drives[f][2]))
    det_total = {g: [] for g in GROUPS}          # GT ranges of all eligible objects, for recall
    detector = None
    if 'detected' in modes:
        import cv2
        import torch
        from models.detector import Detector, is_ego_vehicle
        detector = Detector(device=torch.device(device or 'cpu'))
    # One online estimator per calibration unit and mode. The demo calibrates
    # per video; KITTI's frames come from 141 drives on four recording days
    # with different rectified cameras, so a single estimator over all frames
    # would mix cameras and roads the demo never mixes.
    cams, horizons, setups, drive_info = {}, {}, {}, {}
    road = (road_planes(vehicle_positions(root, frames, lambda f, P2: calib_group_key(P2)))
            if 'oracle' in modes else {})
    drive_road, drive_slope = {}, {}
    if 'oracle' in modes and drives is not None:
        positions = vehicle_positions(root, frames, lambda f, P2: drives[f][1])
        drive_road, drive_slope = road_planes(positions, DRIVE_PLANE_MIN), side_slopes(positions)
    meta = None
    label_sizes = size_groups = None
    size_sources = set()
    t0 = time.time()
    for i, fid in enumerate(frames):
        objs = parse_label_file(os.path.join(root, 'training', 'label_2', fid + '.txt'))
        P2 = parse_calib_file(os.path.join(root, 'training', 'calib', fid + '.txt'))
        img_path = os.path.join(root, 'training', 'image_2', fid + '.png')
        if detector is not None:
            img = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)
            H, W = img.shape[:2]
            size_sources.add('images')
        elif os.path.exists(img_path):
            from PIL import Image
            with Image.open(img_path) as im:
                W, H = im.size
            size_sources.add('images')
        else:
            # Images not downloaded: read the size off the labels. It sets the
            # crop; with the true calibration it cancels out of range, with the
            # prior camera it scales range (so it has to be right).
            if label_sizes is None:
                label_sizes, size_groups = image_sizes_from_labels(root, frames)
            W, H = label_sizes[fid]
            size_sources.add('labels')
        crop = compute_crop(H, W, MODEL_H, MODEL_W)
        if meta is None:
            meta = {'image_size': [W, H], 'true_hfov_deg': hfov_deg(P2, W),
                    'prior_hfov_deg': PRIOR_HFOV, 'true_height_m': KITTI_CAMERA_HEIGHT_M,
                    'prior_height_m': PRIOR_HEIGHT, 'crop_x0': crop.x0, 'crop_w': crop.crop_w}

        true_cam = camera_from_calib(P2, crop)
        prior_cam = CameraModel.from_prior(crop, PRIOR_HFOV, PRIOR_HEIGHT)
        key = calib_group_key(P2)
        setup = setups.setdefault(key, {'index': len(setups), 'fx': round(float(P2[0, 0]), 2),
                                        'n_frames': 0,
                                        'image_size': [W, H], 'true_hfov_deg': hfov_deg(P2, W),
                                        'principal_point_row': true_cam.horizon_v})
        setup['n_frames'] += 1
        if key in road and 'road_plane_horizon_row' not in setup:
            rp = camera_from_road_plane(P2, crop, *road[key])
            setup.update(road_plane_height_m=rp.height_m, road_plane_horizon_row=rp.horizon_v,
                         road_plane_pitch_deg=float(np.degrees(np.arctan(road[key][1]))))

        unit = drives[fid][1] if drives is not None else key
        if drives is not None:
            info = drive_info.setdefault(unit, {'drive': unit, 'setup': setup['index'], 'n_frames': 0})
            info['n_frames'] += 1
            if unit in drive_road and 'road_plane_horizon_row' not in info:
                rp = camera_from_road_plane(P2, crop, *drive_road[unit])
                info.update(road_plane_horizon_row=rp.horizon_v, road_plane_height_m=rp.height_m)
            if unit in drive_slope:
                info['road_side_slope'] = drive_slope[unit]

        def estimator(m):
            if (unit, m) not in horizons:
                horizons[unit, m] = HorizonEstimator(prior_cam.horizon_v, PRIOR_HEIGHT,
                                                     fit_height=m in SELFCAL)
            return horizons[unit, m]
        votes = _horizon_votes(objs, crop)
        cams['level'] = true_cam
        plane = drive_road.get(unit, road.get(key))
        if plane is not None:
            cams['oracle'] = camera_from_road_plane(P2, crop, *plane)
        cams['prior'] = prior_cam
        for m, base in (('prior_horizon', prior_cam), ('prior_selfcal', prior_cam),
                        ('truefov_horizon', true_cam), ('truefov_selfcal', true_cam)):
            if m not in modes:
                continue
            cams[m] = estimator(m).calibrate(CameraModel(**{**base.__dict__, 'height_m': PRIOR_HEIGHT}), votes)

        eligible = [o for o in objs if o.type in sum(GROUPS.values(), ())
                    and is_moderate(o) and inside_crop(o.box, crop)]

        for m in modes:
            if m == 'detected':
                continue
            cam = cams[m]
            for o in eligible:
                g = 'vehicle' if o.type in VEHICLE_TYPES else 'pedestrian'
                box = to_model_box(o.box, crop)
                _, z, sz, ok = cam.box_to_world(box)
                r = records[m][g]
                r['gt'].append(nearest_range(o)); r['pred'].append(z)
                r['sigma'].append(sz); r['valid'].append(ok)
                r['setup'].append(setup['index']); r['frame'].append(fid)
                r['drive'].append(unit)

        if detector is not None:
            src = img[crop.y0:crop.y0 + crop.crop_h, crop.x0:crop.x0 + crop.crop_w]
            dets = [d for d in detector.detect(src, (MODEL_H, MODEL_W))
                    if not is_ego_vehicle(d['box'], MODEL_H, MODEL_W)]
            cam = estimator('detected').calibrate(CameraModel(**prior_cam.__dict__), dets)
            for g, types in GROUPS.items():
                gts = [o for o in eligible if o.type in types]
                if not gts:
                    continue
                det_total[g] += [nearest_range(o) for o in gts]
                want = 'vehicle' if g == 'vehicle' else 'person'
                cand = [d for d in dets if CLASS_GROUP.get(d['class_name']) == want]
                if not cand:
                    continue
                iou = iou_matrix([to_model_box(o.box, crop) for o in gts], [d['box'] for d in cand])
                for gi, dj in greedy_match(iou, 0.5):
                    # Detector boxes get the engine's contact offset; KITTI's own
                    # 2D labels are projected 3D boxes, so the GT modes do not.
                    _, z, sz, ok = cam.box_to_world(cand[dj]['box'],
                                                    offset_m=contact_offset_m(cand[dj]['class_name']))
                    r = records['detected'][g]
                    r['gt'].append(nearest_range(gts[gi])); r['pred'].append(z)
                    r['sigma'].append(sz); r['valid'].append(ok)
                    r['setup'].append(setup['index']); r['frame'].append(fid)
                    r['drive'].append(unit)
        if (i + 1) % 500 == 0:
            print(f"  {i + 1}/{len(frames)} frames, {time.time() - t0:.0f} s", flush=True)

    meta['image_size_source'] = '+'.join(sorted(size_sources))
    if size_groups is not None:
        meta['image_size_groups'] = size_groups
    out = {'meta': meta, 'n_frames': len(frames), 'modes': {},
           'calibration_unit': 'drive' if drives is not None else 'camera set-up'}
    for m in modes:
        out['modes'][m] = {g: range_error_summary(r['gt'], r['pred'], r['sigma'], r['valid'])
                           for g, r in records[m].items()}
    if 'detected' in modes:
        out['detected_recall'] = {}
        for g, gts in det_total.items():
            gts = np.array(gts); hit = np.array(records['detected'][g]['gt'])
            out['detected_recall'][g] = {
                k: (float(np.sum((hit >= lo) & (hit < hi)) / max(1, np.sum((gts >= lo) & (gts < hi)))),
                    int(np.sum((gts >= lo) & (gts < hi))))
                for k, (lo, hi) in {'0-10 m': (0, 10), '10-20 m': (10, 20), '20-40 m': (20, 40),
                                    '40+ m': (40, np.inf), 'all': (0, np.inf)}.items()}
    if drive_info:
        out['drives'] = [
            {**d, 'final_horizon_row': {m: h.value for (k, m), h in horizons.items() if k == name},
             'final_camera_height_m': {m: h.height_m for (k, m), h in horizons.items() if k == name},
             'final_tilt': {m: h.tilt for (k, m), h in horizons.items() if k == name}}
            for name, d in sorted(drive_info.items(), key=lambda kv: -kv[1]['n_frames'])]
    if setups:
        out['camera_setups'] = [
            {**st, 'final_horizon_row': {m: h.value for (k, m), h in horizons.items() if k == key},
             'final_camera_height_m': {m: h.height_m for (k, m), h in horizons.items() if k == key}}
            for key, st in sorted(setups.items(), key=lambda kv: -kv[1]['n_frames'])]
    return (out, records) if return_records else out


def to_markdown(res):
    m = res['meta']
    L = [f"# KITTI range evaluation ({res['n_frames']} training frames)\n",
         f"Camera: true height {m['true_height_m']} m, true HFOV per set-up below; "
         f"prior HFOV {m['prior_hfov_deg']:.0f} deg and height {m['prior_height_m']} m. "
         f"Objects: KITTI moderate, inside the pipeline's 2:1 centre crop (the middle "
         f"{m['crop_w']} px of a {m['image_size'][0]} px-wide frame).\n"]
    if 'image_size_groups' in m:
        L.append("Images not downloaded: image sizes come from the label boxes of each calibration "
                 "group (" + ", ".join(f"{g['size'][0]}x{g['size'][1]} for {g['n_frames']} frames"
                                       + ("" if g['inferred'] else " (default)")
                                       for g in m['image_size_groups']) + ").\n")
    if res.get('camera_setups'):
        est_modes = list(res['camera_setups'][0]['final_horizon_row'])
        has_road = any('road_plane_horizon_row' in st for st in res['camera_setups'])
        L.append("Camera set-ups (one per recording day). Cells: horizon row in the 256x512 model "
                 "frame / camera height. Road plane: fitted to the set-up's vehicle 3D labels. "
                 "Level: the principal point at the nominal 1.65 m (what 'level' uses)."
                 + (" The other columns: the online estimate at the end of the run, one estimator "
                    "per set-up." if est_modes else "") + "\n")
        cols = (["Road plane (labels)"] if has_road else []) + ["Level"] + est_modes
        L.append("| Set-up (fx) | Image | True HFOV | Frames | " + " | ".join(cols) + " |")
        L.append("|---|---|---|---|" + "---|" * len(cols))
        for st in res['camera_setups']:
            cells = ([(f"{st['road_plane_horizon_row']:.1f} / {st['road_plane_height_m']:.2f} m "
                       f"(pitch {st['road_plane_pitch_deg']:+.2f} deg)")
                      if 'road_plane_horizon_row' in st else "too few labels"] if has_road else [])
            cells.append(f"{st['principal_point_row']:.1f} / {m['true_height_m']:.2f} m")
            cells += [f"{st['final_horizon_row'][k]:.1f} / {st['final_camera_height_m'][k]:.2f} m"
                      for k in est_modes]
            L.append(f"| {st['fx']:.1f} | {st['image_size'][0]}x{st['image_size'][1]} | "
                     f"{st['true_hfov_deg']:.1f} deg | {st['n_frames']} | " + " | ".join(cells) + " |")
        L.append("")
    if res.get('drives'):
        dr = res['drives']
        with_plane = [d for d in dr if 'road_plane_horizon_row' in d]
        est_modes = list(dr[0]['final_horizon_row'])
        L.append(f"Online calibration per drive: {len(dr)} drives, each run as a video (its frames "
                 f"in time order, one estimator). {len(with_plane)} drives have at least "
                 f"{DRIVE_PLANE_MIN} vehicle labels and their own road plane, which 'oracle' uses "
                 "(the others use their day's). Error of each drive's final estimate against its "
                 "road plane (median / 90th percentile over drives):\n")
        if est_modes and with_plane:
            L.append("| Mode | Horizon row error (model px) | Camera height error (m) |")
            L.append("|---|---|---|")
            for k in est_modes:
                dh = np.abs([d['final_horizon_row'][k] - d['road_plane_horizon_row'] for d in with_plane])
                dz = np.abs([d['final_camera_height_m'][k] - d['road_plane_height_m'] for d in with_plane])
                L.append(f"| {k} | {np.median(dh):.1f} / {np.percentile(dh, 90):.1f} | "
                         f"{np.median(dz):.2f} / {np.percentile(dz, 90):.2f} |")
            L.append("")
        sloped = [d for d in dr if 'road_side_slope' in d]
        k = next((k for k in ('truefov_selfcal', 'prior_selfcal') if k in est_modes), None)
        if sloped and k:
            true, got = (np.degrees(np.arctan(v)) for v in ([d['road_side_slope'] for d in sloped],
                                                            [d['final_tilt'][k] for d in sloped]))
            on = got != 0
            L.append(f"Sideways slope of the road against the camera, from the 3D labels of the {len(sloped)} drives with at "
                     f"least {SIDE_SLOPE_MIN} vehicles spread over {SIDE_SLOPE_SPREAD_M:.0f} m: median {np.median(np.abs(true)):.1f} deg. "
                     f"The calibration ({k}) fits a tilt in {on.sum()} of them" + (
                         f", with the right sign in {np.sum(np.sign(true[on]) == np.sign(got[on]))} and a median error of "
                         f"{np.median(np.abs(true[on] - got[on])):.1f} deg (taking those roads as level: "
                         f"{np.median(np.abs(true[on])):.1f} deg)" if on.any() else "") + ".\n")
    pct = lambda d, k: 'n/a' if k not in d else f"{100 * d[k]:+.1f}%" if k == 'bias_rel' else f"{100 * d[k]:.1f}%"
    for g in GROUPS:
        L.append(f"\n## {g.capitalize()}s\n")
        L.append("| Mode | Range bin | N | Median abs. error | Median AbsRel | Median bias | Within 1 sigma | Within 2 sigma | No range |")
        L.append("|---|---|---|---|---|---|---|---|---|")
        for mode, per_group in res['modes'].items():
            for b, d in per_group[g].items():
                if d['n'] == 0:
                    continue
                err = 'n/a' if 'abs_err_m' not in d else f"{d['abs_err_m']:.2f} m"
                L.append(f"| {mode} | {b} | {d['n']} | {err} | {pct(d, 'abs_rel')} | {pct(d, 'bias_rel')} "
                         f"| {pct(d, 'within_1s')} | {pct(d, 'within_2s')} | {pct(d, 'invalid')} |")
    if 'detected_recall' in res:
        L.append("\n## Detection recall of the eligible objects (IoU >= 0.5)\n")
        L.append("| Group | " + " | ".join(next(iter(res['detected_recall'].values())).keys()) + " |")
        L.append("|---|" + "---|" * len(next(iter(res['detected_recall'].values()))))
        for g, d in res['detected_recall'].items():
            L.append(f"| {g} | " + " | ".join(f"{100 * r:.1f}% (n={n})" for r, n in d.values()) + " |")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', default='data/kitti')
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--modes', nargs='+', default=None, choices=MODES,
                    help="default: all; without training/image_2, all but 'detected'")
    ap.add_argument('--device', default=None, help="for 'detected' (default: mps if available, else cpu)")
    ap.add_argument('--out', default='results/distance')
    ap.add_argument('--devkit', default='data/kitti/devkit_object',
                    help='object devkit (its mapping/ folder): calibrate per drive, as per video')
    ap.add_argument('--per-day', action='store_true',
                    help='calibrate per recording day even if the devkit mapping is present')
    args = ap.parse_args()
    has_images = os.path.isdir(os.path.join(args.root, 'training', 'image_2'))
    if args.modes is None:
        args.modes = [m for m in MODES if has_images or m != 'detected']
        if not has_images:
            print("No training/image_2: running the ground-truth-box modes from labels and "
                  "calibration only. 'detected' needs the images.")
    elif 'detected' in args.modes and not has_images:
        ap.error("'detected' runs the detector, so it needs training/image_2 (the left colour images)")
    if args.device is None and 'detected' in args.modes:
        import torch
        args.device = 'mps' if torch.backends.mps.is_available() else 'cpu'

    frames = list_frames(args.root)
    frames = frames[: args.limit] if args.limit else frames
    drives = None
    if not args.per_day and os.path.exists(os.path.join(args.devkit, 'mapping', 'train_rand.txt')):
        drives = load_drive_mapping(args.devkit)
    else:
        print("No devkit mapping (or --per-day): calibrating per recording day.")
    res = evaluate(args.root, frames, args.modes, args.device, drives=drives)
    res['timestamp'] = datetime.now(timezone.utc).isoformat(timespec='seconds')
    os.makedirs(args.out, exist_ok=True)
    stem = 'kitti_training' + (f'_first{args.limit}' if args.limit else '')
    with open(os.path.join(args.out, stem + '.json'), 'w') as fh:
        json.dump(res, fh, indent=2)
    md = to_markdown(res)
    with open(os.path.join(args.out, stem + '.md'), 'w') as fh:
        fh.write(md)
    print(md)


if __name__ == '__main__':
    main()
