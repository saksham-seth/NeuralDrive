"""
Phase 2: how accurate is the pipeline's metric range? (KITTI object benchmark)

Ground truth: forward distance to each object's nearest bottom corner (the
point that box-bottom ranging measures; see evaluation/kitti.py). Objects:
KITTI "moderate" (box >= 25 px tall, occlusion <= 1, truncation <= 0.3),
inside the pipeline's 2:1 centre crop (KITTI frames are 3.3:1).

Modes, all through the pipeline's crop and 256x512 model frame:
  oracle          GT boxes, true focal length, true camera height (1.65 m),
                  horizon at the principal point. The floor: what the flat-road
                  model gets with perfect boxes and calibration.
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

Usage:
  python scripts/evaluate_kitti.py --root data/kitti [--limit 500] [--modes oracle prior]
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluation.kitti import (KITTI_CAMERA_HEIGHT_M, KITTI_TO_PIPELINE, VEHICLE_TYPES,
                              camera_from_calib, hfov_deg, inside_crop, is_moderate,
                              list_frames, nearest_range, parse_calib_file, parse_label_file,
                              range_error_summary, to_model_box)
from inference.engine import MODEL_H, MODEL_W
from models.detector import CLASS_GROUP
from models.geometry import CameraModel, HorizonEstimator, box_edge_sigma_px, compute_crop
from models.prediction.tracker import greedy_match, iou_matrix

MODES = ('oracle', 'prior', 'prior_horizon', 'prior_selfcal', 'truefov_horizon', 'truefov_selfcal',
         'detected')
SELFCAL = {'prior_selfcal', 'truefov_selfcal', 'detected'}
PRIOR_HFOV, PRIOR_HEIGHT = 90.0, 1.35
GROUPS = {'vehicle': VEHICLE_TYPES, 'pedestrian': ('Pedestrian',)}


def _horizon_votes(objs, crop):
    """GT car boxes as detection dicts for the horizon estimator (Vans are taller: no vote)."""
    return [{'class_name': 'car', 'box': to_model_box(o.box, crop)}
            for o in objs if o.type == 'Car' and o.truncated <= 0.3 and o.occluded <= 1]


def evaluate(root, frames, modes, device=None):
    records = {m: {g: {'gt': [], 'pred': [], 'sigma': [], 'valid': []} for g in GROUPS} for m in modes}
    det_total = {g: [] for g in GROUPS}          # GT ranges of all eligible objects, for recall
    detector = None
    if 'detected' in modes:
        import cv2
        import torch
        from models.detector import Detector, is_ego_vehicle
        detector = Detector(device=torch.device(device or 'cpu'))
    cams, horizons = {}, {}
    meta = None
    t0 = time.time()
    for i, fid in enumerate(frames):
        objs = parse_label_file(os.path.join(root, 'training', 'label_2', fid + '.txt'))
        P2 = parse_calib_file(os.path.join(root, 'training', 'calib', fid + '.txt'))
        img_path = os.path.join(root, 'training', 'image_2', fid + '.png')
        if detector is not None:
            img = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)
            H, W = img.shape[:2]
        else:
            from PIL import Image
            with Image.open(img_path) as im:
                W, H = im.size
        crop = compute_crop(H, W, MODEL_H, MODEL_W)
        if meta is None:
            meta = {'image_size': [W, H], 'true_hfov_deg': hfov_deg(P2, W),
                    'prior_hfov_deg': PRIOR_HFOV, 'true_height_m': KITTI_CAMERA_HEIGHT_M,
                    'prior_height_m': PRIOR_HEIGHT, 'crop_x0': crop.x0, 'crop_w': crop.crop_w}

        true_cam = camera_from_calib(P2, crop)
        prior_cam = CameraModel.from_prior(crop, PRIOR_HFOV, PRIOR_HEIGHT)
        if not horizons:
            horizons = {m: HorizonEstimator(prior_cam.horizon_v, PRIOR_HEIGHT, fit_height=m in SELFCAL)
                        for m in ('prior_horizon', 'prior_selfcal', 'truefov_horizon',
                                  'truefov_selfcal', 'detected')}
        votes = _horizon_votes(objs, crop)
        cams['oracle'] = true_cam
        cams['prior'] = prior_cam
        for m, base in (('prior_horizon', prior_cam), ('prior_selfcal', prior_cam),
                        ('truefov_horizon', true_cam), ('truefov_selfcal', true_cam)):
            cam = CameraModel(**{**base.__dict__, 'height_m': PRIOR_HEIGHT})
            cam.horizon_v = horizons[m].update(votes)
            cam.height_m = horizons[m].height_m
            cams[m] = cam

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

        if detector is not None:
            src = img[crop.y0:crop.y0 + crop.crop_h, crop.x0:crop.x0 + crop.crop_w]
            dets = [d for d in detector.detect(src, (MODEL_H, MODEL_W))
                    if not is_ego_vehicle(d['box'], MODEL_H, MODEL_W)]
            cam = CameraModel(**{**prior_cam.__dict__})
            cam.horizon_v = horizons['detected'].update(dets)
            cam.height_m = horizons['detected'].height_m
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
                    _, z, sz, ok = cam.box_to_world(cand[dj]['box'])
                    r = records['detected'][g]
                    r['gt'].append(nearest_range(gts[gi])); r['pred'].append(z)
                    r['sigma'].append(sz); r['valid'].append(ok)
        if (i + 1) % 500 == 0:
            print(f"  {i + 1}/{len(frames)} frames, {time.time() - t0:.0f} s", flush=True)

    out = {'meta': meta, 'n_frames': len(frames), 'modes': {}}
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
    if horizons:
        out['final_horizon_row'] = {m: h.value for m, h in horizons.items()}
        out['final_camera_height_m'] = {m: h.height_m for m, h in horizons.items()}
        out['true_horizon_row'] = cams['oracle'].horizon_v
    return out


def to_markdown(res):
    m = res['meta']
    L = [f"# KITTI range evaluation ({res['n_frames']} training frames)\n",
         f"Camera: true HFOV {m['true_hfov_deg']:.1f} deg and height {m['true_height_m']} m; "
         f"prior HFOV {m['prior_hfov_deg']:.0f} deg and height {m['prior_height_m']} m. "
         f"Objects: KITTI moderate, inside the 2:1 centre crop "
         f"(x {m['crop_x0']}-{m['crop_x0'] + m['crop_w']} of {m['image_size'][0]} px).\n"]
    if 'final_horizon_row' in res:
        L.append("Horizon row (model frame): true " + f"{res['true_horizon_row']:.1f}; online estimate at the end: "
                 + ", ".join(f"{k} {v:.1f}" for k, v in res['final_horizon_row'].items()) + "\n")
        L.append("Camera height (m): true " + f"{res['meta']['true_height_m']}; estimate at the end: "
                 + ", ".join(f"{k} {v:.2f}" for k, v in res['final_camera_height_m'].items()) + "\n")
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
    ap.add_argument('--modes', nargs='+', default=list(MODES), choices=MODES)
    ap.add_argument('--device', default=None, help="for 'detected' (default: mps if available, else cpu)")
    ap.add_argument('--out', default='results/phase2')
    args = ap.parse_args()
    if args.device is None and 'detected' in args.modes:
        import torch
        args.device = 'mps' if torch.backends.mps.is_available() else 'cpu'

    frames = list_frames(args.root)
    frames = frames[: args.limit] if args.limit else frames
    res = evaluate(args.root, frames, args.modes, args.device)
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
