"""
Range on a second camera, end to end: Cityscapes 3D vehicle boxes.

Cityscapes' camera is not KITTI's: a 49 deg lens (KITTI 81 deg), 1.2 m high
(KITTI 1.65 m), pitched 2-3 deg down, on a different car in different cities.
Nothing in the ranging was fitted on Cityscapes (D-FINE never saw it; the
segmentation model, which did, takes no part in ranging).

Ground truth: level forward distance to each vehicle's nearest bottom corner
(evaluation/cityscapes3d.py; conventions checked against the labels).
Objects: vehicles (car, truck, bus, train, caravan, trailer), KITTI-moderate
equivalent (box >= 17 model-frame rows, occlusion <= 0.5, truncation <= 0.3).

Modes ("raw" = no contact offset; every other visible-box mode subtracts the
per-class offset of models/geometry.CONTACT_OFFSET_M, fitted on train by
scripts/fit_contact_offset.py, as the engine does):
  calibrated_full   GT full boxes (the projected 3D box, as KITTI's labels);
                    true intrinsics; horizon and camera height from
                    Cityscapes' extrinsics. The floor of flat-road ranging.
  calibrated_raw    GT visible boxes, same camera, no offset.
  calibrated        GT visible boxes, same camera, offset.
  truefov_selfcal   GT boxes; true focal length; horizon and camera height
                    fitted online from car boxes, one estimator per city (a
                    city is one camera mounting; its images are single
                    frames of separate snippets, so there is no per-video unit).
  prior_selfcal     As above with the demo's 90 deg HFOV guess.
  detected_truefov  D-FINE boxes (the pipeline's detector, ego filter on),
                    matched to GT at IoU >= 0.5; self-calibration from the
                    detections themselves; true focal length.
  detected_truefov_raw  As above without the offset.
  detected_prior    As above with the 90 deg guess: the demo, untouched.

Intervals: the shipped model (models/range_intervals.json) applied
as is. Its calibration used Cityscapes train, but none of the val cities.

Usage:
  python scripts/evaluate_cityscapes3d.py [--split val] [--limit N] [--no-detector]
"""

import argparse
import glob
import json
import os
import pickle
import sys
import time
from datetime import datetime, timezone

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from evaluation import conformal
from evaluation.cityscapes3d import (VEHICLE_LABELS, camera_from_sensor, hfov_deg, is_moderate,
                                     nearest_range, parse_gtbbox3d, to_model_box)
from evaluation.kitti import range_error_summary
from inference.engine import MODEL_H, MODEL_W
from models.detector import CLASS_GROUP, is_ego_vehicle
from models.geometry import CameraModel, HorizonEstimator, compute_crop, contact_offset_m
from models.prediction.tracker import greedy_match, iou_matrix

GT_MODES = ('calibrated_full', 'calibrated_raw', 'calibrated', 'truefov_selfcal', 'prior_selfcal')
DETECTED = ('detected_truefov_raw', 'detected_truefov', 'detected_prior')
MODES = GT_MODES + DETECTED
RAW = ('calibrated_full', 'calibrated_raw', 'detected_truefov_raw')
PRIOR_HFOV, PRIOR_HEIGHT = 90.0, 1.35
INTERVAL_MODES = ('calibrated', 'truefov_selfcal', 'detected_truefov_raw', 'detected_truefov')
# Pipeline class for a labelled object, for its contact offset
LABEL_CLASS = {'car': 'car', 'truck': 'truck', 'bus': 'bus', 'train': 'train',
               'caravan': 'truck', 'trailer': 'truck'}


def _votes(boxes, crop):
    """GT car boxes as detections for the horizon estimator (as for KITTI: cars only)."""
    return [{'class_name': 'car', 'box': to_model_box(b.modal, crop)} for b in boxes
            if b.label == 'car' and b.occlusion <= 0.5 and b.truncation <= 0.3]


def list_samples(root, split):
    files = sorted(glob.glob(os.path.join(root, 'gtBbox3d', split, '*', '*_gtBbox3d.json')))
    return [(f, f.replace(os.path.join('gtBbox3d', split), os.path.join('leftImg8bit', split))
             .replace('_gtBbox3d.json', '_leftImg8bit.png')) for f in files]


def saved_detections(samples):
    """{label file: confident boxes} from the network output that study_hidden_objects.py
    saves per split, or None if it does not cover these images."""
    from models.detector import DEFAULT_THRESHOLD
    split_dir = os.path.dirname(os.path.dirname(samples[0][0]))
    path = os.path.join(os.path.dirname(os.path.dirname(split_dir)), 'perception', os.path.basename(split_dir) + '.pkl')
    if not os.path.exists(path):
        return None
    with open(path, 'rb') as f:
        saved = {os.path.basename(label): [d for d in dets if d['confidence'] >= DEFAULT_THRESHOLD]
                 for label, _, dets, _ in pickle.load(f)}
    return saved if all(os.path.basename(label) in saved for label, _ in samples) else None


def evaluate(samples, modes, device=None, return_records=False):
    records = {m: {k: [] for k in ('gt', 'pred', 'sigma', 'valid', 'city')} for m in modes}
    n_eligible_by_bin = []
    detected = any(m in DETECTED for m in modes)
    saved = saved_detections(samples) if detected else None
    if detected and saved is None:
        import cv2
        import torch
        from models.detector import Detector
        detector = Detector(device=torch.device(device or 'cpu'))
    horizons, cities = {}, {}
    t0 = time.time()
    for i, (lab, img_path) in enumerate(samples):
        sensor, (W, H), boxes = parse_gtbbox3d(lab)
        city = os.path.basename(os.path.dirname(lab))
        crop = compute_crop(H, W, MODEL_H, MODEL_W)
        cal_cam = camera_from_sensor(sensor, crop)
        true_cam = CameraModel(**{**cal_cam.__dict__, 'horizon_v': cal_cam.cy, 'height_m': PRIOR_HEIGHT})
        prior_cam = CameraModel.from_prior(crop, PRIOR_HFOV, PRIOR_HEIGHT)
        cities.setdefault(city, {'n_images': 0, 'true_hfov_deg': hfov_deg(sensor, W),
                                 'horizon_row': cal_cam.horizon_v, 'height_m': cal_cam.height_m})
        cities[city]['n_images'] += 1

        def estimator(m):
            if (city, m) not in horizons:
                horizons[city, m] = HorizonEstimator(prior_cam.horizon_v, PRIOR_HEIGHT, fit_height=True)
            return horizons[city, m]

        eligible = [b for b in boxes if b.label in VEHICLE_LABELS and is_moderate(b, crop)]
        n_eligible_by_bin += [nearest_range(b, sensor) for b in eligible]
        votes = _votes(boxes, crop)
        cams = {'calibrated_full': cal_cam, 'calibrated_raw': cal_cam, 'calibrated': cal_cam}
        for m, base in (('truefov_selfcal', true_cam), ('prior_selfcal', prior_cam)):
            if m in modes:
                cams[m] = estimator(m).calibrate(CameraModel(**base.__dict__), votes)

        def record(m, cam, box_model, b, cls):
            off = 0.0 if m in RAW else contact_offset_m(cls)
            _, z, sz, ok = cam.box_to_world(box_model, offset_m=off)
            r = records[m]
            r['gt'].append(nearest_range(b, sensor)); r['pred'].append(z)
            r['sigma'].append(sz); r['valid'].append(ok); r['city'].append(city)

        for m in GT_MODES:
            if m in modes:
                for b in eligible:
                    box = b.amodal if m == 'calibrated_full' else b.modal
                    record(m, cams[m], to_model_box(box, crop), b, LABEL_CLASS[b.label])

        if detected:
            if saved is None:
                img = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)
                src = img[crop.y0:crop.y0 + crop.crop_h, crop.x0:crop.x0 + crop.crop_w]
                dets = detector.detect(src, (MODEL_H, MODEL_W))
            else:
                dets = saved[os.path.basename(lab)]
            dets = [d for d in dets if not is_ego_vehicle(d['box'], MODEL_H, MODEL_W)]
            cand = [d for d in dets if CLASS_GROUP.get(d['class_name']) == 'vehicle']
            matches = []
            if eligible and cand:
                iou = iou_matrix([to_model_box(b.modal, crop) for b in eligible], [d['box'] for d in cand])
                matches = greedy_match(iou, 0.5)
            for m, base in (('detected_truefov_raw', true_cam), ('detected_truefov', true_cam),
                            ('detected_prior', prior_cam)):
                if m not in modes:
                    continue
                cam = estimator(m).calibrate(CameraModel(**base.__dict__), dets)
                for gi, dj in matches:
                    record(m, cam, cand[dj]['box'], eligible[gi], cand[dj]['class_name'])
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(samples)} images, {time.time() - t0:.0f} s", flush=True)

    out = {'n_images': len(samples), 'modes': {}, 'cities': cities,
           'prior_hfov_deg': PRIOR_HFOV, 'prior_height_m': PRIOR_HEIGHT}
    for m in modes:
        r = records[m]
        out['modes'][m] = range_error_summary(r['gt'], r['pred'], r['sigma'], r['valid'])
    if any(m in DETECTED for m in modes):
        gts, hit = np.array(n_eligible_by_bin), np.array(records[next(m for m in modes if m in DETECTED)]['gt'])
        out['detected_recall'] = {
            k: (float(np.sum((hit >= lo) & (hit < hi)) / max(1, np.sum((gts >= lo) & (gts < hi)))),
                int(np.sum((gts >= lo) & (gts < hi))))
            for k, (lo, hi) in {'0-10 m': (0, 10), '10-20 m': (10, 20), '20-40 m': (20, 40),
                                '40+ m': (40, np.inf), 'all': (0, np.inf)}.items()}
    for (city, m), h in horizons.items():
        if m not in RAW:                   # same inputs as its corrected twin
            cities[city].setdefault('final', {})[m] = {'horizon_row': h.value, 'height_m': h.height_m}

    model_path = os.path.join(os.path.dirname(__file__), '..', 'models', 'range_intervals.json')
    if os.path.exists(model_path):
        with open(model_path) as fh:
            iv = json.load(fh)['groups']['vehicle']
        out['interval_coverage'] = {}
        for m in INTERVAL_MODES:
            if m not in modes:
                continue
            r = {k: np.asarray(v) for k, v in records[m].items()}
            ok = r['valid'].astype(bool) & (r['pred'] > 0)
            out['interval_coverage'][m] = {
                lv: conformal.coverage(r['pred'][ok].astype(float), r['gt'][ok].astype(float), iv['z0_m'], q)
                for lv, q in iv['q'].items()}
    return (out, records) if return_records else out


def to_markdown(res, split):
    L = [f"# Cityscapes 3D range evaluation ({split}, {res['n_images']} images)\n",
         "Vehicles, KITTI-moderate equivalent. Prior: HFOV "
         f"{res['prior_hfov_deg']:.0f} deg, height {res['prior_height_m']} m. Modes ending in "
         "_raw and calibrated_full use no contact offset; the rest subtract "
         "models/geometry.CONTACT_OFFSET_M (fitted on train).\n",
         "| City | Images | True HFOV | Horizon row / height (extrinsics) | " + " | ".join(
             sorted({m for c in res['cities'].values() for m in c.get('final', {})})) + " |"]
    est = sorted({m for c in res['cities'].values() for m in c.get('final', {})})
    L.append("|---|---|---|---|" + "---|" * len(est))
    for city, c in res['cities'].items():
        L.append(f"| {city} | {c['n_images']} | {c['true_hfov_deg']:.1f} deg | "
                 f"{c['horizon_row']:.1f} / {c['height_m']:.2f} m | " + " | ".join(
                     f"{c['final'][m]['horizon_row']:.1f} / {c['final'][m]['height_m']:.2f} m"
                     if m in c.get('final', {}) else "-" for m in est) + " |")
    L.append("\n| Mode | Range bin | N | Median abs. error | Median AbsRel | Median bias | No range |")
    L.append("|---|---|---|---|---|---|---|")
    for m, per in res['modes'].items():
        for b, d in per.items():
            if d['n']:
                L.append(f"| {m} | {b} | {d['n']} | {d['abs_err_m']:.2f} m | {100 * d['abs_rel']:.1f}% | "
                         f"{100 * d['bias_rel']:+.1f}% | {100 * d['invalid']:.1f}% |")
    if 'detected_recall' in res:
        L.append("\nD-FINE recall of eligible vehicles (IoU >= 0.5, threshold 0.5), by true range: "
                 + ", ".join(f"{k} {100 * r:.0f}% (n={n})" for k, (r, n) in res['detected_recall'].items()) + "\n")
    if 'interval_coverage' in res:
        L.append("\nThe shipped intervals (models/range_intervals.json: KITTI + Cityscapes train) applied here:\n")
        bins = list(next(iter(next(iter(res['interval_coverage'].values())).values())))
        L.append("| Mode | Level | " + " | ".join(bins) + " |")
        L.append("|---|---|" + "---|" * len(bins))
        for m, per_lv in res['interval_coverage'].items():
            for lv, per in per_lv.items():
                L.append(f"| {m} | {100 * float(lv):g}% | " + " | ".join(
                    f"{100 * per[b]['coverage']:.1f}% (n={per[b]['n']})" if per[b]['n'] else "-"
                    for b in bins) + " |")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', default='data/cityscapes')
    ap.add_argument('--split', default='val')
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--no-detector', action='store_true', help='ground-truth-box modes only')
    ap.add_argument('--device', default=None)
    ap.add_argument('--out', default='results/distance')
    args = ap.parse_args()
    modes = [m for m in MODES if not (args.no_detector and m in DETECTED)]
    if args.device is None and any(m in DETECTED for m in modes):
        import torch
        args.device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    samples = list_samples(args.root, args.split)
    samples = samples[: args.limit] if args.limit else samples
    res = evaluate(samples, modes, args.device)
    res['timestamp'] = datetime.now(timezone.utc).isoformat(timespec='seconds')
    os.makedirs(args.out, exist_ok=True)
    stem = f'cityscapes3d_{args.split}' + (f'_first{args.limit}' if args.limit else '')
    with open(os.path.join(args.out, stem + '.json'), 'w') as fh:
        json.dump(res, fh, indent=2)
    md = to_markdown(res, args.split)
    with open(os.path.join(args.out, stem + '.md'), 'w') as fh:
        fh.write(md)
    print(md)


if __name__ == '__main__':
    main()
