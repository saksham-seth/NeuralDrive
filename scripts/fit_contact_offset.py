"""
Fit the contact offset (models/geometry.CONTACT_OFFSET_M) on Cityscapes 3D.

Box-bottom ranging measures the distance to the ground point under an
object's lowest visible point (tyre contact, bumper underside), which lies
behind its nearest corner. For each D-FINE box matched to a labelled object,
this compares its range with the range of the object's full outline (the
labelled amodal 2D box, which is the projected 3D box: its bottom lies within
0.2 px of the projected nearest corner), both through Cityscapes' own
calibration. Calibration and road errors are common to both and cancel;
what is left is the box. The offset per class is the median gap over objects
under 40 m; 'train' (too few) is pooled with 'bus'.

Fit on train; scripts/evaluate_cityscapes3d.py tests it on val.

Usage:
  python scripts/fit_contact_offset.py [--split train] [--limit N]
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from evaluation.cityscapes3d import (TWO_WHEELER_LABELS, VEHICLE_LABELS, camera_from_sensor, is_moderate,
                                     nearest_range, parse_gtbbox3d, to_model_box)
from inference.engine import MODEL_H, MODEL_W
from models.detector import CLASS_GROUP
from models.geometry import CONTACT_OFFSET_M, compute_crop
from models.prediction.tracker import greedy_match, iou_matrix

GT_GROUP = {**{l: 'vehicle' for l in VEHICLE_LABELS}, **{l: 'two_wheeler' for l in TWO_WHEELER_LABELS}}
POOLS = {'car': ('car',), 'truck': ('truck',), 'bus': ('bus', 'train'), 'train': ('bus', 'train'),
         'motorcycle': ('motorcycle',), 'bicycle': ('bicycle',)}
FIT_MAX_RANGE_M = 40.0
BINS = {'0-10 m': (0, 10), '10-20 m': (10, 20), '20-40 m': (20, 40), '40+ m': (40, np.inf)}
TOLERANCE_M = 0.05


def collect(samples, device):
    import cv2
    import torch
    from models.detector import Detector, is_ego_vehicle
    detector = Detector(device=torch.device(device))
    rows, t0 = [], time.time()
    for i, (lab, img_path) in enumerate(samples):
        sensor, (W, H), boxes = parse_gtbbox3d(lab)
        crop = compute_crop(H, W, MODEL_H, MODEL_W)
        cam = camera_from_sensor(sensor, crop)
        img = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)
        dets = [d for d in detector.detect(img[crop.y0:crop.y0 + crop.crop_h, crop.x0:crop.x0 + crop.crop_w],
                                           (MODEL_H, MODEL_W))
                if not is_ego_vehicle(d['box'], MODEL_H, MODEL_W)]
        eligible = [b for b in boxes if b.label in GT_GROUP and is_moderate(b, crop)]
        for g in ('vehicle', 'two_wheeler'):
            gts = [b for b in eligible if GT_GROUP[b.label] == g]
            cand = [d for d in dets if CLASS_GROUP.get(d['class_name']) == g]
            if not gts or not cand:
                continue
            iou = iou_matrix([to_model_box(b.modal, crop) for b in gts], [d['box'] for d in cand])
            for gi, dj in greedy_match(iou, 0.5):
                b, d = gts[gi], cand[dj]
                full = cam.box_to_world(to_model_box(b.amodal, crop))
                rows.append({'class': d['class_name'], 'z_true': nearest_range(b, sensor),
                             'z_det': cam.box_to_world(d['box'])[1],
                             'z_visible': cam.box_to_world(to_model_box(b.modal, crop))[1],
                             'z_full': full[1], 'valid': bool(full[3])})
        if (i + 1) % 250 == 0:
            print(f"  {i + 1}/{len(samples)} images, {time.time() - t0:.0f} s", flush=True)
    return rows


def fit(rows, seed=0):
    rng = np.random.default_rng(seed)
    A = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    gap, gap_vis = A['z_det'] - A['z_full'], A['z_visible'] - A['z_full']
    out = {}
    for c, pool in POOLS.items():
        in_pool = np.isin(A['class'], pool) & A['valid']
        s = in_pool & (A['z_true'] < FIT_MAX_RANGE_M)
        if s.sum() < 10:
            continue
        boot = [np.median(rng.choice(gap[s], s.sum())) for _ in range(1000)]
        out[c] = {'pool': list(pool), 'n': int(s.sum()), 'offset_m': float(np.median(gap[s])),
                  'ci90_m': [float(np.percentile(boot, 5)), float(np.percentile(boot, 95))],
                  'visible_gt_offset_m': float(np.median(gap_vis[s])),
                  'by_range': {k: ({'n': int(m.sum()), 'gap_m': float(np.median(gap[m]))} if m.sum() >= 10
                                   else {'n': int(m.sum()), 'gap_m': None})
                               for k, (lo, hi) in BINS.items()
                               for m in [in_pool & (A['z_true'] >= lo) & (A['z_true'] < hi)]},
                  'in_code_m': CONTACT_OFFSET_M.get(c)}
    return out


def to_markdown(res):
    L = [f"# Contact offset (Cityscapes 3D {res['split']}, {res['n_images']} images)\n",
         "Median gap between the range from D-FINE's box and the range from the object's full "
         "3D-box outline, same camera (Cityscapes' calibration), so calibration error cancels. "
         f"Fitted on objects under {FIT_MAX_RANGE_M:.0f} m; the gap by range bin shows it is a "
         "distance, not a scale. `models/geometry.CONTACT_OFFSET_M` holds the values the pipeline uses.\n",
         "| Class | Pool | N | Offset (90% CI) | Labelled visible box | " + " | ".join(BINS) + " | In code |",
         "|---|---|---|---|---|" + "---|" * len(BINS) + "---|"]
    for c, d in res['classes'].items():
        L.append(f"| {c} | {'+'.join(d['pool'])} | {d['n']} | {d['offset_m']:.2f} m "
                 f"({d['ci90_m'][0]:.2f}-{d['ci90_m'][1]:.2f}) | {d['visible_gt_offset_m']:.2f} m | "
                 + " | ".join(f"{v['gap_m']:.2f} m (n={v['n']})" if v['gap_m'] is not None else f"- (n={v['n']})"
                              for v in d['by_range'].values())
                 + f" | {d['in_code_m'] if d['in_code_m'] is not None else '-'} |")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', default='data/cityscapes')
    ap.add_argument('--split', default='train')
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--device', default=None)
    ap.add_argument('--out', default='results/distance')
    args = ap.parse_args()
    if args.device is None:
        import torch
        args.device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    from evaluate_cityscapes3d import list_samples
    samples = list_samples(args.root, args.split)
    samples = samples[: args.limit] if args.limit else samples
    res = {'split': args.split, 'n_images': len(samples), 'fit_max_range_m': FIT_MAX_RANGE_M,
           'classes': fit(collect(samples, args.device)),
           'timestamp': datetime.now(timezone.utc).isoformat(timespec='seconds')}
    os.makedirs(args.out, exist_ok=True)
    stem = f'contact_offset_{args.split}' + (f'_first{args.limit}' if args.limit else '')
    with open(os.path.join(args.out, stem + '.json'), 'w') as fh:
        json.dump(res, fh, indent=2)
    md = to_markdown(res)
    with open(os.path.join(args.out, stem + '.md'), 'w') as fh:
        fh.write(md)
    print(md)
    stale = {c: round(d['offset_m'], 2) for c, d in res['classes'].items()
             if d['in_code_m'] is None or abs(d['offset_m'] - d['in_code_m']) > TOLERANCE_M}
    if stale:
        print(f"CONTACT_OFFSET_M differs from this fit by more than {TOLERANCE_M} m: {stale}")


if __name__ == '__main__':
    sys.path.insert(0, os.path.dirname(__file__))
    main()
