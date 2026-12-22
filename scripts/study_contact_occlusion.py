"""
Does the segmentation just under a detector box show that its ground contact
is hidden? Cityscapes 3D, D-FINE boxes matched to the labels (IoU >= 0.5),
true FOV, self-calibrated per city, contact offset applied (the README's
end-to-end distance mode). For each matched vehicle with a visible contact by
the geometric test (not cut by the image border), the most common SegFormer
label (256x512, as the pipeline runs it) in a 3-row band under the box, over
the middle half of its width. geometry.OCCLUDER_CLASSES (wall, fence, pole,
vegetation, person, rider, bicycle) under the box = something stands in front
of the wheels.

    python scripts/study_contact_occlusion.py --split train     # ~12 min
    python scripts/study_contact_occlusion.py --split val       # ~2 min

-> results/distance/contact_occlusion_<split>.{json,md}. The rule was proposed
looking at val (and at vid2's median wall) and confirmed on train.
"""
import argparse
import json
import os
import sys
from datetime import datetime, timezone

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import evaluate_cityscapes3d as ev
from evaluation.cityscapes3d import camera_from_sensor, is_moderate, nearest_range, parse_gtbbox3d, to_model_box
from inference.engine import to_model_frame
from models.detector import CLASS_GROUP, Detector, is_ego_vehicle
from models.geometry import (OCCLUDER_CLASSES, CameraModel, HorizonEstimator, compute_crop, contact_offset_m,
                             contact_visible, label_under_box)
from models.prediction.tracker import greedy_match, iou_matrix
from models.segformer_module import SegFormerModule

CLASS_NAMES = ['road', 'sidewalk', 'building', 'wall', 'fence', 'pole', 'traffic light', 'traffic sign',
               'vegetation', 'terrain', 'sky', 'person', 'rider', 'car', 'truck', 'bus', 'train', 'motorcycle',
               'bicycle']


def collect(samples, device):
    det, seg = Detector(device=device), SegFormerModule(device)
    rows, hor = [], {}
    for i, (lab, img_path) in enumerate(samples):
        sensor, (W, H), boxes = parse_gtbbox3d(lab)
        city = os.path.basename(os.path.dirname(lab))
        crop = compute_crop(H, W, ev.MODEL_H, ev.MODEL_W)
        cal = camera_from_sensor(sensor, crop)
        cam = CameraModel(**{**cal.__dict__, 'horizon_v': cal.cy, 'height_m': ev.PRIOR_HEIGHT})
        prior = CameraModel.from_prior(crop, ev.PRIOR_HFOV, ev.PRIOR_HEIGHT)
        if city not in hor:
            hor[city] = HorizonEstimator(prior.horizon_v, ev.PRIOR_HEIGHT, fit_height=True)
        eligible = [b for b in boxes if b.label in ev.VEHICLE_LABELS and is_moderate(b, crop)]
        img = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)
        src = img[crop.y0:crop.y0 + crop.crop_h, crop.x0:crop.x0 + crop.crop_w]
        dets = [d for d in det.detect(src, (ev.MODEL_H, ev.MODEL_W))
                if not is_ego_vehicle(d['box'], ev.MODEL_H, ev.MODEL_W)]
        cam.horizon_v = hor[city].update(dets)          # as evaluate_cityscapes3d: every image votes
        cam.height_m = hor[city].height_m
        cand = [d for d in dets if CLASS_GROUP.get(d['class_name']) == 'vehicle']
        if eligible and cand:
            with torch.no_grad():
                labels = seg.predict(to_model_frame(img)).argmax(0).numpy()
            iou = iou_matrix([to_model_box(b.modal, crop) for b in eligible], [d['box'] for d in cand])
            for gi, dj in greedy_match(iou, 0.5):
                d = cand[dj]
                _, z, _, ok = cam.box_to_world(d['box'], offset_m=contact_offset_m(d['class_name']))
                if ok and contact_visible(d['box']):
                    rows.append({'gt': float(nearest_range(eligible[gi], sensor)), 'z': float(z),
                                 'under': label_under_box(d['box'], labels)})
        if (i + 1) % 250 == 0:
            print(f'  {i + 1}/{len(samples)} images, {len(rows)} vehicles', flush=True)
    return rows


def summarise(rows):
    err = np.array([(r['z'] - r['gt']) / r['gt'] for r in rows])
    under = np.array([-1 if r['under'] is None else r['under'] for r in rows])
    stats = lambda s: {'n': int(s.sum()), 'share': float(s.mean()), 'median_abs_err': float(np.median(np.abs(err[s]))),
                       'median_err': float(np.median(err[s])), 'share_over_25pct': float((np.abs(err[s]) > 0.25).mean())}
    occ = np.isin(under, OCCLUDER_CLASSES)
    out = {'occluder_under_box': stats(occ), 'rest': stats(~occ), 'by_class': {}}
    for c in np.unique(under):
        s = under == c
        if s.sum() >= 10:
            out['by_class'][CLASS_NAMES[c] if 0 <= c < 19 else str(c)] = stats(s)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', default='data/cityscapes')
    ap.add_argument('--split', default='train', choices=('train', 'val'))
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--out', default='results/distance')
    ap.add_argument('--device', default='mps' if torch.backends.mps.is_available() else 'cpu')
    args = ap.parse_args()
    samples = ev.list_samples(args.root, args.split)[:args.limit]
    res = summarise(collect(samples, torch.device(args.device)))
    res.update(split=args.split, n_images=len(samples),
               generated=datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC'))
    os.makedirs(args.out, exist_ok=True)
    base = os.path.join(args.out, f'contact_occlusion_{args.split}')
    with open(base + '.json', 'w') as f:
        json.dump(res, f, indent=2)
    pct = lambda x: f'{100 * x:.1f}%'
    row = lambda name, s: (f"| {name} | {s['n']} ({pct(s['share'])}) | {pct(s['median_abs_err'])} | "
                           f"{100 * s['median_err']:+.1f}% | {pct(s['share_over_25pct'])} |")
    lines = [f"# Hidden ground contact from segmentation: Cityscapes 3D {args.split}",
             "", f"Generated {res['generated']} by `scripts/study_contact_occlusion.py`. {len(samples)} images; "
             "D-FINE boxes matched to the labels, true FOV, self-calibrated per city, contact offset. Error = "
             "(range - nearest-corner distance) / distance; + = too far.", "",
             "| Label under the box | Vehicles | Median abs. error | Median error | Error > 25% |",
             "|---|---|---|---|---|",
             row('occluder class (wall, fence, pole, vegetation, person, rider, bicycle)', res['occluder_under_box']),
             row('anything else', res['rest']), "", "By the most common label under the box (n >= 10):", "",
             "| Label | Vehicles | Median abs. error | Median error | Error > 25% |", "|---|---|---|---|---|"]
    lines += [row(k, v) for k, v in res['by_class'].items()]
    with open(base + '.md', 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
