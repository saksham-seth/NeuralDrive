"""
Objects hidden behind other road users, on Cityscapes (3D and pixel labels).

A box whose whole lower edge lies on nearer boxes (geometry.covered_share >=
HIDDEN_SHARE) surrounds only the visible part of an object, so it ends too high
and its distance is wrong. Measured on vehicles of any occlusion (D-FINE boxes
matched at IoU >= 0.5, true FOV, self-calibrated per city, contact offset) and,
for people, against the pixel labels: do the feet end on another object? The
thresholds were chosen on train, then confirmed on val.

    python scripts/study_hidden_objects.py --split val       # ~2 min, ~30 s from saved output
    python scripts/study_hidden_objects.py --split train     # ~10 min, ~1 min from saved output

-> results/distance/hidden_objects_<split>.{json,md}. The networks' output is
kept in data/cityscapes/perception/<split>.pkl.
"""
import argparse
import json
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import evaluate_cityscapes3d as ev
from evaluation.cityscapes3d import camera_from_sensor, nearest_range, parse_gtbbox3d, to_model_box
from inference.pipeline import is_hidden
from models.detector import CLASS_GROUP, is_ego_vehicle
from models.geometry import (MODEL_H, MODEL_W, CameraModel, HorizonEstimator, compute_crop, contact_offset_m,
                             contact_visible)
from models.prediction.tracker import greedy_match, iou_matrix

PERSON = (24, 25)          # gtFine label ids: person, rider
CONFIDENT = 0.5


def perceive(samples, path):
    """Run the detector and the segmentation on every image, once."""
    import torch
    from inference.engine import to_model_frame
    from models.detector import Detector
    from models.segformer_module import SegFormerModule
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    det, seg, out = Detector(device=device), SegFormerModule(device), []
    for i, (label, image) in enumerate(samples):
        img = cv2.cvtColor(cv2.imread(image), cv2.COLOR_BGR2RGB)
        c = compute_crop(*img.shape[:2], MODEL_H, MODEL_W)
        dets = det.detect(img[c.y0:c.y0 + c.crop_h, c.x0:c.x0 + c.crop_w], (MODEL_H, MODEL_W), score_threshold=0.1)
        with torch.no_grad():
            out.append((label, image, dets, seg.predict(to_model_frame(img)).argmax(0).numpy().astype(np.uint8)))
        if (i + 1) % 250 == 0:
            print(f'  {i + 1}/{len(samples)} images', flush=True)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'wb') as f:
        pickle.dump(out, f)
    return out


def labelled_objects(label, crop):
    """From the pixel labels: [(group, model box, share of the feet that end on another object)]."""
    path = label.replace('/gtBbox3d/', '/gtFine/').replace('_gtBbox3d.json', '_gtFine_instanceIds.png')
    ids = cv2.imread(path, cv2.IMREAD_UNCHANGED)[crop.y0:crop.y0 + crop.crop_h, crop.x0:crop.x0 + crop.crop_w]
    ys, xs = np.nonzero(ids >= 1000)
    order = np.argsort(ids[ys, xs], kind='stable')
    ys, xs = ys[order], xs[order]
    names, starts = np.unique(ids[ys, xs], return_index=True)
    out, s = [], crop.scale
    for i, y, x in zip(names, np.split(ys, starts[1:]), np.split(xs, starts[1:])):
        if len(y) < 60:
            continue
        lowest = np.full(ids.shape[1], -1)
        np.maximum.at(lowest, x, y)
        x1, x2, y1, y2 = x.min(), x.max(), y.min(), y.max()
        cols = np.arange(int(x1 + 0.25 * (x2 - x1)), int(x2 - 0.25 * (x2 - x1)) + 1)
        cols = cols[lowest[cols] > y2 - 0.15 * (y2 - y1 + 1)]          # where the object reaches its lowest part
        under = ids[np.minimum(lowest[cols] + 6, ids.shape[0] - 1), cols]
        out.append(('person' if i // 1000 in PERSON else None, (x1 * s, y1 * s, (x2 + 1) * s, (y2 + 1) * s),
                    float(((under >= 1000) & (under != i)).mean()) if len(cols) else np.nan))
    return out


def city_rows(items):
    """One row per confident detection of a city, with what the labels say about it."""
    rows, horizon = [], None
    for label, _, dets, seg in items:
        sensor, (W, H), boxes = parse_gtbbox3d(label)
        crop = compute_crop(H, W, MODEL_H, MODEL_W)
        cal = camera_from_sensor(sensor, crop)
        if horizon is None:
            prior = CameraModel.from_prior(crop, ev.PRIOR_HFOV, ev.PRIOR_HEIGHT)
            horizon = HorizonEstimator(prior.horizon_v, ev.PRIOR_HEIGHT, fit_height=True)
        dets = [d for d in dets if d['confidence'] >= CONFIDENT and not is_ego_vehicle(d['box'], MODEL_H, MODEL_W)]
        cam = CameraModel(**{**cal.__dict__, 'horizon_v': horizon.update(dets), 'height_m': horizon.height_m})
        objects = labelled_objects(label, crop)
        image_rows = []
        for d in dets:
            group = CLASS_GROUP[d['class_name']]
            _, z, _, valid = cam.box_to_world(d['box'], offset_m=contact_offset_m(d['class_name']))
            image_rows.append({'group': group, 'height': d['box'][3] - d['box'][1], 'z': z, 'valid': valid,
                               'hidden': is_hidden(d, dets), 'visible': contact_visible(d['box'], seg=seg),
                               'feet': np.nan, 'gt': np.nan})
        mine = [k for k, r in enumerate(image_rows) if r['group'] == 'person']
        theirs = [o for o in objects if o[0] == 'person']
        if mine and theirs:
            for t, j in greedy_match(iou_matrix([o[1] for o in theirs], [dets[k]['box'] for k in mine]), 0.5):
                image_rows[mine[j]]['feet'] = theirs[t][2]
        mine = [k for k, r in enumerate(image_rows) if r['group'] == 'vehicle']
        theirs = [b for b in boxes if b.label in ev.VEHICLE_LABELS and b.truncation <= 0.3]
        if mine and theirs:
            iou = iou_matrix([to_model_box(b.modal, crop) for b in theirs], [dets[k]['box'] for k in mine])
            for t, j in greedy_match(iou, 0.5):
                image_rows[mine[j]]['gt'] = nearest_range(theirs[t], sensor)
        rows += image_rows
    return rows


def summarise(rows):
    vehicles = [r for r in rows if r['group'] == 'vehicle' and r['valid'] and r['visible'] and np.isfinite(r['gt'])]
    err = np.array([(r['z'] - r['gt']) / r['gt'] for r in vehicles])
    hidden = np.array([r['hidden'] for r in vehicles])
    stats = lambda s: {'n': int(s.sum()), 'share': float(s.mean()), 'median_abs_err': float(np.median(np.abs(err[s]))),
                       'median_err': float(np.median(err[s])), 'share_over_50pct': float((np.abs(err[s]) > 0.5).mean())}
    out = {'vehicles': {'hidden': stats(hidden), 'rest': stats(~hidden)}}
    people = [r for r in rows if r['group'] == 'person' and np.isfinite(r['feet']) and r['height'] > 10]
    feet, rule = np.array([r['feet'] > 0.5 for r in people]), np.array([r['hidden'] for r in people])
    before = ~np.array([r['visible'] for r in people])
    out['people'] = {'n': len(people), 'feet_on_another_object': float(feet.mean()), 'flagged': float(rule.mean()),
                     'flagged_right': float(feet[rule].mean()), 'found_by_segmentation': float(before[feet].mean()),
                     'found_by_both': float((before | rule)[feet].mean())}
    return out


def report(res):
    pct = lambda x, d=1: f'{100 * x:.{d}f}%'
    v, p = res['vehicles'], res['people']
    row = lambda name, s: (f"| {name} | {s['n']} ({pct(s['share'])}) | {pct(s['median_abs_err'])} | "
                           f"{100 * s['median_err']:+.1f}% | {pct(s['share_over_50pct'], 0)} |")
    return [f"# Objects hidden behind other road users: Cityscapes {res['split']}", "",
            f"Generated {res['generated']} by `scripts/study_hidden_objects.py`, {res['n_images']} images.", "",
            "## Vehicles whose whole lower edge lies on nearer boxes", "",
            "D-FINE boxes matched to the 3D labels at any occlusion, true field of view, self-calibrated per city. "
            "Boxes already set aside (cut by the image, ending on a wall, pole, person...) are not counted.", "",
            "| Box | Vehicles | Median distance error | Bias | Error > 50% |", "|---|---|---|---|---|",
            row('lower edge covered', v['hidden']), row('rest', v['rest']), "",
            "## People", "",
            f"{p['n']} detected people; the feet of {pct(p['feet_on_another_object'])} end on another object in the pixel "
            f"labels. The rule flags {pct(p['flagged'])}, and is right for {pct(p['flagged_right'], 0)} of those. The "
            f"segmentation test (a wall, person or bicycle under the box) alone finds {pct(p['found_by_segmentation'], 0)} of the hidden feet, both together "
            f"{pct(p['found_by_both'], 0)}."]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', default='data/cityscapes')
    ap.add_argument('--split', default='val', choices=('train', 'val'))
    ap.add_argument('--out', default='results/distance')
    args = ap.parse_args()
    cache = os.path.join(args.root, 'perception', f'{args.split}.pkl')
    if os.path.exists(cache):
        with open(cache, 'rb') as f:
            data = pickle.load(f)
    else:
        data = perceive(ev.list_samples(args.root, args.split), cache)
    cities = {}
    for item in data:
        cities.setdefault(os.path.basename(os.path.dirname(item[0])), []).append(item)
    with ProcessPoolExecutor(min(5, os.cpu_count() or 1)) as pool:
        rows = [r for part in pool.map(city_rows, sorted(cities.values(), key=len, reverse=True)) for r in part]
    res = {'split': args.split, 'n_images': len(data), 'generated': datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC'),
           **summarise(rows)}
    os.makedirs(args.out, exist_ok=True)
    base = os.path.join(args.out, f'hidden_objects_{args.split}')
    with open(base + '.json', 'w') as f:
        json.dump(res, f, indent=2)
    lines = report(res)
    with open(base + '.md', 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
