"""
How well the lens correction works (models/lens.py), on cameras whose lens is known.

    python scripts/evaluate_lens.py [--root data/cityscapes] [--kitti-raw DIR] [--clips]

1. Finding the bend. Cityscapes pictures have none (they are rectified), so 12
   pictures of each city are tried as they are and bent on purpose by known
   amounts. --kitti-raw adds a real wide-angle lens: a few original (unrectified)
   left colour images per drive of KITTI's raw data, <DIR>/<date>_drive_<n>/*.png,
   with <DIR>/calib/<date>/calib_cam_to_cam.txt. --clips adds the sample clips,
   for which no truth is known.
2. What it does to distances. The detector's boxes on Cityscapes val, bent in the
   same way, against the 3D labels: without a correction, with the bend found in
   part 1, and with the true one. Everything else as in evaluate_cityscapes3d.py
   (true field of view, horizon and camera height estimated online).

Needs the detector output that study_hidden_objects.py saves. Writes
results/distance/lens.{json,md}; ~1 min.
"""
import argparse
import glob
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.dirname(__file__))

from evaluate_cityscapes3d import PRIOR_HEIGHT, list_samples, saved_detections
from evaluation.cityscapes3d import (VEHICLE_LABELS, camera_from_sensor, is_moderate, nearest_range, parse_gtbbox3d,
                                     to_model_box)
from models.detector import CLASS_GROUP, is_ego_vehicle
from models.geometry import (MODEL_H, MODEL_W, CameraModel, HorizonEstimator, compute_crop, contact_offset_m, flat_of)
from models.lens import BendEstimator, Lens
from models.prediction.tracker import greedy_match, iou_matrix

BENDS = (0.0, -0.1, -0.2, -0.3)
PICTURES = 12
HALF = MODEL_W / 2


def bent_picture(rgb, bend, w=1024, h=512):
    """A pinhole picture as a lens with this bend would show it, at the same angle of view."""
    rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
    if not bend:
        return rgb
    u, v = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    s = (1 + bend) / (1 + bend * ((u - w / 2) ** 2 + (v - h / 2) ** 2) / (w / 2) ** 2)
    return cv2.remap(rgb, w / 2 + s * (u - w / 2), h / 2 + s * (v - h / 2), cv2.INTER_LINEAR)


def bent_box(box, bend):
    """A model-frame box in that picture (the inverse of Lens.flat_box)."""
    lens = Lens(HALF, MODEL_H / 2, HALF, bend)
    grow = lambda u, v: lens.distort(HALF + (u - HALF) / (1 + bend), MODEL_H / 2 + (v - MODEL_H / 2) / (1 + bend))
    x1, y1, x2, y2 = box
    u, v = (x1 + x2) / 2, (y1 + y2) / 2
    mid, half = grow(u, y2)[0], (grow(x2, v)[0] - grow(x1, v)[0]) / 2
    return [float(q) for q in (mid - half, grow(u, y1)[1], mid + half, grow(u, y2)[1])]


def find_bend(job):
    """(what it is, true bend, files, boxes per file) -> what the estimator makes of it."""
    cv2.setNumThreads(1)
    kind, name, true, files, boxes = job
    est = BendEstimator()
    for k, path in enumerate(files):
        rgb = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
        c = compute_crop(*rgb.shape[:2], MODEL_H, MODEL_W)
        rgb = rgb[c.y0:c.y0 + c.crop_h, c.x0:c.x0 + c.crop_w]
        ignore = [np.divide(bent_box(b, true), (MODEL_W, MODEL_H) * 2) for b in (boxes[k] if boxes else [])]
        est.add(bent_picture(rgb, true) if kind == 'bent' else rgb, ignore)
    best = est.raw()[0] if est.cost else 0.0
    return {'kind': kind, 'name': name, 'true': true, 'found': best, 'used': est.bend(), 'edges': len(est.cost)}


def kitti_bend(calib_path):
    """The division-model bend closest to KITTI's calibrated distortion, over the 2:1 crop."""
    with open(calib_path) as f:
        c = dict(line.split(':', 1) for line in f if ':' in line)
    K, D = np.array(c['K_02'].split(), float).reshape(3, 3), np.array(c['D_02'].split(), float)
    half = float(c['S_02'].split()[1])                          # half the width of a 2:1 crop = its height
    r = np.linspace(0.1, 0.98, 20)
    q = cv2.undistortPoints(np.stack([K[0, 2] + r * half, 0 * r + K[1, 2]], 1)[:, None], K, D)[:, 0, 0] * K[0, 0] / half
    return float(np.sum((r / q - 1) * r ** 2) / np.sum(r ** 4))


def distances(samples, saved, bend, found):
    """Relative distance errors on boxes bent by `bend`: {correction: (error, where in the picture)}.
    found = {city: bend used}."""
    out = {'none': [], 'found': [], 'true': []}
    horizons = {}
    for label, _ in samples:
        sensor, (W, H), boxes = parse_gtbbox3d(label)
        city = os.path.basename(os.path.dirname(label))
        crop = compute_crop(H, W, MODEL_H, MODEL_W)
        cam = camera_from_sensor(sensor, crop)
        dets = [d for d in saved[os.path.basename(label)] if not is_ego_vehicle(d['box'], MODEL_H, MODEL_W)]
        cand = [d for d in dets if CLASS_GROUP.get(d['class_name']) == 'vehicle']
        eligible = [b for b in boxes if b.label in VEHICLE_LABELS and is_moderate(b, crop)]
        match = greedy_match(iou_matrix([to_model_box(b.modal, crop) for b in eligible], [d['box'] for d in cand]), 0.5) \
            if eligible and cand else []
        seen = {id(d): bent_box(d['box'], bend) for d in dets}
        for how, k in (('none', 0.0), ('found', found[city]), ('true', bend)):
            # The same angle of view, whatever the bend is taken to be
            lens, g = Lens(HALF, MODEL_H / 2, HALF, k), 1 + k
            c = CameraModel(cam.fx / g, cam.fy / g, HALF + (cam.cx - HALF) / g, MODEL_H / 2 + (cam.cy - MODEL_H / 2) / g,
                            horizon_v=MODEL_H / 2 + (cam.cy - MODEL_H / 2) / g, height_m=PRIOR_HEIGHT)
            view = {i: dict(class_name=d['class_name'], box=b, flat_box=lens.flat_box(b))
                    for i, b, d in ((id(d), seen[id(d)], d) for d in dets) if b[3] < MODEL_H - 2}
            est = horizons.setdefault((city, how), HorizonEstimator(c.horizon_v, PRIOR_HEIGHT, fit_height=True))
            c = est.calibrate(c, list(view.values()))
            for gi, dj in match:
                d = view.get(id(cand[dj]))
                if d is None:
                    continue
                _, z, _, ok = c.box_to_world(flat_of(d), offset_m=contact_offset_m(d['class_name']))
                true = nearest_range(eligible[gi], sensor)
                if ok:
                    out[how].append(((z - true) / true, abs((d['box'][0] + d['box'][2]) / 2 - HALF) / HALF, true))
    return {how: np.array(v) for how, v in out.items()}


def summary(e):
    """Median error (and signed) for the middle half of the picture and its sides, objects within 40 m."""
    near = e[e[:, 2] < 40]
    parts = {'middle': near[near[:, 1] < 0.5], 'sides': near[near[:, 1] >= 0.5]}
    return {k: {'n': len(v), 'error': float(np.median(np.abs(v[:, 0]))), 'bias': float(np.median(v[:, 0]))}
            for k, v in parts.items()}


def sample_clips():
    from inference.engine import DriveEngine
    from inference.video import LENS_FRAMES, MAX_FRAMES, spread_frames, sampling
    engine, out = DriveEngine(), {}
    for path in sorted(glob.glob('demo/sample_clips/*.mp4')):
        cap = cv2.VideoCapture(path)
        stride, n = sampling(cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), max_frames=MAX_FRAMES)
        out[os.path.basename(path)] = engine.look_ahead(list(spread_frames(cap, stride * n, LENS_FRAMES)))['bend']
    return out


def to_markdown(res):
    L = ["# The lens correction on cameras with a known lens", "",
         f"Generated {res['generated']} by `scripts/evaluate_lens.py`. A bend of -0.1 moves what is at the side of the "
         "picture by a tenth of half its width; a fisheye lens that sees 115 degrees has -0.36.", "",
         "## Finding the bend", "",
         "| Pictures | True bend | Drives or cities | Median error | Largest error | Bend reported |", "|---|---|---|---|---|---|"]
    for kind, title in (('plain', 'Cityscapes, as they are'), ('bent', 'Cityscapes, bent on purpose'),
                        ('kitti', 'KITTI originals, 6 a drive')):
        for true in sorted({round(r['true'], 2) for r in res['bends'] if r['kind'] == kind}, reverse=True):
            r = [x for x in res['bends'] if x['kind'] == kind and round(x['true'], 2) == true]
            e = np.abs([x['used'] - x['true'] for x in r])
            L.append(f"| {title} | {true:g} | {len(r)} | {np.median(e):.2f} | {e.max():.2f} | "
                     f"{sum(x['used'] < 0 for x in r)} of {len(r)} |")
    if res.get('clips'):
        L += ["", "Sample clips (no truth): " + ", ".join(f"{k} {v:g}" for k, v in res['clips'].items()) + "."]
    L += ["", "## Distances to vehicles within 40 m", "",
          f"Cityscapes val, {res['n_images']} images, boxes from the detector. Median error (bias). Sides = the outer "
          "quarter of the picture's width on the left and on the right.", "",
          "| Bend | Correction | Middle of the picture | Sides |", "|---|---|---|---|"]
    name = {'none': 'none', 'found': 'bend found from the pictures', 'true': 'true bend'}
    for bend, r in res['distances'].items():
        for how, s in r.items():
            L.append(f"| {bend} | {name[how]} | " + " | ".join(
                f"{100 * s[k]['error']:.0f}% ({100 * s[k]['bias']:+.0f}%), n={s[k]['n']}" for k in ('middle', 'sides')) + " |")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', default='data/cityscapes')
    ap.add_argument('--kitti-raw', default=None)
    ap.add_argument('--clips', action='store_true')
    ap.add_argument('--out', default='results/distance')
    a = ap.parse_args()

    jobs, val = [], None
    for split in ('val', 'train'):
        samples = list_samples(a.root, split)
        saved = saved_detections(samples)
        if saved is None:
            sys.exit(f'no saved detections for {split}: run scripts/study_hidden_objects.py --split {split} first')
        val = val or (samples, saved)
        cities = {}
        for s in samples:
            cities.setdefault(os.path.basename(os.path.dirname(s[0])), []).append(s)
        for city, s in cities.items():
            s = [s[i] for i in np.linspace(0, len(s) - 1, PICTURES).astype(int)]
            boxes = [[d['box'] for d in saved[os.path.basename(label)]] for label, _ in s]
            jobs += [('bent' if b else 'plain', city, b, [p for _, p in s], boxes)
                     for b in (BENDS if split == 'val' else (0.0, -0.2))]
    for d in sorted(glob.glob(os.path.join(a.kitti_raw, '20*_drive_*'))) if a.kitti_raw else []:
        true = kitti_bend(os.path.join(a.kitti_raw, 'calib', os.path.basename(d)[:10], 'calib_cam_to_cam.txt'))
        jobs.append(('kitti', os.path.basename(d), true, sorted(glob.glob(os.path.join(d, '*.png'))), None))
    with ProcessPoolExecutor(min(6, os.cpu_count() or 1)) as pool:
        bends = list(pool.map(find_bend, jobs))
    samples, saved = val
    found = {(r['name'], r['true']): r['used'] for r in bends}
    cities = {os.path.basename(os.path.dirname(label)) for label, _ in samples}
    res = {'generated': datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC'), 'n_images': len(samples), 'bends': bends,
           'clips': sample_clips() if a.clips else None,
           'distances': {str(b): {how: summary(e) for how, e in
                                  distances(samples, saved, b, {c: found[c, b] for c in cities}).items()} for b in BENDS}}
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, 'lens.json'), 'w') as f:
        json.dump(res, f, indent=1)
    with open(os.path.join(a.out, 'lens.md'), 'w') as f:
        f.write(to_markdown(res))
    print(to_markdown(res))


if __name__ == '__main__':
    main()
