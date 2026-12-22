"""
The tracker against KITTI's tracking labels (scripts/evaluate_kitti_tracking.py),
by the benchmark's rules for its two classes, cars and pedestrians:

- a tracked box on an object that is not scored counts neither way: vans for
  cars, seated people for pedestrians, objects cut by the image border or mostly
  hidden (occlusion level 3);
- nor does an unmatched box that is at most 25 px tall or lies at least half
  inside a region KITTI marked DontCare.

Two differences, both because of what the demo is:
- it only sees the middle 2:1 part of KITTI's wide images, so an object cut by
  that crop is treated like one cut by the image border, and what lies outside
  is left out;
- the detector has no class for riders and calls them people, while KITTI has
  'Cyclist' for rider and bicycle together. A person on a cyclist counts neither
  way (riders_neutral=False: as a false pedestrian, KITTI's own rule).

So the numbers are not comparable with the KITTI leaderboard.
"""
from __future__ import annotations

import os
from types import SimpleNamespace

import numpy as np

from evaluation.tracking_metrics import MATCH_IOU, best_pairs, overlap
from models.prediction.tracker import Tracker

CLASSES = {'car': 'Car', 'pedestrian': 'Pedestrian'}             # scored class -> KITTI type
NEUTRAL = {'car': ('Van',), 'pedestrian': ('Person',)}           # the labels call seated people 'Person'
TRACKED_AS = {'car': 'car', 'pedestrian': 'person'}              # the tracker's class
MAX_OCCLUSION, MIN_HEIGHT = 2, 25


def load_labels(path, crop, n_frames, riders_neutral=True):
    """Per frame: ids, types, boxes (source pixels, clipped to the crop), occlusion
    levels, scored (bool), dont_care boxes. Labels entirely outside the crop are left out."""
    x0, x1, y0, y1 = crop.x0, crop.x0 + crop.crop_w, crop.y0, crop.y0 + crop.crop_h
    frames = [{'ids': [], 'types': [], 'boxes': [], 'occlusion': [], 'scored': [], 'dont_care': []} for _ in range(n_frames)]
    with open(path) as fh:
        for line in fh:
            p = line.split()
            if len(p) < 17 or int(p[0]) >= n_frames:
                continue
            f, kind, box = frames[int(p[0])], p[2], [float(v) for v in p[6:10]]
            cut = [min(max(box[0], x0), x1), min(max(box[1], y0), y1), min(max(box[2], x0), x1), min(max(box[3], y0), y1)]
            if cut[2] <= cut[0] or cut[3] <= cut[1]:
                continue
            if kind == 'DontCare':
                f['dont_care'].append(cut)
                continue
            if kind == 'Cyclist' and riders_neutral:
                kind = 'Person'
            f['ids'].append(int(p[1]))
            f['types'].append(kind)
            f['boxes'].append(cut)
            f['occlusion'].append(int(float(p[4])))
            f['scored'].append(int(float(p[3])) == 0 and int(float(p[4])) <= MAX_OCCLUSION and cut == box)
    return frames


def tracked_boxes(frames, crop):
    """The tracker's output per frame (a list of its dicts) as [(id, class, box in source pixels)]."""
    shift = np.array([crop.x0, crop.y0, crop.x0, crop.y0], float)
    return [[(d['track_id'], d['class_name'], np.asarray(d['box_exact'], float) / crop.scale + shift) for d in tracked]
            for tracked in frames]


def scored_frames(labels, tracked, cls):
    """What the metrics need for one class: [(true ids, tracked ids, IoU)] per frame,
    after setting aside what KITTI does not score. The boxes come along, for looking."""
    out, boxes = [], []
    for lab, tr in zip(labels, tracked, strict=True):
        use = [i for i, k in enumerate(lab['types']) if k == CLASSES[cls] or k in NEUTRAL[cls]]
        scored = np.array([lab['scored'][i] and lab['types'][i] == CLASSES[cls] for i in use], bool)
        ids, true = np.array([lab['ids'][i] for i in use], int), np.array([lab['boxes'][i] for i in use], float).reshape(-1, 4)
        mine = [(i, b) for i, c, b in tr if c == TRACKED_AS[cls]]
        t_ids, t_box = np.array([i for i, _ in mine], int), np.array([b for _, b in mine], float).reshape(-1, 4)
        iou = overlap(true, t_box)
        rows, cols = best_pairs(np.where(iou >= MATCH_IOU, iou, 0.0))
        keep = np.ones(len(t_ids), bool)
        keep[cols] = scored[rows]
        free = np.setdiff1d(np.arange(len(t_ids)), cols)
        small = t_box[free, 3] - t_box[free, 1] <= MIN_HEIGHT
        keep[free] = ~(small | (overlap(t_box[free], lab['dont_care'], of_first=True) > 0.5).any(axis=1))
        out.append((ids[scored], t_ids[keep], iou[scored][:, keep]))
        boxes.append((true[scored], t_box[keep]))
    return out, boxes


def perfect_ids(frames):
    """The same boxes with each matched one given its object's id: about the best an
    association could do with them."""
    out = []
    for g, t, iou in frames:
        ids = [f'box {i}' for i in t]
        for r, c in zip(*best_pairs(np.where(iou >= MATCH_IOU, iou, 0.0))):
            ids[c] = f'object {g[r]}'
        out.append(([f'object {i}' for i in g], ids, iou))
    return out


def switch_causes(labels, tracked, frames, events):
    """Why objects changed id, counted from score_sequence's 'switch_events': where the
    old id went, or if it is gone, whether the object was hidden since it last had it."""
    out = {'old id moved to a neighbour': 0, 'two tracks on the object': 0, 'old id on nothing labelled': 0,
           'mostly hidden in between': 0, 'other': 0}
    for f, obj, old, _ in events:
        lab, box = labels[f], next((b for i, _, b in tracked[f] if i == old), None)
        if box is not None:
            iou = overlap([box], lab['boxes'])[0]
            best = int(iou.argmax())
            cause = ('old id on nothing labelled' if iou[best] < 0.1 else 'two tracks on the object'
                     if lab['ids'][best] == obj else 'old id moved to a neighbour')
        else:
            had = lambda k: any(i == obj and j == old and frames[k][2][a, b] >= MATCH_IOU
                                for a, i in enumerate(frames[k][0]) for b, j in enumerate(frames[k][1]))
            last = next(k for k in range(f - 1, -1, -1) if had(k))
            hidden = [o for k in range(last, f + 1) for i, o in zip(labels[k]['ids'], labels[k]['occlusion']) if i == obj]
            cause = 'mostly hidden in between' if max(hidden) >= MAX_OCCLUSION else 'other'
        out[cause] += 1
    return out


class LastBoxTracker(Tracker):
    """Matches against where an object was last seen instead of where it should be now."""

    def _associate(self, tracks, dets, iou_thresh):
        still = [SimpleNamespace(kf=SimpleNamespace(box=t.det['box']), group=t.group) for t in tracks]
        return super()._associate(still, dets, iou_thresh)


def write_kitti(folder, seq, labels, tracked):
    """Labels and tracks as KITTI files, for TrackEval: <folder>/labels/label_02 and
    <folder>/trackers/neuraldrive/data. A label that is not scored is written as truncated."""
    rest = '-1 -1 -1 -1000 -1000 -1000 -10'
    num = lambda box: ' '.join(repr(float(v)) for v in box)
    for sub, lines in (
            (os.path.join('labels', 'label_02'),
             [f"{f} {i} {k} {0 if ok else 1} 0 -10 {num(b)} {rest}" for f, lab in enumerate(labels)
              for i, k, b, ok in zip(lab['ids'], lab['types'], lab['boxes'], lab['scored'])]
             + [f"{f} -1 DontCare -1 -1 -10 {num(b)} {rest}" for f, lab in enumerate(labels) for b in lab['dont_care']]),
            (os.path.join('trackers', 'neuraldrive', 'data'),
             [f"{f} {i} {name} -1 -1 -10 {num(b)} {rest} 1" for f, tr in enumerate(tracked) for i, c, b in tr
              for cls, name in CLASSES.items() if TRACKED_AS[cls] == c])):
        os.makedirs(os.path.join(folder, sub), exist_ok=True)
        with open(os.path.join(folder, sub, seq + '.txt'), 'w') as fh:
            fh.write('\n'.join(lines) + '\n')
