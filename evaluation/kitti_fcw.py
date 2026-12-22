"""
The collision warning end to end on KITTI tracking: camera images in, warning
out, scored against the 3D labels (scripts/evaluate_kitti_fcw.py).

evaluation/kitti_tracking.py feeds the labelled 2D boxes to the tracker; here
the boxes come from the detector and nothing from the labels reaches the
pipeline. The networks run once per frame (perceive_sequence) and their output
is saved; replay() then runs the demo's own code on it
(inference/pipeline.WarningPipeline), so a second camera setting costs seconds.

Ground truth, events, hits and false warnings are defined exactly as for the
labelled boxes, so the two results can be compared directly.
"""
from __future__ import annotations

import glob
import math
import os

import cv2
import numpy as np

from data.class_info import DET_CLASS_NAMES
from evaluation.kitti_tracking import (FRAME_DT_S, IN_PATH_HALF_WIDTH_M, TRACKING_TO_PIPELINE, VULNERABLE,
                                       gt_motion, level_of, model_box, parse_tracking_labels, scored_box,
                                       ttc_if_in_lane, ttc_if_in_path, warning_agreement)
from inference.fcw import agreed_ttc
from inference.pipeline import WarningPipeline
from models.detector import CLASS_GROUP
from models.geometry import MODEL_H, MODEL_W, compute_crop
from models.prediction.tracker import greedy_match, iou_matrix

MATCH_IOU = 0.5


def perceive_frames(engine, frames, out_path, **extra):
    """Run the detector and the segmentation on a video's frames (RGB) and save
    what the warning needs: boxes, classes, scores, label maps. extra arrays are
    saved with them. Returns the number of frames."""
    from inference.engine import to_model_frame

    frame, boxes, classes, scores, segs, size = [], [], [], [], [], None
    for i, rgb in enumerate(frames):
        size = size or rgb.shape[:2]
        dets, seg = engine.perceive(rgb, to_model_frame(rgb), labels_only=True)
        segs.append(seg)
        for d in dets:
            frame.append(i)
            boxes.append(d['box'])
            classes.append(d['class_id'])
            scores.append(d['confidence'])
    if not segs:
        raise ValueError(f'no frames for {out_path}')
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    tmp = out_path + '.tmp.npz'
    np.savez_compressed(tmp, size=np.array(size), frame=np.array(frame, int), seg=np.stack(segs),
                        box=np.array(boxes, float).reshape(-1, 4), cls=np.array(classes, int),
                        score=np.array(scores, float), **extra)
    os.replace(tmp, out_path)            # a file under its final name is complete
    return len(segs)


def perceive_sequence(engine, image_dir, out_path):
    """perceive_frames on every image of a KITTI sequence."""
    paths = sorted(glob.glob(os.path.join(image_dir, '*.png')))
    if not paths:
        raise FileNotFoundError(f'no images in {image_dir}')
    if [int(os.path.basename(p)[:-4]) for p in paths] != list(range(len(paths))):
        raise ValueError(f'{image_dir}: frames missing')

    def images():
        for p in paths:
            bgr = cv2.imread(p)
            if bgr is None:
                raise ValueError(f'unreadable image {p}')
            yield cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return perceive_frames(engine, images(), out_path)


def hfov_from_calib(P2, width) -> float:
    """Horizontal field of view in degrees: what a user would type into the demo."""
    return math.degrees(2 * math.atan(width / (2 * P2[0, 0])))


def saved_detections(z):
    """The boxes in an open perceive_frames file: a list of detections per frame."""
    out = [[] for _ in range(len(z['seg']))]
    for f, box, cls, score in zip(z['frame'], z['box'], z['cls'], z['score']):
        out[f].append({'box': box.tolist(), 'class_id': int(cls), 'class_name': DET_CLASS_NAMES[int(cls)],
                       'confidence': float(score)})
    return out


def replay(path, hfov_deg, tracker=None, frame_dt=FRAME_DT_S, bend=0.0):
    """The warning pipeline on saved detections, as DriveEngine runs it, or with
    another tracker (scripts/evaluate_kitti_tracking.py).
    Returns ([(tracked objects, warning dict)] per frame, (H, W))."""
    with np.load(path) as z:
        size, seg, detections = z['size'], z['seg'], saved_detections(z)
    pipe = WarningPipeline(hfov_deg=hfov_deg)
    pipe.tracker = tracker or pipe.tracker
    pipe.reset(frame_dt=frame_dt, bend=bend)
    H, W = int(size[0]), int(size[1])
    out = []
    for f, dets in enumerate(detections):
        tracked, fcw, _ = pipe.track_frame(dets, seg[f], H, W)
        out.append((tracked, fcw))
    return out, (H, W)


def match_to_labels(tracked, labelled):
    """{index into labelled: tracked object}, greedy at IoU >= MATCH_IOU within a
    class group. labelled = [(KITTI type, model-frame box)]. KITTI's cyclist is
    rider and bicycle in one box, so either of the detector's two may match it."""
    if not tracked or not labelled:
        return {}
    iou = iou_matrix(np.array([b for _, b in labelled], float), np.array([d['box'] for d in tracked], float))
    for i, (kind, _) in enumerate(labelled):
        groups = {CLASS_GROUP[TRACKING_TO_PIPELINE[kind]]} | ({'person'} if kind == 'Cyclist' else set())
        for j, d in enumerate(tracked):
            if CLASS_GROUP[d['class_name']] not in groups:
                iou[i, j] = 0.0
    return {i: tracked[j] for i, j in greedy_match(iou, MATCH_IOU)}


def score_sequence(root, seq, frames, size):
    """
    frames, size: from replay(). Returns (records, warning agreement, false
    warnings, missed events, crossings), the first two in the form
    kitti_tracking.summarise takes. A labelled object the pipeline does not show
    has no estimate. crossings = objects in the lane and close in time without a
    warning that only cross it, with where the labels put them at that time.
    """
    label_path = os.path.join(root, 'training', 'label_02', seq + '.txt')
    labels = parse_tracking_labels(label_path)
    everything = parse_tracking_labels(label_path, types=tuple(TRACKING_TO_PIPELINE) + ('Misc',))
    motion = gt_motion(everything)
    crop = compute_crop(*size, MODEL_H, MODEL_W)
    n = len(frames)
    by_frame, all_by_frame = [[] for _ in range(n)], [[] for _ in range(n)]
    for src, dst in ((labels, by_frame), (everything, all_by_frame)):
        for lab in src:
            if lab.frame < n:
                dst[lab.frame].append(lab)

    records, gt_levels, lane_levels = [], [], []
    for f, (tracked, _) in enumerate(frames):
        scored = [(lab, box) for lab in by_frame[f] if (box := scored_box(lab.obj, crop)) is not None]
        now = [motion[f, lab.track_id] for lab, _ in scored]
        gt_levels.append(level_of(map(ttc_if_in_path, now)))
        lane_levels.append(level_of(map(ttc_if_in_lane, now)))
        hit = match_to_labels(tracked, [(lab.obj.type, box) for lab, box in scored])
        for i, (lab, _) in enumerate(scored):
            g, d = motion[f, lab.track_id], hit.get(i)
            if g['vz'] is None:
                continue
            records.append({
                'seq': seq, 'frame': f, 'gt_id': lab.track_id, 'matched': d is not None,
                'group': 'vulnerable' if lab.obj.type in VULNERABLE else 'vehicle',
                'z_gt': g['z_near'], 'x_gt': g['x'], 'vz_gt': g['vz'], 'ttc_gt': g['ttc'],
                'in_path_gt': abs(g['x']) < IN_PATH_HALF_WIDTH_M,
                'z': d['world_z'] if d and d.get('range_valid') else None,
                'vz': d['velocity'] if d and d.get('velocity_sigma') is not None else None,
                'ttc_range': d.get('ttc_s') if d else None, 'ttc_scale': d.get('ttc_scale_s') if d else None,
                'ttc': agreed_ttc(d) if d else None})

    levels = [fcw['level'] for _, fcw in frames]
    agree = warning_agreement(gt_levels, levels)
    agree['raw_confusion'] = warning_agreement(gt_levels, [fcw['raw_level'] for _, fcw in frames])['confusion']
    lane = agree['lane_episodes'] = warning_agreement(lane_levels, levels)['gt_episodes']
    false = [explain(seq, e, frames, all_by_frame, motion, crop)
             for e in agree['pred_episodes'] if e['kind'] == 'false']
    missed = [{'seq': seq, 'start': e['start'], 'end': e['end'],
               **closest_in_path(e, by_frame, motion, crop)} for e in agree['gt_episodes'] if not e['hit']]
    crossings = [{'seq': seq, 'start': e['start'], 'end': e['end'],
                  **closest_in_path(e, by_frame, motion, crop, ttc_if_in_lane)} for e in lane
                 if not e['hit'] and 'warning' not in gt_levels[e['start']:e['end'] + 1]]
    return records, agree, false, missed, crossings


def closest_in_path(episode, by_frame, motion, crop, ttc_of=ttc_if_in_path):
    """The labelled object behind a missed ground-truth event, and its sideways
    position x_then when it would have been hit (or when last labelled before)."""
    best = min(((ttc_of(motion[f, lab.track_id]), f, lab)
                for f in range(episode['start'], episode['end'] + 1) for lab in by_frame[f]
                if scored_box(lab.obj, crop) is not None and ttc_of(motion[f, lab.track_id]) is not None),
               key=lambda t: t[0])
    ttc, f, lab = best
    g = motion[f, lab.track_id]
    then = max(k for k, tid in motion if tid == lab.track_id and k <= f + round(ttc / FRAME_DT_S))
    return {'x_then': motion[then, lab.track_id]['x'], 'then_s': (then - f) * FRAME_DT_S,
            'type': lab.obj.type, 'gt_id': lab.track_id, 'ttc_gt': ttc, 'z_gt': g['z_near'], 'x_gt': g['x'],
            'vz_gt': g['vz'], 'occluded': lab.obj.occluded}


def explain(seq, episode, frames, all_by_frame, motion, crop):
    """What a false warning was about: the object the pipeline named at the frame
    that raised it, and the label under it, whatever its class or occlusion."""
    f = next((i for i in range(episode['start'], episode['end'] + 1)
              if frames[i][1]['raw_level'] == 'warning'), episode['start'])
    tracked, fcw = frames[f]
    d = next((t for t in tracked if t.get('track_id') == fcw['track_id']), None)
    out = {'seq': seq, 'start': episode['start'], 'end': episode['end'], 'frame': f, 'class_name': fcw['class_name'],
           'range_m': fcw['range_m'], 'ttc_s': fcw['ttc_s'], 'x_m': d['world_x'] if d else None, 'label': None}
    if d is None:
        return out
    cand = [(lab, box) for lab in all_by_frame[f] if (box := model_box(lab.obj.box, crop, min_frac=0.05)) is not None]
    if cand:
        iou = iou_matrix(np.array([d['box']], float), np.array([b for _, b in cand], float))[0]
        k = int(iou.argmax())
        if iou[k] >= 0.3:
            lab = cand[k][0]
            g = motion[f, lab.track_id]
            out['label'] = {'type': lab.obj.type, 'gt_id': lab.track_id, 'iou': float(iou[k]),
                            'occluded': lab.obj.occluded, 'z': g['z_near'], 'x': g['x'], 'vz': g['vz'],
                            'ttc': g['ttc'], 'height_px': lab.obj.height_px}
    return out
