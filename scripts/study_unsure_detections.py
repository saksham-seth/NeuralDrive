"""
How long should detections the detector is unsure about keep a track going?

    python scripts/study_unsure_detections.py --root data/kitti/tracking

ByteTrack matches low-score boxes to tracks it already has, which bridges short
gaps but also keeps following things that were never there. Two settings limit
that: the lowest score used, and how long such boxes may carry a track without a
confident one in between (Tracker.max_unsure_s).

The rule was fixed before the numbers were seen: on the even-numbered KITTI
tracking drives, take the setting with the highest HOTA, averaged over cars and
pedestrians, among those that catch no fewer warning events there than the old
setting. The odd-numbered drives are only for testing it. The same is then done
with the halves swapped, to see whether the choice depends on the half.

Uses the detections saved by scripts/evaluate_kitti_fcw.py and takes about a
minute and a half. Writes results/tracking/unsure_detections.{json,md}.
"""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluation import kitti_fcw
from evaluation.kitti import parse_calib_file
from evaluation.kitti_mot import CLASSES, load_labels, scored_frames, tracked_boxes
from evaluation.kitti_tracking import warning_summary
from evaluation.tracking_metrics import score_sequence, summarise
from models.geometry import compute_crop
from models.prediction.tracker import Tracker

SCORES, SECONDS = (0.1, 0.2, 0.3), (None, 1.0, 0.5, 0.3)
OLD, NONE = (0.1, None), (0.5, None)                               # as before; confident boxes only
SETTINGS = [(s, t) for s in SCORES for t in SECONDS] + [NONE]
HALVES = {'even': lambda seq: int(seq) % 2 == 0, 'odd': lambda seq: int(seq) % 2 == 1}


def run(job):
    """One drive with one setting: ({class: tracking counts}, warning agreement)."""
    root, seq, (score, seconds) = job
    path = os.path.join(root, 'perception', seq + '.npz')
    with np.load(path) as z:
        width = int(z['size'][1])
    P2 = parse_calib_file(os.path.join(root, 'training', 'calib', seq + '.txt'))
    tracker = Tracker(new_track_thresh=0.5, low_thresh=score, max_unsure_s=seconds)
    frames, size = kitti_fcw.replay(path, kitti_fcw.hfov_from_calib(P2, width), tracker=tracker)
    crop = compute_crop(*size)
    labels = load_labels(os.path.join(root, 'training', 'label_02', seq + '.txt'), crop, len(frames))
    tracked = tracked_boxes([t for t, _ in frames], crop)
    return ({cls: score_sequence(scored_frames(labels, tracked, cls)[0]) for cls in CLASSES},
            kitti_fcw.score_sequence(root, seq, frames, size)[1])


def summary(done, seqs, setting):
    """Tracking and warning numbers of one setting over some drives."""
    parts = [done[s, setting] for s in seqs]
    out = {cls: summarise([p[0][cls] for p in parts]) for cls in CLASSES}
    out['score'] = float(np.mean([out[c]['HOTA'] for c in CLASSES]))
    w = warning_summary([p[1] for p in parts])
    out['warning'] = {k: w[k] for k in ('gt_episodes', 'hits', 'pred_episodes', 'pred_true', 'pred_false', 'frames')}
    return out


def choose(rows):
    allowed = [s for s in rows if rows[s]['warning']['hits'] >= rows[OLD]['warning']['hits']]
    return max(allowed, key=lambda s: rows[s]['score'])


def name(setting):
    score, seconds = setting
    if setting == NONE:
        return 'confident boxes only'
    return f"score {score}+, {'no limit' if seconds is None else f'at most {seconds} s'}" + (' (old)' if setting == OLD else '')


def table(rows, settings):
    lines = ['| Setting | Mean HOTA | Cars: HOTA / MOTA / id switches | Pedestrians | Warning events caught | False warnings |',
             '|---|---|---|---|---|---|']
    cell = lambda r: f"{100 * r['HOTA']:.1f} / {100 * r['MOTA']:.1f} / {r['switches']}"
    for s in settings:
        r, w = rows[s], rows[s]['warning']
        lines.append(f"| {name(s)} | {100 * r['score']:.2f} | {cell(r['car'])} | {cell(r['pedestrian'])} | "
                     f"{w['hits']} of {w['gt_episodes']} | {w['pred_false']} |")
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', default='data/kitti/tracking')
    ap.add_argument('--out', default='results/tracking')
    ap.add_argument('--workers', type=int, default=min(6, os.cpu_count() or 1))
    args = ap.parse_args()
    seqs = sorted(f[:-4] for f in os.listdir(os.path.join(args.root, 'perception')) if f.endswith('.npz'))
    keys = [(s, setting) for s in seqs for setting in SETTINGS]
    with ProcessPoolExecutor(args.workers) as pool:
        done = dict(zip(keys, pool.map(run, [(args.root, *k) for k in keys])))

    res = {'generated': datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC'), 'halves': {}}
    lines = ['# How long unsure detections may keep a track going', '',
             f"Generated {res['generated']} by `scripts/study_unsure_detections.py` on the KITTI tracking drives, with the "
             "detector's boxes. HOTA and MOTA in %.", '']
    for half, other in (('even', 'odd'), ('odd', 'even')):
        rows = {h: {s: summary(done, [q for q in seqs if HALVES[h](q)], s) for s in SETTINGS} for h in (half, other)}
        best = choose(rows[half])
        res['halves'][half] = {'chosen': name(best), 'chosen_on': {name(s): r for s, r in rows[half].items()},
                               'tested_on': {name(s): rows[other][s] for s in (OLD, best, NONE)}}
        lines += [f'## Chosen on the {half}-numbered drives: {name(best)}', '', *table(rows[half], SETTINGS), '',
                  f'Tested on the {other}-numbered drives:', '', *table(rows[other], dict.fromkeys((OLD, best, NONE))), '']
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, 'unsure_detections.json'), 'w') as fh:
        json.dump(res, fh, indent=1, default=float)
    with open(os.path.join(args.out, 'unsure_detections.md'), 'w') as fh:
        fh.write('\n'.join(lines))
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
