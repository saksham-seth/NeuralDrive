"""
Score the tracker on KITTI's 21 labelled tracking drives (7,987 frames at 10 Hz).

    python scripts/evaluate_kitti_tracking.py --root data/kitti/tracking

The boxes are the detector's, as saved by scripts/evaluate_kitti_fcw.py in
<root>/perception, and the code after it is the demo's own. HOTA, MOTA and IDF1
for cars and pedestrians by KITTI's rules, on the part of the image the demo
sees (evaluation/kitti_mot.py says how that differs from the benchmark). One
setting was chosen on these drives, to leave out low-score boxes:
scripts/study_unsure_detections.py chooses it on half of them and tests it on the
other half.

The detections also go through other versions of the tracker, and the tracker's
own boxes are scored with perfect identities, which shows what association costs.

--export DIR writes the labels and tracks as KITTI files, in the layout TrackEval
reads (github.com/JonathonLuiten/TrackEval).

Takes about a minute. Writes results/tracking/kitti_tracking.{json,md}.
"""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluation.kitti import parse_calib_file
from evaluation.kitti_fcw import hfov_from_calib, replay
from evaluation.kitti_mot import (CLASSES, LastBoxTracker, load_labels, perfect_ids, scored_frames, switch_causes,
                                  tracked_boxes, write_kitti)
from evaluation.tracking_metrics import score_sequence, summarise
from models.geometry import compute_crop
from models.prediction.tracker import Tracker

BASE = {'new_track_thresh': 0.5, 'low_thresh': 0.5}                # as inference/pipeline.py
VARIANTS = {                                                       # name -> (class, changed settings)
    'full': ('The tracker', Tracker, {}),
    'with_low': ('With low-score boxes, as before', Tracker, {'low_thresh': 0.1}),
    'no_buffer': ('Without enlarging small boxes to match them', Tracker, {'match_buffer': 0.0, 'match_min_px': 0.0}),
    'no_motion': ('Without predicting where a box will be', LastBoxTracker, {}),
    'no_memory': ('Without picking up objects lost for up to 1.5 s', Tracker, {'max_lost_s': 0.0}),
    'plain': ('Without the last three', LastBoxTracker, {'match_buffer': 0.0, 'match_min_px': 0.0, 'max_lost_s': 0.0}),
}


def run(job):
    """One drive through one version of the tracker: {class: counts}."""
    root, seq, variant, riders_neutral, export = job
    path = os.path.join(root, 'perception', seq + '.npz')
    with np.load(path) as z:
        width = int(z['size'][1])
    _, kind, changed = VARIANTS[variant]
    P2 = parse_calib_file(os.path.join(root, 'training', 'calib', seq + '.txt'))
    frames, size = replay(path, hfov_from_calib(P2, width), tracker=kind(**{**BASE, **changed}))
    crop = compute_crop(*size)
    labels = load_labels(os.path.join(root, 'training', 'label_02', seq + '.txt'), crop, len(frames), riders_neutral)
    tracked = tracked_boxes([t for t, _ in frames], crop)
    if export:
        write_kitti(export, seq, labels, tracked)
    out = {}
    for cls in CLASSES:
        scored, _ = scored_frames(labels, tracked, cls)
        out[cls] = score_sequence(scored)
        if variant == 'full':
            out[cls + '/perfect'] = score_sequence(perfect_ids(scored))
            out[cls]['causes'] = switch_causes(labels, tracked, scored, out[cls]['switch_events'])
    return out


def table(res):
    pct = lambda x: f'{100 * x:.1f}'
    lines = ['| | HOTA | DetA | AssA | MOTA | IDF1 | Id switches | Breaks | Mostly tracked | Mostly lost |', '|' + '---|' * 10]
    for name, r in res.items():
        lines.append(f"| {name} | {pct(r['HOTA'])} | {pct(r['DetA'])} | {pct(r['AssA'])} | {pct(r['MOTA'])} | {pct(r['IDF1'])} | "
                     f"{r['switches']} | {r['breaks']} | {r['mostly_tracked']} of {r['objects']} | {r['mostly_lost']} |")
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', default='data/kitti/tracking')
    ap.add_argument('--out', default='results/tracking')
    ap.add_argument('--export', help='also write KITTI files for TrackEval into this new folder')
    ap.add_argument('--workers', type=int, default=min(5, os.cpu_count() or 1))
    args = ap.parse_args()
    seqs = sorted(f[:-4] for f in os.listdir(os.path.join(args.root, 'perception')) if f.endswith('.npz'))
    if not seqs:
        sys.exit(f'no saved detections in {args.root}/perception: run scripts/evaluate_kitti_fcw.py first')
    if args.export and os.path.exists(args.export):
        sys.exit(f'{args.export} exists already')

    runs = [(v, True) for v in VARIANTS] + [('full', False)]
    jobs = [(args.root, s, v, neutral, args.export if (v, neutral) == ('full', True) else None)
            for v, neutral in runs for s in seqs]
    with ProcessPoolExecutor(args.workers) as pool:
        done = list(pool.map(run, jobs))
    by_run = {r: done[i * len(seqs):(i + 1) * len(seqs)] for i, r in enumerate(runs)}
    if args.export:
        frames = {s: len(np.load(os.path.join(args.root, 'perception', s + '.npz'))['seg']) for s in seqs}
        with open(os.path.join(args.export, 'labels', 'evaluate_tracking.seqmap.training'), 'w') as fh:
            fh.write(''.join(f'{s} empty 000000 {n:06d}\n' for s, n in frames.items()))

    res = {'generated': datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC'), 'sequences': seqs, 'classes': {},
           'switch_causes': {}, 'per_sequence': {}}
    lines = ['# The tracker on KITTI tracking', '',
             f"Generated {res['generated']} by `scripts/evaluate_kitti_tracking.py`: {len(seqs)} drives, D-FINE's boxes, the "
             'middle 2:1 part of the image. HOTA, DetA, AssA, MOTA and IDF1 in %.', '']
    for cls in CLASSES:
        full = by_run['full', True]
        rows = {VARIANTS['full'][0]: summarise([d[cls] for d in full]),
                'Same boxes, perfect identities': summarise([d[cls + '/perfect'] for d in full])}
        rows.update({VARIANTS[v][0]: summarise([d[cls] for d in by_run[v, True]]) for v in list(VARIANTS)[1:]})
        if cls == 'pedestrian':
            rows['The tracker, riders counted as false pedestrians'] = summarise([d[cls] for d in by_run['full', False]])
        res['classes'][cls] = rows
        res['per_sequence'][cls] = {s: {**summarise([d[cls]]), 'switch_events': d[cls]['switch_events']}
                                    for s, d in zip(seqs, full)}
        r = rows[VARIANTS['full'][0]]
        causes = {k: sum(d[cls]['causes'][k] for d in full) for k in full[0][cls]['causes']}
        res['switch_causes'][cls] = causes
        lines += [f'## {cls.capitalize()}s', '', f"{r['objects']} objects in {r['true_boxes']} labelled boxes. Found at IoU 0.5: "
                  f"{100 * r['recall']:.1f}%, precision {100 * r['precision']:.1f}%.", '', *table(rows), '',
                  'Id switches: ' + ', '.join(f'{n} {k}' for k, n in causes.items()) + '.', '', '| Drive | ' + ' | '.join(seqs) + ' |', '|' + '---|' * (len(seqs) + 1)]
        per = res['per_sequence'][cls]
        lines += [f'| {k} | ' + ' | '.join(show(per[s]) if per[s]['true_boxes'] else '-' for s in seqs) + ' |' for k, show in
                  (('HOTA', lambda p: f"{100 * p['HOTA']:.0f}"), ('Id switches', lambda p: str(p['switches'])))] + ['']
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, 'kitti_tracking.json'), 'w') as fh:
        json.dump(res, fh, indent=1, default=int)
    with open(os.path.join(args.out, 'kitti_tracking.md'), 'w') as fh:
        fh.write('\n'.join(lines))
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
