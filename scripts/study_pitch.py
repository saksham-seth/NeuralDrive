"""
How quickly the horizon should follow the traffic (models/geometry.HorizonEstimator, "Pitch").

    python scripts/study_pitch.py --root data/kitti/tracking

The long fit takes the horizon from the last 200 car boxes. A road that changes
its slope, or a car that brakes, moves it by a few rows in a fraction of that
time, and at 50 m two rows are a third of the distance. This replays the demo's
own code on the detections that scripts/evaluate_kitti_fcw.py saved for the 21
KITTI tracking drives: with the horizon from the long fit alone, and with the
last boxes counting more, for a few fading times and spreads of car height.

Chosen on the even drives: the setting with the smallest mean |log(distance /
true distance)| over vehicles. The odd drives are only for checking it. Closing
speed, time to collision and the warnings are shown, not used for the choice.

Writes results/distance/pitch.{json,md}. About a minute and a half.
"""
import argparse
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluation.kitti import parse_calib_file
from evaluation.kitti_fcw import hfov_from_calib, replay, score_sequence
from models.geometry import HorizonEstimator

SETTINGS = [None] + [(t, s) for t in (0.1, 0.2, 0.4, 0.8, 1.6) for s in (0.05, 0.1)]
BINS = ((0, 10), (10, 20), (20, 40), (40, math.inf))


def run(job):
    """One drive with one setting: (records, hits, events, false warnings)."""
    root, seq, setting = job
    long_fit = HorizonEstimator.calibrate
    if setting is None:
        HorizonEstimator.calibrate = lambda self, camera, dets, dt=None: long_fit(self, camera, dets)
    else:
        HorizonEstimator.PITCH_S, HorizonEstimator.VOTE_SPREAD = setting
    try:
        path = os.path.join(root, 'perception', seq + '.npz')
        P2 = parse_calib_file(os.path.join(root, 'training', 'calib', seq + '.txt'))
        with np.load(path) as z:
            hfov = hfov_from_calib(P2, int(z['size'][1]))
        records, agree, false, *_ = score_sequence(root, seq, *replay(path, hfov))
    finally:
        HorizonEstimator.calibrate = long_fit
    events = agree['gt_episodes']
    return records, sum(e['hit'] for e in events), len(events), len(false)


def summary(runs):
    cars = [r for records, *_ in runs for r in records if r['group'] == 'vehicle']
    z = np.maximum([(r['z_gt'], r['z']) for r in cars if r['z'] is not None], 1.0)
    v = np.array([(r['z_gt'], r['vz'] - r['vz_gt']) for r in cars if r['vz'] is not None])
    ttc = np.array([(r['ttc_gt'], r['ttc']) for r in cars if r['ttc'] is not None and 0 < r['ttc_gt'] < 4])
    off = np.abs(z[:, 1] / z[:, 0] - 1)
    return {'log_error': float(np.mean(np.abs(np.log(z[:, 1] / z[:, 0])))),
            'distance': [float(np.median(off[(z[:, 0] >= a) & (z[:, 0] < b)])) for a, b in BINS],
            'over_25': float(np.mean(off > 0.25)),
            'speed_mps': [float(np.median(np.abs(v[(v[:, 0] >= a) & (v[:, 0] < b), 1]))) for a, b in BINS],
            'ttc': float(np.median(np.abs(ttc[:, 1] / ttc[:, 0] - 1))),
            'hits': sum(r[1] for r in runs), 'events': sum(r[2] for r in runs), 'false': sum(r[3] for r in runs)}


def name(s):
    return 'long fit only' if s is None else f'{s[0]:g} s, {100 * s[1]:.0f}%'


def to_markdown(res):
    L = ["# How quickly the horizon follows the traffic", "",
         f"Generated {res['generated']} by `scripts/study_pitch.py`: the 21 KITTI tracking drives, detector boxes, true field "
         "of view. Setting: how fast old boxes fade, and the assumed spread of car heights. Distance = median error of "
         "vehicles by true distance; far off = share more than 25% off; speed = median error of the closing speed.", "",
         f"Chosen on the even drives, by the mean log error of the distance: **{res['chosen']}**.", ""]
    for half in ('even', 'odd'):
        L += [f"## {half.capitalize()} drives ({'choice' if half == 'even' else 'check'})", "",
              "| Setting | Log error | Under 10 m | 10-20 m | 20-40 m | Beyond 40 m | Far off | Speed under 10 / 10-20 / 20-40 / "
              "beyond 40 m | TTC error | Events | False |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for s, r in res[half].items():
            L.append(f"| {s} | {r['log_error']:.4f} | " + " | ".join(f"{100 * d:.1f}%" for d in r['distance'])
                     + f" | {100 * r['over_25']:.1f}% | " + " / ".join(f"{x:.2f}" for x in r['speed_mps'])
                     + f" m/s | {100 * r['ttc']:.0f}% | {r['hits']}/{r['events']} | {r['false']} |")
        L.append("")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', default='data/kitti/tracking')
    ap.add_argument('--out', default='results/distance')
    ap.add_argument('--jobs', type=int, default=6)
    a = ap.parse_args()
    seqs = sorted(f[:-4] for f in os.listdir(os.path.join(a.root, 'perception')) if f.endswith('.npz'))
    jobs = [(a.root, s, p) for p in SETTINGS for s in seqs]
    with ProcessPoolExecutor(a.jobs) as pool:
        done = dict(zip([(p, s) for _, s, p in jobs], pool.map(run, jobs)))
    res = {'generated': datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}
    for half in (0, 1):
        res[('even', 'odd')[half]] = {name(p): summary([done[p, s] for s in seqs if int(s) % 2 == half]) for p in SETTINGS}
    res['chosen'] = min(res['even'], key=lambda s: res['even'][s]['log_error'])
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, 'pitch.json'), 'w') as fh:
        json.dump(res, fh, indent=1)
    md = to_markdown(res)
    with open(os.path.join(a.out, 'pitch.md'), 'w') as fh:
        fh.write(md)
    print(md)
    used = name((HorizonEstimator.PITCH_S, HorizonEstimator.VOTE_SPREAD))
    if used != res['chosen']:
        print(f'models/geometry.py uses {used}')


if __name__ == '__main__':
    main()
