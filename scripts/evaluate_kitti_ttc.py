"""
Time to collision (TTC) and the collision warning against KITTI tracking ground truth.

    python scripts/evaluate_kitti_ttc.py --root data/kitti/tracking

Needs only the tracking benchmark's labels and calibration (10 MB, see
evaluation/kitti_tracking.py), not the images: each frame's labelled 2D
boxes go through the pipeline's geometry, tracker and warning as detections
would, and the TTCs it estimates are compared with ground-truth TTC from the
3D tracks.

So this measures the geometry, the two Kalman filters and the warning logic,
with the detector replaced by the labels: an upper bound on the detector side.
The `noisy` runs add independent Gaussian noise to every box edge at the
level the filters assume (models.geometry.box_edge_sigma_px: 0.5 px + 4% of
box height), fitted to D-FINE's frame-to-frame jitter on the sample clips.

Objects fed to the tracker: occlusion level <= 1 ("fully" or "partly
visible"), at least MIN_HEIGHT_PX tall, at least half inside the pipeline's
2:1 crop (clipped to it). Calibration, one estimator per sequence (= video):
  oracle          true focal length + the sequence's road plane fitted to its
                  3D labels (no online calibration);
  truefov_selfcal true focal length, online horizon + camera height (the demo
                  with the FOV given);
  prior_selfcal   90 deg FOV prior, online horizon + height (FOV unknown).

The warning is scored against the same rule applied to ground truth (an
object with |x| < 1.8 m and constant-velocity TTC <= 2.5 s), as KITTI has no
near-collisions: it says whether the pipeline's estimates reach the rule's
decision, not whether the rule predicts crashes.

Writes results/time_to_collision/ttc_kitti_tracking.{json,md}.
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone


sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluation.kitti_tracking import (FRAME_DT_S, MODES, RULES, run_sequence, sequence_image_sizes,
                                       summarise)
from inference.fcw import CAUTION_TTC_S


def _pct(v):
    return '-' if v is None else f"{100 * v:.0f}%"


def to_markdown(res):
    L = ["# Time to collision and the warning vs KITTI tracking ground truth", "",
         f"Generated {res['generated']} by `scripts/evaluate_kitti_ttc.py`. "
         f"{res['n_sequences']} training sequences, {res['n_frames']} frames at 10 Hz "
         f"({res['n_frames'] * FRAME_DT_S / 60:.1f} min). Label boxes as detections (no detector); "
         "`noisy` adds box-edge noise at the level the filters assume. Ground-truth TTC = nearest-corner "
         "range / closing speed (line fit over 0.7 s), constant velocity, as the pipeline estimates it.", ""]
    for group, title in (('vehicle', 'Vehicles'), ('vulnerable', 'Pedestrians and cyclists')):
        L += [f"## {title}: TTC error by ground-truth TTC", "",
              "Closing objects (ground truth closing faster than 0.5 m/s). `agreed` = the TTC the warning "
              "uses (the later of range rate and box expansion, both required). Available = share of "
              "object-frames with an estimate; error = median |TTC - GT| / GT; bias = median signed "
              "(negative = early); within 25% of GT.", "",
              "| Run | Cue | Objects | 0-2 s: avail / error / bias / ±25% | 2-4 s | 4-8 s |",
              "|---|---|---|---|---|---|"]
        for run, r in res['runs'].items():
            for scope in ('all', 'in_path'):
                for cue, s in r[group][f'ttc_{scope}'].items():
                    if scope == 'in_path' and cue != 'agreed':
                        continue
                    cells = []
                    for b in ('0-2 s', '2-4 s', '4-8 s'):
                        x = s[b]
                        cells.append('-' if not x.get('available') else
                                     f"{_pct(x['available'])} / {_pct(x['abs_rel'])} / "
                                     f"{100 * x['bias_rel']:+.0f}% / {_pct(x['within_25'])} (n={x['n']})")
                    L.append(f"| {run} | {cue} | {'in path' if scope == 'in_path' else 'all'} | " +
                             " | ".join(cells) + " |")
        L += ["", f"Objects NOT closing (ground truth slower than 0.5 m/s, or opening): share of "
                  f"object-frames with a TTC <= {CAUTION_TTC_S:g} s, i.e. a spurious caution if in path.", "",
              "| Run | Object-frames | agreed | range rate | box expansion |", "|---|---|---|---|---|"]
        for run, r in res['runs'].items():
            nc = r[group]['not_closing']
            s = nc['spurious_caution']
            L.append(f"| {run} | {nc['n']} | {_pct(s['agreed'])} | {_pct(s['range_rate'])} | "
                     f"{_pct(s['box_expansion'])} |")
        L += ["", "Closing-speed error (median |v - v_GT|, m/s) by ground-truth range; share with a speed:", "",
              "| Run | 0-10 m | 10-20 m | 20-40 m | 40+ m |", "|---|---|---|---|---|"]
        for run, r in res['runs'].items():
            cells = []
            for b, x in r[group]['closing_speed'].items():
                cells.append('-' if x['median_abs_err_mps'] is None else
                             f"{x['median_abs_err_mps']:.2f} ({_pct(x['available'])})")
            L.append(f"| {run} | " + " | ".join(cells) + " |")
        L.append("")
    L += ["## Collision warning vs the same rule on ground truth", "",
          "Ground-truth warning episode = consecutive frames with an in-path object (|x| < 1.8 m) at "
          "ground-truth TTC <= 2.5 s that does not only cross the lane (at its present sideways speed its centre "
          "is still within 3.2 m by then). In brackets: the same with crossing objects counted too. Hit = the pipeline shows 'warning' within the episode +- 0.5 s; "
          "delay = first pipeline warning - episode start. A pipeline warning episode is false if ground "
          "truth stays 'clear' over it +- 0.5 s ('at GT caution' if it reaches caution only).", "",
          "Rule `agreed` is the shipped one; `range_rate_only` and `box_expansion_only` drive the same "
          "warning with one cue (ablation).", "",
          "| Run | Rule | GT episodes | Hit | Median delay | Pipeline episodes | True | At GT caution | False | "
          "False / hour |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for run, r in res['runs'].items():
        for rule, w in r['warning'].items():
            delay = '-' if w['median_delay_s'] is None else f"{w['median_delay_s']:+.1f} s"
            L.append(f"| {run} | {rule} | {w['gt_episodes']} ({w['lane_episodes']}) | {w['hits']} ({w['lane_hits']}) | "
                     f"{delay} | "
                     f"{w['pred_episodes']} | {w['pred_true']} | {w['pred_at_gt_caution']} | {w['pred_false']} | "
                     f"{w['false_per_hour']:.1f} |")
    L += ["", "Frame-level confusion of the shipped rule (rows ground truth, columns the level shown, "
              "after the 1 s hold), per run:", ""]
    for run, r in res['runs'].items():
        c = r['warning']['agreed']['confusion_shown']
        L += [f"**{run}**", "", "| GT \\ shown | clear | caution | warning |", "|---|---|---|---|"]
        L += [f"| {g} | " + " | ".join(str(c[g][p]) for p in ('clear', 'caution', 'warning')) + " |"
              for g in ('clear', 'caution', 'warning')]
        L.append("")
    if res.get('notes'):
        L += ["## Notes", ""] + [f"- {n}" for n in res['notes']]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    ap.add_argument('--root', default='data/kitti/tracking')
    ap.add_argument('--out', default='results/time_to_collision')
    ap.add_argument('--modes', nargs='+', default=list(MODES), choices=MODES)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--limit', type=int, default=None, help='first N sequences only')
    args = ap.parse_args()

    label_dir = os.path.join(args.root, 'training', 'label_02')
    seqs = sorted(f[:-4] for f in os.listdir(label_dir) if f.endswith('.txt'))[:args.limit]
    sizes = sequence_image_sizes(args.root, seqs)
    res = {'generated': datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC'),
           'n_sequences': len(seqs), 'image_sizes': {s: list(sizes[s]) for s in seqs}, 'runs': {},
           'notes': []}
    n_frames = 0
    t0 = time.time()
    for mode in args.modes:
        for noisy in (False, True):
            run = f"{mode}{' noisy' if noisy else ''}"
            recs, agrees, notes = [], [], set()
            for s in seqs:
                rules = tuple(RULES) if mode == 'truefov_selfcal' else ('agreed',)
                r, a, note = run_sequence(args.root, s, sizes[s], mode, noisy, seed=args.seed, rules=rules)
                recs += r
                agrees.append(a)
                if note != 'road plane' and mode == 'oracle':
                    notes.add(f"sequence {s}: {note}")
            n_frames = sum(a['agreed']['frames'] for a in agrees)
            res['runs'][run] = summarise(recs, agrees)
            res['notes'] += sorted(notes - set(res['notes']))
            print(f"  {run}: {len(recs)} object-frames, {time.time() - t0:.0f} s", flush=True)
    res['n_frames'] = n_frames
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, 'ttc_kitti_tracking.json'), 'w') as fh:
        json.dump(res, fh, indent=1)
    md = to_markdown(res)
    with open(os.path.join(args.out, 'ttc_kitti_tracking.md'), 'w') as fh:
        fh.write(md)
    print(md)


if __name__ == '__main__':
    main()
