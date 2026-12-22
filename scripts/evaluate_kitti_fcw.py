"""
The collision warning end to end on KITTI tracking: images in, warning out.

    python scripts/evaluate_kitti_fcw.py --root data/kitti/tracking

Unlike scripts/evaluate_kitti_ttc.py, which feeds the labelled 2D boxes to the
tracker, every input here comes from the pipeline itself: D-FINE's boxes,
SegFormer's labels (for hidden wheels), the hood filter, the contact offset and
the online calibration. The labels are only used for scoring, with the same
events and the same definitions of hit and false warning.

Needs the tracking benchmark's left colour images next to its labels and
calibration: training/image_02/<sequence>/<frame>.png. The networks run once and
their output is saved in <root>/perception (~0.25 s a frame on an M3 Pro); a
sequence that is already there needs no images.

Two settings, one estimator per sequence (= video):
  truefov : the horizontal field of view from the calibration, as a user of the
            demo would enter it;
  prior   : field of view unknown (the 90 degree default).

Writes results/time_to_collision/warning_end_to_end.{json,md}.
"""
import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluation.kitti import parse_calib_file
from evaluation.kitti_fcw import MATCH_IOU, hfov_from_calib, perceive_sequence, replay, score_sequence
from evaluation.kitti_tracking import FRAME_DT_S, RANGE_BINS, summarise

MODES = ('truefov', 'prior')
LEVELS = ('clear', 'caution', 'warning')


def perceive(root, seqs, cache):
    """Run the networks on the sequences that are not saved yet."""
    todo = [s for s in seqs if not os.path.exists(os.path.join(cache, s + '.npz'))]
    if not todo:
        return
    missing = [s for s in todo if not os.path.isdir(os.path.join(root, 'training', 'image_02', s))]
    if missing:
        sys.exit(f"no images for sequences {' '.join(missing)} under {root}/training/image_02")
    from inference.engine import DriveEngine
    engine = DriveEngine()
    for s in todo:
        t0 = time.time()
        n = perceive_sequence(engine, os.path.join(root, 'training', 'image_02', s), os.path.join(cache, s + '.npz'))
        print(f"  {s}: {n} frames, {time.time() - t0:.0f} s", flush=True)


def score(seq, mode, root, cache):
    """Replay and score one sequence: (number of frames, score_sequence's result)."""
    path = os.path.join(cache, seq + '.npz')
    hfov = None
    if mode == 'truefov':
        P2 = parse_calib_file(os.path.join(root, 'training', 'calib', seq + '.txt'))
        with np.load(path) as z:
            hfov = hfov_from_calib(P2, int(z['size'][1]))
    frames, size = replay(path, hfov)
    return len(frames), score_sequence(root, seq, frames, size)


def distance_summary(records):
    """Range error of matched vehicles, by true distance."""
    out = {}
    for lo, hi in RANGE_BINS:
        r = [x for x in records if x['group'] == 'vehicle' and lo <= x['z_gt'] < hi]
        e = np.array([(x['z'] - x['z_gt']) / x['z_gt'] for x in r if x['z'] is not None])
        key = f"{lo:g}-{hi:g} m" if math.isfinite(hi) else f"{lo:g}+ m"
        out[key] = {'n': len(r), 'with_range': len(e) / len(r) if r else None,
                    'abs_rel': float(np.median(np.abs(e))) if len(e) else None,
                    'bias_rel': float(np.median(e)) if len(e) else None}
    return out


def _pct(v, sign=False):
    return '-' if v is None else f"{100 * v:{'+' if sign else ''}.0f}%"


def _num(v, nd=1):
    return '-' if v is None or not math.isfinite(v) else f"{v:.{nd}f}"


def _describe(f):
    """One line on what is under the box of a false warning."""
    g = f['label']
    if g is None:
        return 'no labelled object under the box'
    parts = [f"{g['type']}, {g['z']:.0f} m ahead, {abs(g['x']):.1f} m {'left' if g['x'] < 0 else 'right'} of centre"]
    if g['occluded'] > 1:
        parts.append('mostly hidden')
    parts.append('speed unknown' if g['vz'] is None else
                 f"true TTC {g['ttc']:.1f} s" if math.isfinite(g['ttc']) else 'not closing')
    return ', '.join(parts)


def to_markdown(res):
    n = res['n_frames']
    L = ["# The collision warning end to end on KITTI tracking", "",
         f"Generated {res['generated']} by `scripts/evaluate_kitti_fcw.py`. {res['n_sequences']} training "
         f"sequences, {n} images at 10 Hz ({n * FRAME_DT_S / 60:.1f} min). Boxes from D-FINE, occluders from "
         "SegFormer, horizon and camera height estimated online; the labels are used only for scoring. "
         "Events, hits and false warnings are defined as in `ttc_kitti_tracking.md`. In brackets: events and hits "
         "if objects that only cross the lane count as events too.", "",
         "## Warning", "",
         "| Boxes | Field of view | Events | Hit | Median delay | Warnings shown | True | At true caution | False | "
         "False / hour |", "|---|---|---|---|---|---|---|---|---|---|"]
    rows = [('detector', m, res['runs'][m]['warning']['agreed']) for m in MODES if m in res['runs']]
    rows += [(k, m, w) for k, m, w in res['labelled']]
    for src, mode, w in rows:
        delay = '-' if w['median_delay_s'] is None else f"{w['median_delay_s']:+.1f} s"
        L.append(f"| {src} | {'given' if mode == 'truefov' else 'unknown'} | {w['gt_episodes']} "
                 f"({w['lane_episodes']}) | {w['hits']} ({w['lane_hits']}) | {delay} | {w['pred_episodes']} | {w['pred_true']} | "
                 f"{w['pred_at_gt_caution']} | {w['pred_false']} | {w['false_per_hour']:.1f} |")
    for m in res['runs']:
        r = res['runs'][m]
        L += ["", f"### {'Field of view given' if m == 'truefov' else 'Field of view unknown'}", "",
              "Level shown per frame (rows: ground truth):", "",
              "| | clear | caution | warning |", "|---|---|---|---|"]
        c = r['warning']['agreed']['confusion_shown']
        L += [f"| {g} | " + " | ".join(str(c[g][p]) for p in LEVELS) + " |" for g in LEVELS]
        L += ["", f"False warnings ({len(r['false'])}):", "",
              "| Drive | Frames | Shown | What was there |", "|---|---|---|---|"]
        L += [f"| {f['seq']} | {f['start']}-{f['end']} | {f['class_name']} at {_num(f['range_m'], 0)} m, "
              f"TTC {_num(f['ttc_s'])} s | {_describe(f)} |" for f in r['false']]
        L += ["", f"Missed events ({len(r['missed'])}):", "",
              "| Drive | Frames | Object | Lowest true TTC |", "|---|---|---|---|"]
        L += [f"| {f['seq']} | {f['start']}-{f['end']} | {f['type']}, {f['z_gt']:.0f} m ahead, "
              f"{abs(f['x_gt']):.1f} m {'left' if f['x_gt'] < 0 else 'right'} of centre | {f['ttc_gt']:.1f} s |"
              for f in r['missed']]
        L += ["", f"No warning because the object only crosses the lane ({len(r['crossings'])}):", "",
              "| Drive | Frames | Object | Lowest true TTC | Where the labels have it then |", "|---|---|---|---|---|"]
        L += [f"| {f['seq']} | {f['start']}-{f['end']} | {f['type']}, {f['z_gt']:.0f} m ahead, "
              f"{abs(f['x_gt']):.1f} m {'left' if f['x_gt'] < 0 else 'right'} of centre | {f['ttc_gt']:.1f} s | "
              f"{abs(f['x_then']):.1f} m {'left' if f['x_then'] < 0 else 'right'}, {f['then_s']:.1f} s later |"
              for f in r['crossings']]
    L += ["", "## Time to collision", "",
          "Closing objects, by true TTC. Available = share of labelled object-frames with an estimate (a missed "
          f"detection counts as none); matched at IoU {MATCH_IOU:g}. Error = median |TTC - true| / true, bias = "
          "median signed.", "",
          "| Field of view | Objects | 0-2 s: avail / error / bias | 2-4 s | 4-8 s |", "|---|---|---|---|---|"]
    for m, r in res['runs'].items():
        for group in ('vehicle', 'vulnerable'):
            for scope in ('all', 'in_path'):
                cells = []
                for x in r[group][f'ttc_{scope}']['agreed'].values():
                    cells.append('-' if not x.get('available') else f"{_pct(x['available'])} / {_pct(x['abs_rel'])} / "
                                 f"{_pct(x['bias_rel'], True)} (n={x['n']})")
                L.append(f"| {'given' if m == 'truefov' else 'unknown'} | {'vehicles' if group == 'vehicle' else 'people, cyclists'}"
                         f"{', in the lane' if scope == 'in_path' else ''} | " + " | ".join(cells) + " |")
    L += ["", "## Distance to vehicles", "",
          "Median error by true distance, on the tracked (filtered) range; share of labelled vehicles with one.", "",
          "| Field of view | 0-10 m | 10-20 m | 20-40 m | 40+ m |", "|---|---|---|---|---|"]
    for m, r in res['runs'].items():
        L.append(f"| {'given' if m == 'truefov' else 'unknown'} | " + " | ".join(
            f"{_pct(x['abs_rel'])}, bias {_pct(x['bias_rel'], True)} ({_pct(x['with_range'])} of {x['n']})"
            for x in r['distance'].values()) + " |")
    return "\n".join(L) + "\n"


def labelled_box_rows(out_dir):
    """The labelled-box results, for the same table."""
    path = os.path.join(out_dir, 'ttc_kitti_tracking.json')
    if not os.path.exists(path):
        return []
    with open(path) as fh:
        runs = json.load(fh)['runs']
    return [(name, mode, runs[key]['warning']['agreed']) for name, mode, key in (
        ('labelled', 'truefov', 'truefov_selfcal'), ('labelled + noise', 'truefov', 'truefov_selfcal noisy'),
        ('labelled', 'prior', 'prior_selfcal'), ('labelled + noise', 'prior', 'prior_selfcal noisy')) if key in runs]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    ap.add_argument('--root', default='data/kitti/tracking')
    ap.add_argument('--out', default='results/time_to_collision')
    ap.add_argument('--cache', default=None, help='saved network output (default: <root>/perception)')
    ap.add_argument('--sequences', nargs='+', default=None, help='only these (e.g. 0000 0004)')
    ap.add_argument('--perceive-only', action='store_true', help='save the network output, do not score')
    args = ap.parse_args()

    cache = args.cache or os.path.join(args.root, 'perception')
    seqs = args.sequences or sorted(f[:-4] for f in os.listdir(os.path.join(args.root, 'training', 'label_02'))
                                    if f.endswith('.txt'))
    perceive(args.root, seqs, cache)
    if args.perceive_only:
        return
    res = {'generated': datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC'), 'n_sequences': len(seqs),
           'runs': {}, 'labelled': labelled_box_rows(args.out) if args.sequences is None else []}
    pool = ProcessPoolExecutor(min(4, os.cpu_count() or 1))
    for mode in MODES:
        recs, agrees, false, missed, crossings, n = [], [], [], [], [], 0
        for frames, (r, a, f, m, c) in pool.map(score, seqs, [mode] * len(seqs), [args.root] * len(seqs),
                                             [cache] * len(seqs)):
            recs += r
            agrees.append({'agreed': a})
            false += f
            missed += m
            crossings += c
            n += frames
        res['runs'][mode] = {**summarise(recs, agrees), 'distance': distance_summary(recs),
                             'false': false, 'missed': missed, 'crossings': crossings}
        res['n_frames'] = n
        print(f"  {mode}: {len(recs)} labelled object-frames", flush=True)
    os.makedirs(args.out, exist_ok=True)
    clean = json.loads(json.dumps(res), parse_constant=lambda c: None)       # inf (not closing) -> null
    with open(os.path.join(args.out, 'warning_end_to_end.json'), 'w') as fh:
        json.dump(clean, fh, indent=1)
    md = to_markdown(res)
    with open(os.path.join(args.out, 'warning_end_to_end.md'), 'w') as fh:
        fh.write(md)
    print(md)


if __name__ == '__main__':
    main()
