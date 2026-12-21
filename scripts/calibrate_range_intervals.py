"""
Phase 3: calibrated range intervals (split conformal, KITTI).

Data: the KITTI object training labels and calibration (no images needed),
ground-truth 2D boxes, ranged with the true focal length and the online
horizon + camera-height self-calibration (evaluate_kitti.py's
'truefov_selfcal'). Model and method: evaluation/conformal.py.

Test: leave one recording day out. KITTI's training frames come from four
recording days, each with its own rectified camera and roads. For each day,
fit the interval on the other three and measure coverage on it; a new day
is a new camera, as a new dashcam would be. Vehicles and pedestrians are
calibrated separately (they sit on different surfaces: pedestrians on
pavements).

Also measured: the same intervals with the focal length guessed (the demo's
90 deg HFOV prior), where a camera-specific scale error is added that the
intervals were not calibrated for.

Writes results/phase3/range_intervals.{json,md}, and models/range_intervals.json
(the final fit on all four days, which the pipeline loads).

Usage:
  python scripts/calibrate_range_intervals.py --root data/kitti
"""

import argparse
import json
import os
import sys
from datetime import datetime, timezone

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.dirname(__file__))

from evaluate_kitti import GROUPS, evaluate
from evaluation import conformal
from evaluation.kitti import list_frames

LEVELS = (0.68, 0.9)
KNOWN_FOV, UNKNOWN_FOV = 'truefov_selfcal', 'prior_selfcal'
MIN_HELD_OUT = 100          # objects; smaller held-out days are reported but not pooled


def _arrays(rec):
    r = {k: np.asarray(v) for k, v in rec.items()}
    ok = r['valid'].astype(bool) & (r['pred'] > 0)
    return r['pred'][ok].astype(float), r['gt'][ok].astype(float), r['setup'][ok].astype(int)


def _pooled(z_hat, z_true, z0, q):
    """Per-object inside flag and relative width, for pooling across folds."""
    lo, hi = conformal.interval(z_hat, z0, q)
    return (z_true >= lo) & (z_true <= hi), (hi - lo) / z_hat


def _summarise(z_hat, inside, width, bins=conformal.DEFAULT_BINS):
    out = {'all': {'n': int(len(inside)), 'coverage': float(inside.mean()), 'rel_width': float(np.median(width))}}
    for lo, hi in bins:
        m = (z_hat >= lo) & (z_hat < hi)
        name = f"{lo:g}-{hi:g} m" if np.isfinite(hi) else f"{lo:g}+ m"
        out[name] = ({'n': int(m.sum()), 'coverage': float(inside[m].mean()),
                      'rel_width': float(np.median(width[m]))} if m.any() else {'n': 0})
    return out


def run(root):
    res, rec = evaluate(root, list_frames(root), [KNOWN_FOV, UNKNOWN_FOV], return_records=True)
    setups = {s['index']: s for s in res['camera_setups']}
    out = {'groups': {}, 'camera_setups': res['camera_setups']}
    final = {}
    for g in GROUPS:
        z_hat, z_true, day = _arrays(rec[KNOWN_FOV][g])
        folds, pooled = [], {lv: ([], [], []) for lv in LEVELS}
        for d in sorted(np.unique(day)):
            test, cal = day == d, day != d
            fit = conformal.calibrate(z_hat[cal], z_true[cal], levels=LEVELS)
            fold = {'day_fx': setups[d]['fx'], 'n_test': int(test.sum()), 'n_cal': int(cal.sum()),
                    'z0_m': fit['z0_m'], 'q': fit['q'], 'coverage': {}}
            for lv in LEVELS:
                q = fit['q'][f'{lv:g}']
                inside, width = _pooled(z_hat[test], z_true[test], fit['z0_m'], q)
                fold['coverage'][f'{lv:g}'] = {'coverage': float(inside.mean()),
                                               'rel_width': float(np.median(width))}
                if test.sum() >= MIN_HELD_OUT:
                    pooled[lv][0].append(z_hat[test]); pooled[lv][1].append(inside); pooled[lv][2].append(width)
            folds.append(fold)

        fit_all = conformal.calibrate(z_hat, z_true, levels=LEVELS)
        final[g] = fit_all
        zu, tu, _ = _arrays(rec[UNKNOWN_FOV][g])
        unknown = {f'{lv:g}': conformal.coverage(zu, tu, fit_all['z0_m'], fit_all['q'][f'{lv:g}'])
                   for lv in LEVELS}
        out['groups'][g] = {
            'folds': folds,
            'held_out_pooled': {f'{lv:g}': _summarise(*(np.concatenate(a) for a in pooled[lv]))
                                for lv in LEVELS if pooled[lv][0]},
            'final_fit': fit_all,
            'unknown_fov_with_final_fit': unknown,
        }
    return out, final


def to_markdown(out):
    L = ["# Calibrated range intervals (KITTI, leave one recording day out)\n",
         "Ranges from ground-truth boxes with the true focal length and online self-calibration. "
         "Interval: Z * exp(+/- q * sqrt(1 + (Z / z0)^2)), split conformal on the other days "
         "(evaluation/conformal.py). Nominal coverage: " + ", ".join(f"{100 * lv:g}%" for lv in LEVELS)
         + f". Days with fewer than {MIN_HELD_OUT} objects are listed but not pooled.\n"]
    for g, d in out['groups'].items():
        L.append(f"\n## {g.capitalize()}s\n")
        L.append("| Held-out day (fx) | Objects | z0 | " + " | ".join(
            f"Coverage at {100 * lv:g}% (width)" for lv in LEVELS) + " |")
        L.append("|---|---|---|" + "---|" * len(LEVELS))
        for f in d['folds']:
            L.append(f"| {f['day_fx']:.1f} | {f['n_test']} | {f['z0_m']:.0f} m | " + " | ".join(
                f"{100 * f['coverage'][f'{lv:g}']['coverage']:.1f}% (+/-{50 * f['coverage'][f'{lv:g}']['rel_width']:.0f}%)"
                for lv in LEVELS) + " |")
        if d['held_out_pooled']:
            L.append("\nPooled over held-out days, by estimated range (relative width is the full "
                     "interval, hi - lo, over the estimate):\n")
            bins = list(next(iter(d['held_out_pooled'].values())))
            L.append("| Level | " + " | ".join(bins) + " |")
            L.append("|---|" + "---|" * len(bins))
            for lv, per in d['held_out_pooled'].items():
                L.append(f"| {100 * float(lv):g}% | " + " | ".join(
                    f"{100 * per[b]['coverage']:.1f}% (width {100 * per[b]['rel_width']:.0f}%, n={per[b]['n']})"
                    if per[b]['n'] else "-" for b in bins) + " |")
        ff = d['final_fit']
        L.append(f"\nFinal fit (all days, n={ff['n']}): z0 = {ff['z0_m']:.1f} m, q = "
                 + ", ".join(f"{k}: {v:.4f}" for k, v in ff['q'].items()) + ".\n")
        L.append("With the focal length guessed (90 deg HFOV), the same intervals cover: " + ", ".join(
            f"{100 * float(lv):g}% -> {100 * c['all']['coverage']:.1f}%"
            for lv, c in d['unknown_fov_with_final_fit'].items()) + ".\n")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', default='data/kitti')
    ap.add_argument('--out', default='results/phase3')
    ap.add_argument('--model-out', default='models/range_intervals.json')
    args = ap.parse_args()

    out, final = run(args.root)
    stamp = datetime.now(timezone.utc).isoformat(timespec='seconds')
    out['timestamp'] = stamp
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, 'range_intervals.json'), 'w') as fh:
        json.dump(out, fh, indent=2)
    md = to_markdown(out)
    with open(os.path.join(args.out, 'range_intervals.md'), 'w') as fh:
        fh.write(md)

    model = {
        'description': "Range interval Z * exp(+/- q * sqrt(1 + (Z / z0)^2)) per object group and "
                       "coverage level. Written by scripts/calibrate_range_intervals.py.",
        'data': "KITTI object training (7,481 frames), ground-truth boxes, true focal length, "
                "online horizon + camera-height self-calibration",
        'valid_when': "the focal length (HFOV) is right; a guessed FOV adds a scale error not covered",
        'held_out_coverage': {g: {lv: per['all']['coverage'] for lv, per in d['held_out_pooled'].items()}
                              for g, d in out['groups'].items()},
        'groups': {g: {'z0_m': f['z0_m'], 'q': f['q'], 'n': f['n']} for g, f in final.items()},
        'created': stamp,
    }
    with open(args.model_out, 'w') as fh:
        json.dump(model, fh, indent=2)
    print(md)


if __name__ == '__main__':
    main()
