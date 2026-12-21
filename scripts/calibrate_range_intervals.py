"""
Phase 3: calibrated range intervals (split conformal, KITTI + Cityscapes 3D).

Data: the KITTI object training labels and calibration (no images needed),
ground-truth 2D boxes, ranged with the true focal length and the online
horizon + camera-height self-calibration (evaluate_kitti.py's
'truefov_selfcal'). Model and method: evaluation/conformal.py.

The online calibration runs per drive (141 drives, each as a video), using
the object devkit's frame-to-drive mapping. Two held-out tests:
  - drives: 10-fold cross-validation with whole drives held out, i.e. a new
    video from a camera seen before. Also reported: the share of held-out
    drives (with enough objects) whose own coverage falls well short.
  - days: leave one recording day out. Each day has its own rectified
    camera and roads, so a held-out day is a new camera.
Vehicles and pedestrians are calibrated separately (they sit on different
surfaces: pedestrians on pavements).

Also measured: the same intervals with the focal length guessed (the demo's
90 deg HFOV prior), where a camera-specific scale error is added that the
intervals were not calibrated for.

Vehicles, second camera: Cityscapes 3D with the pipeline's own D-FINE boxes
(true focal length, self-calibration per city, contact offset: the
'detected_truefov' mode of evaluate_cityscapes3d.py). The shipped vehicle
model is calibrated on KITTI + Cityscapes train with
conformal.calibrate_worst_group (each camera keeps its own coverage) and
tested on Cityscapes val, whose three cities are in neither. Leave-one-dataset-out
runs (KITTI -> Cityscapes, Cityscapes -> KITTI) estimate the coverage on a
camera never seen. Pedestrians stay KITTI-only (Cityscapes 3D has no people).

Writes results/phase3/range_intervals.{json,md}, and models/range_intervals.json
(the shipped fit, which the pipeline loads).

Usage:
  python scripts/calibrate_range_intervals.py --root data/kitti [--no-cityscapes]
"""

import argparse
import json
import os
import sys
from datetime import datetime, timezone

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.dirname(__file__))

import evaluate_cityscapes3d as cs3d
from evaluate_kitti import GROUPS, evaluate
from evaluation import conformal
from evaluation.kitti import list_frames, load_drive_mapping

LEVELS = (0.68, 0.9)
KNOWN_FOV, UNKNOWN_FOV = 'truefov_selfcal', 'prior_selfcal'
MIN_HELD_OUT = 100          # objects; smaller held-out days are reported but not pooled
N_DRIVE_FOLDS = 10
MIN_DRIVE_OBJECTS = 20      # drives with fewer objects are left out of the per-drive spread
SHORTFALL = 0.1             # a drive "falls short" if its coverage is below nominal minus this


def _arrays(rec):
    r = {k: np.asarray(v) for k, v in rec.items()}
    ok = r['valid'].astype(bool) & (r['pred'] > 0)
    return (r['pred'][ok].astype(float), r['gt'][ok].astype(float), r['setup'][ok].astype(int),
            r['drive'][ok])


def _drive_folds(drive, k=N_DRIVE_FOLDS, seed=0):
    """Fold index per object: whole drives assigned to k folds at random."""
    names = np.unique(drive)
    fold_of = dict(zip(names, np.random.default_rng(seed).permutation(len(names)) % k))
    return np.array([fold_of[d] for d in drive])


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


def _drive_cv(z_hat, z_true, drive):
    """10-fold CV over drives: pooled coverage by range, and the spread of
    coverage across individual held-out drives."""
    fold = _drive_folds(drive)
    out = {}
    for lv in LEVELS:
        inside = np.zeros(len(z_hat), bool); width = np.zeros(len(z_hat))
        for f in range(N_DRIVE_FOLDS):
            test = fold == f
            if not test.any():
                continue
            fit = conformal.calibrate(z_hat[~test], z_true[~test], levels=(lv,))
            inside[test], width[test] = _pooled(z_hat[test], z_true[test], fit['z0_m'], fit['q'][f'{lv:g}'])
        per_drive = [inside[drive == d].mean() for d in np.unique(drive)
                     if (drive == d).sum() >= MIN_DRIVE_OBJECTS]
        out[f'{lv:g}'] = {**_summarise(z_hat, inside, width),
                          'drives': {'n': len(per_drive),
                                     'median_coverage': float(np.median(per_drive)),
                                     'share_short': float(np.mean(np.array(per_drive) < lv - SHORTFALL))}}
    return out


def _cityscapes(root, split, device):
    """Vehicles on Cityscapes 3D `split`, ranged end to end as the pipeline does."""
    _, rec = cs3d.evaluate(cs3d.list_samples(root, split), ['detected_truefov'], device,
                           return_records=True)
    r = {k: np.asarray(v) for k, v in rec['detected_truefov'].items()}
    ok = r['valid'].astype(bool) & (r['pred'] > 0)
    return r['pred'][ok].astype(float), r['gt'][ok].astype(float), r['city'][ok]


def _cover(fit, z_hat, z_true):
    return {f'{lv:g}': conformal.coverage(z_hat, z_true, fit['z0_m'], fit['q'][f'{lv:g}']) for lv in LEVELS}


def two_cameras(kitti, cs_train, cs_val, kitti_drive):
    """Vehicle intervals over KITTI (GT boxes) and Cityscapes (D-FINE boxes)."""
    fit_k = conformal.calibrate(*kitti, levels=LEVELS)
    fit_c = conformal.calibrate(*cs_train[:2], levels=LEVELS)
    both = conformal.calibrate_worst_group({'kitti': kitti, 'cityscapes_train': cs_train[:2]}, levels=LEVELS)
    zv, tv, city = cs_val
    out = {'n': {'kitti': int(len(kitti[0])), 'cityscapes_train': int(len(cs_train[0])),
                 'cityscapes_val': int(len(zv))},
           'cities': {'train': sorted(set(cs_train[2].tolist())), 'val': sorted(set(city.tolist()))},
           'tests': {
               'kitti -> cityscapes val': _cover(fit_k, zv, tv),
               'cityscapes train -> kitti': _cover(fit_c, *kitti),
               'cityscapes train -> cityscapes val': _cover(fit_c, zv, tv),
               'both -> cityscapes val': _cover(both, zv, tv)},
           'both_by_val_city': {c: _cover(both, zv[city == c], tv[city == c]) for c in np.unique(city)},
           'final_fit': both}
    # KITTI drives held out, Cityscapes train always in calibration
    fold = _drive_folds(kitti_drive)
    kz, kt = kitti
    cv = {}
    for lv in LEVELS:
        inside, width = np.zeros(len(kz), bool), np.zeros(len(kz))
        for f in range(N_DRIVE_FOLDS):
            test = fold == f
            fit = conformal.calibrate_worst_group({'kitti': (kz[~test], kt[~test]),
                                                   'cityscapes_train': cs_train[:2]}, levels=(lv,))
            inside[test], width[test] = _pooled(kz[test], kt[test], fit['z0_m'], fit['q'][f'{lv:g}'])
        cv[f'{lv:g}'] = _summarise(kz, inside, width)
    out['tests']['both, kitti drives held out (10-fold)'] = cv
    return out


def run(root, devkit, cityscapes=None, device=None):
    drives = load_drive_mapping(devkit)
    res, rec = evaluate(root, list_frames(root), [KNOWN_FOV, UNKNOWN_FOV], return_records=True,
                        drives=drives)
    setups = {s['index']: s for s in res['camera_setups']}
    out = {'groups': {}, 'camera_setups': res['camera_setups'], 'calibration_unit': 'drive'}
    final = {}
    for g in GROUPS:
        z_hat, z_true, day, drive = _arrays(rec[KNOWN_FOV][g])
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
        zu, tu, _, _ = _arrays(rec[UNKNOWN_FOV][g])
        unknown = {f'{lv:g}': conformal.coverage(zu, tu, fit_all['z0_m'], fit_all['q'][f'{lv:g}'])
                   for lv in LEVELS}
        out['groups'][g] = {
            'drive_cv': _drive_cv(z_hat, z_true, drive),
            'folds': folds,
            'held_out_pooled': {f'{lv:g}': _summarise(*(np.concatenate(a) for a in pooled[lv]))
                                for lv in LEVELS if pooled[lv][0]},
            'final_fit': fit_all,
            'unknown_fov_with_final_fit': unknown,
        }
        if g == 'vehicle':
            kitti_vehicle = (z_hat, z_true, drive)
    if cityscapes:
        print("Cityscapes 3D: ranging D-FINE boxes on train and val ...", flush=True)
        tc = two_cameras(kitti_vehicle[:2], _cityscapes(cityscapes, 'train', device),
                         _cityscapes(cityscapes, 'val', device), kitti_vehicle[2])
        out['vehicle_two_cameras'] = tc
        final['vehicle'] = tc['final_fit']
    return out, final


def to_markdown(out):
    L = ["# Calibrated range intervals (KITTI held-out drives and days; Cityscapes 3D held-out cities)\n",
         "Ranges from ground-truth boxes with the true focal length and online self-calibration "
         "per drive. Interval: Z * exp(+/- q * sqrt(1 + (Z / z0)^2)), z0 and q by split conformal "
         "on the training part of each split (evaluation/conformal.py). Nominal coverage: "
         + ", ".join(f"{100 * lv:g}%" for lv in LEVELS) + ". Held-out drives: a new video from a "
         "camera seen in calibration. Held-out days: a new camera. A drive is 'short' when its own "
         f"coverage is more than {100 * SHORTFALL:g} points below nominal (drives with at least "
         f"{MIN_DRIVE_OBJECTS} objects). Days with fewer than {MIN_HELD_OUT} objects are listed but "
         "not pooled.\n"]
    for g, d in out['groups'].items():
        L.append(f"\n## {g.capitalize()}s\n")
        cv = d['drive_cv']
        bins = list(next(iter(cv.values())))
        bins = [b for b in bins if b != 'drives']
        L.append(f"Held-out drives ({N_DRIVE_FOLDS}-fold over drives), by estimated range:\n")
        L.append("| Level | " + " | ".join(bins) + " | Drives short by > 10 points |")
        L.append("|---|" + "---|" * len(bins) + "---|")
        for lv, per in cv.items():
            L.append(f"| {100 * float(lv):g}% | " + " | ".join(
                f"{100 * per[b]['coverage']:.1f}% (width {100 * per[b]['rel_width']:.0f}%, n={per[b]['n']})"
                if per[b]['n'] else "-" for b in bins)
                + f" | {100 * per['drives']['share_short']:.0f}% of {per['drives']['n']} "
                  f"(median drive {100 * per['drives']['median_coverage']:.0f}%) |")
        L.append("\nHeld-out recording days (a new camera):\n")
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
        shipped = ("the shipped model" if not (g == 'vehicle' and out.get('vehicle_two_cameras'))
                   else "not shipped: the vehicle model is the two-camera fit below")
        L.append(f"\nKITTI fit (all days, n={ff['n']}; {shipped}): z0 = {ff['z0_m']:.1f} m, q = "
                 + ", ".join(f"{k}: {v:.4f}" for k, v in ff['q'].items()) + ".\n")
        L.append("With the focal length guessed (90 deg HFOV), the same intervals cover: " + ", ".join(
            f"{100 * float(lv):g}% -> {100 * c['all']['coverage']:.1f}%"
            for lv, c in d['unknown_fov_with_final_fit'].items()) + ".\n")
    tc = out.get('vehicle_two_cameras')
    if tc:
        n = tc['n']
        L.append("\n## Vehicles on two cameras (KITTI + Cityscapes 3D)\n")
        L.append(f"KITTI: {n['kitti']} vehicles, ground-truth boxes. Cityscapes 3D: the pipeline's D-FINE "
                 "boxes matched at IoU 0.5, true focal length, self-calibration per city, contact offset; "
                 f"train {n['cityscapes_train']} vehicles ({len(tc['cities']['train'])} cities), val "
                 f"{n['cityscapes_val']} ({', '.join(tc['cities']['val'])}, in no calibration set). "
                 "The shipped model: KITTI + Cityscapes train, the larger of the two cameras' quantiles "
                 "(conformal.calibrate_worst_group). 'A -> B': calibrated on A, coverage on B, by "
                 "estimated range.\n")
        bins = list(next(iter(next(iter(tc['tests'].values())).values())))
        L.append("| Calibrated on -> tested on | Level | " + " | ".join(bins) + " |")
        L.append("|---|---|" + "---|" * len(bins))
        for name, per_lv in tc['tests'].items():
            for lv, per in per_lv.items():
                L.append(f"| {name} | {100 * float(lv):g}% | " + " | ".join(
                    f"{100 * per[b]['coverage']:.1f}% (width {100 * per[b]['rel_width']:.0f}%, n={per[b]['n']})"
                    if per[b]['n'] else "-" for b in bins) + " |")
        L.append("\nShipped model on each held-out Cityscapes city: " + "; ".join(
            f"{c}: " + ", ".join(f"{100 * float(lv):g}% -> {100 * per['all']['coverage']:.1f}%"
                                 for lv, per in v.items()) for c, v in tc['both_by_val_city'].items()) + ".\n")
        ff = tc['final_fit']
        L.append(f"Shipped vehicle fit: z0 = {ff['z0_m']:.1f} m, q = " + ", ".join(
            f"{k}: {v:.4f}" for k, v in ff['q'].items()) + "; per camera: " + "; ".join(
            f"{g} " + ", ".join(f"{k}: {v:.4f}" for k, v in qq.items()) for g, qq in ff['q_by_group'].items())
            + ".\n")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', default='data/kitti')
    ap.add_argument('--devkit', default='data/kitti/devkit_object')
    ap.add_argument('--out', default='results/phase3')
    ap.add_argument('--model-out', default='models/range_intervals.json')
    ap.add_argument('--cityscapes', default='data/cityscapes')
    ap.add_argument('--no-cityscapes', action='store_true', help='KITTI only')
    ap.add_argument('--device', default=None)
    args = ap.parse_args()
    cityscapes = None if args.no_cityscapes else args.cityscapes
    if cityscapes and not os.path.isdir(os.path.join(cityscapes, 'gtBbox3d')):
        print(f"No {cityscapes}/gtBbox3d: KITTI only.")
        cityscapes = None
    if cityscapes and args.device is None:
        import torch
        args.device = 'mps' if torch.backends.mps.is_available() else 'cpu'

    out, final = run(args.root, args.devkit, cityscapes, args.device)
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
        'data': "KITTI object training (7,481 frames, 141 drives), ground-truth boxes, true focal "
                "length, online horizon + camera-height self-calibration per drive"
                + ("; vehicles also Cityscapes 3D train, D-FINE boxes, true focal length, "
                   "self-calibration per city, contact offset (larger quantile of the two cameras)"
                   if 'vehicle_two_cameras' in out else ""),
        'valid_when': "the focal length (HFOV) is right; a guessed FOV adds a scale error not covered",
        'held_out_coverage': {g: {'kitti_drives_10fold': {lv: per['all']['coverage'] for lv, per in d['drive_cv'].items()},
                                  'kitti_days_pooled': {lv: per['all']['coverage'] for lv, per in d['held_out_pooled'].items()}}
                              for g, d in out['groups'].items()},
        'groups': {g: {'z0_m': f['z0_m'], 'q': f['q'], 'n': f['n']} for g, f in final.items()},
        'created': stamp,
    }
    if 'vehicle_two_cameras' in out:
        model['held_out_coverage']['vehicle'].update({
            name: {lv: per['all']['coverage'] for lv, per in per_lv.items()}
            for name, per_lv in out['vehicle_two_cameras']['tests'].items()})
    with open(args.model_out, 'w') as fh:
        json.dump(model, fh, indent=2)
    print(md)


if __name__ == '__main__':
    main()
