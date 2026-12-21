"""
README figure: estimated vs true time to collision on KITTI tracking ->
docs/assets/ttc_kitti.png.

    python scripts/make_ttc_figure.py --root data/kitti/tracking

Vehicles closing faster than 0.5 m/s, true FOV + self-calibration, the label
boxes as detections (left) and with box-edge noise at the level the filters
assume (right); the same runs as scripts/evaluate_kitti_ttc.py. Lines: median
estimate per 0.5 s bin of true TTC; bands: middle half (25-75%).
"""
import argparse
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

from evaluation.kitti_tracking import run_sequence, sequence_image_sizes

# Reference categorical slots 1-3 (validated all-pairs on white), text inks
CUES = [('ttc_range', 'Range rate', '#257de0'),
        ('ttc_scale', 'Box expansion', '#f47230'),
        ('ttc', 'Both (the warning)', '#00b894')]
TEXT, TEXT2, GRID = '#191919', '#666666', '#e6e6e6'
BINS = np.arange(0.5, 8.01, 0.5)
MIN_N = 30


def records(root, noisy):
    seqs = sorted(f[:-4] for f in os.listdir(os.path.join(root, 'training', 'label_02')) if f.endswith('.txt'))
    sizes = sequence_image_sizes(root, seqs)
    out = []
    for s in seqs:
        r, _, _ = run_sequence(root, s, sizes[s], 'truefov_selfcal', noisy)
        out += [x for x in r if x['group'] == 'vehicle' and x['ttc_gt'] is not None
                and math.isfinite(x['ttc_gt'])]
    return out


def panel(ax, recs, title):
    gt = np.array([r['ttc_gt'] for r in recs])
    ax.plot([0, 8], [0, 8], color=TEXT2, lw=1, ls=(0, (4, 3)), zorder=1)
    for key, name, color in CUES:
        xs, med, lo, hi = [], [], [], []
        for a, b in zip(BINS[:-1], BINS[1:]):
            sel = [r[key] for r, g in zip(recs, gt) if a <= g < b and r[key] is not None]
            if len(sel) < MIN_N:
                continue
            q = np.percentile(sel, [25, 50, 75])
            xs.append((a + b) / 2); lo.append(q[0]); med.append(q[1]); hi.append(q[2])
        ax.fill_between(xs, lo, hi, color=color, alpha=0.14, lw=0, zorder=2)
        ax.plot(xs, med, color=color, lw=2, zorder=3, label=name, solid_capstyle='round')
    ax.set_xlim(0, 8)
    ax.set_ylim(0, 10)
    ax.set_title(title, fontsize=11, color=TEXT, loc='left', pad=8)
    ax.set_xlabel('true time to collision (s)', fontsize=9.5, color=TEXT2)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color('#bdbdbd')
    ax.tick_params(colors=TEXT2, labelsize=9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='data/kitti/tracking')
    ap.add_argument('--out', default='docs/assets/ttc_kitti.png')
    args = ap.parse_args()
    clean, noisy = records(args.root, False), records(args.root, True)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), dpi=150, sharey=True)
    panel(axes[0], clean, 'Label boxes')
    panel(axes[1], noisy, 'With detector-like box noise')
    axes[0].set_ylabel('estimated time to collision (s)', fontsize=9.5, color=TEXT2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=3, frameon=False, fontsize=9.5,
               bbox_to_anchor=(0.5, 1.02), labelcolor=TEXT)
    fig.text(0.01, -0.04, 'KITTI tracking, 21 drives, vehicles closing faster than 0.5 m/s, true FOV + '
             'self-calibration. Lines: median per 0.5 s bin; bands: middle half; dashed: estimate = truth.', fontsize=8.5, color=TEXT2)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(args.out, bbox_inches='tight', facecolor='white')
    print('wrote', args.out, len(clean), len(noisy))


if __name__ == '__main__':
    main()
