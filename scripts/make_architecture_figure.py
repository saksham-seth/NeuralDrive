"""
Draw the pipeline figure for the README: docs/assets/architecture.{svg,png}.

    python scripts/make_architecture_figure.py

Left: the path from a frame to the collision warning, each stage with what it
was measured on (green). Right: the branches that feed the display or the
distance intervals. The numbers are copied from the README's results; update
both together. Units are inches, so text sizes hold at README width.
"""
import os

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'docs', 'assets')

INK, MUTED, LINE = '#1d2230', '#5b6275', '#9aa0ad'
MAIN_FILL, MAIN_EDGE = '#eef3fb', '#3b63b3'
SIDE_FILL, SIDE_EDGE = '#f5f5f7', '#a3a9b6'
WARN_FILL, WARN_EDGE = '#fdf1ec', '#c8553d'
EVAL = '#2c7a4b'

# title, detail lines, measured-on lines
MAIN = [
    ('Dashcam video, any resolution', ['cropped to 2:1; the lens is measured from straight edges'], []),
    ('Detector: D-FINE-M', ['COCO-trained, used zero-shot; the ego hood\'s box is dropped'],
     ['Cityscapes val: 31.4 AP, 47.9 AP50']),
    ('Metric range from the box bottom', ['flat road: Z = f h / (y2 - v_h); horizon, camera',
                                          'height and tilt self-calibrated from car boxes'],
     ['median error by distance, field of view known:',
      'Cityscapes 3D, detector boxes: 6.8-18.4%',
      'KITTI, labelled boxes: 4.4-11.7%']),
    ('Tracker', ['matching by box overlap; per object a range Kalman',
                 'filter and a box-scale Kalman filter'],
     ['KITTI tracking, detector boxes: HOTA 70.3 for cars,',
      '48.3 for pedestrians']),
    ('Time to collision, measured twice', ['range / closing speed, and box expansion;',
                                           'the later of the two, only when both agree'],
     ['KITTI tracking, detector boxes: 10 / 16 / 19% median',
      'error at true TTC 0-2 / 2-4 / 4-8 s']),
    ('Forward-collision warning', ['an object in the lane, unless it only crosses it: warning at TTC <= 2.5 s,',
                                   'caution at <= 4 s, held for 1 s'],
     ['KITTI tracking, detector boxes: 11 of 12 events, 14 false',
      'in 13.3 min (9 false with labelled boxes)']),
]
# row it sits beside, the row it is fed from, title, detail lines, measured-on lines
SIDE = [
    (0, 0, 'MiDaS-small', ['relative depth for the depth', 'view; never used for distance'], []),
    (1, 0, 'SegFormer-B2', ['segmentation and uncertainty views; finds', 'boxes whose wheels are hidden'],
     ['Cityscapes val: 64.2 mIoU']),
    (2, 2, 'Distance intervals (90%)', ['split conformal on two cameras;', 'shown when the FOV is known'],
     ['coverage 91.2% / 96.5% (new cities /', 'new drives, cameras seen before)']),
]

W = 10.0
MX, BW = 0.05, 5.85
SX, SW = 6.45, 3.5
PAD, TITLE_H, LINE_H, GAP = 0.13, 0.24, 0.185, 0.34
TITLE_PT, TEXT_PT = 12.5, 9.6


def height(detail, measured):
    return PAD + TITLE_H + LINE_H * (len(detail) + len(measured)) + PAD


def box(ax, x, top, w, title, detail, measured, fill, edge, lw):
    h = height(detail, measured)
    ax.add_patch(FancyBboxPatch((x, top - h), w, h, boxstyle='round,pad=0,rounding_size=0.09',
                                fc=fill, ec=edge, lw=lw))
    ax.text(x + 0.15, top - PAD, title, fontsize=TITLE_PT, weight='bold', color=INK, va='top')
    y = top - PAD - TITLE_H
    for line in detail:
        ax.text(x + 0.15, y, line, fontsize=TEXT_PT, color=MUTED, va='top')
        y -= LINE_H
    for line in measured:
        ax.text(x + 0.15, y, line, fontsize=TEXT_PT, color=EVAL, va='top')
        y -= LINE_H
    return h


def arrow(ax, p, q, color, ls='-'):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=12, color=color, lw=1.4,
                                 linestyle=ls, shrinkA=0, shrinkB=0))


def main():
    heights = [height(d, m) for _, d, m in MAIN]
    H = 0.75 + sum(heights) + GAP * (len(MAIN) - 1) + 0.55
    fig = plt.figure(figsize=(W, H), dpi=150)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis('off')
    ax.text(MX, H - 0.1, 'From a dashcam frame to a collision warning', fontsize=15, weight='bold',
            color=INK, va='top')
    ax.text(MX, H - 0.43, 'green: what each stage was measured on', fontsize=TEXT_PT, color=EVAL,
            style='italic', va='top')
    ax.text(SX, H - 0.43, 'supporting branches', fontsize=TEXT_PT, color=MUTED,
            style='italic', va='top')

    tops, top = [], H - 0.75
    for i, (title, detail, measured) in enumerate(MAIN):
        last = i == len(MAIN) - 1
        h = box(ax, MX, top, BW, title, detail, measured, WARN_FILL if last else MAIN_FILL,
                WARN_EDGE if last else MAIN_EDGE, 2.0 if last else 1.4)
        if i:
            arrow(ax, (MX + BW / 2, tops[-1][0] - tops[-1][1]), (MX + BW / 2, top), MAIN_EDGE)
        tops.append((top, h))
        top -= h + GAP

    for row, src, title, detail, measured in SIDE:
        t, h_main = tops[row]
        h = height(detail, measured)
        side_top = t - (h_main - h) / 2
        box(ax, SX, side_top, SW, title, detail, measured, SIDE_FILL, SIDE_EDGE, 1.1)
        st, sh = tops[src]
        start = (MX + BW, st - sh / 2)
        end = (SX, side_top - h / 2)
        arrow(ax, start, end, LINE, ls='--')

    ax.text(MX, 0.32, 'Output: tracks, distances, times to collision and the warning level for every frame.',
            fontsize=TEXT_PT, color=MUTED, va='center')
    os.makedirs(OUT, exist_ok=True)
    for ext in ('svg', 'png'):
        fig.savefig(os.path.join(OUT, f'architecture.{ext}'), facecolor='white')
    print('wrote', os.path.join(OUT, 'architecture.{svg,png}'))


if __name__ == '__main__':
    main()
