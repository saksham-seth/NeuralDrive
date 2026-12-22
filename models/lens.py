"""
The lens: from the picture to the one a pinhole camera would have taken.

A wide-angle dashcam squeezes what is near the sides of the picture. A car that
crosses the road at a constant distance grows on its way to the middle, which
looks like an approach, and one near the edge reads up to twice as far as it is.
The ground-plane model (models/geometry.py) needs straight lines to be straight,
so every box is first moved to where a pinhole camera would have seen it.

One number describes the bend (the division model, Fitzgibbon, CVPR 2001): a
point r half-widths from the picture's centre belongs at r / (1 + bend r^2). 0 is
a pinhole camera, -0.36 a fisheye lens that sees 115 degrees.

BendEstimator finds it in a few frames of the video: real edges are mostly
straight (kerbs, lane markings, roofs, poles), so the right bend is the one
that makes the long edges of the picture straight. It needs no focal length, and
neither do the time to collision and the warning built on it.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

EDGE_W = 1024               # width at which edges are measured
MIN_CURVE = 110             # px of that: shorter curves say little about the bend
MIN_BEND = -0.6
FAR = 4.0                   # a point is moved to at most this many times its distance from the centre


@dataclass(frozen=True)
class Lens:
    cx: float
    cy: float
    half_width: float
    bend: float = 0.0

    def flatten(self, u, v):
        """A pixel of the picture -> the same point in a pinhole camera's picture."""
        x, y = u - self.cx, v - self.cy
        s = 1 / np.maximum(1 + self.bend * (x * x + y * y) / self.half_width ** 2, 1 / FAR)
        return self.cx + s * x, self.cy + s * y

    def distort(self, u, v):
        """The inverse of flatten."""
        x, y = u - self.cx, v - self.cy
        r2 = (x * x + y * y) / self.half_width ** 2
        s = 2 / (1 + np.sqrt(np.maximum(1 - 4 * self.bend * r2, 0.0)))
        return self.cx + s * x, self.cy + s * y

    def flat_box(self, box):
        """A box in the pinhole picture: its bottom and top at the middle of the
        box, where the distance is read, and its sides at half height."""
        x1, y1, x2, y2 = box
        u, v = (x1 + x2) / 2, (y1 + y2) / 2
        mid, bottom = self.flatten(u, y2)
        half = (self.flatten(x2, v)[0] - self.flatten(x1, v)[0]) / 2
        return [mid - half, self.flatten(u, y1)[1], mid + half, bottom]


def focal_length(half_width, hfov_deg, bend=0.0):
    """Focal length (px, at the centre) of a lens that sees hfov_deg across the picture's full width."""
    return half_width / ((1 + bend) * math.tan(math.radians(hfov_deg) / 2))


def _edge_points(slope, a, b):
    """Where the edge runs along a detected segment: the peak of the brightness
    slope across it, to a fraction of a pixel."""
    along = (b - a) / np.hypot(*(b - a))
    across, o = np.array([-along[1], along[0]]), np.arange(-4, 4.01, 0.5)
    t = np.linspace(0, 1, max(4, int(np.hypot(*(b - a)) / 4)))
    p = (a + t[:, None] * (b - a))[:, None] + o[None, :, None] * across
    v = cv2.remap(slope, p[..., 0].astype(np.float32), p[..., 1].astype(np.float32), cv2.INTER_LINEAR)
    i = v.argmax(1)
    row = np.flatnonzero((i > 0) & (i < len(o) - 1) & (v.max(1) > 12))
    i = i[row]
    left, top, right = v[row, i - 1], v[row, i], v[row, i + 1]
    shift = 0.5 * (left - right) / np.minimum(left - 2 * top + right, -1e-6)
    return p[row, i] + (0.5 * shift)[:, None] * across


def _chains(seg):
    """Segments (N, 4) joined to curves where one goes on from another with a small
    turn: lists of (start, end) points."""
    ends = np.concatenate([seg[:, :2], seg[:, 2:]])                   # start points, then end points
    n = len(seg)
    d = (seg[:, 2:] - seg[:, :2]) / np.hypot(*(seg[:, 2:] - seg[:, :2]).T)[:, None]
    into = np.concatenate([d, -d])                                    # direction when entering at that point
    free, out = np.ones(n, bool), []
    for i in np.argsort(-np.hypot(*(seg[:, 2:] - seg[:, :2]).T)):
        if not free[i]:
            continue
        free[i], curve = False, [(seg[i, :2], seg[i, 2:])]
        for p, v in ((seg[i, 2:], d[i]), (seg[i, :2], -d[i])):
            while True:
                gap = ends - p
                dist = np.hypot(*gap.T)
                ok = np.tile(free, 2) & (dist < 14) & (into @ v > math.cos(math.radians(7))) \
                    & ((dist < 3) | (gap @ v > 0.9 * dist))
                if not ok.any():
                    break
                j = int(np.flatnonzero(ok)[dist[ok].argmin()])
                free[j % n] = False
                p, v = ends[(j + n) % (2 * n)], into[j]
                curve.append((ends[j], p))
        out.append(curve)
    return out


def edge_curves(rgb, ignore=(), bottom=1.0, centre_y=0.5):
    """
    Long smooth edges in a picture (cropped to 2:1), as [(points in half-widths from
    the centre, length in px)]. ignore: boxes, as fractions of the picture's width
    and height, whose edges do not count; bottom: edges below this share of the
    height do not either (the camera car's hood); centre_y: the lens's centre, as
    a share of the height (it is not at 0.5 if the top of the frame was cut off).
    """
    w, h = EDGE_W, EDGE_W // 2
    grey = cv2.GaussianBlur(cv2.cvtColor(cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY),
                            (0, 0), 1.0)
    seg = cv2.createLineSegmentDetector().detect(grey)[0]
    if seg is None:
        return []
    seg = seg.reshape(-1, 4).astype(float)
    x, y, m = seg[:, [0, 2]], seg[:, [1, 3]], 8                       # m: the picture's own border is an edge too
    keep = (np.hypot(x[:, 1] - x[:, 0], y[:, 1] - y[:, 0]) > 18) & (x.min(1) > m) & (x.max(1) < w - m) \
        & (y.min(1) > m) & (y.max(1) < min(h - m, bottom * h))
    for x1, y1, x2, y2 in ignore:
        keep &= ~((x.mean(1) > x1 * w) & (x.mean(1) < x2 * w) & (y.mean(1) > y1 * h) & (y.mean(1) < y2 * h))
    if not keep.any():
        return []
    slope = cv2.magnitude(cv2.Sobel(grey, cv2.CV_32F, 1, 0), cv2.Sobel(grey, cv2.CV_32F, 0, 1))
    out = []
    for curve in _chains(seg[keep]):
        p = np.concatenate([_edge_points(slope, a, b) for a, b in curve])
        if len(p) > 12 and np.ptp(p, 0).max() > MIN_CURVE:
            out.append(((p - [w / 2, centre_y * h]) / (w / 2), float(np.ptp(p, 0).max())))
    return out


def distance_from_straight(p, bend):
    """RMS distance (px in the picture) of a curve from a line that is straight once the bend is taken out."""
    d = np.maximum(1 + bend * (p ** 2).sum(1), 1 / FAR)[:, None]
    q = p / d
    q = q - q.mean(0)
    n = np.linalg.eigh(q.T @ q)[1][:, 0]
    slope = n / d - 2 * bend * p * (p @ n)[:, None] / d ** 2          # how fast that distance changes per picture px
    e = (q @ n) / np.maximum(np.hypot(*slope.T), 1e-6) * EDGE_W / 2
    return math.sqrt(np.mean(np.minimum(np.abs(e), 6.0) ** 2))


class BendEstimator:
    """add() a few frames spread over the video, then bend()."""
    GRID = np.arange(MIN_BEND, 0.2001, 0.02)
    NOISE_PX = 0.35         # how far a straight edge is off a line; real curves count little (log)
    MIN_CURVES = 15
    SURE = 0.9              # share of redraws of the edges that must find a bend, else 0

    def __init__(self):
        self.cost = []

    def add(self, rgb, ignore=(), bottom=1.0, centre_y=0.5):
        for p, length in edge_curves(rgb, ignore, bottom, centre_y):
            off = np.array([distance_from_straight(p, b) for b in self.GRID])
            self.cost.append(length * np.log1p((off / self.NOISE_PX) ** 2))

    def raw(self):
        """The best bend, and the share of redraws of the edges in which it is a real (barrel) one."""
        cost, rng = np.array(self.cost), np.random.default_rng(0)
        draws = [self.GRID[cost[rng.integers(0, len(cost), len(cost))].sum(0).argmin()] for _ in range(50)]
        return float(self.GRID[cost.sum(0).argmin()]), float(np.mean(np.array(draws) < -0.01))

    def bend(self):
        """The bend, or 0 if the edges do not clearly show one."""
        if len(self.cost) < self.MIN_CURVES:
            return 0.0
        best, share = self.raw()
        return best if best < 0 and share >= self.SURE else 0.0
