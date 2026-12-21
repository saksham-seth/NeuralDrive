"""
Split conformal calibration of range intervals (Phase 3).

The range estimate carries two kinds of error:
  - frame-to-frame box noise (models/geometry.box_edge_sigma_px), which the
    tracker's Kalman filter averages out; and
  - error that persists for an object: the road surface under it is not where
    the flat-road model puts it (kerbs, local slope: a roughly constant
    relative error) and the horizon is off by some pixels (camera pitch,
    hills: a relative error that grows linearly with range).
On KITTI the second kind dominates. So the interval's relative half-width in
log space is

    w(Z) = q * sqrt(1 + (Z / z0)^2)

with Z the estimated range: a floor at short range, then growth with range.
`z0` is fitted so that the score |log(Z_hat / Z)| / sqrt(1 + (Z_hat / z0)^2)
has the same quantiles at every range, and `q` is the split conformal
quantile of that score (Vovk et al. 2005; Lei et al. 2018, locally weighted).
The interval is [Z_hat * exp(-w), Z_hat * exp(+w)]: symmetric in log range.

The finite-sample coverage guarantee needs calibration and test objects to be
exchangeable; a new camera on a new day is not, so coverage is measured on
held-out drives, days and a held-out dataset (scripts/calibrate_range_intervals.py).
With several cameras, calibrate_worst_group keeps each camera's guarantee.
"""

import math

import numpy as np

DEFAULT_BINS = ((0.0, 10.0), (10.0, 20.0), (20.0, 40.0), (40.0, math.inf))


def shape(z_hat, z0):
    """Relative interval shape sqrt(1 + (z/z0)^2): 1 at short range."""
    return np.sqrt(1.0 + (np.asarray(z_hat, dtype=float) / z0) ** 2)


def scores(z_hat, z_true, z0):
    """Nonconformity score: log-range error over the interval shape."""
    z_hat, z_true = np.asarray(z_hat, dtype=float), np.asarray(z_true, dtype=float)
    return np.abs(np.log(z_hat / z_true)) / shape(z_hat, z0)


def conformal_quantile(s, level):
    """The ceil((n+1) * level)-th smallest score: with exchangeable data, a
    new score falls at or below it with probability >= level."""
    s = np.sort(np.asarray(s, dtype=float))
    k = math.ceil((len(s) + 1) * level)
    if k > len(s):
        return math.inf
    return float(s[k - 1])


def fit_shape(z_hat, z_true, level=0.9, bins=DEFAULT_BINS, z0_grid=None, min_per_bin=30):
    """z0 that makes the score's `level` quantile most even across range bins
    (bins by estimated range, the only range known at run time)."""
    z_hat = np.asarray(z_hat, dtype=float)
    err = np.abs(np.log(z_hat / np.asarray(z_true, dtype=float)))
    grid = np.geomspace(3.0, 1000.0, 120) if z0_grid is None else np.asarray(z0_grid)
    masks = [(z_hat >= lo) & (z_hat < hi) for lo, hi in bins]
    masks = [m for m in masks if m.sum() >= min_per_bin]
    if len(masks) < 2:
        return float(grid[-1])
    best, best_spread = None, math.inf
    for z0 in grid:
        s = err / shape(z_hat, z0)
        spread = np.std(np.log([np.quantile(s[m], level) for m in masks]))
        if spread < best_spread:
            best, best_spread = float(z0), spread
    return best


def calibrate(z_hat, z_true, levels=(0.68, 0.9), bins=DEFAULT_BINS, z0=None):
    """Fit z0 (unless given) and one conformal quantile per level."""
    z0 = fit_shape(z_hat, z_true, level=max(levels), bins=bins) if z0 is None else z0
    s = scores(z_hat, z_true, z0)
    return {'z0_m': z0, 'q': {f'{lv:g}': conformal_quantile(s, lv) for lv in levels}, 'n': int(len(s))}


def calibrate_worst_group(groups, levels=(0.68, 0.9), bins=DEFAULT_BINS):
    """
    One interval model for several cameras, `groups` = {name: (z_hat, z_true)}.
    z0 is fitted on the pooled data; q is the conformal quantile of each group
    on its own, and the model takes the largest, so every group seen in
    calibration keeps its own coverage guarantee (a pooled quantile would let
    the easy camera carry the hard one). For a camera not seen, nothing is
    guaranteed: leave one group out to measure it.
    """
    z_all = np.concatenate([np.asarray(z, dtype=float) for z, _ in groups.values()])
    t_all = np.concatenate([np.asarray(t, dtype=float) for _, t in groups.values()])
    z0 = fit_shape(z_all, t_all, level=max(levels), bins=bins)
    per = {name: calibrate(z, t, levels=levels, bins=bins, z0=z0) for name, (z, t) in groups.items()}
    q = {f'{lv:g}': max(p['q'][f'{lv:g}'] for p in per.values()) for lv in levels}
    return {'z0_m': z0, 'q': q, 'n': int(len(z_all)),
            'q_by_group': {name: p['q'] for name, p in per.items()},
            'n_by_group': {name: p['n'] for name, p in per.items()}}


def interval(z_hat, z0, q):
    """(lo, hi) range interval for an estimated range."""
    w = q * shape(z_hat, z0)
    return z_hat * np.exp(-w), z_hat * np.exp(w)


def coverage(z_hat, z_true, z0, q, bins=DEFAULT_BINS):
    """Share of true ranges inside the interval, and the median relative
    width (hi - lo) / z_hat, overall and per bin of estimated range."""
    z_hat, z_true = np.asarray(z_hat, dtype=float), np.asarray(z_true, dtype=float)
    lo, hi = interval(z_hat, z0, q)
    inside = (z_true >= lo) & (z_true <= hi)
    width = (hi - lo) / z_hat

    def stats(m):
        if not m.any():
            return {'n': 0}
        return {'n': int(m.sum()), 'coverage': float(inside[m].mean()), 'rel_width': float(np.median(width[m]))}

    out = {'all': stats(np.ones_like(inside))}
    for lo_b, hi_b in bins:
        name = f"{lo_b:g}-{hi_b:g} m" if math.isfinite(hi_b) else f"{lo_b:g}+ m"
        out[name] = stats((z_hat >= lo_b) & (z_hat < hi_b))
    return out
