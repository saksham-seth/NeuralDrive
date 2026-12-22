"""
Multi-object tracking metrics from ids and overlaps: HOTA, MOTA and IDF1.

HOTA (Luiten et al., IJCV 2021) is the geometric mean of detection accuracy
(DetA: are the objects found?) and association accuracy (AssA: does each object
keep one id?), averaged over overlap thresholds from 0.05 to 0.95. MOTA counts
misses, false boxes and id switches at an overlap of 0.5, and IDF1 is the F1
score of the best one-to-one pairing of true and tracked ids.

The definitions follow TrackEval, the scorer behind the KITTI benchmark. They
are tested on cases worked out by hand and against a brute-force version
(tests/test_tracking_metrics.py).

A sequence is a list of frames (true ids, tracked ids, IoU matrix).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

ALPHAS = np.arange(0.05, 0.99, 0.05)
MATCH_IOU = 0.5
EPS = np.finfo(float).eps


def overlap(a, b, of_first=False):
    """IoU of every box in a with every box in b (x1, y1, x2, y2), or the share
    of each box in a that lies inside each box in b."""
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    lo, hi = np.maximum(a[:, None, :2], b[None, :, :2]), np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(hi - lo, 0, None), axis=2)
    area_a, area_b = (np.prod(np.clip(x[:, 2:] - x[:, :2], 0, None), axis=1) for x in (a, b))
    total = np.broadcast_to(area_a[:, None], inter.shape) if of_first else area_a[:, None] + area_b[None] - inter
    return np.divide(inter, total, out=np.zeros_like(inter), where=total > 0)


def best_pairs(score):
    """One-to-one pairs with the highest total score, those that score 0 left out."""
    rows, cols = linear_sum_assignment(-score)
    keep = score[rows, cols] > EPS
    return rows[keep], cols[keep]


def _renumbered(frames):
    """Ids replaced by 0..n-1; returns (frames, number of true ids, of tracked ids)."""
    index = [{v: i for i, v in enumerate(sorted({v for f in frames for v in f[k]}))} for k in (0, 1)]
    out = [tuple(np.array([index[k][v] for v in f[k]], int) for k in (0, 1)) + (np.asarray(f[2], float),) for f in frames]
    return out, len(index[0]), len(index[1])


def _hota(frames, n_true, n_tracked):
    # How well each true id and each tracked id go together over the whole
    # sequence decides which boxes are paired where several overlap
    together, true_len, tracked_len = np.zeros((n_true, n_tracked)), np.zeros(n_true), np.zeros(n_tracked)
    for g, t, iou in frames:
        true_len[g] += 1
        tracked_len[t] += 1
        rest = iou.sum(0)[None, :] + iou.sum(1)[:, None] - iou
        together[np.ix_(g, t)] += np.divide(iou, rest, out=np.zeros_like(iou), where=rest > EPS)
    lengths = true_len[:, None] + tracked_len[None, :]
    alignment = together / np.maximum(lengths - together, EPS)

    pairs = np.zeros((len(ALPHAS), n_true, n_tracked))
    tp, loc = np.zeros(len(ALPHAS)), np.zeros(len(ALPHAS))
    for g, t, iou in frames:
        if not len(g) or not len(t):
            continue
        rows, cols = linear_sum_assignment(-alignment[np.ix_(g, t)] * iou)
        found = iou[rows, cols]
        for a, alpha in enumerate(ALPHAS):
            ok = found >= alpha - EPS
            tp[a] += ok.sum()
            loc[a] += found[ok].sum()
            pairs[a, g[rows[ok]], t[cols[ok]]] += 1
    share = lambda total: (pairs * pairs / np.maximum(total, 1)).sum(axis=(1, 2))
    return {'tp': tp, 'loc': loc, 'fn': true_len.sum() - tp, 'fp': tracked_len.sum() - tp,
            'ass': share(lengths - pairs), 'ass_recall': share(np.broadcast_to(true_len[:, None], lengths.shape)),
            'ass_precision': share(np.broadcast_to(tracked_len[None, :], lengths.shape))}


def _clear(frames, n_true):
    tp = switches = n_boxes = n_tracked = 0
    seen, matched, starts = np.zeros(n_true), np.zeros(n_true), np.zeros(n_true)
    last = np.full(n_true, -1)                 # the last tracked id each object had
    now = np.full(n_true, -1)                  # and the one it had in the frame before
    events = []
    for f, (g, t, iou) in enumerate(frames):
        seen[g] += 1
        n_boxes += len(g)
        n_tracked += len(t)
        if not len(g) or not len(t):
            continue
        # Keep the pairs of the frame before where they still overlap
        score = np.where(iou >= MATCH_IOU - EPS, iou + 1000.0 * (now[g][:, None] == t[None, :]), 0.0)
        rows, cols = best_pairs(score)
        ids, tracked = g[rows], t[cols]
        changed = (last[ids] >= 0) & (last[ids] != tracked)
        switches += int(changed.sum())
        events += [(f, int(i), int(last[i]), int(k)) for i, k in zip(ids[changed], tracked[changed])]
        before = now
        now = np.full(n_true, -1)
        now[ids] = last[ids] = tracked
        starts += (before < 0) & (now >= 0)
        matched[ids] += 1
        tp += len(ids)
    share = matched / np.maximum(seen, 1)
    return {'mota_tp': tp, 'misses': n_boxes - tp, 'false': n_tracked - tp, 'switches': switches,
            'breaks': int(np.maximum(starts - 1, 0).sum()), 'mostly_tracked': int((share > 0.8).sum()),
            'mostly_lost': int((share < 0.2).sum()), 'objects': n_true}, events


def _identity(frames, n_true, n_tracked):
    together = np.zeros((n_true, n_tracked))
    for g, t, iou in frames:
        rows, cols = np.nonzero(iou >= MATCH_IOU)
        together[g[rows], t[cols]] += 1
    rows, cols = linear_sum_assignment(-together)
    return {'id_tp': together[rows, cols].sum()}


def score_sequence(frames):
    """Counts for one sequence, to be added up by summarise(). 'switch_events' =
    [(frame, true id, tracked id before, tracked id after)]."""
    numbered, n_true, n_tracked = _renumbered(frames)
    clear, events = _clear(numbered, n_true)
    names = [sorted({v for f in frames for v in f[k]}) for k in (0, 1)]
    return {**_hota(numbered, n_true, n_tracked), **clear, **_identity(numbered, n_true, n_tracked),
            'true_boxes': sum(len(f[0]) for f in frames), 'tracked_boxes': sum(len(f[1]) for f in frames),
            'switch_events': [(f, names[0][i], names[1][a], names[1][b]) for f, i, a, b in events]}


def summarise(sequences):
    """The metrics over all sequences: counts are added up first, as KITTI does."""
    add = lambda key: sum(s[key] for s in sequences)
    tp = add('tp')
    found = np.maximum(tp, 1)
    det = tp / np.maximum(tp + add('fn') + add('fp'), 1)
    ass = add('ass') / found
    true, tracked = add('true_boxes'), add('tracked_boxes')
    return {'HOTA': float(np.sqrt(det * ass).mean()), 'DetA': float(det.mean()), 'AssA': float(ass.mean()),
            'AssRe': float((add('ass_recall') / found).mean()), 'AssPr': float((add('ass_precision') / found).mean()),
            'LocA': float((np.maximum(add('loc'), 1e-10) / np.maximum(tp, 1e-10)).mean()),
            'MOTA': float((add('mota_tp') - add('false') - add('switches')) / max(true, 1)),
            'IDF1': float(add('id_tp') / max((true + tracked) / 2, 1)),
            'recall': float(add('mota_tp') / max(true, 1)), 'precision': float(add('mota_tp') / max(tracked, 1)),
            **{k: int(add(k)) for k in ('switches', 'breaks', 'mostly_tracked', 'mostly_lost', 'objects', 'misses',
                                        'false', 'true_boxes', 'tracked_boxes')}}
