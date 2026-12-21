"""
Benchmark metrics, written to match the standard protocols so numbers are
comparable with published results.

Segmentation : Cityscapes-style mIoU from a confusion matrix accumulated over
               the WHOLE dataset (not averaged per batch), 19 classes,
               ignore label 255.
Detection    : COCO-style AP: greedy matching by score, IoU thresholds
               0.50:0.05:0.95, 101-point interpolated precision, mean over
               classes that have ground truth.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

IGNORE = 255


# ─────────────────────────────────────────────────────────────────────────────
# Segmentation
# ─────────────────────────────────────────────────────────────────────────────

class ConfusionMatrix:
    """Running confusion matrix; rows = ground truth, cols = prediction."""

    def __init__(self, num_classes: int = 19, ignore_index: int = IGNORE):
        self.n = num_classes
        self.ignore = ignore_index
        self.mat = np.zeros((num_classes, num_classes), dtype=np.int64)

    def update(self, pred: np.ndarray, gt: np.ndarray) -> None:
        pred = np.asarray(pred).reshape(-1).astype(np.int64)
        gt = np.asarray(gt).reshape(-1).astype(np.int64)
        valid = (gt != self.ignore) & (gt >= 0) & (gt < self.n)
        idx = self.n * gt[valid] + pred[valid]
        self.mat += np.bincount(idx, minlength=self.n * self.n).reshape(self.n, self.n)

    def iou(self) -> np.ndarray:
        """Per-class IoU; NaN for classes absent from both GT and prediction."""
        tp = np.diag(self.mat).astype(np.float64)
        denom = self.mat.sum(0) + self.mat.sum(1) - tp
        with np.errstate(invalid='ignore', divide='ignore'):
            return np.where(denom > 0, tp / denom, np.nan)

    def miou(self) -> float:
        return float(np.nanmean(self.iou()))

    def pixel_accuracy(self) -> float:
        return float(np.diag(self.mat).sum() / max(self.mat.sum(), 1))


# ─────────────────────────────────────────────────────────────────────────────
# Detection
# ─────────────────────────────────────────────────────────────────────────────

COCO_IOUS = np.round(np.arange(0.5, 0.951, 0.05), 2)
RECALL_POINTS = np.linspace(0.0, 1.0, 101)


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU between [N,4] and [M,4] boxes in (x1, y1, x2, y2)."""
    a = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-12)


def _interpolated_ap(tp: np.ndarray, n_gt: int) -> float:
    """101-point interpolated AP from a score-sorted TP/FP vector."""
    if n_gt == 0:
        return float('nan')
    if len(tp) == 0:
        return 0.0
    ctp = np.cumsum(tp)
    cfp = np.cumsum(1 - tp)
    recall = ctp / n_gt
    precision = ctp / np.maximum(ctp + cfp, 1e-12)
    # Precision envelope: make it monotonically non-increasing in recall
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    idx = np.searchsorted(recall, RECALL_POINTS, side='left')
    sampled = np.where(idx < len(precision), precision[np.minimum(idx, len(precision) - 1)], 0.0)
    return float(sampled.mean())


class DetectionEvaluator:
    """
    Accumulates per-image predictions and ground truth, then computes COCO AP.

    add_image(gt_boxes, gt_classes, pred_boxes, pred_classes, pred_scores)
    summary() -> {'AP', 'AP50', 'AP75', 'per_class_AP50', 'n_gt', ...}
    """

    def __init__(self, class_names, iou_thresholds=COCO_IOUS, max_dets: int = 100):
        self.class_names = list(class_names)
        self.ious = np.asarray(iou_thresholds, dtype=np.float64)
        self.max_dets = max_dets
        self._images = []   # list of (gt_boxes, gt_cls, pred_boxes, pred_cls, pred_scores)

    def add_image(self, gt_boxes, gt_classes, pred_boxes, pred_classes, pred_scores):
        pb = np.asarray(pred_boxes, dtype=np.float64).reshape(-1, 4)
        pc = np.asarray(pred_classes, dtype=np.int64).reshape(-1)
        ps = np.asarray(pred_scores, dtype=np.float64).reshape(-1)
        order = np.argsort(-ps, kind='stable')[: self.max_dets]
        self._images.append((
            np.asarray(gt_boxes, dtype=np.float64).reshape(-1, 4),
            np.asarray(gt_classes, dtype=np.int64).reshape(-1),
            pb[order], pc[order], ps[order],
        ))

    def _class_ap(self, c: int) -> tuple[np.ndarray, int]:
        """AP of class c at every IoU threshold; returns (ap[T], n_gt)."""
        scores, tps = [], [[] for _ in self.ious]
        n_gt = 0
        for gtb, gtc, pb, pc, ps in self._images:
            g = gtb[gtc == c]
            m = pc == c
            p, s = pb[m], ps[m]
            n_gt += len(g)
            if len(p) == 0:
                continue
            scores.append(s)
            iou = box_iou(p, g)
            for ti, thr in enumerate(self.ious):
                matched = np.zeros(len(g), dtype=bool)
                tp = np.zeros(len(p))
                for i in range(len(p)):          # p already sorted by score
                    if len(g) == 0:
                        break
                    cand = np.where(~matched & (iou[i] >= thr))[0]
                    if len(cand):
                        j = cand[np.argmax(iou[i, cand])]
                        matched[j] = True
                        tp[i] = 1
                tps[ti].append(tp)
        if not scores:
            return np.array([0.0 if n_gt else np.nan] * len(self.ious)), n_gt
        all_scores = np.concatenate(scores)
        order = np.argsort(-all_scores, kind='stable')
        ap = np.array([_interpolated_ap(np.concatenate(t)[order], n_gt) for t in tps])
        return ap, n_gt

    def summary(self) -> dict:
        per_class = {}
        aps = []
        for c, name in enumerate(self.class_names):
            ap, n_gt = self._class_ap(c)
            per_class[name] = {'n_gt': int(n_gt),
                               'AP': None if np.isnan(ap).all() else float(np.mean(ap)),
                               'AP50': None if np.isnan(ap[0]) else float(ap[0])}
            if n_gt > 0:
                aps.append(ap)
        aps = np.array(aps) if aps else np.full((1, len(self.ious)), np.nan)
        i50 = int(np.argmin(np.abs(self.ious - 0.5)))
        i75 = int(np.argmin(np.abs(self.ious - 0.75)))
        return {
            'AP':   float(np.nanmean(aps)),
            'AP50': float(np.nanmean(aps[:, i50])),
            'AP75': float(np.nanmean(aps[:, i75])),
            'per_class': per_class,
            'n_images': len(self._images),
        }


def recall_by_size(images, score_threshold: float, iou_threshold: float = 0.5,
                   bins=(0, 16, 48, float('inf'))) -> dict:
    """
    Class-aware recall at an operating score threshold, bucketed by GT box
    height in pixels. images: iterable of (gt_boxes, gt_cls, pred_boxes,
    pred_cls, pred_scores). Tells you WHICH objects the detector misses.
    """
    hits, totals = defaultdict(int), defaultdict(int)
    for gtb, gtc, pb, pc, ps in images:
        keep = ps >= score_threshold
        pb, pc = pb[keep], pc[keep]
        h = gtb[:, 3] - gtb[:, 1]
        for k, (lo, hi) in enumerate(zip(bins[:-1], bins[1:])):
            sel = (h >= lo) & (h < hi)
            for j in np.where(sel)[0]:
                totals[k] += 1
                same = pc == gtc[j]
                if same.any() and box_iou(gtb[j:j + 1], pb[same]).max() >= iou_threshold:
                    hits[k] += 1
    out = {}
    for k, (lo, hi) in enumerate(zip(bins[:-1], bins[1:])):
        label = f"h<{hi:g}px" if lo == 0 else (f"h>={lo:g}px" if hi == float('inf') else f"{lo:g}-{hi:g}px")
        out[label] = {'recall': hits[k] / totals[k] if totals[k] else None, 'n_gt': totals[k]}
    return out
