"""Sanity checks for evaluation/metrics.py against hand-computed values."""
import numpy as np
import pytest

from evaluation.metrics import (
    ConfusionMatrix, DetectionEvaluator, box_iou, recall_by_size,
)


def test_miou_perfect_and_ignore():
    gt = np.array([[0, 1], [255, 2]])
    cm = ConfusionMatrix(num_classes=3)
    cm.update(gt.copy(), gt)
    assert cm.miou() == pytest.approx(1.0)
    assert cm.mat.sum() == 3                   # ignore pixel not counted


def test_miou_hand_computed():
    # class 0: tp=1, fp=1, fn=0 -> 0.5 ; class 1: tp=1, fp=0, fn=1 -> 0.5
    gt = np.array([0, 1, 1])
    pred = np.array([0, 1, 0])
    cm = ConfusionMatrix(num_classes=2)
    cm.update(pred, gt)
    assert cm.iou() == pytest.approx([0.5, 0.5])
    assert cm.miou() == pytest.approx(0.5)


def test_miou_skips_absent_classes():
    cm = ConfusionMatrix(num_classes=4)
    cm.update(np.array([0, 1]), np.array([0, 1]))
    assert np.isnan(cm.iou()[2]) and cm.miou() == pytest.approx(1.0)


def test_box_iou():
    a = np.array([[0, 0, 10, 10]])
    b = np.array([[5, 0, 15, 10], [20, 20, 30, 30]])
    assert box_iou(a, b)[0] == pytest.approx([50 / 150, 0.0])


def test_ap_perfect_detection_is_one():
    ev = DetectionEvaluator(['car', 'person'])
    gt = np.array([[0, 0, 10, 10], [20, 20, 40, 40]])
    ev.add_image(gt, [0, 1], gt, [0, 1], [0.9, 0.8])
    s = ev.summary()
    assert s['AP'] == pytest.approx(1.0) and s['AP50'] == pytest.approx(1.0)


def test_ap_wrong_class_is_zero():
    ev = DetectionEvaluator(['car', 'person'])
    gt = np.array([[0, 0, 10, 10]])
    ev.add_image(gt, [0], gt, [1], [0.9])
    assert ev.summary()['per_class']['car']['AP50'] == pytest.approx(0.0)


def test_ap_half_recall():
    # Two GT cars, one found: precision 1 up to recall 0.5 -> AP ~ 51/101
    ev = DetectionEvaluator(['car'])
    gt = np.array([[0, 0, 10, 10], [50, 50, 60, 60]])
    ev.add_image(gt, [0, 0], gt[:1], [0], [0.9])
    assert ev.summary()['AP50'] == pytest.approx(51 / 101)


def test_ap_high_scoring_false_positive_hurts():
    ev = DetectionEvaluator(['car'])
    gt = np.array([[0, 0, 10, 10]])
    preds = np.array([[100, 100, 110, 110], [0, 0, 10, 10]])
    ev.add_image(gt, [0], preds, [0, 0], [0.95, 0.5])
    # FP ranked first: precision 0.5 at recall 1.0
    assert ev.summary()['AP50'] == pytest.approx(0.5)


def test_duplicate_detection_counts_as_fp():
    ev = DetectionEvaluator(['car'])
    gt = np.array([[0, 0, 10, 10]])
    preds = np.array([[0, 0, 10, 10], [0, 0, 10, 10]])
    ev.add_image(gt, [0], preds, [0, 0], [0.9, 0.8])
    assert ev.summary()['AP50'] == pytest.approx(1.0)   # FP comes after full recall


def test_recall_by_size_buckets():
    gt = np.array([[0, 0, 10, 10], [0, 0, 10, 100]], dtype=float)  # heights 10, 100
    preds = np.array([[0, 0, 10, 100]], dtype=float)
    out = recall_by_size([(gt, np.array([0, 0]), preds, np.array([0]), np.array([0.9]))],
                         score_threshold=0.5)
    assert out['h<16px']['recall'] == 0.0
    assert out['h>=48px']['recall'] == 1.0
