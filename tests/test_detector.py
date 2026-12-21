"""
Tests for models/detector.py that need no model weights: class mapping,
thresholding, clipping, the ego-vehicle (hood) filter, and the MPS
position-embedding shim.
"""
import importlib

import numpy as np
import pytest
import torch

from data.class_info import DET_CLASS_NAMES
from models.detector import (
    COCO_TO_PIPELINE, _patch_mps_position_embeddings, is_ego_vehicle, label_map_from_config,
    to_pipeline_detections,
)

PERSON, CAR, TRUCK = (DET_CLASS_NAMES.index(n) for n in ('person', 'car', 'truck'))
# COCO ids as in the HF configs: 0 person, 2 car, 7 truck, 15 cat
LABEL_MAP = {0: PERSON, 2: CAR, 7: TRUCK}


def test_coco_mapping_covers_pipeline_classes_except_rider():
    mapped = set(COCO_TO_PIPELINE.values())
    assert mapped == set(DET_CLASS_NAMES) - {'rider'}


# id2label of ustc-community/dfine-medium-obj2coco, first nine classes
DFINE_ID2LABEL = {0: 'person', 1: 'bicycle', 2: 'car', 3: 'motorbike', 4: 'aeroplane',
                  5: 'bus', 6: 'train', 7: 'truck', 8: 'boat'}


def test_dfine_checkpoint_labels_map_every_pipeline_class():
    """The checkpoint says 'motorbike': motorcycles were silently dropped."""
    m = label_map_from_config(DFINE_ID2LABEL)
    assert DET_CLASS_NAMES[m[3]] == 'motorcycle'
    assert {DET_CLASS_NAMES[i] for i in m.values()} == set(DET_CLASS_NAMES) - {'rider'}


def test_unmapped_pipeline_class_fails_loudly():
    id2label = {k: v for k, v in DFINE_ID2LABEL.items() if v != 'motorbike'}
    with pytest.raises(ValueError, match='motorcycle'):
        label_map_from_config(id2label)


def test_mapping_threshold_and_order():
    boxes = [[10, 10, 50, 50], [60, 60, 90, 90], [0, 0, 20, 20], [5, 5, 15, 15]]
    scores = [0.6, 0.9, 0.95, 0.3]
    labels = [2, 0, 15, 7]          # car, person, cat (unmapped), truck (below thr)
    dets = to_pipeline_detections(boxes, scores, labels, LABEL_MAP, 256, 512,
                                  score_threshold=0.5)
    assert [d['class_name'] for d in dets] == ['person', 'car']   # sorted by score
    assert dets[0]['class_id'] == PERSON and dets[1]['class_id'] == CAR
    assert dets[0]['confidence'] == pytest.approx(0.9)


def test_boxes_are_clipped_and_stay_float():
    dets = to_pipeline_detections([[-5.5, 10.25, 600, 300]], [0.9], [2], LABEL_MAP, 256, 512)
    assert dets[0]['box'] == [0.0, 10.25, 512.0, 256.0]
    assert all(isinstance(v, float) for v in dets[0]['box'])


def test_degenerate_boxes_dropped_and_max_detections():
    boxes = [[10, 10, 10.5, 40]] + [[i, i, i + 20, i + 20] for i in range(10)]
    dets = to_pipeline_detections(boxes, [0.99] + [0.8] * 10, [2] * 11, LABEL_MAP,
                                  256, 512, max_detections=3)
    assert len(dets) == 3
    assert all(d['box'][2] - d['box'][0] >= 1 for d in dets)


def test_same_object_with_two_labels_is_kept_once():
    """One DETR query returned as car (0.8) and truck (0.6) with the same box."""
    box = [100, 100, 160, 140]
    dets = to_pipeline_detections([box, box, [300, 100, 340, 140]], [0.6, 0.8, 0.7],
                                  [7, 2, 7], LABEL_MAP, 256, 512)
    assert [(d['class_name'], d['confidence']) for d in dets] == [('car', 0.8), ('truck', 0.7)]


def test_overlapping_person_and_car_are_both_kept():
    """Different groups never suppress each other (a person beside a car)."""
    dets = to_pipeline_detections([[100, 100, 160, 140], [102, 100, 160, 140]], [0.9, 0.8],
                                  [2, 0], LABEL_MAP, 256, 512)
    assert len(dets) == 2


@pytest.mark.parametrize("box", [
    [0.5, 177.2, 511.6, 253.5],      # vid3 hood as D-FINE returned it (2.5 px short of the edge)
    [0.2, 126.3, 511.6, 254.9],      # vid2 hood
])
def test_real_hood_boxes_are_ego(box):
    assert is_ego_vehicle(box, 256, 512)


@pytest.mark.parametrize("box", [
    [166, 150, 346, 250],            # car dead ahead, close (35% of width): keep
    [0, 100, 512, 200],              # wide bus across the road, not at the bottom: keep
    [0, 150, 320, 256],              # wide but off-centre (e.g. a car cutting in): keep
    [150, 60, 362, 254],             # tall but only 41% wide: keep
])
def test_real_objects_are_not_ego(box):
    assert not is_ego_vehicle(box, 256, 512)


def test_mps_shim_matches_original_on_cpu():
    mod = importlib.import_module('transformers.models.d_fine.modeling_d_fine')
    orig = mod.build_2d_sinusoidal_position_embedding
    cpu = torch.device('cpu')         # newer transformers read device.type
    expected = orig(height=4, width=6, embed_dim=16, temperature=10000,
                    device=cpu, dtype=torch.float32)
    _patch_mps_position_embeddings()
    _patch_mps_position_embeddings()                     # idempotent
    patched = mod.build_2d_sinusoidal_position_embedding
    assert getattr(patched, '_cpu_shim', False)
    got = patched(height=4, width=6, embed_dim=16, temperature=10000,
                  device=cpu, dtype=torch.float32)
    assert got.dtype == torch.float32
    assert torch.allclose(got, expected)
