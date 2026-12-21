"""
Tests for the engine's text summary and in-path rule (inference/engine.py).
These import the engine module but load no model weights.
"""
import pytest

from inference.engine import _compute_risk, _get_scene_summary, _in_path
from models.geometry import box_edge_sigma_px
from visualization.colors import RISK_HIGH_THRESH, RISK_LOW_THRESH


def _car(x, z, ttc=None, valid=True):
    return {'class_name': 'car', 'world_x': x, 'world_z': z, 'range_valid': valid, 'ttc_s': ttc}


def test_in_path_needs_ego_lane_and_valid_range():
    assert _in_path(_car(0.5, 20))
    assert not _in_path(_car(3.0, 20))           # next lane / parked at the kerb
    assert not _in_path(_car(0.0, 20, valid=False))


def test_parked_car_is_not_called_danger():
    """Regression: a kerbside car at 6 m read '[DANGER]' next to 'LOW RISK'."""
    dets = [_car(3.2, 6.0)]
    text = _get_scene_summary(dets, None, _compute_risk(None, dets))
    assert 'DANGER' not in text
    assert 'nothing in the ego lane' in text


def test_summary_reports_lead_vehicle_and_ttc():
    dets = [_car(3.2, 6.0), _car(0.4, 18.0, ttc=3.6), _car(-0.2, 40.0)]
    text = _get_scene_summary(dets, None, 10.0)
    assert 'car ahead at 18 m, TTC 3.6 s' in text


@pytest.mark.parametrize('score, word', [
    (RISK_LOW_THRESH - 1, 'LOW RISK'), (RISK_LOW_THRESH, 'CAUTION'),
    (RISK_HIGH_THRESH - 1, 'CAUTION'), (RISK_HIGH_THRESH, 'HIGH RISK'),
])
def test_risk_word_uses_badge_thresholds(score, word):
    assert _get_scene_summary([], None, score).endswith(word)


def test_box_edge_error_grows_with_box_height():
    small, big = box_edge_sigma_px([0, 0, 20, 8]), box_edge_sigma_px([0, 0, 120, 80])
    assert 0.5 <= small < 0.8
    assert big > 4 * small
