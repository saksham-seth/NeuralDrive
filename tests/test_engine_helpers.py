"""
Tests for the engine's text summary and depth view (inference/engine.py).
These import the engine module but load no model weights.
"""
import numpy as np
import pytest

from inference.engine import DriveEngine, _get_scene_summary
from inference.fcw import ForwardCollisionWarning
from models.geometry import box_edge_sigma_px


def _car(x, z, ttc=None, valid=True, tid=1, interval=None):
    return {'track_id': tid, 'class_name': 'car', 'world_x': x, 'world_z': z, 'range_valid': valid,
            'ttc_s': ttc, 'ttc_scale_s': ttc, 'range_interval_m': interval}


def _summary(dets):
    return _get_scene_summary(dets, None, ForwardCollisionWarning().update(dets, 0.0))


def test_parked_car_is_not_called_danger():
    """Regression: a kerbside car at 6 m read '[DANGER]' next to 'LOW RISK'."""
    text = _summary([_car(3.2, 6.0)])
    assert 'DANGER' not in text
    assert 'nothing in the ego lane' in text and text.endswith('Clear.')


def test_summary_reports_the_warning_object_and_level():
    dets = [_car(3.2, 6.0, tid=1), _car(0.4, 18.0, ttc=3.6, tid=2), _car(-0.2, 40.0, tid=3)]
    text = _summary(dets)
    assert 'car ahead at 18 m, TTC 3.6 s' in text and text.endswith('Caution.')


def test_summary_shows_the_interval_when_there_is_one():
    text = _summary([_car(0.0, 12.0, ttc=2.0, interval=(10.4, 13.9))])
    assert 'car ahead at 12 m (10-14), TTC 2.0 s' in text and text.endswith('Warning.')


def test_summary_says_when_the_range_is_only_a_bound():
    text = _summary([dict(_car(0.0, 3.8), range_is_bound=True)])
    assert 'car ahead at under 4 m' in text


def test_box_edge_error_grows_with_box_height():
    small, big = box_edge_sigma_px([0, 0, 20, 8]), box_edge_sigma_px([0, 0, 120, 80])
    assert 0.5 <= small < 0.8
    assert big > 4 * small


def _depth_engine():
    engine = DriveEngine.__new__(DriveEngine)
    engine._depth, engine._depth_scale, engine._depth_alpha, engine._depth_held = None, 400.0, 0.6, False
    return engine


def test_depth_view_does_not_flicker():
    """The network's scale jumps from frame to frame; the scene stays as it is."""
    engine = _depth_engine()
    scene = np.linspace(0, 400, 256 * 512, dtype=np.float32).reshape(256, 512)
    shown = [engine._steady_depth(scene * k, None).mean() for k in (1.0, 1.5, 0.8, 1.2, 1.0)]
    assert np.ptp(shown) < 0.03 and shown[0] == pytest.approx(0.5, abs=0.02)


def test_depth_view_waits_for_a_second_frame_before_it_jumps():
    engine = _depth_engine()
    scene = np.linspace(0, 400, 256 * 512, dtype=np.float32).reshape(256, 512)
    wrong = scene.copy()
    wrong[60:160] = 390.0
    first = engine._steady_depth(scene, None)
    once = engine._steady_depth(wrong, None)
    assert np.abs(once - first).max() < 0.1
    twice = engine._steady_depth(wrong, None)
    assert np.abs(twice - first).max() > 0.3
