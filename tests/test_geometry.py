"""
Tests for monocular ground-plane ranging (models/geometry.py).

The headline regression test is test_closer_car_has_smaller_range: the old
pipeline computed Z = midas_inverse_depth * 60, so moving closer to a car made
its reported distance go UP.
"""
import math

import numpy as np
import pytest

from models.geometry import (
    MAX_RANGE_M, CameraModel, HorizonEstimator, compute_crop,
)
from models.prediction.tracker import IoUTracker
from models.prediction.trajectory import TrajectoryPredictor


def _project_car(cam: CameraModel, z: float, x: float = 0.0,
                 width_m: float = 1.8, height_m: float = 1.55):
    """Ideal pinhole box of a car at forward distance z, lateral offset x."""
    v_bottom = cam.row_for_range(z)
    w = cam.fx * width_m / z
    h = cam.fy * height_m / z
    u = cam.cx + cam.fx * x / z
    return [u - w / 2, v_bottom - h, u + w / 2, v_bottom]


@pytest.fixture
def cam():
    crop = compute_crop(1080, 1920)            # 16:9 dashcam
    return CameraModel.from_prior(crop, hfov_deg=90.0, height_m=1.35)


# ── Crop / intrinsics ────────────────────────────────────────────────────────

def test_crop_16x9_keeps_bottom():
    c = compute_crop(1080, 1920)
    assert (c.x0, c.crop_w) == (0, 1920)
    assert c.crop_h == 960 and c.y0 == 120           # top 120 rows dropped
    assert c.scale == pytest.approx(512 / 1920)


def test_crop_ultrawide_centres():
    c = compute_crop(1000, 3000)
    assert c.y0 == 0 and c.crop_w == 2000 and c.x0 == 500


def test_prior_intrinsics_16x9(cam):
    # 90 deg HFOV over the full width -> f = W/2 in source px; 256 px in model px
    assert cam.fx == pytest.approx(256.0)
    assert cam.cx == pytest.approx(256.0)
    # Source centre row 540 -> crop row 420 -> model row 112
    assert cam.horizon_v == pytest.approx(112.0)


# ── Range ────────────────────────────────────────────────────────────────────

def test_closer_car_has_smaller_range(cam):
    """Regression: moving closer must never increase the reported distance."""
    ranges = []
    for z_true in [40, 30, 20, 15, 10, 7, 5]:
        _, z, _, ok = cam.box_to_world(_project_car(cam, z_true))
        assert ok
        ranges.append(z)
    assert all(a > b for a, b in zip(ranges, ranges[1:]))


@pytest.mark.parametrize("z_true", [3.0, 8.0, 15.0, 30.0, 60.0])
def test_range_recovers_ground_truth(cam, z_true):
    _, z, _, _ = cam.box_to_world(_project_car(cam, z_true))
    assert z == pytest.approx(z_true, rel=1e-6)


def test_lateral_sign_and_value(cam):
    x_right, _, _, _ = cam.box_to_world(_project_car(cam, 20.0, x=3.5))
    x_left,  _, _, _ = cam.box_to_world(_project_car(cam, 20.0, x=-3.5))
    assert x_right == pytest.approx(3.5, rel=1e-6)
    assert x_left == pytest.approx(-3.5, rel=1e-6)


def test_box_above_horizon_is_invalid(cam):
    box = [200, 50, 260, cam.horizon_v - 5]
    _, z, _, ok = cam.box_to_world(box)
    assert not ok and z == MAX_RANGE_M


def test_range_sigma_grows_quadratically(cam):
    s10 = cam.range_sigma(10.0)
    s20 = cam.range_sigma(20.0)
    assert s20 == pytest.approx(4 * s10)


def test_range_matches_finite_difference(cam):
    """sigma_Z model is the derivative of the range function."""
    v = cam.row_for_range(25.0)
    dz = cam.range_from_row(v) - cam.range_from_row(v + 1.0)
    assert dz == pytest.approx(cam.range_sigma(25.0, sigma_v_px=1.0), rel=0.1)


# ── Horizon self-calibration ─────────────────────────────────────────────────

def test_horizon_estimator_recovers_true_horizon(cam):
    """Cars rendered with the TRUE horizon pull a wrong prior onto it."""
    rng = np.random.default_rng(0)
    true_v = cam.horizon_v
    est = HorizonEstimator(prior_v=true_v + 25, height_m=cam.height_m)
    for _ in range(60):
        z = rng.uniform(8, 40)
        box = _project_car(cam, z, x=rng.uniform(-4, 4),
                           height_m=rng.normal(1.55, 0.08))
        box[3] += rng.normal(0, 0.7)             # detector noise on the bottom edge
        est.update([{'class_name': 'car', 'box': box}])
    assert est.value == pytest.approx(true_v, abs=2.0)


def test_horizon_votes_ignore_visible_car_side(cam):
    """A side-on car has a much wider box but the same height: same vote."""
    rear = _project_car(cam, 15.0, x=-3.0, width_m=1.8)
    side = _project_car(cam, 15.0, x=-3.0, width_m=4.5)
    e1 = HorizonEstimator(prior_v=0.0, height_m=cam.height_m, min_votes=1)
    e2 = HorizonEstimator(prior_v=0.0, height_m=cam.height_m, min_votes=1)
    e1.update([{'class_name': 'car', 'box': rear}])
    e2.update([{'class_name': 'car', 'box': side}])
    assert e1.value == pytest.approx(e2.value)


def test_horizon_estimator_ignores_people_and_truncated_boxes(cam):
    est = HorizonEstimator(prior_v=100.0, height_m=cam.height_m)
    person = {'class_name': 'person', 'box': _project_car(cam, 10.0)}
    cut_off = {'class_name': 'car', 'box': [100, 150, 300, 255]}   # touches bottom edge
    est.update([person, cut_off])
    assert est.value == pytest.approx(100.0)


# ── Units in tracking and prediction ─────────────────────────────────────────

def test_tracker_velocity_is_metres_per_second():
    tr = IoUTracker()
    dt = 0.2                                   # 5 processed frames per second
    for i in range(30):
        # A car closing at 5 m/s: 1 m per processed frame
        tr.update([{'box': [100, 50, 200, 150], 'class_id': 2,
                    'world_x': 0.0, 'world_z': 60.0 - 1.0 * i}])
    tid = next(iter(tr.tracks))
    # The world-position EMA lags at track start (a known limitation; a Kalman
    # filter would fix it) but once settled the slope is exact.
    assert tr.get_velocity(tid, dt=dt) == pytest.approx(-5.0, rel=0.05)


def test_trajectory_uses_frame_interval():
    pred = TrajectoryPredictor(n_hypotheses=3, n_future_steps=4, dt=0.5)
    history = [(0.0, 30.0 - 1.0 * i) for i in range(6)]  # 1 m per frame
    # At 0.2 s per frame that is 5 m/s -> 2.5 m per 0.5 s prediction step
    traj = pred.predict(history, frame_dt=0.2)[0]
    assert traj[0][1] == pytest.approx(25.0 - 2.5)
    assert traj[-1][1] == pytest.approx(25.0 - 2.5 * 4)
