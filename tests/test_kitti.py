"""
Tests for the KITTI range-evaluation helpers (evaluation/kitti.py), using
synthetic objects projected through a KITTI-like camera. The key check:
with true calibration, box-bottom ranging recovers the nearest-corner range
exactly, which pins down every coordinate convention end to end.
"""
import math

import numpy as np
import pytest

from evaluation.kitti import (KittiObject, bottom_corners, camera_from_calib, hfov_deg,
                              inside_crop, is_moderate, nearest_range, parse_calib_file,
                              parse_label_file, range_error_summary, to_model_box)
from models.geometry import compute_crop

# KITTI left colour camera, translation removed so projection is exact
F, CX, CY, W, H = 721.5377, 609.5593, 172.854, 1242, 375
P2 = np.array([[F, 0, CX, 0], [0, F, CY, 0], [0, 0, 1, 0]], dtype=np.float64)


def _object(x, z, ry, dims=(1.5, 1.6, 3.9), y=1.65, kind='Car'):
    """Synthetic object with its 2D box from projecting all 8 corners."""
    obj = KittiObject(kind, 0.0, 0, 0.0, (0, 0, 0, 0), dims, (x, y, z), ry)
    b = bottom_corners(obj)
    top = b.copy()
    top[:, 1] -= dims[0]
    pts = np.vstack([b, top])
    uvw = (P2 @ np.hstack([pts, np.ones((8, 1))]).T).T
    u, v = uvw[:, 0] / uvw[:, 2], uvw[:, 1] / uvw[:, 2]
    obj.box = (u.min(), v.min(), u.max(), v.max())
    return obj


def test_parse_label_and_calib(tmp_path):
    (tmp_path / 'l.txt').write_text(
        "Car 0.00 0 -1.58 587.01 173.33 614.12 200.12 1.65 1.67 3.64 -0.65 1.71 46.70 -1.59\n"
        "DontCare -1 -1 -10 503.89 169.71 590.61 190.13 -1 -1 -1 -1000 -1000 -1000 -10\n")
    objs = parse_label_file(tmp_path / 'l.txt')
    assert [o.type for o in objs] == ['Car', 'DontCare']
    car = objs[0]
    assert car.box == (587.01, 173.33, 614.12, 200.12)
    assert car.dims == (1.65, 1.67, 3.64) and car.location == (-0.65, 1.71, 46.70)
    assert car.rotation_y == -1.59 and car.occluded == 0
    (tmp_path / 'c.txt').write_text(
        "P0: 1 0 0 0 0 1 0 0 0 0 1 0\n"
        "P2: 7.215377e+02 0 6.095593e+02 4.485728e+01 0 7.215377e+02 1.728540e+02 2.163791e-01 0 0 1 2.745884e-03\n")
    P = parse_calib_file(tmp_path / 'c.txt')
    assert P.shape == (3, 4) and P[0, 0] == pytest.approx(721.5377) and P[1, 2] == pytest.approx(172.854)


def test_nearest_range_is_rear_of_car_driving_away():
    # ry = -pi/2: the car's length runs along +z (driving away from us)
    car = KittiObject('Car', 0, 0, 0, (0, 0, 0, 0), (1.5, 1.6, 4.0), (0.0, 1.65, 20.0), -math.pi / 2)
    assert nearest_range(car) == pytest.approx(18.0)        # centre 20 m, half-length 2 m
    side_on = KittiObject('Car', 0, 0, 0, (0, 0, 0, 0), (1.5, 1.6, 4.0), (0.0, 1.65, 20.0), 0.0)
    assert nearest_range(side_on) == pytest.approx(19.2)    # half-width 0.8 m


@pytest.mark.parametrize("x, z, ry", [(0.0, 8.0, -math.pi / 2), (-3.0, 25.0, -1.3),
                                      (2.5, 47.0, 0.4), (1.0, 70.0, math.pi)])
def test_oracle_camera_recovers_nearest_range_exactly(x, z, ry):
    obj = _object(x, z, ry)
    crop = compute_crop(H, W)                 # the pipeline's 2:1 centre crop
    cam = camera_from_calib(P2, crop, height_m=1.65)
    assert inside_crop(obj.box, crop)
    _, z_pred, _, valid = cam.box_to_world(to_model_box(obj.box, crop))
    assert valid
    assert z_pred == pytest.approx(nearest_range(obj), rel=1e-6)


def test_camera_from_calib_and_fov():
    crop = compute_crop(H, W)
    cam = camera_from_calib(P2, crop)
    assert crop.crop_w == 750 and crop.x0 == 246
    assert cam.fx == pytest.approx(F * 512 / 750)
    assert cam.cx == pytest.approx((CX - 246) * 512 / 750)
    assert cam.horizon_v == pytest.approx(cam.cy)
    assert hfov_deg(P2, W) == pytest.approx(81.4, abs=0.1)


def test_inside_crop_and_moderate_filter():
    crop = compute_crop(H, W)
    assert inside_crop((300, 100, 400, 200), crop)
    assert not inside_crop((100, 100, 300, 200), crop)       # mostly left of x0 = 246
    ok = KittiObject('Car', 0.1, 1, 0, (0, 0, 10, 30), (1, 1, 1), (0, 0, 10), 0)
    small = KittiObject('Car', 0.1, 1, 0, (0, 0, 10, 20), (1, 1, 1), (0, 0, 10), 0)
    occluded = KittiObject('Car', 0.1, 2, 0, (0, 0, 10, 30), (1, 1, 1), (0, 0, 10), 0)
    assert is_moderate(ok) and not is_moderate(small) and not is_moderate(occluded)


def test_range_error_summary_bins_bias_and_coverage():
    gt = np.array([5.0, 15.0, 30.0, 60.0])
    pred = gt * 0.9                                           # reads 10% short
    sigma = np.array([1.0, 1.0, 1.0, 10.0])
    s = range_error_summary(gt, pred, sigma, valid=[True, True, True, False])
    assert s['all']['n'] == 4 and s['all']['invalid'] == pytest.approx(0.25)
    assert s['all']['bias_rel'] == pytest.approx(-0.1)
    assert s['0-10 m']['n'] == 1 and s['0-10 m']['within_1s'] == 1.0
    assert s['20-40 m']['within_1s'] == 0.0 and s['20-40 m']['within_2s'] == 0.0   # 3 m off
    assert s['40+ m']['invalid'] == 1.0 and 'abs_rel' not in s['40+ m']
