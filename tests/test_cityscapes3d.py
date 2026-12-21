"""Cityscapes 3D geometry (evaluation/cityscapes3d.py) and the KITTI drive mapping."""

import json
import math

import numpy as np
import pytest

from evaluation.cityscapes3d import (Box3D, camera_from_sensor, camera_position, corners, is_moderate,
                                     nearest_range, parse_gtbbox3d, project, quat_to_matrix, to_model_box)
from evaluation.kitti import load_drive_mapping
from models.geometry import compute_crop

W, H = 2048, 1024


def _sensor(pitch=0.038, height=1.22, cam_x=1.7):
    """Camera at (cam_x, 0, height) in the vehicle frame, pitched down by `pitch`."""
    c, s = math.cos(pitch), math.sin(pitch)
    R = np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])      # vehicle -> camera (nose down)
    t = -R @ np.array([cam_x, 0.0, height])
    return {'T': np.hstack([R, t[:, None]]), 'fx': 2262.52, 'fy': 2265.3, 'u0': 1096.98, 'v0': 513.14}


def _car(x, y=0.0, yaw=0.0, dims=(4.5, 1.8, 1.5)):
    q = (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))
    return Box3D('car', (0, 0, 0, 0), (0, 0, 0, 0), 0.0, 0.0,
                 np.array([x, y, dims[2] / 2]), dims, q)


def test_quaternion_identity_and_yaw():
    assert np.allclose(quat_to_matrix((1, 0, 0, 0)), np.eye(3))
    R = quat_to_matrix((math.cos(math.pi / 4), 0, 0, math.sin(math.pi / 4)))   # 90 deg about z
    assert np.allclose(R @ [1, 0, 0], [0, 1, 0])


def test_camera_position_inverts_the_extrinsics():
    assert np.allclose(camera_position(_sensor()), [1.7, 0.0, 1.22])


def test_nearest_range_is_the_rear_of_a_car_ahead():
    car = _car(x=21.7 + 2.25)                       # rear face 20 m ahead of the camera
    assert nearest_range(car, _sensor()) == pytest.approx(20.0)


@pytest.mark.parametrize('x,y,yaw', [(12.0, 0.0, 0.0), (30.0, -3.0, 0.4), (55.0, 4.0, -1.0)])
def test_calibrated_camera_recovers_range_from_the_projected_corner(x, y, yaw):
    """A box bottom exactly at the nearest corner, on level ground: the camera
    built from the extrinsics recovers the range (pitched camera, so small-angle
    error only)."""
    sensor, crop = _sensor(), compute_crop(H, W, 256, 512)
    car = _car(x, y, yaw)
    c = corners(car, bottom_only=True)
    u, v = project(sensor, corners(car))
    i = np.argmin(c[:, 0])
    _, v_c = project(sensor, c[i:i + 1])
    box = to_model_box((u.min(), v.min(), u.max(), float(v_c[0])), crop)
    z = camera_from_sensor(sensor, crop).box_to_world(box)[1]
    assert z == pytest.approx(nearest_range(car, sensor), rel=0.01)


def test_parse_and_moderate_filter(tmp_path):
    d = {'imgWidth': W, 'imgHeight': H,
         'sensor': {'sensor_T_ISO_8855': _sensor()['T'].tolist(), 'fx': 2262.52, 'fy': 2265.3,
                    'u0': 1096.98, 'v0': 513.14, 'baseline': 0.21},
         'objects': [{'2d': {'modal': [100, 400, 200, 100], 'amodal': [90, 400, 220, 102]},
                      '3d': {'center': [20, 1, 0.7], 'dimensions': [4.5, 1.8, 1.4],
                             'rotation': [1, 0, 0, 0], 'format': 'CRS_ISO8855'},
                      'occlusion': 0.2, 'truncation': 0.0, 'label': 'car', 'instanceId': 26000, 'score': 1.0}]}
    (tmp_path / 'a_gtBbox3d.json').write_text(json.dumps(d))
    sensor, size, boxes = parse_gtbbox3d(tmp_path / 'a_gtBbox3d.json')
    assert size == (W, H) and boxes[0].modal == (100.0, 400.0, 300.0, 500.0)
    crop = compute_crop(H, W, 256, 512)
    assert is_moderate(boxes[0], crop)                     # 100 px -> 25 model rows
    boxes[0].modal = (100.0, 400.0, 300.0, 450.0)          # 50 px -> 12.5 rows
    assert not is_moderate(boxes[0], crop)


def test_kitti_drive_mapping_reads_train_rand_as_frame_to_line(tmp_path):
    m = tmp_path / 'mapping'
    m.mkdir()
    (m / 'train_mapping.txt').write_text(
        "2011_09_26 2011_09_26_drive_0005_sync 0000000109\n"
        "2011_09_28 2011_09_28_drive_0001_sync 0000000020\n"
        "2011_10_03 2011_10_03_drive_0047_sync 0000000300\n")
    (m / 'train_rand.txt').write_text("3,1,2\n")
    d = load_drive_mapping(tmp_path)
    assert d['000000'] == ('2011_10_03', '2011_10_03_drive_0047_sync', 300)
    assert d['000001'][1] == '2011_09_26_drive_0005_sync' and d['000002'][2] == 20
