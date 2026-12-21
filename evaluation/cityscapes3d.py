"""
Cityscapes 3D (Gählert et al., CVPRW 2020): vehicle 3D boxes for the
Cityscapes images, used to measure range on a second camera, with the
pipeline's own detector.

Conventions (checked against the labels: projecting each 3D box with these
reproduces its labelled amodal 2D box at a median IoU of 0.975, bottom edges
within 0.5 px; reading the quaternion as (x, y, z, w) gives 0.78):
  - 3D boxes live in the ISO 8855 vehicle frame: x forward, y left, z up,
    origin on the ground.
  - 'center' is the box centre, 'dimensions' are (length, width, height),
    'rotation' is a (w, x, y, z) quaternion, box frame to vehicle frame.
  - sensor_T_ISO_8855 (3x4) maps vehicle-frame points into the camera frame,
    which keeps the ISO axes (x forward, y left, z up); a camera point
    projects to u = u0 - fx * y / x, v = v0 - fy * z / x.
"""

import json
import math
from dataclasses import dataclass

import numpy as np

from models.geometry import CameraModel, CropGeometry

VEHICLE_LABELS = ('car', 'truck', 'bus', 'train', 'caravan', 'trailer')
TWO_WHEELER_LABELS = ('bicycle', 'motorcycle')
# KITTI "moderate" carried over: box >= 25 px of a 375-px frame, i.e. 17 rows of
# the 256-row model frame; partly occluded at most; truncated <= 30%.
MODERATE = {'min_height_model_px': 17.0, 'max_occlusion': 0.5, 'max_truncation': 0.3}


@dataclass
class Box3D:
    label: str
    modal: tuple          # (x1, y1, x2, y2), visible extent, source pixels
    amodal: tuple         # (x1, y1, x2, y2), full extent
    occlusion: float      # fraction occluded
    truncation: float     # fraction outside the image
    center: np.ndarray    # vehicle frame, metres
    dims: tuple           # (length, width, height)
    rotation: tuple       # quaternion (w, x, y, z)


def _xywh_to_xyxy(b):
    x, y, w, h = b
    return (float(x), float(y), float(x + w), float(y + h))


def parse_gtbbox3d(path):
    """(sensor dict with T (3x4), fx, fy, u0, v0; image (W, H); list of Box3D)."""
    with open(path) as fh:
        d = json.load(fh)
    s = d['sensor']
    sensor = {'T': np.array(s['sensor_T_ISO_8855'], dtype=float), 'fx': float(s['fx']),
              'fy': float(s['fy']), 'u0': float(s['u0']), 'v0': float(s['v0'])}
    boxes = [Box3D(label=o['label'], modal=_xywh_to_xyxy(o['2d']['modal']),
                   amodal=_xywh_to_xyxy(o['2d']['amodal']), occlusion=float(o['occlusion']),
                   truncation=float(o['truncation']), center=np.array(o['3d']['center'], dtype=float),
                   dims=tuple(o['3d']['dimensions']), rotation=tuple(o['3d']['rotation']))
             for o in d['objects']]
    return sensor, (int(d['imgWidth']), int(d['imgHeight'])), boxes


def quat_to_matrix(q):
    w, x, y, z = q
    n = math.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def corners(box: Box3D, bottom_only=False) -> np.ndarray:
    """Box corners in the vehicle frame, (8, 3) or (4, 3) for the bottom face."""
    l, w, h = box.dims
    signs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1)
                      for sz in ((-1,) if bottom_only else (-1, 1))], dtype=float) / 2
    return box.center + (signs * [l, w, h]) @ quat_to_matrix(box.rotation).T


def camera_position(sensor) -> np.ndarray:
    """Camera centre in the vehicle frame."""
    R, t = sensor['T'][:, :3], sensor['T'][:, 3]
    return -R.T @ t


def to_camera(sensor, pts):
    return pts @ sensor['T'][:, :3].T + sensor['T'][:, 3]


def project(sensor, pts):
    pc = to_camera(sensor, pts)
    return (sensor['u0'] - sensor['fx'] * pc[:, 1] / pc[:, 0],
            sensor['v0'] - sensor['fy'] * pc[:, 2] / pc[:, 0])


def nearest_range(box: Box3D, sensor) -> float:
    """Level forward distance (m) from the camera to the box's nearest bottom
    corner, as for KITTI: what box-bottom ranging measures."""
    return float((corners(box, bottom_only=True)[:, 0] - camera_position(sensor)[0]).min())


def is_moderate(box: Box3D, crop: CropGeometry, crit=MODERATE) -> bool:
    h_model = (box.modal[3] - box.modal[1]) * crop.scale
    return (h_model >= crit['min_height_model_px'] and box.occlusion <= crit['max_occlusion']
            and box.truncation <= crit['max_truncation'])


def to_model_box(b, crop: CropGeometry):
    s = crop.scale
    return ((b[0] - crop.x0) * s, (b[1] - crop.y0) * s, (b[2] - crop.x0) * s, (b[3] - crop.y0) * s)


def camera_from_sensor(sensor, crop: CropGeometry) -> CameraModel:
    """True intrinsics, with the horizon and height of the ground plane z = 0
    of the vehicle frame (the calibrated set-up: Cityscapes gives extrinsics)."""
    s = crop.scale
    far = np.array([[1e5, 0.0, 0.0]]) + camera_position(sensor) * [1, 1, 0]
    _, v_far = project(sensor, far)
    cy = (sensor['v0'] - crop.y0) * s
    return CameraModel(fx=sensor['fx'] * s, fy=sensor['fy'] * s, cx=(sensor['u0'] - crop.x0) * s,
                       cy=cy, horizon_v=(float(v_far[0]) - crop.y0) * s,
                       height_m=float(camera_position(sensor)[2]),
                       img_h=int(round(crop.crop_h * s)), img_w=int(round(crop.crop_w * s)))


def hfov_deg(sensor, width_px) -> float:
    return math.degrees(2 * math.atan(width_px / 2 / sensor['fx']))
