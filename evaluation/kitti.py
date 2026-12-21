"""
KITTI object-benchmark helpers for evaluating monocular range.

KITTI labels give each object's 3D box in the rectified camera frame (x right,
y down, z forward, metres), with `location` at the centre of the box BOTTOM.
The pipeline ranges an object from the bottom edge of its 2D box, which is
the image of its nearest ground-contact point. So the ground truth used here
is the forward distance to the nearest bottom corner of the 3D box (the rear
bumper of a car ahead), not the box centre, which is ~l/2 farther.

Layout expected under the root (the "left color images", "training labels"
and "calibration" downloads of the object benchmark):
    training/image_2/000000.png
    training/label_2/000000.txt
    training/calib/000000.txt
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass

import numpy as np

from models.geometry import CameraModel, CropGeometry

KITTI_CAMERA_HEIGHT_M = 1.65   # left colour camera above the road (KITTI setup)

# KITTI type -> pipeline class name. Van is a car for our purposes.
KITTI_TO_PIPELINE = {'Car': 'car', 'Van': 'car', 'Truck': 'truck', 'Tram': 'train',
                     'Pedestrian': 'person', 'Person_sitting': 'person', 'Cyclist': 'rider'}
VEHICLE_TYPES = ('Car', 'Van', 'Truck')

# KITTI "moderate" difficulty: min box height (px), max occlusion level, max truncation
MODERATE = dict(min_height_px=25.0, max_occluded=1, max_truncated=0.30)

RANGE_BINS = ((0.0, 10.0), (10.0, 20.0), (20.0, 40.0), (40.0, math.inf))


@dataclass
class KittiObject:
    type: str
    truncated: float
    occluded: int
    alpha: float
    box: tuple            # (x1, y1, x2, y2) in source pixels
    dims: tuple           # (h, w, l) metres
    location: tuple       # (x, y, z) of the box-bottom centre, camera frame
    rotation_y: float

    @property
    def height_px(self) -> float:
        return self.box[3] - self.box[1]


def parse_label_file(path) -> list[KittiObject]:
    objs = []
    with open(path) as fh:
        for line in fh:
            p = line.split()
            if len(p) < 15:
                continue
            objs.append(KittiObject(
                type=p[0], truncated=float(p[1]), occluded=int(float(p[2])), alpha=float(p[3]),
                box=tuple(float(v) for v in p[4:8]), dims=tuple(float(v) for v in p[8:11]),
                location=tuple(float(v) for v in p[11:14]), rotation_y=float(p[14])))
    return objs


def parse_calib_file(path) -> np.ndarray:
    """Return P2, the 3x4 projection matrix of the left colour camera."""
    with open(path) as fh:
        for line in fh:
            if line.startswith('P2:'):
                return np.array([float(v) for v in line.split()[1:13]]).reshape(3, 4)
    raise ValueError(f"no P2 in {path}")


def bottom_corners(obj: KittiObject) -> np.ndarray:
    """The 4 bottom corners of the 3D box, [4, 3] in the camera frame."""
    h, w, l = obj.dims
    x = np.array([l / 2, l / 2, -l / 2, -l / 2])
    z = np.array([w / 2, -w / 2, -w / 2, w / 2])
    c, s = math.cos(obj.rotation_y), math.sin(obj.rotation_y)
    xr, zr = c * x + s * z, -s * x + c * z
    loc = np.asarray(obj.location, dtype=np.float64)
    return np.stack([xr + loc[0], np.full(4, loc[1]), zr + loc[2]], axis=1)


def nearest_range(obj: KittiObject) -> float:
    """Forward distance (m) to the nearest bottom corner: what box-bottom ranging measures."""
    return float(bottom_corners(obj)[:, 2].min())


def is_moderate(obj: KittiObject, min_height_px=MODERATE['min_height_px'],
                max_occluded=MODERATE['max_occluded'], max_truncated=MODERATE['max_truncated']) -> bool:
    return (obj.height_px >= min_height_px and obj.occluded <= max_occluded
            and obj.truncated <= max_truncated)


def to_model_box(box, crop: CropGeometry):
    """Source-pixel box -> model-frame box (the pipeline's 2:1 crop and resize)."""
    s = crop.scale
    return [(box[0] - crop.x0) * s, (box[1] - crop.y0) * s,
            (box[2] - crop.x0) * s, (box[3] - crop.y0) * s]


def inside_crop(box, crop: CropGeometry, min_frac=0.9) -> bool:
    """At least min_frac of the box's width lies inside the crop."""
    x1, x2 = box[0], box[2]
    lo, hi = crop.x0, crop.x0 + crop.crop_w
    w = max(x2 - x1, 1e-6)
    return (min(x2, hi) - max(x1, lo)) / w >= min_frac


def camera_from_calib(P2: np.ndarray, crop: CropGeometry,
                      height_m: float = KITTI_CAMERA_HEIGHT_M) -> CameraModel:
    """True intrinsics in the model frame; horizon through the principal point (level camera)."""
    s = crop.scale
    cy = (P2[1, 2] - crop.y0) * s
    return CameraModel(fx=P2[0, 0] * s, fy=P2[1, 1] * s, cx=(P2[0, 2] - crop.x0) * s,
                       cy=cy, horizon_v=cy, height_m=height_m,
                       img_h=int(round(crop.crop_h * s)), img_w=int(round(crop.crop_w * s)))


def hfov_deg(P2: np.ndarray, width_px: int) -> float:
    return math.degrees(2 * math.atan(width_px / 2 / P2[0, 0]))


def range_error_summary(gt, pred, sigma, valid=None, bins=RANGE_BINS) -> dict:
    """
    Error of predicted range against ground truth, overall and per GT-range bin.

    abs_err_m   : median |pred - gt| (m)
    abs_rel     : median |pred - gt| / gt
    bias_rel    : median (pred - gt) / gt; negative = reads short (closer)
    within_1s/2s: share with |pred - gt| <= 1 / 2 sigma, the uncertainty the
                  pipeline reports. A calibrated Gaussian gives 68% / 95%.
    invalid     : share with no valid range (box bottom at/above the horizon)
    """
    gt = np.asarray(gt, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.float64)
    sigma = np.asarray(sigma, dtype=np.float64)
    valid = np.ones_like(gt, dtype=bool) if valid is None else np.asarray(valid, dtype=bool)

    def stats(m):
        n = int(m.sum())
        if n == 0:
            return {'n': 0}
        mv = m & valid
        out = {'n': n, 'invalid': float(1 - mv.sum() / n)}
        if mv.sum() == 0:
            return out
        e = pred[mv] - gt[mv]
        out.update(abs_err_m=float(np.median(np.abs(e))),
                   abs_rel=float(np.median(np.abs(e) / gt[mv])),
                   bias_rel=float(np.median(e / gt[mv])),
                   within_1s=float(np.mean(np.abs(e) <= sigma[mv])),
                   within_2s=float(np.mean(np.abs(e) <= 2 * sigma[mv])))
        return out

    res = {'all': stats(np.ones_like(gt, dtype=bool))}
    for lo, hi in bins:
        res[f"{lo:g}-{hi:g} m" if math.isfinite(hi) else f"{lo:g}+ m"] = stats((gt >= lo) & (gt < hi))
    return res


def list_frames(root, split='training'):
    img_dir = os.path.join(root, split, 'image_2')
    return sorted(f[:-4] for f in os.listdir(img_dir) if f.endswith('.png'))
