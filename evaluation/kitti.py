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


def fit_road_plane(Y, Z, n_pairs=200_000, min_dz=2.0, seed=0) -> tuple:
    """Road plane under labelled objects as height below the camera,
    Y = h0 + t * Z (camera frame: Y down, Z forward). Theil-Sen over random
    pairs, so cars on a kerb or a local slope don't drag it. Returns (h0, t);
    t > 0 means the road falls away from the camera's optical axis."""
    Y, Z = np.asarray(Y, dtype=float), np.asarray(Z, dtype=float)
    i, j = np.random.default_rng(seed).integers(0, len(Z), (2, n_pairs))
    k = np.abs(Z[i] - Z[j]) > min_dz
    t = float(np.median((Y[i[k]] - Y[j[k]]) / (Z[i[k]] - Z[j[k]])))
    return float(np.median(Y - t * Z)), t


def fit_side_slope(X, Y, Z, n_pairs=200_000, min_dx=2.0, rounds=3, seed=0) -> float:
    """How much the road under labelled objects drops per metre to the right,
    Y = h0 + t * Z + s * X, fitted in turn with fit_road_plane. In the image such
    a road has a horizon that falls by s rows per column."""
    X, Y, Z = (np.asarray(v, dtype=float) for v in (X, Y, Z))
    i, j = np.random.default_rng(seed).integers(0, len(X), (2, n_pairs))
    k = np.abs(X[i] - X[j]) > min_dx
    s = 0.0
    for _ in range(rounds):
        h0, t = fit_road_plane(Y - s * X, Z)
        left = Y - h0 - t * Z
        s = float(np.median((left[i[k]] - left[j[k]]) / (X[i[k]] - X[j[k]])))
    return s


def camera_from_road_plane(P2: np.ndarray, crop: CropGeometry, h0: float, t: float) -> CameraModel:
    """True intrinsics with a fitted road plane. A ground point at depth Z sits
    at row cy + f*t + f*h0/Z: the ground-plane model with horizon cy + f*t and
    camera height h0."""
    cam = camera_from_calib(P2, crop, height_m=h0)
    cam.horizon_v = cam.cy + cam.fy * t
    return cam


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
    """Frame ids, from the label files. The images (a 12 GB download) are
    only needed to run the detector; ground-truth-box range evaluation needs
    just the labels and calibration (20 MB)."""
    label_dir = os.path.join(root, split, 'label_2')
    return sorted(f[:-4] for f in os.listdir(label_dir) if f.endswith('.txt'))


def load_drive_mapping(devkit_dir) -> dict:
    """Training frame id -> (date, drive, raw frame index), from the object
    devkit's mapping/train_rand.txt and train_mapping.txt: frame i comes from
    line train_rand[i] - 1 of train_mapping. (Checked: read this way, every
    recording date has exactly one camera calibration; read the other way,
    every date gets all four.)"""
    mdir = os.path.join(devkit_dir, 'mapping')
    with open(os.path.join(mdir, 'train_rand.txt')) as fh:
        rand = [int(x) for x in fh.read().split(',') if x.strip()]
    with open(os.path.join(mdir, 'train_mapping.txt')) as fh:
        lines = fh.read().splitlines()
    if len(rand) != len(lines):
        raise ValueError(f"train_rand has {len(rand)} entries, train_mapping {len(lines)} lines")
    out = {}
    for i, r in enumerate(rand):
        date, drive, frame = lines[r - 1].split()
        out[f'{i:06d}'] = (date, drive, int(frame))
    return out


KITTI_DEFAULT_IMAGE_SIZE = (1242, 375)    # (W, H) of the most common KITTI drive


def calib_group_key(P2: np.ndarray) -> tuple:
    """Identifies a camera set-up: KITTI frames from one recording day share P2."""
    return tuple(np.round(np.asarray(P2, dtype=float).ravel(), 3))


def image_sizes_from_labels(root, frames, split='training', default=KITTI_DEFAULT_IMAGE_SIZE):
    """(W, H) of each frame's image, without opening the images.

    KITTI's rectified image size changes between recording days (1224-1242 x
    370-376 px), and every frame of a day shares that day's calibration. The
    2D label boxes (DontCare included) are clipped to the image, so the
    largest box edge in a calibration group gives that group's size to
    within a pixel. A group whose boxes never come near an edge falls back
    to `default`.

    Returns (sizes, groups): sizes[fid] = (W, H); groups lists each group's
    size, frame count and whether it was inferred.
    """
    groups = {}
    for fid in frames:
        P2 = parse_calib_file(os.path.join(root, split, 'calib', fid + '.txt'))
        g = groups.setdefault(calib_group_key(P2), {'frames': [], 'x2': 0.0, 'y2': 0.0, 'fx': float(P2[0, 0])})
        g['frames'].append(fid)
        for o in parse_label_file(os.path.join(root, split, 'label_2', fid + '.txt')):
            g['x2'] = max(g['x2'], o.box[2])
            g['y2'] = max(g['y2'], o.box[3])
    sizes, report = {}, []
    for g in groups.values():
        W, H = int(round(g['x2'])) + 1, int(round(g['y2'])) + 1
        inferred = W >= 0.97 * default[0] and H >= 0.97 * default[1]
        W, H = (W, H) if inferred else default
        sizes.update({fid: (W, H) for fid in g['frames']})
        report.append({'fx': round(g['fx'], 2), 'n_frames': len(g['frames']),
                       'size': [W, H], 'inferred': bool(inferred)})
    return sizes, report
