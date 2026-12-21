"""
Monocular ground-plane geometry: metric range to road users from box bottoms.

Why not MiDaS?
    MiDaS predicts *affine-invariant inverse depth*: unknown scale AND shift,
    re-normalised per frame. It cannot be turned into metres by multiplying by
    a constant (the old code did `Z = inv_depth * 60`, which also inverted the
    ordering: the nearest car got the largest distance).

What we do instead (Stein, Mano & Shashua, IV 2003 -- the Mobileye FCW model):
    For a camera at height h above a flat road, a point on the road that images
    at row v (below the horizon row v_h) lies at forward distance

        Z = f_y * h / (v - v_h)

    The bottom edge of a vehicle's bounding box is where it touches the road,
    so v = y2 of the box. This is monotonic by construction: the closer a car,
    the lower its bottom edge sits in the image, the smaller Z.

    Error model: dZ/dv = -Z^2 / (f_y * h), so a sigma_v pixel error in the box
    bottom gives sigma_Z = Z^2 * sigma_v / (f_y * h). Range error grows
    quadratically with range -- the classic single-camera bound.

Horizon self-calibration (Hoiem, Efros & Hebert, CVPR 2006 style):
    For a car of real height H at range Z: h_px = f * H / Z and
    v_b - v_h = f * h / Z. Dividing, v_h = v_b - h_px * (h / H). The focal
    length cancels, so every detected car is a vote for the horizon row. We
    take a running robust median over many votes.

    We vote with box HEIGHT, not width: on real clips car boxes have a median
    w/h of ~1.65 (vs ~1.2 for a pure rear view) because the car's side is
    visible, which inflates width-based votes and biases the horizon upward.

All coordinates here are in the *model frame* (the 256x512 crop the networks
see), not the original video frame.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

MODEL_H = 256
MODEL_W = 512

# Typical real-world heights (m) per class, used only for horizon voting.
# Only cars: they dominate road scenes and their height varies least
# (sedans ~1.45, SUVs ~1.75). Trucks/buses vary too much to be useful votes.
OBJECT_HEIGHT_M = {
    'car': 1.55,
}

# Ranges outside this window are treated as unmeasurable.
MIN_RANGE_M = 1.0
MAX_RANGE_M = 120.0

# Detector box-edge error in model pixels (256x512): a floor plus a share of
# the box height, since localisation error grows with object size. Fitted so
# the tracker's range Kalman filter is self-consistent (mean NIS ~2, the
# ideal for a 2-D measurement) on vid1 and vid3: 2.06 under 20 m, 2.02
# beyond. vid2 is left out of the fit: its hood hides the bottom of close
# cars, so the box bottom is not the ground contact (NIS ~9 under 20 m), a
# known failure for the hood mask to fix. The errors are far from Gaussian:
# typical jitter is sub-pixel (median NIS ~0.4 vs 1.39), but in 10%+ of
# frames a box jumps (occlusion, truncation). Fitting the median instead
# puts 12-19% of updates past the 99.9% bound. So: calibrate the mean here,
# and let the range filter down-weight outliers (RangeKF.GATE). This is
# frame-to-frame noise, NOT range bias from the camera prior; the KITTI
# evaluation measures that.
BOX_EDGE_SIGMA_PX = 0.5
BOX_EDGE_SIGMA_FRAC = 0.04

# A detector boxes the VISIBLE extent of an object, and the bottom of that box
# is its lowest visible point (tyre contact, bumper underside), which lies
# behind its nearest corner: box-bottom range reads long by a fixed distance,
# about a car's rear overhang. Subtracting it gives the distance to the nearest
# point, which is what a collision warning needs. Values: median gap between
# the range from D-FINE's box and from the full (amodal) 3D-box outline, same
# camera, Cityscapes 3D train, objects under 40 m (scripts/fit_contact_offset.py,
# results/phase2/contact_offset_train.md). The gap is the same under 20 m and
# beyond, so it is a distance, not a scale. 'train' (17 objects) is pooled with
# 'bus'. Persons: no 3D labels to measure on, so 0. Not for boxes that are
# already projected 3D boxes (KITTI's 2D labels).
CONTACT_OFFSET_M = {
    'car': 0.69, 'truck': 1.04, 'bus': 1.56, 'train': 1.56,
    'motorcycle': 0.24, 'bicycle': 0.28,
}


def contact_offset_m(class_name) -> float:
    """Distance (m) the box-bottom range of a detected `class_name` reads long."""
    return CONTACT_OFFSET_M.get(class_name, 0.0)


def box_edge_sigma_px(box) -> float:
    """1-sigma error (px) of a detector box edge, for a box [x1, y1, x2, y2]."""
    return math.hypot(BOX_EDGE_SIGMA_PX, BOX_EDGE_SIGMA_FRAC * (box[3] - box[1]))


@dataclass
class CropGeometry:
    """How an original frame was cropped and resized into the model frame."""
    src_h: int
    src_w: int
    x0: int          # crop offset in source pixels
    y0: int
    crop_w: int      # crop size in source pixels
    crop_h: int
    scale: float     # model pixels per source pixel


def compute_crop(src_h: int, src_w: int,
                 out_h: int = MODEL_H, out_w: int = MODEL_W) -> CropGeometry:
    """
    Mirror of inference.engine._preprocess: crop to 2:1 (keeping the bottom of
    tall frames, centring wide ones), then resize to out_h x out_w.
    """
    target_ar = out_w / out_h
    ar = src_w / src_h
    x0, y0, cw, ch = 0, 0, src_w, src_h
    if ar > target_ar + 0.05:
        cw = int(src_h * target_ar)
        x0 = (src_w - cw) // 2
    elif ar < target_ar - 0.05:
        ch = int(src_w / target_ar)
        y0 = max(0, src_h - ch)
    return CropGeometry(src_h, src_w, x0, y0, cw, ch, scale=out_w / cw)


@dataclass
class CameraModel:
    """Pinhole camera in model-frame pixels plus mounting height."""
    fx: float
    fy: float
    cx: float
    cy: float
    horizon_v: float      # image row of the horizon (vanishing line of the road)
    height_m: float       # camera height above the road
    img_h: int = MODEL_H
    img_w: int = MODEL_W

    @classmethod
    def from_prior(cls, crop: CropGeometry, hfov_deg: float = 90.0,
                   height_m: float = 1.35) -> 'CameraModel':
        """
        Prior for an uncalibrated dashcam: given horizontal FoV of the source
        video, principal point at the source image centre, horizon through the
        principal point (camera roughly level).
        """
        f_src = (crop.src_w / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
        f = f_src * crop.scale
        cx = (crop.src_w / 2.0 - crop.x0) * crop.scale
        cy = (crop.src_h / 2.0 - crop.y0) * crop.scale
        out_h = int(round(crop.crop_h * crop.scale))
        out_w = int(round(crop.crop_w * crop.scale))
        return cls(fx=f, fy=f, cx=cx, cy=cy, horizon_v=cy, height_m=height_m,
                   img_h=out_h, img_w=out_w)

    # ------------------------------------------------------------------
    def range_from_row(self, v_bottom: float) -> float:
        """Forward distance (m) of a road-contact point at image row v_bottom."""
        dv = float(v_bottom) - self.horizon_v
        if dv <= 0:
            return MAX_RANGE_M
        return float(np.clip(self.fy * self.height_m / dv, MIN_RANGE_M, MAX_RANGE_M))

    def range_sigma(self, z: float, sigma_v_px: float = 1.5) -> float:
        """1-sigma range uncertainty (m) for a sigma_v_px error in the box bottom."""
        return float(z * z * sigma_v_px / (self.fy * self.height_m))

    def lateral(self, u: float, z: float) -> float:
        """Lateral offset (m, + = right) of image column u at forward distance z."""
        return float((u - self.cx) * z / self.fx)

    def lateral_sigma(self, x: float, z: float, sigma_z: float, sigma_u_px: float = 1.5) -> float:
        """
        1-sigma lateral error (m). X = (u - cx) Z / fx, so
        sigma_X^2 = (X / Z * sigma_Z)^2 + (Z / fx * sigma_u)^2.
        """
        return float(math.hypot(x / max(z, 1e-6) * sigma_z, z / self.fx * sigma_u_px))

    def box_to_world(self, box, sigma_v_px: float | None = None, offset_m: float = 0.0):
        """
        box = [x1, y1, x2, y2] in model pixels. sigma_v_px defaults to
        box_edge_sigma_px(box). offset_m is subtracted from the ground range
        of the box bottom (contact_offset_m(class) for a detector box; 0 for a
        box that is the outline of a 3D box).
        Returns (x_m, z_m, sigma_z_m, valid). valid is False when the box bottom
        is at/above the horizon, i.e. no ground contact is visible. A box cut
        off by the bottom border still returns a range, but it is an upper
        bound: the real contact point is below the frame, so the car is closer.
        """
        x1, y1, x2, y2 = box
        if sigma_v_px is None:
            sigma_v_px = box_edge_sigma_px(box)
        u = 0.5 * (x1 + x2)
        z_ground = self.range_from_row(y2)
        z = max(z_ground - offset_m, MIN_RANGE_M)
        valid = y2 > self.horizon_v + 1.0
        # The offset is a constant, so the noise is that of the ground range.
        return self.lateral(u, z), z, self.range_sigma(z_ground, sigma_v_px), valid

    def row_for_range(self, z: float) -> float:
        """Inverse of range_from_row: image row where the road is z metres away."""
        return self.horizon_v + self.fy * self.height_m / max(z, 1e-3)


class HorizonEstimator:
    """
    Online estimate of the road horizon row and, with fit_height=True, the
    camera height, from car boxes.

    A car of height H at range Z has box height h = f H / Z and box bottom
    y2 = v_h + f c / Z, where c is the camera height. Eliminating f / Z:

        y2 = v_h + c * (h / H)

    Horizon only (fit_height=False): c is fixed at the prior, each car votes
    v_h = y2 - c h / H, and the estimate is the median vote. If the prior c is
    wrong, the votes depend on Z, so range comes out biased in a way that
    changes with distance. On synthetic KITTI with the TRUE focal length and
    c = 1.35 m (true 1.65): -14% under 10 m, +9% beyond 40 m.

    Joint fit (fit_height=True): a robust (Theil-Sen) line through the
    (h / H, y2) pairs gives v_h (intercept) and c (slope). Range is then only
    as wrong as the focal-length prior and the assumed car height, and that
    error is a constant scale, the same at every distance. Needs cars at a
    spread of distances; until then it falls back to the horizon-only rule.

    Boxes cut off by the frame border are skipped (their height is truncated).
    """

    def __init__(self, prior_v: float, height_m: float, img_h: int = MODEL_H,
                 img_w: int = MODEL_W, window: int = 200, min_votes: int = 8,
                 min_height_px: float = 8.0, fit_height: bool = False,
                 min_fit_votes: int = 30, min_spread_px: float = 6.0,
                 height_bounds: tuple = (0.8, 3.0)):
        self.prior_v = prior_v
        self.prior_height_m = height_m
        self.img_h = img_h
        self.img_w = img_w
        self.min_votes = min_votes
        self.min_height_px = min_height_px
        self.fit_height = fit_height
        self.min_fit_votes = min_fit_votes
        self.min_spread_px = min_spread_px
        self.height_bounds = height_bounds
        # (h / H in px per metre of object height, y2, h in px)
        self.pairs: deque[tuple] = deque(maxlen=window)
        self._fit = None
        self._fit_dirty = False

    def update(self, detections) -> float:
        for det in detections:
            obj_h = OBJECT_HEIGHT_M.get(det.get('class_name'))
            if obj_h is None:
                continue
            x1, y1, x2, y2 = det['box']
            h = y2 - y1
            if h < self.min_height_px or y1 <= 1 or y2 >= self.img_h - 2:
                continue
            if x1 <= 1 or x2 >= self.img_w - 2:
                continue
            vote = y2 - h * self.prior_height_m / obj_h
            # Keep any vote inside the image's upper three quarters. A camera
            # pitched down (lots of hood) puts the horizon near the top: on
            # vid2 it is at row ~35 of 256. An old lower bound at 15% of the
            # height clipped those votes and biased the estimate to row 49.
            if 0.0 < vote < 0.75 * self.img_h:
                self.pairs.append((h / obj_h, float(y2), float(h)))
                self._fit_dirty = True
        return self.value

    def _joint_fit(self):
        """(v_h, c) from a Theil-Sen line y2 = v_h + c * s, or None if not enough spread."""
        if not self.fit_height or len(self.pairs) < self.min_fit_votes:
            return None
        p = np.asarray(self.pairs, dtype=np.float64)
        s, y2, h = p[:, 0], p[:, 1], p[:, 2]
        q75, q25 = np.percentile(h, [75, 25])
        if q75 - q25 < self.min_spread_px:
            return None
        ds = s[None, :] - s[:, None]
        dy = y2[None, :] - y2[:, None]
        use = np.triu(np.abs(ds) * OBJECT_HEIGHT_M['car'] > 2.0, k=1)   # boxes >= 2 px apart in height
        if use.sum() < self.min_fit_votes:
            return None
        c = float(np.clip(np.median(dy[use] / ds[use]), *self.height_bounds))
        return float(np.median(y2 - c * s)), c

    def _fitted(self):
        if self._fit_dirty:
            self._fit = self._joint_fit()
            self._fit_dirty = False
        return self._fit

    @property
    def height_m(self) -> float:
        """Camera height: the joint-fit estimate when available, else the prior."""
        fit = self._fitted()
        return fit[1] if fit is not None else self.prior_height_m

    @property
    def value(self) -> float:
        fit = self._fitted()
        if fit is not None:
            return fit[0]
        n = len(self.pairs)
        if n == 0:
            return self.prior_v
        p = np.asarray(self.pairs, dtype=np.float64)
        med = float(np.median(p[:, 1] - self.prior_height_m * p[:, 0]))
        trust = min(1.0, n / max(self.min_votes, 1))
        return trust * med + (1.0 - trust) * self.prior_v
