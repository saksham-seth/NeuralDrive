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
see), not the original video frame. With a lens that bends the picture, boxes are
first moved to where a pinhole camera would have seen them (models/lens.py,
flat_of).
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from models.lens import Lens, focal_length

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
# results/distance/contact_offset_train.md). The gap is the same under 20 m and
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


SIDE_MARGIN = 0.02      # a box within 2% of the image width of a side is cut by it
EGO_ZONE_LABEL = 255    # segmentation label for pixels at or below the hood's top row


def cut_by_side(box, width=MODEL_W) -> bool:
    """
    True if the box touches the left or right image side without covering the
    image centre. Its centre is then wrong (the part in view is nearer the
    middle), and so is its bottom: for a car alongside, the lowest visible
    point is where the image edge meets the car's side, a point that slides
    along the car as it moves. (On vid2 an overtaking car read 1.6 m this way,
    then 3.6-7.2 m once its rear was in view, and its range filter took the
    true readings for outliers.)
    """
    x1, _, x2, _ = box
    m = SIDE_MARGIN * width
    return (x1 <= m or x2 >= width - m) and not (x1 <= width / 2 <= x2)


# Cityscapes train ids of things that can stand between the camera and a
# vehicle's wheels: wall, fence, pole, vegetation, person, rider, bicycle. A
# box that ends on one of them ends at the occluder, above the hidden ground
# contact, and reads too far. On Cityscapes 3D train (D-FINE boxes) such
# vehicles are 2.2% and have a median range error of 25% (+21% bias) against
# 11% for the rest (scripts/study_contact_occlusion.py).
OCCLUDER_CLASSES = (3, 4, 5, 8, 11, 12, 18)


def label_under_box(box, seg, band_px=3):
    """Most common segmentation label in the band_px rows just under the box,
    over the middle half of its width; None if the band is off the image."""
    x1, _, x2, y2 = box
    h, w = seg.shape[:2]
    ya, yb = int(round(y2)) + 1, min(h, int(round(y2)) + 1 + band_px)
    xa, xb = max(0, int(round(x1 + 0.25 * (x2 - x1)))), min(w, int(round(x2 - 0.25 * (x2 - x1))) + 1)
    if ya >= yb or xa >= xb:
        return None
    labels, counts = np.unique(seg[ya:yb, xa:xb], return_counts=True)
    return int(labels[counts.argmax()])


def contact_visible(box, hood_row=None, img_h=MODEL_H, img_w=MODEL_W, seg=None) -> bool:
    """
    True if the box bottom is a fixed, visible ground point of the object, so
    its range is a measurement. Not when the box is cut by an image side, or
    reaches the bottom border or the camera car's hood: then the real contact
    is lower, and the range only an upper bound. With a segmentation map, also
    not when the box ends on an occluder (OCCLUDER_CLASSES under it).
    """
    y2 = box[3]
    if cut_by_side(box, img_w) or y2 >= img_h - 1:
        return False
    if hood_row is not None and y2 >= hood_row - 1:
        return False
    return seg is None or label_under_box(box, seg) not in OCCLUDER_CLASSES


# A box whose whole lower edge lies on nearer boxes surrounds only the visible
# part of an object. It ends too high, and it grows as the object comes into
# view, so neither its distance nor its growth can be used. Nearer = ends lower
# by HIDDEN_MARGIN of the box's height. Chosen on Cityscapes 3D train: 1.8% of
# vehicles, median distance error 34% against 15% for the rest, and the same on
# val (scripts/study_hidden_objects.py). A lower edge that is only partly
# covered is fine: the wheels in view still give the right distance.
HIDDEN_SHARE = 0.9
HIDDEN_MARGIN = 0.1


def covered_share(box, others):
    """Share of the box's lower edge that lies inside boxes that are nearer."""
    x1, _, x2, y2 = box
    lower = y2 + max(1.0, HIDDEN_MARGIN * (y2 - box[1]))
    spans = sorted((max(x1, o[0]), min(x2, o[2])) for o in others
                   if o[3] > lower and o[1] < y2 and o[0] < x2 and o[2] > x1)
    covered, end = 0.0, x1
    for a, b in spans:
        covered += max(0.0, b - max(a, end))
        end = max(end, b)
    return covered / max(x2 - x1, 1e-6)


HOOD_STEP = 0.02        # rise of log inverse depth per row at the hood's edge


class HoodEstimator:
    """
    Top row of the camera car's hood in the model frame, per video.

    The detector boxes the hood as a car (models.detector.is_ego_vehicle drops
    that box). The hood is fixed to the camera, so its row is the median over
    frames of the lowest such box top in each frame. Boxes reaching into the
    top 35% of the frame are not a hood: on vid2 the detector also boxes
    nearly the whole frame in about half the frames. The row is known once
    the hood was seen in MIN_FRAMES frames and in at least half of the frames
    so far, so a close truck that passes the ego test once does not make one.

    The hood's edge is curved and the row is its highest point; hood_outline
    follows the edge.
    """
    MIN_FRAMES = 3
    MAX_TOP_FRAC = 0.35

    def __init__(self, img_h=MODEL_H):
        self.img_h = img_h
        self.reset()

    def reset(self):
        self._tops, self._frames = [], 0

    def update(self, ego_boxes):
        """ego_boxes: this frame's boxes that is_ego_vehicle dropped. Returns row."""
        self._frames += 1
        tops = [b[1] for b in ego_boxes if b[1] >= self.MAX_TOP_FRAC * self.img_h]
        if tops:
            self._tops.append(float(max(tops)))
        return self.row

    @property
    def row(self):
        if len(self._tops) < self.MIN_FRAMES or 2 * len(self._tops) < self._frames:
            return None
        return float(np.median(self._tops[-100:]))


def hood_outline(depth, hood_row):
    """
    First row of the camera car's hood in every column, or None if it does not show:
    where inverse depth (one map, or the median of a few frames) steps up most on the
    way down from hood_row, since the hood is much nearer than the road behind it.

    A scoop or bulge in the middle can be too smooth for such a step. The
    detector's hood box still reaches up to it, so if the steps in the middle all lie
    lower than that, an arch up to hood_row fills it in.
    """
    h, w = depth.shape
    top = max(0, int(round(hood_row)) - 2)
    if top >= h - 8:
        return None
    level = cv2.GaussianBlur(np.log(np.maximum(depth, 0.01 * depth.max())), (0, 0), 1.5)
    step = np.gradient(level, axis=0)[top:h - 2]
    if np.median(step.max(axis=0)) < HOOD_STEP:
        return None
    rows = top + step.argmax(axis=0).astype(np.float32)
    left, right = np.median(rows[:w // 5]), np.median(rows[-(w // 5):])
    side, across = np.linspace(left, right, w), (np.arange(w) - w / 2) / (0.28 * w)
    middle = np.abs(across) < 1
    if rows[middle].min() > hood_row + 10:
        rows[middle] = (side - (side - hood_row) * np.sqrt(np.maximum(0.0, 1.0 - across ** 2)))[middle]
    n = w // 64 * 2 + 1
    padded = np.pad(rows, n // 2, mode='edge')
    return np.median(np.lib.stride_tricks.sliding_window_view(padded, n), axis=1)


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


def flat_of(det):
    """A detection's box as a pinhole camera would have seen it (flat_box is set if the lens bends the picture)."""
    return det.get('flat_box') or det['box']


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
    tilt: float = 0.0     # rows the horizon falls per column to the right (a camera tilted sideways, or a cross slope)
    bend: float = 0.0     # how much the lens bends the picture (models/lens.py)

    @property
    def lens(self) -> Lens:
        return Lens(self.cx, self.cy, self.img_w / 2, self.bend)

    @classmethod
    def from_prior(cls, crop: CropGeometry, hfov_deg: float = 90.0,
                   height_m: float = 1.35, bend: float = 0.0) -> 'CameraModel':
        """
        Prior for an uncalibrated dashcam: given horizontal FoV of the source
        video, principal point at the source image centre, horizon through the
        principal point (camera roughly level). bend is the lens's, in the crop.
        """
        f_src = focal_length(crop.src_w / 2.0, hfov_deg, bend * (crop.src_w / crop.crop_w) ** 2)
        f = f_src * crop.scale
        cx = (crop.src_w / 2.0 - crop.x0) * crop.scale
        cy = (crop.src_h / 2.0 - crop.y0) * crop.scale
        out_h = int(round(crop.crop_h * crop.scale))
        out_w = int(round(crop.crop_w * crop.scale))
        return cls(fx=f, fy=f, cx=cx, cy=cy, horizon_v=cy, height_m=height_m,
                   img_h=out_h, img_w=out_w, bend=bend)

    # ------------------------------------------------------------------
    def level_row(self, v: float, u: float) -> float:
        """The row at which the point (u, v) would lie at the image centre, had the horizon no tilt."""
        return float(v) - self.tilt * (float(u) - self.cx)

    def range_from_row(self, v_bottom: float) -> float:
        """Forward distance (m) of a road-contact point at image row v_bottom (level_row with a tilt)."""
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
        v = self.level_row(y2, u)
        z_ground = self.range_from_row(v)
        z = max(z_ground - offset_m, MIN_RANGE_M)
        valid = v > self.horizon_v + 1.0
        # The offset is a constant, so the noise is that of the ground range.
        return self.lateral(u, z), z, self.range_sigma(z_ground, sigma_v_px), valid

    def row_for_range(self, z: float) -> float:
        """Inverse of range_from_row: image row where the road is z metres away, at the image centre."""
        return self.horizon_v + self.fy * self.height_m / max(z, 1e-3)


class HorizonEstimator:
    """
    Online estimate of the road horizon row and, with fit_height=True, the
    camera height and the horizon's sideways tilt, from car boxes.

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

    Tilt (fit_tilt): a dashcam is rarely mounted level. With the horizon falling
    m rows per column, cars on one side sit lower in the image than cars as far
    away on the other: y2 = v_h + m (u - cx) + c h / H. On a sample clip m was
    -0.04 (2.3 deg), and cars 50 m away on the left read 24 m. m is the median
    slope of what the line above leaves over, fitted in turn with the line, and
    is used only if it brings the votes closer to it by MIN_TILT_GAIN, and then kept
    until the votes say otherwise (KEEP_TILT_GAIN): while the cars in view happen
    to lie on both lines the fit cannot tell, and the camera has not moved.

    Pitch (calibrate(dt=...), for consecutive video frames): the road's slope and
    the car's suspension move the horizon by a few rows within a second, while
    the fit above looks back over 200 boxes. On a sample clip a car that kept its
    size in the picture went from 41 to 26 m and back. So height and tilt come
    from the long fit, and the horizon from the boxes of the last PITCH_S: their
    weighted median, a vote counting less the taller its box, since cars differ
    in height by VOTE_SPREAD. It is averaged with the long fit's horizon, each by
    how sure it is. Chosen on half of the KITTI drives and checked on the other
    (scripts/study_pitch.py).

    Boxes cut off by the frame border are skipped (their height is truncated).
    """
    PITCH_S = 0.2             # how fast old votes fade
    VOTE_SIGMA_PX = 0.7       # a vote's error: this, and VOTE_SPREAD of the car's height
    VOTE_SPREAD = 0.05
    PITCH_SIGMA_PX = 2.0      # how far the horizon strays from the long fit
    PRIOR_SIGMA_PX = 12.0     # how far off the prior horizon may be, while there are too few votes
    MIN_TILT_GAIN = 0.15      # smaller median residual, else the horizon stays level
    KEEP_TILT_GAIN = 0.0      # the same for a tilt already in use
    MAX_TILT = 0.1            # 5.7 deg
    TILT_BASE_PX = 40.0       # pairs of votes at least this far apart sideways
    MIN_TILT_PAIRS = 300

    def __init__(self, prior_v: float, height_m: float, img_h: int = MODEL_H,
                 img_w: int = MODEL_W, window: int = 200, min_votes: int = 8,
                 min_height_px: float = 8.0, fit_height: bool = False,
                 min_fit_votes: int = 30, min_spread_px: float = 6.0,
                 height_bounds: tuple = (0.8, 3.0), fit_tilt: bool = True):
        self.prior_v = prior_v
        self.prior_height_m = height_m
        self.img_h = img_h
        self.img_w = img_w
        self.min_votes = min_votes
        self.min_height_px = min_height_px
        self.fit_height = fit_height
        self.fit_tilt = fit_tilt and fit_height
        self.min_fit_votes = min_fit_votes
        self.min_spread_px = min_spread_px
        self.height_bounds = height_bounds
        # (h / H in px per metre of object height, y2, h in px, box centre column from the image centre)
        self.pairs: deque[tuple] = deque(maxlen=window)
        self._fit = (prior_v, height_m, 0.0, False)
        self._fit_dirty = False
        self._tilted = False
        self._recent: deque[list] = deque()     # [age in s, that frame's votes] per frame, in a video

    def update(self, detections, dt: float | None = None) -> float:
        """dt: seconds since the last frame; None if the pictures are not consecutive."""
        if dt is not None:
            for frame in self._recent:
                frame[0] += dt
            while self._recent and self._recent[0][0] > 5 * self.PITCH_S:
                self._recent.popleft()
            self._recent.append([0.0, []])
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
            x1, y1, x2, y2 = flat_of(det)
            h = y2 - y1
            vote = y2 - h * self.prior_height_m / obj_h
            # Keep any vote inside the image's upper three quarters. A camera
            # pitched down (lots of hood) puts the horizon near the top: on
            # vid2 it is at row ~35 of 256. An old lower bound at 15% of the
            # height clipped those votes and biased the estimate to row 49.
            if 0.0 < vote < 0.75 * self.img_h:
                self.pairs.append((h / obj_h, float(y2), float(h), (x1 + x2) / 2 - self.img_w / 2))
                self._fit_dirty = True
                if dt is not None:
                    self._recent[-1][1].append(self.pairs[-1])
        return self.value

    def calibrate(self, camera: CameraModel, detections, dt: float | None = None) -> CameraModel:
        """Take this frame's boxes and set the camera's horizon, height and tilt."""
        camera.horizon_v = self.update(detections, dt)
        camera.height_m, camera.tilt = self.height_m, self.tilt
        return camera

    def _solve(self):
        """(horizon at the image centre, camera height, tilt, whether the height was fitted)."""
        n = len(self.pairs)
        if n == 0:
            return self.prior_v, self.prior_height_m, 0.0, False
        s, y2, h, u = np.asarray(self.pairs, dtype=np.float64).T
        known, steps = False, None
        if self.fit_height and n >= self.min_fit_votes:
            q75, q25 = np.percentile(h, [75, 25])
            ds = s[None, :] - s[:, None]
            use = np.triu(np.abs(ds) * OBJECT_HEIGHT_M['car'] > 2.0, k=1)   # boxes >= 2 px apart in height
            known = bool(q75 - q25 >= self.min_spread_px and use.sum() >= self.min_fit_votes)
            steps = ds[use] if known else None

        def line(y):
            c = self.prior_height_m
            if known:
                c = float(np.clip(np.median((y[None, :] - y[:, None])[use] / steps), *self.height_bounds))
            return float(np.median(y - c * s)), c

        v, c = line(y2)
        tilt = 0.0
        if self.fit_tilt and n >= self.min_fit_votes:
            du = u[None, :] - u[:, None]
            apart = np.triu(np.abs(du) >= self.TILT_BASE_PX, k=1)
            if apart.sum() >= self.MIN_TILT_PAIRS:
                level, vt, ct = np.median(np.abs(y2 - v - c * s)), v, c
                for _ in range(4):
                    left = y2 - vt - ct * s
                    m = float(np.median((left[None, :] - left[:, None])[apart] / du[apart]))
                    vt, ct = line(y2 - m * u)
                tilted = np.median(np.abs(y2 - m * u - vt - ct * s))
                gain = self.KEEP_TILT_GAIN if self._tilted else self.MIN_TILT_GAIN
                if tilted <= (1 - gain) * level and abs(m) <= self.MAX_TILT:
                    v, c, tilt = vt, ct, m
        self._tilted = tilt != 0
        trust = min(1.0, n / max(self.min_votes, 1))
        return trust * v + (1.0 - trust) * self.prior_v, c, tilt, known

    def _fitted(self):
        if self._fit_dirty:
            self._fit = self._solve()
            self._fit_dirty = False
        return self._fit

    @property
    def height_known(self) -> bool:
        """Whether height_m comes from the traffic (the joint fit) or is still the prior."""
        return self._fitted()[3]

    @property
    def height_m(self) -> float:
        """Camera height: the joint-fit estimate when available, else the prior."""
        return self._fitted()[1]

    @property
    def tilt(self) -> float:
        """Rows the horizon falls per column to the right; 0 while the votes do not ask for one."""
        return self._fitted()[2]

    @property
    def value(self) -> float:
        """Horizon row at the image centre."""
        return self._horizon(self._recent)

    def _horizon(self, frames) -> float:
        """The long fit's horizon, corrected by the votes of these frames of _recent."""
        v, c, tilt, _ = self._fitted()
        fade = [math.exp(-age / self.PITCH_S) for age, _ in frames]
        votes = [(y2 - c * s - tilt * u, w / (self.VOTE_SIGMA_PX ** 2 + (self.VOTE_SPREAD * c * s) ** 2))
                 for w, (_, frame) in zip(fade, frames) for s, y2, _, u in frame]
        if not votes:
            return v
        x, w = np.array(sorted(votes)).T
        total = np.cumsum(w)
        now = float(x[np.searchsorted(total, total[-1] / 2)])
        # Frames show the same cars, so more of them make a vote no surer: the weight of one average frame
        sure = float(total[-1]) / sum(fade)
        short = 1.0 - min(1.0, len(self.pairs) / max(self.min_votes, 1))
        prior = 1.0 / (self.PITCH_SIGMA_PX ** 2 + (short * self.PRIOR_SIGMA_PX) ** 2)
        return (sure * now + prior * v) / (sure + prior)

    @property
    def last_value(self) -> float:
        """
        The last frame's horizon under today's calibration. Ranges measured in the
        last frame are converted from the horizon used then to this one. The rest
        of the way to `value` is the camera pitching since: the boxes moved with
        it, and the old ranges stay right.
        """
        return self._horizon(list(self._recent)[:-1]) if self._recent else self.value
