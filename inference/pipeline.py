"""
Everything after the networks: detections -> distances, tracks, time to
collision, the warning.

DriveEngine (inference/engine.py) adds the networks and the panels on top. It is
a class of its own so that an evaluation can run the demo's exact code on saved
detections (scripts/evaluate_kitti_fcw.py) without running the networks again.
"""
import math

import numpy as np

from inference.fcw import ForwardCollisionWarning, annotate_ttc
from models.detector import CLASS_GROUP, is_ego_vehicle
from models.geometry import (HIDDEN_SHARE, MODEL_H, MODEL_W, CameraModel, HoodEstimator, HorizonEstimator,
                             box_edge_sigma_px, compute_crop, contact_offset_m, contact_visible, covered_share,
                             flat_of)
from models.intervals import range_interval
from models.lens import BendEstimator
from models.prediction.tracker import Tracker

PRIOR_HFOV_DEG = 90.0   # range scale when the video's FOV is not given
MIN_SCORE = 0.1         # detections below this never leave the detector; the camera car's hood may score low


def is_hidden(det, confident):
    """True if nearer objects cover the box's whole lower edge. A bicycle does
    not hide the person on it."""
    group = CLASS_GROUP.get(det['class_name'])
    others = [o['box'] for o in confident if o is not det
              and not (group == 'person' and CLASS_GROUP.get(o['class_name']) == 'two_wheeler')]
    return covered_share(det['box'], others) >= HIDDEN_SHARE


def measure_bend(pictures, detections):
    """
    How much a video's lens bends its pictures (models/lens.py), from a few frames
    spread over it: RGB pictures, and the detector's boxes in each. The edges of
    vehicles and of the camera car's hood are curved, so they are left out.
    """
    hood, estimate = HoodEstimator(), BendEstimator()
    for dets in detections:
        hood.update([d['box'] for d in dets if is_ego_vehicle(d['box'], MODEL_H, MODEL_W)])
    for rgb, dets in zip(pictures, detections):
        c = compute_crop(*rgb.shape[:2], MODEL_H, MODEL_W)
        estimate.add(rgb[c.y0:c.y0 + c.crop_h, c.x0:c.x0 + c.crop_w],
                     ignore=[np.divide(d['box'], (MODEL_W, MODEL_H) * 2) for d in dets
                             if not is_ego_vehicle(d['box'], MODEL_H, MODEL_W)],
                     bottom=(hood.row or MODEL_H) / MODEL_H, centre_y=(c.src_h / 2 - c.y0) / c.crop_h)
    return estimate.bend()


class WarningPipeline:

    def __init__(self, hfov_deg=None, cam_height_m=1.35, fit_cam_height=True, contact_offset=True):
        """
        hfov_deg     : horizontal field of view of the source video, if known
                       (~50-65 deg for phones/Cityscapes, 90-120 for dashcams).
                       None = unknown: ranges use a 90 deg prior (a constant
                       scale error) and no range intervals are given, since
                       they are calibrated for a known FOV. TTC and the
                       collision warning do not depend on it. set_hfov()
                       changes it between videos.
        cam_height_m : camera height above the road (car dashcam ~1.2-1.5 m); a
                       prior only, unless fit_cam_height=False
        fit_cam_height: estimate the camera height online together with the
                       horizon (models/geometry.HorizonEstimator). Then only
                       hfov_deg sets the range scale, as a constant factor.
        contact_offset: subtract the per-class distance between an object's
                       lowest visible point and its nearest corner
                       (models/geometry.CONTACT_OFFSET_M). False = raw
                       box-bottom range (ablation).
        """
        self.set_hfov(hfov_deg)
        self.cam_height_m = cam_height_m
        self.fit_cam_height = fit_cam_height
        self.contact_offset = contact_offset

        # Confident detections only: ByteTrack's second step, on low-score ones, mostly kept false tracks
        # going (chosen and tested on separate halves of KITTI: scripts/study_unsure_detections.py)
        self.tracker = Tracker(new_track_thresh=0.5, low_thresh=0.5)
        self.fcw     = ForwardCollisionWarning()
        # Per-video state: the camera is built from the first frame's size
        self.bend      = 0.0
        self.camera    = None
        self.horizon   = None
        self.hood      = HoodEstimator()
        self.frame_idx = 0
        self.frame_dt  = 1.0 / 30.0   # seconds between *processed* frames

    def set_hfov(self, hfov_deg):
        """The next video's horizontal FOV in degrees, or None if unknown. Call
        before reset(); the camera is built from the video's first frame."""
        self.fov_known = hfov_deg is not None
        self.hfov_deg  = float(hfov_deg) if self.fov_known else PRIOR_HFOV_DEG

    def reset(self, frame_dt=None, bend=0.0):
        """Clear all per-video state. frame_dt = stride / source_fps; bend = how
        much this video's lens bends the picture (measure_bend)."""
        self.bend = float(bend)
        if frame_dt is not None:
            self.frame_dt = float(frame_dt)
        self.tracker.reset(frame_dt=self.frame_dt)
        self.frame_idx = 0
        self.camera    = None
        self.horizon   = None
        self.hood.reset()
        self.fcw.reset()

    def track_frame(self, raw_dets, seg_now, src_h, src_w):
        """
        One frame: raw_dets from the detector (model-frame boxes, scores down to
        MIN_SCORE; the tracker decides which it uses), seg_now = this frame's segmentation labels
        (256x512), and the source frame's size. Returns (tracked objects,
        warning dict, hood row or None).
        """
        ego = [d['box'] for d in raw_dets if is_ego_vehicle(d['box'], MODEL_H, MODEL_W)]
        raw_dets = [d for d in raw_dets if not is_ego_vehicle(d['box'], MODEL_H, MODEL_W)]
        # The camera car's hood: rows at and below its top are the ego zone
        hood_row = self.hood.update(ego)

        # ── Metric range from ground-plane geometry ─────────────────────────
        if self.camera is None:
            crop = compute_crop(src_h, src_w, MODEL_H, MODEL_W)
            self.camera  = CameraModel.from_prior(crop, self.hfov_deg, self.cam_height_m, self.bend)
            # Joint fit of horizon and camera height from car boxes: without it a
            # wrong height prior biases range differently at each distance.
            self.horizon = HorizonEstimator(self.camera.horizon_v, self.cam_height_m,
                                            fit_height=self.fit_cam_height)
        if self.bend:
            for det in raw_dets:
                det['flat_box'] = self.camera.lens.flat_box(det['box'])
        confident = [d for d in raw_dets if d['confidence'] >= self.tracker.high_thresh]
        height_old, horizon_old, tilt_old = self.camera.height_m, self.camera.horizon_v, self.camera.tilt
        self.horizon.calibrate(self.camera, confident)
        # Tracks hold ranges under the old calibration: convert, don't read it as motion
        self.tracker.apply_camera_change(self.camera.fy, height_old, horizon_old,
                                         self.camera.height_m, self.camera.horizon_v, self.camera.tilt - tilt_old)

        for det in raw_dets:
            # Range to the nearest point, not to the lowest visible one
            off = contact_offset_m(det['class_name']) if self.contact_offset else 0.0
            wx, wz, sz, ok = self.camera.box_to_world(flat_of(det), offset_m=off)
            det['range_offset_m'] = off
            # False when the box bottom is not a fixed, visible ground point (cut
            # by the border or hood, or ending on an occluder such as a wall or a
            # nearer car): the tracker then takes no range from it, and from a
            # hidden object no growth either
            det['hidden'] = is_hidden(det, confident)
            det['contact_visible'] = not det['hidden'] and contact_visible(det['box'], hood_row, seg=seg_now)
            det['world_x']       = wx
            det['world_z']       = wz
            det['range_sigma']   = sz    # 1-sigma range error (m), grows ~ Z^2
            det['lateral_sigma'] = self.camera.lateral_sigma(
                wx, wz, sz, sigma_u_px=box_edge_sigma_px(flat_of(det)))
            det['range_valid']   = ok    # False if box bottom is above the horizon

        # Confirmed tracks seen this frame. The tracker replaces box (Kalman-
        # smoothed, ints), class (majority vote) and world_x/world_z/range_sigma
        # (range Kalman filter), and adds velocity/velocity_sigma in m/s
        # relative to ego (negative = closing).
        tracked = self.tracker.update(raw_dets)

        # TTC from the range rate (ttc_s) and from the box expansion (ttc_scale_s)
        annotate_ttc(tracked)
        for det in tracked:
            # 90% range interval, calibrated for a known FOV (models/intervals.py)
            det['range_interval_m'] = (range_interval(det['world_z'], det['class_name'])
                                       if self.fov_known and det.get('range_valid')
                                       and not det.get('range_is_bound') else None)

        fcw = self.fcw.update(tracked, t_s=self.frame_idx * self.frame_dt)
        self.frame_idx += 1
        return tracked, fcw, hood_row

    @staticmethod
    def ego_from(hood_row):
        """First image row of the ego zone (the image height if no hood is seen)."""
        return int(math.ceil(hood_row)) if hood_row is not None else MODEL_H
