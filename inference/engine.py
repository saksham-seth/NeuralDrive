import math
import os
import numpy as np
from PIL import Image

import torch
import torch.nn.functional as F
from torchvision.ops import nms

from models.neuraldrive          import NeuralDrive
from models.depth_module         import DepthModule
from models.bev.clean_bev        import CleanBEVRenderer
from models.geometry             import (compute_crop, CameraModel, HorizonEstimator, HoodEstimator,
                                        EGO_ZONE_LABEL, box_edge_sigma_px, contact_offset_m,
                                        contact_visible)
from models.detector             import Detector, DEFAULT_DETECTOR, is_ego_vehicle
from models.prediction.tracker   import Tracker
from models.prediction.trajectory import TrajectoryPredictor
from models.segformer_module import SegFormerModule
from inference.mc_dropout        import MCDropout
from data.class_info             import DET_STRIDES, DET_CLASS_NAMES
from inference.fcw               import ForwardCollisionWarning, scale_ttc
from models.intervals            import range_interval

os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'

MODEL_H = 256
MODEL_W = 512
DETECTION_CONFIDENCE = 0.38   # operating threshold of the legacy FCOS head only

_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
_STD  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def _preprocess(rgb_frame):
    """
    Robust preprocessing for any dashcam resolution or aspect ratio.

    Strategy: centre-crop to 2:1 aspect ratio first, THEN resize to 256x512.
    Why crop rather than stretch? Stretching changes the geometry the model
    learned — a stretched car looks different from a real car. Cropping
    preserves geometry. We always crop from the top because road is at bottom.
    """
    H, W = rgb_frame.shape[:2]
    c = compute_crop(H, W, MODEL_H, MODEL_W)   # single source of truth, shared with CameraModel
    rgb_frame = rgb_frame[c.y0:c.y0 + c.crop_h, c.x0:c.x0 + c.crop_w]

    pil     = Image.fromarray(rgb_frame).resize((MODEL_W, MODEL_H), Image.BILINEAR)
    resized = np.array(pil, dtype=np.uint8)

    tensor = torch.from_numpy(resized).float() / 255.0
    tensor = tensor.permute(2, 0, 1)
    tensor = (tensor - _MEAN) / _STD
    return tensor.unsqueeze(0), resized


def _decode_fcos(cls_outs, reg_outs, ctr_outs,
                 strides=DET_STRIDES,
                 score_threshold=DETECTION_CONFIDENCE,
                 nms_threshold=0.45,
                 round_boxes=True,
                 max_detections=None):
    """
    Convert raw FCOS model output to bounding boxes (model-frame pixels).

    round_boxes    : int boxes for drawing (default); evaluation passes False
                     so sub-pixel coordinates don't distort IoU on small boxes.
    max_detections : keep only the top-k by score after NMS (COCO uses 100).
    """
    all_boxes, all_scores, all_classes = [], [], []

    for cls_p, reg_p, ctr_p, stride in zip(cls_outs, reg_outs, ctr_outs, strides):
        cls_p = cls_p.squeeze(0)
        reg_p = reg_p.squeeze(0)
        ctr_p = ctr_p.squeeze(0)
        _, H, W = cls_p.shape

        cls_scores = cls_p.sigmoid()
        ctr_scores = ctr_p.sigmoid()
        combined   = cls_scores * ctr_scores
        max_scores, class_ids = combined.max(dim=0)

        mask = max_scores > score_threshold
        if not mask.any():
            continue

        h_idx, w_idx = torch.where(mask)
        cx = w_idx.float() * stride + stride / 2.0
        cy = h_idx.float() * stride + stride / 2.0

        l = reg_p[0, h_idx, w_idx]
        t = reg_p[1, h_idx, w_idx]
        r = reg_p[2, h_idx, w_idx]
        b = reg_p[3, h_idx, w_idx]

        x1 = (cx - l).clamp(0, MODEL_W)
        y1 = (cy - t).clamp(0, MODEL_H)
        x2 = (cx + r).clamp(0, MODEL_W)
        y2 = (cy + b).clamp(0, MODEL_H)

        valid = (x2 > x1 + 2) & (y2 > y1 + 2)
        if not valid.any():
            continue

        all_boxes.append(torch.stack([x1, y1, x2, y2], dim=1)[valid])
        all_scores.append(max_scores[h_idx, w_idx][valid])
        all_classes.append(class_ids[h_idx, w_idx][valid])

    if not all_boxes:
        return []

    all_boxes   = torch.cat(all_boxes)
    all_scores  = torch.cat(all_scores)
    all_classes = torch.cat(all_classes)

    detections = []
    for cls_id in all_classes.unique():
        mask = all_classes == cls_id
        keep = nms(all_boxes[mask].float(), all_scores[mask].float(), nms_threshold)
        for i in keep:
            box = all_boxes[mask][i].tolist()
            detections.append({
                'box':        [int(v) for v in box] if round_boxes else box,
                'class_id':   int(cls_id),
                'class_name': DET_CLASS_NAMES[int(cls_id)],
                'confidence': float(all_scores[mask][i]),
            })
    if max_detections is not None and len(detections) > max_detections:
        detections.sort(key=lambda d: d['confidence'], reverse=True)
        detections = detections[:max_detections]
    return detections


PRIOR_HFOV_DEG = 90.0   # range scale when the video's FOV is not given


def _fmt_range(d):
    lo_hi = d.get('range_interval_m')
    if d.get('range_is_bound'):
        return f"under {d['world_z']:.0f} m"
    return (f"{d['world_z']:.0f} m ({lo_hi[0]:.0f}-{lo_hi[1]:.0f})" if lo_hi
            else f"{d['world_z']:.0f} m")


def _get_scene_summary(detections, seg_map, fcw):
    """
    One-line description of the frame: object counts, the object the
    forward-collision warning is about (range, interval if the FOV is known,
    TTC when it is closing), and the warning level.

    Everything comes from the same fcw dict as the on-screen badge, so the text
    can never disagree with it. (The old text labelled the nearest object
    anywhere, e.g. a parked car at the kerb, as "DANGER".)
    """
    vehicles = sum(1 for d in detections
                   if d.get('class_name') in ('car', 'truck', 'bus', 'motorcycle'))
    people   = sum(1 for d in detections if d.get('class_name') == 'person')

    parts = []
    if vehicles == 0 and people == 0:
        parts.append("Clear road ahead")
    else:
        if vehicles:
            parts.append(f"{vehicles} vehicle{'s' if vehicles > 1 else ''}")
        if people:
            parts.append(f"{people} pedestrian{'s' if people > 1 else ''}")

    if fcw.get('range_m') is not None:
        text = (f"{fcw.get('class_name') or 'object'} ahead at "
                + _fmt_range({'world_z': fcw['range_m'], 'range_interval_m': fcw.get('range_interval_m'),
                              'range_is_bound': fcw.get('range_is_bound')}))
        if fcw.get('ttc_s') is not None:
            text += f", TTC {fcw['ttc_s']:.1f} s"
        parts.append(text)
    elif detections:
        parts.append("nothing in the ego lane")

    return "  ·  ".join(parts) + f"  ·  {fcw['level'].upper()}"


class DriveEngine:

    def __init__(self, checkpoint_path=None, device=None, hfov_deg=None, cam_height_m=1.35,
                 mc_dropout=False, detector='dfine', fit_cam_height=True,
                 contact_offset=True):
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
        mc_dropout   : False (default) -> uncertainty panel = predictive entropy
                       of the SegFormer segmentation that is actually displayed.
                       True -> legacy MC-dropout of the custom model's seg head
                       (a DIFFERENT model from the one on screen; ablation only).
        detector     : 'dfine' (default, models/detector.py), 'fcos' (the legacy
                       custom head, Cityscapes-trained; ablation), or any
                       Hugging Face object-detection model id.
        checkpoint_path is only needed for detector='fcos' or mc_dropout=True.
        """
        self.mc_dropout   = mc_dropout
        self.set_hfov(hfov_deg)
        self.cam_height_m = cam_height_m
        self.fit_cam_height = fit_cam_height
        self.contact_offset = contact_offset

        if device is None:
            if torch.backends.mps.is_available():
                device = torch.device("mps")
            elif torch.cuda.is_available():
                device = torch.device("cuda")
            else:
                device = torch.device("cpu")
        self.device = device
        print(f"DriveEngine on {device}")

        self.detector_kind = 'fcos' if detector == 'fcos' else 'hf'
        self.detector = None
        if self.detector_kind == 'hf':
            model_id = DEFAULT_DETECTOR if detector == 'dfine' else detector
            self.detector = Detector(model_id, device=device)

        # The custom EfficientNet+FPN model is only needed for the legacy FCOS
        # head or the MC-dropout ablation.
        self.model = None
        if self.detector_kind == 'fcos' or mc_dropout:
            self.model = NeuralDrive().to(device)
            if checkpoint_path and os.path.exists(checkpoint_path):
                ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
                self.model.load_state_dict(ckpt['model_state_dict'], strict=False)
                print(f"Loaded checkpoint: {checkpoint_path}")
            else:
                print(f"WARNING: checkpoint not found at '{checkpoint_path}'")
            self.model.eval()

        self.depth   = DepthModule(device=device)
        self.tracker = Tracker(new_track_thresh=0.5)   # ByteTrack-style + Kalman, see tracker.py
        self.traj    = TrajectoryPredictor(n_hypotheses=5, n_future_steps=12, dt=0.5)
        self.bev_renderer = CleanBEVRenderer()
        self.fcw     = ForwardCollisionWarning()
        self.mc      = MCDropout(self.model, T=10) if mc_dropout else None
        self.segformer = SegFormerModule(device)

        self._seg_ema           = None
        self._seg_alpha         = 0.55     # EMA weight for new frame
        self._last_uncertainty  = None
        self._uncertainty_every = 2
        self.frame_idx          = 0
        self._depth_ema = None
        self._depth_alpha = 0.35

        # Per-video state: built from the first frame's size in process_frame()
        self.camera   = None
        self.horizon  = None
        self.hood     = HoodEstimator()
        self.frame_dt = 1.0 / 30.0   # seconds between *processed* frames

    def set_hfov(self, hfov_deg):
        """The next video's horizontal FOV in degrees, or None if unknown. Call
        before reset(); the camera is built from the video's first frame."""
        self.fov_known = hfov_deg is not None
        self.hfov_deg  = float(hfov_deg) if self.fov_known else PRIOR_HFOV_DEG

    def reset(self, frame_dt=None):
        """Clear all per-video state. frame_dt = stride / source_fps."""
        if frame_dt is not None:
            self.frame_dt = float(frame_dt)
        self.tracker.reset(frame_dt=self.frame_dt)
        self.frame_idx         = 0
        self._seg_ema          = None
        self._depth_ema        = None
        self._last_uncertainty = None
        self.camera            = None
        self.horizon           = None
        self.hood.reset()
        self.bev_renderer.reset()
        self.fcw.reset()

    @torch.no_grad()
    def process_frame(self, rgb_frame):
        img_tensor, resized = _preprocess(rgb_frame)
        img_tensor = img_tensor.to(self.device)
        crop = compute_crop(*rgb_frame.shape[:2], MODEL_H, MODEL_W)

        out = self.model(img_tensor) if self.model is not None else None

        # 'resized' is the (256, 512, 3) uint8 frame — SegFormer handles its own normalisation
        new_probs = self.segformer.predict(resized)   # (19, 256, 512) float32, CPU
        if self._seg_ema is None:
            self._seg_ema = new_probs
        else:
            # EMA still applied for temporal smoothing — eliminates flickering at boundaries
            self._seg_ema = (self._seg_alpha * new_probs
                            + (1 - self._seg_alpha) * self._seg_ema)
        seg_map = self._seg_ema.argmax(dim=0).numpy().astype(np.int64)

        if self.detector_kind == 'fcos':
            raw_dets = _decode_fcos(out['det_cls'], out['det_reg'], out['det_ctr'],
                                    round_boxes=False)
        else:
            # Full-resolution crop: small, distant objects need those pixels.
            src_crop = rgb_frame[crop.y0:crop.y0 + crop.crop_h, crop.x0:crop.x0 + crop.crop_w]
            # Down to the tracker's low threshold: low-confidence boxes only
            # keep existing tracks alive, they never start one.
            raw_dets = self.detector.detect(src_crop, (MODEL_H, MODEL_W),
                                            score_threshold=self.tracker.low_thresh)
        ego = [d['box'] for d in raw_dets if is_ego_vehicle(d['box'], MODEL_H, MODEL_W)]
        raw_dets = [d for d in raw_dets if not is_ego_vehicle(d['box'], MODEL_H, MODEL_W)]
        # The camera car's hood: rows at and below its top are the ego zone
        hood_row = self.hood.update(ego)
        ego_from = int(math.ceil(hood_row)) if hood_row is not None else MODEL_H
        if ego_from < MODEL_H:
            seg_map[ego_from:] = EGO_ZONE_LABEL      # not segmented, not road

        new_depth = self.depth.predict(resized)
        if 2 <= ego_from < MODEL_H:
            # MiDaS is normalised per frame; the hood, the nearest thing in view,
            # would set the scale. Normalise on the scene above it instead.
            lo, hi = float(new_depth[:ego_from].min()), float(new_depth[:ego_from].max())
            if hi > lo:
                new_depth = np.clip((new_depth - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)

        if self._depth_ema is None:
            self._depth_ema = new_depth
        else:
            self._depth_ema = (
                self._depth_alpha * new_depth
                + (1.0 - self._depth_alpha) * self._depth_ema
            )

        # MiDaS is relative inverse depth, normalised per frame: it is shown in
        # the depth panel but NOT used for metric range (see models/geometry.py).
        depth_map = self._depth_ema
        bev_grid  = None  # legacy key, kept for API compatibility

        # ── Metric range from ground-plane geometry ─────────────────────────
        if self.camera is None:
            self.camera  = CameraModel.from_prior(crop, self.hfov_deg, self.cam_height_m)
            # Joint fit of horizon and camera height from car boxes: without it a
            # wrong height prior biases range differently at each distance.
            self.horizon = HorizonEstimator(self.camera.horizon_v, self.cam_height_m,
                                            fit_height=self.fit_cam_height)
        confident = [d for d in raw_dets if d['confidence'] >= self.tracker.high_thresh]
        height_old, horizon_old = self.camera.height_m, self.camera.horizon_v
        self.camera.horizon_v = self.horizon.update(confident)
        self.camera.height_m  = self.horizon.height_m
        # Tracks hold ranges under the old calibration: convert, don't read it as motion
        self.tracker.apply_camera_change(self.camera.fy, height_old, horizon_old,
                                         self.camera.height_m, self.camera.horizon_v)

        for det in raw_dets:
            # Range to the nearest point, not to the lowest visible one
            off = contact_offset_m(det['class_name']) if self.contact_offset else 0.0
            wx, wz, sz, ok = self.camera.box_to_world(det['box'], offset_m=off)
            det['range_offset_m'] = off
            # False when the box bottom is not a fixed, visible ground point: the
            # tracker then takes no range from it (geometry.contact_visible)
            det['contact_visible'] = contact_visible(det['box'], hood_row)
            det['world_x']       = wx
            det['world_z']       = wz
            det['range_sigma']   = sz    # 1-sigma range error (m), grows ~ Z^2
            det['lateral_sigma'] = self.camera.lateral_sigma(
                wx, wz, sz, sigma_u_px=box_edge_sigma_px(det['box']))
            det['range_valid']   = ok    # False if box bottom is above the horizon

        # Confirmed tracks seen this frame. The tracker replaces box (Kalman-
        # smoothed, ints), class (majority vote) and world_x/world_z/range_sigma
        # (range Kalman filter), and adds velocity/velocity_sigma in m/s
        # relative to ego (negative = closing).
        tracked = self.tracker.update(raw_dets)

        for det in tracked:
            closing, sv = -det['velocity'], det['velocity_sigma']
            # TTC only when closing is fast and clearly above the noise
            det['ttc_s'] = (det['world_z'] / closing
                            if sv is not None and closing > max(0.5, sv) else None)
            # the same TTC from the box's expansion (no geometry), for the warning
            det['ttc_scale_s'] = scale_ttc(det)
            # 90% range interval, calibrated for a known FOV (models/intervals.py)
            det['range_interval_m'] = (range_interval(det['world_z'], det['class_name'])
                                       if self.fov_known and det.get('range_valid')
                                       and not det.get('range_is_bound') else None)

        fcw = self.fcw.update(tracked, t_s=self.frame_idx * self.frame_dt)

        trajectories = self.traj.predict_all_tracks(tracked, self.tracker,
                                                    frame_dt=self.frame_dt)

        if self.mc_dropout:
            if self.frame_idx % self._uncertainty_every == 0:
                unc, _                 = self.mc.compute(img_tensor)
                self._last_uncertainty = unc.numpy()
            uncertainty = self._last_uncertainty
            uncertainty_source = 'mc_dropout_custom_model'
        else:
            # Normalised predictive entropy of the displayed (EMA) segmentation:
            # 0 = one class certain, 1 = uniform over all 19. Fixed scale, so
            # values are comparable across frames and videos.
            p = self._seg_ema.clamp_min(1e-8)
            uncertainty = (-(p * p.log()).sum(0) / math.log(p.shape[0])).numpy().astype(np.float32)
            uncertainty[ego_from:] = 0.0       # the ego zone is not segmented
            uncertainty_source = 'segformer_entropy'

        summary = _get_scene_summary(tracked, seg_map, fcw)

        self.frame_idx += 1

        # Render BEV with stable road corridor + fresh vehicle overlays
        bev_rgb = self.bev_renderer.render(seg_map, tracked, trajectories,
                                           camera=self.camera)

        return {
            'rgb':           resized,
            'seg':           seg_map,
            'detections':    tracked,
            'depth':         depth_map,
            'bev_grid':      bev_grid,
            'bev_rgb':       bev_rgb,
            'trajectories':  trajectories,
            'uncertainty':   uncertainty,
            'uncertainty_source': uncertainty_source,
            'fcw':           fcw,
            'fov_known':     self.fov_known,
            'ego_row':       hood_row,
            'scene_summary': summary,
            'frame_idx':     self.frame_idx - 1,
            'horizon_v':     self.camera.horizon_v,
        }