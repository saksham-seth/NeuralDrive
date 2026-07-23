import os
import numpy as np
from PIL import Image

import torch
import torch.nn.functional as F
from torchvision.ops import nms

from models.neuraldrive          import NeuralDrive
from models.depth_module         import DepthModule
from models.bev.projection       import BEVProjector
from models.bev.clean_bev import CleanBEVRenderer
from models.prediction.tracker   import IoUTracker
from models.prediction.trajectory import TrajectoryPredictor
from models.segformer_module import SegFormerModule
from inference.mc_dropout        import MCDropout
from data.class_info             import DET_STRIDES, DET_CLASS_NAMES

os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'

MODEL_H = 256
MODEL_W = 512
DETECTION_CONFIDENCE = 0.38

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
    target_ar = MODEL_W / MODEL_H   # 2.0

    current_ar = W / H
    if current_ar > target_ar + 0.05:
        # Wider than 2:1 (uncommon): crop sides equally
        new_w = int(H * target_ar)
        x0    = (W - new_w) // 2
        rgb_frame = rgb_frame[:, x0:x0 + new_w]
    elif current_ar < target_ar - 0.05:
        # Taller than 2:1 (portrait phone, 4:3 GoPro, etc):
        # Keep the BOTTOM portion — road is always there
        new_h = int(W / target_ar)
        y0    = H - new_h
        rgb_frame = rgb_frame[max(0, y0):, :]

    pil     = Image.fromarray(rgb_frame).resize((MODEL_W, MODEL_H), Image.BILINEAR)
    resized = np.array(pil, dtype=np.uint8)

    tensor = torch.from_numpy(resized).float() / 255.0
    tensor = tensor.permute(2, 0, 1)
    tensor = (tensor - _MEAN) / _STD
    return tensor.unsqueeze(0), resized


def _decode_fcos(cls_outs, reg_outs, ctr_outs,
                 strides=DET_STRIDES,
                 score_threshold=DETECTION_CONFIDENCE,
                 nms_threshold=0.45):
    """Convert raw FCOS model output to bounding boxes. Unchanged from step 9."""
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
                'box':        [int(v) for v in box],
                'class_id':   int(cls_id),
                'class_name': DET_CLASS_NAMES[int(cls_id)],
                'confidence': float(all_scores[mask][i]),
            })
    return detections


def _compute_risk(uncertainty, detections):
    """
    Calibrated risk score: 0-100.

    Calibration targets:
    - Empty highway, no close vehicles: 0-8%
    - Normal city driving with visible cars: 10-25%
    - Vehicle within 15m: 30-55%
    - Vehicle within 8m (emergency braking territory): 60%+

    The key fix from before: only count uncertainty ABOVE a trained-model
    baseline of 0.28. Well-trained scenes naturally have ~0.22-0.26 mean
    uncertainty, so we don't penalize for that.
    """
    score = 0.0

    if uncertainty is not None:
        H, W   = uncertainty.shape
        center = uncertainty[H // 3:, W // 4 : 3 * W // 4]
        above  = max(0.0, float(center.mean()) - 0.28)
        score += above * 65.0

    close = [d for d in detections
             if 2.0 < d.get('world_z', 999) < 28.0
             and abs(d.get('world_x', 999)) < 6.0]
    score += min(30.0, len(close) * 10.0)

    valid_z = [d['world_z'] for d in detections if 2.0 < d.get('world_z', 999) < 50]
    if valid_z:
        min_z = min(valid_z)
        if min_z < 12.0:
            score += (12.0 - min_z) * 3.0

    return min(100.0, max(0.0, score))


def _estimate_lane_position(seg_map):
    """
    Use road segmentation to detect if ego is drifting left or right.
    Looks at the lower 30% of the image where road is most reliably segmented.
    Returns (offset, status_string).
    """
    H, W     = seg_map.shape
    lower    = seg_map[int(H * 0.70):, :]
    road_px  = (lower == 0)

    if road_px.sum() < 200:
        return 0.0, "NO LANE DATA"

    road_cols = np.where(road_px.any(axis=0))[0]
    if len(road_cols) < 15:
        return 0.0, "NO LANE DATA"

    road_center = float(road_cols.mean())
    offset      = (road_center - W / 2.0) / (W / 2.0)

    if abs(offset) < 0.12:
        return offset, "LANE CENTERED"
    elif offset > 0.12:
        return offset, "DRIFTING RIGHT"
    else:
        return offset, "DRIFTING LEFT"


def _get_scene_summary(detections, seg_map, risk_score):
    """One-sentence human-readable description of the current scene."""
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

    fwd = [d for d in detections if 2.0 < d.get('world_z', 999) < 60]
    if fwd:
        nearest = min(fwd, key=lambda d: d['world_z'])
        nz      = nearest['world_z']
        label   = "safe" if nz > 20 else "caution" if nz > 10 else "DANGER"
        parts.append(f"nearest {nz:.0f} m [{label}]")

    risk_str = "LOW RISK" if risk_score < 25 else "CAUTION" if risk_score < 55 else "HIGH RISK"
    return "  ·  ".join(parts) + f"  ·  {risk_str}"


class DriveEngine:

    def __init__(self, checkpoint_path, device=None):
        
        if device is None:
            if torch.backends.mps.is_available():
                device = torch.device("mps")
            elif torch.cuda.is_available():
                device = torch.device("cuda")
            else:
                device = torch.device("cpu")
        self.device = device
        print(f"DriveEngine on {device}")

        self.model = NeuralDrive().to(device)
        if checkpoint_path and os.path.exists(checkpoint_path):
            ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
            self.model.load_state_dict(ckpt['model_state_dict'], strict=False)
            print(f"Loaded checkpoint: {checkpoint_path}")
        else:
            print(f"WARNING: checkpoint not found at '{checkpoint_path}'")
        self.model.eval()

        self.depth   = DepthModule(device=device)
        self.bev     = BEVProjector()
        self.tracker = IoUTracker(iou_threshold=0.3, max_age=8)
        self.traj    = TrajectoryPredictor(n_hypotheses=5, n_future_steps=12, dt=0.5)
        self.bev_renderer = CleanBEVRenderer()
        self.mc      = MCDropout(self.model, T=10)
        self.segformer = SegFormerModule(device)

        self._seg_ema           = None
        self._seg_alpha         = 0.55     # EMA weight for new frame
        self._last_uncertainty  = None
        self._uncertainty_every = 2
        self.frame_idx          = 0
        self._depth_ema = None
        self._depth_alpha = 0.35

    def reset(self):
        self.tracker.reset()
        self.frame_idx         = 0
        self._seg_ema          = None
        self._last_uncertainty = None
        self.bev_renderer.reset()

    @torch.no_grad()
    def process_frame(self, rgb_frame):
        img_tensor, resized = _preprocess(rgb_frame)
        img_tensor = img_tensor.to(self.device)

        out = self.model(img_tensor)

        # 'resized' is the (256, 512, 3) uint8 frame — SegFormer handles its own normalisation
        new_probs = self.segformer.predict(resized)   # (19, 256, 512) float32, CPU
        if self._seg_ema is None:
            self._seg_ema = new_probs
        else:
            # EMA still applied for temporal smoothing — eliminates flickering at boundaries
            self._seg_ema = (self._seg_alpha * new_probs
                            + (1 - self._seg_alpha) * self._seg_ema)
        seg_map = self._seg_ema.argmax(dim=0).numpy().astype(np.int64)

        raw_dets  = _decode_fcos(out['det_cls'], out['det_reg'], out['det_ctr'])
        new_depth = self.depth.predict(resized)

        if self._depth_ema is None:
            self._depth_ema = new_depth
        else:
            self._depth_ema = (
                self._depth_alpha * new_depth
                + (1.0 - self._depth_alpha) * self._depth_ema
            )

        depth_map = self._depth_ema


        # Depth inversion (near=high, far=low) for pixel_to_world() below
        bev_depth = depth_map
        bev_grid  = None  # not used

        # Render the full BEV here in the engine so CleanBEVRenderer can keep state
        # across frames and apply temporal smoothing to the road corridor.
        # vehicles/trajectories are only available after tracking (see below),
        # so we call bev_renderer.render() AFTER the tracker and trajectory steps.


        for det in raw_dets:
            x1, y1, x2, y2 = det['box']
            u  = (x1 + x2) / 2.0
            v  = min(float(y2), MODEL_H - 1)

            x = min(max(int(u), 0), MODEL_W - 1)
            y = min(max(int(v), 0), MODEL_H - 1)

            patch = bev_depth[
                max(0, y - 2):min(MODEL_H, y + 1),
                max(0, x - 3):min(MODEL_W, x + 4)
            ]

            d = float(np.median(patch))
            wx, wz, _, _ = self.bev.pixel_to_world(u, v, d, MODEL_H, MODEL_W)
            det['world_x'] = wx
            det['world_z'] = wz

        tracked = self.tracker.update(raw_dets)

        for det in tracked:
            det['velocity'] = self.tracker.get_velocity(det['track_id'])

        trajectories = self.traj.predict_all_tracks(tracked, self.tracker)

        if self.frame_idx % self._uncertainty_every == 0:
            unc, _              = self.mc.compute(img_tensor)
            self._last_uncertainty = unc.numpy()
        uncertainty = self._last_uncertainty

        lane_offset, lane_status = _estimate_lane_position(seg_map)

        unc_t = (torch.from_numpy(uncertainty)
                 if uncertainty is not None else None)
        risk  = _compute_risk(unc_t, tracked)

        summary = _get_scene_summary(tracked, seg_map, risk)

        self.frame_idx += 1

        # Render BEV with stable road corridor + fresh vehicle overlays
        bev_rgb = self.bev_renderer.render(seg_map, tracked, trajectories)

        return {
            'rgb':           resized,
            'seg':           seg_map,
            'detections':    tracked,
            'depth':         depth_map,
            'bev_grid':      bev_grid,
            'bev_rgb':       bev_rgb,
            'trajectories':  trajectories,
            'uncertainty':   uncertainty,
            'risk_score':    risk,
            'lane_status':   lane_status,
            'lane_offset':   lane_offset,
            'scene_summary': summary,
            'frame_idx':     self.frame_idx - 1,
        }