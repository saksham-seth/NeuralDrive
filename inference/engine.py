import os
import numpy as np
from PIL import Image

import torch
import torch.nn.functional as F
from torchvision.ops import nms

from models.neuraldrive        import NeuralDrive
from models.depth_module       import DepthModule
from models.bev.projection     import BEVProjector
from models.prediction.tracker import IoUTracker
from models.prediction.trajectory import TrajectoryPredictor
from inference.mc_dropout      import MCDropout
from data.class_info           import DET_STRIDES, DET_CLASS_NAMES


# ImageNet normalisation constants
_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
_STD  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

MODEL_H = 256
MODEL_W = 512


def _preprocess(rgb_frame):
    """
    Resize a raw RGB frame to the model's input size and normalise it.

    rgb_frame : (H, W, 3) uint8 numpy array

    Returns
    -------
    img_tensor   : (1, 3, 256, 512) float32 tensor (NOT on device yet)
    resized_frame: (256, 512, 3) uint8 numpy array (for display)
    """
    pil      = Image.fromarray(rgb_frame).resize((MODEL_W, MODEL_H), Image.BILINEAR)
    resized  = np.array(pil, dtype=np.uint8)

    tensor   = torch.from_numpy(resized).float() / 255.0   # [H, W, 3]
    tensor   = tensor.permute(2, 0, 1)                      # [3, H, W]
    tensor   = (tensor - _MEAN) / _STD
    return tensor.unsqueeze(0), resized                     # [1, 3, H, W]


def _decode_fcos(cls_outs, reg_outs, ctr_outs,
                 strides=DET_STRIDES,
                 score_threshold=0.35,
                 nms_threshold=0.45):
    """
    Convert raw FCOS head outputs into bounding boxes.

    For each spatial location in each FPN level:
    - combined_score = sigmoid(class_logit) * sigmoid(centerness_logit)
    - If combined_score > threshold: decode the box from (l,t,r,b) distances
    - Apply NMS across all levels per class

    cls_outs : list of [1, 8, H_i, W_i] tensors
    reg_outs : list of [1, 4, H_i, W_i] tensors
    ctr_outs : list of [1, 1, H_i, W_i] tensors

    Returns list of dicts: [{'box': [x1,y1,x2,y2], 'class_id': int, 'confidence': float}]
    """
    all_boxes   = []
    all_scores  = []
    all_classes = []

    for cls_p, reg_p, ctr_p, stride in zip(cls_outs, reg_outs, ctr_outs, strides):
        # Remove batch dimension
        cls_p = cls_p.squeeze(0)   # [8, H, W]
        reg_p = reg_p.squeeze(0)   # [4, H, W]
        ctr_p = ctr_p.squeeze(0)   # [1, H, W]

        _, H, W = cls_p.shape

        # Combined score: class probability * centerness
        cls_scores = cls_p.sigmoid()          # [8, H, W]
        ctr_scores = ctr_p.sigmoid()          # [1, H, W]
        combined   = cls_scores * ctr_scores  # [8, H, W]

        # Best class and its score per location
        max_scores, class_ids = combined.max(dim=0)  # [H, W] each

        # Only keep locations above the threshold
        mask = max_scores > score_threshold
        if not mask.any():
            continue

        h_idx, w_idx = torch.where(mask)

        # Image-space centre of each location
        cx = w_idx.float() * stride + stride / 2.0
        cy = h_idx.float() * stride + stride / 2.0

        # Decode (l, t, r, b) into (x1, y1, x2, y2)
        l = reg_p[0, h_idx, w_idx]
        t = reg_p[1, h_idx, w_idx]
        r = reg_p[2, h_idx, w_idx]
        b = reg_p[3, h_idx, w_idx]

        x1 = (cx - l).clamp(min=0, max=MODEL_W)
        y1 = (cy - t).clamp(min=0, max=MODEL_H)
        x2 = (cx + r).clamp(min=0, max=MODEL_W)
        y2 = (cy + b).clamp(min=0, max=MODEL_H)

        # Filter out degenerate boxes
        valid = (x2 > x1 + 2) & (y2 > y1 + 2)
        if not valid.any():
            continue

        boxes   = torch.stack([x1, y1, x2, y2], dim=1)[valid]
        scores  = max_scores[h_idx, w_idx][valid]
        classes = class_ids[h_idx, w_idx][valid]

        all_boxes.append(boxes)
        all_scores.append(scores)
        all_classes.append(classes)

    if not all_boxes:
        return []

    all_boxes   = torch.cat(all_boxes,   dim=0)
    all_scores  = torch.cat(all_scores,  dim=0)
    all_classes = torch.cat(all_classes, dim=0)

    # Apply NMS class by class
    detections = []
    for cls_id in all_classes.unique():
        mask       = all_classes == cls_id
        cls_boxes  = all_boxes[mask].float()
        cls_scores = all_scores[mask].float()

        keep = nms(cls_boxes, cls_scores, nms_threshold)

        for i in keep:
            box = cls_boxes[i].tolist()
            detections.append({
                'box':        [int(box[0]), int(box[1]), int(box[2]), int(box[3])],
                'class_id':   int(cls_id),
                'class_name': DET_CLASS_NAMES[int(cls_id)],
                'confidence': float(cls_scores[i]),
            })

    return detections


def _compute_risk(uncertainty, detections):
    """
    Combine uncertainty and detected objects into a single risk score 0-100.

    High risk = many nearby objects AND/OR high model uncertainty in the
    path ahead. This is a heuristic, not a trained classifier, which is
    completely fine for a demo and easy to explain.
    """
    score = 0.0

    # Factor 1: uncertainty in the central region of the image
    # (the area directly ahead of the vehicle)
    if uncertainty is not None:
        H, W   = uncertainty.shape
        center = uncertainty[H // 2:, W // 4: 3 * W // 4]
        score += float(center.mean()) * 45.0  # max contribution: ~45

    # Factor 2: number of objects within 25m forward
    nearby = [d for d in detections if d.get('world_z', 999) < 25]
    score += min(35.0, len(nearby) * 8.0)

    # Factor 3: closest object's proximity
    if detections:
        min_z = min(d.get('world_z', 999) for d in detections)
        if min_z < 30:
            score += max(0.0, (30 - min_z) * 0.67)   # up to ~20 extra points

    return min(100.0, score)


class DriveEngine:
    """
    Main inference orchestrator.

    Call process_frame() with any RGB numpy array. Receive back a dict
    with every output from every module.
    """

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

        # --- Load model ---
        self.model = NeuralDrive().to(device)

        if checkpoint_path and os.path.exists(checkpoint_path):
            ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
            self.model.load_state_dict(ckpt['model_state_dict'], strict=False)
            print(f"Loaded checkpoint: {checkpoint_path}")
        else:
            print(f"WARNING: checkpoint not found at '{checkpoint_path}'. "
                  f"Using random weights (outputs will be meaningless).")

        self.model.eval()

        # --- Sub-modules ---
        self.depth   = DepthModule(device=device)
        self.bev     = BEVProjector()
        self.tracker = IoUTracker(iou_threshold=0.3, max_age=8)
        self.traj    = TrajectoryPredictor(n_hypotheses=5, n_future_steps=12, dt=0.5)
        self.mc      = MCDropout(self.model, T=20)

        # State
        self.frame_idx           = 0
        self._last_uncertainty   = None   # cached from last uncertainty compute
        self._uncertainty_every  = 5      # recompute every N frames

    def reset(self):
        """Call this before processing a new video."""
        self.tracker.reset()
        self.frame_idx         = 0
        self._last_uncertainty = None

    @torch.no_grad()
    def process_frame(self, rgb_frame):
        """
        Process one video frame through the full pipeline.

        rgb_frame : (H, W, 3) uint8 numpy array in RGB order

        Returns a dict with keys:
            rgb          : (256, 512, 3) uint8  — resized frame for display
            seg          : (256, 512) int64     — segmentation class map
            detections   : list of dicts        — boxes with track IDs and world positions
            depth        : (256, 512) float32   — depth map (1=near, 0=far)
            bev_grid     : (400, 320) uint8     — BEV occupancy grid
            bev_rgb      : (400, 320, 3) uint8  — coloured BEV image
            trajectories : dict {track_id: [K arrays (T,2)]}
            uncertainty  : (256, 512) float32 or None
            risk_score   : float 0-100
            frame_idx    : int
        """
        # ---- 1. Preprocess ----
        img_tensor, resized = _preprocess(rgb_frame)
        img_tensor = img_tensor.to(self.device)

        # ---- 2. Model forward pass (seg + det) ----
        out = self.model(img_tensor)

        seg_map = out['seg'].squeeze(0).argmax(dim=0).cpu().numpy().astype(np.int64)
        # seg_map: (256, 512) with values 0-18

        # ---- 3. Decode detection boxes ----
        raw_dets = _decode_fcos(
            out['det_cls'], out['det_reg'], out['det_ctr']
        )

        # ---- 4. Depth estimation ----
        depth_map = self.depth.predict(resized)
        # depth_map: (256, 512) float32, 1.0=near, 0.0=far

        # ---- 5. BEV projection ----
        # IMPORTANT: BEVProjector uses Z = depth * scale_m.
        # MiDaS: 1.0=near means Z should be SMALL for near objects.
        # So we pass (1 - depth) to make near objects have small Z.
        bev_depth = 1.0 - depth_map
        bev_grid  = self.bev.project(bev_depth, seg_map)
        bev_rgb   = self.bev.to_rgb(bev_grid)

        # ---- 6. Attach world positions to each detection ----
        for det in raw_dets:
            x1, y1, x2, y2 = det['box']
            # Use the centre-bottom of the bounding box as the ground contact point
            u_center   = (x1 + x2) / 2.0
            v_bottom   = float(y2)
            depth_val  = float(bev_depth[int(v_bottom) if int(v_bottom) < MODEL_H else MODEL_H - 1,
                                         int(u_center) if int(u_center) < MODEL_W else MODEL_W - 1])
            world_x, world_z, _, _ = self.bev.pixel_to_world(
                u_center, v_bottom, depth_val, MODEL_H, MODEL_W
            )
            det['world_x'] = world_x
            det['world_z'] = world_z

        # ---- 7. Tracker update ----
        tracked = self.tracker.update(raw_dets)

        # ---- 8. Trajectory prediction ----
        trajectories = self.traj.predict_all_tracks(tracked, self.tracker)

        # ---- 9. Uncertainty (every N frames to keep speed reasonable) ----
        if self.frame_idx % self._uncertainty_every == 0:
            unc, unc_seg = self.mc.compute(img_tensor)
            self._last_uncertainty = unc.numpy()   # (256, 512) float32

        uncertainty = self._last_uncertainty

        # ---- 10. Risk score ----
        unc_tensor = (torch.from_numpy(uncertainty) if uncertainty is not None else None)
        risk = _compute_risk(unc_tensor, tracked)

        self.frame_idx += 1

        return {
            'rgb':          resized,
            'seg':          seg_map,
            'detections':   tracked,
            'depth':        depth_map,
            'bev_grid':     bev_grid,
            'bev_rgb':      bev_rgb,
            'trajectories': trajectories,
            'uncertainty':  uncertainty,
            'risk_score':   risk,
            'frame_idx':    self.frame_idx - 1,
        }