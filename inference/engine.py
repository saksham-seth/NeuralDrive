import math
import os
import numpy as np
from PIL import Image

import torch
from torchvision.ops import nms

from models.neuraldrive          import NeuralDrive
from models.depth_module         import DepthModule
from models.bev.clean_bev        import CleanBEVRenderer
from models.geometry             import compute_crop, hood_outline, EGO_ZONE_LABEL
from models.detector             import Detector, DEFAULT_DETECTOR
from models.prediction.trajectory import TrajectoryPredictor
from models.segformer_module import SegFormerModule
from inference.mc_dropout        import MCDropout
from data.class_info             import DET_STRIDES, DET_CLASS_NAMES
from inference.pipeline          import MIN_SCORE, WarningPipeline, hood_row, measure_bend

os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'

MODEL_H = 256
MODEL_W = 512
DETECTION_CONFIDENCE = 0.38   # operating threshold of the legacy FCOS head only

_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
_STD  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def to_model_frame(rgb_frame):
    """
    Any dashcam frame -> the 256x512 RGB model frame: crop to 2:1 first (keep
    the bottom of tall frames, centre wide ones), then resize. Cropping, not
    stretching, keeps the geometry the models learned. The crop math lives in
    models.geometry.compute_crop, shared with the camera model.
    """
    H, W = rgb_frame.shape[:2]
    c = compute_crop(H, W, MODEL_H, MODEL_W)
    rgb_frame = rgb_frame[c.y0:c.y0 + c.crop_h, c.x0:c.x0 + c.crop_w]
    pil = Image.fromarray(rgb_frame).resize((MODEL_W, MODEL_H), Image.BILINEAR)
    return np.array(pil, dtype=np.uint8)


def _preprocess(rgb_frame):
    """(normalised input tensor, 256x512 uint8 model frame) for any dashcam frame."""
    resized = to_model_frame(rgb_frame)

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

    return ", ".join(parts) + f". {fcw['level'].capitalize()}."


def _near_end(inverse_depth, ego):
    """The inverse depth that counts as near: the 98th percentile off the camera's own car."""
    return float(np.percentile(inverse_depth if ego is None else inverse_depth[~ego], 98))


class DriveEngine(WarningPipeline):
    """The networks (detector, segmentation, depth), the warning pipeline they
    feed, and what the dashboard's panels need."""

    def __init__(self, checkpoint_path=None, device=None, hfov_deg=None, cam_height_m=1.35,
                 mc_dropout=False, detector='dfine', fit_cam_height=True,
                 contact_offset=True):
        """
        hfov_deg, cam_height_m, fit_cam_height, contact_offset: see WarningPipeline
        mc_dropout   : False (default) -> uncertainty panel = predictive entropy
                       of the SegFormer segmentation that is actually displayed.
                       True -> legacy MC-dropout of the custom model's seg head
                       (a DIFFERENT model from the one on screen; ablation only).
        detector     : 'dfine' (default, models/detector.py), 'fcos' (the legacy
                       custom head, Cityscapes-trained; ablation), or any
                       Hugging Face object-detection model id.
        checkpoint_path is only needed for detector='fcos' or mc_dropout=True.
        """
        super().__init__(hfov_deg, cam_height_m, fit_cam_height, contact_offset)
        self.mc_dropout   = mc_dropout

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
        self.traj    = TrajectoryPredictor(n_hypotheses=5, n_future_steps=12, dt=0.5)
        self.bev_renderer = CleanBEVRenderer()
        self.mc      = MCDropout(self.model, T=10) if mc_dropout else None
        self.segformer = SegFormerModule(device)

        self._seg_ema           = None
        self._seg_alpha         = 0.55     # EMA weight for new frame
        self._last_uncertainty  = None
        self._uncertainty_every = 2
        self._depth_scale = None
        self._depth = None
        self._depth_held = False
        self._depth_alpha = 0.6

    def reset(self, frame_dt=None, depth_scale=None, **ahead):
        """Clear all per-video state (WarningPipeline.reset). ahead and depth_scale
        come from look_ahead."""
        super().reset(frame_dt, **ahead)
        self._seg_ema          = None
        self._depth_scale      = depth_scale
        self._depth            = None
        self._depth_held       = False
        self._last_uncertainty = None
        self.bev_renderer.reset()

    def _steady_depth(self, inverse, ego):
        """
        The depth view, 0 to 1. The network's scale jumps from frame to frame, which
        would make the whole view flicker, so each frame is matched to the one shown
        before it. The scale is drawn slowly to where the nearest part of the road is
        white; not the hood, which is nearer still. A frame that is far off the last
        one hardly counts until the next one confirms it: now and then the network
        gets a single frame wrong.
        """
        near = _near_end(inverse, ego)
        if self._depth is None:
            scale = self._depth_scale or near
        else:
            both = (self._depth > 0.05) & (self._depth < 0.98) & (inverse > 0)
            both = both if ego is None else both & ~ego
            scale = np.median(inverse[both] / self._depth[both]) ** 0.95 * max(near, 1e-6) ** 0.05 if both.any() else near
        depth = np.clip(inverse / max(scale, 1e-6), 0.0, 1.0).astype(np.float32)
        if self._depth is None:
            self._depth = depth
            return depth
        off = np.abs(depth - self._depth)
        self._depth_held = not self._depth_held and float((off if ego is None else off[~ego]).mean()) > 0.07
        alpha = 0.1 if self._depth_held else self._depth_alpha
        self._depth = alpha * depth + (1.0 - alpha) * self._depth
        return self._depth

    @torch.no_grad()
    def look_ahead(self, frames):
        """What a few frames spread over a video (RGB) tell before it is analysed:
        the arguments of reset() besides frame_dt."""
        if self.detector_kind == 'fcos':
            return {}
        dets = [self._detect(f) for f in frames]
        depths = [self.depth.predict(to_model_frame(f)) for f in frames]
        row = hood_row(dets)
        outline = hood_outline(np.median(depths, axis=0), row) if row is not None else None
        self.outline = outline
        zone = self.ego_zone(row)
        return {'bend': measure_bend(frames, dets), 'preview': dets, 'outline': outline,
                'depth_scale': float(np.median([_near_end(d, zone) for d in depths]))}

    def _detect(self, rgb_frame):
        # Full-resolution crop: small, distant objects need those pixels.
        crop = compute_crop(*rgb_frame.shape[:2], MODEL_H, MODEL_W)
        src_crop = rgb_frame[crop.y0:crop.y0 + crop.crop_h, crop.x0:crop.x0 + crop.crop_w]
        return self.detector.detect(src_crop, (MODEL_H, MODEL_W), score_threshold=MIN_SCORE)

    @torch.no_grad()
    def perceive(self, rgb_frame, resized, fcos_out=None, labels_only=False):
        """The networks the warning needs, on one frame: raw detections (scores
        down to MIN_SCORE) and segmentation probabilities
        (19, 256, 512), or with labels_only the label map alone (faster).
        resized = to_model_frame(rgb_frame)."""
        # SegFormer handles its own normalisation
        probs = self.segformer.labels(resized) if labels_only else self.segformer.predict(resized)
        if self.detector_kind == 'fcos':
            dets = _decode_fcos(fcos_out['det_cls'], fcos_out['det_reg'], fcos_out['det_ctr'],
                                round_boxes=False)
        else:
            dets = self._detect(rgb_frame)
        return dets, probs

    @torch.no_grad()
    def process_frame(self, rgb_frame):
        img_tensor, resized = _preprocess(rgb_frame)
        img_tensor = img_tensor.to(self.device)

        out = self.model(img_tensor) if self.model is not None else None

        raw_dets, new_probs = self.perceive(rgb_frame, resized, out)
        if self._seg_ema is None:
            self._seg_ema = new_probs
        else:
            # EMA still applied for temporal smoothing — eliminates flickering at boundaries
            self._seg_ema = (self._seg_alpha * new_probs
                            + (1 - self._seg_alpha) * self._seg_ema)
        seg_map = self._seg_ema.argmax(dim=0).numpy().astype(np.int64)
        seg_now = new_probs.argmax(dim=0).numpy()     # this frame's, for the contact test

        tracked, fcw, row = self.track_frame(raw_dets, seg_now, *rgb_frame.shape[:2])
        ego = self.ego_zone(row)
        if ego is not None:
            seg_map[ego] = EGO_ZONE_LABEL      # not segmented, not road

        # Relative inverse depth: shown, but NOT used for metric range (see models/geometry.py)
        depth_map = self._steady_depth(self.depth.predict(resized), ego)

        trajectories = self.traj.predict_all_tracks(tracked, self.tracker,
                                                    frame_dt=self.frame_dt)

        if self.mc_dropout:
            if (self.frame_idx - 1) % self._uncertainty_every == 0:    # already counted
                unc, _                 = self.mc.compute(img_tensor)
                self._last_uncertainty = unc.numpy()
            uncertainty = self._last_uncertainty
            uncertainty_source = 'mc_dropout_custom_model'
        else:
            # Normalised predictive entropy of this frame's segmentation: 0 = one
            # class certain, 1 = uniform over all 19. Fixed scale, so values are
            # comparable across frames and videos. Not of the averaged one, which
            # is unsure of every place a car has just left.
            p = new_probs.clamp_min(1e-8)
            uncertainty = (-(p * p.log()).sum(0) / math.log(p.shape[0])).numpy().astype(np.float32)
            if ego is not None:
                uncertainty[ego] = 0.0         # the ego zone is not segmented
            uncertainty_source = 'segformer_entropy'

        summary = _get_scene_summary(tracked, seg_map, fcw)

        # Render BEV with stable road corridor + fresh vehicle overlays
        bev_rgb = self.bev_renderer.render(seg_map, tracked, trajectories,
                                           camera=self.camera)

        return {
            'rgb':           resized,
            'seg':           seg_map,
            'detections':    tracked,
            'depth':         depth_map,
            'bev_rgb':       bev_rgb,
            'trajectories':  trajectories,
            'uncertainty':   uncertainty,
            'uncertainty_source': uncertainty_source,
            'fcw':           fcw,
            'fov_known':     self.fov_known,
            'ego_row':       row,
            'outline':       self.outline,
            'scene_summary': summary,
            'frame_idx':     self.frame_idx - 1,
            'horizon_v':     self.camera.horizon_v,
            'camera':        {'f': self.camera.fy, 'cx': self.camera.cx, 'cy': self.camera.cy,
                              'horizon_v': self.camera.horizon_v, 'height_m': self.camera.height_m,
                              'tilt': self.camera.tilt, 'bend': self.camera.bend,
                              'height_known': self.horizon.height_known},
        }
