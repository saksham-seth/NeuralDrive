"""
Object detector for the pipeline: D-FINE (Peng et al., ICLR 2025), loaded
through Hugging Face transformers. Default checkpoint:
ustc-community/dfine-medium-obj2coco (Apache-2.0), pretrained on Objects365
and fine-tuned on COCO (55.1 COCO AP).

Why it replaced the custom FCOS head: that head was trained on Cityscapes at
256x512 only, and on three frames from the sample clips it found 1 object where D-FINE
finds 33 (scratch comparison, 2026-12-21). Cityscapes-val numbers for both
come from scripts/evaluate.py.

Design notes
- Input: the pipeline's 2:1 crop at SOURCE resolution, squashed to 640x640.
  The model was trained on squashed 640x640 images, and on the sample clips
  this found more objects than an aspect-preserving 640x1280 input while
  running 1.6x faster.
- Output: float boxes in the 256x512 MODEL frame (the frame the camera model
  and every renderer use), so range is computed at sub-pixel precision before
  boxes are rounded for drawing.
- Classes: COCO -> the pipeline's 8 Cityscapes detection classes. COCO has no
  'rider': a cyclist is a 'person' plus a 'bicycle'.
"""

from __future__ import annotations

import importlib

import cv2
import numpy as np
import torch

from data.class_info import DET_CLASS_NAMES

DEFAULT_DETECTOR = 'ustc-community/dfine-medium-obj2coco'
DEFAULT_THRESHOLD = 0.5
INPUT_SIZE = (640, 640)   # (H, W) the checkpoints were trained at

# COCO label name -> pipeline class name (DET_CLASS_NAMES). Checkpoints spell
# COCO class 3 differently: the D-FINE obj2coco configs say 'motorbike' (VOC
# style), others 'motorcycle'. Until 2026-12-21 only 'motorcycle' was listed,
# so the pipeline never reported a motorcycle (Cityscapes AP50 0.0).
COCO_TO_PIPELINE = {
    'person': 'person', 'bicycle': 'bicycle', 'car': 'car',
    'motorcycle': 'motorcycle', 'motorbike': 'motorcycle',
    'bus': 'bus', 'train': 'train', 'truck': 'truck',
}


def label_map_from_config(id2label) -> dict:
    """Checkpoint label id -> pipeline class id. Raises if a pipeline class
    (other than 'rider', which COCO lacks) has no label in the checkpoint."""
    name_to_id = {n: i for i, n in enumerate(DET_CLASS_NAMES)}
    label_map = {int(k): name_to_id[COCO_TO_PIPELINE[v]]
                 for k, v in id2label.items() if v in COCO_TO_PIPELINE}
    missing = set(DET_CLASS_NAMES) - {'rider'} - {DET_CLASS_NAMES[i] for i in label_map.values()}
    if missing:
        raise ValueError(f"checkpoint has no label for pipeline classes {sorted(missing)}; "
                         f"add its spelling to COCO_TO_PIPELINE")
    return label_map

# Classes a detector confuses with each other: one physical object, one box.
CLASS_GROUP = {'car': 'vehicle', 'truck': 'vehicle', 'bus': 'vehicle', 'train': 'vehicle',
               'motorcycle': 'two_wheeler', 'bicycle': 'two_wheeler',
               'person': 'person', 'rider': 'person'}
DUPLICATE_IOU = 0.7


def _patch_mps_position_embeddings():
    """
    D-FINE / RT-DETR in transformers build their sinusoidal position
    embeddings in float64 on the input's device, and MPS has no float64. Build
    them on CPU instead and move the result over. It's a few KB, and the call
    is cached per feature-map size, so this costs nothing per frame.

    transformers >= 5.27 handles MPS itself (it falls back to float32 there)
    and reads `device.type`, so the shim must pass a torch.device, not a str.
    On those versions the shim is harmless: it still computes in float64.
    """
    cpu = torch.device('cpu')
    for modname in ('transformers.models.d_fine.modeling_d_fine',
                    'transformers.models.rt_detr_v2.modeling_rt_detr_v2',
                    'transformers.models.rt_detr.modeling_rt_detr'):
        try:
            mod = importlib.import_module(modname)
        except ImportError:
            continue
        orig = getattr(mod, 'build_2d_sinusoidal_position_embedding', None)
        if orig is None or getattr(orig, '_cpu_shim', False):
            continue

        def shim(*args, device=None, _orig=orig, **kwargs):
            out = _orig(*args, device=cpu, **kwargs)
            return out if device is None else out.to(device)

        shim._cpu_shim = True
        mod.build_2d_sinusoidal_position_embedding = shim


def _iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def to_pipeline_detections(boxes, scores, labels, label_map, out_h, out_w,
                           score_threshold=DEFAULT_THRESHOLD, max_detections=100,
                           duplicate_iou=DUPLICATE_IOU):
    """
    Pure post-processing step (unit-tested without model weights).

    boxes  : [N, 4] (x1, y1, x2, y2) already scaled to the (out_h, out_w) frame
    labels : [N] detector label ids; label_map: detector id -> pipeline class id
    Returns detection dicts sorted by confidence, boxes clipped to the frame.

    Duplicates are removed: transformers' DETR post-processing takes the top
    (query, class) pairs, so one query can come back as both 'car' and
    'truck' with the same box (on 394 of vid1's 422 frames). A box that
    overlaps a higher-scoring box of the same CLASS_GROUP above duplicate_iou
    is dropped.
    """
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    labels = np.asarray(labels).reshape(-1)
    order = np.argsort(-scores, kind='stable')
    dets = []
    for i in order:
        if scores[i] < score_threshold:
            break
        cls = label_map.get(int(labels[i]))
        if cls is None:
            continue
        x1, y1, x2, y2 = boxes[i]
        x1, x2 = float(np.clip(x1, 0, out_w)), float(np.clip(x2, 0, out_w))
        y1, y2 = float(np.clip(y1, 0, out_h)), float(np.clip(y2, 0, out_h))
        if x2 - x1 < 1 or y2 - y1 < 1:
            continue
        name = DET_CLASS_NAMES[cls]
        if any(CLASS_GROUP.get(d['class_name']) == CLASS_GROUP.get(name)
               and _iou(d['box'], (x1, y1, x2, y2)) > duplicate_iou for d in dets):
            continue
        dets.append({
            'box': [x1, y1, x2, y2],
            'class_id': cls,
            'class_name': name,
            'confidence': float(scores[i]),
        })
        if len(dets) >= max_detections:
            break
    return dets


def is_ego_vehicle(box, img_h, img_w, min_width_frac=0.6, max_center_offset_frac=0.15,
                   bottom_margin_frac=0.05):
    """
    True for a box that is almost certainly the camera car's own hood: it
    reaches the bottom 5% of the frame, spans most of the width, and is centred.
    Detectors trained on COCO happily call the hood a 'car' (0.9+ confidence
    on vid2 and vid3; on vid3 the box stops 2.5 px above the bottom edge),
    which would read as a vehicle at point-blank range.

    Why a real car can't trigger this: at 60% of the frame width, a 1.8 m wide
    car is under ~1.5 m away with the 90-deg prior, i.e. already a collision.
    """
    x1, y1, x2, y2 = box
    touches_bottom = y2 >= (1.0 - bottom_margin_frac) * img_h
    wide = (x2 - x1) >= min_width_frac * img_w
    centred = abs((x1 + x2) / 2 - img_w / 2) <= max_center_offset_frac * img_w
    return bool(touches_bottom and wide and centred)


class Detector:
    """
    detect(crop_rgb) -> list of detection dicts with float model-frame boxes.

    crop_rgb: the pipeline's 2:1 crop at any resolution (uint8 RGB). Pass the
    full-resolution crop: downscaling to 256x512 first would throw away the
    pixels that small, distant objects need.
    """

    def __init__(self, model_id=DEFAULT_DETECTOR, device=None,
                 score_threshold=DEFAULT_THRESHOLD, input_size=INPUT_SIZE):
        from transformers import AutoImageProcessor, AutoModelForObjectDetection

        self.device = device or torch.device('cpu')
        if self.device.type == 'mps':
            _patch_mps_position_embeddings()
        self.model_id = model_id
        self.score_threshold = score_threshold
        self.input_size = input_size
        self.processor = AutoImageProcessor.from_pretrained(model_id)
        self.model = AutoModelForObjectDetection.from_pretrained(model_id).to(self.device).eval()

        self.label_map = label_map_from_config(self.model.config.id2label)
        self._norm = None
        if getattr(self.processor, 'do_normalize', False):
            mean = torch.tensor(self.processor.image_mean, device=self.device).view(1, 3, 1, 1)
            std = torch.tensor(self.processor.image_std, device=self.device).view(1, 3, 1, 1)
            self._norm = (mean, std)
        print(f"Detector: {model_id} on {self.device}")

    @torch.no_grad()
    def detect(self, crop_rgb, out_size, score_threshold=None, max_detections=100):
        """out_size = (H, W) of the frame the boxes should be expressed in."""
        thr = self.score_threshold if score_threshold is None else score_threshold
        h, w = self.input_size
        x = cv2.resize(crop_rgb, (w, h), interpolation=cv2.INTER_AREA)
        t = torch.from_numpy(x).to(self.device).permute(2, 0, 1)[None].float().div_(255.0)
        if self._norm is not None:
            t = (t - self._norm[0]) / self._norm[1]
        out = self.model(pixel_values=t)
        r = self.processor.post_process_object_detection(
            out, threshold=thr, target_sizes=[tuple(out_size)])[0]
        return to_pipeline_detections(
            r['boxes'].cpu().numpy(), r['scores'].cpu().numpy(), r['labels'].cpu().numpy(),
            self.label_map, out_size[0], out_size[1],
            score_threshold=thr, max_detections=max_detections)
