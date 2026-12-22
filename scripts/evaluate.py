"""
Segmentation and detection on Cityscapes val, run exactly as the pipeline runs them.

Segmentation (19 classes, ignore 255), two protocols:
  standard : predictions upsampled to the full 1024x2048 label resolution
             (the protocol behind published Cityscapes numbers)
  legacy   : labels downsampled (nearest) to 256x512, as training/metrics.py did
             (the protocol behind the README's 58.5%)
Models:
  segformer_256x512   : SegFormer-B2 exactly as the pipeline runs it
  segformer_1024x2048 : SegFormer-B2 at native resolution (reference point for
                        NVIDIA's published ~81% single-scale number)
  custom_256x512      : our EfficientNet-B3+FPN seg head (checkpoint)

Detection: boxes from instance masks, COCO-style AP / AP50 / AP75, plus
recall by object size at each detector's operating threshold.
  fcos  : the legacy custom FCOS head at 256x512 (Cityscapes-trained)
  dfine : D-FINE-M (Objects365 -> COCO), the pipeline's detector, run on the
          full-resolution crop
Headline = 7 classes with rider merged into person: COCO detectors have no
'rider' class, so a cyclist is a 'person'. The strict 8-class AP is reported too.
Both detectors get the pipeline's ego-vehicle filter.

Usage:
  python scripts/evaluate.py --root data/cityscapes            # everything
  python scripts/evaluate.py --root data/cityscapes --limit 20 # smoke run
  python scripts/evaluate.py --skip segformer_1024x2048        # skip slow model
  python scripts/evaluate.py --detectors dfine                 # one detector only
Results: results/segmentation_detection/cityscapes_val.json and .md
"""

import argparse
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone

os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

from data.class_info import CLASS_NAMES, DET_CLASS_NAMES, LABEL_TO_TRAINID
from data.cityscapes import CityscapesDataset
from evaluation.metrics import ConfusionMatrix, DetectionEvaluator, recall_by_size
from inference.engine import MODEL_H, MODEL_W, DETECTION_CONFIDENCE, _decode_fcos, _preprocess
from models.detector import Detector, DEFAULT_THRESHOLD, is_ego_vehicle
from models.geometry import compute_crop
from models.neuraldrive import NeuralDrive

SEG_MODELS = ('segformer_256x512', 'segformer_1024x2048', 'custom_256x512')
DETECTORS = ('fcos', 'dfine')
OPERATING_THRESHOLD = {'fcos': DETECTION_CONFIDENCE, 'dfine': DEFAULT_THRESHOLD}

# rider -> person; everything else keeps its order
MERGED_NAMES = ['person', 'car', 'truck', 'bus', 'train', 'motorcycle', 'bicycle']
_TO_MERGED = np.array([MERGED_NAMES.index('person' if n == 'rider' else n) for n in DET_CLASS_NAMES])

_LUT = np.full(256, 255, dtype=np.uint8)
for raw, train in LABEL_TO_TRAINID.items():
    if raw >= 0:
        _LUT[raw] = train


def pick_device(name):
    if name != 'auto':
        return torch.device(name)
    if torch.backends.mps.is_available():
        return torch.device('mps')
    if torch.cuda.is_available():
        return torch.device('cuda')
    return torch.device('cpu')


def sync(device):
    if device.type == 'mps':
        torch.mps.synchronize()
    elif device.type == 'cuda':
        torch.cuda.synchronize()


class SegFormer:
    NAME = "nvidia/segformer-b2-finetuned-cityscapes-1024-1024"

    def __init__(self, device):
        from transformers import SegformerForSemanticSegmentation
        self.model = SegformerForSemanticSegmentation.from_pretrained(self.NAME).to(device).eval()
        self.device = device
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def logits(self, rgb_uint8):
        """rgb (H, W, 3) uint8 at the resolution to run at -> logits [1,19,H/4,W/4]."""
        x = torch.from_numpy(rgb_uint8).to(self.device).permute(2, 0, 1)[None].float() / 255.0
        return self.model(pixel_values=(x - self.mean) / self.std).logits


def upsample_argmax(logits, size):
    return F.interpolate(logits, size=size, mode='bilinear', align_corners=False).argmax(1)[0].cpu().numpy()


def to_markdown(res):
    L = []
    L.append(f"# Segmentation and detection: Cityscapes {res['split']} ({res['n_images']} images)\n")
    L.append(f"Run {res['timestamp']} on {res['device']} ({res['machine']}). "
             f"Checkpoint: `{res['checkpoint']}`."
             + "".join(f" Re-run {u['timestamp']}: {', '.join(u['rerun'])}." for u in res.get('updates', []))
             + "\n")
    if res.get('segmentation'):
        L.append("## Segmentation (19 classes)\n")
        L.append("| Model | mIoU (standard, full-res labels) | mIoU (legacy, 256x512 labels) | ms / image |")
        L.append("|---|---|---|---|")
        for name, r in res['segmentation'].items():
            L.append(f"| {name} | **{100*r['miou_standard']:.1f}** | {100*r['miou_legacy']:.1f} | {r['ms_per_image']:.0f} |")
        L.append("\nPer-class IoU (standard protocol):\n")
        names = list(res['segmentation'])
        L.append("| Class | " + " | ".join(names) + " |")
        L.append("|---|" + "---|" * len(names))
        for i, c in enumerate(CLASS_NAMES):
            row = []
            for n in names:
                v = res['segmentation'][n]['iou_standard'][i]
                row.append("n/a" if v is None else f"{100*v:.1f}")
            L.append(f"| {c} | " + " | ".join(row) + " |")
    if res.get('detection'):
        dets = res['detection']
        names = list(dets)
        L.append("\n## Detection (boxes in the 256x512 model frame)\n")
        L.append("| Detector | AP (7 cls) | AP50 | AP75 | AP (8 cls, strict) | ms / image |")
        L.append("|---|---|---|---|---|---|")
        for n, d in dets.items():
            m, r = d['merged'], d['strict_8class']
            L.append(f"| {n} | **{100*m['AP']:.1f}** | **{100*m['AP50']:.1f}** | {100*m['AP75']:.1f} "
                     f"| {100*r['AP']:.1f} | {d['ms_per_image']:.0f} |")
        L.append("\nPer-class AP50 (7 classes, rider merged into person):\n")
        L.append("| Class | GT boxes | " + " | ".join(names) + " |")
        L.append("|---|---|" + "---|" * len(names))
        for c in MERGED_NAMES:
            n_gt = dets[names[0]]['merged']['per_class'][c]['n_gt']
            row = []
            for n in names:
                v = dets[n]['merged']['per_class'][c]['AP50']
                row.append("n/a" if v is None else f"{100*v:.1f}")
            L.append(f"| {c} | {n_gt} | " + " | ".join(row) + " |")
        L.append("\nRecall at each detector's operating threshold, IoU >= 0.5, by GT box height:\n")
        L.append("| GT height | GT boxes | " + " | ".join(
            f"{n} (thr {dets[n]['operating_threshold']})" for n in names) + " |")
        L.append("|---|---|" + "---|" * len(names))
        for k in dets[names[0]]['recall_by_size']:
            n_gt = dets[names[0]]['recall_by_size'][k]['n_gt']
            row = []
            for n in names:
                v = dets[n]['recall_by_size'][k]['recall']
                row.append("n/a" if v is None else f"{100*v:.1f}%")
            L.append(f"| {k} | {n_gt} | " + " | ".join(row) + " |")
        L.append("\nGT boxes come from instance masks (visible extent), ignoring boxes under "
                 "8 px at full resolution, matching training. Crowd/group regions are not "
                 "treated as ignore, so AP is slightly pessimistic versus the official "
                 "instance-level protocol. FCOS was trained on Cityscapes train; D-FINE never "
                 "saw Cityscapes, so its numbers are zero-shot.")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', default='data/cityscapes')
    ap.add_argument('--split', default='val')
    ap.add_argument('--checkpoint', default='checkpoints/best_model.pt')
    ap.add_argument('--limit', type=int, default=None, help='only the first N images')
    ap.add_argument('--skip', nargs='*', default=[], choices=list(SEG_MODELS) + ['det'])
    ap.add_argument('--detectors', nargs='+', default=list(DETECTORS), choices=DETECTORS)
    ap.add_argument('--device', default='auto')
    ap.add_argument('--out', default='results/segmentation_detection')
    ap.add_argument('--update', action='store_true',
                    help='re-run only the models selected and keep the others from the existing results file')
    args = ap.parse_args()

    device = pick_device(args.device)
    ds = CityscapesDataset(args.root, split=args.split, transform=None, with_detections=False)
    samples = ds.samples[: args.limit] if args.limit else ds.samples
    seg_models = [m for m in SEG_MODELS if m not in args.skip]
    detectors = [] if 'det' in args.skip else list(args.detectors)

    segformer = SegFormer(device) if any(m.startswith('segformer') for m in seg_models) else None
    dfine = Detector(device=device) if 'dfine' in detectors else None
    custom = None
    if 'custom_256x512' in seg_models or 'fcos' in detectors:
        custom = NeuralDrive().to(device).eval()
        ckpt = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
        custom.load_state_dict(ckpt['model_state_dict'], strict=True)

    cms_std = {m: ConfusionMatrix() for m in seg_models}
    cms_leg = {m: ConfusionMatrix() for m in seg_models}
    times = {m: [] for m in seg_models + detectors}
    ev_strict = {d: DetectionEvaluator(DET_CLASS_NAMES, max_dets=100) for d in detectors}
    ev_merged = {d: DetectionEvaluator(MERGED_NAMES, max_dets=100) for d in detectors}
    merged_images = {d: [] for d in detectors}

    for img_path, label_path in tqdm(samples, desc=f"Cityscapes {args.split}"):
        rgb_full = np.array(Image.open(img_path).convert('RGB'))
        gt_full = _LUT[np.array(Image.open(label_path), dtype=np.uint8)]
        H, W = gt_full.shape
        gt_small = np.array(Image.fromarray(gt_full).resize((MODEL_W, MODEL_H), Image.NEAREST))
        tensor, rgb_small = _preprocess(rgb_full)   # exactly the pipeline's input
        tensor = tensor.to(device)

        custom_out = None
        for m in seg_models:
            t0 = time.perf_counter()
            if m == 'segformer_256x512':
                logits = segformer.logits(rgb_small)
            elif m == 'segformer_1024x2048':
                logits = segformer.logits(rgb_full)
            else:
                with torch.no_grad():
                    custom_out = custom(tensor)
                logits = custom_out['seg']
            pred_full = upsample_argmax(logits, (H, W))
            sync(device)
            times[m].append(time.perf_counter() - t0)
            cms_std[m].update(pred_full, gt_full)
            cms_leg[m].update(upsample_argmax(logits, (MODEL_H, MODEL_W)), gt_small)

        if detectors:
            gtb, gtc = ds._load_boxes(label_path)
            gtb = gtb * np.array([MODEL_W / W, MODEL_H / H, MODEL_W / W, MODEL_H / H])
            for name in detectors:
                t0 = time.perf_counter()
                if name == 'fcos':
                    with torch.no_grad():
                        out = custom(tensor)
                    dets = _decode_fcos(out['det_cls'], out['det_reg'], out['det_ctr'],
                                        score_threshold=0.05, round_boxes=False, max_detections=100)
                else:
                    c = compute_crop(H, W, MODEL_H, MODEL_W)
                    dets = dfine.detect(rgb_full[c.y0:c.y0 + c.crop_h, c.x0:c.x0 + c.crop_w],
                                        (MODEL_H, MODEL_W), score_threshold=0.01, max_detections=100)
                sync(device)
                times[name].append(time.perf_counter() - t0)
                dets = [d for d in dets if not is_ego_vehicle(d['box'], MODEL_H, MODEL_W)]
                pb = np.array([d['box'] for d in dets], dtype=np.float64).reshape(-1, 4)
                pc = np.array([d['class_id'] for d in dets], dtype=np.int64)
                ps = np.array([d['confidence'] for d in dets], dtype=np.float64)
                ev_strict[name].add_image(gtb, gtc, pb, pc, ps)
                ev_merged[name].add_image(gtb, _TO_MERGED[gtc], pb, _TO_MERGED[pc], ps)
                merged_images[name].append((gtb, _TO_MERGED[gtc], pb, _TO_MERGED[pc], ps))

    def ms(m):
        t = times[m][3:] if len(times[m]) > 6 else times[m]   # drop warm-up
        return 1000.0 * float(np.mean(t)) if t else float('nan')

    def nanlist(a):
        return [None if np.isnan(v) else float(v) for v in a]

    res = {
        'split': args.split, 'n_images': len(samples), 'device': str(device),
        'machine': platform.platform(), 'checkpoint': args.checkpoint,
        'timestamp': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'segmentation': {
            m: {'miou_standard': cms_std[m].miou(), 'miou_legacy': cms_leg[m].miou(),
                'pixel_acc_standard': cms_std[m].pixel_accuracy(),
                'iou_standard': nanlist(cms_std[m].iou()), 'iou_legacy': nanlist(cms_leg[m].iou()),
                'ms_per_image': ms(m)}
            for m in seg_models
        },
    }
    if detectors:
        res['detection'] = {
            name: {'merged': ev_merged[name].summary(),
                   'strict_8class': ev_strict[name].summary(),
                   'ms_per_image': ms(name),
                   'operating_threshold': OPERATING_THRESHOLD[name],
                   'recall_by_size': recall_by_size(merged_images[name], OPERATING_THRESHOLD[name])}
            for name in detectors
        }

    os.makedirs(args.out, exist_ok=True)
    stem = f"cityscapes_{args.split}" + (f"_first{args.limit}" if args.limit else "")
    path = os.path.join(args.out, stem + '.json')
    if args.update and os.path.exists(path):
        with open(path) as f:
            old = json.load(f)
        if old['n_images'] != res['n_images']:
            sys.exit(f"--update: {path} has {old['n_images']} images, this run {res['n_images']}")
        for section in ('segmentation', 'detection'):
            kept = {k: v for k, v in old.get(section, {}).items() if k not in res.get(section, {})}
            if kept or section in res:
                res[section] = {**kept, **res.get(section, {})}
        res['updates'] = old.get('updates', []) + [
            {'timestamp': res['timestamp'], 'rerun': seg_models + detectors}]
        res['timestamp'] = old['timestamp']
    with open(path, 'w') as f:
        json.dump(res, f, indent=2)
    md = to_markdown(res)
    with open(os.path.join(args.out, stem + '.md'), 'w') as f:
        f.write(md)
    print(md)


if __name__ == '__main__':
    main()
