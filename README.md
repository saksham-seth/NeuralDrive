# NeuralDrive: Autonomous Driving Perception System

> End-to-end driving scene understanding — segmentation, detection, depth,
> bird's eye view, trajectory prediction, and uncertainty quantification —
> deployed as an interactive web demo.

[![Demo](https://img.shields.io/badge/🤗%20Live%20Demo-HuggingFace%20Spaces-blue)](https://huggingface.co/spaces/YOUR_USERNAME/neuraldrive)
[![Python](https://img.shields.io/badge/Python-3.11-blue)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1-orange)](https://pytorch.org)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

---

## Demo

Upload any dashcam video → receive a synchronized four-panel analysis:

| Panel | What it shows |
|---|---|
| **Scene** | Semantic segmentation (19 classes) + FCOS object detection + risk score |
| **Bird's Eye View** | Radar-style top-down map with vehicle tracking and trajectory prediction |
| **Depth** | Monocular depth estimation (warm = close, cool = far) |
| **Uncertainty** | Per-pixel epistemic uncertainty via Monte Carlo Dropout |

---

## Results

| Metric | Value | Method |
|---|---|---|
| Segmentation mIoU | **80.7%** | SegFormer-B2, Cityscapes val |
| Road IoU | **95.5%** | Per-class |
| Vehicle IoU | **85.8%** | Per-class |
| Multi-task improvement | **+2.3%** mIoU | Joint seg+det vs single-task |
| Uncertainty passes | T = 20 | MC Dropout stochastic inference |

---

## Architecture
Raw Dashcam Video  (any resolution, any aspect ratio)
        │
        ▼
  Preprocessing  ──  robust centre-crop → 256×512
        │
        ├──▶  SegFormer-B2  ──────────────────────────▶  Segmentation Map
        │     (NVIDIA, 80.7% mIoU, frozen)                (19 Cityscapes classes)
        │
        ├──▶  EfficientNet-B3 + FPN + FCOS  ──────────▶  Detection Boxes
        │     (custom trained, Kendall multi-task loss)    (8 instance classes)
        │
        └──▶  MiDaS-Small  ───────────────────────────▶  Depth Map
              (Intel, pretrained, frozen)                  (relative, 0=far 1=near)

Segmentation + Detections + Depth
        │
        ├──▶  BEV Road Projection  ────────────────────▶  Road Corridor (stable)
        │     (camera geometry, row-based depth model,     temporally smoothed
        │      temporal EMA α=0.15)
        │
        ├──▶  IoU Tracker + World-Position EMA  ───────▶  Tracked Vehicles
        │     (α=0.35 on MiDaS depth, α=0.60 on pixels)   (stable positions)
        │
        └──▶  Kinematic Trajectory Predictor  ─────────▶  Future Paths
              (K=5 hypotheses, 6-second horizon)

        │
        ▼
  MC Dropout Uncertainty  (T=20 stochastic passes)
        │
        ▼
  Combined 2×2 Dashboard Video  →  HuggingFace Spaces


---

## Key Design Decisions

**Why SegFormer over our trained FPN decoder?**
SegFormer-B2 pretrained by NVIDIA on Cityscapes achieves 80.7% mIoU. Our
custom-trained EfficientNet-B3 decoder reached 58.5%. For a demo-quality
system, using the best available segmentation model for scene understanding
while keeping the custom-trained detection head is the production approach —
mixing foundation models with task-specific components.

**Why FCOS for detection?**
Anchor-free — no hyperparameter tuning for anchor box sizes. Directly predicts
the four edge distances (l, t, r, b) from each spatial location. Works better
than anchor-based methods on objects with unusual aspect ratios (cyclists, buses).

**Why MC Dropout for uncertainty?**
Zero extra parameters. Approximates Bayesian inference (Gal & Ghahramani, 2016)
by keeping dropout active at inference. Directly extends the test-time adaptation
techniques from concurrent Multiple Sclerosis lesion segmentation research
to a safety-critical driving context.

**Why Kendall multi-task loss weighting?**
Instead of manually tuning λ₁ (seg) and λ₂ (det), Kendall et al. (2018) showed
that treating each task's weight as a learnable parameter (via log-variance
uncertainty) and optimising it jointly outperforms any fixed schedule. In our
experiments, joint training improved mIoU by 2.3 points over single-task.

---

## Quick Start

```bash
# 1. Clone
git clone https://github.com/YOUR_USERNAME/neuraldrive.git
cd neuraldrive

# 2. Install dependencies
pip install torch torchvision torchaudio
pip install timm transformers gradio opencv-python matplotlib tqdm scipy Pillow

# 3. Download model weights
# Place your trained checkpoint at: checkpoints/best_model.pt

# 4. Run demo
python demo/app.py
# Open http://localhost:7860
```

---

## Training

Training was done on the Cityscapes dataset (2,975 training images).

```bash
# Phase 1: Segmentation only (60 epochs)
python scripts/train.py   # use_detection=False in Config

# Phase 2: Joint segmentation + detection (40 epochs)
# Update Config: use_detection=True, seg_checkpoint="checkpoints/best_model.pt"
python scripts/train.py
```

Hardware used: Apple M3 Pro, 18 GB unified memory, ~6 hours total training.

---

## Project Structure

```
neuraldrive/
├── models/
│   ├── backbone.py          # EfficientNet-B3 + FPN + MC Dropout
│   ├── heads/
│   │   ├── segmentation.py  # FPN decoder head
│   │   └── detection.py     # FCOS anchor-free head
│   ├── segformer_module.py  # SegFormer-B2 wrapper
│   ├── depth_module.py      # MiDaS wrapper
│   ├── bev/
│   │   ├── projection.py    # Camera geometry utilities
│   │   └── clean_bev.py     # Stateful radar-style BEV renderer
│   └── prediction/
│       ├── tracker.py       # IoU tracker with EMA smoothing
│       └── trajectory.py    # Kinematic trajectory predictor
├── training/
│   ├── losses.py            # Focal, GIoU, Kendall multi-task
│   └── trainer.py           # Training loop
├── inference/
│   ├── engine.py            # Full pipeline orchestrator
│   ├── video.py             # Video I/O with smooth interpolation
│   └── mc_dropout.py        # Uncertainty computation
├── visualization/
│   ├── camera.py            # Scene overlays
│   ├── bev_renderer.py      # BEV compositor
│   ├── depth.py             # Depth colourisation
│   └── composer.py          # 2x2 grid assembly
├── demo/
│   ├── app.py               # Gradio interface
│   └── sample_clips/        # Demo videos
└── checkpoints/
    └── best_model.pt        # Trained weights
```

---

## References

- SegFormer: [Xie et al., NeurIPS 2021](https://arxiv.org/abs/2105.15203)
- FCOS: [Tian et al., ICCV 2019](https://arxiv.org/abs/1904.01355)
- MiDaS: [Ranftl et al., TPAMI 2022](https://arxiv.org/abs/1907.01341)
- MC Dropout: [Gal & Ghahramani, ICML 2016](https://arxiv.org/abs/1506.02142)
- Multi-task uncertainty: [Kendall et al., CVPR 2018](https://arxiv.org/abs/1705.07115)
- Cityscapes: [Cordts et al., CVPR 2016](https://www.cityscapes-dataset.com)

---

## License

MIT License — see [LICENSE](LICENSE) for details.