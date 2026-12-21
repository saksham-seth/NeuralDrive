# NeuralDrive

**Geometry-grounded perception from a single, uncalibrated dashcam.** NeuralDrive
detects and tracks road users, estimates their metric range and time-to-collision
from ground-plane geometry, and renders a four-panel dashboard: scene, bird's-eye
view, depth, and segmentation confidence.

[![tests](https://github.com/saksham-seth/Self-Driving/actions/workflows/tests.yml/badge.svg)](https://github.com/saksham-seth/Self-Driving/actions/workflows/tests.yml)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](pyproject.toml)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

> **Status: rewrite in progress, Phase 0 (honest baseline).** The goal is a forward-collision
> warning that works from any dashcam: detect → track → metric distance → time-to-collision,
> each part measured on a public benchmark, with uncertainty intervals checked against
> ground truth. Plan and audit: [`docs/ROADMAP.md`](docs/ROADMAP.md). Numbers below are
> either measured and reproducible, or marked *pending*.

![NeuralDrive dashboard on a suburban clip](docs/assets/dashboard_vid3.jpg)

| Panel | What it shows |
|---|---|
| **Scene** (top left) | SegFormer-B2 segmentation, D-FINE detections with track IDs, ground-plane range |
| **Bird's-eye view** (top right) | Tracked objects in metric ego coordinates, drivable corridor, constant-velocity trajectories |
| **Depth** (bottom left) | MiDaS-small *relative* inverse depth, for visualisation only (no metric meaning) |
| **Segmentation entropy** (bottom right) | Normalised per-pixel predictive entropy of the displayed segmentation (0 = certain, 1 = uniform) |

---

## How range works

A monocular network cannot recover metric scale on its own, so range comes from geometry
(the Mobileye forward-collision approach, [Stein et al. 2003](https://ieeexplore.ieee.org/document/1212895)).
For an object standing on a flat road, the image row of its contact point `y_b` gives

```
Z = f · h_cam / (y_b − v_horizon)          X = (u − c_x) · Z / f
σ_Z ≈ Z² · σ_v / (f · h_cam)                (error grows quadratically with range)
```

- **Horizon** `v_horizon` is self-calibrated online from car boxes ([Hoiem et al. 2006](https://dhoiem.cs.illinois.edu/projects/pop/)):
  a car of known height `H` with pixel height `h_px` votes `v = y_b − h_px · h_cam / H`. The focal
  length cancels, so no intrinsics are needed for this step. The estimator uses box heights, not
  widths, because dashcam boxes often include the side of the car.
- **Prior** for focal length and camera height: 90° horizontal FOV, 1.35 m (`DriveEngine(hfov_deg, cam_height_m)`).
  A wrong prior scales every range by the same factor, so ordering and time-to-collision
  (`TTC = Z / closing speed`) are unaffected.
- **Tracking:** greedy IoU tracker; velocity is a least-squares fit over the last ≤12 positions,
  in m/s using the true sampling interval.

The geometry is unit-tested against synthetic projections ([`tests/test_geometry.py`](tests/test_geometry.py)):
range recovery from 3 m to 60 m, monotonicity, horizon recovery from a wrong prior, units.

## Results

| What | Value | Protocol | Status |
|---|---|---|---|
| Custom EfficientNet-B3 + FPN segmentation | 58.5% mIoU | Cityscapes val, labels downsampled to 256×512 (training-time metric) | from checkpoint; re-measuring |
| SegFormer-B2 as run in the pipeline (256×512) | *pending* | Cityscapes val, 19 classes, full-resolution labels | `scripts/evaluate.py` |
| D-FINE-M detector (zero-shot) vs legacy FCOS head | *pending* | COCO AP against instance-mask boxes, Cityscapes val, 7 classes (rider → person) | `scripts/evaluate.py` |
| Distance error by range bin | *pending* | KITTI object labels (true 3D positions), ground-truth and detected boxes | Phase 2 |
| Coverage of distance / TTC intervals | *pending* | split conformal calibration on KITTI, held-out sequences | Phase 3 |
| Throughput | 0.22 s / frame | end to end, 1080p input, Apple M3 Pro (MPS) | measured |

NVIDIA reports about 81% mIoU for SegFormer-B2 at 1024×1024. The pipeline runs it at 256×512,
so expect a lower number; the evaluation script measures both resolutions.

## Known limitations

These are tracked in [`docs/ROADMAP.md`](docs/ROADMAP.md).

- **Detection.** The detector is D-FINE-M (Objects365 → COCO), used zero-shot. On the sample
  clips (three test frames) it finds 33 objects where the earlier Cityscapes-trained FCOS head found 1, but it has
  not been fine-tuned on dashcam data, and COCO has no "rider" class (cyclists are a person
  plus a bicycle). The ego hood is detected as a car; a geometric filter removes it.
- **Flat-road assumption.** Pitch changes (braking, hills) shift the true horizon; the online
  estimate lags. Boxes cut off by the image border give only an upper bound on range.
- **Camera prior.** Absolute range is only as good as the FOV and mounting-height prior until
  intrinsics are estimated per video.
- **Ego hood** is not masked in the segmentation and is often labelled as road.
- **Risk score** is a hand-tuned rule over range and object count and has not been validated.
  It is slated for replacement by calibrated TTC-based risk. (A scene-type label and a
  "lane status" computed from the road mask's centroid were removed for the same reason.)
- **Trajectories** use constant velocity in the ego frame, with no ego-motion compensation.
- **Demo state.** The Gradio app shares one engine across requests (Gradio queues them one
  at a time by default).

---

## Quick start

```bash
git clone https://github.com/saksham-seth/Self-Driving.git
cd Self-Driving
pip install -e ".[demo]"          # core + Gradio demo
python demo/app.py                # http://localhost:7860
```

SegFormer-B2 and MiDaS-small download from the Hugging Face Hub on first run. The trained
checkpoint is `checkpoints/best_model.pt`.

Python API:

```python
from inference.engine import DriveEngine
engine = DriveEngine("checkpoints/best_model.pt", hfov_deg=90, cam_height_m=1.35)
engine.reset(frame_dt=1/10)                 # once per video: seconds between processed frames
result = engine.process_frame(rgb_frame)    # H×W×3 uint8 RGB
for d in result["detections"]:
    print(d["class_name"], d["world_z"], d["range_sigma"], d["velocity"], d["ttc_s"])
```

## Evaluation

Download `gtFine_trainvaltest.zip` and `leftImg8bit_trainvaltest.zip` from
[cityscapes-dataset.com](https://www.cityscapes-dataset.com/downloads/) into `data/cityscapes/`, then:

```bash
python scripts/evaluate.py --root data/cityscapes --limit 20   # smoke run
python scripts/evaluate.py --root data/cityscapes              # full val, writes results/phase0/
```

Segmentation uses a dataset-level confusion matrix (19 classes, ignore 255). Detection uses COCO-style AP
(IoU 0.50:0.95, 101-point interpolation). Both are unit-tested in [`tests/test_metrics.py`](tests/test_metrics.py).

## Training

The custom model was trained on Cityscapes `train` (2,975 images) at 256×512, in two stages,
on an Apple M3 Pro:

```bash
python scripts/train.py   # stage 1: segmentation only (training/config.py: use_detection=False)
python scripts/train.py   # stage 2: joint seg + FCOS (use_detection=True, seg_checkpoint=...)
```

The joint loss uses learned task weights ([Kendall et al. 2018](https://arxiv.org/abs/1705.07115)).

## Tests

```bash
pip install -e ".[demo,platform,dev]"
pytest
```

## Project structure

```
models/
  detector.py               D-FINE detector wrapper, COCO → pipeline classes, ego-hood filter
  backbone.py, heads/       custom EfficientNet-B3 + FPN, seg head, FCOS head (trained here; ablation)
  segformer_module.py       SegFormer-B2 wrapper (displayed segmentation)
  depth_module.py           MiDaS-small wrapper (visualisation only)
  geometry.py               crop model, camera model, ground-plane ranging, horizon estimator
  bev/clean_bev.py          bird's-eye-view renderer
  prediction/               IoU tracker, constant-velocity trajectories
inference/                  engine (per-frame pipeline), video I/O, MC dropout (ablation)
evaluation/metrics.py       mIoU and COCO AP
visualization/              panel renderers and 2×2 composer
training/, data/            Cityscapes training
platform/                   FastAPI + Celery + Postgres service (side project, own README)
demo/app.py                 Gradio app
scripts/                    evaluate, train, precompute demos, manual smoke scripts
docs/ROADMAP.md             audit, related work, plan
```

## References

- SegFormer: [Xie et al., NeurIPS 2021](https://arxiv.org/abs/2105.15203)
- D-FINE: [Peng et al., ICLR 2025](https://arxiv.org/abs/2410.13842)
- FCOS: [Tian et al., ICCV 2019](https://arxiv.org/abs/1904.01355)
- MiDaS: [Ranftl et al., TPAMI 2022](https://arxiv.org/abs/1907.01341)
- Monocular range for FCW: [Stein, Mano & Shashua, IV 2003](https://ieeexplore.ieee.org/document/1212895)
- Putting objects in perspective: [Hoiem, Efros & Hebert, CVPR 2006](https://dhoiem.cs.illinois.edu/projects/pop/)
- Multi-task loss weighting: [Kendall, Gal & Cipolla, CVPR 2018](https://arxiv.org/abs/1705.07115)
- Cityscapes: [Cordts et al., CVPR 2016](https://www.cityscapes-dataset.com)

## License

Code: MIT, see [LICENSE](LICENSE). SegFormer weights are under NVIDIA's non-commercial
license; Cityscapes is subject to its own terms of use.
