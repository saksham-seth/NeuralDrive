# NeuralDrive

**Geometry-grounded perception from a single, uncalibrated dashcam.** NeuralDrive
detects and tracks road users, estimates their metric range and time-to-collision
from ground-plane geometry, and renders a four-panel dashboard: scene, bird's-eye
view, depth, and segmentation confidence.

[![tests](https://github.com/saksham-seth/NeuralDrive/actions/workflows/tests.yml/badge.svg)](https://github.com/saksham-seth/NeuralDrive/actions/workflows/tests.yml)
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
| **Bird's-eye view** (top right) | Tracked objects in metric ego coordinates, drivable corridor, trajectories rolled out from each track's Kalman state |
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

- **Horizon and camera height** are self-calibrated online from car boxes
  ([Hoiem et al. 2006](https://dhoiem.cs.illinois.edu/projects/pop/)). A car of height `H` with
  box height `h_px` satisfies `y_b = v_horizon + h_cam · h_px / H`, so a robust (Theil–Sen) line
  through many cars gives the horizon as the intercept and the camera height as the slope. The
  focal length cancels. Fitting the height matters: with the height fixed at a wrong prior, range
  is biased differently at each distance (on synthetic KITTI with the true FOV: −14% under 10 m,
  +9% beyond 40 m), while the joint fit leaves 1–2% at every distance.
- **Prior:** only the focal length is left, from an assumed 90° horizontal FOV
  (`DriveEngine(hfov_deg)`). A wrong FOV scales every range by the same factor (on KITTI's
  81° camera, about −14%), so ordering is unaffected.
- **Tracking:** ByteTrack-style association ([Zhang et al. 2022](https://arxiv.org/abs/2110.06864))
  with buffered IoU for small, distant boxes ([Yang et al. 2023](https://arxiv.org/abs/2211.14317)),
  a Kalman filter on each box, and a second Kalman filter on each object's ground-plane position.
  That filter's measurement noise is the geometry's own `σ_Z`, it down-weights outliers (a box
  bottom hidden by the hood), and it gives closing speed with an uncertainty, in m/s.
  `TTC = Z / closing speed` is shown only when closing exceeds 0.5 m/s and its 1σ uncertainty.

The geometry is unit-tested against synthetic projections ([`tests/test_geometry.py`](tests/test_geometry.py),
[`tests/test_kitti.py`](tests/test_kitti.py)): range recovery from 3 m to 70 m, monotonicity, joint
recovery of horizon and camera height from wrong priors, and exact range recovery for synthetic
KITTI objects under true calibration.

## Results

| What | Value | Protocol | Status |
|---|---|---|---|
| Custom EfficientNet-B3 + FPN segmentation | 58.5% mIoU | Cityscapes val, labels downsampled to 256×512 (training-time metric) | from checkpoint; re-measuring |
| SegFormer-B2 as run in the pipeline (256×512) | *pending* | Cityscapes val, 19 classes, full-resolution labels | `scripts/evaluate.py` |
| D-FINE-M detector (zero-shot) vs legacy FCOS head | *pending* | COCO AP against instance-mask boxes, Cityscapes val, 7 classes (rider → person) | `scripts/evaluate.py` |
| Distance error by range bin | *pending* | KITTI object labels (true 3D positions), ground-truth and detected boxes, 5 camera set-ups | `scripts/evaluate_kitti.py` |
| Coverage of distance / TTC intervals | *pending* | split conformal calibration on KITTI, held-out sequences | Phase 3 |
| Throughput | 0.22 s / frame | end to end, 1080p input, Apple M3 Pro (MPS) | measured |

NVIDIA reports about 81% mIoU for SegFormer-B2 at 1024×1024. The pipeline runs it at 256×512,
so expect a lower number; the evaluation script measures both resolutions.

**Tracking on the sample clips.** These clips have no tracking ground truth, so these are proxies
for fragmentation and noise, not accuracy (`scripts/tracking_report.py`; 80 processed frames per
clip, as in the demo). The old tracker (greedy IoU, EMA) run on the same detections gave 100, 107
and 49 IDs with mean track lifetimes of 1.4, 0.5 and 2.1 s.

| Clip | Track IDs | Mean track lifetime | Tracks ≥ 2 s | Range-filter NIS, mean (ideal 2) |
|---|---|---|---|---|
| vid1 (highway, 6 Hz) | 41 | 3.8 s | 37% | 2.2 |
| vid2 (highway, hood in view, 8 Hz) | 23 | 3.0 s | 43% | 15.7 (hood hides close cars' wheels) |
| vid3 (suburban, 7.5 Hz) | 22 | 5.5 s | 82% | 1.9 |

## Known limitations

These are tracked in [`docs/ROADMAP.md`](docs/ROADMAP.md).

- **Detection.** The detector is D-FINE-M (Objects365 → COCO), used zero-shot. On the sample
  clips (three test frames) it finds 33 objects where the earlier Cityscapes-trained FCOS head found 1, but it has
  not been fine-tuned on dashcam data, and COCO has no "rider" class (cyclists are a person
  plus a bicycle). The ego hood is detected as a car; a geometric filter removes it.
  The same vehicle can come back as both "car" and "truck"; duplicates within a class group
  are removed (32% of raw detections on the sample clips were such duplicates).
- **Flat-road assumption.** Pitch changes (braking, hills) shift the true horizon; the online
  estimate lags. Boxes cut off by the image border give only an upper bound on range.
- **Camera prior.** Absolute range is only as good as the FOV prior (a constant scale error)
  and the assumed mean car height of 1.55 m. The on-screen ±σ covers box noise only, not this
  calibration error, so it is too narrow on an uncalibrated camera; Phase 3 measures coverage.
- **Ego hood** is not masked. Segmentation labels it road, and on vid2 it hides the bottom of
  close cars, so their range is wrong; the range filter only limits how far one bad frame moves it.
- **Risk score** is a hand-tuned rule over range and object count and has not been validated.
  It is slated for replacement by calibrated TTC-based risk. (A scene-type label and a
  "lane status" computed from the road mask's centroid were removed for the same reason.)
- **Tracking** is tuned and checked on three unlabelled clips (fragmentation and filter
  consistency), not scored against tracking ground truth.
- **Trajectories** use constant velocity in the ego frame, with no ego-motion compensation.
- **Demo state.** The Gradio app shares one engine, so requests run one at a time
  (`concurrency_limit=1` plus a lock).

---

## Quick start

```bash
git clone https://github.com/saksham-seth/NeuralDrive.git
cd NeuralDrive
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

**Distance (KITTI).** From the [KITTI object benchmark](https://www.cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=3d)
(free account), download the left colour images, training labels and calibration files and unzip
them so that `data/kitti/training/{image_2,label_2,calib}/` exist, then:

```bash
python scripts/evaluate_kitti.py --root data/kitti --limit 500   # smoke run
python scripts/evaluate_kitti.py --root data/kitti               # all 7,481 training frames, writes results/phase2/
```

Ground truth is the distance to each object's nearest bottom corner, which is what box-bottom
ranging measures (the rear bumper of a car ahead), not the 3D-box centre.

**Tracking proxies:** `python scripts/tracking_report.py [clip.mp4 ...]` writes `results/tracking/`.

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
  prediction/               ByteTrack-style tracker with box and range Kalman filters, trajectories
inference/                  engine (per-frame pipeline), video I/O, MC dropout (ablation)
evaluation/                 mIoU and COCO AP (metrics.py), KITTI range evaluation (kitti.py)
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
- ByteTrack: [Zhang et al., ECCV 2022](https://arxiv.org/abs/2110.06864)
- C-BIoU tracker: [Yang et al., WACV 2023](https://arxiv.org/abs/2211.14317)
- KITTI: [Geiger, Lenz & Urtasun, CVPR 2012](https://www.cvlibs.net/datasets/kitti/)
- Multi-task loss weighting: [Kendall, Gal & Cipolla, CVPR 2018](https://arxiv.org/abs/1705.07115)
- Cityscapes: [Cordts et al., CVPR 2016](https://www.cityscapes-dataset.com)

## License

Code: MIT, see [LICENSE](LICENSE). SegFormer weights are under NVIDIA's non-commercial
license; Cityscapes is subject to its own terms of use.
