# NeuralDrive

**Geometry-grounded forward-collision warning from a single, uncalibrated dashcam.**
NeuralDrive detects and tracks road users, estimates their metric range and
time-to-collision from ground-plane geometry, warns when the object ahead is closing
fast, and renders a four-panel dashboard: scene, bird's-eye view, depth, and
segmentation confidence.

[![tests](https://github.com/saksham-seth/NeuralDrive/actions/workflows/tests.yml/badge.svg)](https://github.com/saksham-seth/NeuralDrive/actions/workflows/tests.yml)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](pyproject.toml)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

> **Status.** The goal is a forward-collision warning that works from any dashcam:
> detect → track → metric distance → time-to-collision, each part measured on a public
> benchmark, with uncertainty intervals checked against ground truth. All of it is measured:
> detection and distance end to end, time to collision and the warning with labelled boxes in
> place of the detector (the KITTI tracking images were not used). Left: hosting the demo as a
> Hugging Face Space. Plan, audit and history: [`docs/ROADMAP.md`](docs/ROADMAP.md). Every
> number below is measured, and the text next to each table names the script that reproduces it.

![NeuralDrive dashboard on a highway clip: a collision warning, TTC 2.5 s, for a slower car 25 m ahead](docs/assets/dashboard_vid2_warning.jpg)

*vid2, 4.3 s in: closing at about 13 m/s on a slower car, the time to collision reaches 2.5 s and the warning comes on (red border).*

**At a glance** (details and scripts under [Results](#results)):
- **Distance from one uncalibrated camera:** 4.4–15.2% median error on KITTI by range (labelled
  boxes, camera self-calibrated per drive); 7.3–17.5% end to end with the detector on Cityscapes 3D.
- **90% distance intervals that hold on unseen cameras:** 90.9% coverage on new cities, 95.9% on
  new KITTI drives.
- **Time to collision from two cues that must agree:** 9% / 12% / 17% median error at true TTC
  0–2 / 2–4 / 4–8 s on KITTI tracking, with no camera calibration needed.
- **The warning:** 23 of 26 ground-truth episodes, 5 false warnings in 13.3 minutes (11 with
  detector-like box noise).

| Panel | What it shows |
|---|---|
| **Scene** (top left) | SegFormer-B2 segmentation, D-FINE detections with track IDs, ground-plane range, the forward-collision warning (badge; red border while warning) |
| **Bird's-eye view** (top right) | Tracked objects in metric ego coordinates, drivable corridor, trajectories rolled out from each track's Kalman state |
| **Depth** (bottom left) | MiDaS-small *relative* inverse depth, for visualisation only (no metric meaning) |
| **Segmentation entropy** (bottom right) | Normalised per-pixel predictive entropy of the displayed segmentation (0 = certain, 1 = uniform) |

---

## Pipeline

![Pipeline: detector, ground-plane range, tracker, two time-to-collision cues and the warning, each with what it was measured on](docs/assets/architecture.png)

Drawn by [`scripts/make_architecture_figure.py`](scripts/make_architecture_figure.py) (also as
[SVG](docs/assets/architecture.svg)). Segmentation and depth feed the display only; distance and
time to collision come from the detector's boxes and the camera geometry.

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
  focal length cancels. Run on each KITTI drive as a video, it lands a median 1.4 px (in the
  256-row frame) and 9 cm from the road plane fitted to that drive's 3D labels; the worst tenth of
  drives, those with few cars, are off by 7.6 px and 33 cm. Fitting the height matters: with it
  fixed at a wrong prior, the horizon lands 6.4 px off and range is biased differently at each
  distance (−23% under 10 m, 0% beyond 40 m).
- **Contact offset.** A detector boxes what it can see, and the bottom of that box is the lowest
  visible point (tyre contact, bumper underside), which lies behind the nearest corner. So the
  range is shortened by a fixed distance per class, fitted on Cityscapes 3D train: 0.69 m for
  cars, 1.04 m for trucks, 1.56 m for buses, 0.24–0.28 m for two-wheelers, none for pedestrians.
- **Prior:** only the focal length is left. Unless the FOV is given (`DriveEngine(hfov_deg=...)`,
  or the field in the demo), it comes from an assumed 90° horizontal FOV. A wrong FOV scales
  every range by the same factor: −13% on KITTI's 81.5° lens, −55% on Cityscapes' 48.7° lens.
  Ordering is unaffected, and so is time-to-collision (range and closing speed scale together),
  but absolute range is only as good as this number, so distance intervals are shown only when
  the FOV is given.
- **Tracking:** ByteTrack-style association ([Zhang et al. 2022](https://arxiv.org/abs/2110.06864))
  with buffered IoU for small, distant boxes ([Yang et al. 2023](https://arxiv.org/abs/2211.14317)),
  a Kalman filter on each box, and a second Kalman filter on each object's ground-plane position.
  That filter's measurement noise is the geometry's own `σ_Z`, it down-weights outliers, and it
  gives closing speed with an uncertainty, in m/s. It takes no range from a box whose bottom is
  not a visible ground point: cut by an image side, the frame's bottom or the camera car's hood,
  or ending on a wall, fence, pole, hedge, person or bicycle in the segmentation, which hides the
  wheels. An object never seen otherwise shows its range as an upper bound ("<4m").
  `TTC = Z / closing speed` is shown only when closing exceeds 0.5 m/s and its 1σ uncertainty.

## How the warning works

[`inference/fcw.py`](inference/fcw.py). Each frame, the warning is about one object: the tracked
object in the ego lane (centre within 1.8 m of the camera axis) with the shortest time to
collision. Its level is *warning* at TTC ≤ 2.5 s and *caution* at ≤ 4 s, held for 1 s so it does
not flicker. These thresholds are a design choice, not fitted to anything.

- **Two TTCs that must agree.** One from the range filter (range / closing speed), one from the
  box's growth: box height goes as 1/range, so `h / (dh/dt)` is the same TTC with no horizon,
  camera height or focal length in it (the scale-change cue single-camera FCW has long used).
  It comes from a small Kalman filter on `K/h`, which falls linearly at a constant closing speed;
  filtering `h` itself lags (+25% at 3 s on a synthetic approach). The warning uses the later
  of the two TTCs, and only when the box is growing by 2σ or more.
- **Why.** With range rate alone, the first version warned in 36%, 45% and 25% of the sample
  clips' frames. On vid1 the warnings came from boxes about 5 px tall, 20–60 m ahead, whose
  ground-plane range swings by metres between frames while the boxes do not grow. On vid2, range
  rate read a real approach as more urgent than box growth did (TTC 1.5 s against 2.5 s), and a
  tracking bug, since fixed, put a car from far to the left in the lane. On vid3, a parked car
  cut by the image edge (below). With both cues, at 10 Hz, vid1 (highway) never warns.
  vid2 gives a caution, then a 1.2 s warning at TTC 2.5 s, as the car closes from 75 m to 20 m
  on a slower car at about 13 m/s. vid3 stays clear: the cars queued at the end of the street,
  27–33 m ahead, read TTC 4.5–6 s as the car slows towards them (at 7.5 Hz they gave a 2 s
  caution). These clips have no ground truth: that reading is by eye.
- **Boxes cut by the image side** are never in the lane unless they cover the image centre: the
  part in view is nearer the middle, so a parked car being passed slid "into" the lane as the
  image edge cut it.
- **What it does not know.** The lane is a straight 3.6 m corridor, so an oncoming car on a bend
  can count as in path. Velocities are relative to the ego car, which is what TTC needs.

![vid2 from 2.2 s to 6.8 s: caution, then the warning with a red border as the car closes on a slower car, then caution again](docs/assets/warning_vid2.gif)

*vid2, 2.2–6.8 s: caution, then the warning (red border) while closing on a slower car.*

The geometry is unit-tested against synthetic projections ([`tests/test_geometry.py`](tests/test_geometry.py),
[`tests/test_kitti.py`](tests/test_kitti.py)): range recovery from 3 m to 70 m, monotonicity, joint
recovery of horizon and camera height from wrong priors, and exact range recovery for synthetic
KITTI objects under true calibration.

## Results

| What | Value | Protocol | Status |
|---|---|---|---|
| SegFormer-B2 as run in the pipeline (256×512) | 64.2% mIoU | Cityscapes val (500 images), 19 classes, predictions upsampled to full-resolution labels | measured |
| SegFormer-B2 at native resolution (reference) | 79.9% mIoU | as above, 1024×2048 input (NVIDIA reports about 81%) | measured |
| Custom EfficientNet-B3 + FPN segmentation (trained here) | 58.5% mIoU | as above, 256×512 | measured |
| D-FINE-M detector, zero-shot | 31.4 AP / 47.9 AP50 | COCO-style AP against instance-mask boxes, Cityscapes val, 7 classes (rider → person) | measured |
| Legacy FCOS head (trained on Cityscapes) | 8.6 AP / 19.0 AP50 | as above | measured |
| Vehicle distance error, true FOV + self-calibration | 4.4% / 5.8% / 8.2% / 15.2% | median relative error at 0–10 / 10–20 / 20–40 / 40+ m; KITTI, 13,749 vehicles, ground-truth boxes, calibrated per drive (table below) | measured |
| Same, end to end: D-FINE's own boxes, a second camera | 7.6% / 7.3% / 12.4% / 17.5% | Cityscapes 3D val, 1,470 vehicles, D-FINE boxes matched at IoU ≥ 0.5 (95% found), true FOV (table below) | measured |
| Same, with the demo's 90° FOV guess | −13% (KITTI), −55% (Cityscapes) | a constant scale per camera | measured |
| Coverage of 90% distance intervals (vehicles) | 90.9% on new Cityscapes cities (79–94% per city); 95.9% on new KITTI drives | split conformal on two cameras (KITTI ground-truth boxes, Cityscapes 3D train with D-FINE boxes), true FOV ([`results/phase3/range_intervals.md`](results/phase3/range_intervals.md)) | measured; on screen when the FOV is given |
| Time-to-collision error (vehicles) | 9% / 12% / 17% | median relative error of the warning's TTC at true TTC 0–2 / 2–4 / 4–8 s; KITTI tracking, 21 drives, label boxes, any calibration (table below) | measured |
| Collision warning vs the same rule on ground truth | 23 of 26 episodes; 5 false in 13.3 min (11 with box noise) | KITTI tracking, warning at TTC ≤ 2.5 s, objects within 1.8 m of the camera axis (table below) | measured |
| Throughput | 0.22 s / frame | end to end, 1080p input, Apple M3 Pro (MPS) | measured |

**Distance on KITTI.** All 7,481 training frames; 13,749 vehicles (KITTI "moderate": box ≥ 25 px,
at most partly occluded, ≤ 30% truncated) inside the pipeline's 2:1 crop. The 2D boxes are the
ground-truth labels, so this measures the geometry, not the detector. Ground truth is the distance
to each vehicle's nearest bottom corner. Self-calibration runs per drive (141 drives, each as a
video, using the devkit's frame-to-drive mapping), as the demo runs per clip. Cells: median relative
error (median bias). `scripts/evaluate_kitti.py`; full tables and pedestrians in
[`results/phase2/kitti_training.md`](results/phase2/kitti_training.md).

| Calibration | 0–10 m | 10–20 m | 20–40 m | 40+ m |
|---|---|---|---|---|
| Oracle: true focal length, road plane fitted to each drive's 3D labels | 3.8% (+2%) | 4.9% (+1%) | 7.0% (+1%) | 10.8% (+2%) |
| **True focal length, self-calibrated from car boxes** | **4.4% (0%)** | **5.8% (0%)** | **8.2% (+1%)** | **15.2% (+6%)** |
| True focal length, camera assumed level at 1.65 m | 4.9% (+1%) | 7.0% (−1%) | 12.4% (−3%) | 17.8% (−9%) |
| Demo default: 90° FOV guess, self-calibrated | 14.3% (−14%) | 13.8% (−14%) | 14.0% (−13%) | 16.4% (−9%) |
| 90° FOV guess, horizon-only calibration (the previous method) | 22.8% (−23%) | 19.8% (−20%) | 15.7% (−12%) | 20.3% (0%) |
| 90° FOV guess, no calibration | 21.4% (−21%) | 16.2% (−16%) | 13.7% (−1%) | 32.6% (+28%) |

- Self-calibration from car boxes comes within about a point of the oracle under 40 m and four
  points beyond, where a wrong horizon costs most. What the oracle leaves is the flat-road model
  itself (local slopes), and it grows with distance as the geometry predicts.
- The unknown focal length is the one error box geometry cannot fix: with the FOV guessed, every
  range is scaled by the same −13%. Giving the true FOV removes it.
- KITTI's cameras are tilted between −1.1° and +0.3° against the road, depending on the recording
  day, so even the true calibration does worse than self-calibration if it assumes a level camera.
- Pedestrians (2,810): 5.3% / 10.3% / 15.2% / 32.3% with true FOV and self-calibration. They stand
  about 0.2 m above the road surface the vehicles sit on (pavements), and drives full of
  pedestrians tend to have few cars to calibrate from.
- The box-noise σ the tracker uses is not an interval: under the oracle it covers 36% of vehicles at
  1σ (68% if calibrated). The calibrated intervals below replace it for display.

**Distance on a second camera, end to end (Cityscapes 3D).** Cityscapes' camera is not KITTI's: a
48.7° lens, 1.2 m high, pitched 2–3° down, in other cities. The [Cityscapes 3D](https://arxiv.org/abs/2006.07864)
labels give vehicle 3D boxes on the 500 validation images; 1,470 vehicles pass the same moderate
filter. The only thing fitted on Cityscapes is the contact offset, on the training split.
`scripts/evaluate_cityscapes3d.py`; [`results/phase2/cityscapes3d_val.md`](results/phase2/cityscapes3d_val.md).

| Boxes and calibration | 0–10 m | 10–20 m | 20–40 m | 40+ m |
|---|---|---|---|---|
| Ground-truth full boxes (the projected 3D box), Cityscapes' own calibration | 5.4% (−2%) | 7.5% (−3%) | 12.3% (−5%) | 22.0% (−9%) |
| Ground-truth visible boxes, same calibration, no offset | 7.1% (+7%) | 6.8% (+2%) | 12.2% (−2%) | 21.4% (−5%) |
| Ground-truth visible boxes, same calibration, contact offset | 5.5% (−1%) | 7.4% (−2%) | 12.7% (−4%) | 22.3% (−7%) |
| D-FINE boxes, true FOV, self-calibrated from the detections, no offset | 14.6% (+15%) | 10.5% (+9%) | 12.7% (+6%) | 18.2% (+3%) |
| **D-FINE boxes, true FOV, self-calibrated, contact offset (the pipeline)** | **7.6% (+6%)** | **7.3% (+3%)** | **12.4% (+3%)** | **17.5% (+1%)** |
| D-FINE boxes, 90° FOV guess (the demo as is) | 56.5% (−57%) | 55.5% (−56%) | 54.6% (−55%) | 55.7% (−55%) |

- D-FINE finds 98–99% of these vehicles under 40 m and 85% beyond, and its boxes cost little range
  accuracy over ground-truth boxes. Self-calibration fits the horizon within 1–4 px of the
  extrinsics, from ground-truth or detected boxes alike; its camera height is rougher (1.05–1.31 m
  against 1.18–1.22 m).
- Found by this evaluation: near cars read long, +0.6 m under 10 m even with ground-truth boxes
  and the true calibration. Ranged from the full box outline instead, they don't. The visible
  bottom is a ground point behind the bumper corner, and on Cityscapes train the gap between
  the two ranges is a fixed distance per class: the same under 20 m as beyond, and 0.64–0.82 m for
  cars whether the rear, front or side is in view
  ([`results/phase2/contact_offset_train.md`](results/phase2/contact_offset_train.md)). The
  pipeline now subtracts it. On val, the error under 10 m halves and the bias falls from +15% to
  +6%; what is left comes with self-calibration (with Cityscapes' own calibration it is −1%).
  KITTI's 2D labels are projected 3D boxes, so the KITTI numbers above never showed this.
- With the FOV guessed the offset is subtracted from ranges at half scale, so it adds to the
  error there (−48% → −57% under 10 m). Another reason the FOV has to be known.
- A box that ends on something standing in front of the wheels (a wall, fence, pole, hedge,
  person or bicycle, by SegFormer's labels just under the box) ends above the hidden ground
  contact and reads too far. On Cityscapes 3D train these are 2.2% of the vehicles, with a median
  error of 25% (bias +21%) against 11% for the rest; on val 2.4%, with 24.5% against 11.3%. The
  rule was proposed looking at val and vid2, and checked on train
  (`scripts/study_contact_occlusion.py`,
  [`results/phase2/contact_occlusion_train.md`](results/phase2/contact_occlusion_train.md)).
  The tracker now takes no range from such boxes, as from boxes cut by the image border or the
  hood. The table above still scores every matched box, as a single image ranges it.

**Distance intervals (Phase 3).** The box-noise σ is right for the tracker's filter, but the error
that matters for an interval persists over a whole drive: the road surface under the object
(a roughly constant relative error) and the horizon (an error that grows with range). The interval
is `Z · exp(±q · sqrt(1 + (Z/z0)²))`, with `z0` and `q` from split conformal prediction
([`evaluation/conformal.py`](evaluation/conformal.py),
[`results/phase3/range_intervals.md`](results/phase3/range_intervals.md)).

Calibrated on KITTI alone, the 90% interval covered 90.0% of vehicles on held-out KITTI drives
but 82% on Cityscapes: a new camera has errors the calibration never saw. So vehicles are
calibrated on two cameras: KITTI's ground-truth boxes, and Cityscapes 3D train run end to end
(D-FINE boxes, self-calibration per city, contact offset). Each camera gets its own quantile and
the larger is used, so each keeps its 90% guarantee; pooled, KITTI's 13,744 vehicles would
outvote Cityscapes' 8,032. Cityscapes, with detected boxes and a narrow lens, sets the width
(q = 0.171 against KITTI's 0.127): the 90% interval is 8.2–12.2 m at 10 m, 15.5–25.8 m at 20 m
and 26–60 m at 40 m. Coverage of the 90% interval for vehicles:

| Calibrated on → tested on | Coverage | Notes |
|---|---|---|
| **KITTI + Cityscapes train → Cityscapes val** (3 cities in neither) | **90.9%** | 89.7–92.7% per range bin; frankfurt 89.8%, lindau 79.2%, munster 94.3% |
| KITTI + Cityscapes train → KITTI drives held out (10-fold) | 95.9% | wider than KITTI needs |
| KITTI → KITTI drives held out | 90.0% | 23% of drives individually fall below 80% |
| KITTI → a held-out KITTI recording day (new camera) | 74–97% (87% pooled) | one day's roads are harder than the other three predict |
| KITTI → Cityscapes val | 81.6% | why the second camera is in the calibration |
| Cityscapes train → KITTI | 95.9% | |
| KITTI, FOV guessed | 64% | intervals assume the lens FOV is known |

A third camera is still not guaranteed 90%: the spread over KITTI days and Cityscapes cities
(74–97%) is the honest expectation. Pedestrian intervals are calibrated on KITTI alone (there
are no Cityscapes 3D pedestrian boxes) and cover 85% on held-out drives; two-wheelers get none.

**Segmentation and detection on Cityscapes val.** Full tables (per class, recall by object size)
in [`results/phase0/cityscapes_val.md`](results/phase0/cityscapes_val.md).

- SegFormer-B2 at native resolution scores 79.9% against NVIDIA's reported ~81%, which checks the
  evaluation. The pipeline runs it at 256×512 for speed (94 ms vs 2.1 s per image) and pays
  15.7 points, mostly on thin and small classes (pole 41.6 vs 68.5, traffic light 45.4 vs 75.1).
  Segmentation is shown on screen; no number in the warning depends on it.
- D-FINE has never seen Cityscapes and still scores 3.7× the AP of the FCOS head trained on it.
  At its operating threshold it finds 75% of objects 16–48 px tall (FCOS: 11%) and 31% under
  16 px (FCOS: none). Weak classes: train (15.8 AP50, 23 boxes) and truck (29.2).
- Found by this evaluation: the D-FINE checkpoint names COCO's motorcycle class "motorbike", so
  the pipeline had never reported a motorcycle (AP50 0.0). Fixed: 45.0 AP50, and the detector
  now refuses to load if any class goes unmapped.

**Time to collision and the warning (KITTI tracking).** The KITTI tracking labels follow each
object through 21 drives (7,987 frames at 10 Hz, 13.3 minutes) with its 3D box per frame, which
gives ground-truth closing speed: a line fitted to the box centre's forward position over 0.7 s.
Ground-truth TTC = distance to the nearest corner / closing speed: constant velocity, the
quantity the pipeline estimates. As for distance, the labelled 2D boxes stand in for the
detector, so this measures geometry, tracking and warning; a second run adds noise to every box
edge at the level the filters assume (0.5 px + 4% of box height, fitted to D-FINE's jitter on
the sample clips). Self-calibration runs per drive. `scripts/evaluate_kitti_ttc.py` (under a
minute); everything, pedestrians and the oracle and 90°-prior cameras included, in
[`results/phase3/ttc_kitti_tracking.md`](results/phase3/ttc_kitti_tracking.md).

Vehicles closing faster than 0.5 m/s, true FOV + self-calibration. Cells: share of object-frames
with a TTC / median relative error / median bias (+ = later than the truth).

| TTC from | Truth 0–2 s (3,425) | 2–4 s (3,499) | 4–8 s (3,132) |
|---|---|---|---|
| Range rate (range filter) | 94% / 17% / +3% | 84% / 23% / +6% | 69% / 33% / −5% |
| Box expansion (scale filter) | 90% / 4% / +1% | 80% / 5% / +2% | 53% / 8% / +1% |
| **Both, the later one (what the warning uses)** | **89% / 9% / +6%** | **75% / 12% / +11%** | **47% / 17% / +9%** |
| Same, with box noise | 88% / 14% / +9% | 74% / 18% / +13% | 44% / 25% / +14% |

![Estimated against true time to collision on KITTI tracking, for range rate, box expansion and both](docs/assets/ttc_kitti.png)

- **TTC does not depend on the camera calibration.** Box expansion gives identical numbers
  under the road-plane oracle, self-calibration and the 90° FOV guess; the agreed TTC moves by
  at most 2 points. Distance needs the FOV, time to collision does not.
- **Box expansion is the better cue**, by 4–5x at short TTC. Taking the later of the two makes the
  warning's TTC 6–11% late on average.
- **Objects not closing** (4,599 vehicle frames) got a TTC under 4 s in 0% of frames
  (1% with range rate alone).

The warning is scored against the same rule applied to ground truth: an object whose centre is
within 1.8 m of the camera's axis with ground-truth TTC ≤ 2.5 s. KITTI has no near-collisions;
its 26 such episodes (17 vehicles, 5 pedestrians, 4 cyclists) are ordinary traffic that a
constant-velocity model briefly puts 2.5 s away. So this checks that the estimates reach the rule's
decision, not that the rule predicts crashes. Hit = a warning shown within the episode (± 0.5 s);
false = a warning while ground truth stays clear (± 0.5 s).

| Warning from | Hits (of 26) | Median delay | False warnings (in 13.3 min) | Same, with box noise |
|---|---|---|---|---|
| **Both cues (shipped)** | **23 (88%)** | **−0.1 s** | **5** | **23 hits, 11 false** |
| Range rate alone | 24 | −0.5 s | 9 | 24 hits, 19 false |
| Box expansion alone | 23 | −0.5 s | 4 | 23 hits, 14 false |

Of the 11 false warnings with box noise, 6 came from one drive (0019): pedestrians and a cyclist
whose range read short, as few cars were seen to self-calibrate on and ranges read 31% short.
Distance scales the lateral position too, so people on the pavement landed in the lane. 2 were
pedestrians ahead whose TTC read 2.3 and 2.5 s against a true 13 and 6.5 s. 2 were cars closing fast just outside the 1.8 m lane edge (by 0.2–0.3 m), and 1 came at
the start of a track. With the road-plane oracle there were 2 false warnings (5 with noise).
Requiring both cues cut the false warnings from 19 (range rate) and 14 (box expansion) to 11,
at the cost of one hit.

**Tracking on the sample clips.** These clips have no tracking ground truth, so these are proxies
for fragmentation and noise, not accuracy (`scripts/tracking_report.py`; the frames the demo
processes: ~10 Hz from the start, up to 15 s). The old tracker (greedy IoU, EMA), on the 80
frames per clip the demo used to process (6–8 Hz), gave 100, 107 and 49 IDs with mean track
lifetimes of 1.4, 0.5 and 2.1 s.

| Clip | Track IDs | Mean track lifetime | Tracks ≥ 2 s | Range-filter NIS, mean (ideal 2) |
|---|---|---|---|---|
| vid1 (highway, 10 Hz) | 54 | 3.2 s | 28% | 2.8 |
| vid2 (highway, hood in view, 12 Hz) | 32 | 2.4 s | 28% | 3.1 |
| vid3 (suburban, 10 Hz) | 31 | 4.9 s | 74% | 1.9 |

At 10 Hz, vid2's mean was 5.7 (10.2 under 20 m) until boxes ending on an occluder stopped
feeding the range filter (now 1.7 under 20 m). All of the excess came from four cars on the
other carriageway, 8–13 m to the left behind a concrete median: the wall hides their wheels,
so their boxes end at its top, above the true ground contact, and their range read too far and
jumped as the visible part changed. A wider velocity prior for the range filter (30 m/s, for
oncoming traffic) had not changed it, and on KITTI tracking it raised false warnings with box
noise from 11 to 13, so it was not kept.

Earlier, at 8 Hz, vid2's mean was 5.1 (14.5 under 20 m) until boxes without a visible ground
contact stopped feeding the range filter: 77% of the excess then came from one car overtaking on
the left, whose box, cut by the image side, read 1.6 m before its rear came into view at 4–7 m.

## Known limitations

These are tracked in [`docs/ROADMAP.md`](docs/ROADMAP.md).

- **Detection.** The detector is D-FINE-M (Objects365 → COCO), used zero-shot. On the sample
  clips (three test frames) it finds 33 objects where the earlier Cityscapes-trained FCOS head found 1, but it has
  not been fine-tuned on dashcam data, and COCO has no "rider" class (cyclists are a person
  plus a bicycle). The ego hood is detected as a car; a geometric filter removes it.
  The same vehicle can come back as both "car" and "truck"; duplicates within a class group
  are removed (32% of raw detections on the sample clips were such duplicates).
- **Flat-road assumption.** Pitch changes (braking, hills) shift the true horizon; the online
  estimate lags. Boxes cut off by the image border or the hood give only an upper bound on range.
  A box whose wheels are hidden by an occluder is caught only if SegFormer labels the occluder
  (wall, fence, pole, vegetation, person, bicycle); behind another car it is not, as a car's own
  lower edge carries the same label.
- **Contact offset is one number per class.** Individual cars vary around it (the middle half of
  cars: 0.3–1.2 m), and pedestrians get none, as there are no 3D pedestrian labels to fit it on.
- **Camera prior.** Absolute range is only as good as the FOV prior (a constant scale error:
  −13% on KITTI, −55% on Cityscapes) and the assumed mean car height of 1.55 m. The on-screen ±σ
  covers box noise only, not calibration or road shape, so it is too narrow (36% of KITTI vehicles
  within 1σ under the oracle). The calibrated intervals replace it on screen, but only when the
  FOV is given: with it guessed they cover 64%.
- **Ego hood.** Its top row is estimated per video from the detector's hood boxes; below it
  nothing is segmented, depth is normalised on the scene above it, and boxes ending there give
  no range. The hood's edge is curved and the row is its highest point, so at the sides the
  masked zone also hides a little road within a few metres.
- **Collision warning** thresholds (2.5 s, 4 s) are a design choice. TTC is checked against KITTI
  tracking ground truth, but with labelled boxes, not the detector's, and KITTI has no
  near-collisions to test the rule itself on. Taking the later of the two TTCs makes the warning
  6–11% late on average. Whether an object is in the lane depends on its distance, so it needs
  a good calibration: most false warnings on KITTI came from one drive where self-calibration
  read ranges 31% short. (The hand-tuned risk score it replaced, a scene-type
  label and a "lane status" from the road mask's centroid were removed as unvalidated.)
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

D-FINE-M and SegFormer-B2 download from the Hugging Face Hub on first run, MiDaS-small through
`torch.hub`. No checkpoint is needed: `checkpoints/best_model.pt` (the custom
EfficientNet-B3 model) is only loaded for the FCOS and MC-dropout ablations.

`python scripts/make_showcase_video.py` cuts a silent one-minute showcase (the three clips with
captions, the pipeline, the measured numbers) into `debug_outputs/showcase.mp4`.

To host the demo on a Hugging Face Space, `python scripts/build_space.py --out ../neuraldrive-space`
copies what the app runs on (git-tracked files only) and writes the Space's README header,
`requirements.txt` and `packages.txt`; then upload that folder with your own account
(`hf upload <user>/neuraldrive ../neuraldrive-space . --repo-type space`). The repository itself
can't be pushed to a Space, as its history holds videos over the Hub's 10 MB limit for plain
git files.

Python API:

```python
from inference.engine import DriveEngine
engine = DriveEngine(hfov_deg=90)           # hfov_deg=None if unknown: no distance intervals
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
(free account), download the training labels and calibration files (20 MB) and unzip them so that
`data/kitti/training/{label_2,calib}/` exist. That runs every mode that uses ground-truth boxes. The
detected-box mode also needs the left colour images (12 GB) in `data/kitti/training/image_2/`. Then:

For per-drive calibration (as per video), also download the object development kit (1 MB) and put
its `mapping/` folder in `data/kitti/devkit_object/`; without it the script calibrates per recording
day.

```bash
python scripts/evaluate_kitti.py --root data/kitti --limit 500   # smoke run
python scripts/evaluate_kitti.py --root data/kitti               # all 7,481 training frames, writes results/phase2/
python scripts/calibrate_range_intervals.py --root data/kitti    # Phase 3 intervals, writes results/phase3/
```

**Distance (Cityscapes 3D).** With Cityscapes as above, also download `gtBbox3d_trainvaltest.zip`
from the same site into `data/cityscapes/gtBbox3d/`, then
`python scripts/evaluate_cityscapes3d.py` (about a minute on the validation split).
`python scripts/fit_contact_offset.py` refits the contact offset on the training split (about
6 minutes) and warns if the values in `models/geometry.py` no longer match.

Ground truth is the distance to each object's nearest bottom corner (the rear bumper of a car
ahead), not the 3D-box centre: what a collision warning needs. On KITTI the label box's bottom
edge lands within about 1 px of that corner's projection, so KITTI's ground-truth-box modes take no
contact offset. Without the images, the script reads each recording day's image size off its label
boxes, which are clipped to the image.

**Time to collision (KITTI tracking).** From the [KITTI tracking benchmark](https://www.cvlibs.net/datasets/kitti/eval_tracking.php),
download the training labels (9 MB) and calibration (1 MB) into `data/kitti/tracking/training/{label_02,calib}/`
(no images needed), then `python scripts/evaluate_kitti_ttc.py` (under a minute, writes
`results/phase3/ttc_kitti_tracking.*`).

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
evaluation/                 mIoU and COCO AP (metrics.py), range ground truth for KITTI (kitti.py)
                            and Cityscapes 3D (cityscapes3d.py), conformal intervals (conformal.py)
models/range_intervals.json calibrated interval constants (written by calibrate_range_intervals.py)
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
- Cityscapes 3D: [Gählert et al., CVPRW 2020](https://arxiv.org/abs/2006.07864)
- Split conformal prediction: [Lei et al., JASA 2018](https://arxiv.org/abs/1604.04173)
- Putting objects in perspective: [Hoiem, Efros & Hebert, CVPR 2006](https://dhoiem.cs.illinois.edu/projects/pop/)
- ByteTrack: [Zhang et al., ECCV 2022](https://arxiv.org/abs/2110.06864)
- C-BIoU tracker: [Yang et al., WACV 2023](https://arxiv.org/abs/2211.14317)
- KITTI: [Geiger, Lenz & Urtasun, CVPR 2012](https://www.cvlibs.net/datasets/kitti/)
- Multi-task loss weighting: [Kendall, Gal & Cipolla, CVPR 2018](https://arxiv.org/abs/1705.07115)
- Cityscapes: [Cordts et al., CVPR 2016](https://www.cityscapes-dataset.com)

## License

Code: MIT, see [LICENSE](LICENSE). SegFormer weights are under NVIDIA's non-commercial
license; Cityscapes is subject to its own terms of use.
