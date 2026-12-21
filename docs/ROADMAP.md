# NeuralDrive: audit, related work, and roadmap

*Written 2026-12-21 after a full read of every file, three real-clip runs, and
a survey of current research.*

---

## 1. Where the project stands (honest read)

> **Scope (decided 2026-12-21).** NeuralDrive is a **resume project, not a
> paper**; the research papers come from other work (MS lesion segmentation,
> honors research). The bar is: every claim measured on a public benchmark,
> code that is clean and tested, and a demo people can actually use. Novelty
> and a publication venue are *not* goals. The project's job on an
> application is breadth beyond medical imaging, engineering skill, and rigour.

At the start of this audit NeuralDrive was a well-built *demo*: six perception
components wired into a polished 2x2 video. Three problems stood out:

1. **Several outputs were wrong.** Distance was inverted (section 2). Velocity,
   TTC, trajectories, risk score, BEV placement and the CLOSE_FOLLOWING events
   all consumed it.
2. **No component was evaluated in this pipeline.** The README's headline
   numbers came from elsewhere or couldn't be reproduced.
3. **No single job.** It was pretrained parts plus hand-tuned heuristics (risk,
   lane drift, scene type) presented as features.

Phase 0 fixed 1, removed most of 3, and built the tooling for 2. The plan in
section 4 gives the project one job: **geometry-grounded forward-collision
warning from any dashcam, with measured accuracy and honest uncertainty.**
Every remaining part either serves that job and is measured, or is labelled as
visualisation.

---

## 2. Bugs found, and what was fixed in this pass

### Fixed in the first pass (verified on the sample clips)

| # | Bug | Effect | Fix |
|---|-----|--------|-----|
| 1 | **Distance inverted.** `Z = midas_inverse_depth * 60`, and the comment "Depth inversion" never inverted anything. MiDaS outputs 1 = near, so the nearest car got the largest Z. | Moving closer *increased* distance. Velocity, TTC, risk, BEV and events all inherited the error. | New `models/geometry.py`: ground-plane range `Z = f*h/(y2 - v_horizon)` from each box bottom (the Mobileye FCW model, Stein et al. 2003). Monotonic by construction, with a per-object 1-sigma error `Z^2*sigma_v/(f*h)`. |
| 2 | MiDaS is *affine-invariant* (unknown scale **and** shift), min-max normalised **per frame**, quantised to uint8, then EMA'd across frames with different normalisations. | Even un-inverted, the values aren't metric and drift with scene content (hood, sky). | MiDaS is now display-only. Documented as such in code and CLAUDE.md. |
| 3 | No horizon / intrinsics model: a fixed `fx = 1.1*W` (~49 deg FOV) for every camera, with the principal point ignoring the crop. | Wrong geometry for every non-Cityscapes camera. | `CameraModel.from_prior(crop, hfov, height)` tracks the crop exactly, and `HorizonEstimator` self-calibrates the horizon from car box heights (focal length cancels out: Hoiem et al. 2006). |
| 4 | Width-based horizon votes are biased: real car boxes have median w/h ~1.65 vs ~1.2 for a rear view, because the side is visible. | Horizon too high, ranges too short. | Vote with box **height** (view-independent). Found by measuring on vid3. |
| 5 | Velocity in "m per processed frame"; the label threshold said "world_z units per frame"; the trajectory treated each history step as 0.5 s, though real spacing is `stride/fps` (~0.13-0.17 s). `v_std` mixed units. | Speeds and predicted paths off by ~3-4x, varying per video. | Engine gets `frame_dt = stride/fps`; velocity is a least-squares slope in **m/s**; trajectories use the real interval; hypothesis 0 is deterministic (no random jitter). |
| 6 | `engine.reset()` didn't clear the depth EMA. | State leaked from one video into the next. | All per-video state is reset. |
| 7 | BEV road corridor used its own made-up row-to-distance model (`1.5 + frac*48`). | Road and cars lived in different geometries. | Both use the same camera model. |
| 8 | Depth legend drawn with BGR colours on an RGB frame. | Legend said CLOSE = blue while the map showed close = red. | RGB colours. |
| 9 | BEV vehicles: RGB->BGR conversion onto an RGB canvas. | Blue cars drawn orange. | RGB colours. |
| 10 | Engine emits `'DRIFTING LEFT'`; event detector matched `'DRIFTING_LEFT'`. | LANE_DRIFT events never fired in production (the tests used underscores, so they passed). | Normalised, plus a regression test with the engine's real strings. |
| 11 | `job_id = f"job_{id}_{task.id[:8]}"` then `AsyncResult(job_id)`. | That task id never exists, so `/jobs/{id}` progress was always "pending". | `job_id` is now the actual Celery `task_id`. |
| 12 | `if det.get('world_x') else None` | A car dead ahead (x = 0.0) was stored as NULL. | `is not None`. |
| 13 | `.env` (DB password) not in `.gitignore`. | One `git add .` from leaking it. | `.env`, `*.db*`, `uploads/` ignored. |

New tests: `tests/test_geometry.py` (crop, intrinsics, monotonic range,
ground-truth recovery, lateral sign, sigma model, horizon self-calibration,
units of velocity and trajectory) and a lane-drift regression test.

**Before/after, vid3 at t = 8 s:** the far car was labelled 7 m and the near
car 12 m. Now near = 9 m, far = 24 m. vid1's car ahead went from 32 m to 9 m.
Ordering is fixed. The horizon self-calibration moved each clip off the
level-camera prior to the visible vanishing line (vid1 ~160 px, camera
pitched up; vid2 ~49 px, camera pitched down; vid3 unchanged at 112 px). The
*absolute* scale still rests on an uncalibrated FOV/height prior and hasn't
been measured against ground truth yet. That's Phase 2.

### Still open (status as of 2026-12-22)

**Resolved in Phase 0.** README claims: 80.7% mIoU at the wrong resolution,
an unreproducible +2.3% multi-task gain, an "epistemic uncertainty" panel that
was a different model's MC dropout, T=20 vs T=10, a "calibrated" risk score
with no calibration data, a missing LICENSE, a placeholder HF link, and MC
dropout described as test-time adaptation. Fix: the README was rewritten so
it states only measured or tested claims and marks the rest *pending*. The
panel now shows SegFormer entropy, and the risk score no longer reads it.

**Model and training.** *Moot for the pipeline since the detector swap
(D-FINE-M, Phase 1): the custom model below is kept as the trained-in-repo
baseline, with its measured numbers in the README, and is loaded only for the
FCOS and MC-dropout ablations.*
- **Train/test scale mismatch.** Training rescales 2048x1024 images by
  0.5-2.0x and then takes a 256x512 crop. Inference squeezes the *whole*
  frame to 256x512 (0.25x). The network never saw objects at inference scale
  during training, which likely explains a lot of the 58.5% mIoU and the weak
  detector (e.g. vid1: a road full of cars, one detection).
- The detector has **never been evaluated** (no mAP anywhere), and the best
  checkpoint is picked by segmentation mIoU.
- FCOS details: focal loss is normalised per level, and divided by 1 on levels
  with no positives (the standard normalises by total positives across levels).
  Regression is not centerness-weighted.
- Cityscapes is 50-deg German city driving at 2048x1024. The clips are wide-FOV
  US dashcams, a large domain gap. BDD100K (100k real dashcam frames, with
  boxes and tracking) is the natural training set.

**Pipeline.**
- ~~Ego hood not masked (vid2, vid3): it's segmented as road or car and
  dominates MiDaS normalisation.~~ Done 2026-12-21 (section 5, step 5).
- ~~Fixed 80 processed frames per clip means the frame interval varies per
  video~~ (fixed 2026-12-22: ~10 Hz from the start, at most 15 s), ~~and greedy
  IoU tracking at ~6-7 Hz fragments tracks (longest track in vid3 was 10
  frames). There's no motion model and no class check in matching.~~ (ByteTrack
  + Kalman, section 5.)
- **No ego-motion.** Every velocity is relative to the ego car, so parked cars
  "close in" at ego speed. Trajectory "prediction" is constant velocity in the
  ego frame.
- Heuristics with no ground truth: risk score, lane drift (road-centroid
  offset fires on curves, turns and parked-car-lined streets), scene type
  ("LOW LIGHT" = sky < 4%, which also fires under trees and in tunnels).
  *Lane drift and scene type were removed in Phase 0; the risk score was
  replaced by a TTC-based forward-collision warning in Phase 3.*
- ~~The output video cross-fades pixels between processed frames, which ghosts
  boxes and text.~~ Fixed 2026-12-21: every output frame is the real source
  frame with track boxes interpolated between processed frames
  (`inference/video.py::write_video`).
- ~~Scenario tag hidden under the panel label; composer stretching 2:1 panels
  to 16:9.~~ Fixed in Phase 0 (tag removed, panels letterboxed).
- Horizon votes are per *detection*, so one long-lived track (or a persistent
  false positive) dominates the buffer. Vote per track (median per track, then
  median across tracks) when the tracker is rebuilt. *Tried 2026-12-21 (slope
  from same-track pairs): worse over KITTI tracking's 21 drives (median range
  error 9.5% -> 11.3%), so not adopted; see section 5.*
- ~~The Cityscapes-trained detector misses most cars on the sample clips (vid2
  at 8 s: several obvious cars, zero detections).~~ Fixed by the swap to
  D-FINE-M (Phase 1): 31.4 AP zero-shot on Cityscapes val against FCOS's 8.6.

**Engineering.**
- ~~`requirements.txt` empty; stale pins; no `pyproject.toml`.~~ Fixed in
  Phase 0. Scripts still put the repo on `sys.path` (the usual idiom for
  runnable scripts); `calibrate_range_intervals.py` and
  `fit_contact_offset.py` import the KITTI / Cityscapes 3D runners from
  sibling scripts.
- 156 MB git repo (clips, checkpoint, training PNGs). Move them to the Hugging
  Face Hub or Git LFS.
- ~~Two backends with copy-pasted save logic.~~ Fixed 2026-12-21: both use
  `platform/api/services/results_writer.py`. One shared engine still serves
  all Gradio users (one request at a time).
- ~~Dead or placeholder code.~~ Removed 2026-12-21 (`models/bev/projection.py`,
  `visualization/bev_renderer.py`, `scripts/test_bev.py`, the empty
  `scripts/{export_onnx,run_inference}.py`, the always-None `bev_grid` key).

---

## 3. What the field looks like (Dec 2026)

*Reference material. Most of it informs individual design choices below;
the benchmark-comparison work it suggests is now an optional stretch goal.*

**Collision anticipation from dashcams** is an active benchmark area with
public data:
- **Nexar Dashcam Collision Prediction** (CVPR 2025 Workshops): 1,500 ~40 s
  real dashcam clips with event-time and alert-time labels. Metric: AP at
  0.5 / 1.0 / 1.5 s before the event.
  ([arXiv 2503.03848](https://arxiv.org/abs/2503.03848),
  [HF dataset](https://huggingface.co/datasets/nexar-ai/nexar_collision_prediction))
- **BADAS** (Nexar, Oct 2025): V-JEPA2-based end-to-end predictor. BADAS-Open
  reports **0.86 AP on Nexar**, against 0.48-0.53 for academic baselines and
  **0.58 for an industrial FCW system**. Its open weights are reportedly on the
  Hub as `nexar-ai/BADAS-Open`, but access may require a request.
  The authors also note that recall drops for pedestrians and cyclists.
  ([arXiv 2510.14876](https://arxiv.org/abs/2510.14876))
- Older benchmarks: DAD, CCD, A3D, DoTA, DADA-2000 (AP + mean time-to-accident).
  DAD and CCD are near-saturated, and CCD has a known quality bias.
  ([STAGNet](https://arxiv.org/pdf/2508.15216))

**Monocular range and TTC**
- Ground-plane range and its quadratic error bound: Stein, Mano & Shashua,
  *Vision-based ACC with a single camera* (IV 2003, Mobileye).
  ([IEEE](https://ieeexplore.ieee.org/document/1212895))
- Object-specific distance benchmark built from KITTI and nuScenes LiDAR:
  Zhu & Fang, ICCV 2019. ([paper](https://openaccess.thecvf.com/content_ICCV_2019/html/Zhu_Learning_Object-Specific_Distance_From_a_Monocular_Image_ICCV_2019_paper.html))
- TTC from scale change needs **no calibration at all**: `TTC = dt / (s - 1)`.
  Datasets: TSTTC (large-scale monocular TTC), EvTTC.
  ([TSTTC](https://arxiv.org/abs/2309.01539), [EvTTC](https://arxiv.org/abs/2412.05053))

**Metric depth and camera calibration from one image** (the tools that make
"any dashcam" metric):
- **Depth Pro** (Apple, ICLR 2025): metric depth *and focal length* from a
  single image. ([arXiv 2410.02073](https://arxiv.org/abs/2410.02073),
  [code](https://github.com/apple/ml-depth-pro))
- UniDepthV2, Metric3Dv2: zero-shot metric depth.
  ([UniDepthV2](https://arxiv.org/abs/2502.20110), [Metric3Dv2](https://arxiv.org/abs/2404.15506))
- **Depth Anything 3** (Nov 2025): any-view depth + camera pose, beats VGGT.
  **Video Depth Anything**: temporally consistent but relative.
  ([DA3](https://arxiv.org/abs/2511.10647), [VDA](https://arxiv.org/abs/2501.12375))
- Single-image calibration: GeoCalib (ECCV 2024), AnyCalib (2025, camera-model
  agnostic, doesn't need a visible horizon).
  ([GeoCalib](https://github.com/cvg/GeoCalib), [AnyCalib](https://arxiv.org/abs/2503.12701))

**Monocular 3D detection for arbitrary cameras:** Omni3D / Cube R-CNN, and
DetAny3D (ICCV 2025, promptable, novel cameras).
([DetAny3D](https://arxiv.org/abs/2504.07958))

**Uncertainty with guarantees:** conformal prediction is spreading through
driving perception: BEV detection with scene-level guarantees (2025),
camera-based occupancy (alpha-OCC), and deep-ensemble ACC. A recurring open
issue is that **guarantees break under distribution shift** (a new camera, a
new city). ([alpha-OCC](https://arxiv.org/abs/2406.11021),
[deep-ensemble ACC](https://arxiv.org/abs/2403.15577))

---

## 4. Plan (resume-project scope)

### What "done" looks like

A reader who opens the repo or the demo should find:

- **A README results table**, each row reproducible with one command:
  segmentation mIoU (Cityscapes val), detector mAP, distance error by range
  bin on KITTI, and the coverage of the uncertainty intervals.
- **A live demo** (Hugging Face Space) where a dashcam clip comes back with
  tracked objects, distance ± uncertainty, and time-to-collision warnings.
- **A 60-second video** and an architecture figure at the top of the README.
- Green CI, a clean `pyproject.toml` install, and honest limitations.

That's about 2-3 months part-time. Applications are due around December 2027.

### Phases

**Phase 0: honest baseline.** *Done.*

> Done (2026-12-21):
> - Evaluation harness: `scripts/evaluate.py` and `evaluation/metrics.py`
>   (unit-tested). It covers SegFormer at 256x512 and full resolution, the
>   custom seg head, and detector COCO AP plus recall by object size.
> - README rewritten around measured claims only.
> - Uncertainty panel shows SegFormer entropy; MC dropout is behind
>   `mc_dropout=True` (0.45 -> 0.17 s/frame).
> - Composer letterboxes panels. Demo paths are fixed and demo videos
>   regenerated.
> - `pyproject.toml`, LICENSE, CI.
> - Headline cuts: scene tag and lane status removed everywhere (migration 002);
>   FastAPI/Celery/Postgres moved to `platform/`. 50 tests pass.
>
> Measured (Cityscapes val, 500 images; `results/phase0/cityscapes_val.md`):
> - SegFormer-B2 64.2 mIoU at 256x512 (79.9 native; NVIDIA reports ~81).
>   Custom seg head 58.5 (the old claim holds under the standard protocol).
> - D-FINE-M zero-shot 31.4 AP / 47.9 AP50 vs Cityscapes-trained FCOS 8.6 / 19.0.
> - Bug found: the D-FINE checkpoint says 'motorbike', the class map said
>   'motorcycle', so motorcycles were never reported (AP50 0.0 -> 45.0 fixed).
>   `label_map_from_config` now raises on any unmapped class.
>
> Optional: check `HorizonEstimator` against the true pitch in Cityscapes
> `camera/` JSONs.

**Phase 1: detection and tracking that hold up on dashcam video (2-3 weeks)**

> Detector swap done (2026-12-21):
> - Candidates (all Apache-2.0, via `transformers`): RT-DETRv2 R18/R50 and
>   D-FINE S/M (Objects365 -> COCO). Chose **D-FINE-M**, the strongest on
>   COCO (55.1 AP), at ~75 ms on MPS. Squashed 640x640 input beat
>   aspect-preserving 640x1280 on both object count and speed.
> - On 3 sample frames: 33 objects vs 1 for the old FCOS head.
> - New problem found and fixed: D-FINE labels the ego hood a 'car' (0.9+),
>   so a geometric ego-vehicle filter was added.
> - `scripts/evaluate.py` scores both detectors under one protocol (zero-shot
>   D-FINE vs Cityscapes-trained FCOS); the numbers wait on Cityscapes.
> - Still open in Phase 1: tracker, hood mask in segmentation, optional
>   BDD100K fine-tune.

> Tracker done (2026-12-21), replayed on cached detections of the 3 clips:
> - ByteTrack-style association, Kalman box prediction, buffered IoU for
>   ~5 px distant cars, class-group gating, confirmation on the 2nd sighting.
> - Track IDs over 80 processed frames: 100 / 107 / 49 (old greedy-IoU + EMA)
>   -> 41 / 23 / 22. Mean track lifetime 1.4 / 0.5 / 2.1 s -> 3.8 / 3.0 / 5.5 s.
>   Proxies only: the clips have no tracking ground truth.
> - Found on the way: (1) D-FINE returned the same query as 'car' AND
>   'truck' (32% of raw boxes), now de-duplicated per class group; (2) the
>   horizon estimator clipped votes above 15% of the frame, so vid2 (camera
>   pitched down, horizon at row ~35) was stuck at row 49; (3) the scene
>   summary used different thresholds from the badge and labelled kerbside
>   cars DANGER.
> - Still open in Phase 1: hood mask (it also hides close cars' wheels on
>   vid2), optional BDD100K fine-tune, the custom model's fate.

- ~~Replace the Cityscapes-trained FCOS with a modern pretrained detector.~~
  Done (D-FINE-M). Optional: fine-tune on **BDD100K** (real dashcam frames) on
  a rented GPU for a few hours. Report mAP either way.
- ~~Tracker with a motion model (ByteTrack-style, Kalman + IoU) with
  class-consistent matching.~~ Done. ~~Still open: run on more than 80 frames
  per clip (6-8 Hz now).~~ Done 2026-12-22: 10 Hz, up to 150 frames.
- ~~Mask the ego hood (vid2, vid3).~~ Done 2026-12-21.
- ~~Decide the custom EfficientNet+FPN model's fate.~~ Kept as the "trained
  from scratch" baseline with its measured numbers (58.5% mIoU, 8.6 AP); the
  pipeline loads it only for the FCOS and MC-dropout ablations.

**Phase 2: distance you can trust (2-3 weeks)**

> Done before the data arrived (2026-12-21):
> - `scripts/evaluate_kitti.py` + `evaluation/kitti.py`, verified on a
>   synthetic KITTI set (oracle mode recovers range exactly). Modes: oracle,
>   prior, prior + horizon, prior + self-calibration, true FOV + horizon,
>   true FOV + self-calibration, detected boxes.
> - The synthetic run showed horizon-only calibration is wrong in a way that
>   matters: with a wrong height prior it biases range differently at each
>   distance (-14% near, +9% far, even with the true FOV). Fixed by fitting
>   horizon AND camera height jointly from car boxes (y2 = v_h + c h / H):
>   1-2% at every distance with the true FOV; with the 90 deg prior on an
>   81 deg camera, a constant -12 to -15%. Now the engine default. On the
>   clips it fits camera heights of 1.17 / 1.70 / 1.52 m.
> - Per-track range Kalman filter (below) done, with outlier down-weighting
>   and re-expression of track states when the calibration estimate changes.
> - Range noise model fitted for filter consistency (mean NIS ~2 on vid1/vid3).
>   The errors are heavy-tailed; KITTI will say whether the ranges are right.

> KITTI measured (2026-12-21), ground-truth boxes, 13,749 vehicles, labels +
> calibration only (the 12 GB images download at ~0.5 Mbit/s; image sizes are
> read off the label boxes). `results/phase2/kitti_training.md`:
> - True FOV + self-calibration: median 4.5 / 5.4 / 8.8 / 14.4% (0-10 / 10-20
>   / 20-40 / 40+ m), bias ~+1%. An oracle with the road plane fitted to the
>   3D labels: 4.6 / 5.6 / 8.4 / 13.5%. Self-calibration is at the floor of
>   flat-road ranging; it recovers each camera's road plane within 0.6-1.6 px
>   and 2-10 cm.
> - 90 deg FOV guess + self-calibration (the demo): a constant -13% scale.
> - Horizon-only calibration: -24% near to +3% far. Confirms the synthetic
>   finding that motivated the joint fit.
> - KITTI's cameras are tilted -1.1 to +0.3 deg against the road per
>   recording day: the evaluation needed one estimator per camera set-up (the
>   first run shared one), and a "level" true calibration is worse than
>   self-calibration.
> - Pedestrians ranged +4% long: feet ~0.2 m above the road plane (pavements).
> - The displayed sigma covers 31% at 1 sigma even under the oracle (box noise
>   only). Phase 3 input.
> - Still open: the detected-box number (needs the images); an FOV estimate
>   (the remaining -13%).

> Per drive and on a second camera (2026-12-21, devkit + Cityscapes 3D):
> - KITTI devkit mapping: frame i is `train_mapping` line `train_rand[i]`
>   (checked: under this reading each day has one focal length). 141 drives;
>   self-calibration now runs per drive, as the demo runs per clip.
> - Per drive, the oracle (road plane per drive) improves to 3.8 / 4.9 / 7.0 /
>   10.8%; self-calibration gives 4.4 / 5.8 / 8.2 / 15.2% (+6% bias past
>   40 m). The per-day "self-calibration matches the oracle" was an artefact
>   of a coarse oracle: it trails by ~1 point under 40 m and ~4 beyond.
>   Horizon within 1.4 px median of each drive's plane (90th pct 7.6 px).
> - Cityscapes 3D val (`scripts/evaluate_cityscapes3d.py`, 1,470 vehicles):
>   conventions checked by projecting the 3D boxes onto the labelled 2D boxes
>   (IoU 0.975). End to end with D-FINE (95% recall at IoU 0.5) and the true
>   FOV: 14.6 / 10.5 / 12.7 / 18.2% before the fix below. GT boxes with
>   Cityscapes' calibration: 7.1 / 6.8 / 12.2 / 21.4%. The 90 deg guess on
>   this 48.7 deg lens: -55% (tan 24.35 / tan 45).
> - Found: near cars read long (+0.6 m under 10 m even with GT boxes and the
>   true calibration). The visible box ends at the lowest visible point, which
>   sits behind the bumper corner; KITTI's labels hide this (box bottoms within
>   1 px of the projected corner). Unsafe direction for FCW.
> - Fixed (contact offset): on Cityscapes train, D-FINE-box range minus
>   full-outline range (same camera, so calibration cancels) is a constant
>   distance per class, flat across range bins: car 0.69, truck 1.04, bus
>   (+train) 1.56, motorcycle 0.24, bicycle 0.28 m; cars 0.64-0.82 m whether
>   rear, front or side is in view (`scripts/fit_contact_offset.py`). The
>   engine subtracts it in `box_to_world`; the tracker re-expresses through
>   the ground range. Val, D-FINE + true FOV + self-cal: 7.6 / 7.3 / 12.4 /
>   17.5% (bias +6 / +3 / +3 / +1%); KITTI intervals there cover 82% (52% ->
>   82% under 10 m). The remaining near bias comes with self-calibration.

- **KITTI evaluation** (object split: images, labels, calibration, about
  12 GB; the labels contain each object's true 3D position). Script ready:
  - Run with **ground-truth boxes**, which isolates the geometry, and with
    **detected boxes**, which gives the end-to-end number.
  - Error by range bin (0-10, 10-20, 20-40, 40+ m).
  - Compare: fixed camera prior vs self-calibrated horizon vs a metric-depth
    model (Depth Pro) sampled at the box.
- ~~Per-track **Kalman filter** on range and range rate.~~ Done.
- Vote for the horizon per track, not per detection.
- Calibration uncertainty in the displayed sigma: `range_sigma` models box
  noise only (KITTI: 31% within 1 sigma under the oracle, 14% with the FOV
  guess).
- Focal length is the error left after self-calibration (-13% on KITTI).
  Options: a FOV field in the demo, or an estimate from vanishing points.
- ~~Optional: scale-change TTC (`dt / (s - 1)`), which needs no calibration.~~
  Done in Phase 3, as a check on the range-rate TTC.

**Phase 3: collision warnings with honest uncertainty (2 weeks)**

> Started 2026-12-21: range intervals.
> - The sigma model (box noise) is the right input for the Kalman filter but
>   the wrong width for an interval: on KITTI the real error grows 3.3x from
>   near to far while sigma grows 1.6x. The persistent error is the road
>   under the object (~6% floor) plus horizon error (~3 px, linear in range).
> - Interval: Z * exp(+/- q sqrt(1 + (Z/z0)^2)), z0 and q by split conformal
>   (`evaluation/conformal.py`, `scripts/calibrate_range_intervals.py`,
>   constants in `models/range_intervals.json`; not yet shown in the demo).
> - Calibrated per drive, 10-fold over whole drives: 90.0% at nominal 90%
>   (89.8-90.1% per range bin), 68.3% at 68%. Per drive the spread is wide:
>   23% of drives fall more than 10 points short at 90%.
> - Held out by recording day (a new camera): 74-97%, 87% pooled.
> - Cityscapes 3D (a new camera, country and detector boxes): 82% at 90%,
>   79-83% in every range bin (52% under 10 m before the contact offset).
> - With the FOV guessed, 90% intervals cover 64%: intervals need a known FOV.
>
> Two cameras (2026-12-21). Vehicles are now calibrated on KITTI (GT boxes)
> plus Cityscapes 3D train (D-FINE boxes, end to end), one quantile per
> camera, the larger shipped (`conformal.calibrate_worst_group`), so each
> calibration camera keeps its guarantee. Cityscapes sets the width (q 0.171
> vs KITTI's 0.127). 90% intervals: 90.9% on the three Cityscapes val cities
> (frankfurt 89.8%, lindau 79.2%, munster 94.3%), 95.9% on held-out KITTI
> drives. 8.2-12.2 m at 10 m, 15.5-25.8 m at 20 m. Shown on screen only when
> the FOV is given (Gradio field, `DriveEngine(hfov_deg=...)`).
>
> Forward-collision warning (2026-12-21, `inference/fcw.py`), replacing the
> risk score in the engine, overlay, scene text and platform (migration 003:
> `fcw_level` + `lead_ttc_s`, event `FCW_WARNING`).
> - The object: the in-path track (centre within 1.8 m) with the shortest
>   TTC. Levels: warning <= 2.5 s, caution <= 4 s, held 1 s. Design choices.
> - TTC from two cues that must agree: range rate (range KF) and box
>   expansion (a 1D KF on K/h, linear in time at constant closing; a CV
>   filter on h lags +25% at 3 s). The later of the two is used; expansion
>   must be > 2 sigma. TTC needs no FOV.
> - Range rate alone warned in 36/45/25% of the frames of vid1/2/3: vid1 on
>   ~5 px boxes 20-60 m out whose range swings between frames; vid2 on a
>   real approach that range rate read as TTC 1.5 s and box growth as 2.5 s,
>   plus the coasting-track bug below; vid3 on a parked car cut by the image
>   edge. Now:
>   vid1 never; vid2 caution then a 1 s warning at TTC 2.5 s while closing
>   at ~13 m/s on a slower car (75 m -> 20 m, box height 6 -> 17 px); vid3 a
>   2 s caution approaching cars queued at the end of a street. Judged by
>   eye; no ground truth. (2026-12-22, at 10 Hz: vid1 never; vid2 the same
>   caution and a 1.2 s warning; vid3 clear, the queued cars reading TTC
>   4.5-6 s.)
> - A box cut by the image side is never in path unless it covers the
>   centre: vid3's parked car "entered" the lane as the edge cut its box.
> - Found on the way: a lost track coasting past the camera (z < 0) had its
>   lateral state multiplied by up to ~700 per horizon update
>   (`apply_camera_change` divided by max(z, 1e-3)) and came back at x = 0,
>   in the ego lane. Such tracks are now dropped. vid2 mean NIS 9.5 -> 5.1.
> - Left: TTC against ground truth. KITTI tracking labels (3D boxes with
>   track IDs per frame) give relative velocities; running the geometry and
>   tracker on their 2D boxes needs no images, as for the distance numbers.
- Ego-motion is out of scope. Velocities stay relative to the ego car, which
  is what TTC needs anyway (said in the README).

**Phase 4: polish and presentation (1-2 weeks)**
- ~~Move the weights and clips to the Hugging Face Hub (required for the
  Space).~~ Not needed: `scripts/build_space.py` (2026-12-22) assembles the
  Space from the tracked files and `hf upload` stores the videos in the Hub's
  large-file storage. The git repo is still 156 MB.
- Deploy the Gradio app as a Space (the folder is ready; the upload needs the
  owner's account). Give each request its own engine state
  (the shared engine is fine for a queue of one, but not if concurrency rises).
- Results table, architecture figure, failure-case gallery, and a 60-second
  video. Regenerate the demo clips. Done 2026-12-22: pipeline figure
  (`scripts/make_architecture_figure.py`), TTC chart
  (`scripts/make_ttc_figure.py`), demo clips re-rendered (no ghosting, no
  overlapping tags). The failure analysis is in the README text (KITTI false
  warnings by cause); an image gallery needs KITTI tracking images (15 GB),
  not downloaded. 60-second video: `scripts/make_showcase_video.py` cuts a
  silent ~63 s showcase (title, the three clips with captions, the pipeline,
  the measured numbers, the TTC chart) into `debug_outputs/showcase.mp4`
  (git-ignored; upload it wherever it is linked from). Narration, if wanted,
  is the owner's.
- Optional: a config file in place of constructor defaults.

**Stretch goals (only if wanted; none are needed for the application)**
- Collision anticipation on the **Nexar** benchmark (AP at 0.5/1.0/1.5 s),
  compared with BADAS-Open and published FCW numbers.
- Cross-camera coverage: calibrate on KITTI, test on nuScenes.
- A short technical report.

### Compute

The M3 Pro handles everything in Phases 0-4: inference, KITTI evaluation,
Depth Pro on a few thousand crops, and conformal calibration. Only the optional
BDD100K fine-tune wants a rented GPU (a few hours). Check licences before use:
KITTI and BDD100K are research/non-commercial, and SegFormer weights are
NVIDIA non-commercial.

---

## 5. Immediate next steps

1. ~~Phase 0 numbers.~~ Done.
2. ~~KITTI with ground-truth boxes.~~ Done (above). The detected-box mode
   needs the left colour images (12 GB, about 0.5 Mbit/s from the KITTI
   server in a browser) in `data/kitti/training/image_2`.
3. ~~Pick the detector for Phase 1.~~ Done: D-FINE-M.
4. ~~Tracker (Phase 1).~~ Done.
5. ~~**Hood mask** (Phase 1).~~ Done 2026-12-21. The hood's top row is the
   per-video median of the lowest ego-box top per frame
   (`geometry.HoodEstimator`; vid2 row 127, vid3 176). Below it: no
   segmentation (label 255), zero entropy, MiDaS normalised on the scene
   above. A box with no visible ground contact (`geometry.contact_visible`:
   cut by an image side, the bottom border or the hood) gives the range
   filter no measurement; a track never seen otherwise shows its range as an
   upper bound (`range_is_bound`, "<4m"). Finding: the hood was NOT what
   broke vid2's near range (only 6 tracked boxes end at it). 77% of the
   excess NIS under 20 m came from one overtaking car cut by the left image
   side (1.6 m, then 3.6-7.2 m once its rear was in view). vid2 NIS mean
   5.14 -> 3.45 (under 20 m: 14.5 -> 2.5); vid1 2.20 -> 2.22, vid3 1.86 ->
   1.65. Warnings on the clips unchanged.
6. ~~**TTC ground truth** (Phase 3).~~ Done 2026-12-21:
   `scripts/evaluate_kitti_ttc.py` -> `results/phase3/ttc_kitti_tracking.*`
   (KITTI tracking labels + calib, 21 drives, label boxes, +- box noise).
   Vehicles, true FOV + self-cal: agreed TTC median error 9/12/17% at true
   TTC 0-2/2-4/4-8 s (box expansion 4/5/8%, range rate 17/23/33%), the same
   under every calibration. Warning vs the same rule on GT: 23/26 episodes,
   5 false in 13.3 min (11 with noise; range rate alone 19, box expansion
   alone 14). Most false: drive 0019, self-calibration 31% short. Rule NOT
   changed on these numbers (they would become in-sample).
   Tried and NOT adopted (2026-12-21): camera-height slope from pairs of the
   SAME track only (the roadmap's "horizon votes per track"). Diagnosis of
   0019: with the labels' true object heights the joint fit is right (116.2 /
   1.61 m vs the road plane's 116.7 / 1.63 m); with one 1.55 m height for all
   'car' boxes (vans included, as D-FINE calls them) it reads 1.17 m. Only 9
   distinct cars: pairs of different cars at similar distances drag the
   slope to zero. Per-track pairs helped 0019 (median range error 31% ->
   21-24%) but hurt others (0010 7% -> 12%, 0020 6% -> 10% with box noise);
   over 21 drives the median error went 9.5% -> 11.3% with the same 11 false
   warnings. A drive with few cars cannot pin the camera height from boxes;
   that stays a limitation (known FOV + height, or vanishing points).
