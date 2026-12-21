# CLAUDE.md: NeuralDrive working notes

Working notes for Claude (and any contributor). Keep this current when the
architecture changes. The audit, research survey and plan live in
`docs/ROADMAP.md`; this file is the map of how the code works *today*.

## Project context

- Owner's flagship **resume project** for US MS/PhD applications (2028 cycle).
  It is NOT meant to become a paper (decided 2026-12-21; the papers come from
  separate research). The bar is honest, measured claims on public benchmarks,
  clean tested code, and a usable live demo. The one job: geometry-grounded
  forward-collision warning from any dashcam. No deadline pressure; rewrites
  and removals are on the table. The plan is in `docs/ROADMAP.md` section 4.
- Monocular dashcam perception: seg + detection + depth + BEV + tracking +
  trajectory + uncertainty, rendered as a 2x2 dashboard video, served via a
  Gradio app (`demo/app.py`) and a FastAPI/Celery/Postgres service in
  `platform/` (demoted to a side project on 2026-12-21).

## Environment

- Python: conda env `drive` (`/opt/miniconda3/envs/drive/bin/python`, 3.11,
  torch 2.13, timm 1.0, transformers 5.x). The base conda python has no torch.
- `pyproject.toml` is the single dependency spec (extras `demo`, `platform`,
  `dev`); `requirements.txt` just says `.[demo]`. The old
  `requirements_{spaces,api}.txt` were deleted; `platform/Dockerfile` installs
  from `pyproject.toml`.
- `drive` lacks sqlalchemy/pytest/celery. For tests, use a venv layered on it:
  `python -m venv --system-site-packages <dir> && <dir>/bin/pip install -e ".[demo,platform,dev]"`
  (or install the packages by hand).
- Run tests: `<venv>/bin/python -m pytest` (166 pass as of 2026-12-22). CI:
  `.github/workflows/tests.yml` (CPU torch, Python 3.11).
- Cached weights: MiDaS small + SegFormer-B2 (HF) + EfficientNet-B3 (timm) are
  already in `~/.cache`, plus D-FINE-M. Full pipeline is ~0.22 s/frame on the
  M3 Pro (MPS).
- Evaluation: `scripts/evaluate.py --root data/cityscapes [--limit N]` ->
  `results/phase0/`. Metrics live in `evaluation/metrics.py` (dataset-level
  confusion matrix; COCO AP with 101-point interpolation). Cityscapes
  (`leftImg8bit/`, `gtFine/`, `camera/`) is in `data/cityscapes` (git-ignored).
  Full val run ~23 min (SegFormer at native res is 2 s/image);
  `--skip ... --detectors dfine --update` re-runs one model and keeps the rest.
  Measured: SegFormer 64.2 mIoU at 256x512, D-FINE 31.4 AP zero-shot.
- Distance: `scripts/evaluate_kitti.py --root data/kitti` -> `results/phase2/`
  (helpers in `evaluation/kitti.py`). `training/{label_2,calib}` run every
  GT-box mode; without `image_2` the image size per calibration group is read
  off the label boxes (`image_sizes_from_labels`); only the `detected` mode
  needs the 12 GB images (not downloaded). Labels + calibration are in
  `data/kitti/` (git-ignored, as is `data/cityscapes/`). Modes: `oracle` =
  true f + per-set-up road plane fitted to the 3D labels; `level` = true f,
  1.65 m, horizon at the principal point (NOT the floor: KITTI cameras are
  tilted -1.1..+0.3 deg vs the road); `prior*`/`truefov*` = 90 deg / true FOV
  with none, horizon-only or joint self-calibration, one estimator per DRIVE
  (as the demo calibrates per video), from the devkit mapping in
  `data/kitti/devkit_object/mapping/` (`kitti.load_drive_mapping`: frame i is
  `train_mapping` line `train_rand[i]`, 1-based; checked: one focal length
  per day under this reading). Without it, or with `--per-day`, one per
  recording day. The oracle's road plane is per drive (>= 30 vehicle labels),
  else per day. GT = distance to the nearest bottom corner of the 3D box,
  which is what box-bottom ranging measures. Verified on synthetic KITTI:
  oracle mode recovers it exactly.
- Second camera: `scripts/evaluate_cityscapes3d.py` -> `results/phase2/
  cityscapes3d_val.*` (~1 min), helpers in `evaluation/cityscapes3d.py`.
  Needs `data/cityscapes/gtBbox3d/` (Cityscapes 3D). Conventions (ISO 8855
  x fwd / y left / z up; quaternion w,x,y,z; `sensor_T_ISO_8855` vehicle ->
  camera) were checked by projecting 3D boxes onto the labelled amodal 2D
  boxes (IoU 0.975; xyzw gives 0.78). Modes: `calibrated_full` (GT amodal
  boxes, extrinsics: the flat-road floor), `calibrated_raw` / `calibrated`
  (GT visible boxes, without / with the contact offset), `truefov_selfcal`,
  `prior_selfcal` (GT visible, offset); `detected_truefov[_raw]`,
  `detected_prior` = D-FINE boxes matched at IoU 0.5, self-calibrated from the
  detections; one estimator per city. Also applies the KITTI intervals.
- Contact offset fit: `scripts/fit_contact_offset.py` (Cityscapes 3D TRAIN,
  ~6 min) -> `results/phase2/contact_offset_train.*`; warns if
  `geometry.CONTACT_OFFSET_M` no longer matches. Never fit it on val.
- Tracking proxies (no GT): `scripts/tracking_report.py` -> `results/tracking/`.

## Pipeline (per frame), `inference/engine.py::DriveEngine.process_frame`

1. `_preprocess`: crop to 2:1 (keep BOTTOM of tall frames, centre wide ones),
   resize to **256x512**. Crop math lives in `models/geometry.compute_crop`
   (single source of truth, shared with the camera model).
2. **Detector** (`models/detector.py`): D-FINE-M `ustc-community/dfine-medium-obj2coco`
   (Apache-2.0) on the FULL-RES 2:1 crop squashed to 640x640 (it's trained
   squashed; aspect-preserving 640x1280 found fewer objects and was 1.6x
   slower), ~75 ms on MPS. The engine asks for scores down to the tracker's
   low threshold (0.1); only >= 0.5 starts tracks or votes for the horizon.
   COCO -> 8 pipeline classes (no 'rider'); `label_map_from_config` raises if a
   class is unmapped (this checkpoint spells motorcycle 'motorbike', which was
   silently dropped until 2026-12-21). `to_pipeline_detections` drops
   same-`CLASS_GROUP` duplicates at IoU > 0.7: HF post-processing returns one
   DETR query as both 'car' and 'truck' (32% of raw boxes on the clips).
   Boxes come back as floats in the 256x512 frame; range uses the float box,
   the tracker outputs int boxes. `is_ego_vehicle` drops the hood box (bottom 5%, >=60% wide,
   centred), which D-FINE labels 'car' at 0.9+. The dropped boxes feed
   `geometry.HoodEstimator` (per video: median of the lowest ego-box top per
   frame, ignoring tops in the top 35%, as vid2 also gets near-full-frame
   boxes; vid2 row 127, vid3 176, vid1 none). Rows at/below it are the ego
   zone: seg label `EGO_ZONE_LABEL` (255; overlay leaves it unpainted, BEV
   corridor ignores it), entropy 0, MiDaS normalised on rows above. MPS needs
   `_patch_mps_position_embeddings` (transformers builds pos-embeds in float64).
   `DriveEngine(detector='fcos')` restores the legacy custom FCOS head; the
   custom model is only loaded for that or `mc_dropout=True`.
3. **SegFormer-B2** (HF, frozen, run at 256x512) -> segmentation shown on screen.
   Softmax EMA alpha 0.55 across frames.
4. **MiDaS-small** -> relative inverse depth, min-max normalised per frame,
   EMA 0.35. **Visualisation only. Never use it for metric distance.**
5. **Metric range** (`models/geometry.py`): ground-plane model
   `Z = f*h/(y2 - v_horizon)` from each box bottom; lateral `X = (u-cx)Z/f`;
   1-sigma error `Z^2*sigma_v/(f*h)` with `sigma_v = box_edge_sigma_px(box)`
   (0.5 px + 4% of box height, fitted for filter consistency on vid1/vid3).
   Then `Z -= CONTACT_OFFSET_M[class]` (car 0.69, truck 1.04, bus/train 1.56,
   motorcycle 0.24, bicycle 0.28, person 0 m; floor 1 m): a detector box ends
   at the lowest VISIBLE point, behind the nearest corner. sigma uses the
   uncorrected ground range; X uses the corrected Z. The engine stores it as
   `det['range_offset_m']`; the tracker keeps it per track and re-expresses
   states through the ground range Z + d in `apply_camera_change`.
   `DriveEngine(contact_offset=False)` is the ablation. Apply it to detector
   boxes only, never to KITTI's 2D labels (projected 3D boxes).
   `HorizonEstimator(fit_height=True)` (engine default, `fit_cam_height`)
   fits `y2 = v_h + c * h/H_car` with Theil-Sen over the last 200 car boxes:
   intercept = horizon, slope = camera height. Horizon-only (fixed height)
   gives DISTANCE-DEPENDENT bias when the height prior is wrong (synthetic
   KITTI: -14% near, +9% far); the joint fit leaves only the FOV prior
   (HFOV 90 deg) as a constant scale. Needs 30 votes with spread in box
   height; falls back to horizon-only until then. Votes may sit anywhere in
   the top 3/4 of the frame (vid2's horizon is at row ~35).
6. `Tracker` (`models/prediction/tracker.py`): ByteTrack-style. Stage 1
   confident dets (>= 0.5) vs confirmed tracks; stage 2 low dets (0.1-0.5)
   keep alive tracks; stage 3 confirms tentative tracks (a new track is shown
   from its 2nd sighting, except on frame 1). Greedy matching on buffered IoU
   (C-BIoU: +30%, min 12 px) against Kalman-predicted boxes, gated by
   `CLASS_GROUP`; class = confidence-weighted majority vote. Lost tracks live
   `max_lost_s=1.5`. Per track a `RangeKF` (x, z, vx, vz; accel std 3 m/s^2;
   R from range/lateral sigma; outliers past chi2 13.8 down-weighted) gives
   `velocity` and `velocity_sigma` after 3 range updates. When the camera
   height/horizon estimate changes, `apply_camera_change` re-expresses all
   track states (otherwise it reads as motion); it skips states coasted below
   MIN_RANGE_M, and lost tracks coasted past the camera are dropped (they
   used to blow up: x scaled by z_new/1e-3 per update). TTC = Z / closing
   when closing > max(0.5 m/s, velocity_sigma). A 1D `ScaleKF` per track on
   K/h (box height; linear in time at constant closing) gives
   `expansion_rate` (= 1/TTC) and `expansion_sigma`, after 3 updates.
7. `TrajectoryPredictor.predict_from_state`: constant velocity from each
   track's Kalman state; hypotheses 1..K-1 sample velocity from its
   covariance (seeded per track id, so they don't flicker). 12 steps x 0.5 s.
8. Uncertainty panel: normalised predictive entropy of the displayed SegFormer
   EMA probabilities (fixed 0-1 scale). `DriveEngine(mc_dropout=True)` restores
   the legacy MC-dropout of the custom seg head (a different model; ablation
   only). `result['uncertainty_source']` says which one is in use.
9. Range intervals (`models/intervals.py`): each tracked object gets
   `range_interval_m` = the 90% interval from `models/range_intervals.json`
   (vehicle / pedestrian models; two-wheelers: None), ONLY when the video's
   FOV is known (`DriveEngine(hfov_deg=...)` or `set_hfov()`; None = unknown,
   ranges use the 90 deg prior and intervals are off). Applied to the KF range.
10. Forward-collision warning (`inference/fcw.py`, replaced `_compute_risk` on
   2026-12-21): the threat = in-path object (`|x| < 1.8 m`, valid range) with
   the shortest TTC, else the nearest in path. A box cut by the image side
   (within 2% of the width) is never in path unless it covers the centre
   column. TTC = the LATER of the range-rate TTC (`ttc_s`) and the
   box-expansion TTC (`ttc_scale_s`, needs expansion > 2 sigma); None unless
   both exist. On the clips range rate alone warned in 25-45% of frames (far
   boxes' range jitter); now (10 Hz) vid1 never, vid2 1.2 s (a real approach
   on a slower car), vid3 clear (it gave a caution at 7.5 Hz). Level: warning TTC <= 2.5 s,
   caution <= 4 s (design choice, not fitted; TTC measured on KITTI tracking,
   see `scripts/evaluate_kitti_ttc.py`, helpers `evaluation/kitti_tracking.py`,
   labels in `data/kitti/tracking/training/{label_02,calib}`; don't tune the
   rule on it, it is the only TTC ground truth),
   held 1 s of video time. TTC is FOV-free (range and closing speed scale
   together), so the warning works with an unknown FOV. `result['fcw']` =
   {level, raw_level, track_id, class_name, range_m, range_interval_m, ttc_s
   (the agreed one), ttc_range_s, ttc_scale_s}.
   `_get_scene_summary` builds its text from the same dict as the badge. The
   scene-type tag, "lane status" and risk score were REMOVED on 2026-12-21 as
   unvalidated; don't reintroduce rule-based labels without ground truth.
11. `CleanBEVRenderer`: road corridor from seg via the same camera model, EMA
    0.15; vehicles and trajectories drawn fresh.
Overlay (`visualization/camera.py`): range labels are neutral; only the
warning's object is coloured by level and carries its interval; badge
`fcw_badge_text`; a red frame border while the level is 'warning'. Tags
(`detection_tags`) and range labels are placed warning object first, then
nearest first; a tag that would overlap shrinks to '#id', then is dropped
(rows of parked cars). The red "<< closing" text was removed (2026-12-22):
every parked car read as closing, and the badge carries the warning.

Video loop (`inference/video.py`): `sampling` takes every
`stride = round(fps / 10)`-th frame (TARGET_HZ 10, KITTI's rate, where TTC and
the warning were evaluated) from the start, at most MAX_FRAMES 150 (15 s);
longer videos are cut, not thinned (the old `total // 80` ran a one-minute
upload at ~1 Hz). It calls `engine.reset(frame_dt=stride/fps)` first, and
`write_video(video_path, results, stride, out)` re-reads the source: frames
between processed ones are the real image with track boxes/ranges
interpolated (`interpolate_result`), depth/entropy blended, seg/FCW/BEV from
the nearer processed frame (the old dashboard cross-fade showed every label
twice). `to_model_frame` (engine) is the crop+resize both use.

## Conventions and invariants

- Model frame is 256 (H) x 512 (W), **RGB** everywhere. Every canvas that
  reaches `visualization/composer.py` is RGB: don't hand BGR colours to cv2
  drawing calls (this caused two colour bugs).
- World frame: ego at origin, **X right, Z forward**, metres. BEV: 480x480,
  0.25 m/px, ego at row 384 (`models/bev/clean_bev.py`).
- Per-video state lives in the engine (`camera`, `horizon`, EMAs, tracker).
  `engine.reset(frame_dt=...)` must be called per video (and `set_hfov()`
  before it if the FOV changes); the Gradio app shares one engine across
  users, so `demo/app.py` sets the FOV and runs one request at a time
  (`concurrency_limit=1` on the button plus `_engine_lock`).
- Detection dict keys: `box, class_id, class_name, confidence, track_id,
  world_x, world_z, range_sigma, lateral_sigma, range_valid, range_offset_m,
  velocity (m/s, - = closing), velocity_sigma (None until 3 updates), ttc_s,
  range_interval_m ((lo, hi) or None), expansion_rate, expansion_sigma (1/s,
  None until 3 updates), ttc_scale_s, contact_visible, range_is_bound`.
  `contact_visible` (`geometry.contact_visible`): False when the box is cut by
  an image side (`cut_by_side`, also used by the FCW), the bottom border or
  the hood, or (2026-12-22) ends on an occluder in THIS frame's SegFormer
  argmax (`label_under_box`: most common label in 3 rows under the box,
  middle half of its width, in `OCCLUDER_CLASSES` = wall, fence, pole,
  vegetation, person, rider, bicycle; not car); the tracker then takes no
  range from it. Measured by `scripts/study_contact_occlusion.py` (proposed
  on val, confirmed on train: 2.2% of vehicles, median error 25% vs 11%).
  KITTI evaluations have no images, so they never apply it. `range_is_bound`: the
  track has no range filter yet and its range is the raw (upper-bound) one;
  shown as "<4m", no interval. Result keys include `fcw` (with
  `range_is_bound`), `fov_known`, `ego_row` (hood row or None).

## Layout

- `models/`: `detector.py` (D-FINE wrapper, class map, ego filter),
  `backbone.py` (EffNet-B3+FPN+Dropout2d), `heads/` (FPN seg, FCOS),
  `segformer_module.py`, `depth_module.py`, `geometry.py` (camera,
  ranging, horizon), `intervals.py` (run-time range intervals),
  `bev/clean_bev.py` (BEV renderer), `prediction/` (tracker, trajectory).
- `inference/`: `engine.py` (per-frame pipeline), `fcw.py` (collision
  warning), `video.py` (frame sampling, smooth output).
- `training/`, `data/`: Cityscapes seg(+det) training. Checkpoint
  `checkpoints/best_model.pt` = joint seg+det, epoch 40, val mIoU 0.585 @256x512.
- `visualization/`: camera overlays, depth/uncertainty panels, composer (2x2,
  1280x720; `_fit_panel` keeps the 2:1 aspect and puts the label in a 40 px bar).
- `platform/`: NOT a Python package (the name would shadow stdlib `platform`).
  It holds `api/` (FastAPI, Celery worker, ORM models, event detector, plus
  `demo_db.py`/`demo_storage.py` used by the Gradio History tab; the demo's
  SQLite file, `DEMO_DB_PATH`, uses create_all, and a file whose tables no
  longer match the models is moved to `<file>.old-schema` at startup; run the
  app from the test venv, as `drive` lacks sqlalchemy), `alembic/` +
  `alembic.ini` (paths via `%(here)s`), Dockerfile + compose (build context =
  repo root) and smoke scripts. Import `api` with `platform/` on the path:
  pytest does this via `pythonpath`, `demo/app.py` inserts it, and Docker sets
  `PYTHONPATH`. `worker.py` and `demo_storage.py` share `services/results_writer.py`
  (frame, detection and event rows).
  Migration 002 dropped `scene_type`/`lane_status` and `LANE_DRIFT`; 003
  replaced `frame_results.risk_score` with `fcw_level` + `lead_ttc_s` and the
  `HIGH_RISK` event type with `FCW_WARNING` (tested up/down on SQLite).
- `evaluation/`: `metrics.py` (mIoU, COCO AP), `kitti.py` (label/calib
  parsing, nearest-corner GT, crop mapping, road-plane fit, range-error
  summary, drive mapping), `cityscapes3d.py` (3D-box parsing, projection,
  nearest-corner GT, calibrated camera), `conformal.py` (split conformal range intervals: shape
  sqrt(1 + (Z/z0)^2), quantile, coverage), `kitti_tracking.py` (tracking
  labels, ground-truth TTC, warning agreement, and `run_sequence`: label
  boxes through geometry + tracker + FCW for one sequence).
- Phase 3 intervals: `scripts/calibrate_range_intervals.py` (~10 min: runs
  D-FINE on Cityscapes train + val; `--no-cityscapes` for KITTI only) ->
  `results/phase3/` and `models/range_intervals.json` (per group: z0, q at
  68/90%), read at run time by `models/intervals.py`. TRUE FOV, self-calibrated
  per drive / city. Vehicles: KITTI GT boxes + Cityscapes 3D train (D-FINE
  boxes, contact offset), `conformal.calibrate_worst_group` (pooled z0, the
  larger per-camera q: Cityscapes' 0.171 vs KITTI's 0.127). At 90%: 90.9% on
  Cityscapes val cities (79-94% per city), 95.9% on held-out KITTI drives.
  KITTI-only fit (reported, not shipped): 90.0% held-out drives, 74-97% per
  held-out day, 82% on Cityscapes, 64% with the FOV guessed. Pedestrians:
  KITTI only. Keep the box-noise sigma for the Kalman filter: the interval
  error (road shape, horizon) persists over a track, so it does not belong in R.
- `tests/` is pytest (166 tests, incl. `test_kitti_tracking`: `test_geometry`, `test_metrics`,
  `test_detector`, `test_tracker`, `test_kitti`, `test_conformal`, `test_cityscapes3d`,
  `test_fcw`, `test_engine_helpers`, plus
  `test_api`, `test_event_detector` and `test_demo_db` for the platform). `scripts/test_*.py`
  are manual smoke scripts.

## Gotchas

- Hugging Face Space: `scripts/build_space.py --out <dir outside the repo>`
  copies the git-tracked files the demo needs (data, inference, models,
  visualization, platform/api, demo clips) and writes the Space README header
  (sdk gradio, `app_file: demo/app.py`), `requirements.txt`, `packages.txt`
  (ffmpeg). The user uploads it with their own account (`hf upload ...
  --repo-type space`); the repo can't be pushed as is (files > 10 MB outside
  LFS in its history). `NEURALDRIVE_DEVICE=cpu` forces the app's device.
- Showcase video: `scripts/make_showcase_video.py` -> `debug_outputs/showcase.mp4`
  (git-ignored), from the precomputed demos and `docs/assets/ttc_kitti.png`;
  its result card copies README numbers (update both).
- `demo/precomputed/*.mp4` must be regenerated after ANY pipeline change:
  `python scripts/precompute_demos.py --force` (~1.5 min for all three).
- Detector evaluation (`scripts/evaluate.py --detectors fcos dfine`): the
  headline is 7 classes with rider merged into person (COCO has no rider),
  with the ego filter applied to both. Checked: D-FINE scored on its own
  boxes, written as full-res instance masks, gives AP50 = 100, so the GT and
  prediction frames line up.
- Tracker tuning was done by replaying cached detections (all frames of the
  three clips at score >= 0.1) through geometry + tracker; the proxies are in
  `scripts/tracking_report.py`. vid2's near-range NIS was ~15 under 20 m;
  the cause was an overtaking car cut by the image side (not the hood), fixed
  by `contact_visible`: now 2.5 at 8 Hz. At 10 Hz (12 Hz for vid2) it was
  10.2 under 20 m, all from oncoming cars behind the concrete median (8-13 m
  left): the wall hides their wheels, boxes end at its top and read too far.
  Not a filter problem (a 30 m/s velocity prior changed nothing and added 2
  noisy KITTI false warnings); fixed by the occluder test in
  `contact_visible` (SegFormer labels the median 'wall'): now 1.7 under 20 m,
  3.1 overall. Still don't tune noise on vid2 alone.
- The on-screen range sigma covers box noise only, not calibration or road
  shape: on KITTI 1-sigma coverage is 31% under the oracle, 14% with the FOV
  prior. KITTI headline (GT boxes, per drive): true FOV + self-cal
  4.4/5.8/8.2/15.2% median by range bin; road-plane oracle 3.8/4.9/7.0/10.8%;
  the 90 deg prior adds a constant -13% (-55% on Cityscapes' 48.7 deg lens).
  Cityscapes 3D end to end (D-FINE, true FOV, contact offset):
  7.6/7.3/12.4/17.5% (14.6/10.5/12.7/18.2% without the offset).
- Under a guessed FOV the contact offset (true metres) is subtracted from
  wrongly scaled ranges and adds to the error (-48% -> -57% under 10 m on
  Cityscapes). Expected; the FOV has to be known for absolute range.
- Big binaries are committed to git (clips 95 MB, checkpoint 57 MB).
- Sample clips: vid1 3840x2160@30, vid2 1920x1080@23.98, vid3 1920x1080@29.97
  (vid2/vid3 show the ego hood: the detector's ego filter drops its box, but
  segmentation still labels it road).
