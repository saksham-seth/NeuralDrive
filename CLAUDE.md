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
- Run tests: `<venv>/bin/python -m pytest` (61 pass as of 2026-12-21). CI:
  `.github/workflows/tests.yml` (CPU torch, Python 3.11).
- Cached weights: MiDaS small + SegFormer-B2 (HF) + EfficientNet-B3 (timm) are
  already in `~/.cache`, plus D-FINE-M. Full pipeline is ~0.22 s/frame on the
  M3 Pro (MPS).
- Evaluation: `scripts/evaluate.py --root data/cityscapes [--limit N]` ->
  `results/phase0/`. Metrics live in `evaluation/metrics.py` (dataset-level
  confusion matrix; COCO AP with 101-point interpolation). Cityscapes is not
  downloaded yet (needs `leftImg8bit/`, `gtFine/`, `camera/` under `data/cityscapes`).

## Pipeline (per frame), `inference/engine.py::DriveEngine.process_frame`

1. `_preprocess`: crop to 2:1 (keep BOTTOM of tall frames, centre wide ones),
   resize to **256x512**. Crop math lives in `models/geometry.compute_crop`
   (single source of truth, shared with the camera model).
2. **Detector** (`models/detector.py`): D-FINE-M `ustc-community/dfine-medium-obj2coco`
   (Apache-2.0) on the FULL-RES 2:1 crop squashed to 640x640 (it's trained
   squashed; aspect-preserving 640x1280 found fewer objects and was 1.6x
   slower), conf 0.5, ~75 ms on MPS. COCO -> 8 pipeline classes (no 'rider').
   Boxes come back as floats in the 256x512 frame; the engine computes range
   from the float box, then rounds `det['box']` to ints (the tracker and cv2
   need ints). `is_ego_vehicle` drops the hood box (bottom 5%, >=60% wide,
   centred), which D-FINE labels 'car' at 0.9+. MPS needs
   `_patch_mps_position_embeddings` (transformers builds pos-embeds in float64).
   `DriveEngine(detector='fcos')` restores the legacy custom FCOS head; the
   custom model is only loaded for that or `mc_dropout=True`.
3. **SegFormer-B2** (HF, frozen, run at 256x512) -> segmentation shown on screen.
   Softmax EMA alpha 0.55 across frames.
4. **MiDaS-small** -> relative inverse depth, min-max normalised per frame,
   EMA 0.35. **Visualisation only. Never use it for metric distance.**
5. **Metric range** (`models/geometry.py`): ground-plane model
   `Z = f*h/(y2 - v_horizon)` from each box bottom; lateral `X = (u-cx)Z/f`;
   1-sigma error `Z^2*sigma_v/(f*h)`. Camera prior: HFOV 90 deg, height 1.35 m
   (`DriveEngine(hfov_deg, cam_height_m)`). Horizon is self-calibrated online
   from car box *heights* (`HorizonEstimator`).
6. `IoUTracker` (greedy IoU, box EMA 0.6, world EMA 0.35) -> velocity via
   line fit over last <=12 positions, in **m/s** (`dt = engine.frame_dt`).
   TTC = Z / closing speed when closing > 0.5 m/s.
7. `TrajectoryPredictor`: constant velocity in the ego frame, K=5 (hyp 0
   deterministic), 12 steps x 0.5 s.
8. Uncertainty panel: normalised predictive entropy of the displayed SegFormer
   EMA probabilities (fixed 0-1 scale). `DriveEngine(mc_dropout=True)` restores
   the legacy MC-dropout of the custom seg head (a different model; ablation
   only). `result['uncertainty_source']` says which one is in use.
9. Heuristics: `_compute_risk` (called with uncertainty=None; range and count
   rules only) and `_get_scene_summary` (text). The scene-type tag and the
   "lane status" (road-mask centroid) were REMOVED on 2026-12-21 as unvalidated;
   don't reintroduce rule-based labels without ground truth to test them on.
10. `CleanBEVRenderer`: road corridor from seg via the same camera model, EMA
    0.15; vehicles and trajectories drawn fresh.

Video loop (`inference/video.py`): samples `max_frames=80` at
`stride = total // 80`, calls `engine.reset(frame_dt=stride/fps)` first, and
writes output with linear cross-fades between processed frames.

## Conventions and invariants

- Model frame is 256 (H) x 512 (W), **RGB** everywhere. Every canvas that
  reaches `visualization/composer.py` is RGB: don't hand BGR colours to cv2
  drawing calls (this caused two colour bugs).
- World frame: ego at origin, **X right, Z forward**, metres. BEV: 480x480,
  0.25 m/px, ego at row 384 (`models/bev/clean_bev.py`).
- Per-video state lives in the engine (`camera`, `horizon`, EMAs, tracker).
  `engine.reset(frame_dt=...)` must be called per video; the Gradio app shares
  one engine across users, so concurrent requests would corrupt state.
- Detection dict keys: `box, class_id, class_name, confidence, track_id,
  world_x, world_z, range_sigma, range_valid, velocity (m/s, - = closing), ttc_s`.

## Layout

- `models/`: `detector.py` (D-FINE wrapper, class map, ego filter),
  `backbone.py` (EffNet-B3+FPN+Dropout2d), `heads/` (FPN seg, FCOS),
  `segformer_module.py`, `depth_module.py`, `geometry.py` (camera,
  ranging, horizon), `bev/clean_bev.py` (renderer; `bev/projection.py` is now
  unused legacy), `prediction/` (tracker, trajectory).
- `training/`, `data/`: Cityscapes seg(+det) training. Checkpoint
  `checkpoints/best_model.pt` = joint seg+det, epoch 40, val mIoU 0.585 @256x512.
- `visualization/`: camera overlays, depth/uncertainty panels, composer (2x2,
  1280x720; `_fit_panel` keeps the 2:1 aspect and puts the label in a 40 px bar). `visualization/bev_renderer.py` holds a duplicate, unused renderer.
- `platform/`: NOT a Python package (the name would shadow stdlib `platform`).
  It holds `api/` (FastAPI, Celery worker, ORM models, event detector, plus
  `demo_db.py`/`demo_storage.py` used by the Gradio History tab), `alembic/` +
  `alembic.ini` (paths via `%(here)s`), Dockerfile + compose (build context =
  repo root) and smoke scripts. Import `api` with `platform/` on the path:
  pytest does this via `pythonpath`, `demo/app.py` appends it, and Docker sets
  `PYTHONPATH`. `worker.py` and `demo_storage.py` duplicate the save logic.
  Migration 002 dropped `scene_type`/`lane_status` and `LANE_DRIFT`.
- `tests/` is pytest (61 tests: `test_geometry`, `test_metrics`,
  `test_detector`, plus `test_api` and `test_event_detector` for the platform). `scripts/test_*.py` are manual
  smoke scripts.
- Empty placeholder files: `scripts/{export_onnx,run_inference}.py`.

## Gotchas

- `demo/precomputed/*.mp4` must be regenerated after ANY pipeline change:
  `python scripts/precompute_demos.py --force` (~1.5 min for all three).
- Detector evaluation (`scripts/evaluate.py --detectors fcos dfine`): the
  headline is 7 classes with rider merged into person (COCO has no rider),
  with the ego filter applied to both. Checked: D-FINE scored on its own
  boxes, written as full-res instance masks, gives AP50 = 100, so the GT and
  prediction frames line up.
- `scripts/test_final.py` asserts `bev_grid` shape, but `bev_grid` is None.
- Big binaries are committed to git (clips 95 MB, checkpoint 57 MB).
- Sample clips: vid1 3840x2160@30, vid2 1920x1080@23.98, vid3 1920x1080@29.97
  (vid2/vid3 show the ego hood: the detector's ego filter drops its box, but
  segmentation still labels it road).
