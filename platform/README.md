# NeuralDrive platform

An engineering side project. It serves the perception pipeline from the repo root as a
batch-processing service, separate from the research code.

- **FastAPI** (`api/main.py`): upload clips, poll jobs, query videos, events and analytics
- **Celery + Redis** (`api/worker.py`): runs `DriveEngine` on uploaded clips in the background
- **Postgres + SQLAlchemy + Alembic** (`api/models/`, `alembic/`): frames, detections, safety events
- **Event detection** (`api/services/event_detector.py`): `FCW_WARNING` (frames where the
  engine's forward-collision warning is on, with the shortest TTC), plus `CLOSE_FOLLOWING` and
  `PEDESTRIAN_ALERT` windows from per-frame results. The last two are rule-based and unvalidated.

The Gradio demo's History and Analytics tabs reuse the same models through a SQLite
database (`api/demo_db.py`, `api/demo_storage.py`).

## Run

Run everything from the **repo root**. Settings come from `.env` there (see `.env.example`).

```bash
pip install -e ".[platform]"
docker compose -f platform/docker-compose.yml up --build      # db, redis, api, worker, flower
```

Without Docker (Postgres and Redis already running):

```bash
export PYTHONPATH=platform
alembic -c platform/alembic.ini upgrade head
uvicorn api.main:app --port 8000
celery -A api.worker.celery_app worker --concurrency=1
```

Tests live in the repo's `tests/` (`test_api.py`, `test_event_detector.py`); run `pytest` from the root.

## Migrations

| Revision | Change |
|---|---|
| 001 | initial tables |
| 002 | drop `frame_results.scene_type` / `lane_status` and the `LANE_DRIFT` event type (heuristics removed from the pipeline) |
| 003 | replace `risk_score` with `fcw_level` and `lead_ttc_s`, and the `HIGH_RISK` event type with `FCW_WARNING` |

`platform/` is deliberately not a Python package. Python's standard library has a `platform`
module that a package of that name would shadow. Put `platform/` on `PYTHONPATH` and import `api`.
