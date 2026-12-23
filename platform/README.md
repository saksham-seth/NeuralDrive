# NeuralDrive platform

The collision-warning pipeline as a batch service: upload a clip over HTTP, a background worker
processes it, and the warnings, distances and tracks can be queried from a database.

```
 client ──▶ FastAPI ──▶ Redis ──▶ Celery worker (detector, tracker, warning)
               │                        │
               └─────── Postgres ◀──────┘
```

- **FastAPI** (`api/main.py`) takes uploads and answers queries. It does not load PyTorch.
- **Celery and Redis** (`api/worker.py`) process one clip at a time and report progress after every frame.
- **Postgres**, SQLAlchemy and Alembic (`api/models/`, `alembic/`) hold videos, frames, detections and events.
- **Events** (`api/services/event_detector.py`): `FCW_WARNING` is the pipeline's collision warning, with the
  shortest time to collision. `CLOSE_FOLLOWING` and `PEDESTRIAN_ALERT` are simple rules that have not
  been tested against labelled data.

It runs on your own machine. The public demo on Hugging Face is a separate, simpler app (`demo/`).

## Run with Docker

From the repo root:

```bash
docker compose -f platform/docker-compose.yml up --build
```

This starts Postgres, Redis, the API, the worker and Flower, and creates the tables. The first clip takes
longer, as the worker downloads the model weights. The containers use the CPU only.

- API: http://localhost:8000/docs
- Flower, the job monitor: http://localhost:5555

There is no login, so the ports are open on your machine only. To choose the database password, copy
`.env.example` to `.env` and change `DB_PASSWORD` before the first start.

## Run without Docker

With Postgres and Redis running. This way the worker uses the GPU, on a Mac as well.

```bash
pip install -e ".[platform]"
cp .env.example .env                                # set the database password
createdb neuraldrive
export PYTHONPATH=platform
alembic -c platform/alembic.ini upgrade head
uvicorn api.main:app --port 8000
celery -A api.worker.celery_app worker --concurrency=1      # in a second terminal
```

## Use

```bash
pip install httpx
python platform/client.py my_clip.mp4
```

or over HTTP:

```bash
curl -F "file=@my_clip.mp4" localhost:8000/videos/analyze
# {"job_id": "job_1_f3a964dc", "video_id": 1, "status": "pending", ...}
curl localhost:8000/jobs/job_1_f3a964dc
# {"job_id": "job_1_f3a964dc", "status": "processing", "video_id": 1, "progress": 46, "error": null}
curl "localhost:8000/events?video_id=1"
# [{"event_type": "FCW_WARNING", "severity": "high", "start_s": 4.5, "end_s": 6.0, "details": {"min_ttc_s": 0.97}, ...}]
```

| Request | |
|---|---|
| `POST /videos/analyze` | upload a clip (up to 500 MB; the first 15 s are analysed) |
| `GET /jobs/{job_id}` | status and progress |
| `GET /videos`, `GET /videos/{id}` | all videos, or one with its summary |
| `DELETE /videos/{id}` | delete a video, its results and its file |
| `GET /events`, `GET /events/videos/{id}` | events, by video, type or severity |
| `GET /analytics` | totals over all videos |
| `GET /analytics/timeline/{id}` | warning level and time to collision, frame by frame |

## When something fails

- An unreadable or oversized file is refused at upload.
- If the queue is down, the upload is refused and nothing is kept.
- A job that fails is marked `failed` with a reason, after a second try if that could help. This also holds
  when the worker's process was killed, for example for lack of memory.
- A job delivered twice is stored once.
- A video can be deleted while it is waiting or being processed.

## Tests

`tests/test_api.py` and `tests/test_event_detector.py` need nothing running. `tests/test_platform_db.py`
goes from upload to deletion on a real Postgres, and runs all migrations in both directions; it needs an
empty database, named in `PLATFORM_TEST_DB`. On GitHub, both run on every push, and a second workflow
builds the containers and sends a clip through them when the service or the pipeline changes.

## Migrations

| Revision | Change |
|---|---|
| 001 | initial tables |
| 002 | drop `scene_type`, `lane_status` and the `LANE_DRIFT` event, which were never validated |
| 003 | replace `risk_score` with `fcw_level` and `lead_ttc_s`, and `HIGH_RISK` events with `FCW_WARNING` |
| 004 | time zones on the video times, `NOT NULL` on counts and `created_at` |

`platform/` is not a Python package on purpose: Python's standard library has a module of that name. Put
`platform/` on `PYTHONPATH` and import `api`.
