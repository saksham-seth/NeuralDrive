import os
import sys
import torch

# platform/api/worker.py -> repo root, so the worker can import the pipeline
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')

from datetime import datetime, timezone
from celery import Celery
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from api.config import settings
from api.models.video import Video, VideoStatus
from api.services.results_writer import write_results

celery_app = Celery(
    "neuraldrive",
    broker=settings.celery_broker_url,
    backend=settings.celery_result_backend,
)
celery_app.conf.update(
    task_serializer   = "json",
    result_serializer = "json",
    accept_content    = ["json"],
    task_track_started= True,
    task_acks_late    = True,
)

_sync_url  = settings.database_url.replace("postgresql+asyncpg", "postgresql+psycopg2")
_engine    = create_engine(_sync_url, pool_pre_ping=True)
SyncSession= sessionmaker(_engine, autocommit=False, autoflush=False)

_drive_engine = None


def _get_drive_engine():
    global _drive_engine
    if _drive_engine is None:
        from inference.engine import DriveEngine
        device_str = (
            "mps"  if torch.backends.mps.is_available()  else
            "cuda" if torch.cuda.is_available()           else
            "cpu"
        )
        checkpoint = os.environ.get("MODEL_PATH", "checkpoints/best_model.pt")
        _drive_engine = DriveEngine(checkpoint_path=checkpoint, device=torch.device(device_str))
    return _drive_engine


@celery_app.task(bind=True, name="process_video", max_retries=1)
def process_video_task(self, video_id: int, file_path: str) -> dict:
    from inference.video import process_video

    with SyncSession() as db:
        video = db.get(Video, video_id)
        if not video:
            raise ValueError(f"Video {video_id} not found")

        try:
            video.status = VideoStatus.PROCESSING
            db.commit()

            engine  = _get_drive_engine()
            results, src_fps, stride = process_video(file_path, engine, max_frames=80)

            if not results:
                raise RuntimeError("Inference produced no results")

            h, w         = results[0]['rgb'].shape[:2]
            video.fps    = src_fps
            video.width  = w
            video.height = h
            video.duration_s = len(results) * stride / max(src_fps, 1)
            db.flush()

            def progress(i, n):
                # Pushed to the result backend, so polling clients see real
                # progress rather than a binary pending/complete. STARTED is a
                # valid Celery state the framework keeps until the task ends.
                self.update_state(state='STARTED', meta={
                    'progress': int(100 * i / n), 'current_frame': i,
                    'total_frames': n, 'video_id': video_id})

            events = write_results(db, video_id, results, src_fps, stride, on_frame=progress)

            video.status       = VideoStatus.COMPLETE
            video.processed_at = datetime.now(timezone.utc)
            db.commit()

            return {
                "video_id"    : video_id,
                "frames"      : len(results),
                "events_found": len(events),
                "status"      : "complete",
            }

        except Exception as exc:
            db.rollback()
            try:
                video.status    = VideoStatus.FAILED
                video.error_msg = str(exc)[:1000]
                db.commit()
            except Exception:
                pass
            raise self.retry(exc=exc, countdown=10) if self.request.retries < 1 else exc