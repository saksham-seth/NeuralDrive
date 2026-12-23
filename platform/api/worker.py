import os
import sys
import torch

# platform/api/worker.py -> repo root, so the worker can import the pipeline
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')

from datetime import datetime, timezone

from billiard.exceptions import WorkerLostError
from celery.signals import task_failure
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from api.celery_app import PROCESS_VIDEO, celery_app
from api.config import settings
from api.models import Video, VideoStatus
from api.services.results_writer import write_results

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
        _drive_engine = DriveEngine(device=torch.device(device_str))
    return _drive_engine


@celery_app.task(bind=True, name=PROCESS_VIDEO, max_retries=1)
def process_video_task(self, video_id: int, file_path: str) -> dict:
    from inference.video import process_video, source_size

    with SyncSession() as db:
        video = db.get(Video, video_id)
        if video is None:                               # deleted while it waited
            return {"video_id": video_id, "status": "deleted"}
        if video.status == VideoStatus.COMPLETE:        # delivered twice by the queue
            return {"video_id": video_id, "status": "complete"}
        video.status = VideoStatus.PROCESSING
        db.commit()

    def progress(done, total):
        # Kept in the result store, where GET /jobs/{job_id} reads it. STARTED is
        # a valid Celery state that the framework keeps until the task ends.
        self.update_state(state='STARTED', meta={'progress': min(99, int(100 * done / total))})

    try:
        results, src_fps, stride = process_video(file_path, _get_drive_engine(), progress_callback=progress)
        if not results:
            raise FileNotFoundError(f"No frames in {file_path}")

        with SyncSession() as db:
            video = db.get(Video, video_id, with_for_update=True)
            if video is None:                           # deleted while it was processed
                return {"video_id": video_id, "status": "deleted"}
            video.fps          = src_fps
            video.width, video.height = source_size(file_path)
            video.duration_s   = len(results) * stride / max(src_fps, 1)
            events = write_results(db, video_id, results, src_fps, stride)
            video.status       = VideoStatus.COMPLETE
            video.processed_at = datetime.now(timezone.utc)
            db.commit()
    except FileNotFoundError:
        raise                                           # the same again on a second try
    except Exception as exc:
        raise self.retry(exc=exc, countdown=10)         # raises exc itself after the last try

    return {
        "video_id"    : video_id,
        "frames"      : len(results),
        "events_found": len(events),
        "status"      : "complete",
    }


@task_failure.connect
def mark_failed(sender=None, exception=None, args=None, **_):
    """
    Record a job that has failed for good. A signal rather than an `except` in the
    task, because it also comes when the task's process was killed (out of memory,
    say); the video would otherwise stay 'processing' for ever.
    """
    if getattr(sender, 'name', None) != PROCESS_VIDEO or not args:
        return
    if isinstance(exception, FileNotFoundError):
        message = "The video could not be read."
    elif isinstance(exception, WorkerLostError):
        message = "The worker stopped while processing this video."
    else:
        message = f"Processing failed ({type(exception).__name__}). The worker's log has the details."
    with SyncSession() as db:
        video = db.get(Video, args[0])
        if video is not None and video.status != VideoStatus.COMPLETE:
            video.status    = VideoStatus.FAILED
            video.error_msg = message
            db.commit()
