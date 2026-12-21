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
from api.models.frame_result import FrameResult
from api.models.detection import Detection
from api.models.event import Event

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
        _drive_engine = DriveEngine(
            checkpoint_path=checkpoint,
            device=torch.device(device_str),
        )
    return _drive_engine


@celery_app.task(bind=True, name="process_video", max_retries=1)
def process_video_task(self, video_id: int, file_path: str) -> dict:
    from inference.video import process_video
    from api.services.event_detector import detect_events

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

            total_frames  = len(results)
            frame_records = []

            for i, r in enumerate(results):
                # ── PROGRESS REPORTING ──────────────────────────────────────
                # update_state pushes metadata to Redis so polling clients
                # see real progress rather than a binary pending/complete.
                # STARTED is a valid Celery state and will not be overwritten
                # by the framework until the task finishes.
                self.update_state(
                    state='STARTED',
                    meta={
                        'progress'      : int(100 * i / total_frames),
                        'current_frame' : i,
                        'total_frames'  : total_frames,
                        'video_id'      : video_id,
                    },
                )
                # ── END PROGRESS ────────────────────────────────────────────

                timestamp_s   = (i * stride) / max(src_fps, 1)
                detections    = r.get('detections', [])
                n_vehicles    = sum(1 for d in detections
                                    if d.get('class_name') in
                                    ('car','truck','bus','motorcycle'))
                n_pedestrians = sum(1 for d in detections
                                    if d.get('class_name') == 'person')

                fr = FrameResult(
                    video_id      = video_id,
                    frame_idx     = i,
                    timestamp_s   = round(timestamp_s, 3),
                    fcw_level     = r['fcw']['level'],
                    lead_ttc_s    = (round(r['fcw']['ttc_s'], 3) if r['fcw']['ttc_s'] is not None else None),
                    n_vehicles    = n_vehicles,
                    n_pedestrians = n_pedestrians,
                )
                db.add(fr)
                db.flush()

                for det in detections:
                    db.add(Detection(
                        frame_id   = fr.id,
                        class_name = det.get('class_name', ''),
                        confidence = round(det.get('confidence', 0), 4),
                        distance_m = round(det['world_z'], 2) if det.get('world_z') is not None else None,
                        track_id   = det.get('track_id'),
                        world_x    = round(det['world_x'], 3) if det.get('world_x') is not None else None,
                        world_z    = round(det['world_z'], 3) if det.get('world_z') is not None else None,
                    ))

                frame_records.append({
                    'timestamp_s'  : timestamp_s,
                    'fcw_level'    : r['fcw']['level'],
                    'lead_ttc_s'   : r['fcw']['ttc_s'],
                    'detections'   : detections,
                    'n_vehicles'   : n_vehicles,
                    'n_pedestrians': n_pedestrians,
                })

            db.flush()

            events = detect_events(frame_records)
            for ev in events:
                db.add(Event(
                    video_id   = video_id,
                    event_type = ev['event_type'],
                    severity   = ev['severity'],
                    start_s    = ev['start_s'],
                    end_s      = ev['end_s'],
                    peak_value = ev.get('peak_value'),
                    details    = ev.get('details'),
                ))

            video.status       = VideoStatus.COMPLETE
            video.processed_at = datetime.now(timezone.utc)
            db.commit()

            return {
                "video_id"    : video_id,
                "frames"      : total_frames,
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