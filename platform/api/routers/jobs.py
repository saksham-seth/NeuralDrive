from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from api.database import get_db
from api.models.video import Video
from api.schemas.video import JobStatus
from api.worker import celery_app

router = APIRouter(prefix="/jobs", tags=["jobs"])


@router.get("/{job_id}", response_model=JobStatus)
async def get_job_status(job_id: str, db: AsyncSession = Depends(get_db)):
    """
    Poll job status. Returns real-time progress (0-100) while processing.

    Celery stores task state + metadata in Redis. The worker calls
    update_state() after each frame, so this endpoint reflects actual
    pipeline progress rather than a binary pending/done.
    """
    task    = celery_app.AsyncResult(job_id)
    state   = task.state

    state_map = {
        "PENDING": "pending",
        "STARTED": "processing",
        "SUCCESS": "complete",
        "FAILURE": "failed",
        "RETRY"  : "processing",
    }
    display_status = state_map.get(state, state.lower())

    video_id = None
    progress = None
    error    = None

    if state == "STARTED" and isinstance(task.info, dict):
        # Read progress metadata written by update_state() in the worker
        progress = task.info.get("progress", 0)
        video_id = task.info.get("video_id")

    elif state == "SUCCESS" and task.result:
        progress = 100
        video_id = task.result.get("video_id")

    elif state == "FAILURE":
        error = str(task.info) if task.info else "Unknown error"

    # Fallback: decode video_id from job_id format "job_{video_id}_{uuid8}"
    if video_id is None and job_id.startswith("job_"):
        parts = job_id.split("_")
        if len(parts) >= 2:
            try:
                video_id = int(parts[1])
            except ValueError:
                pass

    # Cross-check with DB (DB is always the source of truth for final state)
    if video_id:
        result = await db.execute(select(Video).where(Video.id == video_id))
        video  = result.scalar_one_or_none()
        if video:
            display_status = video.status.value
            if video.error_msg:
                error = video.error_msg
            if display_status == "complete":
                progress = 100

    return JobStatus(
        job_id   = job_id,
        status   = display_status,
        video_id = video_id,
        progress = progress,
        error    = error,
    )