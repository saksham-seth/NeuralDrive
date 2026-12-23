import re

from fastapi import APIRouter, Depends, HTTPException
from fastapi.concurrency import run_in_threadpool
from kombu.exceptions import OperationalError
from redis.exceptions import RedisError
from sqlalchemy.ext.asyncio import AsyncSession

from api.celery_app import celery_app
from api.database import get_db
from api.models.video import Video, VideoStatus
from api.schemas.video import JobStatus

router = APIRouter(prefix="/jobs", tags=["jobs"])

JOB_ID = re.compile(r"job_(\d{1,9})_[0-9a-f]{8}")      # made by POST /videos/analyze


def _progress(job_id: str) -> int | None:
    """Percent done, as the worker reports it after every frame."""
    try:
        info = celery_app.AsyncResult(job_id).info
    except (OperationalError, RedisError):
        return None
    return info.get("progress") if isinstance(info, dict) else None


@router.get("/{job_id}", response_model=JobStatus)
async def get_job_status(job_id: str, db: AsyncSession = Depends(get_db)):
    """
    Poll a job. The status is the one in the database; Celery only adds the
    progress (0-100) while the video is being processed.
    """
    match = JOB_ID.fullmatch(job_id)
    video = await db.get(Video, int(match[1])) if match else None
    if video is None:
        raise HTTPException(status_code=404, detail="Job not found")

    progress = None
    if video.status == VideoStatus.COMPLETE:
        progress = 100
    elif video.status == VideoStatus.PROCESSING:
        progress = await run_in_threadpool(_progress, job_id)

    return JobStatus(job_id=job_id, status=video.status, video_id=video.id,
                     progress=progress, error=video.error_msg)
