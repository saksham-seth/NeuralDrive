import os
import uuid
import aiofiles
import cv2
from fastapi import APIRouter, Depends, HTTPException, Query, UploadFile, File, status
from fastapi.concurrency import run_in_threadpool
from kombu.exceptions import OperationalError
from redis.exceptions import RedisError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func, case
from api.celery_app import PROCESS_VIDEO, celery_app
from api.database import get_db
from api.dependencies import Skip, existing_video
from api.models.video import Video, VideoStatus
from api.models.detection import Detection
from api.models.frame_result import FrameResult
from api.models.event import Event
from api.schemas.video import VideoSummary, VideoDetail, JobResponse
from api.config import settings

router = APIRouter(prefix="/videos", tags=["videos"])
ALLOWED_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


def _has_frames(path: str) -> bool:
    cap = cv2.VideoCapture(path)
    ok = cap.isOpened() and cap.read()[0]
    cap.release()
    return ok


def _remove(path: str) -> None:
    if os.path.exists(path):
        os.remove(path)


@router.post("/analyze", response_model=JobResponse, status_code=status.HTTP_202_ACCEPTED)
async def analyze_video(
    file: UploadFile = File(...),
    db:   AsyncSession = Depends(get_db),
):
    """Submit a video for async ML analysis. Returns job_id to poll for status."""
    ext = os.path.splitext(file.filename or "")[-1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail=f"Unsupported file type: {ext}")
    if (file.size or 0) > settings.max_video_size_mb * 1024 * 1024:
        raise HTTPException(status_code=413, detail=f"The video is larger than {settings.max_video_size_mb} MB")

    os.makedirs(settings.uploads_dir, exist_ok=True)
    unique_name = f"{uuid.uuid4().hex}{ext}"
    file_path   = os.path.join(settings.uploads_dir, unique_name)

    async with aiofiles.open(file_path, "wb") as out:
        while chunk := await file.read(1024 * 1024):
            await out.write(chunk)
    if not await run_in_threadpool(_has_frames, file_path):
        _remove(file_path)
        raise HTTPException(status_code=400, detail="The file could not be read as a video")

    video = Video(
        filename      = unique_name,
        original_name = (file.filename or unique_name)[:255],
        file_path     = file_path,
        status        = VideoStatus.PENDING,
    )
    db.add(video)
    # Commit before queueing: a free worker takes the job at once and looks the video up.
    await db.commit()

    # The job_id is the Celery task id, so GET /jobs/{job_id} can look up its progress.
    job_id = f"job_{video.id}_{uuid.uuid4().hex[:8]}"
    try:
        await run_in_threadpool(celery_app.send_task, PROCESS_VIDEO, args=[video.id, file_path],
                                task_id=job_id, retry=False)
    except (OperationalError, RedisError):
        await db.delete(video)
        await db.commit()
        _remove(file_path)
        raise HTTPException(status_code=503, detail="The job queue is not available. Try again later.")

    return JobResponse(
        job_id   = job_id,
        video_id = video.id,
        status   = VideoStatus.PENDING,
        message  = f"Queued. Poll GET /jobs/{job_id} for status.",
    )


@router.get("", response_model=list[VideoSummary])
async def list_videos(
    skip: Skip = 0, limit: int = Query(20, ge=1, le=200), db: AsyncSession = Depends(get_db),
):
    result = await db.execute(
        select(Video).order_by(Video.created_at.desc(), Video.id.desc()).offset(skip).limit(limit)
    )
    return result.scalars().all()


@router.get("/{video_id}", response_model=VideoDetail)
async def get_video(video: Video = Depends(existing_video), db: AsyncSession = Depends(get_db)):
    stats = await db.execute(
        select(
            func.avg(case((FrameResult.fcw_level == "warning", 1.0), else_=0.0)).label("warn_share"),
            func.min(FrameResult.lead_ttc_s).label("min_ttc"),
            func.count(FrameResult.id).label("total_frames"),
        ).where(FrameResult.video_id == video.id)
    )
    row = stats.one()

    detection_count = await db.scalar(
        select(func.count(Detection.id))
        .join(FrameResult, Detection.frame_id == FrameResult.id)
        .where(FrameResult.video_id == video.id)
    )
    event_count = await db.scalar(select(func.count(Event.id)).where(Event.video_id == video.id))

    return VideoDetail(
        id              = video.id,
        original_name   = video.original_name,
        duration_s      = video.duration_s,
        status          = video.status,
        created_at      = video.created_at,
        processed_at    = video.processed_at,
        warning_frame_share = round(row.warn_share, 3) if row.warn_share is not None else None,
        min_ttc_s       = round(row.min_ttc, 2) if row.min_ttc is not None else None,
        total_frames    = row.total_frames,
        total_detections= detection_count,
        event_count     = event_count,
    )


@router.delete("/{video_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_video(video: Video = Depends(existing_video), db: AsyncSession = Depends(get_db)):
    """Delete a video, its results and its file. A job still running for it stops without saving."""
    file_path = video.file_path
    await db.delete(video)
    await db.commit()
    _remove(file_path)
