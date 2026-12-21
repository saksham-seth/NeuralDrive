import os
import uuid
import aiofiles
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, status
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func, case
from api.database import get_db
from api.models.video import Video, VideoStatus
from api.models.frame_result import FrameResult
from api.models.event import Event
from api.schemas.video import VideoSummary, VideoDetail, JobResponse
from api.config import settings

router = APIRouter(prefix="/videos", tags=["videos"])
ALLOWED_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


@router.post("/analyze", response_model=JobResponse, status_code=status.HTTP_202_ACCEPTED)
async def analyze_video(
    file: UploadFile = File(...),
    db:   AsyncSession = Depends(get_db),
):
    """Submit a video for async ML analysis. Returns job_id to poll for status."""
    ext = os.path.splitext(file.filename or "")[-1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail=f"Unsupported file type: {ext}")

    os.makedirs(settings.uploads_dir, exist_ok=True)
    unique_name = f"{uuid.uuid4().hex}{ext}"
    file_path   = os.path.join(settings.uploads_dir, unique_name)

    async with aiofiles.open(file_path, "wb") as out:
        while chunk := await file.read(1024 * 1024):
            await out.write(chunk)

    video = Video(
        filename      = unique_name,
        original_name = file.filename or unique_name,
        file_path     = file_path,
        status        = VideoStatus.PENDING,
    )
    db.add(video)
    await db.flush()
    video_id = video.id

    # Enqueue Celery task. The job_id IS the Celery task id, so
    # GET /jobs/{job_id} can look up live progress with AsyncResult(job_id).
    from api.worker import process_video_task
    job_id = f"job_{video_id}_{uuid.uuid4().hex[:8]}"
    process_video_task.apply_async(args=[video_id, file_path], task_id=job_id)

    return JobResponse(
        job_id   = job_id,
        video_id = video_id,
        status   = VideoStatus.PENDING,
        message  = f"Queued. Poll GET /jobs/{job_id} for status.",
    )


@router.get("", response_model=list[VideoSummary])
async def list_videos(
    skip: int = 0, limit: int = 20, db: AsyncSession = Depends(get_db),
):
    result = await db.execute(
        select(Video).order_by(Video.created_at.desc()).offset(skip).limit(limit)
    )
    return result.scalars().all()


@router.get("/{video_id}", response_model=VideoDetail)
async def get_video(video_id: int, db: AsyncSession = Depends(get_db)):
    video = await db.get(Video, video_id)
    if not video:
        raise HTTPException(status_code=404, detail="Video not found")

    stats = await db.execute(
        select(
            func.avg(case((FrameResult.fcw_level == "warning", 1.0), else_=0.0)).label("warn_share"),
            func.min(FrameResult.lead_ttc_s).label("min_ttc"),
            func.count(FrameResult.id).label("total_frames"),
            func.sum(FrameResult.n_vehicles).label("total_detections"),
        ).where(FrameResult.video_id == video_id)
    )
    row = stats.one()

    event_count = (await db.execute(
        select(func.count(Event.id)).where(Event.video_id == video_id)
    )).scalar() or 0

    return VideoDetail(
        id              = video.id,
        original_name   = video.original_name,
        duration_s      = video.duration_s,
        status          = video.status,
        created_at      = video.created_at,
        processed_at    = video.processed_at,
        warning_frame_share = round(row.warn_share, 3) if row.warn_share is not None else None,
        min_ttc_s       = round(row.min_ttc, 2) if row.min_ttc is not None else None,
        total_frames    = row.total_frames or 0,
        total_detections= row.total_detections or 0,
        event_count     = event_count,
    )


@router.delete("/{video_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_video(video_id: int, db: AsyncSession = Depends(get_db)):
    video = await db.get(Video, video_id)
    if not video:
        raise HTTPException(status_code=404, detail="Video not found")
    if os.path.exists(video.file_path):
        os.remove(video.file_path)
    await db.delete(video)