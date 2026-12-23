from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession
from api.database import get_db
from api.dependencies import existing_video
from api.models.video import Video
from api.services.analytics_service import get_summary, get_fcw_timeline
from api.schemas.analytics import AnalyticsSummary

router = APIRouter(prefix="/analytics", tags=["analytics"])


@router.get("", response_model=AnalyticsSummary)
async def analytics_summary(db: AsyncSession = Depends(get_db)):
    """Aggregate safety statistics across all processed videos."""
    return await get_summary(db)


@router.get("/timeline/{video_id}")
async def fcw_timeline(video: Video = Depends(existing_video), db: AsyncSession = Depends(get_db)):
    """
    Per-frame collision-warning level and lead TTC over time for one video.
    Returns [{t: float, fcw_level: str, ttc_s: float | None}] for charting.
    """
    return await get_fcw_timeline(video.id, db)
