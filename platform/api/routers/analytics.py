from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession
from api.database import get_db
from api.services.analytics_service import get_summary, get_fcw_timeline
from api.schemas.analytics import AnalyticsSummary

router = APIRouter(prefix="/analytics", tags=["analytics"])


@router.get("", response_model=AnalyticsSummary)
async def analytics_summary(db: AsyncSession = Depends(get_db)):
    """
    Aggregate safety statistics across all processed videos.
    This is the 'fleet view' — patterns that emerge across many clips.
    """
    return await get_summary(db)


@router.get("/timeline/{video_id}")
async def fcw_timeline(video_id: int, db: AsyncSession = Depends(get_db)):
    """
    Per-frame collision-warning level and lead TTC over time for one video.
    Returns [{t: float, fcw_level: str, ttc_s: float | None}] for charting.
    """
    return await get_fcw_timeline(video_id, db)