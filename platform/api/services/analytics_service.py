from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func
from api.models.video import Video, VideoStatus
from api.models.frame_result import FrameResult
from api.models.detection import Detection
from api.models.event import Event, EventType
from api.schemas.analytics import AnalyticsSummary, EventBreakdown


async def get_summary(db: AsyncSession) -> AnalyticsSummary:
    """
    Aggregate statistics across all complete videos.
    All SQL happens in two round-trips to the database.
    """
    # Round-trip 1: video-level aggregates
    video_stats = await db.execute(
        select(
            func.count(Video.id).label("total"),
            func.count(Video.id).filter(
                Video.status == VideoStatus.COMPLETE
            ).label("complete"),
            func.sum(Video.duration_s).filter(
                Video.status == VideoStatus.COMPLETE
            ).label("total_duration_s"),
        )
    )
    vs = video_stats.one()

    # Round-trip 2: frame-level aggregates (only from complete videos)
    frame_stats = await db.execute(
        select(
            func.avg(FrameResult.risk_score).label("avg_risk"),
            func.max(FrameResult.risk_score).label("max_risk"),
        ).join(Video, FrameResult.video_id == Video.id).where(
            Video.status == VideoStatus.COMPLETE
        )
    )
    fs = frame_stats.one()

    # Event counts grouped by type
    event_counts = await db.execute(
        select(Event.event_type, func.count(Event.id))
        .join(Video, Event.video_id == Video.id)
        .where(Video.status == VideoStatus.COMPLETE)
        .group_by(Event.event_type)
    )
    ec = dict(event_counts.all())

    # Most detected object class
    top_class_result = await db.execute(
        select(Detection.class_name, func.count(Detection.id))
        .join(FrameResult, Detection.frame_id == FrameResult.id)
        .join(Video, FrameResult.video_id == Video.id)
        .where(Video.status == VideoStatus.COMPLETE)
        .group_by(Detection.class_name)
        .order_by(func.count(Detection.id).desc())
        .limit(1)
    )
    top_row       = top_class_result.first()
    top_class_name= top_row[0] if top_row else None

    return AnalyticsSummary(
        total_videos         = vs.total or 0,
        complete_videos      = vs.complete or 0,
        total_duration_hours = round((vs.total_duration_s or 0) / 3600, 3),
        avg_risk_score       = round(fs.avg_risk, 1) if fs.avg_risk else None,
        max_risk_score       = round(fs.max_risk, 1) if fs.max_risk else None,
        events_by_type       = EventBreakdown(
            HIGH_RISK        = ec.get(EventType.HIGH_RISK, 0),
            CLOSE_FOLLOWING  = ec.get(EventType.CLOSE_FOLLOWING, 0),
            PEDESTRIAN_ALERT = ec.get(EventType.PEDESTRIAN_ALERT, 0),
        ),
        most_detected_class  = top_class_name,
    )


async def get_risk_timeline(video_id: int, db: AsyncSession) -> list[dict]:
    """
    Per-frame risk score for a single video — used for timeline charts.
    """
    result = await db.execute(
        select(FrameResult.timestamp_s, FrameResult.risk_score)
        .where(FrameResult.video_id == video_id)
        .order_by(FrameResult.frame_idx)
    )
    return [{"t": row.timestamp_s, "risk": row.risk_score} for row in result.all()]