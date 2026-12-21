from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func, case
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
            func.avg(case((FrameResult.fcw_level == "warning", 1.0), else_=0.0)).label("warn_share"),
            func.min(FrameResult.lead_ttc_s).label("min_ttc"),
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
        warning_frame_share  = round(fs.warn_share, 3) if fs.warn_share is not None else None,
        min_ttc_s            = round(fs.min_ttc, 2) if fs.min_ttc is not None else None,
        events_by_type       = EventBreakdown(
            FCW_WARNING      = ec.get(EventType.FCW_WARNING, 0),
            CLOSE_FOLLOWING  = ec.get(EventType.CLOSE_FOLLOWING, 0),
            PEDESTRIAN_ALERT = ec.get(EventType.PEDESTRIAN_ALERT, 0),
        ),
        most_detected_class  = top_class_name,
    )


async def get_fcw_timeline(video_id: int, db: AsyncSession) -> list[dict]:
    """
    Per-frame collision-warning level and lead TTC for one video, for charts.
    """
    result = await db.execute(
        select(FrameResult.timestamp_s, FrameResult.fcw_level, FrameResult.lead_ttc_s)
        .where(FrameResult.video_id == video_id)
        .order_by(FrameResult.frame_idx)
    )
    return [{"t": row.timestamp_s, "fcw_level": row.fcw_level, "ttc_s": row.lead_ttc_s}
            for row in result.all()]