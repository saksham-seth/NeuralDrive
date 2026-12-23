from fastapi import APIRouter, Depends, Query
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from api.database import get_db
from api.dependencies import MAX_INT, Skip, existing_video
from api.models.event import Event, EventType, EventSeverity
from api.models.video import Video
from api.schemas.event import EventOut

router = APIRouter(prefix="/events", tags=["events"])


@router.get("", response_model=list[EventOut])
async def list_events(
    video_id:   int | None        = Query(None, ge=1, le=MAX_INT, description="Filter by video ID"),
    event_type: EventType | None  = Query(None, description="Filter by event type"),
    severity:   EventSeverity | None = Query(None, description="Filter by severity"),
    skip:       Skip              = 0,
    limit:      int               = Query(50, ge=1, le=200),
    db:         AsyncSession      = Depends(get_db),
):
    """
    Query safety events across all videos with optional filters.

    Example requests:
      GET /events?event_type=FCW_WARNING
      GET /events?video_id=3&severity=high
      GET /events?event_type=PEDESTRIAN_ALERT&limit=10
    """
    query = select(Event).order_by(Event.video_id, Event.start_s, Event.id)

    if video_id is not None:
        query = query.where(Event.video_id == video_id)
    if event_type is not None:
        query = query.where(Event.event_type == event_type)
    if severity is not None:
        query = query.where(Event.severity == severity)

    return (await db.execute(query.offset(skip).limit(limit))).scalars().all()


@router.get("/videos/{video_id}", response_model=list[EventOut])
async def get_video_events(video: Video = Depends(existing_video), db: AsyncSession = Depends(get_db)):
    """All events for a specific video, in chronological order."""
    result = await db.execute(
        select(Event)
        .where(Event.video_id == video.id)
        .order_by(Event.start_s, Event.id)
    )
    return result.scalars().all()
