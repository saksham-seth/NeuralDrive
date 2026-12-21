from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from api.database import get_db
from api.models.event import Event, EventType, EventSeverity
from api.schemas.event import EventOut

router = APIRouter(prefix="/events", tags=["events"])


@router.get("", response_model=list[EventOut])
async def list_events(
    video_id:   int | None        = Query(None, description="Filter by video ID"),
    event_type: EventType | None  = Query(None, description="Filter by event type"),
    severity:   EventSeverity | None = Query(None, description="Filter by severity"),
    skip:       int               = Query(0,  ge=0),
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
    query = select(Event).order_by(Event.video_id, Event.start_s)

    if video_id is not None:
        query = query.where(Event.video_id == video_id)
    if event_type is not None:
        query = query.where(Event.event_type == event_type)
    if severity is not None:
        query = query.where(Event.severity == severity)

    query  = query.offset(skip).limit(limit)
    result = await db.execute(query)
    rows   = result.scalars().all()

    # Compute duration_s for each event
    out = []
    for e in rows:
        item = EventOut.model_validate(e)
        item.duration_s = round(e.end_s - e.start_s, 2)
        out.append(item)
    return out


@router.get("/videos/{video_id}", response_model=list[EventOut])
async def get_video_events(
    video_id: int,
    db:       AsyncSession = Depends(get_db),
):
    """All events for a specific video, in chronological order."""
    result = await db.execute(
        select(Event)
        .where(Event.video_id == video_id)
        .order_by(Event.start_s)
    )
    rows = result.scalars().all()
    out  = []
    for e in rows:
        item = EventOut.model_validate(e)
        item.duration_s = round(e.end_s - e.start_s, 2)
        out.append(item)
    return out