"""Request parameters that several routers share."""
from typing import Annotated

from fastapi import Depends, HTTPException, Path, Query
from sqlalchemy.ext.asyncio import AsyncSession

from api.database import get_db
from api.models.video import Video

MAX_INT = 2**31 - 1        # ids are Postgres integers; a larger number is an error there

VideoId = Annotated[int, Path(ge=1, le=MAX_INT)]
Skip    = Annotated[int, Query(ge=0, le=MAX_INT)]


async def existing_video(video_id: VideoId, db: AsyncSession = Depends(get_db)) -> Video:
    video = await db.get(Video, video_id)
    if video is None:
        raise HTTPException(status_code=404, detail="Video not found")
    return video
