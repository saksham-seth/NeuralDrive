# Import all models here so Alembic can discover them for autogenerate.
# If a model is not imported here, Alembic won't see its table.
from api.models.base import Base
from api.models.video import Video, VideoStatus
from api.models.frame_result import FrameResult
from api.models.detection import Detection
from api.models.event import Event, EventType, EventSeverity

__all__ = [
    "Base",
    "Video", "VideoStatus",
    "FrameResult",
    "Detection",
    "Event", "EventType", "EventSeverity",
]