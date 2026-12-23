import enum
from sqlalchemy import Integer, Float, ForeignKey, JSON, Enum
from sqlalchemy.orm import Mapped, mapped_column, relationship
from api.models.base import Base


def _values(enum_class):
    """The database types hold the values ('high'); SQLAlchemy would send the names ('HIGH')."""
    return [e.value for e in enum_class]


class EventType(str, enum.Enum):
    FCW_WARNING      = "FCW_WARNING"
    CLOSE_FOLLOWING  = "CLOSE_FOLLOWING"
    PEDESTRIAN_ALERT = "PEDESTRIAN_ALERT"


class EventSeverity(str, enum.Enum):
    LOW    = "low"
    MEDIUM = "medium"
    HIGH   = "high"


class Event(Base):
    __tablename__ = "events"

    id:           Mapped[int]          = mapped_column(Integer, primary_key=True)
    video_id:     Mapped[int]          = mapped_column(
                                           Integer,
                                           ForeignKey("videos.id", ondelete="CASCADE"),
                                           nullable=False,
                                           index=True,
                                        )
    event_type:   Mapped[EventType]    = mapped_column(Enum(EventType, values_callable=_values), nullable=False, index=True)
    severity:     Mapped[EventSeverity]= mapped_column(Enum(EventSeverity, values_callable=_values), nullable=False)
    start_s:      Mapped[float]        = mapped_column(Float, nullable=False)
    end_s:        Mapped[float]        = mapped_column(Float, nullable=False)
    peak_value:   Mapped[float|None]   = mapped_column(Float, nullable=True)
    details:      Mapped[dict|None]    = mapped_column(JSON, nullable=True)
    # JSON column: store event-specific extra data without schema changes.
    # e.g. for CLOSE_FOLLOWING: {"min_distance_m": 6.3, "track_id": 2}

    video: Mapped["Video"] = relationship(back_populates="events")