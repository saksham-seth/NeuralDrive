import enum
from datetime import datetime
from sqlalchemy import String, Float, Integer, Enum, DateTime, func
from sqlalchemy.orm import Mapped, mapped_column, relationship
from api.models.base import Base


class VideoStatus(str, enum.Enum):
    """
    State machine for a video job.
    str inheritance means these serialize to plain strings in JSON.
    """
    PENDING    = "pending"     # just uploaded, not yet picked up by worker
    PROCESSING = "processing"  # Celery worker is running the ML pipeline
    COMPLETE   = "complete"    # results stored, ready to query
    FAILED     = "failed"      # pipeline threw an exception


class Video(Base):
    __tablename__ = "videos"

    id:           Mapped[int]            = mapped_column(Integer, primary_key=True)
    filename:     Mapped[str]            = mapped_column(String(255), nullable=False)
    original_name:Mapped[str]            = mapped_column(String(255), nullable=True)
    file_path:    Mapped[str]            = mapped_column(String(512), nullable=False)
    duration_s:   Mapped[float | None]   = mapped_column(Float, nullable=True)
    fps:          Mapped[float | None]   = mapped_column(Float, nullable=True)
    width:        Mapped[int | None]     = mapped_column(Integer, nullable=True)
    height:       Mapped[int | None]     = mapped_column(Integer, nullable=True)
    status:       Mapped[VideoStatus]    = mapped_column(
                                             Enum(VideoStatus, values_callable=lambda x: [e.value for e in x]),
                                             default=VideoStatus.PENDING,
                                             nullable=False,
                                          )
    error_msg:    Mapped[str | None]     = mapped_column(String(1024), nullable=True)
    created_at:   Mapped[datetime]       = mapped_column(DateTime(timezone=True), server_default=func.now())
    processed_at: Mapped[datetime | None]= mapped_column(DateTime(timezone=True), nullable=True)

    # Relationships — loaded lazily (only fetched if accessed)
    frame_results: Mapped[list["FrameResult"]] = relationship(
        back_populates="video",
        cascade="all, delete-orphan",  # delete frames when video is deleted
    )
    events: Mapped[list["Event"]] = relationship(
        back_populates="video",
        cascade="all, delete-orphan",
    )