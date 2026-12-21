from sqlalchemy import Integer, Float, String, ForeignKey
from sqlalchemy.orm import Mapped, mapped_column, relationship
from api.models.base import Base


class Detection(Base):
    __tablename__ = "detections"

    id:            Mapped[int]        = mapped_column(Integer, primary_key=True)
    frame_id:      Mapped[int]        = mapped_column(
                                          Integer,
                                          ForeignKey("frame_results.id", ondelete="CASCADE"),
                                          nullable=False,
                                          index=True,
                                        )
    class_name:    Mapped[str]        = mapped_column(String(50), nullable=False)
    confidence:    Mapped[float]      = mapped_column(Float, nullable=False)
    distance_m:    Mapped[float|None] = mapped_column(Float, nullable=True)
    track_id:      Mapped[int|None]   = mapped_column(Integer, nullable=True)
    world_x:       Mapped[float|None] = mapped_column(Float, nullable=True)
    world_z:       Mapped[float|None] = mapped_column(Float, nullable=True)

    frame_result: Mapped["FrameResult"] = relationship(back_populates="detections")