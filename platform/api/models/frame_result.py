from sqlalchemy import Integer, Float, String, ForeignKey
from sqlalchemy.orm import Mapped, mapped_column, relationship
from api.models.base import Base


class FrameResult(Base):
    __tablename__ = "frame_results"

    id:            Mapped[int]         = mapped_column(Integer, primary_key=True)
    video_id:      Mapped[int]         = mapped_column(
                                           Integer,
                                           ForeignKey("videos.id", ondelete="CASCADE"),
                                           nullable=False,
                                           index=True,   # index here: we always filter by video_id
                                        )
    frame_idx:     Mapped[int]         = mapped_column(Integer, nullable=False)
    timestamp_s:   Mapped[float]       = mapped_column(Float, nullable=False)
    # Forward-collision warning (inference/fcw.py): level and the TTC of the
    # object it is about (None when nothing in the ego lane is closing)
    fcw_level:     Mapped[str]         = mapped_column(String(8), nullable=False, default="clear")
    lead_ttc_s:    Mapped[float|None]  = mapped_column(Float, nullable=True)
    n_vehicles:    Mapped[int]         = mapped_column(Integer, default=0)
    n_pedestrians: Mapped[int]         = mapped_column(Integer, default=0)

    video:      Mapped["Video"]           = relationship(back_populates="frame_results")
    detections: Mapped[list["Detection"]] = relationship(
        back_populates="frame_result",
        cascade="all, delete-orphan",
    )