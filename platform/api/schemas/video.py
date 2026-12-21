from datetime import datetime
from pydantic import BaseModel, ConfigDict
from api.models.video import VideoStatus


class VideoCreate(BaseModel):
    """Used internally after file upload — not a user-facing request body."""
    filename: str
    original_name: str
    file_path: str


class VideoSummary(BaseModel):
    """
    Returned in list endpoints — compact, no nested data.
    model_config with from_attributes=True lets Pydantic read from
    SQLAlchemy ORM objects (not just plain dicts).
    """
    model_config = ConfigDict(from_attributes=True)

    id:           int
    original_name: str
    duration_s:   float | None
    status:       VideoStatus
    created_at:   datetime
    processed_at: datetime | None


class VideoDetail(VideoSummary):
    """
    Returned for single video GET — includes summary stats computed
    from the stored frame results.
    """
    warning_frame_share: float | None = None
    min_ttc_s:        float | None = None
    total_frames:     int = 0
    total_detections: int = 0
    event_count:      int = 0


class JobResponse(BaseModel):
    """Returned immediately after POST /videos/analyze."""
    job_id:   str      # Celery task ID
    video_id: int      # DB record ID
    status:   VideoStatus
    message:  str


class JobStatus(BaseModel):
    """Returned by GET /jobs/{job_id}."""
    job_id:      str
    status:      str         # Celery states: PENDING, STARTED, SUCCESS, FAILURE
    video_id:    int | None
    progress:    int | None  # 0-100 if worker reports progress
    error:       str | None