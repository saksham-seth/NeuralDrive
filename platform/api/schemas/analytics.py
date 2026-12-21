from pydantic import BaseModel


class EventBreakdown(BaseModel):
    FCW_WARNING:      int = 0
    CLOSE_FOLLOWING:  int = 0
    PEDESTRIAN_ALERT: int = 0


class AnalyticsSummary(BaseModel):
    total_videos:        int
    complete_videos:     int
    total_duration_hours:float
    warning_frame_share: float | None   # share of frames with the collision warning on
    min_ttc_s:           float | None   # shortest time to collision seen
    events_by_type:      EventBreakdown
    most_detected_class: str | None