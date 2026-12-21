from pydantic import BaseModel


class EventBreakdown(BaseModel):
    HIGH_RISK:        int = 0
    CLOSE_FOLLOWING:  int = 0
    PEDESTRIAN_ALERT: int = 0


class AnalyticsSummary(BaseModel):
    total_videos:        int
    complete_videos:     int
    total_duration_hours:float
    avg_risk_score:      float | None
    max_risk_score:      float | None
    events_by_type:      EventBreakdown
    most_detected_class: str | None