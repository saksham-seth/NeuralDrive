from pydantic import BaseModel, ConfigDict, model_validator
from api.models.event import EventType, EventSeverity


class EventOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id:          int
    video_id:    int
    event_type:  EventType
    severity:    EventSeverity
    start_s:     float
    end_s:       float
    duration_s:  float = 0.0    # computed below, not stored in DB
    peak_value:  float | None
    details:     dict  | None

    @model_validator(mode='after')
    def compute_duration(self) -> 'EventOut':
        """
        model_validator runs after all fields are populated.
        We compute duration_s here rather than storing it in the DB
        because it's always derivable from start_s and end_s.
        Storing derived values introduces update anomalies.
        """
        self.duration_s = round(self.end_s - self.start_s, 2)
        return self