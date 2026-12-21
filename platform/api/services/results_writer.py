"""
Write one processed video's pipeline results to the database.

Shared by the Celery worker (Postgres, `api/worker.py`) and the Gradio demo
(SQLite, `api/demo_storage.py`): one place decides what a frame, a detection
and an event row hold.
"""
from __future__ import annotations

from typing import Callable

from sqlalchemy.orm import Session

from api.models.detection import Detection
from api.models.event import Event
from api.models.frame_result import FrameResult
from api.services.event_detector import detect_events

VEHICLE_CLASSES = ('car', 'truck', 'bus', 'motorcycle')


def _r(v, nd):
    return round(v, nd) if v is not None else None


def write_results(db: Session, video_id: int, results: list[dict], src_fps: float, stride: int,
                  on_frame: Callable[[int, int], None] | None = None) -> list[dict]:
    """
    Add FrameResult, Detection and Event rows for `results` (the engine's
    per-frame dicts, in order) to the session; the caller commits. Frame i
    is at time i * stride / src_fps. on_frame(i, n) is called before each
    frame (progress reporting). Returns the detected events.
    """
    frame_records = []
    n = len(results)
    for i, r in enumerate(results):
        if on_frame is not None:
            on_frame(i, n)
        ts = (i * stride) / max(src_fps, 1)
        detections = r.get('detections', [])
        n_vehicles = sum(1 for d in detections if d.get('class_name') in VEHICLE_CLASSES)
        n_pedestrians = sum(1 for d in detections if d.get('class_name') == 'person')
        fcw = r['fcw']

        fr = FrameResult(video_id=video_id, frame_idx=i, timestamp_s=round(ts, 3),
                         fcw_level=fcw['level'], lead_ttc_s=_r(fcw['ttc_s'], 3),
                         n_vehicles=n_vehicles, n_pedestrians=n_pedestrians)
        db.add(fr)
        db.flush()                       # fr.id for the detections
        for det in detections:
            db.add(Detection(
                frame_id=fr.id, class_name=det.get('class_name', ''),
                confidence=round(det.get('confidence', 0), 4),
                distance_m=_r(det.get('world_z'), 2), track_id=det.get('track_id'),
                world_x=_r(det.get('world_x'), 3), world_z=_r(det.get('world_z'), 3)))

        frame_records.append({'timestamp_s': ts, 'fcw_level': fcw['level'], 'lead_ttc_s': fcw['ttc_s'],
                              'detections': detections, 'n_vehicles': n_vehicles,
                              'n_pedestrians': n_pedestrians})

    events = detect_events(frame_records)
    for ev in events:
        db.add(Event(video_id=video_id, event_type=ev['event_type'], severity=ev['severity'],
                     start_s=ev['start_s'], end_s=ev['end_s'], peak_value=ev.get('peak_value'),
                     details=ev.get('details')))
    return events
