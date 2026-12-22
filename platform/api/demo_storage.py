from __future__ import annotations
import os
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import case, func

from api.demo_db import SessionLocal
from api.models.video      import Video, VideoStatus
from api.models.frame_result import FrameResult
from api.models.event      import Event
from api.services.results_writer import write_results
from inference.video import source_size


# ─────────────────────────────────────────────────────────────────────────────
# Write path: called after the ML pipeline runs
# ─────────────────────────────────────────────────────────────────────────────

def save_analysis(
    filename:     str,
    file_path:    str,
    results:      list[dict],
    src_fps:      float,
    stride:       int,
) -> tuple[int, list[dict]]:
    """
    Store a processed video and all its results to SQLite.

    Returns (video_id, events) so the caller can display them immediately
    without a second database round-trip.
    """
    with SessionLocal() as db:
        # 1. Video record
        duration_s = len(results) * stride / max(src_fps, 1)
        w, h       = source_size(file_path)

        video = Video(
            filename      = os.path.basename(file_path),
            original_name = filename,
            file_path     = file_path,
            duration_s    = round(duration_s, 2),
            fps           = src_fps,
            width         = w,
            height        = h,
            status        = VideoStatus.COMPLETE,
            processed_at  = datetime.now(timezone.utc),
        )
        db.add(video)
        db.flush()   # get video.id before writing child records

        # 2. Frames, detections and events (shared with the Celery worker)
        events = write_results(db, video.id, results, src_fps, stride)

        db.commit()

        # Return events as plain dicts for display (before session closes)
        event_dicts = [
            {
                'type'      : ev['event_type'].value if hasattr(ev['event_type'], 'value')
                              else str(ev['event_type']),
                'severity'  : ev['severity'].value if hasattr(ev['severity'], 'value')
                              else str(ev['severity']),
                'start_s'   : ev['start_s'],
                'end_s'     : ev['end_s'],
                'duration_s': round(ev['end_s'] - ev['start_s'], 1),
                'peak'      : ev.get('peak_value'),
            }
            for ev in events
        ]

        return video.id, event_dicts


# ─────────────────────────────────────────────────────────────────────────────
# Read path: called by History and Analytics tabs
# ─────────────────────────────────────────────────────────────────────────────

def get_history(limit: int = 30) -> list[dict]:
    """
    Recent videos with per-video aggregate stats.
    Returned as plain dicts so Gradio can display them directly.
    """
    with SessionLocal() as db:
        videos = (db.query(Video)
                  .filter(Video.status == VideoStatus.COMPLETE)
                  .order_by(Video.processed_at.desc())
                  .limit(limit)
                  .all())

        rows = []
        for v in videos:
            warn_share = (db.query(func.avg(case((FrameResult.fcw_level == 'warning', 1.0), else_=0.0)))
                          .filter(FrameResult.video_id == v.id)
                          .scalar())
            ev_count = (db.query(func.count(Event.id))
                        .filter(Event.video_id == v.id)
                        .scalar())

            rows.append({
                'ID'         : v.id,
                'Clip'       : v.original_name or v.filename,
                'Duration'   : f"{v.duration_s:.1f}s" if v.duration_s else "—",
                'Warning'    : f"{100 * warn_share:.0f}% of frames" if warn_share is not None else "—",
                'Events'     : ev_count or 0,
                # stored as UTC without a zone; shown in local time
                'Analyzed'   : (v.processed_at.replace(tzinfo=timezone.utc).astimezone().strftime('%b %d %H:%M')
                               if v.processed_at else "—"),
            })

    return rows


def get_video_events(video_id: int) -> list[dict]:
    """Events for a single video, for the History detail panel."""
    with SessionLocal() as db:
        events = (db.query(Event)
                  .filter(Event.video_id == video_id)
                  .order_by(Event.start_s)
                  .all())
        return [
            {
                'Type'    : ev.event_type.value.replace('_', ' '),
                'Severity': ev.severity.value.upper(),
                'Start'   : f"{ev.start_s:.1f}s",
                'End'     : f"{ev.end_s:.1f}s",
                'Duration': f"{ev.end_s - ev.start_s:.1f}s",
                'Peak'    : round(ev.peak_value, 1) if ev.peak_value else "—",
            }
            for ev in events
        ]


def get_analytics() -> dict[str, Any]:
    """Aggregate statistics across all complete videos."""
    with SessionLocal() as db:
        total = (db.query(func.count(Video.id))
                 .filter(Video.status == VideoStatus.COMPLETE)
                 .scalar() or 0)

        total_dur = (db.query(func.sum(Video.duration_s))
                     .filter(Video.status == VideoStatus.COMPLETE)
                     .scalar() or 0)

        warn_share = (db.query(func.avg(case((FrameResult.fcw_level == 'warning', 1.0), else_=0.0)))
                      .join(Video, FrameResult.video_id == Video.id)
                      .filter(Video.status == VideoStatus.COMPLETE)
                      .scalar())

        # Events by type
        ev_rows = (db.query(Event.event_type, func.count(Event.id))
                   .join(Video, Event.video_id == Video.id)
                   .filter(Video.status == VideoStatus.COMPLETE)
                   .group_by(Event.event_type)
                   .all())
        events_by_type = {et.value: cnt for et, cnt in ev_rows}

    return {
        'total_clips'          : total,
        'total_duration_hours' : round(total_dur / 3600, 2),
        'warning_frame_share'  : round(warn_share, 3) if warn_share is not None else 0,
        'events_by_type'       : events_by_type,
    }