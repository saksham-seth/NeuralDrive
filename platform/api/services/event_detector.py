import math

from api.models.event import EventType, EventSeverity
from inference.fcw import WARNING_TTC_S, in_path


# ── Thresholds ────────────────────────────────────────────────────────────────
# FCW_WARNING: any frame the engine's forward-collision warning is at 'warning'
# (the engine already holds a warning for 1 s, so no minimum duration here).
FCW_SEVERE_TTC_S        = 1.5     # shortest TTC at or below this = severity HIGH

# CLOSE_FOLLOWING: a vehicle in the ego lane (inference.fcw.in_path, the
# warning's own test) nearer than this. Distance, so it needs the camera's FOV
# to be right; parked cars beside the road no longer count (2026-12-22).
CLOSE_FOLLOW_THRESHOLD  = 10.0    # metres — vehicle closer than this
CLOSE_FOLLOW_MIN_DUR    = 3.0
CLOSE_FOLLOW_SEVERE     = 5.0     # closer than 5m = HIGH

PEDESTRIAN_MIN_DUR      = 0.5     # pedestrian alert fires quickly


def _severity(peak: float, thresholds: tuple[float, float]) -> str:
    """
    Return severity string based on peak value against two thresholds.
    thresholds: (low_limit, high_limit)
    """
    low_lim, high_lim = thresholds
    if peak >= high_lim:
        return EventSeverity.HIGH
    if peak >= low_lim:
        return EventSeverity.MEDIUM
    return EventSeverity.LOW


def detect_events(frame_results: list[dict]) -> list[dict]:
    """
    Scan frame-level results and emit safety events.

    frame_results: list of dicts, each with:
      - timestamp_s: float
      - fcw_level: 'clear' | 'caution' | 'warning'
      - lead_ttc_s: float | None (TTC of the object the warning is about)
      - detections: list of dicts with world_z, class_name
      - n_pedestrians: int

    Returns: list of event dicts ready to insert into the events table.

    Algorithm: simple state machine per event type.
    For each event type, track an open window (start_time, accumulating peak).
    When condition exits, close the window if it met the minimum duration.
    """
    events = []

    # ── FCW_WARNING ───────────────────────────────────────────────────────────
    def warning_ttc(frame: dict) -> float:
        """TTC while the warning is on (a held frame may have no TTC: count it
        at the threshold); infinity otherwise."""
        if frame.get('fcw_level') != 'warning':
            return math.inf
        ttc = frame.get('lead_ttc_s')
        return min(ttc, WARNING_TTC_S) if ttc is not None else WARNING_TTC_S

    events.extend(_detect_threshold_events(
        frames        = frame_results,
        value_fn      = warning_ttc,
        condition_fn  = math.isfinite,
        min_duration  = 0.0,
        event_type    = EventType.FCW_WARNING,
        severity_fn   = lambda peak: (EventSeverity.HIGH if peak <= FCW_SEVERE_TTC_S
                                      else EventSeverity.MEDIUM),
        peak_is_max   = False,   # peak = shortest TTC in the window
        details_fn    = lambda f, peak: {"min_ttc_s": round(peak, 2)},
    ))

    # ── CLOSE_FOLLOWING ───────────────────────────────────────────────────────
    def closest_vehicle(frame: dict) -> float:
        """Minimum world_z among vehicles in the ego lane in this frame."""
        forward = [
            d['world_z'] for d in frame.get('detections', [])
            if d.get('world_z') and 1.5 < d['world_z'] < 50 and in_path(d)
            and d.get('class_name') in ('car', 'truck', 'bus', 'motorcycle')
        ]
        return min(forward) if forward else 999.0

    events.extend(_detect_threshold_events(
        frames        = frame_results,
        value_fn      = closest_vehicle,
        condition_fn  = lambda v: v <= CLOSE_FOLLOW_THRESHOLD,
        min_duration  = CLOSE_FOLLOW_MIN_DUR,
        event_type    = EventType.CLOSE_FOLLOWING,
        severity_fn   = lambda peak: _severity(
                            CLOSE_FOLLOW_THRESHOLD - peak,
                            (CLOSE_FOLLOW_THRESHOLD - 8, CLOSE_FOLLOW_THRESHOLD - CLOSE_FOLLOW_SEVERE)
                        ),
        peak_is_max   = False,   # peak = minimum distance (the worst/closest reading)
        details_fn    = lambda f, peak: {"min_distance_m": round(peak, 1)},
    ))

    # ── PEDESTRIAN_ALERT ──────────────────────────────────────────────────────
    events.extend(_detect_threshold_events(
        frames        = frame_results,
        value_fn      = lambda f: float(f.get('n_pedestrians', 0)),
        condition_fn  = lambda v: v > 0,
        min_duration  = PEDESTRIAN_MIN_DUR,
        event_type    = EventType.PEDESTRIAN_ALERT,
        severity_fn   = lambda peak: (
                            EventSeverity.HIGH   if peak >= 3 else
                            EventSeverity.MEDIUM if peak >= 2 else
                            EventSeverity.LOW
                        ),
        peak_is_max   = True,
        details_fn    = lambda f, peak: {"max_pedestrians": int(peak)},
    ))

    return events


def _detect_threshold_events(
    frames,
    value_fn,
    condition_fn,
    min_duration,
    event_type,
    severity_fn,
    peak_is_max,
    details_fn,
) -> list[dict]:
    """
    Generic state machine: scan frames, find contiguous windows where
    condition_fn(value_fn(frame)) is True, emit events for windows
    that exceed min_duration.

    peak_is_max=True  → track maximum value (pedestrian count)
    peak_is_max=False → track minimum value (distance, TTC — lower is worse)
    """
    events      = []
    in_window   = False
    window_start= None
    peak        = None
    last_frame  = None

    for frame in frames:
        value = value_fn(frame)
        ts    = frame['timestamp_s']

        if condition_fn(value):
            if not in_window:
                in_window    = True
                window_start = ts
                peak         = value
            else:
                if peak_is_max:
                    peak = max(peak, value)
                else:
                    peak = min(peak, value)
            last_frame = frame
        else:
            if in_window:
                duration = ts - window_start
                if duration >= min_duration:
                    events.append({
                        'event_type': event_type,
                        'severity'  : severity_fn(peak),
                        'start_s'   : round(window_start, 3),
                        'end_s'     : round(ts, 3),
                        'peak_value': round(peak, 3) if peak is not None else None,
                        'details'   : details_fn(last_frame, peak) if details_fn else None,
                    })
                in_window = False
                peak      = None

    # Close any window still open at end of video
    if in_window and frames:
        final_ts = frames[-1]['timestamp_s']
        duration = final_ts - window_start
        if duration >= min_duration:
            events.append({
                'event_type': event_type,
                'severity'  : severity_fn(peak),
                'start_s'   : round(window_start, 3),
                'end_s'     : round(final_ts, 3),
                'peak_value': round(peak, 3) if peak is not None else None,
                'details'   : details_fn(frames[-1], peak) if details_fn else None,
            })

    return events