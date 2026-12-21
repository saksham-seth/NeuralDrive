import pytest


def make_frame(
    timestamp_s: float,
    risk_score: float = 20.0,
    n_pedestrians: int = 0,
    close_vehicle_m: float | None = None,
) -> dict:
    """
    Build a single frame result dict for testing.
    Mirrors the structure that process_video() returns and the worker stores.
    """
    detections = []
    if close_vehicle_m is not None:
        detections.append({
            'class_name': 'car',
            'confidence': 0.85,
            'world_z'   : close_vehicle_m,
            'world_x'   : 0.3,
            'track_id'  : 1,
        })

    return {
        'timestamp_s'  : timestamp_s,
        'risk_score'   : risk_score,
        'detections'   : detections,
        'n_vehicles'   : len([d for d in detections
                               if d['class_name'] in ('car','truck','bus')]),
        'n_pedestrians': n_pedestrians,
    }


@pytest.fixture
def empty_frames():
    """10 seconds of uneventful driving at 2 fps."""
    return [make_frame(i * 0.5) for i in range(20)]


@pytest.fixture
def high_risk_frames():
    """
    Frames that contain one 3-second HIGH_RISK window (risk >= 60)
    and return to normal before and after.
    Timeline: 0-2s normal → 2-5s high risk → 5-8s normal
    """
    frames = []
    for i in range(16):
        ts   = i * 0.5
        risk = 75.0 if 2.0 <= ts <= 5.0 else 20.0
        frames.append(make_frame(ts, risk_score=risk))
    return frames