import os

import pytest

# Set before api.config is imported. The platform tests need no Redis; those in
# test_platform_db.py run only if PLATFORM_TEST_DB names an empty Postgres database.
os.environ['CELERY_BROKER_URL'] = 'memory://'
os.environ['CELERY_RESULT_BACKEND'] = 'cache+memory://'
if os.environ.get('PLATFORM_TEST_DB'):
    os.environ['DATABASE_URL'] = os.environ['PLATFORM_TEST_DB']


def make_frame(
    timestamp_s: float,
    fcw_level: str = 'clear',
    lead_ttc_s: float | None = None,
    n_pedestrians: int = 0,
    close_vehicle_m: float | None = None,
    vehicle_x_m: float = 0.3,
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
            'world_x'   : vehicle_x_m,
            'range_valid': True,
            'track_id'  : 1,
        })

    return {
        'timestamp_s'  : timestamp_s,
        'fcw_level'    : fcw_level,
        'lead_ttc_s'   : lead_ttc_s,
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
def warning_frames():
    """
    One 3-second collision-warning window, TTC falling from 2.4 to 1.2 s.
    Timeline: 0-2s clear → 2-5s warning → 5-8s clear
    """
    frames = []
    for i in range(16):
        ts = i * 0.5
        if 2.0 <= ts <= 5.0:
            frames.append(make_frame(ts, fcw_level='warning', lead_ttc_s=2.4 - 0.2 * (ts - 2.0) / 0.5))
        else:
            frames.append(make_frame(ts))
    return frames
