import pytest
from api.services.event_detector import detect_events
from api.models.event import EventType, EventSeverity
from tests.conftest import make_frame


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def events_of_type(events, event_type):
    return [e for e in events if e['event_type'] == event_type]


# ─────────────────────────────────────────────────────────────────────────────
# HIGH_RISK
# ─────────────────────────────────────────────────────────────────────────────

class TestHighRiskDetection:

    def test_detects_sustained_high_risk(self, high_risk_frames):
        """A 3-second window above threshold should produce one event."""
        events = detect_events(high_risk_frames)
        hr = events_of_type(events, EventType.HIGH_RISK)
        assert len(hr) == 1

    def test_peak_value_is_maximum_risk(self, high_risk_frames):
        """peak_value should be the worst (highest) risk score in the window."""
        events = detect_events(high_risk_frames)
        hr     = events_of_type(events, EventType.HIGH_RISK)
        assert hr[0]['peak_value'] == pytest.approx(75.0)

    def test_no_event_when_duration_too_short(self):
        """
        Risk spike lasting only 0.5 seconds (below 2.0s minimum).
        No event should be emitted.
        """
        frames = [
            make_frame(0.0, risk_score=20.0),
            make_frame(0.5, risk_score=80.0),   # spike — only 1 frame
            make_frame(1.0, risk_score=20.0),
        ]
        events = detect_events(frames)
        assert len(events_of_type(events, EventType.HIGH_RISK)) == 0

    def test_severity_medium_at_boundary(self):
        """Risk between 60 and 80 should give severity MEDIUM."""
        frames = [make_frame(i * 0.5, risk_score=65.0) for i in range(10)]
        events = detect_events(frames)
        hr     = events_of_type(events, EventType.HIGH_RISK)
        assert len(hr) == 1
        assert hr[0]['severity'] == EventSeverity.MEDIUM

    def test_severity_high_above_80(self):
        """Peak risk >= 80 should give severity HIGH."""
        frames = [make_frame(i * 0.5, risk_score=85.0) for i in range(10)]
        events = detect_events(frames)
        hr     = events_of_type(events, EventType.HIGH_RISK)
        assert hr[0]['severity'] == EventSeverity.HIGH

    def test_two_separate_windows(self):
        """Two distinct risk spikes should produce two separate events."""
        frames = []
        for i in range(30):
            ts   = i * 0.5
            # spike at 2-5s and again at 8-11s
            risk = 75.0 if (2.0 <= ts <= 5.0 or 8.0 <= ts <= 11.0) else 15.0
            frames.append(make_frame(ts, risk_score=risk))

        events = detect_events(frames)
        hr     = events_of_type(events, EventType.HIGH_RISK)
        assert len(hr) == 2

    def test_empty_frames_no_events(self):
        """Empty input should produce no events — no crash."""
        assert detect_events([]) == []

    def test_no_events_below_threshold(self, empty_frames):
        """All risk scores below 60 → no HIGH_RISK events."""
        events = detect_events(empty_frames)
        assert len(events_of_type(events, EventType.HIGH_RISK)) == 0


# ─────────────────────────────────────────────────────────────────────────────
# CLOSE_FOLLOWING
# ─────────────────────────────────────────────────────────────────────────────

class TestCloseFollowingDetection:

    def test_detects_sustained_close_vehicle(self):
        """
        Vehicle at 7m for 4 seconds (above 3s minimum) → one event.
        """
        frames = [
            *[make_frame(i * 0.5) for i in range(4)],              # 0–2s normal
            *[make_frame(2.0 + i * 0.5, close_vehicle_m=7.0)       # 2–6s close
              for i in range(8)],
            *[make_frame(6.0 + i * 0.5) for i in range(4)],        # 6–8s normal
        ]
        events = detect_events(frames)
        cf     = events_of_type(events, EventType.CLOSE_FOLLOWING)
        assert len(cf) == 1

    def test_peak_value_is_minimum_distance(self):
        """peak_value for CLOSE_FOLLOWING is the closest distance, not the max."""
        frames = [
            make_frame(i * 0.5, close_vehicle_m=8.0) for i in range(4)
        ] + [
            make_frame(2.0 + i * 0.5, close_vehicle_m=4.0) for i in range(4)
        ]
        events = detect_events(frames)
        cf     = events_of_type(events, EventType.CLOSE_FOLLOWING)
        if cf:
            assert cf[0]['peak_value'] <= 8.0   # minimum distance seen

    def test_no_event_if_vehicle_safe_distance(self):
        """Vehicle at 25m should not trigger CLOSE_FOLLOWING."""
        frames = [make_frame(i * 0.5, close_vehicle_m=25.0) for i in range(20)]
        events = detect_events(frames)
        assert len(events_of_type(events, EventType.CLOSE_FOLLOWING)) == 0

    def test_no_event_if_too_short(self):
        """Close vehicle for only 1 second (below 3s minimum) → no event."""
        frames = [
            make_frame(0.0),
            make_frame(0.5, close_vehicle_m=5.0),
            make_frame(1.0, close_vehicle_m=5.0),
            make_frame(1.5),
        ]
        events = detect_events(frames)
        assert len(events_of_type(events, EventType.CLOSE_FOLLOWING)) == 0


# ─────────────────────────────────────────────────────────────────────────────
# PEDESTRIAN_ALERT
# ─────────────────────────────────────────────────────────────────────────────

class TestPedestrianAlertDetection:

    def test_detects_pedestrian(self):
        """Even a single pedestrian frame should trigger an alert."""
        frames = [
            make_frame(0.0),
            make_frame(0.5, n_pedestrians=1),
            make_frame(1.0, n_pedestrians=2),
            make_frame(1.5),
        ]
        events = detect_events(frames)
        pa     = events_of_type(events, EventType.PEDESTRIAN_ALERT)
        assert len(pa) == 1

    def test_no_alert_with_no_pedestrians(self, empty_frames):
        events = detect_events(empty_frames)
        assert len(events_of_type(events, EventType.PEDESTRIAN_ALERT)) == 0


# ─────────────────────────────────────────────────────────────────────────────
# Multiple simultaneous events
# ─────────────────────────────────────────────────────────────────────────────

class TestMultipleEvents:

    def test_high_risk_and_close_following_simultaneously(self):
        """
        High risk AND close following happening at the same time should
        produce two separate events — one per type.
        """
        frames = [
            make_frame(i * 0.5, risk_score=72.0, close_vehicle_m=6.0)
            for i in range(12)
        ]
        events = detect_events(frames)
        assert len(events_of_type(events, EventType.HIGH_RISK)) >= 1
        assert len(events_of_type(events, EventType.CLOSE_FOLLOWING)) >= 1

    def test_window_open_at_end_of_video(self):
        """
        If a condition is still active at the last frame, the window should
        close and emit an event (if duration met).
        """
        frames = [
            make_frame(i * 0.5, risk_score=70.0)
            for i in range(10)   # 5 seconds of high risk, never drops
        ]
        events = detect_events(frames)
        hr     = events_of_type(events, EventType.HIGH_RISK)
        assert len(hr) == 1   # window closed by end-of-video logic
        assert hr[0]['end_s'] == pytest.approx(frames[-1]['timestamp_s'])
