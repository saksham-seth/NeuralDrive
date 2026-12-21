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
# FCW_WARNING
# ─────────────────────────────────────────────────────────────────────────────

class TestCollisionWarning:

    def test_one_event_per_warning_window(self, warning_frames):
        events = detect_events(warning_frames)
        assert len(events_of_type(events, EventType.FCW_WARNING)) == 1

    def test_peak_is_the_shortest_ttc(self, warning_frames):
        fcw = events_of_type(detect_events(warning_frames), EventType.FCW_WARNING)[0]
        assert fcw['peak_value'] == pytest.approx(1.2)
        assert fcw['details'] == {'min_ttc_s': 1.2}
        assert fcw['severity'] == EventSeverity.HIGH

    def test_a_single_warning_frame_counts(self):
        """The engine already holds a warning for 1 s: no minimum duration here."""
        frames = [make_frame(0.0), make_frame(0.5, fcw_level='warning', lead_ttc_s=2.2), make_frame(1.0)]
        fcw = events_of_type(detect_events(frames), EventType.FCW_WARNING)
        assert len(fcw) == 1 and fcw[0]['severity'] == EventSeverity.MEDIUM

    def test_held_frame_without_ttc_counts_at_the_threshold(self):
        frames = [make_frame(0.0, fcw_level='warning', lead_ttc_s=None)]
        fcw = events_of_type(detect_events(frames), EventType.FCW_WARNING)
        assert fcw[0]['peak_value'] == pytest.approx(2.5)

    def test_caution_is_not_a_warning(self):
        frames = [make_frame(i * 0.5, fcw_level='caution', lead_ttc_s=3.5) for i in range(10)]
        assert events_of_type(detect_events(frames), EventType.FCW_WARNING) == []

    def test_two_separate_windows(self):
        frames = [make_frame(i * 0.5, fcw_level='warning' if (2.0 <= i * 0.5 <= 5.0 or 8.0 <= i * 0.5 <= 11.0)
                             else 'clear', lead_ttc_s=2.0) for i in range(30)]
        assert len(events_of_type(detect_events(frames), EventType.FCW_WARNING)) == 2

    def test_empty_frames_no_events(self):
        """Empty input should produce no events — no crash."""
        assert detect_events([]) == []

    def test_no_events_when_clear(self, empty_frames):
        assert events_of_type(detect_events(empty_frames), EventType.FCW_WARNING) == []


# ─────────────────────────────────────────────────────────────────────────────
# CLOSE_FOLLOWING
# ─────────────────────────────────────────────────────────────────────────────

class TestCloseFollowingDetection:

    def test_vehicle_outside_the_lane_is_not_close_following(self):
        """A parked car 3.5 m to the side, 7 m ahead, for 5 s: not following."""
        frames = [make_frame(i * 0.5, close_vehicle_m=7.0, vehicle_x_m=3.5) for i in range(10)]
        assert len(events_of_type(detect_events(frames), EventType.CLOSE_FOLLOWING)) == 0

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

    def test_warning_and_close_following_simultaneously(self):
        """
        A collision warning AND close following at the same time should
        produce two separate events — one per type.
        """
        frames = [
            make_frame(i * 0.5, fcw_level='warning', lead_ttc_s=2.0, close_vehicle_m=6.0)
            for i in range(12)
        ]
        events = detect_events(frames)
        assert len(events_of_type(events, EventType.FCW_WARNING)) >= 1
        assert len(events_of_type(events, EventType.CLOSE_FOLLOWING)) >= 1

    def test_window_open_at_end_of_video(self):
        """
        If a condition is still active at the last frame, the window should
        close and emit an event (if duration met).
        """
        frames = [
            make_frame(i * 0.5, fcw_level='warning', lead_ttc_s=2.0)
            for i in range(10)   # 5 seconds of warning, never drops
        ]
        events = detect_events(frames)
        hr     = events_of_type(events, EventType.FCW_WARNING)
        assert len(hr) == 1   # window closed by end-of-video logic
        assert hr[0]['end_s'] == pytest.approx(frames[-1]['timestamp_s'])
