"""
Tests for the ByteTrack-style tracker and its Kalman filters
(models/prediction/tracker.py), and the trajectory rollout from its state.
"""
import numpy as np
import pytest

from inference.pipeline import WarningPipeline
from models.prediction.tracker import (RangeKF, Tracker, buffered_iou_matrix, greedy_match,
                                       iou_matrix)
from models.prediction.trajectory import TrajectoryPredictor


def _det(box, z=20.0, x=0.0, conf=0.9, cls='car', sigma_z=0.5, sigma_x=0.1, valid=True):
    return {'box': list(map(float, box)), 'class_name': cls, 'class_id': 0,
            'confidence': conf, 'world_x': x, 'world_z': z, 'range_sigma': sigma_z,
            'lateral_sigma': sigma_x, 'range_valid': valid}


def _ids(out):
    return [d['track_id'] for d in out]


# ── Building blocks ──────────────────────────────────────────────────────────

def test_iou_matrix_and_greedy_match():
    a = [[0, 0, 10, 10], [20, 0, 30, 10]]
    b = [[20, 0, 30, 10], [0, 0, 10, 5], [100, 100, 110, 110]]
    iou = iou_matrix(a, b)
    assert iou[0, 1] == pytest.approx(0.5)
    assert iou[1, 0] == pytest.approx(1.0)
    assert greedy_match(iou, 0.3) == [(1, 0), (0, 1)]
    assert greedy_match(iou, 0.6) == [(1, 0)]
    # Two 5 px boxes 4 px apart: no overlap, but they match once buffered
    assert iou_matrix([[0, 0, 5, 5]], [[4, 0, 9, 5]])[0, 0] < 0.15
    assert buffered_iou_matrix([[0, 0, 5, 5]], [[4, 0, 9, 5]])[0, 0] > 0.4


def test_range_kf_is_consistent_with_true_noise():
    """With measurements drawn from the stated noise, mean NIS is ~2 (2-D)."""
    rng = np.random.default_rng(0)
    nis = []
    for _ in range(50):                               # 50 independent tracks
        x, z, vx, vz = rng.uniform(-3, 3), rng.uniform(10, 50), 0.0, rng.uniform(-8, 3)
        sigma = np.array([0.2, 0.05 * z])
        kf = RangeKF([x + rng.normal(0, sigma[0]), z + rng.normal(0, sigma[1])], sigma,
                     accel_std=0.5)
        for _ in range(30):
            x, z = x + vx * 0.15, z + vz * 0.15
            kf.predict(0.15)
            nis.append(kf.update([x + rng.normal(0, sigma[0]), z + rng.normal(0, sigma[1])], sigma))
    assert np.mean(nis[len(nis) // 3:]) == pytest.approx(2.0, abs=0.35)


def test_range_outlier_is_down_weighted():
    """One box bottom hidden by the hood: range jumps 40% for one frame."""
    def last_two(jump):
        tr = Tracker(frame_dt=0.2)
        for i in range(10):
            tr.update([_det([100, 50, 200, 150], z=20.0, sigma_z=0.3)])
        a = tr.update([_det([100, 50, 200, 150], z=28.0 if jump else 20.0, sigma_z=0.3)])[0]
        return a
    out = last_two(True)
    assert out['world_z'] < 21.5                       # a plain KF would move most of the 8 m
    assert abs(out['velocity']) < 3.0


# ── Velocity and range ───────────────────────────────────────────────────────

def test_velocity_is_metres_per_second_without_lag():
    dt = 0.2                                          # 5 processed frames per second
    tr = Tracker(frame_dt=dt)
    for i in range(12):
        out = tr.update([_det([100, 50, 200, 150], z=60.0 - 1.0 * i, sigma_z=0.3)])
    # Closing at 5 m/s. The old EMA + line-fit tracker needed ~20 frames to settle.
    assert out[0]['velocity'] == pytest.approx(-5.0, abs=0.3)
    assert out[0]['velocity_sigma'] < 1.0
    assert tr.get_velocity(out[0]['track_id']) == out[0]['velocity']


def test_box_expansion_gives_the_same_ttc_as_the_range():
    """A car closing at 8 m/s from 40 m: its box grows as 1/Z, so h/(dh/dt)
    is Z/closing, and the expansion TTC matches the range-rate TTC."""
    dt, v, f, H = 0.15, 8.0, 256.0, 1.5
    tr = Tracker(frame_dt=dt)
    for i in range(14):
        z = 40.0 - v * dt * i
        h = f * H / z
        out = tr.update([_det([256 - h, 128 - h / 2, 256 + h, 128 + h / 2], z=z, sigma_z=0.2)])
    rate, sigma = out[0]['expansion_rate'], out[0]['expansion_sigma']
    assert 1.0 / rate == pytest.approx(z / v, rel=0.05)
    assert rate > 2 * sigma
    still = Tracker(frame_dt=dt)
    for i in range(14):
        out = still.update([_det([200, 100, 260, 130], z=30.0)])
    assert abs(out[0]['expansion_rate']) < 2 * out[0]['expansion_sigma']


def test_velocity_withheld_until_three_range_updates():
    tr = Tracker(frame_dt=0.2)
    v = [tr.update([_det([100, 50, 200, 150], z=30.0 - i)])[0] for i in range(3)]
    assert v[0]['velocity_sigma'] is None and v[1]['velocity_sigma'] is None
    assert v[2]['velocity_sigma'] is not None


def test_noisy_far_range_is_smoothed_more_than_near():
    rng = np.random.default_rng(3)
    spread = {}
    for z_true, sigma in ((10.0, 0.1), (60.0, 4.0)):
        tr = Tracker(frame_dt=0.15)
        zs = []
        for _ in range(40):
            out = tr.update([_det([100, 50, 200, 150], z=z_true + rng.normal(0, sigma), sigma_z=sigma)])
            zs.append(out[0]['world_z'])
        spread[z_true] = np.std(zs[10:]) / sigma      # filtered spread relative to raw noise
    assert spread[60.0] < 0.6
    assert spread[60.0] < spread[10.0]


def test_invalid_range_is_not_a_measurement():
    tr = Tracker(frame_dt=0.2)
    tr.update([_det([100, 50, 200, 150], z=20.0)])
    out = tr.update([_det([101, 50, 201, 150], z=999.0, valid=False)])
    assert out[0]['world_z'] == pytest.approx(20.0, abs=0.5)


def test_lost_track_that_coasts_past_the_camera_is_dropped():
    """Regression (vid2): a lost track closing fast coasted to a negative
    range, and every horizon update then scaled its lateral state by
    z_new / 1e-3, until it read x = 0.0 (in the ego lane) when re-found."""
    tr = Tracker(frame_dt=0.125)
    for i in range(8):                                  # 20 m -> 6 m at 14 m/s, a car
        tr.update([dict(_det([80, 46, 106, 53], z=20.0 - 1.75 * i, x=-8.0, sigma_z=0.3),
                        range_offset_m=0.69)])
    assert len(tr.tracks) == 1
    for k in range(6):                                  # lost; the horizon drifts
        tr.update([])
        tr.apply_camera_change(256.0, 1.35, 35.70 + 0.01 * k, 1.35, 35.71 + 0.01 * k)
        assert all(abs(t.range_kf.x[0]) < 50 for t in tr.tracks)
    assert tr.tracks == []                              # passed the camera: gone


def test_object_in_view_is_never_behind_the_camera():
    """A range filter that runs away (here: a wrong 30 m/s closing speed, then
    measurements it takes for outliers) restarts instead of passing the camera."""
    tr = Tracker()
    tr.reset(frame_dt=0.1)
    z = [40.0 - 3.0 * i for i in range(8)] + [19.0] * 25
    out = [tr.update([_det([100, 100, 140, 140], z=v, sigma_z=0.2)]) for v in z]
    assert all(d['world_z'] > 0 for frame in out for d in frame)
    assert out[-1][0]['world_z'] == pytest.approx(19.0, abs=1.0)


def test_no_range_from_a_box_without_a_visible_contact():
    """Regression (vid2): a car alongside, cut by the image side, read 1.6 m
    (its side at the image edge); those readings must not move the filter."""
    tr = Tracker(frame_dt=0.125)
    for i in range(6):
        out = tr.update([_det([150 - 10 * i, 60, 230 - 10 * i, 110], z=8.0, x=-2.5, sigma_z=0.3)])
    tid, z_before = out[0]['track_id'], out[0]['world_z']
    for i in range(3):
        out = tr.update([dict(_det([0, 58, 160, 130], z=1.6, x=-2.5, sigma_z=0.1), contact_visible=False)])
    assert out[0]['track_id'] == tid
    assert out[0]['world_z'] == pytest.approx(z_before, abs=0.5)


def test_range_is_a_bound_until_the_ground_contact_is_seen():
    """vid3: a parked car cut by the left image side for its whole life has no
    range filter; its box-bottom range is shown, but marked as an upper bound."""
    tr = Tracker(frame_dt=0.125)
    for _ in range(3):
        out = tr.update([dict(_det([0, 160, 22, 183], z=4.1, x=-3.0), contact_visible=False)])
    tid = out[0]['track_id']
    assert out[0]['range_is_bound'] and out[0]['world_z'] == pytest.approx(4.1)
    out = tr.update([_det([11, 160, 37, 183], z=4.0, x=-3.0)])     # clear of the side margin
    assert out[0]['track_id'] == tid and not out[0]['range_is_bound']


def test_calibration_change_is_not_read_as_motion():
    """Camera height estimate 1.35 -> 1.70 m: every range grows 26% in one frame."""
    f, v = 256.0, 100.0
    def run(convert):
        tr = Tracker(frame_dt=0.2)
        for _ in range(10):
            out = tr.update([_det([100, 50, 200, 150], z=20.0, sigma_z=0.3)])
        if convert:
            tr.apply_camera_change(f, 1.35, v, 1.70, v)
        for _ in range(2):
            out = tr.update([_det([100, 50, 200, 150], z=20.0 * 1.70 / 1.35, sigma_z=0.3)])
        return out[0]
    assert abs(run(True)['velocity']) < 0.3
    assert run(True)['world_z'] == pytest.approx(25.19, abs=0.1)
    assert abs(run(False)['velocity']) > 1.5          # unconverted: a fake approach speed


def test_horizon_change_maps_range_exactly():
    tr = Tracker(frame_dt=0.2)
    tr.update([_det([100, 50, 200, 150], z=20.0)])
    f, c = 256.0, 1.5
    # box bottom 19.2 px below a horizon at row 100; the horizon moves down 4 px
    tr.apply_camera_change(f, c, 100.0, c, 104.0)
    assert tr.tracks[0].range_kf.x[1] == pytest.approx(f * c / (f * c / 20.0 - 4.0))


def test_tilt_change_moves_tracks_by_their_column():
    """The horizon starts to fall by 0.05 rows per column: a car 64 columns right of the centre
    is then 3.2 rows less below it, one at the centre is unchanged."""
    f, c = 256.0, 1.5
    tr = Tracker(frame_dt=0.2)
    tr.update([_det([300, 50, 340, 80], z=20.0, x=64.0 * 20.0 / f), _det([100, 50, 200, 150], z=20.0, x=0.0)])
    tr.apply_camera_change(f, c, 100.0, c, 100.0, tilt_change=0.05)
    side, middle = sorted((t.range_kf.x for t in tr.tracks), key=lambda s: -s[0])
    assert side[1] == pytest.approx(f * c / (f * c / 20.0 - 3.2))
    assert side[0] / side[1] == pytest.approx(64.0 / f)               # still in the same column
    assert middle[1] == pytest.approx(20.0)


def test_track_pushed_to_the_horizon_starts_again():
    """A car 90 m away is 4.3 rows below the horizon. If the horizon drops by 4, that row would mean over
    1 km, and the filter then took every later measurement for an outlier."""
    f, c = 256.0, 1.5
    tr = Tracker(frame_dt=0.1)
    box = [250, 95, 262, 104.3]
    for _ in range(3):
        tr.update([_det(box, z=90.0)])
    tr.apply_camera_change(f, c, 100.0, c, 104.0)
    assert tr.tracks[0].range_kf is None
    out = tr.update([_det(box, z=60.0)])
    assert out[0]['world_z'] == pytest.approx(60.0)


def test_horizon_change_maps_an_offset_track_through_its_ground_range():
    """With a contact offset d the state is the ground range minus d: the
    re-expression must go through the ground range, then subtract d again."""
    f, c, d = 256.0, 1.5, 0.7
    det = _det([100, 50, 200, 150], z=20.0 - d)
    det['range_offset_m'] = d
    tr = Tracker(frame_dt=0.2)
    tr.update([det])
    tr.apply_camera_change(f, c, 100.0, c, 104.0)
    assert tr.tracks[0].range_kf.x[1] == pytest.approx(f * c / (f * c / 20.0 - 4.0) - d)


# ── Association ──────────────────────────────────────────────────────────────

def test_new_track_needs_two_sightings_except_on_first_frame():
    tr = Tracker()
    assert _ids(tr.update([_det([10, 10, 50, 50])])) == [0]      # first frame: shown at once
    out = tr.update([_det([12, 10, 52, 50]), _det([300, 10, 340, 50])])
    assert _ids(out) == [0]                                        # newcomer is tentative
    out = tr.update([_det([14, 10, 54, 50]), _det([302, 10, 342, 50])])
    assert sorted(_ids(out)) == [0, 1]


def test_one_frame_false_positive_never_shown_or_numbered():
    tr = Tracker()
    tr.update([_det([10, 10, 50, 50])])
    tr.update([_det([12, 10, 52, 50]), _det([300, 10, 340, 50])])  # flash
    for k in range(3):
        out = tr.update([_det([14 + 2 * k, 10, 54 + 2 * k, 50])])
    assert _ids(out) == [0]
    assert tr.next_id == 1


def test_low_confidence_detection_keeps_track_alive():
    tr = Tracker()
    tr.update([_det([10, 10, 50, 50], conf=0.9)])
    out = tr.update([_det([12, 10, 52, 50], conf=0.3)])            # blurred / occluded
    assert _ids(out) == [0]
    assert out[0]['confidence'] == pytest.approx(0.3)


def test_low_confidence_detection_never_starts_a_track():
    tr = Tracker()
    for _ in range(3):
        assert tr.update([_det([10, 10, 50, 50], conf=0.3)]) == []
    assert tr.next_id == 0


def test_unsure_detections_carry_a_track_only_so_long():
    tr = Tracker(frame_dt=0.1, max_unsure_s=0.3)
    tr.update([_det([10, 10, 50, 50], conf=0.9)])
    shown = [len(tr.update([_det([10, 10, 50, 50], conf=0.3)])) for _ in range(6)]
    assert shown == [1, 1, 1, 0, 0, 0]
    assert _ids(tr.update([_det([10, 10, 50, 50], conf=0.9)])) == [0]        # and it is still the same object


def test_the_pipeline_ignores_unsure_detections():
    tr = WarningPipeline().tracker
    tr.update([_det([10, 10, 50, 50], conf=0.9)])
    assert tr.update([_det([10, 10, 50, 50], conf=0.45)]) == []


def test_fast_lateral_motion_keeps_id_via_prediction():
    """30 px/frame on a 40 px box: consecutive raw boxes overlap at IoU 0.14."""
    tr = Tracker()
    ids = []
    for k in range(10):
        out = tr.update([_det([30 * k, 100, 30 * k + 40, 140])])
        ids += _ids(out)
    assert set(ids) == {0}


def test_distant_small_box_is_confirmed_and_keeps_id():
    """A 5 px car drifting 4 px per frame: zero plain IoU, matched with buffered IoU."""
    tr = Tracker()
    tr.update([_det([0, 0, 10, 10])])                          # someone else on frame 1
    ids = []
    for k in range(6):
        ids += [d['track_id'] for d in tr.update([_det([0, 0, 10, 10]),
                                                 _det([200 + 4 * k, 60, 205 + 4 * k, 65])])
                if d['box'][0] > 100]
    assert len(ids) == 5 and set(ids) == {1}                  # confirmed on its 2nd frame


def test_track_survives_short_gap_and_expires_after_max_lost():
    tr = Tracker(frame_dt=0.2, max_lost_s=1.0)                     # 5 frames
    for k in range(4):
        tr.update([_det([100 + 2 * k, 50, 140 + 2 * k, 90])])
    for _ in range(3):
        assert tr.update([]) == []
    out = tr.update([_det([114, 50, 154, 90])])
    assert _ids(out) == [0]
    for _ in range(6):
        tr.update([])
    tr.update([_det([126, 50, 166, 90])])
    out = tr.update([_det([128, 50, 168, 90])])
    assert _ids(out) == [1]


def test_class_gating_and_majority_vote():
    tr = Tracker()
    tr.update([_det([10, 10, 50, 50], cls='car')])
    out = tr.update([_det([11, 10, 51, 50], cls='person')])        # not the car's box
    assert out == []
    for cls in ('truck', 'car', 'car'):
        out = tr.update([_det([12, 10, 52, 50], cls=cls)])
    assert out[0]['track_id'] == 0 and out[0]['class_name'] == 'car'


def test_reset_clears_state():
    tr = Tracker()
    tr.update([_det([10, 10, 50, 50])])
    tr.reset(frame_dt=0.1)
    assert tr.tracks == [] and tr.next_id == 0 and tr.frame_dt == 0.1


# ── Trajectories from the Kalman state ───────────────────────────────────────

def test_trajectory_from_state_uses_kalman_velocity():
    tr = Tracker(frame_dt=0.2)
    for i in range(12):
        out = tr.update([_det([100, 50, 200, 150], z=60.0 - i, x=0.0, sigma_z=0.3)])
    tid = out[0]['track_id']
    trajs = TrajectoryPredictor(n_hypotheses=3, n_future_steps=4, dt=0.5).predict_all_tracks(out, tr)
    mean_path = trajs[tid][0]
    assert mean_path[-1][1] == pytest.approx(out[0]['world_z'] - 5.0 * 2.0, abs=0.8)
    again = TrajectoryPredictor(n_hypotheses=3, n_future_steps=4, dt=0.5).predict_all_tracks(out, tr)
    assert np.allclose(trajs[tid][1], again[tid][1])               # stable across frames
