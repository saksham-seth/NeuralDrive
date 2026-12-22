"""
Tests for monocular ground-plane ranging (models/geometry.py).

The headline regression test is test_closer_car_has_smaller_range: the old
pipeline computed Z = midas_inverse_depth * 60, so moving closer to a car made
its reported distance go UP.
"""

import numpy as np
import pytest

from inference.pipeline import WarningPipeline
from models.geometry import (
    MAX_RANGE_M, MIN_RANGE_M, CONTACT_OFFSET_M, CameraModel, HoodEstimator, HorizonEstimator,
    compute_crop, contact_offset_m, contact_visible, covered_share,
    hood_outline,
)
from models.prediction.trajectory import TrajectoryPredictor


def _project_car(cam: CameraModel, z: float, x: float = 0.0,
                 width_m: float = 1.8, height_m: float = 1.55):
    """Ideal pinhole box of a car at forward distance z, lateral offset x."""
    v_bottom = cam.row_for_range(z)
    w = cam.fx * width_m / z
    h = cam.fy * height_m / z
    u = cam.cx + cam.fx * x / z
    return [u - w / 2, v_bottom - h, u + w / 2, v_bottom]


@pytest.fixture
def cam():
    crop = compute_crop(1080, 1920)            # 16:9 dashcam
    return CameraModel.from_prior(crop, hfov_deg=90.0, height_m=1.35)


# ── Crop / intrinsics ────────────────────────────────────────────────────────

def test_crop_16x9_keeps_bottom():
    c = compute_crop(1080, 1920)
    assert (c.x0, c.crop_w) == (0, 1920)
    assert c.crop_h == 960 and c.y0 == 120           # top 120 rows dropped
    assert c.scale == pytest.approx(512 / 1920)


def test_crop_ultrawide_centres():
    c = compute_crop(1000, 3000)
    assert c.y0 == 0 and c.crop_w == 2000 and c.x0 == 500


def test_prior_intrinsics_16x9(cam):
    # 90 deg HFOV over the full width -> f = W/2 in source px; 256 px in model px
    assert cam.fx == pytest.approx(256.0)
    assert cam.cx == pytest.approx(256.0)
    # Source centre row 540 -> crop row 420 -> model row 112
    assert cam.horizon_v == pytest.approx(112.0)


# ── Range ────────────────────────────────────────────────────────────────────

def test_closer_car_has_smaller_range(cam):
    """Regression: moving closer must never increase the reported distance."""
    ranges = []
    for z_true in [40, 30, 20, 15, 10, 7, 5]:
        _, z, _, ok = cam.box_to_world(_project_car(cam, z_true))
        assert ok
        ranges.append(z)
    assert all(a > b for a, b in zip(ranges, ranges[1:]))


@pytest.mark.parametrize("z_true", [3.0, 8.0, 15.0, 30.0, 60.0])
def test_range_recovers_ground_truth(cam, z_true):
    _, z, _, _ = cam.box_to_world(_project_car(cam, z_true))
    assert z == pytest.approx(z_true, rel=1e-6)


def test_lateral_sign_and_value(cam):
    x_right, _, _, _ = cam.box_to_world(_project_car(cam, 20.0, x=3.5))
    x_left,  _, _, _ = cam.box_to_world(_project_car(cam, 20.0, x=-3.5))
    assert x_right == pytest.approx(3.5, rel=1e-6)
    assert x_left == pytest.approx(-3.5, rel=1e-6)


def test_box_above_horizon_is_invalid(cam):
    box = [200, 50, 260, cam.horizon_v - 5]
    _, z, _, ok = cam.box_to_world(box)
    assert not ok and z == MAX_RANGE_M


def test_range_sigma_grows_quadratically(cam):
    s10 = cam.range_sigma(10.0)
    s20 = cam.range_sigma(20.0)
    assert s20 == pytest.approx(4 * s10)


def test_range_matches_finite_difference(cam):
    """sigma_Z model is the derivative of the range function."""
    v = cam.row_for_range(25.0)
    dz = cam.range_from_row(v) - cam.range_from_row(v + 1.0)
    assert dz == pytest.approx(cam.range_sigma(25.0, sigma_v_px=1.0), rel=0.1)


# ── Horizon self-calibration ─────────────────────────────────────────────────

def test_horizon_estimator_recovers_true_horizon(cam):
    """Cars rendered with the TRUE horizon pull a wrong prior onto it."""
    rng = np.random.default_rng(0)
    true_v = cam.horizon_v
    est = HorizonEstimator(prior_v=true_v + 25, height_m=cam.height_m)
    for _ in range(60):
        z = rng.uniform(8, 40)
        box = _project_car(cam, z, x=rng.uniform(-4, 4),
                           height_m=rng.normal(1.55, 0.08))
        box[3] += rng.normal(0, 0.7)             # detector noise on the bottom edge
        est.update([{'class_name': 'car', 'box': box}])
    assert est.value == pytest.approx(true_v, abs=2.0)


def test_horizon_estimator_handles_camera_pitched_down():
    """Steep downward pitch (horizon near the top, as on vid2) is not clipped."""
    crop = compute_crop(1080, 1920)
    cam = CameraModel.from_prior(crop, hfov_deg=90.0, height_m=1.35)
    cam.horizon_v = 32.0                       # ~17 deg down
    rng = np.random.default_rng(1)
    est = HorizonEstimator(prior_v=112.0, height_m=cam.height_m)
    for _ in range(60):
        box = _project_car(cam, rng.uniform(10, 60), x=rng.uniform(-4, 4),
                           height_m=rng.normal(1.55, 0.08))
        est.update([{'class_name': 'car', 'box': box}])
    assert est.value == pytest.approx(32.0, abs=2.0)


def test_joint_fit_recovers_horizon_and_camera_height():
    """Wrong height prior (1.1 m vs 1.6 m): the joint fit recovers both."""
    crop = compute_crop(1080, 1920)
    cam = CameraModel.from_prior(crop, hfov_deg=90.0, height_m=1.6)
    rng = np.random.default_rng(2)
    fixed = HorizonEstimator(prior_v=cam.horizon_v + 10, height_m=1.1)
    joint = HorizonEstimator(prior_v=cam.horizon_v + 10, height_m=1.1, fit_height=True)
    for _ in range(80):
        box = _project_car(cam, rng.uniform(6, 50), x=rng.uniform(-4, 4),
                           height_m=rng.normal(1.55, 0.05))
        box[3] += rng.normal(0, 0.3)
        det = {'class_name': 'car', 'box': box}
        fixed.update([det]); joint.update([det])
    assert joint.height_m == pytest.approx(1.6, abs=0.08)
    assert joint.value == pytest.approx(cam.horizon_v, abs=1.0)
    assert fixed.height_m == 1.1                          # the old rule keeps the prior
    assert abs(fixed.value - cam.horizon_v) > 3.0         # and its horizon is off


def test_joint_fit_falls_back_without_distance_spread(cam):
    """Every car at the same distance gives no slope: keep the prior height."""
    est = HorizonEstimator(prior_v=cam.horizon_v, height_m=cam.height_m, fit_height=True)
    for i in range(60):
        est.update([{'class_name': 'car', 'box': _project_car(cam, 20.0, x=-4 + 0.1 * i)}])
    assert est.height_m == cam.height_m
    assert est.value == pytest.approx(cam.horizon_v, abs=0.5)


def _tilted_traffic(cam, tilt, n=150, seed=3, noise=0.4):
    """Boxes of cars across the road as a camera with this horizon slope sees them."""
    rng = np.random.default_rng(seed)
    for _ in range(n):
        z, x = rng.uniform(8, 50), rng.uniform(-9, 9)
        box = _project_car(cam, z, x=x, height_m=rng.normal(1.55, 0.05))
        shift = tilt * ((box[0] + box[2]) / 2 - cam.cx) + rng.normal(0, noise)
        box[1] += shift
        box[3] += shift
        yield z, {'class_name': 'car', 'box': box}


@pytest.mark.parametrize('tilt', [-0.042, 0.03])
def test_tilted_camera_is_found_and_ranges_agree_on_both_sides(cam, tilt):
    """Regression (vid3, 2.3 deg): with a level horizon the cars on the low side read far too close."""
    cars = list(_tilted_traffic(cam, tilt))
    errors = {}
    for fit_tilt in (False, True):
        est = HorizonEstimator(cam.horizon_v + 10, 1.2, fit_height=True, fit_tilt=fit_tilt)
        c = est.calibrate(CameraModel(**cam.__dict__), [d for _, d in cars])
        far = [(z, c.box_to_world(d['box'])[1]) for z, d in cars if z > 25]
        errors[fit_tilt] = np.median([abs(r - z) / z for z, r in far])
    assert c.tilt == pytest.approx(tilt, abs=0.004)
    assert errors[True] < 0.05 < errors[False]


def _hill(cam, i):
    """The camera's horizon in frame i: from frame 100 on the road rises, 5 rows within half a second."""
    return cam.horizon_v + 5.0 * min(1.0, max(0.0, (i - 100) / 5))


def _drive(cam, frames, seed=4):
    """Per frame the boxes of three cars at 15, 28 and 45 m, with the horizon of _hill."""
    rng = np.random.default_rng(seed)
    for i in range(frames):
        now = CameraModel(**{**cam.__dict__, 'horizon_v': _hill(cam, i)})
        boxes = [_project_car(now, z, x=x) for z, x in ((15.0, -3.5), (28.0, 0.0), (45.0, 3.5))]
        yield [{'class_name': 'car', 'class_id': 13, 'confidence': 0.9, 'box': [v + rng.normal(0, 0.2) for v in b]} for b in boxes]


def test_horizon_follows_a_hill_in_a_video_only(cam):
    """Regression (vid1): 200 boxes look back over seconds, and a car that kept its distance went from 41 to 26 m."""
    video, long = (HorizonEstimator(cam.horizon_v, cam.height_m, fit_height=True) for _ in range(2))
    for i, dets in enumerate(_drive(cam, 112)):
        follows, slow = video.update(dets, dt=0.1), long.update(dets)
    assert abs(follows - _hill(cam, 111)) < 1.2 < 3.5 < abs(slow - _hill(cam, 111))


def test_a_hill_is_not_read_as_motion(cam):
    """All three cars keep their distance: the horizon's own movement must not become a closing speed."""
    pipe = WarningPipeline(hfov_deg=90.0, cam_height_m=cam.height_m, contact_offset=False)
    pipe.reset(frame_dt=0.1)
    for i, dets in enumerate(_drive(cam, 130)):
        tracked, _, _ = pipe.track_frame(dets, None, 1080, 1920)
        if i > 100:
            for d, z in zip(sorted(tracked, key=lambda d: d['world_z']), (15.0, 28.0, 45.0)):
                assert d['world_z'] == pytest.approx(z, rel=0.15) and abs(d['velocity']) < 0.12 * z


def test_a_look_ahead_calibrates_the_first_frame(cam):
    """Mounted 0.5 m higher than assumed and pointing down: known from other frames of the video, not guessed."""
    real = CameraModel(**{**cam.__dict__, 'height_m': 1.85, 'horizon_v': cam.horizon_v - 30})
    rng = np.random.default_rng(5)
    preview = [[{'class_name': 'car', 'class_id': 13, 'confidence': 0.9, 'box': _project_car(real, rng.uniform(8, 50), x=x)}
                for x in (-7, -3.5, 0, 3.5, 7)] for _ in range(8)]
    # A person: a car would give its own distance away by its height
    first = [{'class_name': 'person', 'class_id': 11, 'confidence': 0.9, 'box': _project_car(real, 15.0, width_m=0.6, height_m=1.7)}]
    z = {}
    for name, frames in (('cold', ()), ('warm', preview)):
        pipe = WarningPipeline(hfov_deg=90.0, cam_height_m=1.35, contact_offset=False)
        pipe.reset(frame_dt=0.1, preview=frames)
        z[name] = pipe.track_frame([dict(d) for d in first], None, 1080, 1920)[0][0]['world_z']
    assert z['warm'] == pytest.approx(15.0, rel=0.05) and abs(z['cold'] - 15.0) > 4


def test_level_camera_keeps_a_level_horizon(cam):
    est = HorizonEstimator(cam.horizon_v, cam.height_m, fit_height=True)
    est.update([d for _, d in _tilted_traffic(cam, 0.0)])
    assert est.tilt == 0.0


def test_tilt_is_kept_while_the_cars_in_view_cannot_tell(cam):
    """Once found, a tilt stays until a level horizon fits better. Uneven later boxes hide most of
    what it gains, which must not switch it off and on. A level road must."""
    est = HorizonEstimator(cam.horizon_v, cam.height_m, fit_height=True)
    est.update([d for _, d in _tilted_traffic(cam, -0.042)])
    assert est.tilt < 0
    seen = []
    for _, d in _tilted_traffic(cam, -0.042, n=300, seed=5, noise=4.5):
        est.update([d])
        seen.append(est.tilt)
    assert max(seen) < 0
    for _, d in _tilted_traffic(cam, 0.0, n=400, seed=6):
        est.update([d])
    assert abs(est.tilt) < 0.004


def test_no_tilt_from_cars_in_one_column(cam):
    """All cars straight ahead say nothing about a sideways slope."""
    rng = np.random.default_rng(4)
    est = HorizonEstimator(cam.horizon_v, cam.height_m, fit_height=True)
    for _ in range(100):
        est.update([{'class_name': 'car', 'box': _project_car(cam, rng.uniform(8, 50), x=rng.uniform(-.3, .3))}])
    assert est.tilt == 0.0


def test_tilt_moves_the_horizon_with_the_column(cam):
    """A point m * (u - cx) rows lower is as far away as the level one at the image centre."""
    level = _project_car(cam, 20.0, x=6.0)
    tilted = CameraModel(**{**cam.__dict__, 'tilt': 0.05})
    shift = 0.05 * ((level[0] + level[2]) / 2 - cam.cx)
    box = [level[0], level[1] + shift, level[2], level[3] + shift]
    assert tilted.box_to_world(box) == pytest.approx(cam.box_to_world(level))


def test_horizon_votes_ignore_visible_car_side(cam):
    """A side-on car has a much wider box but the same height: same vote."""
    rear = _project_car(cam, 15.0, x=-3.0, width_m=1.8)
    side = _project_car(cam, 15.0, x=-3.0, width_m=4.5)
    e1 = HorizonEstimator(prior_v=0.0, height_m=cam.height_m, min_votes=1)
    e2 = HorizonEstimator(prior_v=0.0, height_m=cam.height_m, min_votes=1)
    e1.update([{'class_name': 'car', 'box': rear}])
    e2.update([{'class_name': 'car', 'box': side}])
    assert e1.value == pytest.approx(e2.value)


def test_horizon_estimator_ignores_people_and_truncated_boxes(cam):
    est = HorizonEstimator(prior_v=100.0, height_m=cam.height_m)
    person = {'class_name': 'person', 'box': _project_car(cam, 10.0)}
    cut_off = {'class_name': 'car', 'box': [100, 150, 300, 255]}   # touches bottom edge
    est.update([person, cut_off])
    assert est.value == pytest.approx(100.0)


# ── Units in tracking and prediction ─────────────────────────────────────────

def test_trajectory_uses_frame_interval():
    pred = TrajectoryPredictor(n_hypotheses=3, n_future_steps=4, dt=0.5)
    history = [(0.0, 30.0 - 1.0 * i) for i in range(6)]  # 1 m per frame
    # At 0.2 s per frame that is 5 m/s -> 2.5 m per 0.5 s prediction step
    traj = pred.predict(history, frame_dt=0.2)[0]
    assert traj[0][1] == pytest.approx(25.0 - 2.5)
    assert traj[-1][1] == pytest.approx(25.0 - 2.5 * 4)


# ── Contact offset ───────────────────────────────────────────────────────────

def test_contact_offset_moves_the_range_to_the_nearest_point(cam):
    """The box bottom is the lowest visible point, d metres behind the nearest
    corner: subtracting d gives the corner. Noise is that of the ground range;
    the lateral position is the bearing at the corrected range."""
    box = _project_car(cam, 15.0, x=2.0)                 # ground contact at 15 m
    x0, z0, s0, ok0 = cam.box_to_world(box)
    x1, z1, s1, ok1 = cam.box_to_world(box, offset_m=0.7)
    assert z0 == pytest.approx(15.0, rel=1e-6) and z1 == pytest.approx(14.3, rel=1e-6)
    assert s1 == s0 and ok1 == ok0
    assert x1 == pytest.approx(x0 * 14.3 / 15.0)


def test_contact_offset_never_drives_range_below_the_floor(cam):
    _, z, _, _ = cam.box_to_world(_project_car(cam, 1.5), offset_m=1.57)
    assert z == MIN_RANGE_M


def test_contact_offsets_cover_vehicles_and_two_wheelers_only():
    for c in ('car', 'truck', 'bus', 'train', 'motorcycle', 'bicycle'):
        assert 0.1 < contact_offset_m(c) < 2.0
    assert CONTACT_OFFSET_M['car'] < CONTACT_OFFSET_M['truck'] < CONTACT_OFFSET_M['bus']
    assert contact_offset_m('person') == 0.0 and contact_offset_m('unknown') == 0.0


# ── Hood and visible ground contact ─────────────────────────────────────────

def test_hood_row_is_the_lowest_ego_box_top_per_frame():
    """vid2: the detector boxes the hood (top ~row 127) and, in about half the
    frames, nearly the whole frame too. The hood is the lower top, and boxes
    reaching the top 35% of the frame never count."""
    hood = HoodEstimator()
    assert hood.row is None
    for k in range(10):
        boxes = [[0, 126 + k % 3, 511, 254]] + ([[0, 3, 511, 254]] if k % 2 else [])
        hood.update(boxes)
    assert hood.row == pytest.approx(127.0)
    only_frame = HoodEstimator()
    for _ in range(10):
        only_frame.update([[0, 3, 511, 254]])
    assert only_frame.row is None


def test_hood_needs_to_be_seen_in_half_the_frames():
    """A close truck that passes the ego test a few times is not a hood."""
    hood = HoodEstimator()
    for k in range(12):
        hood.update([[0, 150, 511, 255]] if k < 4 else [])
    assert hood.row is None
    hood.reset()
    for k in range(4):
        hood.update([[0, 150, 511, 255]])
    assert hood.row == pytest.approx(150.0)


def _hood_depth(edge):
    """Inverse depth of a road seen over a hood whose first row per column is `edge`."""
    rows = np.arange(256)[:, None]
    return np.where(rows >= edge[None], 900.0, 2.0 * np.maximum(rows - 100, 2)).astype(np.float32)


def test_hood_outline_follows_its_edge():
    across = np.linspace(-1, 1, 512)
    edge = 170 + 40 * across ** 2
    assert np.abs(hood_outline(_hood_depth(edge), 170) - edge).max() < 3
    assert hood_outline(_hood_depth(np.full(512, 300.0)), 170) is None            # no step anywhere: no outline


def test_hood_outline_reaches_up_to_a_scoop_the_depth_misses():
    outline = hood_outline(_hood_depth(np.full(512, 180.0)), 130)                 # the detector's box starts at 130
    assert outline[256] == pytest.approx(130, abs=2) and outline[[5, 506]] == pytest.approx([180, 180], abs=2)


def test_wheels_beside_the_hood_are_visible():
    """An overtaking car: its box ends below the hood's highest row, but beside the hood, on the road."""
    pipe = WarningPipeline()
    pipe.reset(frame_dt=0.1, outline=170 + 60 * np.abs(np.linspace(-1, 1, 512)))
    beside, behind = [60, 120, 150, 185], [200, 120, 300, 185]
    assert contact_visible(beside, pipe._hood_under(beside, 170)) and not contact_visible(beside, 170)
    assert not contact_visible(behind, pipe._hood_under(behind, 170))


def test_contact_visible():
    assert contact_visible([200, 90, 260, 130])
    assert not contact_visible([0, 86, 78, 183])                 # cut by the left side
    assert not contact_visible([430, 90, 511.5, 140])            # cut by the right side
    assert contact_visible([0, 40, 400, 200])                    # covers the centre: ahead
    assert not contact_visible([200, 150, 300, 255.5])           # reaches the bottom border
    assert contact_visible([200, 90, 260, 125], hood_row=127.0)
    assert not contact_visible([200, 100, 300, 127], hood_row=127.0)   # wheels behind the hood


def test_contact_hidden_by_an_occluder_in_the_segmentation():
    """A box ending on a wall (label 3) ends at the wall's top, not the ground;
    one ending on road (0) or on another car (13) keeps its range."""
    from models.geometry import label_under_box
    seg = np.zeros((256, 512), np.int64)                   # road everywhere
    seg[131:140, 180:280] = 3                              # a wall under the first box
    wall_box, road_box = [200, 90, 260, 130], [300, 90, 360, 130]
    assert label_under_box(wall_box, seg) == 3 and label_under_box(road_box, seg) == 0
    assert not contact_visible(wall_box, seg=seg)
    assert contact_visible(road_box, seg=seg)
    assert contact_visible(wall_box)                       # no segmentation: geometry only
    seg[131:140, 300:360] = 13                             # the car in front: not an occluder class
    assert contact_visible(road_box, seg=seg)
    assert label_under_box([200, 90, 260, 255], seg) is None     # band below the image


def test_covered_share_of_the_lower_edge():
    box = [100, 50, 200, 100]
    assert covered_share(box, []) == 0.0
    assert covered_share(box, [[100, 80, 150, 140]]) == pytest.approx(0.5)
    assert covered_share(box, [[90, 80, 150, 140], [140, 80, 210, 140]]) == pytest.approx(1.0)   # overlap counted once
    assert covered_share(box, [[90, 80, 210, 103]]) == 0.0          # ends hardly lower: beside it, not in front
    assert covered_share(box, [[90, 101, 210, 140]]) == 0.0         # starts below it: covers nothing
