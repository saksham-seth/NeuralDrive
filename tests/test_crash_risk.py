"""The crash-risk measurements and the saved trees (inference/crash_risk.py)."""
import numpy as np
import pytest

from inference.crash_risk import RiskFeatures, score_trees

CLEAR = {'ttc_s': None, 'level': 'clear'}
ROAD = np.zeros((256, 512), np.uint8)


def vehicle(cx, h, i=0, cls='car', **more):
    return dict({'track_id': i, 'class_name': cls, 'box': [cx - h / 2, 150 - h / 2, cx + h / 2, 150 + h / 2],
                 'world_x': 9.0, 'world_z': 20.0, 'range_valid': True, 'ttc_s': None, 'ttc_scale_s': None}, **more)


def run(make, frames=15, seg=ROAD, fcw=CLEAR):
    risk = RiskFeatures()
    risk.reset(0.1)
    for k in range(frames):
        risk.update(make((k - frames + 1) * 0.1), fcw, seg)
    return risk.values()


def test_growing_without_drifting_is_a_collision_course():
    v = run(lambda t: [vehicle(120, 60 * np.exp(0.8 * t))])         # far off to the left, in nobody's lane
    assert v['growth_0'] == pytest.approx(0.8, abs=0.02) and v['miss_0'] < 0.05
    assert v['course'] == pytest.approx(0.8, abs=0.02) and v['nearest_now'] == 0


def test_passing_beside_is_not():
    v = run(lambda t: [vehicle(120 - 90 * t, 60 * np.exp(0.8 * t))])
    assert v['drift_0'] == pytest.approx(90, abs=1) and v['miss_0'] == pytest.approx(90 / 0.8 / 60, rel=0.05)
    assert v['course'] == 0 and v['course_gain'] == 0


def test_drift_that_every_distant_car_shares_is_the_camera_turning():
    def scene(t):
        return [vehicle(200 + 40 * t, 60 * np.exp(0.8 * t))] + [vehicle(100 * i + 40 * t, 15, i) for i in (1, 2, 3)]
    v = run(scene)
    assert v['turn'] == pytest.approx(40, abs=0.5) and v['drift_0'] == pytest.approx(0, abs=0.5) and v['course'] > 0.7


def test_heading_inward_or_outward():
    assert run(lambda t: [vehicle(100 + 50 * t, 60)])['inward_0'] == pytest.approx(50, abs=0.5)
    assert run(lambda t: [vehicle(400 + 50 * t, 60)])['inward_0'] == pytest.approx(-50, abs=0.5)


def test_sizes_over_time_and_new_arrivals():
    v = run(lambda t: [vehicle(300, 40, 0)] + ([vehicle(60, 80, 1)] if t > -0.55 else []), frames=25)
    assert (v['tallest_now'], v['second_now'], v['tallest_1s'], v['newcomer']) == (80, 40, 40, 80)
    assert v['vehicles'] == 2


def test_only_the_past_is_used_and_reset_forgets():
    risk, scene = RiskFeatures(), [vehicle(200, 50)]
    risk.reset(0.1)
    for _ in range(10):
        risk.update(scene, CLEAR, ROAD)
    before = risk.values()
    assert risk.values() == before
    risk.reset(0.1)
    risk.update([], CLEAR, ROAD)
    assert risk.values()['tallest_2s'] == 0 and risk.values()['road_now'] == 1


def test_an_empty_road_and_people_do_not_count_as_vehicles():
    v = run(lambda t: [vehicle(250, 90, cls='person')])
    assert v['people'] == 1 and v['vehicles'] == 0 and v['height_0'] == 0 and all(np.isfinite(list(v.values())))


def test_the_saved_trees_give_what_scikit_learn_gives():
    pytest.importorskip('sklearn')
    from scripts.train_crash_risk import boosting, export
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 5))
    y = X[:, 0] * X[:, 1] + 0.3 * rng.normal(size=300) > 0
    model = boosting(3, 40).fit(X, y)
    saved = export(model, list('abcde'))
    assert [score_trees(saved, x) for x in X[:50]] == pytest.approx(model.predict_proba(X[:50])[:, 1], abs=1e-4)
