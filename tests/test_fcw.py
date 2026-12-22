"""
Forward-collision warning (inference/fcw.py) and run-time range intervals
(models/intervals.py). No model weights are loaded.
"""
import math

import numpy as np
import pytest

from evaluation import conformal
from inference.fcw import (CAUTION_TTC_S, HOLD_S, WARNING_TTC_S, ForwardCollisionWarning, agreed_ttc,
                           cut_by_side, in_path, level_for_ttc, only_crosses, scale_ttc, threat, warning_episodes)
from models.intervals import load, range_interval
from visualization.camera import fcw_badge_text


def _obj(x, z, ttc=None, tid=1, cls='car', valid=True, ttc_scale='same', box=(230, 100, 280, 130)):
    """An object whose two TTC cues agree unless ttc_scale is given."""
    return {'track_id': tid, 'class_name': cls, 'world_x': x, 'world_z': z, 'box': list(box),
            'range_valid': valid, 'ttc_s': ttc, 'ttc_scale_s': ttc if ttc_scale == 'same' else ttc_scale}


def test_in_path_needs_ego_lane_and_valid_range():
    assert in_path(_obj(0.5, 20))
    assert not in_path(_obj(3.0, 20))            # next lane / parked at the kerb
    assert not in_path(_obj(0.0, 20, valid=False))


def test_box_cut_by_the_image_side_is_not_in_path():
    """The parked car being passed: its box is cut by the left edge, so its
    centre (and lateral position) slides towards the lane. Never in path,
    unless the box covers the image centre."""
    assert cut_by_side([5, 103, 169, 207]) and not in_path(_obj(-1.6, 2.3, box=(5, 103, 169, 207)))
    assert cut_by_side([400, 90, 510, 200])
    assert not cut_by_side([0, 60, 400, 250])          # very close, covers the centre: ahead
    assert not cut_by_side([41, 103, 181, 183])


def test_scale_ttc_needs_a_clearly_growing_box():
    assert scale_ttc({'expansion_rate': 0.5, 'expansion_sigma': 0.1}) == pytest.approx(2.0)
    assert scale_ttc({'expansion_rate': 0.3, 'expansion_sigma': 0.2}) is None    # 1.5 sigma: noise
    assert scale_ttc({'expansion_rate': -0.5, 'expansion_sigma': 0.1}) is None   # receding
    assert scale_ttc({'expansion_rate': None, 'expansion_sigma': None}) is None  # new track


def test_warning_needs_both_ttc_cues():
    """Range rate alone (a far box whose bottom jitters) is not a warning; the
    agreed TTC is the later of the two."""
    assert agreed_ttc(_obj(0.0, 40.0, ttc=1.5, ttc_scale=None)) is None
    assert agreed_ttc(_obj(0.0, 40.0, ttc=None, ttc_scale=1.5)) is None
    assert agreed_ttc(_obj(0.0, 20.0, ttc=1.5, ttc_scale=3.0)) == 3.0
    fcw = ForwardCollisionWarning()
    assert fcw.update([_obj(0.0, 40.0, ttc=1.5, ttc_scale=None)], 0.0)['level'] == 'clear'
    out = fcw.update([_obj(0.0, 20.0, ttc=2.0, ttc_scale=2.4)], 0.1)
    assert (out['level'], out['ttc_s'], out['ttc_range_s'], out['ttc_scale_s']) == ('warning', 2.4, 2.0, 2.4)


@pytest.mark.parametrize('ttc, level', [
    (None, 'clear'), (WARNING_TTC_S, 'warning'), (WARNING_TTC_S + 0.01, 'caution'),
    (CAUTION_TTC_S, 'caution'), (CAUTION_TTC_S + 0.01, 'clear'),
])
def test_levels_follow_ttc_thresholds(ttc, level):
    assert level_for_ttc(ttc) == level


def test_threat_is_shortest_ttc_in_path_not_nearest_anywhere():
    dets = [_obj(3.2, 6.0, ttc=0.8, tid=1),       # kerbside, closing fast: not in path
            _obj(0.3, 15.0, tid=2),               # nearest in path, not closing
            _obj(-0.4, 30.0, ttc=2.0, tid=3)]     # farther, closing fast
    assert threat(dets)['track_id'] == 3
    assert threat(dets[:2])['track_id'] == 2
    assert threat([dets[0]]) is None
    slowly = _obj(-0.4, 30.0, ttc=9.0, tid=4)     # closing, but far from a caution: the nearest is named
    assert threat([slowly, dets[1]])['track_id'] == 2


def test_no_warning_for_a_car_that_only_crosses():
    """A car crossing 8 m ahead at 9 m/s is in the lane now and 18 m to the side
    by the time it could be reached. The same car without sideways speed, or
    with one that is not certain, does warn."""
    def car(vx, sigma_vx, tid=1, z=8.0, ttc=2.0):
        return dict(_obj(0.0, z, ttc=ttc, tid=tid), lateral_velocity=vx, lateral_cov=(0.01, 0.0, sigma_vx ** 2))
    crossing = car(9.0, 0.5)
    assert in_path(crossing) and only_crosses(crossing, 2.0)
    out = ForwardCollisionWarning().update([crossing], 0.0)
    assert (out['level'], out['ttc_s'], out['track_id']) == ('clear', None, 1)     # still the object ahead
    # 1.2 m/s to the side: its centre leaves the lane in time, its tail does not
    for stays in (car(0.0, 0.5), car(-1.2, 0.1), car(9.0, 6.0)):
        assert ForwardCollisionWarning().update([stays], 0.0)['level'] == 'warning'
    # A slower danger behind the crossing car is not hidden by it
    out = ForwardCollisionWarning().update([crossing, car(0.0, 0.5, tid=2, z=20.0, ttc=2.4)], 0.0)
    assert (out['level'], out['track_id']) == ('warning', 2)


def test_warning_escalates_at_once_and_is_held():
    fcw, dt = ForwardCollisionWarning(), 0.1
    seq = [None, 3.5, 2.0, None, None, None]      # TTC per frame of one lead car
    levels = [fcw.update([_obj(0.0, 15.0, ttc=t)], i * dt)['level'] for i, t in enumerate(seq)]
    assert levels == ['clear', 'caution', 'warning', 'warning', 'warning', 'warning']
    t_after = 2 * dt + HOLD_S
    assert fcw.update([_obj(0.0, 15.0)], t_after)['level'] == 'clear'
    fcw.reset()
    assert fcw.update([], 0.0)['level'] == 'clear'


def test_fcw_reports_its_object():
    fcw = ForwardCollisionWarning().update([_obj(0.2, 12.0, ttc=2.2, tid=7, cls='truck')], 0.0)
    assert (fcw['level'], fcw['track_id'], fcw['class_name'], fcw['range_m'], fcw['ttc_s']) == \
           ('warning', 7, 'truck', 12.0, 2.2)


def test_badge_text():
    assert fcw_badge_text({'level': 'clear', 'range_m': None}) == 'CLEAR'
    assert fcw_badge_text({'level': 'clear', 'range_m': 24.2, 'class_name': 'car', 'ttc_s': None}) == \
        'CLEAR  lead car 24m'
    assert fcw_badge_text({'level': 'warning', 'range_m': 12.0, 'class_name': 'car', 'ttc_s': 2.14,
                           'range_interval_m': (10.4, 13.9)}) == 'WARNING  TTC 2.1 s  car 12m (10-14)'
    # no visible ground contact yet: the range is an upper bound
    assert fcw_badge_text({'level': 'clear', 'range_m': 3.8, 'class_name': 'car', 'ttc_s': None,
                           'range_is_bound': True}) == 'CLEAR  lead car <4m'


def test_range_interval_matches_the_conformal_model():
    m = load()['vehicle']
    lo, hi = range_interval(20.0, 'car')
    elo, ehi = conformal.interval(np.array([20.0]), m['z0_m'], m['q']['0.9'])
    assert (lo, hi) == pytest.approx((elo[0], ehi[0]))
    assert lo < 20.0 < hi and math.log(hi / 20.0) == pytest.approx(math.log(20.0 / lo))


def test_range_interval_by_class():
    assert range_interval(20.0, 'bus') == range_interval(20.0, 'car')
    assert range_interval(20.0, 'person') != range_interval(20.0, 'car')
    assert range_interval(20.0, 'bicycle') is None       # two-wheelers: not calibrated
    assert range_interval(float('nan'), 'car') is None


def test_range_labels_never_cover_the_warning_object():
    """A queue of cars whose labels would overlap: the warning's object keeps
    its label (in the level's colour); overlapping neutral labels are left out."""
    from visualization.camera import render_range_labels
    from visualization.colors import FCW_COLORS, RANGE_LABEL_COLOR
    dets = [{'class_name': 'car', 'track_id': i, 'world_z': 20.0 + i,
             'box': [200 + 6 * i, 100, 230 + 6 * i, 120]} for i in range(5)]
    dets.append({'class_name': 'car', 'track_id': 9, 'world_z': 12.0, 'box': [40, 150, 120, 190]})
    img = render_range_labels(np.zeros((256, 512, 3), np.uint8), dets,
                              {'track_id': 3, 'level': 'caution', 'range_m': 23.0})
    has = lambda c: bool((img.reshape(-1, 3) == np.array(c, np.uint8)).all(1).any())
    assert has(FCW_COLORS['caution'])
    assert has(RANGE_LABEL_COLOR)                          # the car apart from the queue
    assert not img[118:140, 190:200].any()                 # left of the threat's label: nothing drawn


def test_detection_tags_shrink_or_drop_instead_of_overlapping():
    """A row of parked cars: no two tags overlap, the warning's object keeps its
    full tag, and crowded ones fall back to '#id' before being left out."""
    from visualization.camera import _overlaps, detection_tags
    dets = [{'class_name': 'car', 'class_id': 0, 'track_id': i, 'world_z': 30.0 + i,
             'box': [100 + 12 * i, 100, 130 + 12 * i, 120]} for i in range(8)]
    tags = detection_tags(dets, {'track_id': 5, 'level': 'caution'})
    rects = [r for r, _, _ in tags]
    assert all(not _overlaps(r, rects[:k] + rects[k + 1:]) for k, r in enumerate(rects))
    assert tags[0][1] == 'car #5'
    assert any(text.startswith('#') for _, text, _ in tags)
    assert len(tags) < len(dets)
    apart = [{'class_name': 'car', 'class_id': 0, 'track_id': i, 'world_z': 20.0,
              'box': [20 + 150 * i, 100, 60 + 150 * i, 130]} for i in range(3)]
    assert [text for _, text, _ in detection_tags(apart)] == ['car #0', 'car #1', 'car #2']


def test_warning_episodes_are_the_stretches_with_the_warning_on():
    levels = [('clear', None), ('warning', 2.4), ('warning', 2.1), ('warning', None), ('caution', 3.0),
              ('warning', None)]
    res = [{'fcw': {'level': lv, 'ttc_s': t}} for lv, t in levels]
    first, last = warning_episodes(res, 0.1)
    assert (first['start_s'], first['end_s']) == pytest.approx((0.1, 0.4)) and first['min_ttc_s'] == 2.1
    assert (last['start_s'], last['end_s']) == pytest.approx((0.5, 0.6)) and last['min_ttc_s'] is None
    assert warning_episodes([], 0.1) == []
