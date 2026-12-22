"""The end-to-end warning test (evaluation/kitti_fcw.py), on synthetic drives with perfect detections."""
import numpy as np

from data.class_info import DET_CLASS_NAMES
from evaluation.kitti_fcw import hfov_from_calib, match_to_labels, replay, score_sequence
from evaluation.kitti_tracking import model_box, parse_tracking_labels
from inference.pipeline import WarningPipeline, is_hidden
from models.geometry import compute_crop
from tests.test_kitti_tracking import H, P2, W, _approach, _label


def _drive(tmp_path, lines, n, keep=lambda f: True):
    """Labels on disk, and the detections a perfect detector would have saved."""
    folder = tmp_path / 'training' / 'label_02'
    folder.mkdir(parents=True)
    (folder / '0000.txt').write_text('\n'.join(lines) + '\n')
    crop = compute_crop(H, W)
    labels = [(l.frame, model_box(l.obj.box, crop)) for l in parse_tracking_labels(folder / '0000.txt') if keep(l.frame)]
    labels = [(f, b) for f, b in labels if b is not None]
    np.savez(tmp_path / 'dets.npz', size=np.array([H, W]), seg=np.zeros((n, 256, 512), np.uint8),
             frame=np.array([f for f, _ in labels], int), box=np.array([b for _, b in labels], float).reshape(-1, 4),
             cls=np.full(len(labels), DET_CLASS_NAMES.index('car')), score=np.full(len(labels), 0.9))
    return tmp_path / 'dets.npz'


def test_warns_about_an_approaching_car(tmp_path):
    path = _drive(tmp_path, _approach(z0=45.0, speed=10.0, n=36), 36)
    frames, size = replay(path, hfov_from_calib(P2, W))
    records, agree, false, missed, crossings = score_sequence(tmp_path, '0000', frames, size)
    assert size == (H, W) and len(frames) == 36
    assert [e['hit'] for e in agree['gt_episodes']] == [True] and not false and not missed
    assert np.mean([r['matched'] for r in records]) > 0.9


def test_a_car_the_detector_never_sees_is_a_missed_event(tmp_path):
    path = _drive(tmp_path, _approach(z0=45.0, speed=10.0, n=36), 36, keep=lambda f: False)
    frames, size = replay(path, 80.0)
    records, agree, false, missed, crossings = score_sequence(tmp_path, '0000', frames, size)
    assert not any(r['matched'] for r in records) and not false
    assert len(missed) == 1 and missed[0]['type'] == 'Car' and missed[0]['ttc_gt'] < 2.5


def test_no_event_and_no_warning_at_constant_distance(tmp_path):
    path = _drive(tmp_path, [_label(f, 0, (0.0, 1.65, 25.0)) for f in range(30)], 30)
    _, agree, false, missed, crossings = score_sequence(tmp_path, '0000', *replay(path, 80.0))
    assert not agree['gt_episodes'] and not false and not missed


def test_cyclist_matches_a_person_or_a_bicycle_but_not_a_car():
    box = [100.0, 100.0, 140.0, 180.0]
    for name, ok in (('person', True), ('bicycle', True), ('car', False)):
        assert (0 in match_to_labels([{'box': box, 'class_name': name}], [('Cyclist', box)])) == ok
    assert match_to_labels([{'box': [0, 0, 9, 9], 'class_name': 'car'}], [('Car', box)]) == {}


def test_pipeline_forgets_the_last_video():
    pipe = WarningPipeline(hfov_deg=80.0)
    seg = np.zeros((256, 512), np.uint8)
    det = {'box': [240.0, 120.0, 280.0, 150.0], 'class_id': 2, 'class_name': 'car', 'confidence': 0.9}
    first = [pipe.track_frame([dict(det)], seg, H, W)[0][0]['track_id'] for _ in range(3)]
    pipe.reset(frame_dt=0.1)
    assert pipe.camera is None and pipe.frame_idx == 0
    assert [pipe.track_frame([dict(det)], seg, H, W)[0][0]['track_id'] for _ in range(3)] == first


def test_what_hides_an_object():
    det = lambda cls, *box: {'box': list(map(float, box)), 'class_name': cls}
    car = det('car', 200, 90, 260, 130)
    assert is_hidden(car, [car, det('car', 190, 100, 270, 160)])
    assert not is_hidden(car, [car, det('car', 230, 100, 300, 160)])            # half of its wheels in view
    assert not is_hidden(car, [car, det('car', 190, 60, 270, 120)])             # that one is further away
    rider, bike = det('person', 240, 90, 256, 130), det('bicycle', 235, 105, 262, 145)
    assert not is_hidden(rider, [rider, bike]) and is_hidden(rider, [rider, det('car', 230, 100, 280, 150)])


def _pass_behind(hide):
    """A car 30 m ahead comes out from behind a nearer one, its visible part
    growing downwards. Neither gets closer."""
    pipe = WarningPipeline(hfov_deg=80.0)
    pipe.reset(frame_dt=0.1)
    out = []
    for f in range(20):
        far = {'box': [250.0, 120.0, 270.0, min(127.0 + 0.7 * f, 140.0)], 'class_id': 2, 'class_name': 'car', 'confidence': 0.9}
        near = {'box': [236.0, 124.0, 286.0, 165.0], 'class_id': 2, 'class_name': 'car', 'confidence': 0.9}
        seg = np.full((256, 512), 13, np.uint8)
        tracked, _, _ = pipe.track_frame([far, near] if hide else [far], seg, H, W)
        out.append(next((d['expansion_rate'] for d in tracked if d['box'][3] < 150), None))
    return out


def test_an_object_coming_out_from_behind_another_is_not_an_approach():
    assert all(r is None for r in _pass_behind(hide=True))
    assert max(r for r in _pass_behind(hide=False) if r is not None) > 0.5      # without the nearer car: an approach


def test_a_car_that_only_crosses_is_not_an_event(tmp_path):
    """Closing at 10 m/s from 24 m, and passing from left to right at 12 m/s: in
    the lane for three frames, 1.8 s before it could be reached."""
    path = _drive(tmp_path, [_label(f, 0, (-12.0 + 1.2 * f, 1.65, 24.0 - f)) for f in range(20)], 20)
    _, agree, _, missed, crossings = score_sequence(tmp_path, '0000', *replay(path, 80.0))
    assert not agree['gt_episodes'] and not agree['pred_episodes'] and not missed
    assert len(agree['lane_episodes']) == 1
    assert len(crossings) == 1 and crossings[0]['x_then'] > 3.2
