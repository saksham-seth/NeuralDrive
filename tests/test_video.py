"""Output video between processed frames (inference/video.py)."""
import numpy as np
import pytest

from inference.video import interpolate_result


def _res(dets, depth=0.0, level='clear'):
    return {'detections': dets, 'depth': np.full((4, 8), depth, np.float32),
            'uncertainty': np.zeros((4, 8), np.float32), 'seg': np.zeros((4, 8), np.int64),
            'fcw': {'level': level}, 'rgb': None}


def _car(tid, box, z):
    return {'track_id': tid, 'class_name': 'car', 'box': box, 'world_x': 0.0, 'world_z': z}


def test_boxes_of_a_track_move_between_frames_not_double():
    a = _res([_car(1, [100, 50, 140, 80], 20.0)], depth=0.0)
    b = _res([_car(1, [120, 50, 160, 90], 18.0)], depth=1.0, level='caution')
    rgb = np.ones((4, 8, 3), np.uint8)
    m = interpolate_result(a, b, 0.25, rgb)
    assert len(m['detections']) == 1
    assert m['detections'][0]['box'] == [105, 50, 145, 82]
    assert m['detections'][0]['world_z'] == pytest.approx(19.5)
    assert m['depth'][0, 0] == pytest.approx(0.25)
    assert m['rgb'] is rgb and m['fcw']['level'] == 'clear'          # nearer frame: a
    assert interpolate_result(a, b, 0.75, rgb)['fcw']['level'] == 'caution'


def test_tracks_seen_once_show_in_the_nearer_half():
    a = _res([_car(1, [0, 0, 10, 10], 10.0), _car(2, [20, 0, 30, 10], 12.0)])
    b = _res([_car(1, [2, 0, 12, 10], 9.0), _car(3, [40, 0, 50, 10], 30.0)])
    early = {d['track_id'] for d in interpolate_result(a, b, 0.3, None)['detections']}
    late = {d['track_id'] for d in interpolate_result(a, b, 0.6, None)['detections']}
    assert early == {1, 2} and late == {1, 3}


def test_missing_panels_fall_back_to_the_nearer_result():
    a, b = _res([]), _res([])
    a['uncertainty'] = None
    assert interpolate_result(a, b, 0.2, None)['uncertainty'] is None


def test_sampling_keeps_the_rate_and_cuts_long_videos():
    from inference.video import sampling
    assert sampling(29.97, 396) == (3, 132)          # a 13 s clip: all of it, at 10 Hz
    assert sampling(23.98, 263) == (2, 132)          # 12 Hz: the nearest the frame rate allows
    stride, n = sampling(30.0, 30 * 60)              # one minute: the first 15 s, still at 10 Hz
    assert (stride, n) == (3, 150) and n * stride / 30.0 == 15.0
    assert sampling(5.0, 50) == (1, 50)              # slower than 10 Hz: every frame
    assert sampling(30.0, 0)[1] == 150               # frame count unknown: up to the cap


def test_iter_video_reports_progress_and_returns_what_process_video_does(tmp_path):
    import cv2
    from inference.video import iter_video, process_video, source_size

    path = str(tmp_path / 'clip.mp4')
    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'mp4v'), 20.0, (64, 32))
    for i in range(10):
        w.write(np.full((32, 64, 3), 10 * i, np.uint8))
    w.release()
    assert source_size(path) == (64, 32) and source_size(str(tmp_path / 'none.mp4')) == (0, 0)

    class Engine:
        def look_ahead(self, frames):
            self.looked_at = len(frames)
            return {'bend': -0.1}

        def reset(self, frame_dt, bend):
            self.dt, self.bend, self.n = frame_dt, bend, 0

        def process_frame(self, rgb):
            self.n += 1
            return self.n

    engine, steps, seen = Engine(), None, []
    steps = iter_video(path, engine)
    while True:
        try:
            seen.append(next(steps))
        except StopIteration as stop:
            out = stop.value
            break
    assert seen == [(i, 5) for i in range(1, 6)]                  # 20 fps: every 2nd frame
    assert out == ([1, 2, 3, 4, 5], 20.0, 2) and engine.dt == pytest.approx(0.1)
    assert engine.looked_at == 8 and engine.bend == -0.1
    calls = []
    assert process_video(path, engine, progress_callback=lambda *a: calls.append(a)) == out
    assert calls == seen
