"""Scoring and frame choice for the Nexar crash videos (evaluation/nexar.py)."""
import cv2
import numpy as np
import pytest

from evaluation.nexar import (average_precision, frame_numbers, mean_average_precision, pretend_events, read_frames,
                              read_metadata, shown, training_ends, urgency)


def test_average_precision_by_hand():
    # ranked: hit, miss, hit -> 1/2 * 1/1 + 1/2 * 2/3
    assert average_precision([1, 0, 1], [.9, .8, .7]) == pytest.approx(0.5 + 1 / 3)
    assert average_precision([1, 1, 0, 0], [.9, .8, .7, .6]) == 1


def test_clips_with_equal_scores_gain_nothing_from_their_order():
    assert average_precision([1, 1, 0, 0], [0, 0, 0, 0]) == average_precision([0, 0, 1, 1], [0, 0, 0, 0]) == 0.5
    # one hit above, the rest tied at zero: 1/2 * 1 + 1/2 * 2/4
    assert average_precision([0, 1, 1, 0], [0, .5, 0, 0]) == pytest.approx(0.75)


def test_average_precision_matches_the_definition_on_random_clips():
    rng = np.random.default_rng(0)
    for _ in range(50):
        y, s = rng.random(40) < 0.5, rng.integers(0, 8, 40) / 8
        expected, before = 0.0, 0.0
        for t in sorted(set(s), reverse=True):                  # every threshold, straight from the paper's formula
            above = s >= t
            recall = y[above].sum() / y.sum()
            expected += (recall - before) * y[above].mean()
            before = recall
        assert average_precision(y, s) == pytest.approx(expected)


def test_average_precision_matches_scikit_learn():
    metrics = pytest.importorskip('sklearn.metrics')
    rng = np.random.default_rng(1)
    for _ in range(20):
        y, s = rng.random(60) < 0.4, rng.integers(0, 12, 60) / 12
        assert average_precision(y, s) == pytest.approx(metrics.average_precision_score(y, s))


def test_mean_over_the_times_to_the_event():
    ap, mean = mean_average_precision([1, 0, 0, 1], [.9, .1, .9, .1], [.5, .5, 1., 1.])
    assert ap == {0.5: 1.0, 1.0: 0.5} and mean == 0.75


def test_training_videos_are_cut_where_the_challenge_cuts():
    assert training_ends(20.0, 19.9) == [0.5]                   # always one, however late the danger shows
    assert training_ends(20.0, 18.8) == [0.5, 1.0]
    assert training_ends(20.0, 18.0) == [0.5, 1.0, 1.5]
    made_up = pretend_events([40.0] * 200, [(20, 18.5, 40), (22, 21.7, 40)])
    assert all(10 <= e <= 40 and round(e - a, 6) in (1.5, 0.3) for e, a in made_up)


def test_frames_are_counted_back_from_the_end():
    numbers, dt = frame_numbers(301, 30.0)
    assert numbers[0] == 0 and numbers[-1] == 300 and dt == pytest.approx(0.1) and set(np.diff(numbers)) == {3}
    numbers, _ = frame_numbers(1200, 30.0, end_s=19.5)
    assert numbers[-1] == 585 and len(numbers) == 101
    assert frame_numbers(90, 30.0, end_s=99)[0][-1] == 89       # never past the end


def test_the_frames_asked_for_are_the_ones_read(tmp_path):
    path = str(tmp_path / 'v.mp4')
    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'mp4v'), 30, (64, 32))
    for i in range(30):
        w.write(np.full((32, 64, 3), i * 8, np.uint8))
    w.release()
    got = [f.mean() / 8 for f in read_frames(path, [2, 11, 29])]
    assert got == pytest.approx([2, 11, 29], abs=0.6)
    with pytest.raises(ValueError):
        list(read_frames(path, [40]))


def test_metadata_times(tmp_path):
    (tmp_path / 'm.csv').write_text('file_name,time_of_event,time_of_alert\n1.mp4,19.5,18.6\n2.mp4,,\n')
    assert [r['time_of_event'] for r in read_metadata(tmp_path / 'm.csv')] == [19.5, None]


def test_the_warning_as_a_score():
    def frames(*ttcs):
        return [([], {'ttc_s': t, 'level': 'warning' if t and t < 2.5 else 'clear'}) for t in ttcs]
    assert urgency(frames(None, 4.0, 2.0, None)) == 0.5
    assert urgency(frames(None, None)) == 0
    assert urgency(frames(1.0, 4.0), last=1) == 0.25             # only the end counts
    assert shown(frames(2.0, 5.0, 5.0), last=3) and not shown(frames(2.0, 5.0, 5.0), last=2)
