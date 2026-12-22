"""HOTA, MOTA and IDF1 (evaluation/tracking_metrics.py) on cases worked out by hand and against a brute-force
version, and KITTI's scoring rules (evaluation/kitti_mot.py)."""
from itertools import permutations

import numpy as np
import pytest

from evaluation.kitti_mot import load_labels, perfect_ids, scored_frames, switch_causes, write_kitti
from evaluation.tracking_metrics import ALPHAS, overlap, score_sequence, summarise
from models.geometry import compute_crop


def run(frames):
    return summarise([score_sequence([(np.array(g, int), np.array(t, int), np.array(iou, float).reshape(len(g), len(t)))
                                      for g, t, iou in frames])])


def test_overlap():
    a, b = [[0, 0, 10, 10]], [[5, 0, 15, 10], [20, 20, 30, 30], [0, 0, 10, 10]]
    assert overlap(a, b)[0] == pytest.approx([1 / 3, 0, 1])
    assert overlap(a, [[5, 0, 100, 100]], of_first=True)[0, 0] == pytest.approx(0.5)
    assert overlap(a, []).shape == (1, 0)


def test_perfect_tracking():
    r = run([([1, 2], [7, 9], [[1, 0], [0, 1]])] * 10)
    assert all(r[k] == pytest.approx(1) for k in ('HOTA', 'DetA', 'AssA', 'MOTA', 'IDF1', 'LocA'))
    assert r['switches'] == r['breaks'] == r['mostly_lost'] == 0 and r['mostly_tracked'] == 2


def test_one_object_changes_id_halfway():
    r = run([([1], [7 if f < 5 else 8], [[1]]) for f in range(10)])
    # every match shares its pair of ids with 5 of the object's 10 frames
    assert r['DetA'] == pytest.approx(1) and r['AssA'] == pytest.approx(0.5) and r['HOTA'] == pytest.approx(0.5 ** 0.5)
    assert r['switches'] == 1 and r['MOTA'] == pytest.approx(0.9) and r['IDF1'] == pytest.approx(0.5)


def test_an_object_found_half_the_time_keeps_its_id():
    r = run([([1], [7] if f % 2 else [], [[1]] if f % 2 else []) for f in range(10)])
    assert r['DetA'] == pytest.approx(0.5) and r['AssA'] == pytest.approx(0.5) and r['HOTA'] == pytest.approx(0.5)
    assert r['switches'] == 0 and r['MOTA'] == pytest.approx(0.5) and r['IDF1'] == pytest.approx(2 * 5 / 15)


def test_two_objects_swap_ids():
    r = run([([1, 2], [7, 8] if f < 5 else [8, 7], [[1, 0], [0, 1]]) for f in range(10)])
    assert r['AssA'] == pytest.approx(5 / 15) and r['switches'] == 2 and r['IDF1'] == pytest.approx(0.5)


def test_a_loose_box_counts_up_to_its_overlap():
    r = run([([1], [7], [[0.62]])] * 4)
    assert r['HOTA'] == pytest.approx(np.mean(ALPHAS < 0.62)) and r['MOTA'] == 1
    r = run([([1], [7], [[0.4]])] * 4)                          # below 0.5: a miss and a false box
    assert r['MOTA'] == pytest.approx(-1) and r['IDF1'] == 0 and r['HOTA'] == pytest.approx(8 / 19)


def test_false_boxes():
    r = run([([1], [7, 8], [[1, 0]])] * 10)
    assert r['DetA'] == pytest.approx(0.5) and r['AssA'] == pytest.approx(1) and r['MOTA'] == pytest.approx(0)


def test_sequences_are_added_up_before_dividing():
    good, bad = [([1], [7], [[1]])] * 30, [([1], [], [])] * 10
    one = lambda frames: score_sequence([(np.array(g, int), np.array(t, int), np.array(i, float).reshape(len(g), len(t)))
                                         for g, t, i in frames])
    r = summarise([one(good), one(bad)])
    assert r['MOTA'] == pytest.approx(0.75) and r['DetA'] == pytest.approx(0.75) and r['AssA'] == pytest.approx(1)


# ---- the same from the definitions, trying every pairing

def every_pairing(n, m):
    if n <= m:
        for cols in permutations(range(m), n):
            yield list(zip(range(n), cols))
    else:
        for rows in permutations(range(n), m):
            yield list(zip(rows, range(m)))


def brute_force(frames):
    G, T = sorted({g for f in frames for g in f[0]}), sorted({t for f in frames for t in f[1]})
    length = lambda k, v: sum(v in f[k] for f in frames)
    together = {(g, t): 0.0 for g in G for t in T}
    for gs, ts, iou in frames:
        for i, g in enumerate(gs):
            for j, t in enumerate(ts):
                together[g, t] += iou[i][j] / max(sum(iou[i]) + sum(row[j] for row in iou) - iou[i][j], 1e-12)
    align = {(g, t): c / (length(0, g) + length(1, t) - c) for (g, t), c in together.items()}
    pairs = [max(every_pairing(len(gs), len(ts)), key=lambda p: sum(align[gs[i], ts[j]] * iou[i][j] for i, j in p))
             for gs, ts, iou in frames]
    n_true, n_tracked, hota = sum(len(f[0]) for f in frames), sum(len(f[1]) for f in frames), []
    for alpha in ALPHAS:
        matched = [(gs[i], ts[j]) for (gs, ts, iou), p in zip(frames, pairs) for i, j in p if iou[i][j] >= alpha]
        tp = len(matched)
        ass = [(n := matched.count(m)) / (length(0, m[0]) + length(1, m[1]) - n) for m in matched]
        hota.append((tp / (n_true + n_tracked - tp) * np.mean(ass)) ** 0.5 if tp else 0.0)
    best = max(sum(sum(G[i] in gs and T[j] in ts and iou[gs.index(G[i])][ts.index(T[j])] >= 0.5 for gs, ts, iou in frames)
                   for i, j in p) for p in every_pairing(len(G), len(T)))
    return np.mean(hota), 2 * best / (n_true + n_tracked)


def test_against_brute_force():
    rng = np.random.default_rng(0)
    for _ in range(60):
        frames = []
        for _ in range(8):
            g, t = ([int(v) for v in np.flatnonzero(rng.random(4) < 0.7)] for _ in range(2))
            iou = rng.random((len(g), len(t))) * (rng.random((len(g), len(t))) < 0.7)
            frames.append((g, t, iou.tolist()))
        r = run(frames)
        hota, idf1 = brute_force(frames)
        assert r['HOTA'] == pytest.approx(hota) and r['IDF1'] == pytest.approx(idf1)


# ---- KITTI's rules

H, W = 375, 1242                                                # the demo sees columns 246 to 996


def _labels(tmp_path, *objects, riders_neutral=True):
    path = tmp_path / '0000.txt'
    path.write_text('\n'.join(f"0 {i} {kind} {cut} {hidden} 0 {' '.join(map(str, box))} 1.5 1.6 4 0 1.6 20 0"
                              for i, (kind, box, cut, hidden) in enumerate(objects)) + '\n')
    return load_labels(path, compute_crop(H, W), 1, riders_neutral)


def _counts(labels, cls, *boxes):
    name = {'car': 'car', 'pedestrian': 'person'}[cls]
    (g, t, iou), = scored_frames(labels, [[(i, name, np.array(b, float)) for i, b in enumerate(boxes)]], cls)[0]
    return len(g), len(t)


CAR, FAR = [400, 180, 500, 250], [700, 180, 800, 250]


def test_a_tracked_box_on_something_not_scored_counts_neither_way(tmp_path):
    for kind, cut, hidden in (('Van', 0, 0), ('Car', 1, 0), ('Car', 0, 3)):
        assert _counts(_labels(tmp_path, (kind, CAR, cut, hidden)), 'car', CAR) == (0, 0)
        assert _counts(_labels(tmp_path, (kind, CAR, cut, hidden)), 'car', CAR, FAR) == (0, 1)
    assert _counts(_labels(tmp_path, ('Car', CAR, 0, 2)), 'car', CAR) == (1, 1)
    assert _counts(_labels(tmp_path, ('Truck', CAR, 0, 0)), 'car', CAR) == (0, 1)         # a truck taken for a car


def test_small_and_dont_care_boxes_are_set_aside_only_if_unmatched(tmp_path):
    small, big = [600, 200, 640, 224], [600, 190, 640, 230]
    region = ('DontCare', [650, 150, 996, 300], -1, -1)
    assert _counts(_labels(tmp_path, ('Car', CAR, 0, 0), region), 'car', CAR, small, FAR) == (1, 1)
    assert _counts(_labels(tmp_path, ('Car', CAR, 0, 0), region), 'car', big) == (1, 1)
    assert _counts(_labels(tmp_path, ('Car', small, 0, 0)), 'car', small) == (1, 1)


def test_objects_at_the_edge_of_what_the_demo_sees(tmp_path):
    half_in, outside = [200, 180, 300, 250], [20, 180, 200, 250]
    labels = _labels(tmp_path, ('Car', half_in, 0, 0), ('Car', outside, 0, 0))
    assert labels[0]['boxes'] == [[246, 180, 300, 250]] and labels[0]['scored'] == [False]
    assert _counts(labels, 'car', [246, 180, 300, 250]) == (0, 0)


def test_riders(tmp_path):
    rider = ('Cyclist', CAR, 0, 0)
    assert _counts(_labels(tmp_path, rider), 'pedestrian', CAR) == (0, 0)
    assert _counts(_labels(tmp_path, rider, riders_neutral=False), 'pedestrian', CAR) == (0, 1)


def test_perfect_identities_repair_only_the_ids():
    frames = [(np.array([1]), np.array([7 if f < 5 else 8, 9]), np.array([[1.0, 0.0]])) for f in range(10)]
    r = summarise([score_sequence(perfect_ids(frames))])
    assert r['AssA'] == pytest.approx(1) and r['switches'] == 0 and r['DetA'] == pytest.approx(0.5)


def test_why_an_id_changed():
    box, other = np.array([100.0, 100, 140, 180]), np.array([300.0, 100, 340, 180])
    label = lambda hidden=0: {'ids': [1, 2], 'boxes': [box, other], 'occlusion': [hidden, 0]}
    cases = {'mostly hidden in between': (label(2), []), 'other': (label(), []),
             'old id moved to a neighbour': (label(), [(7, 'car', other)]),
             'two tracks on the object': (label(), [(7, 'car', box + 4)]),
             'old id on nothing labelled': (label(), [(7, 'car', box + 400)])}
    for cause, (now, still) in cases.items():
        frames = [([1], [i], np.ones((1, 1))) for i in (7, 8)]
        got = switch_causes([label(), now], [[(7, 'car', box)], [(8, 'car', box)] + still], frames, [(1, 1, 7, 8)])
        assert {k for k, n in got.items() if n} == {cause}


def test_exported_files(tmp_path):
    labels = _labels(tmp_path, ('Car', CAR, 0, 1), ('DontCare', FAR, -1, -1), ('Car', FAR, 1, 0))
    write_kitti(tmp_path, '0000', labels, [[(3, 'car', np.array(CAR, float)), (4, 'truck', np.array(FAR, float))]])
    truth = (tmp_path / 'labels/label_02/0000.txt').read_text().splitlines()
    assert [line.split()[:4] for line in truth] == [['0', '0', 'Car', '0'], ['0', '2', 'Car', '1'], ['0', '-1', 'DontCare', '-1']]
    tracks = (tmp_path / 'trackers/neuraldrive/data/0000.txt').read_text().splitlines()
    assert [line.split()[1:3] for line in tracks] == [['3', 'Car']] and len(tracks[0].split()) == 18
