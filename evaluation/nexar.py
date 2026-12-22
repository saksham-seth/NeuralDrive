"""
The collision warning on real crashes and near-misses: the Nexar dashcam
collision prediction dataset (Moura et al. 2025, https://arxiv.org/abs/2503.03848),
scored by scripts/evaluate_nexar.py.

Its videos were recorded when the camera felt hard braking or a sudden
acceleration. Half end in a collision or a close call with a car or truck in
front ("positive"), half are normal driving. The challenge's test clips are
about 10 s long and stop 0.5, 1 or 1.5 s before the event; a method gives each
clip a score, and the result is the average precision (AP), averaged over the
three times. Guessing gives the share of positive clips, about 0.5.

The training videos run through the event. training_ends() cuts them where the
challenge cuts its test clips, so what is chosen on them carries over.
"""
from __future__ import annotations

import csv
import os

import cv2
import numpy as np

TIMES_TO_EVENT_S = (0.5, 1.0, 1.5)
CLIP_S = 10.0
HZ = 10.0
STILLS = 6                  # pictures kept of each clip, to measure its lens on


def read_metadata(path):
    """The rows of a metadata.csv, with its times as floats (None if empty)."""
    with open(path, newline='') as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ('time_of_event', 'time_of_alert'):
            if k in r:
                r[k] = float(r[k]) if r[k] not in ('', None, 'nan') else None
    return rows


def training_ends(time_of_event, time_of_alert):
    """Times to the event at which the challenge would cut this video: 0.5 s
    always, the longer ones only if people already saw the danger by then."""
    return [t for t in TIMES_TO_EVENT_S if t <= TIMES_TO_EVENT_S[0] or time_of_event - time_of_alert > t]


def pretend_events(durations, positives, seed=0):
    """(time of event, time of alert) for normal videos, as the challenge made
    them: the event near the middle, the alert as far ahead of it as in a
    randomly drawn positive. positives = [(event, alert, duration)]."""
    rng = np.random.default_rng(seed)
    spread = np.std([e - d / 2 for e, _, d in positives])
    ahead = np.array([e - a for e, a, _ in positives])
    out = []
    for d in durations:
        e = float(np.clip(d / 2 + rng.normal(0, spread), min(CLIP_S, d / 2), d))
        out.append((e, e - float(rng.choice(ahead))))
    return out


def frame_numbers(n_frames, fps, end_s=None, seconds=CLIP_S, hz=HZ):
    """The frames to analyse: every stride-th one, counted back from the last
    frame (or the one at end_s) so that the end itself is always included."""
    last = n_frames - 1 if end_s is None else min(n_frames - 1, round(end_s * fps))
    stride = max(1, round(fps / hz))
    first = max(0, last - round(seconds * fps))
    return list(range(last, first - 1, -stride))[::-1], stride / fps


def read_frames(path, numbers):
    """Yields the given frames of a video (RGB), in order."""
    cap = cv2.VideoCapture(path)
    wanted, i = iter(numbers), 0
    want = next(wanted, None)
    try:
        while want is not None:
            ok = cap.grab()
            if not ok:
                raise ValueError(f'{path}: ends before frame {want}')
            if i == want:
                ok, bgr = cap.retrieve()
                if not ok:
                    raise ValueError(f'{path}: frame {want} unreadable')
                yield cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                want = next(wanted, None)
            i += 1
    finally:
        cap.release()


def average_precision(positive, score):
    """Area under the precision-recall curve as a step function (scikit-learn's
    average_precision_score, which the challenge uses). Clips with equal scores
    enter together, so many clips at zero gain nothing from their order."""
    positive, score = np.asarray(positive, bool), np.asarray(score, float)
    if not positive.any():
        raise ValueError('no positive clips')
    order = np.argsort(-score, kind='stable')
    hits = np.cumsum(positive[order])
    last = np.append(np.flatnonzero(np.diff(score[order])), len(score) - 1)
    recall = hits[last] / positive.sum()
    return float(np.sum(np.diff(recall, prepend=0.0) * hits[last] / (last + 1)))


def mean_average_precision(positive, score, time_to_event):
    """The challenge's score: {time to event: AP} and their mean."""
    positive, score, t = np.asarray(positive), np.asarray(score), np.asarray(time_to_event)
    ap = {float(k): average_precision(positive[t == k], score[t == k]) for k in np.unique(t)}
    return ap, float(np.mean(list(ap.values())))


def urgency(frames, last=10):
    """The warning as a score for a clip: the highest 1/TTC (1/s) of the object it
    is about in the last `last` frames; 0 if nothing in the lane is closing."""
    ttcs = [fcw['ttc_s'] for _, fcw in frames[-last:] if fcw['ttc_s'] is not None]
    return 1.0 / max(min(ttcs), 1e-2) if ttcs else 0.0


def confidence_interval(positive, score, time_to_event, video, rounds=1000, seed=0):
    """95% interval of the mean AP, drawing whole videos: the challenge cuts up
    to three clips from one."""
    rng = np.random.default_rng(seed)
    positive, score, t = np.asarray(positive, bool), np.asarray(score, float), np.asarray(time_to_event)
    rows = {}
    for i, v in enumerate(video):
        rows.setdefault(v, []).append(i)
    rows = [np.array(r) for r in rows.values()]
    kind = np.array([positive[r[0]] for r in rows])
    groups = [np.flatnonzero(kind), np.flatnonzero(~kind)]          # as many of each as there are
    means = []
    for _ in range(rounds):
        pick = np.concatenate([rows[j] for g in groups for j in rng.choice(g, len(g))])
        means.append(mean_average_precision(positive[pick], score[pick], t[pick])[1])
    return tuple(float(q) for q in np.percentile(means, [2.5, 97.5]))


def shown(frames, last, level='warning'):
    """Whether the demo's warning was on at any point in the last `last` frames."""
    return any(fcw['level'] == level for _, fcw in frames[-last:])


def stills_folder(path):
    """Where the pictures of a saved clip are: <root>/stills/<split>/<id>/ for
    <root>/perception/<split>/<id>.npz."""
    head, name = os.path.split(path)
    head, split = os.path.split(head)
    return os.path.join(os.path.dirname(head), 'stills', split, os.path.splitext(name)[0])


def still_frames(n, stills=STILLS):
    """Which of a clip's n analysed frames are kept as pictures."""
    return np.linspace(0, n - 1, stills).round().astype(int)


def clip_bend(path):
    """The bend of a saved clip's lens, from its stills, as the demo measures it."""
    from evaluation.kitti_fcw import saved_detections
    from inference.pipeline import measure_bend
    with np.load(path) as z:
        detections = saved_detections(z)
    at = still_frames(len(detections))
    pictures = [cv2.imread(os.path.join(stills_folder(path), f'{i}.jpg')) for i in range(len(at))]
    if any(p is None for p in pictures):
        raise FileNotFoundError(f'stills of {path}')
    return measure_bend([cv2.cvtColor(p, cv2.COLOR_BGR2RGB) for p in pictures], [detections[f] for f in at])


def clip_measurements(path, times_to_event=None):
    """A saved clip through the pipeline as the demo runs it. At each time the clip
    may end: the crash-risk measurements (inference/crash_risk.py) and the warning
    as it is. times_to_event = [the clip's own] for a test clip; None for a
    training video, which is cut where the challenge would cut it."""
    from evaluation.kitti_fcw import replay
    from inference.crash_risk import RiskFeatures
    with np.load(path) as z:
        dt, (event, alert), seg = float(z['dt']), z['event'], z['seg']
    bend = clip_bend(path)
    frames, _ = replay(path, None, frame_dt=dt, bend=bend)
    ends = {len(frames) - 1 - round((t - TIMES_TO_EVENT_S[0]) / dt): t for t in training_ends(event, alert)} \
        if times_to_event is None else {len(frames) - 1: times_to_event[0]}
    risk, out = RiskFeatures(), []
    risk.reset(dt)
    for i, (tracked, fcw) in enumerate(frames):
        risk.update(tracked, fcw, seg[i])
        if i in ends:
            cut = frames[:i + 1]
            levels = ['clear'] + [w['level'] for _, w in cut]
            out.append({'time_to_event': ends[i], 'seconds': len(cut) * dt, 'bend': bend,
                        'measured': risk.values(),
                        'urgency': urgency(cut, round(1 / dt)), 'warned': shown(cut, round(3 / dt)),
                        'episodes': sum(b == 'warning' and a != 'warning' for a, b in zip(levels, levels[1:]))})
    return sorted(out, key=lambda r: r['time_to_event'])
