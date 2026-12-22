"""
Crash risk: how likely the next second or two ends in a collision or a close
call, from what the tracker measures.

The forward-collision warning (inference/fcw.py) asks one question: is
something in my lane closing fast? Many real crashes are not like that: half a
second before 28% of the events in Nexar's training videos, nothing was in the
lane. A car crosses at a junction, cuts in, or pulls out from the side. So here a
small model weighs the measurements together: gradient-boosted trees, trained on
those 1,500 videos (scripts/train_crash_risk.py).

It sees no pixels, only the tracker's boxes, distances and times to collision over
the last two seconds, and how much of the image the segmentation calls vehicle or
road. One measurement is worth naming. For a vehicle whose box grows at rate g
(1/s) while its centre drifts at u pixels a second, the time to collision is 1/g,
and by then it will have moved past the camera's axis by u/(g*w) of its own widths
w. A vehicle that grows without drifting is on a collision course, whichever lane
it is in, and no calibration is needed to see it.
"""
from __future__ import annotations

import json
import math
import os
from collections import deque

import numpy as np

from inference.fcw import in_path
from models.geometry import MODEL_H, MODEL_W

VEHICLES = frozenset(('car', 'truck', 'bus', 'train', 'motorcycle'))
VEHICLE_LABELS = (13, 14, 15, 16, 17)       # Cityscapes: car, truck, bus, train, motorcycle
ROAD_LABEL = 0
HISTORY_S = 2.0
FIT_S = 1.0                                 # growth and drift are fitted over this long
MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'models', 'crash_risk.json')
_VEHICLE = np.isin(np.arange(256), VEHICLE_LABELS)


def _inverse(ttcs):
    """Highest 1/TTC of those given, 0 if there are none."""
    return max((1.0 / max(t, 0.05) for t in ttcs if t is not None), default=0.0)


def _slope(t, y):
    t = t - t.mean()
    return float((t * (y - y.mean())).sum() / max((t * t).sum(), 1e-9))


def _motion(times, boxes):
    """Size, growth and sideways drift of one vehicle over the last second."""
    w, h, c = boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1], (boxes[:, 0] + boxes[:, 2]) / 2
    log_h = np.log(np.maximum(h, 2.0))
    growth = _slope(times, log_h)
    left_over = log_h - log_h.mean() - growth * (times - times.mean())
    sigma = max(float(left_over.std()), 1.0 / max(h[-1], 2.0)) / max(math.sqrt(((times - times.mean()) ** 2).sum()), 0.05)
    return {'height': float(h[-1]), 'width': float(w[-1]), 'centre': float(c[-1]), 'bottom': float(boxes[-1, 3]),
            'growth': growth, 'growth_sigma': sigma, 'width_growth': _slope(times, np.log(np.maximum(w, 2.0))),
            'drift': _slope(times, c), 'cut': bool(boxes[-1, 0] <= 10 or boxes[-1, 2] >= MODEL_W - 10)}


class RiskFeatures:
    """The measurements the model uses. reset() per video, update() per frame,
    then values() gives them for that frame."""

    def __init__(self):
        self.reset()

    def reset(self, frame_dt=0.1):
        self.dt = float(frame_dt)
        self.frames = deque(maxlen=round(HISTORY_S / self.dt) + 2)
        self.count = 0
        self.first_seen = {}

    def update(self, tracked, fcw, seg):
        """tracked, fcw: WarningPipeline.track_frame's output; seg: its label map."""
        vehicle, road = _VEHICLE[seg], seg == ROAD_LABEL
        third = MODEL_W // 3
        for d in tracked:
            self.first_seen.setdefault(d['track_id'], self.count)
        lane = [d for d in tracked if in_path(d)]
        self.frames.append({
            'vehicles': [(d['track_id'], np.array(d['box'], float)) for d in tracked if d['class_name'] in VEHICLES],
            'people': sum(d['class_name'] == 'person' for d in tracked),
            'nearest': 1.0 / max(min(d['world_z'] for d in lane), 2.0) if lane else 0.0,
            'by_range': _inverse(d.get('ttc_s') for d in lane), 'by_growth': _inverse(d.get('ttc_scale_s') for d in lane),
            'agreed': _inverse([fcw['ttc_s']]), 'warned': fcw['level'] == 'warning',
            'middle': float(vehicle[:, third:2 * third].mean()),
            'sides': (float(vehicle[:, :third].mean()), float(vehicle[:, 2 * third:].mean())),
            'road': float(road[int(.47 * MODEL_H):int(.9 * MODEL_H), int(.39 * MODEL_W):int(.61 * MODEL_W)].mean())})
        self.count += 1

    def _ago(self, seconds):
        return self.frames[max(0, len(self.frames) - 1 - round(seconds / self.dt))]

    def _vehicles(self):
        """The vehicles in view now with at least four sightings in the last second, tallest first."""
        frames = list(self.frames)[-(round(FIT_S / self.dt) + 1):]
        seen = {}
        for k, f in enumerate(frames):
            for i, box in f['vehicles']:
                seen.setdefault(i, []).append(((k - len(frames) + 1) * self.dt, box))
        out = []
        for i, s in seen.items():
            if len(s) >= 4 and s[-1][0] >= -0.25:
                m = _motion(np.array([t for t, _ in s]), np.array([b for _, b in s]))
                out.append(dict(m, sightings=len(s), age_s=(self.count - self.first_seen[i]) * self.dt))
        return sorted(out, key=lambda m: -m['height'])

    def values(self):
        now, last = self.frames[-1], list(self.frames)[-round(1 / self.dt):]
        cars = self._vehicles()
        far = [m['drift'] for m in cars if m['height'] < 30]
        turn = float(np.median(far)) if len(far) >= 3 else 0.0       # what a turning camera adds to every drift
        f = {'agreed': max(x['agreed'] for x in last), 'agreed_now': max(x['agreed'] for x in last[-3:]),
             'warned': float(any(x['warned'] for x in self.frames)),
             'by_range': max(x['by_range'] for x in last), 'by_growth': max(x['by_growth'] for x in last)}
        for name, s in (('now', 0), ('1s', 1), ('2s', 2)):
            x = self._ago(s)
            heights = sorted((b[3] - b[1] for _, b in x['vehicles']), reverse=True) + [0.0, 0.0]
            f |= {f'nearest_{name}': x['nearest'], f'tallest_{name}': heights[0], f'second_{name}': heights[1]}
        small = [m['growth'] for m in cars if m['height'] < 40]
        f |= {'turn': abs(turn), 'vehicles': len(cars), 'people': now['people'],
              'flow': float(np.median(small)) if small else 0.0}
        for m in cars:
            m['drift'] -= turn
            m['miss'] = min(abs(m['drift']) / max(m['growth'], 0.05) / max(m['width'], 1.0), 10.0)
        for j in range(2):                                              # the two tallest
            m = cars[j] if j < len(cars) else None
            f |= {f'{k}_{j}': 0.0 for k in ('height', 'width', 'growth', 'width_growth', 'drift', 'inward', 'offset',
                                            'cut', 'miss', 'bottom', 'sightings')}
            if m:
                f |= {f'{k}_{j}': float(m[k]) for k in ('height', 'width', 'growth', 'width_growth', 'cut', 'miss',
                                                        'bottom', 'sightings')}
                f |= {f'drift_{j}': abs(m['drift']), f'offset_{j}': abs(m['centre'] - MODEL_W / 2),
                      f'inward_{j}': m['drift'] * float(np.sign(MODEL_W / 2 - m['centre']))}
        sure = [m for m in cars if m['growth'] > m['growth_sigma']]
        f |= {'height_gain': max((m['height'] * m['growth'] for m in cars), default=0.0),
              'width_gain': max((m['width'] * m['width_growth'] for m in cars), default=0.0),
              'course': max((m['growth'] for m in sure if m['miss'] < 0.5), default=0.0),
              'course_gain': max((m['growth'] * m['height'] for m in sure if m['miss'] < 1.0), default=0.0),
              'area': sum(m['height'] * m['width'] for m in cars) / (MODEL_H * MODEL_W),
              'newcomer': max((m['height'] for m in cars if m['age_s'] < 1.5), default=0.0)}
        for name, s in (('now', 0), ('half', 0.5), ('1s', 1), ('2s', 2)):
            f |= {f'middle_{name}': self._ago(s)['middle'], f'road_{name}': self._ago(s)['road']}
        before = self._ago(1)
        f |= {'middle_gain': now['middle'] - before['middle'], 'side': max(now['sides']),
              'side_gain': max(a - b for a, b in zip(now['sides'], before['sides']))}
        return {k: float(v) for k, v in f.items()}


def score_trees(model, x):
    """Probability from the saved trees (scripts/train_crash_risk.py) for one row
    of measurements in the model's order."""
    total = model['start']
    for tree in model['trees']:
        i = 0
        while tree['feature'][i] >= 0:
            i = tree['left'][i] if x[tree['feature'][i]] <= tree['threshold'][i] else tree['right'][i]
        total += model['rate'] * tree['value'][i]
    return 1.0 / (1.0 + math.exp(-total))


class CrashRisk:
    """Per-video crash risk, 0 to 1, for each frame. The share of the training
    clips that ended in an event was one half, so this ranks moments; it is not
    the chance of a crash in ordinary driving."""

    def __init__(self, path=MODEL_PATH):
        with open(path) as f:
            self.model = json.load(f)
        self.features = RiskFeatures()

    def reset(self, frame_dt=0.1):
        self.features.reset(frame_dt)

    def update(self, tracked, fcw, seg):
        self.features.update(tracked, fcw, seg)
        v = self.features.values()
        return score_trees(self.model, [v[k] for k in self.model['names']])
