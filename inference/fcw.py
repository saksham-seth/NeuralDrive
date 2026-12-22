"""
Forward-collision warning.

The warning is about one object: the tracked object in the ego lane with the
shortest time to collision (TTC), or the nearest one in the lane if none is
close enough in time for a caution.

TTC is measured twice, and the warning needs both to agree:
  - range rate: range / closing speed, from the track's range Kalman filter
    (ground-plane range from the box bottom);
  - box expansion: h / (dh/dt), from the image Kalman filter. Box height goes
    as 1/range, so this is the same TTC, measured without the horizon, camera
    height or FOV (the cue classic single-camera FCW is built on).
The TTC used is the larger of the two, and only when the box is expanding at
EXPANSION_SIGMAS or more. The ground-plane range of a small box near the
horizon swings by metres from frame to frame; on the three sample drives the
range rate alone raised a warning in 25-45% of frames, mostly on cars 20-60 m
ahead whose boxes were not growing.

Neither TTC needs the focal length (range and closing speed scale together),
so the warning works on a video of unknown FOV, where the distances do not.

In the ego lane: the object's centre within IN_PATH_HALF_WIDTH_M of the
camera's axis. A box cut by the side of the image has a wrong centre (the
part in view is nearer the middle), so it is never in the lane unless it
covers the image centre: a parked car being passed slid "into" the lane that
way as the image edge cut it.

Only crossing: a car on a side street is in the lane for a moment. No warning if,
by the time of the collision, its sideways speed will have carried it past us:
its centre further than CLEAR_OF_US_M to the side, by LEAVING_SIGMAS or more.

Levels: 'warning' at TTC <= 2.5 s, 'caution' at TTC <= 4 s, else 'clear'.
These thresholds are a design choice; nothing here is fitted. TTC is measured
against KITTI tracking ground truth in scripts/evaluate_kitti_ttc.py. A raised level is held for HOLD_S of video time so it does
not flicker on and off.
"""

import math

from models.geometry import MAX_RANGE_M, cut_by_side  # noqa: F401 (re-exported)

IN_PATH_HALF_WIDTH_M = 1.8   # half of a 3.6 m lane: the object's centre is in the ego lane
EXPANSION_SIGMAS = 2.0       # the box must be growing by this many sigma for a scale TTC
CLEAR_OF_US_M = 3.2          # half our width (0.9 m) and half the length of a crossing car (2.3 m)
LEAVING_SIGMAS = 2.0         # how sure it must be that a crossing object will be gone in time
MIN_CLOSING_MPS = 0.5        # range-rate TTC only when closing faster than this (and its sigma)
WARNING_TTC_S = 2.5
CAUTION_TTC_S = 4.0
HOLD_S = 1.0
LEVELS = ('clear', 'caution', 'warning')


def in_path(det):
    """True if the object sits in the ego lane and has a valid ground-plane range."""
    if det.get('box') is not None and cut_by_side(det['box']):
        return False
    return (bool(det.get('range_valid', False))
            and abs(det.get('world_x', math.inf)) < IN_PATH_HALF_WIDTH_M
            and det.get('world_z', math.inf) < MAX_RANGE_M)


def only_crosses(det, ttc_s):
    """True if the object will clearly have passed us sideways in ttc_s seconds, at
    its present sideways speed (tracker keys lateral_velocity, lateral_cov)."""
    cov = det.get('lateral_cov')
    if cov is None:
        return False
    x = det['world_x'] + ttc_s * det['lateral_velocity']
    sigma = math.sqrt(max(0.0, cov[0] + 2 * ttc_s * cov[1] + ttc_s ** 2 * cov[2]))
    return abs(x) - CLEAR_OF_US_M > LEAVING_SIGMAS * sigma


def range_ttc(det):
    """TTC from the range filter (tracker keys world_z, velocity, velocity_sigma):
    range / closing speed, or None unless closing faster than MIN_CLOSING_MPS
    and than its 1-sigma uncertainty."""
    closing, sv = -det.get('velocity', 0.0), det.get('velocity_sigma')
    if sv is None or closing <= max(MIN_CLOSING_MPS, sv):
        return None
    return det['world_z'] / closing


def annotate_ttc(tracked):
    """Adds ttc_s (range rate) and ttc_scale_s (box expansion) to the tracker's output."""
    for det in tracked:
        det['ttc_s'] = range_ttc(det)
        det['ttc_scale_s'] = scale_ttc(det)
    return tracked


def scale_ttc(det):
    """TTC from the box expansion rate (tracker keys expansion_rate/_sigma,
    1/s), or None unless the box is clearly growing."""
    rate, sigma = det.get('expansion_rate'), det.get('expansion_sigma')
    if rate is None or sigma is None or rate <= 0 or rate <= EXPANSION_SIGMAS * sigma:
        return None
    return 1.0 / rate


def agreed_ttc(det):
    """The TTC both cues support: the larger of the range-rate and the
    box-expansion TTC; None unless both see the object closing."""
    a, b = det.get('ttc_s'), det.get('ttc_scale_s')
    return max(a, b) if a is not None and b is not None else None


def level_for_ttc(ttc_s):
    if ttc_s is None:
        return 'clear'
    if ttc_s <= WARNING_TTC_S:
        return 'warning'
    if ttc_s <= CAUTION_TTC_S:
        return 'caution'
    return 'clear'


def collision_ttc(det, ttc_fn=agreed_ttc):
    """ttc_fn(det), or None if the object only crosses and will be gone by then."""
    ttc = ttc_fn(det)
    return None if ttc is None or only_crosses(det, ttc) else ttc


def threat(detections, ttc_fn=agreed_ttc):
    """The in-path object the warning is about: the shortest TTC (ttc_fn, the
    agreed one by default) if one is short enough for a caution and the object
    does not only cross, else the nearest; None if nothing is in the ego lane."""
    ahead = [d for d in detections if in_path(d)]
    if not ahead:
        return None
    soon = [(ttc, i) for i, d in enumerate(ahead)
            if (ttc := collision_ttc(d, ttc_fn)) is not None and ttc <= CAUTION_TTC_S]
    if soon:
        return ahead[min(soon)[1]]
    return min(ahead, key=lambda d: d['world_z'])


class ForwardCollisionWarning:
    """Per-video warning state. Call reset() per video, update() per frame."""

    def __init__(self, hold_s=HOLD_S, ttc_fn=agreed_ttc):
        """ttc_fn(det) -> TTC or None: the rule the warning uses. Other rules
        (one cue alone) are for ablations (scripts/evaluate_kitti_ttc.py)."""
        self.hold_s = hold_s
        self.ttc_fn = ttc_fn
        self.reset()

    def reset(self):
        self._level, self._until = 'clear', -math.inf

    def update(self, detections, t_s):
        """detections: tracked objects (with box, world_x/z, range_valid, ttc_s,
        ttc_scale_s); t_s: video time of this frame. Returns the frame's
        warning dict; its ttc_s is the agreed TTC (ttc_range_s and ttc_scale_s
        are the two cues)."""
        obj = threat(detections, self.ttc_fn)
        ttc = collision_ttc(obj, self.ttc_fn) if obj else None
        raw = level_for_ttc(ttc)
        rank = LEVELS.index
        if rank(raw) > rank(self._level):                 # escalate at once
            self._level, self._until = raw, t_s + self.hold_s
        elif raw == self._level and raw != 'clear':       # still there: keep holding
            self._until = t_s + self.hold_s
        elif rank(raw) < rank(self._level) and t_s >= self._until:
            self._level = raw
            self._until = t_s + self.hold_s if raw != 'clear' else -math.inf
        out = {'level': self._level, 'raw_level': raw, 'track_id': None, 'class_name': None,
               'range_m': None, 'range_interval_m': None, 'range_is_bound': False, 'ttc_s': None,
               'ttc_range_s': None, 'ttc_scale_s': None}
        if obj is not None:
            out.update(track_id=obj.get('track_id'), class_name=obj.get('class_name'),
                       range_m=obj['world_z'], range_interval_m=obj.get('range_interval_m'),
                       range_is_bound=bool(obj.get('range_is_bound')),
                       ttc_s=ttc, ttc_range_s=obj.get('ttc_s'), ttc_scale_s=obj.get('ttc_scale_s'))
        return out


def warning_episodes(results, dt):
    """The stretches of a processed video (per-frame engine results, dt seconds
    apart) with the warning on: [{start_s, end_s, min_ttc_s}]. min_ttc_s is None
    if no frame in the stretch had a TTC."""
    episodes, start = [], None
    for i in range(len(results) + 1):
        on = i < len(results) and results[i]['fcw']['level'] == 'warning'
        if on and start is None:
            start = i
        elif not on and start is not None:
            ttcs = [r['fcw']['ttc_s'] for r in results[start:i] if r['fcw'].get('ttc_s') is not None]
            episodes.append({'start_s': start * dt, 'end_s': i * dt, 'min_ttc_s': min(ttcs, default=None)})
            start = None
    return episodes
