"""
Forward-collision warning (Phase 3): replaces the old hand-tuned risk score.

The warning is about one object: the tracked object in the ego lane with the
shortest time to collision (TTC), or the nearest one in the lane if none is
closing.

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

Levels: 'warning' at TTC <= 2.5 s, 'caution' at TTC <= 4 s, else 'clear'.
These thresholds are a design choice; nothing here is fitted, and TTC itself
has no ground truth yet (it needs ground-truth closing speeds, e.g. KITTI
tracking labels). A raised level is held for HOLD_S of video time so it does
not flicker on and off.
"""

import math

from models.geometry import MAX_RANGE_M, MODEL_W

IN_PATH_HALF_WIDTH_M = 1.8   # half of a 3.6 m lane: the object's centre is in the ego lane
SIDE_MARGIN = 0.02           # a box within 2% of the image width of a side is cut by it
EXPANSION_SIGMAS = 2.0       # the box must be growing by this many sigma for a scale TTC
WARNING_TTC_S = 2.5
CAUTION_TTC_S = 4.0
HOLD_S = 1.0
LEVELS = ('clear', 'caution', 'warning')


def cut_by_side(box, width=MODEL_W):
    """True if the box touches the left or right image side without covering
    the image centre: its centre, hence its lateral position, is wrong."""
    x1, _, x2, _ = box
    m = SIDE_MARGIN * width
    return (x1 <= m or x2 >= width - m) and not (x1 <= width / 2 <= x2)


def in_path(det):
    """True if the object sits in the ego lane and has a valid ground-plane range."""
    if det.get('box') is not None and cut_by_side(det['box']):
        return False
    return (bool(det.get('range_valid', False))
            and abs(det.get('world_x', math.inf)) < IN_PATH_HALF_WIDTH_M
            and det.get('world_z', math.inf) < MAX_RANGE_M)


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


def threat(detections):
    """The in-path object the warning is about: the shortest agreed TTC among
    those closing, else the nearest; None if nothing is in the ego lane."""
    ahead = [d for d in detections if in_path(d)]
    if not ahead:
        return None
    closing = [d for d in ahead if agreed_ttc(d) is not None]
    if closing:
        return min(closing, key=agreed_ttc)
    return min(ahead, key=lambda d: d['world_z'])


class ForwardCollisionWarning:
    """Per-video warning state. Call reset() per video, update() per frame."""

    def __init__(self, hold_s=HOLD_S):
        self.hold_s = hold_s
        self.reset()

    def reset(self):
        self._level, self._until = 'clear', -math.inf

    def update(self, detections, t_s):
        """detections: tracked objects (with box, world_x/z, range_valid, ttc_s,
        ttc_scale_s); t_s: video time of this frame. Returns the frame's
        warning dict; its ttc_s is the agreed TTC (ttc_range_s and ttc_scale_s
        are the two cues)."""
        obj = threat(detections)
        ttc = agreed_ttc(obj) if obj else None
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
               'range_m': None, 'range_interval_m': None, 'ttc_s': None,
               'ttc_range_s': None, 'ttc_scale_s': None}
        if obj is not None:
            out.update(track_id=obj.get('track_id'), class_name=obj.get('class_name'),
                       range_m=obj['world_z'], range_interval_m=obj.get('range_interval_m'),
                       ttc_s=ttc, ttc_range_s=obj.get('ttc_s'), ttc_scale_s=obj.get('ttc_scale_s'))
        return out
