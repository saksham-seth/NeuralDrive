"""
Calibrated range intervals at run time (Phase 3).

The constants in models/range_intervals.json come from
scripts/calibrate_range_intervals.py (split conformal; vehicles on KITTI +
Cityscapes 3D, pedestrians on KITTI). The interval is

    [Z exp(-w), Z exp(+w)],  w = q sqrt(1 + (Z / z0)^2)

(evaluation/conformal.interval). It is only valid when the focal length is
right: the engine returns intervals only when the video's FOV is given.
Two-wheelers have no calibration yet, so they get none.
"""

import json
import math
import os
from functools import lru_cache

from models.detector import CLASS_GROUP

MODEL_PATH = os.path.join(os.path.dirname(__file__), 'range_intervals.json')
DISPLAY_LEVEL = '0.9'
INTERVAL_GROUP = {'vehicle': 'vehicle', 'person': 'pedestrian'}


@lru_cache(maxsize=None)
def load(path=MODEL_PATH):
    with open(path) as fh:
        return json.load(fh)['groups']


def range_interval(z_m, class_name, level=DISPLAY_LEVEL, path=MODEL_PATH):
    """(lo, hi) in metres for an estimated range, or None if the class has no
    calibrated interval."""
    group = INTERVAL_GROUP.get(CLASS_GROUP.get(class_name))
    groups = load(path)
    if group not in groups or z_m is None or not math.isfinite(z_m) or z_m <= 0:
        return None
    m = groups[group]
    w = m['q'][level] * math.sqrt(1.0 + (z_m / m['z0_m']) ** 2)
    return (z_m * math.exp(-w), z_m * math.exp(w))
