"""
What the demo page (demo/web) plays: one mp4 and one JSON per clip.

The page draws the boxes, the lane and the 3D road itself, so the video holds
only pictures: the scene on top and a strip with the three map layers under it.
One file, so the layers can never drift apart from the scene.

    +-----------------------------------+
    |        scene, 1536 x 768          |
    +-----------+-----------+-----------+
    |  classes  |   depth   | uncertain |   each 512 x 256, the model frame
    +-----------+-----------+-----------+

The JSON holds what the pipeline measured at each processed frame. All
coordinates are in the 512 x 256 model frame, all lengths in metres.
"""
import base64
import math

import cv2
import numpy as np

from inference.fcw import IN_PATH_HALF_WIDTH_M, WARNING_TTC_S, CAUTION_TTC_S, agreed_ttc, in_path
from inference.video import encode, source_frames, video_fps
from models.geometry import EGO_ZONE_LABEL, MODEL_H, MODEL_W, compute_crop
from models.lens import Lens

SCENE_W, SCENE_H = 1536, 768

# The 19 Cityscapes classes in groups a viewer can tell apart; the page's legend
# (demo/web/scene.js) has the same colours
CLASS_GROUPS = {
    'road':       ((62, 124, 177), (0,)),
    'sidewalk':   ((233, 163, 59), (1, 9)),
    'building':   ((142, 133, 126), (2, 3, 4)),
    'vegetation': ((86, 153, 82), (8,)),
    'sky':        ((186, 215, 233), (10,)),
    'sign, pole': ((245, 225, 100), (5, 6, 7)),
    'vehicle':    ((214, 73, 73), (13, 14, 15, 16, 17, 18)),
    'person':     ((255, 255, 255), (11, 12)),
}
_CLASS_RGB = np.zeros((256, 3), np.uint8)
for _rgb, _ids in CLASS_GROUPS.values():
    _CLASS_RGB[list(_ids)] = _rgb
_CLASS_RGB[EGO_ZONE_LABEL] = CLASS_GROUPS['road'][0]    # the page cuts our own car out; this keeps the cut's edge clean


def _ramp(*stops):
    """256 colours running evenly through the given ones."""
    x = np.linspace(0, len(stops) - 1, 256)
    return np.stack([np.interp(x, range(len(stops)), c) for c in zip(*stops)], axis=1).astype(np.uint8)


# One hue each, dark to light
_DEPTH_RGB = _ramp((9, 24, 38), (24, 68, 105), (61, 126, 173), (143, 191, 222), (236, 246, 252))
_UNSURE_RGB = _ramp((42, 46, 45), (255, 199, 44))

# Distances at which the road's edges are measured, and how much a new frame moves them
ROAD_Z = (5, 7, 9, 12, 15, 20, 25, 30, 40, 50)
ROAD_ALPHA = 0.15
BESIDE = 0.03             # the strip next to the road, as a share of the width: if it is a vehicle, the edge is behind it
OUTLINE_POINTS = 65       # of our own hood, evenly across the picture


def _scene(rgb, w, h):
    """The part of a source frame that the networks see, at the given size."""
    crop = compute_crop(*rgb.shape[:2], MODEL_H, MODEL_W)
    return cv2.resize(rgb[crop.y0:crop.y0 + crop.crop_h, crop.x0:crop.x0 + crop.crop_w], (w, h),
                      interpolation=cv2.INTER_AREA)


def atlas_frame(rgb, state):
    """One video frame: the scene over its three maps."""
    level = lambda x: (np.clip(x, 0.0, 1.0) * 255).astype(np.uint8)
    maps = np.hstack([_CLASS_RGB[state['seg'].astype(np.uint8)], _DEPTH_RGB[level(state['depth'])],
                      _UNSURE_RGB[level(state['uncertainty'])]])
    return np.vstack([_scene(rgb, SCENE_W, SCENE_H), maps])


def write_clip_video(video_path, results, stride, path):
    encode((atlas_frame(rgb, state) for rgb, state in source_frames(video_path, results, stride)),
           video_fps(video_path), path, crf=27, keyint=12)


def preview_jpeg(rgb):
    """A source frame as a small data URL, shown while its clip is still being analysed."""
    scene = cv2.cvtColor(_scene(rgb, SCENE_W // 2, SCENE_H // 2), cv2.COLOR_RGB2BGR)
    _, buf = cv2.imencode('.jpg', scene, [cv2.IMWRITE_JPEG_QUALITY, 78])
    return 'data:image/jpeg;base64,' + base64.b64encode(buf).decode()


def _road_edges(seg, camera, rows_min=30):
    """
    {distance: (left, right)} of the road, in metres from the camera's axis:
    the 5th and 95th percentile of the road pixels on the row that far away.
    An edge outside the picture, or hidden by a vehicle, is None.
    """
    edges, (h, w) = {}, seg.shape
    lens = Lens(camera['cx'], camera['cy'], w / 2, camera['bend'])
    first, last = (math.floor(lens.flatten(u, camera['cy'])[0]) for u in (0, w))
    columns = np.arange(first, last)
    for z in ROAD_Z:
        # The points of the road that far away lie on a line, which slopes if the horizon is
        # tilted and is a curve in the picture of a lens that bends it
        rows = camera['horizon_v'] + camera['f'] * camera['height_m'] / z + camera['tilt'] * (columns - camera['cx'])
        u, v = (np.round(p).astype(int) for p in lens.distort(columns, rows))
        seen = (u >= 0) & (u < w) & (v >= 0) & (v < h)
        road = np.flatnonzero(seen)[seg[v[seen], u[seen]] == 0]
        if len(road) < rows_min:
            continue
        lo, hi = np.percentile(columns[road], (5, 95))
        to_x = lambda c: (c - camera['cx']) * z / camera['f']
        row, beyond = seg[v[seen], u[seen]], round(BESIDE * w)
        ends = np.flatnonzero(row == 0)[[0, -1]]
        hidden = [np.isin(side, CLASS_GROUPS['vehicle'][1]).mean() > 0.5 if len(side) else False
                  for side in (row[max(0, ends[0] - beyond):ends[0]], row[ends[1] + 1:ends[1] + 1 + beyond])]
        edges[z] = (to_x(lo) if u[road[0]] > 0.01 * w and not hidden[0] else None,
                    to_x(hi) if u[road[-1]] < 0.99 * w and not hidden[1] else None)
    return edges


def _num(x, digits=2):
    return None if x is None or not math.isfinite(x) else round(float(x), digits)


class ClipPacker:
    """Engine results -> the frames of the page's JSON, in order (the road's
    edges are smoothed over time)."""

    def __init__(self):
        self.edges, self.started = {}, False

    def _road(self, result):
        """[[z, left, right], ...]. An edge that is out of view near the car
        takes the value of the nearest distance where it was seen."""
        for z, sides in _road_edges(result['seg'], result['camera']).items():
            old = self.edges.get(z, (None, None))
            self.edges[z] = tuple(o if n is None else n if o is None else (1 - ROAD_ALPHA) * o + ROAD_ALPHA * n
                                  for o, n in zip(old, sides))
        out, last = [], [None, None]
        for z in sorted(self.edges, reverse=True):
            last = [l if e is None else e for l, e in zip(last, self.edges[z])]
            if None not in last:
                out.append([z, _num(last[0]), _num(last[1])])
        return out[::-1]

    def pack(self, result):
        cam, fcw = result['camera'], result['fcw']
        objects = []
        for d in result['detections']:
            o = {'id': d['track_id'], 'cls': d['class_name'],
                 'box': [_num(v, 1) for v in d.get('box_exact', d['box'])]}
            if d.get('range_valid'):
                o.update(x=_num(d['world_x']), z=_num(d['world_z']), bound=bool(d.get('range_is_bound')))
                if d.get('range_interval_m'):
                    o['between'] = [_num(v, 1) for v in d['range_interval_m']]
                if d.get('velocity_sigma') is not None:
                    o['vz'] = _num(d['velocity'])
                o['ttc'] = _num(agreed_ttc(d))
                o['ahead'] = in_path(d)
            objects.append(o)
        lead = None if fcw['track_id'] is None else {
            'id': fcw['track_id'], 'cls': fcw['class_name'], 'z': _num(fcw['range_m']), 'ttc': _num(fcw['ttc_s'])}
        frame = {'level': fcw['level'], 'lead': lead, 'objects': objects, 'road': self._road(result),
                 'hood': _num(result['ego_row'], 1),
                 'cam': {'f': _num(cam['f']), 'cx': _num(cam['cx']), 'horizon': _num(cam['horizon_v']),
                         'height': _num(cam['height_m'], 3), 'tilt': _num(cam['tilt'], 4),
                         'cy': _num(cam['cy']), 'bend': _num(cam['bend']), 'known': int(cam['height_known'])}}
        if not self.started and result.get('outline') is not None:       # the hood does not move: once is enough
            at = np.linspace(0, MODEL_W - 1, OUTLINE_POINTS).round().astype(int)
            frame['outline'] = [_num(v, 1) for v in result['outline'][at]]
        self.started = True
        return frame


def clip_info(fps, stride, hfov_deg, hfov_known, source_size):
    """The part of the JSON that is the same for every frame."""
    return {'fps': fps, 'stride': stride, 'hfov': hfov_deg, 'hfov_known': hfov_known, 'source': list(source_size),
            'lane_half_width': IN_PATH_HALF_WIDTH_M, 'warning_ttc': WARNING_TTC_S, 'caution_ttc': CAUTION_TTC_S}
