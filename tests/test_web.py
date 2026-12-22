"""What the demo page is given (visualization/web.py) and its file handling (demo/files.py)."""
import json
import os

import numpy as np
import pytest

from demo.files import forget_old, uploaded_path
from models.lens import Lens
from visualization.web import CLASS_GROUPS, ROAD_Z, SCENE_H, SCENE_W, ClipPacker, atlas_frame

CAM = {'f': 256.0, 'cx': 256.0, 'cy': 128.0, 'bend': 0.0, 'horizon_v': 100.0, 'height_m': 1.4, 'tilt': 0.0, 'height_known': True}


def _result(level='clear', road=(100, 400), detections=()):
    seg = np.full((256, 512), 10)                       # sky
    seg[101:, road[0]:road[1]] = 0
    return {'seg': seg, 'camera': dict(CAM), 'ego_row': None, 'detections': list(detections),
            'depth': np.zeros((256, 512), np.float32), 'uncertainty': np.ones((256, 512), np.float32),
            'fcw': {'level': level, 'track_id': 7 if detections else None, 'class_name': 'car', 'range_m': 12.34567,
                    'ttc_s': None}}


def _car(**kw):
    return {'track_id': 7, 'class_name': 'car', 'box': [240, 100, 270, 130], 'box_exact': [240.26, 100.0, 270.0, 130.04],
            'world_x': 0.1, 'world_z': 12.34567, 'range_valid': True, 'range_is_bound': False,
            'range_interval_m': None, 'velocity': -3.0, 'velocity_sigma': 0.5, 'ttc_s': 4.1, 'ttc_scale_s': 5.2} | kw


def test_every_class_has_one_group():
    ids = [i for _, members in CLASS_GROUPS.values() for i in members]
    assert sorted(ids) == list(range(19))


def test_atlas_puts_the_maps_under_the_scene():
    rgb = np.full((720, 1280, 3), 90, np.uint8)
    out = atlas_frame(rgb, _result())
    assert out.shape == (SCENE_H + 256, SCENE_W, 3) and out.dtype == np.uint8
    assert (out[:SCENE_H] == 90).all()
    assert tuple(out[SCENE_H + 200, 250]) == CLASS_GROUPS['road'][0]
    assert tuple(out[SCENE_H + 10, 250]) == CLASS_GROUPS['sky'][0]


def test_packed_frame_is_json_and_agrees_with_the_result():
    packed = json.loads(json.dumps(ClipPacker().pack(_result('caution', detections=[_car()]))))
    o = packed['objects'][0]
    assert packed['level'] == 'caution' and packed['lead']['id'] == 7
    assert o['box'] == [240.3, 100.0, 270.0, 130.0] and o['z'] == 12.35 and o['ahead']
    assert o['ttc'] == 5.2                               # the later of the two cues, as in the warning


def test_the_hoods_outline_comes_with_the_first_frame_only():
    packer, result = ClipPacker(), _result() | {'outline': np.linspace(150, 200, 512)}
    first, second = packer.pack(result), packer.pack(result)
    assert first['outline'][0] == 150 and first['outline'][-1] == 200 and 'outline' not in second
    assert 'outline' not in ClipPacker().pack(_result())


def test_object_without_a_distance_has_none():
    o = ClipPacker().pack(_result(detections=[_car(range_valid=False)]))['objects'][0]
    assert 'z' not in o and 'ttc' not in o


def test_road_edges_are_in_metres():
    road = {z: (l, r) for z, l, r in ClipPacker().pack(_result(road=(156, 356)))['road']}
    # 100 px either side of the axis is 100 z / f metres; the edges are the 5th and 95th percentile
    assert road[20][0] == pytest.approx(-0.9 * 100 * 20 / 256, abs=0.1)
    assert road[20][1] == pytest.approx(0.9 * 100 * 20 / 256, abs=0.1)


def test_road_edges_are_the_same_through_a_lens_that_bends_the_picture():
    straight = _result()
    lens = Lens(256.0, 128.0, 256.0, -0.3)
    v, u = np.mgrid[0:256, 0:512].astype(float)
    x, y = lens.flatten(u, v)                             # what the bent picture shows at each pixel
    seg = np.where((x >= 100) & (x <= 400) & (y >= 101), 0, 8)
    bent = {**straight, 'seg': seg, 'camera': {**CAM, 'bend': -0.3}}
    for a, b in zip(ClipPacker().pack(straight)['road'], ClipPacker().pack(bent)['road']):
        assert a[0] == b[0] and a[1:] == pytest.approx(b[1:], abs=0.02 * a[0])


def test_a_car_beside_us_does_not_move_the_edge_of_the_road():
    packer, before = ClipPacker(), None
    for _ in range(30):
        before = packer.pack(_result())['road']
    beside = _result()
    beside['seg'][90:, 300:460] = 13
    for _ in range(30):
        after = packer.pack(beside)['road']
    assert [r[2] for r in after] == [r[2] for r in before]


def test_road_edge_out_of_view_is_taken_from_further_out():
    result = _result(road=(0, 512))
    result['seg'][101:140, :150] = 10                    # the left edge shows only far away
    result['seg'][101:140, 400:] = 10
    road = ClipPacker().pack(result)['road']
    assert [r[0] for r in road] == [z for z in ROAD_Z if z in {r[0] for r in road}]
    near, seen = road[0], next(r for r in road if 1.4 * 256 / r[0] < 39)
    assert near[1:] == seen[1:]


def test_upload_has_to_be_in_the_upload_folder(tmp_path):
    folder, secret = tmp_path / 'uploads', tmp_path / 'secret.mp4'
    folder.mkdir()
    clip = folder / 'clip.mp4'
    clip.write_bytes(b'x')
    secret.write_bytes(b'x')
    (folder / 'link.mp4').symlink_to(secret)
    assert uploaded_path({'path': str(clip)}, str(folder)) == os.path.realpath(clip)
    for bad in (str(secret), str(folder / '..' / 'secret.mp4'), str(folder / 'link.mp4'), str(folder), '', None):
        assert uploaded_path({'path': bad}, str(folder)) is None
    assert uploaded_path(None, str(folder)) is None


def test_only_old_results_are_deleted(tmp_path):
    for name, age in (('old', 5000), ('new', 10)):
        (tmp_path / name).write_text('')
        os.utime(tmp_path / name, (1e6 - age, 1e6 - age))
    forget_old(str(tmp_path), 3600, now=1e6)
    assert os.listdir(tmp_path) == ['new']
