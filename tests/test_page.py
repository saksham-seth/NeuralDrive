"""What the page draws from a clip (demo/web/clip.js), run in Node: vehicles must not blink, and stand as they do on the video."""
import json
import math
import shutil
import subprocess
from pathlib import Path

import pytest

CLIP_JS = Path(__file__).parent.parent / 'demo' / 'web' / 'clip.js'
pytestmark = pytest.mark.skipif(shutil.which('node') is None, reason='needs Node')
N = 60                                                    # frames, 10 a second


def settle(tmp_path, tracks, warned=None, leads=None, road=(-5, 5, -5, 5), shape=1.2, cls='car', height=20):
    """tracks = {id: {frame: (x, z)}}; returns per frame {id: thing in 3D} and the ids with a box.
    warned = (id, frames): the vehicle the warning is about; leads = {frame: id} while all is clear;
    road: its edges near and far; shape: width over height of every box."""
    frames = []
    for i in range(N):
        objects = [{'id': k, 'cls': cls, 'box': [100 + i, 100, 100 + i + shape * height, 100 + height], 'x': t[i][0], 'z': t[i][1], 'bound': False}
                   for k, t in tracks.items() if i in t]
        on = warned and i in warned[1]
        lead = {'id': leads[i], 'cls': cls, 'z': tracks[leads[i]][i][1], 'ttc': None} if leads and i in leads else None
        frames.append({'level': 'warning' if on else 'clear', 'lead': {'id': warned[0], 'cls': 'car', 'z': 10, 'ttc': 2} if on else lead,
                       'cam': {'f': 256, 'cx': 256, 'horizon': 100, 'height': 1.4}, 'hood': None, 'objects': objects,
                       'road': [[z, *(road[:2] if z <= 20 else road[2:])] for z in range(8, 40, 4)]})
    (tmp_path / 'clip.mjs').write_text(CLIP_JS.read_text())
    (tmp_path / 'run.mjs').write_text(
        "import { Clip } from './clip.mjs';\nimport fs from 'fs';\nconst c = new Clip(JSON.parse(fs.readFileSync(0)));\n"
        "const half = c.at(3.05);\nconst live = new Clip({ stride: 1, fps: 10, frames: [] });\n"
        "for (const f of JSON.parse(process.argv[2])) live.add(f);\n"
        "const show = f => f.things.map(o => [o.id, o]);\n"
        "console.log(JSON.stringify({ things: c.frames.map(show), live: live.frames.map(show), half: show(half),"
        " sides: c.frames.at(-1).sides, ahead: c.frames.map(f => f.lead?.id ?? null),"
        " boxes: c.frames.map(f => f.objects.filter(o => o.boxed).map(o => o.id)) }));")
    out = subprocess.run(['node', 'run.mjs', json.dumps(frames)], cwd=tmp_path, input=json.dumps({'stride': 1, 'fps': 10, 'frames': frames}),
                         capture_output=True, text=True, check=True).stdout
    out = json.loads(out)
    return out | {k: [dict(f) for f in out[k]] for k in ('things', 'live')} | {'half': dict(out['half'])}


def span(frames, i):
    return [k for k, f in enumerate(frames) if i in f]


def test_a_gap_in_the_detections_is_drawn_through(tmp_path):
    seen = {i: (0.0, 20 + 0.1 * i) for i in range(10, 50) if not 25 <= i < 33}
    out = settle(tmp_path, {1: seen})
    assert span(out['things'], 1) == list(range(10, 50))
    live = span(out['live'], 1)                           # shown once it has been seen a few times, then held
    assert live[0] <= 16 and live[-1] >= 49 and out['live'][24][1]['alpha'] > 0.8
    assert out['things'][29][1]['z'] == pytest.approx(22.9, abs=0.1) and out['half'][1]['z'] == pytest.approx(23.05, abs=0.1)
    assert [i for i, b in enumerate(out['boxes']) if 1 in b] == sorted(seen)          # 0.8 s: too long for a box


def test_a_short_gap_keeps_its_box(tmp_path):
    out = settle(tmp_path, {1: {i: (0.0, 20.0) for i in range(10, 50) if i not in (20, 21, 30)}})
    assert [i for i, b in enumerate(out['boxes']) if 1 in b] == list(range(10, 50))


def test_a_glimpse_is_not_drawn(tmp_path):
    out = settle(tmp_path, {1: {i: (0.0, 20.0) for i in range(20, 23)}})
    assert not span(out['things'], 1) and not any(out['boxes']) and not span(out['live'], 1)


def test_oncoming_traffic_behind_a_barrier_is_left_out_but_parked_cars_stay(tmp_path):
    out = settle(tmp_path, {1: {i: (-11.0, 40 - 2.0 * (i - 20)) for i in range(20, 38)}, 2: {i: (8.0, 20.0) for i in range(5, 55)}})
    assert not span(out['things'], 1) and not span(out['live'], 1)
    assert span(out['things'], 2) == list(range(5, 55))


def test_vehicles_come_and_go_gradually(tmp_path):
    alpha = [f[1]['alpha'] if 1 in f else 0 for f in settle(tmp_path, {1: {i: (0.0, 10.0) for i in range(10, 50)}})['things']]
    assert max(alpha) == 1 and max(abs(a - b) for a, b in zip(alpha, alpha[1:])) < 0.3


def test_the_vehicle_warned_about_is_always_drawn(tmp_path):
    out = settle(tmp_path, {1: {i: (0.0, 10.0) for i in range(20, 24)}}, warned=(1, range(20, 24)))
    assert [out['things'][i][1]['alpha'] for i in range(20, 24)] == [1] * 4
    assert [i for i, b in enumerate(out['boxes']) if 1 in b] == list(range(20, 24))


def turns(out, i, which='things'):
    return [abs(math.degrees(f[i]['turn'])) for f in out[which] if i in f]


def test_cars_seen_from_behind_stand_along_the_road(tmp_path):
    for x in (0.0, -3.5, 3.5):                            # beside us, some of their side is in view as well
        out = settle(tmp_path, {1: {i: (x, 8.0 + 0.3 * i) for i in range(N)}}, shape=1.6)
        assert max(turns(out, 1)) < 5 and max(turns(out, 1, 'live')) < 5


def test_cars_seen_from_the_side_stand_across_it(tmp_path):
    out = settle(tmp_path, {1: {i: (4.0, 25.0) for i in range(N)}}, shape=2.9)
    assert min(turns(out, 1)) > 80 and turns(out, 1, 'live')[-1] > 70


def test_a_car_driving_across_is_turned_the_way_it_drives(tmp_path):
    out = settle(tmp_path, {1: {i: (-9 + 0.4 * i, 12.0) for i in range(5, 50)}}, shape=2.2)
    assert all(math.degrees(f[1]['turn']) > 75 for f in out['things'] if 1 in f)


def test_two_cars_are_never_drawn_inside_each_other(tmp_path):
    out = settle(tmp_path, {1: {i: (0.0, 20.0) for i in range(N)}, 2: {i: (0.5, 21.5) for i in range(N)}, 3: {i: (3.5, 21.0) for i in range(N)}})
    for frames in (out['things'], out['live'][10:]):
        assert all(set(f) == {1, 3} for f in frames)      # the nearer one stays, and the one in the next lane


def test_a_van_is_not_drawn_as_a_lorry(tmp_path):
    track = {1: {i: (0.0, 20.0) for i in range(N)}}
    assert {f[1]['cls'] for f in settle(tmp_path, track, cls='truck', height=24)['things']} == {'van'}      # 1.9 m
    assert {f[1]['cls'] for f in settle(tmp_path, track, cls='truck', height=40)['things']} == {'truck'}    # 3.1 m


def test_the_road_keeps_its_width_and_bends_only_when_both_edges_do(tmp_path):
    car = {1: {i: (0.0, 20.0) for i in range(N)}}
    assert settle(tmp_path, car, road=(-5, 5, -7, 8))['sides'] == pytest.approx([-5, 5, -5, 5])             # widens
    assert settle(tmp_path, car, road=(-5, 5, -3, 6.5))['sides'] == pytest.approx([-5, 5, -3.5, 6.5])       # bends right


def test_a_car_crossing_close_in_front_is_the_one_ahead(tmp_path):
    far, near = {i: (0.0, 30.0) for i in range(N)}, {i: (-9 + 0.6 * (i - 15), 8.0) for i in range(15, 45)}
    out = settle(tmp_path, {1: far, 2: near}, leads={i: 2 if 28 <= i < 32 else 1 for i in range(N)})
    assert [i for i, k in enumerate(out['ahead']) if k == 2] == [28, 29, 30, 31] and set(out['ahead']) == {1, 2}


def test_the_page_bends_the_picture_as_the_pipeline_does(tmp_path):
    from models.lens import Lens
    (tmp_path / 'clip.mjs').write_text(CLIP_JS.read_text())
    (tmp_path / 'run.mjs').write_text("import { distort, flatten } from './clip.mjs';\nconst cam = { cx: 250, cy: 120, bend: -0.3 };\n"
                                      "console.log(JSON.stringify([flatten(cam, 40, 200), distort(cam, 40, 200), flatten({ cx: 250 }, 40, 200)]));")
    flat, bent, plain = json.loads(subprocess.run(['node', 'run.mjs'], cwd=tmp_path, capture_output=True, text=True, check=True).stdout)
    lens = Lens(250, 120, 256, -0.3)
    assert flat == pytest.approx(lens.flatten(40, 200)) and bent == pytest.approx(lens.distort(40, 200))
    assert plain == [40, 200]
