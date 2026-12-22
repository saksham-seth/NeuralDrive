"""What the page draws from a clip (demo/web/clip.js), run in Node: vehicles must not blink."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

CLIP_JS = Path(__file__).parent.parent / 'demo' / 'web' / 'clip.js'
pytestmark = pytest.mark.skipif(shutil.which('node') is None, reason='needs Node')
N = 60                                                    # frames, 10 a second


def settle(tmp_path, tracks, warned=None):
    """tracks = {id: {frame: (x, z)}}; returns per frame {id: thing in 3D} and the ids with a box.
    warned = (id, frames): the vehicle the warning is about."""
    frames = []
    for i in range(N):
        objects = [{'id': k, 'cls': 'car', 'box': [100 + i, 100, 130 + i, 120], 'x': t[i][0], 'z': t[i][1], 'bound': False}
                   for k, t in tracks.items() if i in t]
        on = warned and i in warned[1]
        frames.append({'level': 'warning' if on else 'clear', 'lead': {'id': warned[0], 'cls': 'car', 'z': 10, 'ttc': 2} if on else None,
                       'cam': {'f': 256, 'cx': 256, 'horizon': 100, 'height': 1.4}, 'hood': None, 'objects': objects,
                       'road': [[z, -5, 5] for z in range(8, 40, 4)]})
    (tmp_path / 'clip.mjs').write_text(CLIP_JS.read_text())
    (tmp_path / 'run.mjs').write_text(
        "import { Clip } from './clip.mjs';\nimport fs from 'fs';\nconst c = new Clip(JSON.parse(fs.readFileSync(0)));\n"
        "const half = c.at(3.05);\nconst live = new Clip({ stride: 1, fps: 10, frames: [] });\n"
        "for (const f of JSON.parse(process.argv[2])) live.add(f);\n"
        "const show = f => f.things.map(o => [o.id, o]);\n"
        "console.log(JSON.stringify({ things: c.frames.map(show), live: live.frames.map(show), half: show(half),"
        " boxes: c.frames.map(f => f.objects.filter(o => o.boxed).map(o => o.id)) }));")
    out = subprocess.run(['node', 'run.mjs', json.dumps(frames)], cwd=tmp_path, input=json.dumps({'stride': 1, 'fps': 10, 'frames': frames}),
                         capture_output=True, text=True, check=True).stdout
    out = json.loads(out)
    return {k: [dict(f) for f in out[k]] for k in ('things', 'live')} | {'boxes': out['boxes'], 'half': dict(out['half'])}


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
