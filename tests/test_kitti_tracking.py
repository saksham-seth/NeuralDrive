"""KITTI tracking helpers and the TTC evaluation, on synthetic drives."""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'scripts'))

from evaluation.kitti import KittiObject, bottom_corners
from evaluation.kitti_tracking import (TrackLabel, gt_motion, model_box, parse_tracking_labels, runs,
                                       ttc_error_summary, warning_agreement)
from inference.fcw import ForwardCollisionWarning, range_ttc
from models.geometry import compute_crop

P2 = np.array([[721.5, 0.0, 609.6, 0.0], [0.0, 721.5, 172.9, 0.0], [0.0, 0.0, 1.0, 0.0]])
W, H = 1242, 375
CAR_DIMS = (1.5, 1.7, 4.2)            # h, w, l


def _project_box(dims, loc, ry):
    """2D box of a 3D box, as KITTI's labels (camera frame, y down)."""
    obj = KittiObject('Car', 0.0, 0, 0.0, (0, 0, 0, 0), dims, loc, ry)
    bottom = bottom_corners(obj)
    top = bottom - np.array([0.0, dims[0], 0.0])
    pts = np.vstack([bottom, top])
    uvw = (P2 @ np.hstack([pts, np.ones((8, 1))]).T).T
    u, v = uvw[:, 0] / uvw[:, 2], uvw[:, 1] / uvw[:, 2]
    return (max(0.0, u.min()), max(0.0, v.min()), min(W - 1.0, u.max()), min(H - 1.0, v.max()))


def _label(frame, tid, loc, kind='Car', dims=CAR_DIMS, ry=-math.pi / 2):
    box = _project_box(dims, loc, ry)
    return (f"{frame} {tid} {kind} 0 0 0 " + " ".join(f"{v:.2f}" for v in box) + " "
            + " ".join(f"{v:.3f}" for v in dims) + " " + " ".join(f"{v:.3f}" for v in loc) + f" {ry:.3f}")


def _approach(z0=40.0, speed=10.0, n=30, x=0.0, cam_h=1.65, dt=0.1):
    """A car ahead (rear facing the camera) closing at constant speed."""
    return [_label(f, 0, (x, cam_h, z0 - speed * f * dt)) for f in range(n)]


def test_parse_skips_dontcare_and_keeps_frame_and_track(tmp_path):
    p = tmp_path / '0000.txt'
    p.write_text("0 -1 DontCare -1 -1 -10 1 2 3 4 -1000 -1000 -1000 -10 -1 -1 -1\n" + _approach(n=1)[0] + "\n")
    labs = parse_tracking_labels(p)
    assert len(labs) == 1 and labs[0].frame == 0 and labs[0].track_id == 0 and labs[0].obj.type == 'Car'


def test_gt_motion_gives_constant_velocity_ttc(tmp_path):
    p = tmp_path / '0000.txt'
    p.write_text("\n".join(_approach(z0=40.0, speed=10.0, n=30)) + "\n")
    m = gt_motion(parse_tracking_labels(p))
    g = m[10, 0]
    assert g['vz'] == pytest.approx(-10.0)
    # nearest corner = rear bumper, l/2 nearer than the centre
    assert g['z_near'] == pytest.approx(40.0 - 10.0 - CAR_DIMS[2] / 2, abs=1e-3)
    assert g['ttc'] == pytest.approx(g['z_near'] / 10.0)


def test_gt_motion_not_closing_and_too_short():
    obj = lambda z: KittiObject('Car', 0, 0, 0, (0, 0, 1, 1), CAR_DIMS, (0.0, 1.65, z), -math.pi / 2)
    still = [TrackLabel(f, 1, obj(20.0)) for f in range(10)]
    short = [TrackLabel(f, 2, obj(20.0 - f)) for f in range(3)]
    m = gt_motion(still + short)
    assert math.isinf(m[5, 1]['ttc'])
    assert m[1, 2]['vz'] is None and m[1, 2]['ttc'] is None


def test_model_box_is_clipped_to_the_crop():
    crop = compute_crop(H, W, 256, 512)          # centred 750 x 375 crop
    inside = model_box((600, 150, 700, 250), crop)
    assert inside == pytest.approx([(600 - crop.x0) * crop.scale, 150 * crop.scale,
                                    (700 - crop.x0) * crop.scale, 250 * crop.scale])
    half = model_box((crop.x0 - 20, 150, crop.x0 + 80, 250), crop)
    assert half is not None and half[0] == 0.0
    assert model_box((0, 150, 100, 250), crop) is None        # outside the crop


def test_runs_and_warning_agreement():
    assert runs([0, 1, 1, 0, 1]) == [(1, 2), (4, 4)]
    gt = ['clear'] * 60
    pred = ['clear'] * 60
    for i in range(10, 15):
        gt[i] = 'warning'
    for i in range(12, 17):
        pred[i] = 'warning'                     # 0.2 s late: a hit
    for i in range(40, 43):
        pred[i] = 'warning'                     # ground truth clear: false
    a = warning_agreement(gt, pred)
    assert a['gt_episodes'] == [{'start': 10, 'end': 14, 'hit': True, 'delay_s': pytest.approx(0.2)}]
    assert [e['kind'] for e in a['pred_episodes']] == ['true', 'false']
    assert a['confusion']['warning']['warning'] == 3 and a['confusion']['clear']['warning'] == 5


def test_ttc_error_summary():
    s = ttc_error_summary([1.0, 1.5, 3.0, 3.0], [1.1, None, 3.0, 4.5])
    assert s['0-2 s']['n'] == 2 and s['0-2 s']['available'] == 0.5
    assert s['0-2 s']['abs_rel'] == pytest.approx(0.1)
    assert s['2-4 s']['bias_rel'] == pytest.approx(0.25) and s['2-4 s']['within_25'] == 0.5


def test_range_ttc_needs_clear_closing():
    car = {'world_z': 20.0, 'velocity': -5.0, 'velocity_sigma': 1.0}
    assert range_ttc(car) == pytest.approx(4.0)
    assert range_ttc({**car, 'velocity_sigma': None}) is None
    assert range_ttc({**car, 'velocity': -0.8, 'velocity_sigma': 1.0}) is None    # within its noise
    assert range_ttc({**car, 'velocity': 2.0}) is None                             # opening


def test_warning_rule_is_a_parameter():
    car = {'box': [240, 100, 270, 130], 'world_x': 0.0, 'world_z': 15.0, 'range_valid': True,
           'ttc_s': 2.0, 'ttc_scale_s': None, 'track_id': 1}
    assert ForwardCollisionWarning().update([car], 0.0)['level'] == 'clear'      # needs both cues
    only_range = ForwardCollisionWarning(ttc_fn=lambda d: d.get('ttc_s'))
    assert only_range.update([car], 0.0)['level'] == 'warning'


@pytest.mark.parametrize('mode', ['oracle', 'truefov_selfcal'])
def test_pipeline_ttc_on_a_synthetic_drive(tmp_path, mode):
    """A car in the ego lane closing at 10 m/s, with parked cars either side to
    calibrate on: the pipeline's TTC from the label boxes matches ground truth,
    and the warning fires during the ground-truth warning episode."""
    import evaluate_kitti_ttc as E
    lines = _approach(z0=45.0, speed=10.0, n=38)
    for k, (x, z0) in enumerate([(-4.0, 12.0), (4.5, 18.0), (-4.5, 26.0), (4.0, 35.0), (-4.0, 48.0)]):
        # parked: closing at the ego speed (10 m/s), until they leave the view
        lines += [_label(f, 10 + k, (x, 1.65, z0 + 20 - 10.0 * f * 0.1)) for f in range(38)
                  if z0 + 20 - 10.0 * f * 0.1 > 6.0]
    (tmp_path / 'training' / 'label_02').mkdir(parents=True)
    (tmp_path / 'training' / 'calib').mkdir(parents=True)
    (tmp_path / 'training' / 'label_02' / '0000.txt').write_text("\n".join(lines) + "\n")
    (tmp_path / 'training' / 'calib' / '0000.txt').write_text(
        "P2: " + " ".join(f"{v:.6e}" for v in P2.ravel()) + "\n")
    recs, agree, _ = E.run_sequence(str(tmp_path), '0000', (W, H), mode, noisy=False)
    lead = [r for r in recs if r['gt_id'] == 0 and r['ttc'] is not None]
    assert len(lead) > 10
    err = np.median([abs(r['ttc'] - r['ttc_gt']) / r['ttc_gt'] for r in lead])
    assert err < 0.05           # measured: 0.1% (oracle), 1% (self-calibrated)
    a = agree['agreed']
    assert len(a['gt_episodes']) == 1 and a['gt_episodes'][0]['hit']
    assert not [e for e in a['pred_episodes'] if e['kind'] == 'false']
