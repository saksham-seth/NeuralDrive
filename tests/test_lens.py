"""models/lens.py: a lens that bends the picture, and finding how much from its straight edges."""
import math

import cv2
import numpy as np
import pytest

from inference.pipeline import WarningPipeline, measure_bend
from models.geometry import MODEL_H, MODEL_W, CameraModel, compute_crop
from models.lens import BendEstimator, Lens, focal_length


def street(bend, w=1024, h=512):
    """Straight lines in all directions, seen through a lens with this bend."""
    lens, rng = Lens(w / 2, h / 2, w / 2, bend), np.random.default_rng(1)
    img = np.full((h, w, 3), 90, np.uint8)
    for _ in range(14):
        a, b = rng.uniform((0, 0), (w, h)), rng.uniform((0, 0), (w, h))
        if np.hypot(*(a - b)) < 300:
            continue
        t = np.linspace(0, 1, 200)[:, None]
        # A straight line of the scene, in the pinhole picture that this lens would flatten to
        (x1, y1), (x2, y2) = lens.flatten(*a), lens.flatten(*b)
        p = np.array([[x1, y1]]) * (1 - t) + np.array([[x2, y2]]) * t
        u, v = lens.distort(p[:, 0], p[:, 1])
        cv2.polylines(img, [np.round(np.stack([u, v], 1) * 16).astype(np.int32)], False,
                      (230, 230, 230), 5, cv2.LINE_AA, 4)
    return img


@pytest.mark.parametrize('bend', [-0.36, -0.1, 0.0, 0.08])
def test_flatten_and_distort_undo_each_other(bend):
    lens = Lens(256, 128, 256, bend)
    for u, v in ((10, 5), (256, 128), (500, 250), (300, 20)):
        assert lens.distort(*lens.flatten(u, v)) == pytest.approx((u, v), abs=1e-6)


def test_no_bend_changes_nothing():
    lens = Lens(256, 128, 256, 0.0)
    assert lens.flat_box([10, 20, 50, 60]) == pytest.approx([10, 20, 50, 60])
    assert focal_length(256, 90, 0.0) == pytest.approx(256)


def test_field_of_view_is_that_of_the_bent_picture():
    f = focal_length(256, 110, -0.3)
    u, _ = Lens(256, 128, 256, -0.3).flatten(512, 128)
    assert math.degrees(math.atan((u - 256) / f)) == pytest.approx(55)


@pytest.mark.parametrize('bend', [0.0, -0.15, -0.3])
def test_bend_is_found_from_straight_lines(bend):
    est = BendEstimator()
    est.add(street(bend))
    assert est.bend() == pytest.approx(bend, abs=0.04)


def test_an_empty_picture_gives_no_bend():
    est = BendEstimator()
    est.add(np.full((512, 1024, 3), 90, np.uint8))
    assert est.bend() == 0.0


def test_measure_bend_leaves_out_the_boxes_of_objects():
    everything = [{'box': [0, 0, MODEL_W, MODEL_H * 0.9], 'class_name': 'truck', 'confidence': 0.9}]
    assert measure_bend([street(-0.3)], [[]]) < -0.2
    assert measure_bend([street(-0.3)], [everything]) == 0.0


def test_a_car_that_passes_sideways_keeps_its_distance_in_a_bent_picture():
    """At the side of a wide-angle picture the ground 12 m ahead is seen higher up than in
    the middle. Without the correction a car that crosses seems to come nearer."""
    crop, bend = compute_crop(1024, 2048, MODEL_H, MODEL_W), -0.35
    cam = CameraModel.from_prior(crop, 110, 1.35, bend)

    def box(x, z):
        u = cam.cx + cam.fx * x / z
        foot, head = cam.horizon_v + cam.fy * 1.35 / z, cam.horizon_v - cam.fy * 0.2 / z      # 1.55 m tall, as assumed
        a, b = cam.lens.distort(u, foot), cam.lens.distort(u, head)
        return [a[0] - 20, b[1], a[0] + 20, a[1]]

    def distances(bend):
        pipe = WarningPipeline(hfov_deg=110, cam_height_m=1.35, contact_offset=False)
        out = []
        for x in (-10.0, 0.0):
            dets = [{'box': box(x, 12.0), 'class_id': 13, 'class_name': 'car', 'confidence': 0.9}]
            pipe.reset(frame_dt=0.1, bend=bend)
            out.append(pipe.track_frame(dets, None, 1024, 2048)[0][0]['world_z'])
        return out

    assert distances(bend) == pytest.approx([12, 12], abs=0.2)
    side, middle = distances(0.0)
    assert side > 1.2 * middle
