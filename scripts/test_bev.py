import os
import sys
os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from PIL import Image

from models.bev.projection import BEVProjector


def make_synthetic_scene(H=256, W=512):
    """
    Build a simple fake depth + seg map that represents a clear road ahead.

    Depth: linear gradient (near at bottom, far at top), simulating
    a flat ground plane receding into the distance.

    Seg map: bottom 60% is road (class 0), top 40% is sky (class 10).
    A small patch in the middle is a car (class 13).
    """
    # Depth: 1.0 at bottom (close), 0.0 at top (far) -- linear ground plane
    v_coords = np.arange(H, dtype=np.float32)
    depth    = (v_coords / H)[:, None] * np.ones((H, W), dtype=np.float32)
    depth    = 1.0 - depth   # flip: bottom = near (1.0), top = far (0.0)

    # Segmentation: road at bottom, sky at top, a car in the middle
    seg = np.full((H, W), 10, dtype=np.int64)    # sky everywhere first
    seg[int(H * 0.4):, :] = 0                    # road in lower 60%
    # A car-sized patch (class 13) roughly 20-25m ahead of ego
    seg[int(H * 0.45):int(H * 0.55), int(W * 0.4):int(W * 0.6)] = 13

    return depth, seg


def run():
    os.makedirs("debug_outputs", exist_ok=True)

    bev = BEVProjector()
    depth, seg = make_synthetic_scene()

    print(f"Depth map : shape={depth.shape}, range=[{depth.min():.2f}, {depth.max():.2f}]")
    print(f"Seg map   : shape={seg.shape}, unique classes={np.unique(seg).tolist()}")

    bev_grid = bev.project(depth, seg)

    print(f"BEV grid  : shape={bev_grid.shape}, dtype={bev_grid.dtype}")
    unique_in_bev = np.unique(bev_grid).tolist()
    print(f"BEV classes (255=empty): {unique_in_bev}")

    # Check that road pixels appeared in BEV
    road_pixels = (bev_grid == 0).sum()
    car_pixels  = (bev_grid == 13).sum()
    print(f"Road pixels in BEV : {road_pixels}")
    print(f"Car pixels in BEV  : {car_pixels}")
    assert road_pixels > 0, "No road pixels made it into BEV -- check projection"
    assert car_pixels  > 0, "No car pixels made it into BEV -- check projection"

    # Test pixel_to_world conversion
    # Box center at (u=256, v=200) with depth=0.4 (roughly 24m)
    wx, wz, br, bc = bev.pixel_to_world(u=256, v=200, depth_val=0.4)
    print(f"pixel (256,200) depth=0.4 -> world ({wx:.1f}m, {wz:.1f}m) BEV ({br}, {bc})")
    assert wz > 0, "Forward depth should give positive Z"

    # Render and save
    rgb = bev.to_rgb(bev_grid)
    Image.fromarray(rgb).save("debug_outputs/bev_test.png")
    print("Saved BEV test image -> debug_outputs/bev_test.png")
    print("\nWhat to look for:")
    print("  - Upper portion: mostly dark (empty/unknown)")
    print("  - Middle band: purple pixels (road, class 0 = purple in Cityscapes colours)")
    print("  - A small cluster of dark-blue pixels (car, class 13)")
    print("  - White rectangle near bottom-centre: ego vehicle")
    print("\nStep 6 passed.")


if __name__ == "__main__":
    run()