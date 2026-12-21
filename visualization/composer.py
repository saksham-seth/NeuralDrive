import cv2
import numpy as np

from visualization.camera       import render_camera_frame
from visualization.depth        import render_depth_frame, render_uncertainty_frame


# Panel sizes for the combined grid
CAM_W, CAM_H = 640, 360

DEP_W, DEP_H = 640, 360
UNC_W, UNC_H = 640, 360

# BEV is still rendered as a square,
# but it lives inside a 640x360 panel.
BEV_PANEL_W, BEV_PANEL_H = 640, 360
BEV_SIZE = 320

GRID_W = CAM_W + BEV_PANEL_W      # 1280
GRID_H = CAM_H + DEP_H            # 720


PANEL_BG  = (12, 13, 18)
LABEL_BAR = 40   # top strip of each image panel, holds the label


def _fit_panel(img, w=CAM_W, h=CAM_H):
    """
    Resize a 2:1 model-frame image to the panel WIDTH, keeping its aspect
    ratio, and put it below a label bar. (Stretching 512x256 to 640x360
    distorted vertical geometry by 12.5% and hid the scene tag under the label.)
    """
    ih, iw = img.shape[:2]
    new_h = min(h - LABEL_BAR, int(round(ih * w / iw)))
    body  = cv2.resize(img, (w, new_h), interpolation=cv2.INTER_LANCZOS4)
    panel = np.full((h, w, 3), PANEL_BG, dtype=np.uint8)
    panel[h - new_h:, :] = body
    return panel


def _add_panel_label(panel, text):
    """Add a small label in the top-left corner of a panel."""
    overlay = panel.copy()
    cv2.rectangle(overlay, (0, 0), (len(text) * 9 + 14, 28), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, panel, 0.4, 0, panel)
    cv2.putText(panel, text, (7, 19),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (200, 200, 215), 1, cv2.LINE_AA)
    return panel


def make_combined_frame(result):
    """
    Build one 1280x720 grid frame from a single engine result dict.
    Called per-frame when building the demo video.
    """
    # ── Camera panel ─────────────────────────────────────────────────────
    cam = render_camera_frame(
        rgb            = result['rgb'],
        seg_map        = result['seg'],
        detections     = result['detections'],
        uncertainty_map= result['uncertainty'],
        risk_score     = result['risk_score'],
    )
    cam = _fit_panel(cam)
    _add_panel_label(cam, "SCENE  ·  SEG  ·  DETECTION")

    # ── BEV panel ────────────────────────────────────────────────────────
    bev = result["bev_rgb"]
    bev = cv2.resize(bev, (BEV_SIZE, BEV_SIZE),
                    interpolation=cv2.INTER_NEAREST)

    canvas = np.zeros((BEV_PANEL_H, BEV_PANEL_W, 3), dtype=np.uint8)

    x = (BEV_PANEL_W - BEV_SIZE) // 2
    y = (BEV_PANEL_H - BEV_SIZE) // 2

    canvas[y:y+BEV_SIZE, x:x+BEV_SIZE] = bev
    bev = canvas

    _add_panel_label(bev, "BIRD'S EYE VIEW")

    # ── Depth panel ──────────────────────────────────────────────────────
    dep = render_depth_frame(result['depth'])
    dep = _fit_panel(dep)
    _add_panel_label(dep, "DEPTH  ·  WARM=CLOSE  COOL=FAR")

    # ── Uncertainty panel ────────────────────────────────────────────────
    unc = render_uncertainty_frame(result['uncertainty'])
    unc = _fit_panel(unc, UNC_W, UNC_H)
    unc_label = ("SEGMENTATION ENTROPY  ·  SEGFORMER"
                 if result.get('uncertainty_source', 'segformer_entropy') == 'segformer_entropy'
                 else "MC-DROPOUT  ·  CUSTOM MODEL (ABLATION)")
    _add_panel_label(unc, unc_label)

    # ── Assemble 2x2 grid ────────────────────────────────────────────────
    top = np.hstack([cam, bev])
    bot = np.hstack([dep, unc])
    grid = np.vstack([top, bot])

    # Thin dividing lines between panels (gives it a clean dashboard look)
    grid[CAM_H-1:CAM_H+1, :] = (40, 42, 50)
    grid[:, CAM_W-1:CAM_W+1] = (40, 42, 50)

    return grid    # (720, 1280, 3) uint8 RGB


def compose_video(results, options=None):
    """
    Build the list of combined grid frames for the full video.
    Returns a dict with a single 'combined' key for backward compat.
    """
    frames = [make_combined_frame(r) for r in results]
    return {'combined': frames}