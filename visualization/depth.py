import numpy as np
import cv2
import matplotlib

_TURBO = matplotlib.colormaps["turbo"]


def render_depth_frame(depth_map):
    """
    Turbo colormap: 1.0 (near) = warm red, 0.0 (far) = cool blue.
    Adds a gradient legend strip at the bottom so any viewer knows
    what the colors mean without reading documentation.
    """
    rgba  = _TURBO(np.clip(depth_map, 0.0, 1.0))
    rgb   = (rgba[:, :, :3] * 255).astype(np.uint8)
    rgb   = _add_depth_legend(rgb)
    return rgb


def _add_depth_legend(frame):
    """Add 'CLOSE [warm] --- FAR [cool]' bar at the bottom."""
    H, W  = frame.shape[:2]
    bar_h = 12
    bar_y = H - bar_h - 1

    # Gradient bar: left=near (red), right=far (blue)
    for x in range(W):
        t   = 1.0 - x / W  # 1.0 at left (near), 0.0 at right (far)
        rgba = _TURBO(t)
        rgb  = (int(rgba[0]*255), int(rgba[1]*255), int(rgba[2]*255))  # frame is RGB
        cv2.line(frame, (x, bar_y), (x, H - 2), rgb, 1)

    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(frame, "CLOSE", (4, H - 2), font, 0.28, (255, 255, 255), 1)
    cv2.putText(frame, "FAR", (W - 30, H - 2), font, 0.28, (255, 255, 255), 1)
    return frame


def render_uncertainty_frame(uncertainty_map):
    """
    Red-orange heatmap: bright = model is uncertain here.
    Uncertainty is highest at class boundaries and unusual scene elements.
    Adds a legend so the visualization explains itself.
    """
    if uncertainty_map is None:
        return np.zeros((256, 512, 3), dtype=np.uint8)

    u   = np.clip(uncertainty_map, 0.0, 1.0)
    rgb = np.zeros((*u.shape, 3), dtype=np.uint8)
    rgb[:, :, 0] = (u * 255).astype(np.uint8)
    rgb[:, :, 1] = ((1 - u) * u * 160).astype(np.uint8)

    # Gaussian blur makes the uncertainty map look smoother and more interpretable
    rgb = cv2.GaussianBlur(rgb, (5, 5), 0)

    # Legend
    H, W = rgb.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(rgb, "CERTAIN", (4, H - 4), font, 0.28, (120, 120, 120), 1)
    cv2.putText(rgb, "UNCERTAIN", (W - 70, H - 4), font, 0.28, (255, 80, 50), 1)
    return rgb