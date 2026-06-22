import numpy as np
import matplotlib.cm as cm
import matplotlib 

# Load once at import time (cheap: just a lookup table)
_TURBO = matplotlib.colormaps['turbo']


def render_depth_frame(depth_map):
    """
    Colourize a depth map using the turbo colormap.

    depth_map : (H, W) float32, values in [0, 1]
                1.0 = closest to camera, 0.0 = farthest

    Turbo: low values -> blue, high values -> red.
    Since 1.0=near, near objects appear warm (red/yellow),
    far objects appear cool (blue). This is the standard convention.

    Returns: (H, W, 3) uint8 RGB image
    """
    # Turbo colormap goes blue->green->yellow->red as value goes 0->1.
    # With our convention (1=near), near objects are red which is intuitive.
    rgba = _TURBO(np.clip(depth_map, 0.0, 1.0))   # (H, W, 4) float64
    rgb  = (rgba[:, :, :3] * 255).astype(np.uint8)
    return rgb


def render_uncertainty_frame(uncertainty_map):
    """
    Colourize an uncertainty map as a red-yellow heatmap.

    uncertainty_map : (H, W) float32 in [0, 1], or None

    High uncertainty = bright red.
    Low uncertainty  = dark background.

    Returns: (H, W, 3) uint8 RGB image
    """
    if uncertainty_map is None:
        # Return a placeholder dark frame
        return np.zeros((256, 512, 3), dtype=np.uint8)

    u   = np.clip(uncertainty_map, 0.0, 1.0)
    rgb = np.zeros((*u.shape, 3), dtype=np.uint8)

    # Red channel: scales with uncertainty
    rgb[:, :, 0] = (u * 255).astype(np.uint8)
    # Green channel: adds yellow tinge in low-uncertainty areas
    rgb[:, :, 1] = ((1 - u) * u * 180).astype(np.uint8)
    # Blue: stays low

    return rgb