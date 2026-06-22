import numpy as np
from visualization.camera      import render_camera_frame
from visualization.bev_renderer import render_bev_frame
from visualization.depth       import render_depth_frame, render_uncertainty_frame


DEFAULT_OPTIONS = {
    'show_seg':       True,
    'show_det':       True,
    'show_unc':       False,
    'seg_alpha':      0.45,
    'conf_threshold': 0.35,
}


def compose_frame(result, bev_projector, options=None):
    """
    Turn one engine result dict into four rendered images.

    result       : dict returned by DriveEngine.process_frame()
    bev_projector: the BEVProjector instance (needed for world->BEV conversion)
    options      : dict with display toggles (see DEFAULT_OPTIONS)

    Returns: dict with keys 'camera', 'bev', 'depth', 'uncertainty'
             each is a (H, W, 3) uint8 RGB numpy array.
    """
    opts = {**DEFAULT_OPTIONS, **(options or {})}

    camera = render_camera_frame(
        rgb            = result['rgb'],
        seg_map        = result['seg'],
        detections     = result['detections'],
        uncertainty_map= result['uncertainty'],
        risk_score     = result['risk_score'],
        show_seg       = opts['show_seg'],
        show_det       = opts['show_det'],
        show_unc       = opts['show_unc'],
        seg_alpha      = opts['seg_alpha'],
        conf_threshold = opts['conf_threshold'],
    )

    bev = render_bev_frame(
        bev_rgb     = result['bev_rgb'],
        trajectories= result['trajectories'],
        bev         = bev_projector,
    )

    depth = render_depth_frame(result['depth'])

    uncertainty = render_uncertainty_frame(result['uncertainty'])

    return {
        'camera':      camera,
        'bev':         bev,
        'depth':       depth,
        'uncertainty': uncertainty,
    }


def compose_video(results, bev_projector, options=None):
    """
    Render all frames from a processed video.

    results: list of engine result dicts

    Returns: dict of lists, one list per output type.
    Each list contains (H, W, 3) uint8 frames in order.
    """
    cam_frames, bev_frames, dep_frames, unc_frames = [], [], [], []

    for r in results:
        rendered = compose_frame(r, bev_projector, options)
        cam_frames.append(rendered['camera'])
        bev_frames.append(rendered['bev'])
        dep_frames.append(rendered['depth'])
        unc_frames.append(rendered['uncertainty'])

    return {
        'camera':      cam_frames,
        'bev':         bev_frames,
        'depth':       dep_frames,
        'uncertainty': unc_frames,
    }