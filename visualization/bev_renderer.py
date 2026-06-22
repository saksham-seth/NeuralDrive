import cv2
import numpy as np
from visualization.colors import TRAJ_COLORS, DET_BOX_COLORS, BEV_BG_COLOR


def _world_to_bev(world_x, world_z, bev):
    """
    Convert a world position (metres, ego-vehicle frame) to BEV grid pixel.

    world_x : lateral metres (positive = right of ego)
    world_z : forward metres (positive = ahead of ego)
    bev     : BEVProjector instance (provides ego_row, ego_col, resolution, grid bounds)

    Returns (col, row) for OpenCV drawing (OpenCV convention: x=col, y=row).
    """
    row = int(bev.ego_row - world_z / bev.resolution)
    col = int(bev.ego_col + world_x / bev.resolution)
    row = max(0, min(bev.grid_h - 1, row))
    col = max(0, min(bev.grid_w - 1, col))
    return col, row   # (x, y) for OpenCV


def _draw_dashed_line(img, p1, p2, color, thickness=1, dash_px=6):
    """
    Draw a dashed line from p1 to p2 on img.
    p1, p2: (col, row) tuples
    """
    dx  = p2[0] - p1[0]
    dy  = p2[1] - p1[1]
    dist = max(1, int(np.hypot(dx, dy)))
    n_segs = dist // dash_px

    for i in range(0, n_segs, 2):   # every other segment is drawn
        t0 = i / n_segs
        t1 = min((i + 1) / n_segs, 1.0)
        sp = (int(p1[0] + dx * t0), int(p1[1] + dy * t0))
        ep = (int(p1[0] + dx * t1), int(p1[1] + dy * t1))
        cv2.line(img, sp, ep, color, thickness, lineType=cv2.LINE_AA)


def add_range_rings(canvas, bev):
    """
    Draw faint distance circles at 10 m, 25 m, 50 m.
    """
    ec, er = bev.ego_col, bev.ego_row  # ego position in grid
    for dist_m, label in [(10, "10m"), (25, "25m"), (50, "50m")]:
        r_px = int(dist_m / bev.resolution)
        cv2.circle(canvas, (ec, er), r_px, (45, 50, 65), 1, lineType=cv2.LINE_AA)
        # Label at right side of circle
        lc = min(ec + r_px - 2, bev.grid_w - 20)
        lr = max(er - 3, 8)
        cv2.putText(canvas, label, (lc, lr),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.22, (80, 85, 110), 1)
    return canvas


def add_ego_vehicle(canvas, bev):
    """
    Draw the ego vehicle as a white rectangle with a forward arrow.
    """
    ec, er = bev.ego_col, bev.ego_row
    # Car body: 4m long x 2m wide in world space
    half_l = int(4.0 / bev.resolution / 2)
    half_w = int(2.0 / bev.resolution / 2)
    half_l = max(half_l, 4)
    half_w = max(half_w, 2)

    cv2.rectangle(canvas,
                  (ec - half_w, er - half_l),
                  (ec + half_w, er + half_l),
                  (230, 230, 230), -1)

    # Arrow pointing forward (up in BEV)
    cv2.arrowedLine(canvas,
                    (ec, er + half_l - 2),
                    (ec, er - half_l - 4),
                    (20, 20, 20), 1, tipLength=0.4)
    return canvas


def add_vehicle_markers(canvas, detections, bev):
    """
    Draw a small filled circle at each detected vehicle's world position.
    Color matches the detection class color.
    """
    for det in detections:
        wx  = det.get('world_x', 0.0)
        wz  = det.get('world_z', 999.0)
        if wz > bev.ego_row * bev.resolution:
            continue   # too far to show
        cls_id = det.get('class_id', 0)
        color  = DET_BOX_COLORS[cls_id]
        bgr    = (color[2], color[1], color[0])
        col, row = _world_to_bev(wx, wz, bev)
        cv2.circle(canvas, (col, row), 5, bgr, -1, lineType=cv2.LINE_AA)
        # Track ID label
        tid = det.get('track_id', '')
        cv2.putText(canvas, str(tid), (col + 6, row + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.22, (220, 220, 220), 1)
    return canvas


def add_trajectories(canvas, trajectories, bev):
    """
    Draw K=5 trajectory hypotheses for each tracked object.

    Each hypothesis is drawn as a dashed arc.
    Lines fade from thick/bright near the current position to thin/dim far ahead.
    A shaded uncertainty region is drawn between the outermost hypotheses.
    """
    for track_id, trajs in trajectories.items():
        if not trajs:
            continue

        T = len(trajs[0])  # number of future timesteps

        # --- Draw uncertainty cone (filled polygon between outermost hypotheses) ---
        # Collect all BEV positions at each timestep across all K hypotheses
        all_pts = []
        for t in range(T):
            pts_t = []
            for traj in trajs:
                if t < len(traj):
                    wx, wz = traj[t]
                    col, row = _world_to_bev(wx, wz, bev)
                    pts_t.append((col, row))
            if pts_t:
                all_pts.append(pts_t)

        if len(all_pts) > 2:
            # Build a thin polygon connecting the extremes of the fan
            top_pts    = [pts[0]  for pts in all_pts]
            bottom_pts = [pts[-1] for pts in all_pts][::-1]
            poly_pts   = top_pts + bottom_pts
            poly_arr   = np.array(poly_pts, dtype=np.int32).reshape(-1, 1, 2)
            overlay    = canvas.copy()
            cv2.fillPoly(overlay, [poly_arr], (40, 60, 50))
            canvas     = cv2.addWeighted(canvas, 0.65, overlay, 0.35, 0)

        # --- Draw K individual trajectory arcs ---
        for k, traj in enumerate(trajs):
            color = TRAJ_COLORS[k % len(TRAJ_COLORS)]
            bgr   = (color[2], color[1], color[0])

            prev = None
            for t, (wx, wz) in enumerate(traj):
                curr = _world_to_bev(wx, wz, bev)
                if prev is not None:
                    # Thicker and brighter near current position
                    thickness = max(1, 2 - t // 5)
                    _draw_dashed_line(canvas, prev, curr, bgr, thickness, dash_px=5)
                prev = curr

            # Mark the final waypoint with a small circle
            if traj is not None and len(traj) > 0:
                last = _world_to_bev(traj[-1][0], traj[-1][1], bev)
                cv2.circle(canvas, last, 2, bgr, -1)

    return canvas


def render_bev_frame(bev_rgb, trajectories, bev):
    """
    Compose the full BEV frame.

    bev_rgb      : (grid_h, grid_w, 3) uint8 — semantic BEV from BEVProjector.to_rgb()
    trajectories : dict {track_id: [K arrays (T, 2)]}
    bev          : BEVProjector instance (for coordinate conversion)

    Returns: (grid_h, grid_w, 3) uint8 RGB image
    """
    canvas = bev_rgb.copy()

    canvas = add_range_rings(canvas, bev)
    canvas = add_trajectories(canvas, trajectories, bev)
    canvas = add_vehicle_markers(canvas, [], bev)  # vehicle markers overlaid by detection step
    canvas = add_ego_vehicle(canvas, bev)

    return canvas