import numpy as np
import cv2

from visualization.colors import DET_BOX_COLORS

BEV_H       = 480
BEV_W       = 480
BEV_RES     = 0.25
BEV_EGO_ROW = int(BEV_H * 0.80)
BEV_EGO_COL = BEV_W // 2

VEHICLE_SIZES = {
    'car':        (3.5, 1.6),
    'truck':      (7.0, 2.2),
    'bus':        (11.0, 2.4),
    'motorcycle': (2.0, 0.7),
    'bicycle':    (1.8, 0.5),
    'person':     (0.5, 0.4),
    'rider':      (1.0, 0.5),
}

TRAJ_COLORS_BGR = [
    (0,   255, 180),
    (80,  220, 255),
    (0,   165, 255),
    (160,  80, 255),
    (160, 255,  80),
]

BG_COLOR   = (18, 22, 30)
ROAD_COLOR = (36, 42, 52)
EDGE_COLOR = (55, 62, 75)


def world_to_bev(world_x, world_z):
    row = int(BEV_EGO_ROW - world_z / BEV_RES)
    col = int(BEV_EGO_COL + world_x / BEV_RES)
    return (np.clip(col, 0, BEV_W-1), np.clip(row, 0, BEV_H-1))


def _estimate_road_corridor(seg_map, camera=None):
    """
    Estimate road boundary polygon from segmentation mask (class 0 = road).
    Uses 5th/95th percentile of road columns per row to filter noise, and
    projects each image row to a forward distance with the same ground-plane
    camera model used for vehicle ranges, so road and cars share one geometry.
    """
    H, W      = seg_map.shape
    road_mask = (seg_map == 0)
    left_pts, right_pts = [], []

    if camera is None:
        return None
    top_row = int(camera.row_for_range(55.0)) + 1   # stop ~55 m out

    for img_row in range(H - 1, max(top_row, 0), -3):
        cols = np.where(road_mask[img_row, :])[0]
        if len(cols) < 30:
            continue

        lp = int(cols[max(0, int(len(cols) * 0.05))])
        rp = int(cols[min(len(cols)-1, int(len(cols) * 0.95))])

        (lp, vl), (rp, vr) = (camera.lens.flatten(u, img_row) for u in (lp, rp))
        z_l, z_r = (camera.range_from_row(camera.level_row(v, u)) for u, v in ((lp, vl), (rp, vr)))
        wx_l = camera.lateral(lp, z_l)
        wx_r = camera.lateral(rp, z_r)

        # With a tilted horizon the two ends of an image row lie at different distances
        cl, rl = world_to_bev(wx_l, z_l)
        cr, rr = world_to_bev(wx_r, z_r)

        if 2 < rl < BEV_H - 2 and 2 < rr < BEV_H - 2:
            left_pts.append( [np.clip(cl, 0, BEV_W-1), rl])
            right_pts.append([np.clip(cr, 0, BEV_W-1), rr])

    if len(left_pts) < 4:
        return None

    return np.array(left_pts[::-1] + right_pts, dtype=np.int32)


def _render_road_canvas(seg_map, camera=None):
    """
    Render just the road layer — dark background + corridor polygon + dashes.
    This is the layer that gets temporally smoothed.
    """
    canvas = np.zeros((BEV_H, BEV_W, 3), dtype=np.uint8)
    canvas[:] = BG_COLOR

    poly = _estimate_road_corridor(seg_map, camera)
    if poly is not None and len(poly) >= 4:
        cv2.fillPoly(canvas, [poly], ROAD_COLOR)
        half = len(poly) // 2
        left  = poly[:half][::-1]
        right = poly[half:]
        if len(left)  > 1: cv2.polylines(canvas, [left],  False, EDGE_COLOR, 1, cv2.LINE_AA)
        if len(right) > 1: cv2.polylines(canvas, [right], False, EDGE_COLOR, 1, cv2.LINE_AA)
    else:
        ec, er = BEV_EGO_COL, BEV_EGO_ROW
        far = max(0, er - int(55 / BEV_RES))
        pts = np.array([[ec-14,far],[ec+14,far],[ec+32,er],[ec-32,er]], dtype=np.int32)
        cv2.fillPoly(canvas, [pts], ROAD_COLOR)

    # Centre dashes
    ec, er = BEV_EGO_COL, BEV_EGO_ROW
    far    = max(0, er - int(55 / BEV_RES))
    for y in range(er - 4, far, -10):
        cv2.line(canvas, (ec, y), (ec, max(far, y-5)), (58, 65, 80), 1)

    return canvas


def _draw_range_rings(canvas):
    ec, er = BEV_EGO_COL, BEV_EGO_ROW
    font   = cv2.FONT_HERSHEY_SIMPLEX
    for dist_m, label in [(10, "10m"), (25, "25m"), (50, "50m")]:
        r_px = int(dist_m / BEV_RES)
        cv2.circle(canvas, (ec, er), r_px, (42, 48, 62), 1, cv2.LINE_AA)
        lx = min(ec + r_px - 4, BEV_W - 28)
        ly = max(er - 3, 12)
        cv2.putText(canvas, label, (lx, ly), font, 0.24, (78, 86, 112), 1)


def _draw_trajectories(canvas, trajectories):
    """
    Draw one dashed line per tracked vehicle showing its most likely future path.

    Why only one line (not K=5)?
    Five hypothesis fans look like scattered particles and confuse viewers.
    One clean dashed line clearly communicates "this vehicle will travel here."
    The single line is the mean velocity trajectory — the most useful signal.
    """
    if not trajectories:
        return

    TRAJ_COLOR = (0, 220, 160)   # single consistent cyan-green for all vehicles

    for track_id, trajs in trajectories.items():
        if not trajs or len(trajs[0]) == 0:
            continue

        traj = trajs[0]   # most likely hypothesis only

        pts = []
        for p in traj[:9]:          # 4.5 seconds max
            wz = float(p[1])
            if wz < 1.5:            # stop before reaching ego
                break
            pts.append(world_to_bev(float(p[0]), wz))

        if len(pts) < 2:
            continue

        # Dashed line: draw even-indexed segments only
        for i in range(1, len(pts)):
            if i % 2 == 1:
                fade  = max(0.3, 1.0 - i / len(pts))
                c     = tuple(int(v * fade) for v in TRAJ_COLOR)
                cv2.line(canvas, pts[i-1], pts[i], c, 1, cv2.LINE_AA)

        # Small dot at the predicted endpoint
        cv2.circle(canvas, pts[-1], 2, TRAJ_COLOR, -1, cv2.LINE_AA)

def _draw_vehicles(canvas, detections):
    font = cv2.FONT_HERSHEY_SIMPLEX
    for det in detections:
        wz  = det.get('world_z', 999)
        wx  = det.get('world_x', 0.0)
        if wz < 1.5 or wz > 70.0:
            continue
        cls_name = det.get('class_name', 'car')
        cls_id   = det.get('class_id',   2)

        # The BEV canvas is RGB end to end (composer stacks it into an RGB grid),
        # so use the RGB class colour directly. Converting to BGR here made a
        # blue car render orange.
        if cls_id < len(DET_BOX_COLORS):
            bgr = tuple(int(v) for v in DET_BOX_COLORS[cls_id])
        else:
            bgr = (50, 100, 180)

        size_m = VEHICLE_SIZES.get(cls_name, (3.5, 1.6))
        hl = max(2, int(size_m[0] / BEV_RES / 2))
        hw = max(1, int(size_m[1] / BEV_RES / 2))
        col, row = world_to_bev(wx, wz)

        cv2.rectangle(canvas, (col-hw, row-hl), (col+hw, row+hl), bgr, -1)
        cv2.rectangle(canvas, (col-hw, row-hl), (col+hw, row+hl), (210, 215, 225), 1)

        tid = det.get('track_id', '')
        cv2.putText(canvas, f"#{tid}",   (col+hw+2, row+3),    font, 0.22, (190,195,210), 1)
        cv2.putText(canvas, f"{wz:.0f}m",(col-hw,   row-hl-3), font, 0.22, (140,150,170), 1)


def _draw_ego(canvas):
    ec, er = BEV_EGO_COL, BEV_EGO_ROW
    cv2.rectangle(canvas, (ec-6, er-10), (ec+6, er+10), (230, 235, 240), -1)
    cv2.arrowedLine(canvas, (ec, er+8), (ec, er-12), (20, 22, 28), 1, tipLength=0.4)


# -----------------------------------------------------------------------
# Stateful renderer  — instantiate once in DriveEngine, call each frame
# -----------------------------------------------------------------------

class CleanBEVRenderer:
    """
    Maintains a temporally-smoothed road canvas across frames.

    Road corridor (background): alpha=0.15 → ~10 frames to converge.
    Stable enough to look static yet adaptive enough to handle real curves.

    Vehicles, trajectories, ego, rings: drawn fresh each frame on top.
    These must be responsive to reflect actual positions.
    """

    ROAD_ALPHA = 0.15    # how much a new road frame influences the EMA

    def __init__(self):
        self._road_ema = None   # (BEV_H, BEV_W, 3) float32

    def reset(self):
        self._road_ema = None

    def render(self, seg_map, detections, trajectories, camera=None):
        """Returns (BEV_H, BEV_W, 3) uint8 RGB BEV frame."""

        # Step 1: fresh road render
        fresh_road = _render_road_canvas(seg_map, camera)

        # Step 2: EMA smooth the road
        if self._road_ema is None:
            self._road_ema = fresh_road.astype(np.float32)
        else:
            self._road_ema = (
                self.ROAD_ALPHA * fresh_road.astype(np.float32)
                + (1.0 - self.ROAD_ALPHA) * self._road_ema
            )

        canvas = self._road_ema.clip(0, 255).astype(np.uint8)

        # Step 3: add static elements (do not need smoothing)
        _draw_range_rings(canvas)

        # Step 4: add dynamic elements — always fresh
        _draw_trajectories(canvas, trajectories)
        _draw_vehicles(canvas, detections)
        _draw_ego(canvas)

        return canvas