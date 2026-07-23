import cv2
import numpy as np
from visualization.colors import (
    SEG_COLORS, DET_BOX_COLORS,
    RISK_LOW_COLOR, RISK_MED_COLOR, RISK_HIGH_COLOR,
    RISK_LOW_THRESH, RISK_HIGH_THRESH,
)
from data.class_info import CLASS_NAMES


# -----------------------------------------------------------------------
# Segmentation overlay
# -----------------------------------------------------------------------

def seg_to_rgb(seg_map):
    H, W   = seg_map.shape
    rgb    = np.zeros((H, W, 3), dtype=np.uint8)
    for i in range(len(SEG_COLORS)):
        rgb[seg_map == i] = SEG_COLORS[i]
    return rgb


def render_seg_overlay(frame, seg_map, alpha=0.45):
    seg_rgb = seg_to_rgb(seg_map)
    return cv2.addWeighted(frame, 1 - alpha, seg_rgb, alpha, 0)


# -----------------------------------------------------------------------
# Detection boxes
# -----------------------------------------------------------------------

def render_detection_boxes(frame, detections):
    out  = frame.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX
    for det in detections:
        x1, y1, x2, y2 = det['box']
        cls_id = det['class_id']
        color = tuple(int(v) for v in DET_BOX_COLORS[cls_id])

        cv2.rectangle(out, (x1, y1), (x2, y2), color, 1, cv2.LINE_AA)

        label = f"{det['class_name']} #{det.get('track_id','')}"
        (tw, th), _ = cv2.getTextSize(label, font, 0.32, 1)
        label_y = max(y1 - 2, th + 4)
        cv2.rectangle(out, (x1, label_y - th - 3), (x1 + tw + 4, label_y + 1), color, -1)
        cv2.putText(out, label, (x1 + 2, label_y - 1),
                    font, 0.32, (255, 255, 255), 1, cv2.LINE_AA)
    return out


# -----------------------------------------------------------------------
# Following distance — displayed below each vehicle box
# -----------------------------------------------------------------------

def render_following_distance(frame, detections):
    """
    Shows distance in metres below each vehicle.
    Green > 20m (safe), Orange 10-20m (caution), Red < 10m (danger).
    This is the most immediately understandable safety metric for non-tech viewers.
    """
    font = cv2.FONT_HERSHEY_SIMPLEX
    for det in detections:
        if det.get('class_name') not in ('car', 'truck', 'bus', 'motorcycle'):
            continue
        wz = det.get('world_z', 999)
        if wz > 55 or wz < 2:
            continue

        x1, y1, x2, y2 = det['box']
        cx = (x1 + x2) // 2
        text = f"{wz:.0f}m"

        if wz > 20:
            color = (50, 220, 50)
        elif wz > 10:
            color = (255, 165, 0)
        else:
            color = (255, 50, 50)

        rgb = tuple(int(v) for v in color)

        (tw, th), _ = cv2.getTextSize(text, font, 0.42, 1)
        tx = cx - tw // 2
        ty = y2 + th + 6
        if ty < frame.shape[0] - 2:
            cv2.rectangle(frame, (tx - 2, y2 + 2), (tx + tw + 2, ty + 2), (0, 0, 0), -1)
            cv2.putText(frame, text, (tx, ty), font, 0.42, rgb, 1, cv2.LINE_AA)
    return frame


# -----------------------------------------------------------------------
# Velocity indicator — shows closing/pulling away above each vehicle
# -----------------------------------------------------------------------

def render_velocity_labels(frame, detections):
    """
    Shows approach direction above boxes that have meaningful relative motion.
    Only shown when there is clear approach or departure (threshold avoids
    showing noise from stationary cars as 'moving').
    """
    font = cv2.FONT_HERSHEY_SIMPLEX
    THRESHOLD = 0.6  # world_z units per frame — empirically noise level

    for det in detections:
        vel = det.get('velocity', 0.0)
        if abs(vel) < THRESHOLD:
            continue

        x1, y1, x2, y2 = det['box']
        if vel < -THRESHOLD:
            text  = "<< closing"
            color = (255, 100, 80)
        else:
            text  = ">> away"
            color = (80, 220, 80)

        color = tuple(int(v) for v in color)
        cv2.putText(frame, text, (x1, max(y1 - 16, 8)),
                    font, 0.28, color, 1, cv2.LINE_AA)
    return frame


# -----------------------------------------------------------------------
# Lane position indicator
# -----------------------------------------------------------------------

def render_lane_indicator(frame, lane_status):
    """Small badge in the top-right showing lane alignment."""
    if lane_status in ('NO LANE DATA', None):
        return frame

    font = cv2.FONT_HERSHEY_SIMPLEX
    H, W = frame.shape[:2]

    color = {
        'LANE CENTERED':  (50, 210, 50),
        'DRIFTING LEFT':  (255, 140, 0),
        'DRIFTING RIGHT': (255, 140, 0),
    }.get(lane_status, (150, 150, 150))
    rgb = tuple(int(v) for v in color)

    (tw, th), _ = cv2.getTextSize(lane_status, font, 0.30, 1)
    x = W - tw - 10
    y = 26
    cv2.rectangle(frame, (x - 4, y - th - 4), (x + tw + 4, y + 2), (0, 0, 0), -1)
    cv2.putText(frame, lane_status, (x, y - 1), font, 0.30, rgb, 1, cv2.LINE_AA)
    return frame


# -----------------------------------------------------------------------
# Risk badge — MOVED to bottom-center to avoid Gradio camera icon overlap
# -----------------------------------------------------------------------

def _risk_color(risk):
    if risk < RISK_LOW_THRESH:
        return RISK_LOW_COLOR
    if risk < RISK_HIGH_THRESH:
        return RISK_MED_COLOR
    return RISK_HIGH_COLOR


def render_risk_badge(frame, risk_score):
    H, W = frame.shape[:2]
    color = tuple(int(v) for v in _risk_color(risk_score))

    font  = cv2.FONT_HERSHEY_SIMPLEX

    text = f"RISK  {risk_score:.0f}%"
    (tw, th), _ = cv2.getTextSize(text, font, 0.52, 1)

    x = (W - tw) // 2 - 8
    y = H - 10
    cv2.rectangle(frame, (x - 4, y - th - 6), (x + tw + 12, y + 4), (5, 5, 15), -1)
    cv2.putText(frame, text, (x + 4, y - 2), font, 0.52, color, 1, cv2.LINE_AA)
    return frame


# -----------------------------------------------------------------------
# Scenario tag — top-left
# -----------------------------------------------------------------------

def detect_scenario(seg_map):
    total    = seg_map.size
    road     = (seg_map == 0).sum() / total
    sky      = (seg_map == 10).sum() / total
    persons  = (seg_map == 11).sum()

    if sky < 0.04:
        return "LOW LIGHT"
    if road > 0.45:
        return "HIGHWAY"
    if persons > 400:
        return "PEDESTRIAN ZONE"
    return "URBAN"


def render_scenario_tag(frame, scenario):
    H, W = frame.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), _ = cv2.getTextSize(scenario, font, 0.38, 1)
    cv2.rectangle(frame, (4, 4), (tw + 14, th + 12), (10, 10, 20), -1)
    cv2.putText(frame, scenario, (8, th + 7), font, 0.38, (200, 200, 200), 1, cv2.LINE_AA)
    return frame


# -----------------------------------------------------------------------
# Color legend strip — shows what the segmentation colors mean
# -----------------------------------------------------------------------

def render_legend_strip(frame, seg_map):
    """
    Shows a small color-coded legend for the 5 most common classes in this frame.
    Makes the segmentation immediately readable to non-technical viewers.
    """
    H, W  = frame.shape[:2]
    valid = seg_map[seg_map < len(CLASS_NAMES)]
    if valid.size == 0:
        return frame

    unique, counts = np.unique(valid, return_counts=True)
    top_idx        = np.argsort(counts)[::-1][:5]
    top_classes    = unique[top_idx]

    font  = cv2.FONT_HERSHEY_SIMPLEX
    y     = H - 36
    x     = 6
    for cls_id in top_classes:
        if cls_id >= len(CLASS_NAMES):
            continue
        from visualization.colors import SEG_COLORS
        color = tuple(int(v) for v in SEG_COLORS[cls_id])
        name = CLASS_NAMES[cls_id][:5]

        cv2.rectangle(frame, (x, y), (x + 9, y + 9), color, -1)
        cv2.putText(frame, name, (x + 11, y + 8),
                    font, 0.26, (180, 180, 180), 1, cv2.LINE_AA)
        x += 11 + len(name) * 5 + 8
        if x > W - 55:
            break
    return frame


# -----------------------------------------------------------------------
# Main composition function
# -----------------------------------------------------------------------

def render_camera_frame(rgb, seg_map, detections, uncertainty_map,
                         risk_score, lane_status=None,
                         show_seg=True, seg_alpha=0.45):
    """
    Compose the annotated camera frame.
    Controls have been removed from the public API — the frame always shows
    the full set of overlays. Simplification prevents user confusion.
    """
    frame = rgb.copy()

    if show_seg:
        frame = render_seg_overlay(frame, seg_map, alpha=seg_alpha)

    frame = render_detection_boxes(frame, detections)
    frame = render_following_distance(frame, detections)
    frame = render_velocity_labels(frame, detections)

    scenario = detect_scenario(seg_map)
    frame    = render_scenario_tag(frame, scenario)

    if lane_status and lane_status != 'NO LANE DATA':
        frame = render_lane_indicator(frame, lane_status)

    frame = render_legend_strip(frame, seg_map)
    frame = render_risk_badge(frame, risk_score)

    return frame