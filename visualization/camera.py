import cv2
import numpy as np
from visualization.colors import SEG_COLORS, DET_BOX_COLORS, FCW_COLORS, RANGE_LABEL_COLOR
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
    """Class colours over the frame; pixels with no class (the ego zone,
    geometry.EGO_ZONE_LABEL) are left as they are."""
    seg_rgb = seg_to_rgb(seg_map)
    out = cv2.addWeighted(frame, 1 - alpha, seg_rgb, alpha, 0)
    unlabelled = seg_map >= len(SEG_COLORS)
    out[unlabelled] = frame[unlabelled]
    return out


# -----------------------------------------------------------------------
# Detection boxes
# -----------------------------------------------------------------------

def _overlaps(rect, placed):
    return any(rect[0] < r[2] and r[0] < rect[2] and rect[1] < r[3] and r[1] < rect[3]
               for r in placed)


def _label_order(detections, fcw):
    """The warning's object first, then nearest first: who keeps a label when
    labels would overlap."""
    threat_id = fcw.get('track_id') if fcw else None
    return sorted(detections, key=lambda d: (threat_id is None or d.get('track_id') != threat_id,
                                             d.get('world_z', 999)))


def detection_tags(detections, fcw=None):
    """
    [(rect, text, colour)]: a 'car #12' tag above each box, placed in
    `_label_order`. A tag that would overlap a placed one shrinks to '#12', and
    is left out if that overlaps too (a row of parked cars otherwise prints
    one smudge).
    """
    font, scale = cv2.FONT_HERSHEY_SIMPLEX, 0.32
    tags = []
    for det in _label_order(detections, fcw):
        x1, y1 = det['box'][:2]
        color = tuple(int(v) for v in DET_BOX_COLORS[det['class_id']])
        tid = det.get('track_id')
        options = [f"{det['class_name']} #{tid}", f"#{tid}"] if tid is not None else [det['class_name']]
        for text in options:
            (tw, th), _ = cv2.getTextSize(text, font, scale, 1)
            label_y = max(y1 - 2, th + 4)
            rect = (x1, label_y - th - 3, x1 + tw + 4, label_y + 1)
            if not _overlaps(rect, [r for r, _, _ in tags]):
                tags.append((rect, text, color))
                break
    return tags


def render_detection_boxes(frame, detections, fcw=None):
    out = frame.copy()
    for det in detections:
        x1, y1, x2, y2 = det['box']
        cv2.rectangle(out, (x1, y1), (x2, y2), tuple(int(v) for v in DET_BOX_COLORS[det['class_id']]),
                      1, cv2.LINE_AA)
    for (rx1, ry1, rx2, ry2), text, color in detection_tags(detections, fcw):
        cv2.rectangle(out, (rx1, ry1), (rx2, ry2), color, -1)
        cv2.putText(out, text, (rx1 + 2, ry2 - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (255, 255, 255), 1,
                    cv2.LINE_AA)
    return out


# -----------------------------------------------------------------------
# Range — displayed below each vehicle box
# -----------------------------------------------------------------------

def _range_text(z, interval, is_bound=False):
    """'24m', '24m (19-31)', or '<4m' for an upper bound (no visible ground contact)."""
    if is_bound:
        return f"<{z:.0f}m"
    return f"{z:.0f}m ({interval[0]:.0f}-{interval[1]:.0f})" if interval else f"{z:.0f}m"


def render_range_labels(frame, detections, fcw=None):
    """
    Range in metres below each vehicle, in a neutral colour: distance alone
    says nothing about danger. The object the collision warning is about gets
    the warning level's colour and, when the FOV is known, its 90% interval.
    Labels are placed the warning's object first, then nearest first, and one
    that would overlap a placed label is left out (queues of cars otherwise
    print over each other).
    """
    font, scale = cv2.FONT_HERSHEY_SIMPLEX, 0.42
    threat_id = fcw.get('track_id') if fcw else None
    is_threat = lambda d: threat_id is not None and d.get('track_id') == threat_id
    placed = []                                    # (rect, text, colour)
    for det in _label_order(detections, fcw):
        threat = is_threat(det)
        if det.get('class_name') not in ('car', 'truck', 'bus', 'motorcycle') and not threat:
            continue
        wz = det.get('world_z', 999)
        if wz > 55 or wz < 2:
            continue
        bound = bool(det.get('range_is_bound'))
        if threat:
            text, color = _range_text(wz, det.get('range_interval_m'), bound), FCW_COLORS[fcw['level']]
        else:
            text, color = _range_text(wz, None, bound), RANGE_LABEL_COLOR
        x1, y1, x2, y2 = det['box']
        (tw, th), _ = cv2.getTextSize(text, font, scale, 1)
        tx, ty = (x1 + x2) // 2 - tw // 2, y2 + th + 6
        rect = (tx - 2, y2 + 2, tx + tw + 2, ty + 2)
        if ty >= frame.shape[0] - 2 or _overlaps(rect, [r for r, _, _ in placed]):
            continue
        placed.append((rect, text, tuple(int(v) for v in color)))
    for (rx1, ry1, rx2, ry2), text, rgb in placed:
        cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), (0, 0, 0), -1)
        cv2.putText(frame, text, (rx1 + 2, ry2 - 2), font, scale, rgb, 1, cv2.LINE_AA)
    return frame


# -----------------------------------------------------------------------
# Forward-collision warning badge, bottom centre (clear of Gradio's icons)
# -----------------------------------------------------------------------

def fcw_badge_text(fcw):
    """'WARNING  TTC 2.1 s  car 12m (10-14)'; 'CLEAR  lead car 24m'; 'CLEAR'."""
    level = fcw['level']
    parts = [level.upper()]
    if fcw.get('ttc_s') is not None and level != 'clear':
        parts.append(f"TTC {fcw['ttc_s']:.1f} s")
    if fcw.get('range_m') is not None:
        lead = (f"{fcw.get('class_name') or 'object'} "
                f"{_range_text(fcw['range_m'], fcw.get('range_interval_m'), fcw.get('range_is_bound'))}")
        parts.append(lead if level != 'clear' else f"lead {lead}")
    return "  ".join(parts)


def render_fcw_badge(frame, fcw):
    H, W = frame.shape[:2]
    color = tuple(int(v) for v in FCW_COLORS[fcw['level']])
    font  = cv2.FONT_HERSHEY_SIMPLEX
    if fcw['level'] == 'warning':                       # frame the whole view in red
        cv2.rectangle(frame, (1, 1), (W - 2, H - 2), color, 3)

    text = fcw_badge_text(fcw)
    (tw, th), _ = cv2.getTextSize(text, font, 0.45, 1)
    x = max(4, (W - tw) // 2 - 8)
    y = H - 10
    cv2.rectangle(frame, (x - 4, y - th - 6), (x + tw + 12, y + 4), (5, 5, 15), -1)
    cv2.putText(frame, text, (x + 4, y - 2), font, 0.45, color, 1, cv2.LINE_AA)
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
                         fcw, show_seg=True, seg_alpha=0.45):
    """
    Compose the annotated camera frame.
    Controls have been removed from the public API — the frame always shows
    the full set of overlays. Simplification prevents user confusion.
    """
    frame = rgb.copy()

    if show_seg:
        frame = render_seg_overlay(frame, seg_map, alpha=seg_alpha)

    frame = render_detection_boxes(frame, detections, fcw)
    frame = render_range_labels(frame, detections, fcw)

    frame = render_legend_strip(frame, seg_map)
    frame = render_fcw_badge(frame, fcw)

    return frame