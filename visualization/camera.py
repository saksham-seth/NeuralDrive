import cv2
import numpy as np
from visualization.colors import (
    SEG_COLORS, DET_BOX_COLORS,
    RISK_LOW_COLOR, RISK_MED_COLOR, RISK_HIGH_COLOR,
    RISK_LOW_THRESH, RISK_HIGH_THRESH,
)
from data.class_info import CLASS_NAMES


def seg_to_rgb(seg_map):
    """
    Convert (H, W) int64 class map to (H, W, 3) uint8 colour image.
    Pixels with value 255 (ignore) become black.
    """
    H, W = seg_map.shape
    rgb  = np.zeros((H, W, 3), dtype=np.uint8)
    for cls_id in range(len(SEG_COLORS)):
        rgb[seg_map == cls_id] = SEG_COLORS[cls_id]
    return rgb


def render_seg_overlay(rgb_frame, seg_map, alpha=0.45):
    """
    Blend segmentation colours into the camera frame.
    alpha controls how strong the overlay is (0 = invisible, 1 = full colour).
    """
    seg_rgb = seg_to_rgb(seg_map)
    blended = cv2.addWeighted(rgb_frame, 1 - alpha, seg_rgb, alpha, 0)
    return blended


def render_uncertainty_overlay(frame, uncertainty_map, threshold=0.25):
    """
    Tint pixels red where model uncertainty is above threshold.
    The intensity of the tint is proportional to the uncertainty value.
    """
    if uncertainty_map is None:
        return frame

    out     = frame.copy().astype(np.float32)
    unc     = np.clip(uncertainty_map, 0, 1)
    mask    = unc > threshold
    strength = unc * 0.65   # max 65% red tint

    # Reduce green and blue channels, boost red channel in uncertain areas
    for c, factor in enumerate([1.4, 0.5, 0.5]):   # R, G, B
        ch = out[:, :, c]
        out[:, :, c] = np.where(
            mask,
            np.clip(ch * (1 - strength) + (255 if c == 0 else 0) * strength, 0, 255),
            ch
        )

    return out.clip(0, 255).astype(np.uint8)


def render_detection_boxes(frame, detections, conf_threshold=0.35):
    """
    Draw bounding boxes for detected objects.
    Each box gets the class colour, a label showing class + track ID,
    and the confidence score.
    """
    out = frame.copy()
    for det in detections:
        if det['confidence'] < conf_threshold:
            continue

        x1, y1, x2, y2 = det['box']
        cls_id  = det['class_id']
        color   = DET_BOX_COLORS[cls_id]
        bgr     = (color[2], color[1], color[0])   # OpenCV uses BGR

        # Box outline
        cv2.rectangle(out, (x1, y1), (x2, y2), bgr, 1)

        # Label text
        tid   = det.get('track_id', '?')
        label = f"{det['class_name']} #{tid}"
        conf  = f"{det['confidence']:.2f}"

        font       = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.32
        thickness  = 1

        (tw, th), _ = cv2.getTextSize(label, font, font_scale, thickness)

        # Filled background rectangle for label
        label_y = max(y1 - 2, th + 4)
        cv2.rectangle(out, (x1, label_y - th - 3), (x1 + tw + 4, label_y + 1), bgr, -1)
        cv2.putText(out, label, (x1 + 2, label_y - 1), font, font_scale, (255, 255, 255), thickness)

    return out


def _risk_color(risk_score):
    if risk_score < RISK_LOW_THRESH:
        return RISK_LOW_COLOR
    if risk_score < RISK_HIGH_THRESH:
        return RISK_MED_COLOR
    return RISK_HIGH_COLOR


def render_risk_badge(frame, risk_score, scenario='URBAN'):
    """
    Overlay a small risk score indicator and scenario tag on the frame.
    Top-left: risk percentage with colour coding.
    Top-right: scenario tag.
    """
    out   = frame.copy()
    color = _risk_color(risk_score)
    bgr   = (color[2], color[1], color[0])
    font  = cv2.FONT_HERSHEY_SIMPLEX

    # Risk score
    risk_text = f"RISK  {risk_score:.0f}%"
    cv2.rectangle(out, (4, 4), (115, 24), (20, 20, 20), -1)
    cv2.putText(out, risk_text, (8, 19), font, 0.45, bgr, 1)

    # Scenario tag (top right)
    (tw, _), _ = cv2.getTextSize(scenario, font, 0.38, 1)
    W = out.shape[1]
    cv2.rectangle(out, (W - tw - 12, 4), (W - 4, 24), (20, 20, 20), -1)
    cv2.putText(out, scenario, (W - tw - 8, 19), font, 0.38, (200, 200, 200), 1)

    return out


def detect_scenario(seg_map):
    """
    Infer the rough driving scenario from the segmentation map.
    Simple heuristic: sky ratio, road ratio, person count.
    """
    total   = seg_map.size
    road    = (seg_map == 0).sum() / total
    sky     = (seg_map == 10).sum() / total
    persons = (seg_map == 11).sum()

    if sky < 0.04:
        return "LOW LIGHT"
    if road > 0.45:
        return "HIGHWAY"
    if persons > 400:
        return "PEDESTRIAN ZONE"
    return "URBAN"


def render_camera_frame(rgb, seg_map, detections, uncertainty_map,
                         risk_score,
                         show_seg=True,
                         show_det=True,
                         show_unc=False,
                         seg_alpha=0.45,
                         conf_threshold=0.35):
    """
    Compose the full annotated camera frame.
    All overlays are applied in order:
    1. Segmentation (lowest layer)
    2. Uncertainty heatmap
    3. Detection boxes (on top so they are always readable)
    4. Risk badge and scenario tag
    """
    frame = rgb.copy()

    if show_seg:
        frame = render_seg_overlay(frame, seg_map, alpha=seg_alpha)

    if show_unc and uncertainty_map is not None:
        frame = render_uncertainty_overlay(frame, uncertainty_map)

    if show_det:
        frame = render_detection_boxes(frame, detections, conf_threshold)

    scenario = detect_scenario(seg_map)
    frame    = render_risk_badge(frame, risk_score, scenario)

    return frame