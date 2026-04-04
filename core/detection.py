"""
core/detection.py — Detection Pipeline (Drawing, Zones, Classes)
================================================================
All visual pipeline functions: class resolution, bounding boxes, HUD,
counting line, polygon zones, and motion trails.

Interview explanation:
  "This module handles everything visual — from resolving which classes
   to detect, to drawing boxes, HUD overlays, zone intrusion detection,
   and motion trails. It's the core CV pipeline."
"""

from __future__ import annotations

import cv2
import numpy as np

from .config import CLASS_ALIASES, CLASS_PRESETS


# ── Class Resolution ─────────────────────────────────────────────────────────
# Converts user-friendly class names (--classes "person,mobile") or presets
# (--preset everyday) into COCO integer class IDs that YOLOv8 understands.
# Also handles aliases: "mobile" → "cell phone", "bike" → "bicycle", etc.

def resolve_class_ids(model, classes_arg: str | None, preset: str | None):
    """
    Convert user-friendly class names into COCO class IDs.

    Examples:
      --classes "person,mobile,bottle"
      --preset everyday

    Returns:
      class_ids   -- list[int] or None (None = detect all 80 classes)
      warnings    -- list[str] of unsupported class names
    """
    requested = []

    # Collect class names from preset and/or explicit --classes arg
    if preset:
        requested.extend(CLASS_PRESETS[preset])

    if classes_arg:
        requested.extend([item.strip().lower() for item in classes_arg.split(",") if item.strip()])

    if not requested:
        return None, []  # None means "detect all COCO classes"

    # Map each name to its integer ID in the model's class list
    normalized_to_id = {name.lower(): idx for idx, name in model.names.items()}
    class_ids = []
    warnings = []

    for raw_name in requested:
        name = CLASS_ALIASES.get(raw_name, raw_name)  # resolve aliases first
        class_id = normalized_to_id.get(name)
        if class_id is None:
            warnings.append(raw_name)  # name not in COCO — warn user
            continue
        if class_id not in class_ids:
            class_ids.append(class_id)

    return class_ids or None, warnings


def resolve_class_names(model, classes_arg: str | None):
    """Resolve a comma-separated class string into canonical COCO class names."""
    if not classes_arg:
        return set(), []

    normalized_names = {name.lower(): name for _, name in model.names.items()}
    resolved = set()
    warnings = []

    for raw_name in [item.strip().lower() for item in classes_arg.split(",") if item.strip()]:
        name = CLASS_ALIASES.get(raw_name, raw_name)
        canonical = normalized_names.get(name)
        if canonical is None:
            warnings.append(raw_name)
            continue
        resolved.add(canonical)

    return resolved, warnings


# ── Drawing Functions ────────────────────────────────────────────────────────
# All OpenCV drawing happens here: bounding boxes, text labels, HUD overlay.
# Each function takes a frame (numpy array) and returns the modified frame.

def draw_boxes(frame: np.ndarray, results, colors: list, mode: int):
    """
    Draw bounding boxes on the frame.
    MODE 1 (tracking): label = "ID:3  person  0.91"
    MODE 2 (detection): label = "person  0.91"

    Returns (frame, detected) where detected is a list of detection dicts.
    """
    detected = []
    font = cv2.FONT_HERSHEY_SIMPLEX

    if results.boxes is None or len(results.boxes) == 0:
        return frame, detected

    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        conf = float(box.conf[0])
        class_id = int(box.cls[0])
        label = results.names.get(class_id, f"class_{class_id}")
        color = colors[class_id % len(colors)]
        track_id = int(box.id[0]) if mode == 1 and box.id is not None else None
        center_x = int((x1 + x2) / 2)
        center_y = int((y1 + y2) / 2)

        if track_id is not None:
            text = f"ID:{track_id}  {label}  {conf:.2f}"
        else:
            text = f"{label}  {conf:.2f}"

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        (tw, th), _ = cv2.getTextSize(text, font, 0.55, 1)
        cv2.rectangle(frame, (x1, y1 - th - 10), (x1 + tw + 6, y1), color, -1)
        cv2.putText(frame, text, (x1 + 3, y1 - 4), font, 0.55, (0, 0, 0), 1, cv2.LINE_AA)

        detected.append({
            "class": label,
            "class_id": class_id,
            "confidence": conf,
            "track_id": track_id,
            "center_x": center_x,
            "center_y": center_y,
            "x1": x1, "y1": y1, "x2": x2, "y2": y2,
        })

    return frame, detected


def draw_hud(frame, fps: float, inf_ms: float, n_objects: int, conf_thresh: float,
             mode: int, stats: dict | None = None, class_counts: dict | None = None):
    """
    Draw a HUD (Heads-Up Display) in the top-left corner.
    Shows mode, FPS, inference time, confidence threshold, object count.
    Optionally draws a class-wise counter panel in the top-right corner.
    """
    overlay = frame.copy()
    hud_height = 170 if stats else 130
    cv2.rectangle(overlay, (0, 0), (320, hud_height), (0, 0, 0), -1)

    if class_counts:
        w = frame.shape[1]
        panel_w = 200
        line_h = 22
        panel_h = 30 + len(class_counts) * line_h
        cv2.rectangle(overlay, (w - panel_w, 0), (w, panel_h), (0, 0, 0), -1)

    cv2.addWeighted(overlay, 0.45, frame, 0.55, 0, frame)

    mode_text = "MODE 1: Webcam + Tracking" if mode == 1 else "MODE 2: Video Detection"
    h = frame.shape[0]
    f = cv2.FONT_HERSHEY_SIMPLEX

    cv2.putText(frame, mode_text,                     (10, 20),   f, 0.5,  (100, 255, 100), 1)
    cv2.putText(frame, f"FPS:         {fps:5.1f}",    (10, 44),   f, 0.6,  (0, 255, 0),     2)
    cv2.putText(frame, f"Inference:   {inf_ms:5.1f} ms", (10, 68), f, 0.55, (0, 255, 255),   1)
    cv2.putText(frame, f"Conf thresh: {conf_thresh:.2f}", (10, 92), f, 0.55, (255, 255, 0),  1)
    cv2.putText(frame, f"Objects:     {n_objects}",   (10, 116),  f, 0.55, (255, 100, 100), 1)
    if stats:
        cv2.putText(frame, f"Unique IDs:  {stats['unique_ids']}", (10, 140), f, 0.55, (255, 180, 0), 1)
        cv2.putText(frame, f"Line count:  {stats['line_cross_count']}", (10, 164), f, 0.55, (180, 255, 180), 1)

    if class_counts:
        w = frame.shape[1]
        panel_w = 200
        line_h = 22
        cv2.putText(frame, "Class Counts", (w - panel_w + 8, 18), f, 0.5, (180, 220, 255), 1)
        for i, (cls_name, cnt) in enumerate(sorted(class_counts.items(), key=lambda x: -x[1])):
            y_pos = 38 + i * line_h
            cv2.putText(frame, f"{cls_name}: {cnt}", (w - panel_w + 8, y_pos), f, 0.48, (255, 255, 255), 1)

    cv2.putText(frame, "Q:quit  S:snap  G:chart  +/-:conf",
                (10, h - 10), f, 0.42, (200, 200, 200), 1)
    return frame


def draw_counting_line(frame, y_position: int):
    """Draw the virtual ROI line used for line-crossing analytics."""
    cv2.line(frame, (0, y_position), (frame.shape[1], y_position), (255, 180, 0), 2)
    cv2.putText(frame, "ROI / Count Line", (10, max(20, y_position - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 180, 0), 1)
    return frame


# ── Polygon Zone Intrusion ───────────────────────────────────────────────────
# Zone intrusion detection: user defines a polygon region on the frame.
# Any object whose center falls inside the polygon is counted as "in zone".
# Uses OpenCV's pointPolygonTest (ray-casting algorithm under the hood).

def parse_zone_points(zone_str: str, frame_w: int, frame_h: int) -> np.ndarray | None:
    """
    Parse a zone polygon from CLI string into absolute pixel coordinates.
    Accepts fractional (0.0-1.0) or absolute coordinates.
    Returns np.ndarray of shape (N, 2) or None if invalid.
    """
    if not zone_str or not zone_str.strip():
        return None

    points = []
    for pair in zone_str.strip().split():
        parts = pair.split(",")
        if len(parts) != 2:
            continue
        try:
            x, y = float(parts[0]), float(parts[1])
        except ValueError:
            continue
        if x <= 1.0:
            x *= frame_w
        if y <= 1.0:
            y *= frame_h
        points.append([int(x), int(y)])

    if len(points) < 3:
        return None
    return np.array(points, dtype=np.int32)


def draw_zone(frame: np.ndarray, zone_pts: np.ndarray, zone_count: int):
    """Draw the polygon zone as a semi-transparent overlay with object count."""
    overlay = frame.copy()
    cv2.fillPoly(overlay, [zone_pts], (0, 120, 255))
    cv2.addWeighted(overlay, 0.2, frame, 0.8, 0, frame)
    cv2.polylines(frame, [zone_pts], isClosed=True, color=(0, 180, 255), thickness=2)

    cx = int(zone_pts[:, 0].mean())
    cy = int(zone_pts[:, 1].min()) - 10
    cv2.putText(frame, f"ZONE: {zone_count} inside",
                (max(5, cx - 60), max(20, cy)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 2)
    return frame


def point_in_zone(cx: int, cy: int, zone_pts: np.ndarray) -> bool:
    """Check if a point (object center) is inside the polygon zone."""
    return cv2.pointPolygonTest(zone_pts.astype(np.float32), (float(cx), float(cy)), False) >= 0


# ── Motion Trails ────────────────────────────────────────────────────────────
# Draws fading polylines connecting recent center positions per tracked object.
# Older segments are thinner and dimmer, newest segments are thick and bright.
# This gives a visual "tail" showing where each object has been.

def draw_trails(frame: np.ndarray, track_positions: dict, colors: list, names: dict):
    """
    Draw fading motion trails for tracked objects.
    Each trail is a polyline connecting recent center positions,
    graduating from thin/dim (oldest) to thick/bright (newest).
    """
    for track_id, points in track_positions.items():
        if len(points) < 2:
            continue
        pts = [(p[0], p[1]) for p in points]
        class_id = points[-1][2]
        base_color = colors[class_id % len(colors)]

        n = len(pts)
        for i in range(1, n):
            alpha = i / n
            thickness = max(1, int(alpha * 4))
            color = tuple(int(c * (0.3 + 0.7 * alpha)) for c in base_color)
            cv2.line(frame, pts[i - 1], pts[i], color, thickness, cv2.LINE_AA)

    return frame
