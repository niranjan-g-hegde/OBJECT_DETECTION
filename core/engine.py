"""
core/engine.py — Main Execution Loop
=====================================
The frame-by-frame detection/tracking loop that ties all pipeline
stages together. This is the runtime heart of the system.

Interview explanation:
  "The engine module is the main loop — it reads frames, runs inference,
   draws overlays, tracks objects, and saves outputs. Everything else
   feeds into or out of this loop."

Loop flow:
  while True:
    1. Read frame (threaded capture)
    2. Run inference (model.track or model.predict)
    3. Draw boxes + labels + track IDs
    4. Track speed, line crossings, zone intrusion
    5. Draw trails, zone overlay, speed labels
    6. Build per-class counts -> draw HUD
    7. Write frame to video (threaded writer)
    8. Display frame -> handle keyboard input
  On exit:
    9. Save CSV log, analytics chart, session summary
   10. Save best-frame crops and low-confidence logs
"""

from __future__ import annotations

import os
import time
from collections import defaultdict, deque
from datetime import datetime

import cv2
import numpy as np
import pandas as pd

from .analytics import print_summary, save_chart, ts_to_seconds
from .config import FPS_WINDOW, MAX_BEST_FRAMES, OUTPUT_DIR
from .detection import (
    draw_boxes,
    draw_counting_line,
    draw_hud,
    draw_trails,
    draw_zone,
    parse_zone_points,
    point_in_zone,
)


def run_loop(
    cap,
    model,
    colors,
    conf_thresh,
    mode,
    writer=None,
    class_ids=None,
    imgsz: int = 640,
    line_y_ratio: float = 0.6,
    auto_snapshot_classes: set[str] | None = None,
    show_speed: bool = False,
    trail_length: int = 0,
    log_low_conf: bool = False,
    low_conf_threshold: float = 0.15,
    zone_points_str: str = "",
    ppm: float = 0.0,
):
    """
    Shared main loop for both modes.
    MODE 1: model.track() with persist=True  -> ByteTrack tracking
    MODE 2: model.predict()                  -> per-frame detection only
    """
    fps_buffer = deque(maxlen=FPS_WINDOW)
    detection_log = []
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_num = 0
    unique_ids = set()
    unique_ids_by_class = defaultdict(set)
    line_cross_ids = set()
    line_cross_count = 0
    track_history = {}
    track_positions = defaultdict(lambda: deque(maxlen=max(trail_length, 2)))
    line_y_position = None
    auto_snapshot_classes = auto_snapshot_classes or set()
    snapshot_ids = set()
    snapshots_dir = os.path.join(OUTPUT_DIR, "snapshots")
    if auto_snapshot_classes:
        os.makedirs(snapshots_dir, exist_ok=True)
    best_frames = {}
    low_conf_log = []
    zone_pts = None
    zone_initialized = False

    try:
        while True:
            t_frame = time.perf_counter()
            ret, frame = cap.read()
            if not ret:
                if mode == 2:
                    print("\n[INFO] Video finished.")
                break

            frame_num += 1
            if line_y_position is None:
                line_y_position = int(frame.shape[0] * line_y_ratio)

            if not zone_initialized:
                zone_pts = parse_zone_points(zone_points_str, frame.shape[1], frame.shape[0])
                zone_initialized = True
                if zone_pts is not None:
                    print(f"[INFO] Zone polygon: {len(zone_pts)} vertices")

            use_low_conf = log_low_conf and frame_num % 5 == 0
            effective_conf = low_conf_threshold if use_low_conf else conf_thresh

            t_inf = time.perf_counter()
            if mode == 1:
                results = model.track(
                    frame, conf=effective_conf, persist=True,
                    verbose=False, classes=class_ids, imgsz=imgsz,
                )[0]
            else:
                results = model.predict(
                    frame, conf=effective_conf, verbose=False,
                    classes=class_ids, imgsz=imgsz,
                )[0]
            inf_ms = (time.perf_counter() - t_inf) * 1000

            if use_low_conf and results.boxes is not None:
                for box in results.boxes:
                    c = float(box.conf[0])
                    if c < conf_thresh:
                        cid = int(box.cls[0])
                        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                        low_conf_log.append({
                            "frame": frame_num,
                            "timestamp": datetime.now().isoformat(),
                            "class": results.names.get(cid, f"class_{cid}"),
                            "confidence": round(c, 4),
                            "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                        })
                if results.boxes is not None and len(results.boxes):
                    mask = results.boxes.conf >= conf_thresh
                    results.boxes = results.boxes[mask]

            frame, detected = draw_boxes(frame, results, colors, mode)
            if mode == 1 and line_y_position is not None:
                frame = draw_counting_line(frame, line_y_position)

            ts = datetime.now().isoformat()
            for item in detected:
                track_id = item["track_id"]
                speed_px_s = None
                line_crossed = False

                if track_id is not None:
                    unique_ids.add(track_id)
                    unique_ids_by_class[item["class"]].add(track_id)
                    prev = track_history.get(track_id)
                    if prev:
                        dt = max(ts_to_seconds(ts) - prev["timestamp_s"], 1e-6)
                        dx = item["center_x"] - prev["center_x"]
                        dy = item["center_y"] - prev["center_y"]
                        speed_px_s = min(float((dx * dx + dy * dy) ** 0.5 / dt), 1e6)

                        prev_side = prev["center_y"] < line_y_position
                        curr_side = item["center_y"] < line_y_position
                        if prev_side != curr_side and track_id not in line_cross_ids:
                            line_cross_ids.add(track_id)
                            line_cross_count += 1
                            line_crossed = True

                    track_history[track_id] = {
                        "center_x": item["center_x"],
                        "center_y": item["center_y"],
                        "timestamp_s": ts_to_seconds(ts),
                    }

                    if trail_length > 0:
                        track_positions[track_id].append(
                            (item["center_x"], item["center_y"], item["class_id"])
                        )

                    if mode == 1:
                        prev_best = best_frames.get(track_id)
                        should_store = (
                            prev_best is not None
                            or len(best_frames) < MAX_BEST_FRAMES
                        )
                        if should_store and (prev_best is None or item["confidence"] > prev_best["conf"]):
                            x1c = max(0, item["x1"])
                            y1c = max(0, item["y1"])
                            x2c = min(frame.shape[1], item["x2"])
                            y2c = min(frame.shape[0], item["y2"])
                            crop = frame[y1c:y2c, x1c:x2c]
                            if crop.size > 0:
                                best_frames[track_id] = {
                                    "conf": item["confidence"],
                                    "crop": crop.copy(),
                                    "class": item["class"],
                                }

                    if auto_snapshot_classes and item["class"] in auto_snapshot_classes and track_id not in snapshot_ids:
                        snapshot_path = os.path.join(
                            snapshots_dir,
                            f"{item['class'].replace(' ', '_')}_id{track_id}_{timestamp}_{frame_num}.jpg",
                        )
                        if not cv2.imwrite(snapshot_path, frame):
                            print(f"[WARN] Failed to write snapshot: {snapshot_path}")
                        snapshot_ids.add(track_id)

                elif auto_snapshot_classes and item["class"] in auto_snapshot_classes:
                    snapshot_path = os.path.join(
                        snapshots_dir,
                        f"{item['class'].replace(' ', '_')}_frame{frame_num}_{timestamp}.jpg",
                    )
                    if not cv2.imwrite(snapshot_path, frame):
                        print(f"[WARN] Failed to write snapshot: {snapshot_path}")

                item["line_crossed"] = line_crossed
                item["speed_px_s"] = speed_px_s
                in_zone = False
                if zone_pts is not None:
                    in_zone = point_in_zone(item["center_x"], item["center_y"], zone_pts)
                item["zone_inside"] = in_zone

                detection_log.append({
                    "frame": frame_num,
                    "timestamp": ts,
                    "class": item["class"],
                    "confidence": item["confidence"],
                    "track_id": track_id,
                    "center_x": item["center_x"],
                    "center_y": item["center_y"],
                    "line_crossed": line_crossed,
                    "speed_px_s": speed_px_s,
                    "zone_inside": in_zone,
                })

            fps_buffer.append(1.0 / max(time.perf_counter() - t_frame, 1e-6))
            fps = float(np.mean(fps_buffer))

            if mode == 2 and frame_num % 30 == 0 and total_frames > 0:
                pct = frame_num / total_frames * 100
                print(f"\r[INFO] {frame_num}/{total_frames} ({pct:.1f}%)  FPS:{fps:.1f}  Objects:{len(detected)}", end="")

            if show_speed and mode == 1:
                for item in detected:
                    if item["track_id"] is None or item["speed_px_s"] is None:
                        continue
                    if ppm > 0:
                        speed_mps = item["speed_px_s"] / ppm
                        speed_kmh = speed_mps * 3.6
                        speed_text = f"{speed_kmh:.1f}km/h"
                    else:
                        speed_text = f"{item['speed_px_s']:.0f}px/s"
                    cv2.putText(
                        frame, speed_text,
                        (item["x1"], max(15, item["y1"] - 24)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA,
                    )

            stats = None
            if mode == 1:
                stats = {
                    "unique_ids": len(unique_ids),
                    "line_cross_count": line_cross_count,
                }

            if trail_length > 0 and mode == 1:
                frame = draw_trails(frame, track_positions, colors, model.names)

            if zone_pts is not None:
                zone_count = sum(1 for d in detected if d.get("zone_inside"))
                frame = draw_zone(frame, zone_pts, zone_count)

            class_counts = {}
            for item in detected:
                class_counts[item["class"]] = class_counts.get(item["class"], 0) + 1

            frame = draw_hud(frame, fps, inf_ms, len(detected), conf_thresh, mode, stats=stats, class_counts=class_counts)

            if writer:
                writer.write(frame)

            cv2.imshow(f"YOLOv8 -- Mode {mode} (Q to quit)", frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord("s"):
                snap = os.path.join(OUTPUT_DIR, "snapshots", f"snapshot_{timestamp}.jpg")
                if cv2.imwrite(snap, frame):
                    print(f"\n[INFO] Snapshot -> {snap}")
                else:
                    print(f"\n[WARN] Failed to write snapshot: {snap}")
            elif key == ord("g"):
                save_chart(pd.DataFrame(detection_log),
                           os.path.join(OUTPUT_DIR, "charts", f"chart_{timestamp}.png"))
            elif key in (ord("+"), ord("=")):
                conf_thresh = min(0.95, round(conf_thresh + 0.05, 2))
                print(f"\n[INFO] Conf -> {conf_thresh:.2f}")
            elif key == ord("-"):
                conf_thresh = max(0.05, round(conf_thresh - 0.05, 2))
                print(f"\n[INFO] Conf -> {conf_thresh:.2f}")
    finally:
        cap.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()

    if detection_log:
        df = pd.DataFrame(detection_log)
        csv_path = os.path.join(OUTPUT_DIR, "logs", f"detection_log_{timestamp}.csv")
        try:
            df.to_csv(csv_path, index=False)
            print(f"\n[INFO] Log saved -> {csv_path}")
        except OSError as e:
            print(f"\n[WARN] Failed to save CSV log: {e}")
        save_chart(df, os.path.join(OUTPUT_DIR, "charts", f"detection_chart_{timestamp}.png"))
        print_summary(df)
        if mode == 1:
            print(f"[INFO] Unique tracked IDs -> {len(unique_ids)}")
            print(f"[INFO] Line crossings     -> {line_cross_count}")
            if unique_ids_by_class:
                print("[INFO] Unique IDs by class:")
                for class_name, ids in sorted(unique_ids_by_class.items()):
                    print(f"       {class_name}: {len(ids)}")

    if best_frames:
        best_dir = os.path.join(OUTPUT_DIR, "best_frames", f"session_{timestamp}")
        os.makedirs(best_dir, exist_ok=True)
        saved = 0
        for tid, info in best_frames.items():
            fname = f"id{tid}_{info['class'].replace(' ', '_')}_conf{info['conf']:.2f}.jpg"
            if cv2.imwrite(os.path.join(best_dir, fname), info["crop"]):
                saved += 1
        print(f"[INFO] Best-frame crops saved -> {best_dir}/ ({saved}/{len(best_frames)} objects)")

    if low_conf_log:
        lc_path = os.path.join(OUTPUT_DIR, "logs", f"low_conf_log_{timestamp}.csv")
        try:
            pd.DataFrame(low_conf_log).to_csv(lc_path, index=False)
            print(f"[INFO] Low-confidence log saved -> {lc_path} ({len(low_conf_log)} borderline detections)")
        except OSError as e:
            print(f"[WARN] Failed to save low-conf log: {e}")
