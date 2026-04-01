#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Real-Time Object Detection: YOLOv3 + YOLOv8
=============================================
Supports both YOLOv3 (OpenCV DNN) and YOLOv8 (Ultralytics).
Switch with:  python script.py --model yolov8

Demonstrates:
  - OpenCV DNN inference pipeline (YOLOv3)
  - Ultralytics YOLOv8 inference pipeline
  - NumPy for numerical operations and stats
  - Pandas for structured detection logging + CSV export
  - Matplotlib for detection statistics charts
  - Modular, production-style code structure
  - GPU/CPU backend selection
  - FPS + inference-time monitoring
  - Configurable confidence threshold (keyboard +/-)
  - Webcam and video-file support via argparse
  - Snapshot saving, NMS post-processing

Usage:
  python script.py                        # YOLOv3, webcam
  python script.py --model yolov8         # YOLOv8n, webcam
  python script.py --source video.mp4     # run on video file
  python script.py --model yolov8 --gpu   # YOLOv8 with GPU

Controls (while window is open):
  Q / ESC  -- quit
  S        -- save snapshot
  G        -- save detection stats chart
  +  /  =  -- raise confidence threshold by 0.05
  -        -- lower confidence threshold by 0.05
"""

import argparse
import os
import time
from collections import defaultdict, deque
from datetime import datetime

import cv2
import matplotlib
matplotlib.use("Agg")          # non-interactive backend (safe for all platforms)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR = r"C:\Users\niran\OBJECT_DETECTION"
WEIGHTS  = os.path.join(BASE_DIR, "yolov3.weights")
CONFIG   = os.path.join(BASE_DIR, "yolov3.cfg")
NAMES    = os.path.join(BASE_DIR, "coco.names")

# ── Defaults ───────────────────────────────────────────────────────────────────
INPUT_SIZE     = (416, 416)   # YOLO input resolution (multiple of 32)
NMS_THRESHOLD  = 0.4          # Non-Maximum Suppression IOU threshold
DEFAULT_CONF   = 0.5          # Confidence threshold


# ── Model loading ──────────────────────────────────────────────────────────────
def load_model(weights: str, config: str, names: str, use_gpu: bool = False):
    """
    Load YOLOv3 via OpenCV DNN module.
    Optionally uses CUDA backend if a compatible GPU is present.
    Returns net, class list, output layer names, and per-class colours.
    """
    net = cv2.dnn.readNet(weights, config)

    if use_gpu:
        net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
        net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)
        print("[INFO] Using CUDA backend")
    else:
        net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        print("[INFO] Using CPU backend")

    with open(names) as f:
        classes = [line.strip() for line in f.readlines()]

    layer_names   = net.getLayerNames()
    output_layers = [layer_names[i - 1] for i in net.getUnconnectedOutLayers()]

    # Fixed seed so colours are reproducible across runs
    rng    = np.random.default_rng(42)
    colors = rng.integers(50, 255, size=(len(classes), 3)).tolist()

    print(f"[INFO] Model loaded — {len(classes)} classes")
    return net, classes, output_layers, colors


# ── Pre-processing ─────────────────────────────────────────────────────────────
def preprocess(frame: np.ndarray) -> np.ndarray:
    """
    Convert frame to a normalised blob suitable for YOLOv3.
    Normalisation: pixel values → [0, 1] (dividing by 255).
    swapRB=True converts BGR (OpenCV default) → RGB.
    """
    return cv2.dnn.blobFromImage(
        frame, 1 / 255.0, INPUT_SIZE, swapRB=True, crop=False
    )


# ── Inference ──────────────────────────────────────────────────────────────────
def run_inference(net, blob: np.ndarray, output_layers: list):
    """Forward pass through the network. Returns raw detections + wall-clock time."""
    net.setInput(blob)
    t0   = time.perf_counter()
    outs = net.forward(output_layers)
    return outs, time.perf_counter() - t0


# ── Post-processing (decode + NMS) ─────────────────────────────────────────────
def postprocess(outs, frame_shape, conf_thresh: float):
    """
    Decode YOLO outputs → bounding boxes, then apply Non-Maximum Suppression.
    NMS removes duplicate boxes for the same object (key concept in object detection).
    Returns filtered boxes, confidences, class IDs, and NMS indices.
    """
    h, w = frame_shape[:2]
    boxes, confidences, class_ids = [], [], []

    for out in outs:
        for detection in out:
            scores    = detection[5:]
            class_id  = int(np.argmax(scores))
            confidence = float(scores[class_id])

            if confidence > conf_thresh:
                cx = int(detection[0] * w)
                cy = int(detection[1] * h)
                bw = int(detection[2] * w)
                bh = int(detection[3] * h)
                x  = cx - bw // 2
                y  = cy - bh // 2

                boxes.append([x, y, bw, bh])
                confidences.append(confidence)
                class_ids.append(class_id)

    # NMS — suppresses overlapping boxes, keeping only the most confident one
    indexes = cv2.dnn.NMSBoxes(boxes, confidences, conf_thresh, NMS_THRESHOLD)
    return boxes, confidences, class_ids, indexes


# ── Drawing ────────────────────────────────────────────────────────────────────
def draw_detections(frame, boxes, confidences, class_ids, indexes, classes, colors):
    """Draw bounding boxes with semi-transparent label backgrounds."""
    font     = cv2.FONT_HERSHEY_SIMPLEX
    detected = []

    for i in range(len(boxes)):
        if i not in indexes:
            continue

        x, y, bw, bh = boxes[i]
        label  = classes[class_ids[i]]
        conf   = confidences[i]
        color  = colors[class_ids[i]]
        text   = f"{label}  {conf:.2f}"

        # Bounding box
        cv2.rectangle(frame, (x, y), (x + bw, y + bh), color, 2)

        # Label background (filled rectangle behind text)
        (tw, th), _ = cv2.getTextSize(text, font, 0.55, 1)
        cv2.rectangle(frame, (x, y - th - 10), (x + tw + 6, y), color, -1)
        cv2.putText(frame, text, (x + 3, y - 4), font, 0.55, (0, 0, 0), 1, cv2.LINE_AA)

        detected.append((label, conf))

    return frame, detected


# ── HUD overlay ────────────────────────────────────────────────────────────────
def draw_hud(frame, fps: float, inference_ms: float, total_objects: int, conf_thresh: float):
    """
    Semi-transparent HUD showing real-time performance metrics.
    FPS and inference time are key indicators of model efficiency.
    """
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (270, 120), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.45, frame, 0.55, 0, frame)

    h = frame.shape[0]
    cv2.putText(frame, f"FPS:        {fps:5.1f}",          (10, 22),  cv2.FONT_HERSHEY_SIMPLEX, 0.6,  (0, 255,   0), 2)
    cv2.putText(frame, f"Inference:  {inference_ms:5.1f} ms", (10, 46),  cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
    cv2.putText(frame, f"Conf thresh:{conf_thresh:.2f}",    (10, 70),  cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255,  0), 1)
    cv2.putText(frame, f"Objects:    {total_objects}",      (10, 94),  cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 100, 100), 1)
    cv2.putText(frame, "Q:quit  S:snap  G:chart  +/-:conf", (10, h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1)
    return frame


# ── Analytics ──────────────────────────────────────────────────────────────────
def save_chart(df: pd.DataFrame, path: str):
    """
    Use Matplotlib to produce a two-panel analytics chart:
      Left  — bar chart of top-10 most detected classes
      Right — histogram of confidence score distribution
    Useful for understanding model behaviour and dataset bias.
    """
    if df.empty:
        print("[WARN] No detections to chart.")
        return

    counts = df["class"].value_counts().head(10)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("YOLOv3 Detection Analytics", fontsize=15, fontweight="bold")

    # Bar chart
    axes[0].bar(counts.index, counts.values, color=plt.cm.tab10.colors[: len(counts)])
    axes[0].set_title("Top Detected Classes")
    axes[0].set_xlabel("Class")
    axes[0].set_ylabel("Count")
    axes[0].tick_params(axis="x", rotation=30)

    # Confidence histogram
    axes[1].hist(df["confidence"].values, bins=20, color="steelblue", edgecolor="black")
    axes[1].set_title("Confidence Score Distribution")
    axes[1].set_xlabel("Confidence")
    axes[1].set_ylabel("Frequency")

    plt.tight_layout()
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"[INFO] Chart saved -> {path}")


def print_summary(df: pd.DataFrame):
    """Print a Pandas-powered session summary to the console."""
    if df.empty:
        print("[INFO] No detections recorded this session.")
        return

    print("\n" + "=" * 50)
    print("  SESSION SUMMARY")
    print("=" * 50)
    print(f"  Total detections : {len(df)}")
    print(f"  Unique classes   : {df['class'].nunique()}")
    print(f"  Mean confidence  : {df['confidence'].mean():.3f}")
    print(f"  Max confidence   : {df['confidence'].max():.3f}")
    print("\n  Top detected objects:")
    print(df["class"].value_counts().head(10).to_string(header=False))
    print("=" * 50 + "\n")


# ── Main ───────────────────────────────────────────────────────────────────────
# ── YOLOv8 support (Ultralytics) ──────────────────────────────────────────────

def run_yolov8(frame: np.ndarray, model, conf_thresh: float, classes, colors):
    """
    Run inference using Ultralytics YOLOv8.
    YOLOv8 is the current state-of-the-art YOLO — faster, more accurate,
    supports detection, segmentation, pose, and classification in one library.
    Returns annotated frame and list of (label, confidence) tuples.
    """
    import time
    t0      = time.perf_counter()
    results = model.predict(frame, conf=conf_thresh, verbose=False)[0]
    inf_time = time.perf_counter() - t0

    detected = []
    font = cv2.FONT_HERSHEY_SIMPLEX

    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        conf      = float(box.conf[0])
        class_id  = int(box.cls[0])
        label     = model.names[class_id]
        color     = colors[class_id % len(colors)]
        text      = f"{label}  {conf:.2f}"

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        (tw, th), _ = cv2.getTextSize(text, font, 0.55, 1)
        cv2.rectangle(frame, (x1, y1 - th - 10), (x1 + tw + 6, y1), color, -1)
        cv2.putText(frame, text, (x1 + 3, y1 - 4), font, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
        detected.append((label, conf))

    return frame, detected, inf_time


def load_yolov8(model_name: str = "yolov8n.pt", use_gpu: bool = False):
    """
    Load a YOLOv8 model via Ultralytics.
    Model variants (speed vs accuracy trade-off):
      yolov8n  -- nano   (fastest, ~3ms)
      yolov8s  -- small
      yolov8m  -- medium
      yolov8l  -- large
      yolov8x  -- xlarge (most accurate, ~10ms on GPU)
    Model is auto-downloaded on first use.
    """
    try:
        from ultralytics import YOLO
    except ImportError:
        print("[ERROR] ultralytics not installed. Run: pip install ultralytics")
        return None, None, None

    model  = YOLO(model_name)
    device = "cuda" if use_gpu else "cpu"
    model.to(device)

    rng    = np.random.default_rng(42)
    colors = rng.integers(50, 255, size=(len(model.names), 3)).tolist()

    print(f"[INFO] YOLOv8 loaded: {model_name} on {device.upper()} | {len(model.names)} classes")
    return model, list(model.names.values()), colors


# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Real-Time Object Detector: YOLOv3 + YOLOv8")
    parser.add_argument("--source",     default="0",       help="0=webcam or path to video file")
    parser.add_argument("--conf",       type=float, default=DEFAULT_CONF, help="Confidence threshold (0-1)")
    parser.add_argument("--gpu",        action="store_true", help="Use GPU (CUDA for YOLOv8 / OpenCV CUDA for YOLOv3)")
    parser.add_argument("--save-video", action="store_true", help="Write output video to disk")
    parser.add_argument("--model",      default="yolov3",
                        choices=["yolov3", "yolov8n", "yolov8s", "yolov8m", "yolov8l", "yolov8x"],
                        help="Model: yolov3 (OpenCV DNN) or yolov8* (Ultralytics)")
    args = parser.parse_args()

    use_yolov8 = args.model.startswith("yolov8")

    # ── Load model ──
    if use_yolov8:
        yolo8_model, classes, colors = load_yolov8(model_name=args.model + ".pt", use_gpu=args.gpu)
        if yolo8_model is None:
            return
        net = output_layers = None
    else:
        net, classes, output_layers, colors = load_model(WEIGHTS, CONFIG, NAMES, use_gpu=args.gpu)
        yolo8_model = None

    # ── Open video source ──
    source = int(args.source) if args.source.isdigit() else args.source
    cap    = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open source: {args.source}")
        return

    conf_thresh      = args.conf
    fps_buffer       = deque(maxlen=30)
    detection_counts = defaultdict(int)
    detection_log    = []

    writer = None
    if args.save_video:
        fourcc   = cv2.VideoWriter_fourcc(*"mp4v")
        out_path = os.path.join(BASE_DIR, f"output_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4")
        writer   = cv2.VideoWriter(out_path, fourcc, 20,
                                   (int(cap.get(3)), int(cap.get(4))))
        print(f"[INFO] Saving video -> {out_path}")

    model_label = args.model.upper()
    print(f"[INFO] Running {model_label} detection. Press Q or ESC to quit.")

    while True:
        t_frame = time.perf_counter()
        ret, frame = cap.read()
        if not ret:
            break

        # ── Inference: YOLOv3 or YOLOv8 ──
        if use_yolov8:
            frame, detected, inf_time = run_yolov8(frame, yolo8_model, conf_thresh, classes, colors)
        else:
            blob                             = preprocess(frame)
            outs, inf_time                   = run_inference(net, blob, output_layers)
            boxes, confs, class_ids, indexes = postprocess(outs, frame.shape, conf_thresh)
            frame, detected                  = draw_detections(frame, boxes, confs,
                                                               class_ids, indexes, classes, colors)

        # ── Log detections ──
        ts = datetime.now().isoformat()
        for label, conf in detected:
            detection_counts[label] += 1
            detection_log.append({"timestamp": ts, "class": label,
                                  "confidence": conf, "model": model_label})

        fps_buffer.append(1.0 / max(time.perf_counter() - t_frame, 1e-6))
        fps = float(np.mean(fps_buffer))
        frame = draw_hud(frame, fps, inf_time * 1000, len(detected), conf_thresh)

        # Model badge top-right
        cv2.putText(frame, model_label, (frame.shape[1] - 110, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 200, 255), 2)

        if writer:
            writer.write(frame)

        cv2.imshow(f"Object Detection [{model_label}]", frame)
        key = cv2.waitKey(1) & 0xFF

        if key in (ord("q"), 27):
            break
        elif key == ord("s"):
            snap = os.path.join(BASE_DIR, f"snapshot_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg")
            cv2.imwrite(snap, frame)
            print(f"[INFO] Snapshot saved -> {snap}")
        elif key in (ord("+"), ord("=")):
            conf_thresh = min(0.95, round(conf_thresh + 0.05, 2))
            print(f"[INFO] Conf threshold -> {conf_thresh:.2f}")
        elif key == ord("-"):
            conf_thresh = max(0.05, round(conf_thresh - 0.05, 2))
            print(f"[INFO] Conf threshold -> {conf_thresh:.2f}")
        elif key == ord("g"):
            df = pd.DataFrame(detection_log)
            chart_path = os.path.join(BASE_DIR, f"chart_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png")
            save_chart(df, chart_path)

    # ── Cleanup ──
    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()

    # ── Post-session analytics ──
    if detection_log:
        df = pd.DataFrame(detection_log)
        csv_path = os.path.join(BASE_DIR, f"detection_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
        df.to_csv(csv_path, index=False)
        print(f"[INFO] Detection log saved -> {csv_path}")
        save_chart(df, os.path.join(BASE_DIR, "detection_chart_final.png"))
        print_summary(df)


if __name__ == "__main__":
    main()
