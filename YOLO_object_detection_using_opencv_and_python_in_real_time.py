#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Real-Time Object Detection & Tracking  --  YOLOv8
===================================================

A single-file, production-style CV pipeline covering detection, tracking,
counting, analytics, and deployment — built for interview discussion.

TWO MODES:
  MODE 1  --mode 1   Webcam + ByteTrack object tracking
    Opens webcam. Every detected object gets a persistent Track ID.
    The same person/car/object keeps the same ID across all frames.
    Uses model.track() with ByteTrack (built into Ultralytics).

  MODE 2  --mode 2   Video file detection
    Reads any video file (mp4, avi, mkv) frame by frame.
    Runs YOLOv8 detection on each frame.
    Saves annotated output video automatically.

Features at a glance:
  - Per-class live HUD counter            (draw_hud)
  - Line-crossing / ROI counting          (draw_counting_line)
  - Polygon zone intrusion detection      (parse_zone_points, draw_zone, point_in_zone)
  - Motion trails with fading polylines   (draw_trails, --trails)
  - Speed estimation (px/s or km/h)       (--show-speed, --ppm)
  - Best-frame capture per tracked object (saved on exit)
  - Low-confidence / false-positive log   (--log-low-conf)
  - YAML config file for all settings     (--config)
  - ONNX export and inference             (--export-onnx, --model model.onnx)
  - Evaluation metrics (mAP, P, R)        (--evaluate --eval-data)
  - CSV log, analytics chart, session summary
  - Threaded video I/O for performance
  - See also: api_server.py (FastAPI), Dockerfile, tests/

Usage:
  python script.py --mode 1                         # webcam + tracking
  python script.py --mode 2 --source myvideo.mp4    # video file
  python script.py --mode 1 --conf 0.4              # lower threshold
  python script.py --mode 2 --source clip.mp4 --gpu # video + GPU
  python script.py --mode 1 --preset everyday       # common interview objects only
  python script.py --mode 1 --classes "person,cell phone,bottle,car"
  python script.py --mode 1 --trails --show-speed --ppm 25  # trails + km/h speed
  python script.py --mode 1 --zone-points "0.2,0.3 0.8,0.3 0.8,0.8 0.2,0.8"
  python script.py --config config.yaml             # load settings from YAML
  python script.py --evaluate --eval-data data.yaml # compute mAP metrics

Live keyboard controls (both modes):
  Q / ESC  -- quit
  S        -- save a snapshot image
  G        -- save analytics chart now
  +  /  =  -- raise confidence threshold by 0.05
  -        -- lower confidence threshold by 0.05
"""

# ── Standard library ──────────────────────────────────────────────────────────
import argparse
import os
import queue
import threading
import time
from collections import defaultdict, deque
from datetime import datetime

# ── Third-party libraries ─────────────────────────────────────────────────────
import cv2                   # OpenCV: reads webcam/video, draws boxes on frames
import matplotlib            # Plotting library
matplotlib.use("Agg")        # Write charts to file (not screen) — works everywhere
import matplotlib.pyplot as plt
import numpy as np           # Fast number arrays
import pandas as pd          # Structured table for logging detections
import torch

# ── Ultralytics YOLOv8 ────────────────────────────────────────────────────────
import yaml                  # YAML config file parsing (pyyaml)
from ultralytics import YOLO  # pip install ultralytics

# ── Settings ──────────────────────────────────────────────────────────────────
BASE_DIR     = os.path.dirname(os.path.abspath(__file__))  # folder of this script
OUTPUT_DIR   = os.path.join(BASE_DIR, "output")            # default; overridable via --output-dir
DEFAULT_CONF = 0.5     # only show detections with confidence > 50%
FPS_WINDOW   = 30      # smooth FPS over last 30 frames
MAX_BEST_FRAMES = 500  # cap stored best-frame crops to prevent RAM exhaustion


def _ensure_output_dirs(output_dir: str) -> None:
    """Create the output directory tree (videos, logs, charts, snapshots, etc.)."""
    for sub in ("videos", "logs", "charts", "snapshots", "best_frames", "eval"):
        os.makedirs(os.path.join(output_dir, sub), exist_ok=True)


# Create default output dirs at import time (overridden later if --output-dir used)
_ensure_output_dirs(OUTPUT_DIR)

# Built-in class groups so you can focus detection on relevant objects instead of
# scanning all 80 COCO classes every time. Fewer target classes often means a
# cleaner demo and fewer distracting detections in interviews.
CLASS_PRESETS = {
    "everyday": [
        "person", "cell phone", "mouse", "bottle", "cup",
        "car", "motorcycle", "bicycle", "bus", "truck", "book", "laptop"
    ],
    "traffic": ["person", "car", "motorcycle", "bicycle", "bus", "truck"],
    "desk": ["cell phone", "mouse", "bottle", "cup", "book", "laptop"],
}

CLASS_ALIASES = {
    "mobile": "cell phone",
    "phone": "cell phone",
    "mobile phone": "cell phone",
    "bike": "bicycle",
    "motorbike": "motorcycle",
}


def normalize_model_name(model_name: str) -> str:
    """Append `.pt` when the user passes a bare YOLO model name like `yolov8m`."""
    root, ext = os.path.splitext(model_name)
    return model_name if ext else f"{root}.pt"


# FILE ROADMAP  (read top-to-bottom for interview walkthrough)
# ─────────────────────────────────────────────────────────────────────────────
#   Section 1 — Performance helpers        Threading, CPU/GPU thread tuning
#   Section 2 — Utility functions          Class resolution, model name normalization,
#                                          ONNX export, evaluation metrics, timestamps
#   Section 3 — Theory block               How YOLOv8 + ByteTrack work (comments only)
#   Section 4 — Pipeline stages            load_model, draw_boxes, draw_hud,
#                                          counting line, zone intrusion, motion trails
#   Section 5 — Analytics                  save_chart, print_summary
#   Section 6 — Execution loop             Frame-by-frame runtime: detect → track →
#                                          draw → count → log → display
#   Section 7 — CLI entry point            argparse, YAML config, main()
# ─────────────────────────────────────────────────────────────────────────────
#
# Companion files (not in this script):
#   api_server.py       — FastAPI REST API (POST /detect, GET /health)
#   Dockerfile          — Container build for the API server
#   docker-compose.yml  — One-command deployment
#   config.yaml         — Default YAML config for all flags
#   tests/              — 59 pytest unit tests

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1: PERFORMANCE HELPERS
# ══════════════════════════════════════════════════════════════════════════════
def configure_runtime_threads(use_gpu: bool, requested_threads: int | None = None):
    """
    Tune OpenCV and PyTorch thread counts to use the CPU more aggressively.
    This mainly helps when running on CPU.
    """
    cpu_count = os.cpu_count() or 4

    # Using *all* logical CPU threads for both OpenCV and Torch can oversubscribe
    # the machine and sometimes make performance worse or less stable. Keep a
    # little headroom by default unless the user explicitly overrides it.
    default_threads = max(1, cpu_count - 2)
    threads = requested_threads if requested_threads and requested_threads > 0 else default_threads
    threads = max(1, min(threads, cpu_count))

    # OpenCV uses its own internal thread pool for operations like resize,
    # color conversion, decoding, and drawing.
    cv2.setUseOptimized(True)
    cv2.setNumThreads(threads)

    effective_gpu = use_gpu and torch.cuda.is_available()

    # PyTorch CPU inference also benefits from explicit thread control.
    # We only tune Torch threads when actually running on CPU.
    if not effective_gpu:
        torch.set_num_threads(threads)
        interop = max(1, min(4, threads // 2))
        try:
            torch.set_num_interop_threads(interop)
        except RuntimeError:
            pass  # Already set; safe to ignore

    print(f"[INFO] Runtime threads configured -> OpenCV:{threads} | Torch:{threads if not effective_gpu else 'GPU mode'}")
    return threads


class ThreadedVideoCapture:
    """
    Read frames in a background thread so inference does not block camera/video I/O.

    Why this helps:
    - Without threading, the loop waits for `cap.read()` and then waits for inference.
    - With threading, frame grabbing continues in parallel while the model processes
      the previous frame.
    """

    def __init__(self, source, queue_size: int = 8):
        self.cap = cv2.VideoCapture(source)
        self.queue = queue.Queue(maxsize=queue_size)
        self.stopped = False
        self._reader = None
        self._release_lock = threading.Lock()

    def isOpened(self):
        return self.cap.isOpened()

    def start(self):
        self._reader = threading.Thread(target=self._update, daemon=True)
        self._reader.start()
        return self

    def _update(self):
        while not self.stopped:
            ret, frame = self.cap.read()
            if not ret:
                self.stopped = True
                break
            # If inference is slower than capture, keep only the newest frames.
            # This reduces lag for live webcam mode.
            if self.queue.full():
                try:
                    self.queue.get_nowait()
                except queue.Empty:
                    pass
            self.queue.put((ret, frame))

    def read(self):
        if self.stopped and self.queue.empty():
            return False, None
        try:
            return self.queue.get(timeout=1.0)
        except queue.Empty:
            return False, None

    def get(self, prop_id):
        return self.cap.get(prop_id)

    def release(self):
        with self._release_lock:
            if self.stopped:
                if self.cap.isOpened():
                    self.cap.release()
                return
            self.stopped = True
            if self._reader is not None and self._reader.is_alive():
                self._reader.join(timeout=2.0)
            if self.cap.isOpened():
                self.cap.release()


class ThreadedVideoWriter:
    """
    Write frames on a background thread so disk I/O does not block inference.

    Why this helps:
    - Video encoding + disk writes can be slow.
    - Pushing writes to a separate thread keeps the main loop focused on inference.
    """

    def __init__(self, path: str, fourcc: int, fps: float, size: tuple[int, int], queue_size: int = 32):
        self.writer = cv2.VideoWriter(path, fourcc, fps, size)
        self.queue = queue.Queue(maxsize=queue_size)
        self.stopped = False
        self.dropped_frames = 0
        if not self.writer.isOpened():
            self.stopped = True
            raise RuntimeError(f"Cannot open video writer for: {path}")
        self._thread = threading.Thread(target=self._update, daemon=True)
        self._thread.start()

    def _update(self):
        while not self.stopped or not self.queue.empty():
            try:
                frame = self.queue.get(timeout=0.5)
            except queue.Empty:
                continue
            self.writer.write(frame)

    def write(self, frame):
        if self.stopped:
            return
        if self.queue.full():
            try:
                self.queue.get_nowait()
            except queue.Empty:
                pass
            self.dropped_frames += 1
            if self.dropped_frames % 50 == 1:
                print(f"[WARN] VideoWriter queue full — dropped {self.dropped_frames} frames total")
        self.queue.put(frame.copy())

    def release(self):
        if self.stopped:
            if self.writer.isOpened():
                self.writer.release()
            return
        self.stopped = True
        self._thread.join(timeout=5.0)
        self.writer.release()
        if self.dropped_frames:
            print(f"[WARN] VideoWriter total dropped frames: {self.dropped_frames}")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2: UTILITY FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════
#
# Helper functions used before the main loop starts:
#   resolve_class_ids / resolve_class_names — map user-friendly names to COCO IDs
#   ts_to_seconds      — convert ISO timestamps for speed math
#   export_onnx_model  — export model to ONNX for deployment
#   evaluate_model     — compute mAP / precision / recall on a validation set
def resolve_class_ids(model, classes_arg: str | None, preset: str | None):
    """
    Convert user-friendly class names into COCO class IDs.

    Examples:
      --classes "person,mobile,bottle"
      --preset everyday

    Returns:
      class_ids   -- list[int] or None (None means detect all 80 classes)
      warnings    -- list[str] of unsupported class names
    """
    requested = []

    if preset:
        requested.extend(CLASS_PRESETS[preset])

    if classes_arg:
        requested.extend([item.strip().lower() for item in classes_arg.split(",") if item.strip()])

    if not requested:
        return None, []

    normalized_to_id = {name.lower(): idx for idx, name in model.names.items()}
    class_ids = []
    warnings = []

    for raw_name in requested:
        name = CLASS_ALIASES.get(raw_name, raw_name)
        class_id = normalized_to_id.get(name)
        if class_id is None:
            warnings.append(raw_name)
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


def ts_to_seconds(timestamp: str) -> float:
    """Convert ISO timestamp string into Unix seconds for speed estimation math."""
    try:
        return datetime.fromisoformat(timestamp).timestamp()
    except (ValueError, TypeError):
        return time.time()  # fallback to current time on malformed input


def export_onnx_model(model_name: str, imgsz: int, use_gpu: bool):
    """
    Export the selected YOLO model to ONNX so the project can later use a more
    deployment-friendly backend like ONNX Runtime.
    """
    model_path = normalize_model_name(model_name)
    export_model = YOLO(model_path)
    half = use_gpu and torch.cuda.is_available()
    print(f"[INFO] Exporting {model_path} -> ONNX | imgsz={imgsz} | half={half}")
    onnx_path = export_model.export(format="onnx", imgsz=imgsz, dynamic=True, half=half)
    print(f"[INFO] ONNX export complete -> {onnx_path}")


def evaluate_model(model_name: str, data_yaml: str, imgsz: int, use_gpu: bool):
    """
    Run model validation to compute standard object detection metrics.

    Metrics computed by Ultralytics val():
      - mAP@0.5        : mean Average Precision at IoU=0.5
      - mAP@0.5:0.95   : mAP averaged across IoU thresholds 0.5 to 0.95
      - Precision       : of all predicted boxes, how many were correct?
      - Recall          : of all ground-truth objects, how many were found?

    Requires a COCO-format dataset with a data.yaml file.
    Results are saved to a CSV for later reference.

    Usage: python script.py --evaluate --eval-data datasets/custom_objects/data.yaml
    """
    model_path = normalize_model_name(model_name)
    model = YOLO(model_path)
    device = "cuda" if use_gpu and torch.cuda.is_available() else "cpu"

    print(f"[INFO] Evaluating {model_path} on {data_yaml} | device={device} | imgsz={imgsz}")
    results = model.val(data=data_yaml, imgsz=imgsz, device=device, verbose=True)

    # Extract key metrics from the results object
    metrics = {
        "model": model_path,
        "dataset": data_yaml,
        "mAP50": float(results.box.map50),
        "mAP50_95": float(results.box.map),
        "precision": float(results.box.mp),
        "recall": float(results.box.mr),
    }

    print("\n" + "=" * 50)
    print("  EVALUATION RESULTS")
    print("=" * 50)
    print(f"  Model       : {metrics['model']}")
    print(f"  Dataset     : {metrics['dataset']}")
    print(f"  mAP@0.5     : {metrics['mAP50']:.4f}")
    print(f"  mAP@0.5:0.95: {metrics['mAP50_95']:.4f}")
    print(f"  Precision   : {metrics['precision']:.4f}")
    print(f"  Recall      : {metrics['recall']:.4f}")
    print("=" * 50)

    # Save metrics to CSV
    csv_path = os.path.join(OUTPUT_DIR, "eval", f"eval_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
    pd.DataFrame([metrics]).to_csv(csv_path, index=False)
    print(f"[INFO] Evaluation results saved -> {csv_path}")
    return metrics


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3: THEORY BLOCK  (interview reference — no executable code here)
# ══════════════════════════════════════════════════════════════════════════════
#
# HOW YOLOV8 WORKS
#
# ══════════════════════════════════════════════════════════════════════════════
#
#  Input image (any size)
#       |
#       v
#  [1] BACKBONE  (CSP-Darknet / C2f layers)
#       Extracts features: edges -> textures -> shapes -> objects
#       Think of it as the "eyes" of the network.
#       Each convolutional layer learns to detect increasingly complex patterns.
#
#       |
#       v
#  [2] NECK  (FPN + PAN = Feature Pyramid Network)
#       Combines features from different depths of the backbone.
#       Shallow layers = small fine details (good for small objects like bottles)
#       Deep layers   = big abstract shapes (good for large objects like buses)
#       FPN merges these so the model can detect both small AND large objects.
#
#       |
#       v
#  [3] HEAD  (Detection Head -- ANCHOR FREE in YOLOv8)
#       For every position in the feature map, predicts:
#         - Bounding box: x_centre, y_centre, width, height
#         - Confidence score: how sure is the model an object is here?
#         - Class scores: which of the 80 COCO classes is it?
#       YOLOv8 is ANCHOR FREE -- older versions (v3) needed pre-defined "anchor
#       box" templates. YOLOv8 predicts box sizes directly from scratch.
#
#       |
#       v
#  [4] NMS  (Non-Maximum Suppression -- done automatically inside model.predict)
#       Problem: the model often predicts many overlapping boxes for the same object.
#       NMS solution:
#         - Keep the box with the highest confidence.
#         - Remove all other boxes that overlap it by more than 40% (IOU > 0.4).
#         - Repeat until no overlapping boxes remain.
#       IOU = Intersection over Union = how much two boxes overlap (0=none, 1=perfect)
#
#       |
#       v
#  Output: list of clean, non-overlapping detections
#          each with: (x1, y1, x2, y2, confidence, class_id)
#
# WHY YOLOV8 IS FAST:
#   Traditional detectors (R-CNN family) look at the image TWICE:
#     Pass 1: find regions that might contain objects
#     Pass 2: classify each region
#   YOLOv8 does it ALL in ONE forward pass -> much faster -> real-time capable.
#
# ══════════════════════════════════════════════════════════════════════════════
# WHAT IS BYTETRACK? (MODE 1)
# ══════════════════════════════════════════════════════════════════════════════
#
# Detection (model.predict):  each frame is independent.
#   Frame 1: person at position A -- just a box, no ID
#   Frame 2: person at position B -- different box, no connection to frame 1
#
# Tracking (model.track with ByteTrack):
#   ByteTrack links detections across frames using IoU matching.
#   Frame 1: person at A -> assigned Track ID=1
#   Frame 2: person at B (moved slightly) -> still Track ID=1
#   Frame 3: person temporarily hidden -> ByteTrack keeps ID alive
#   Frame 4: person reappears -> still Track ID=1
#
#   How ByteTrack matches:
#     1. High-confidence detections matched first via IoU overlap
#     2. Low-confidence detections matched second (catches occluded objects)
#     3. Unmatched tracks kept alive briefly (object may reappear)
#
#   Result: persistent integer ID per object across the whole video.
#   Built into Ultralytics -- just use model.track() instead of model.predict().
# ══════════════════════════════════════════════════════════════════════════════


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 4: PIPELINE STAGES
# ══════════════════════════════════════════════════════════════════════════════
#
# These functions implement the core visual pipeline, called from _run_loop():
#
#   Stage 1 — load_model()         Load YOLOv8 weights (.pt or .onnx)
#   Stage 2 — draw_boxes()         Draw bounding boxes + labels + track IDs
#   Stage 3 — draw_hud()           Overlay FPS / counts / per-class panel
#   Stage 4 — draw_counting_line() Virtual ROI line for line-crossing analytics
#   Stage 5 — parse_zone_points()  Parse polygon zone from CLI string
#             draw_zone()          Render semi-transparent zone overlay
#             point_in_zone()      Test if an object center is inside the zone
#   Stage 6 — draw_trails()        Fading polyline trails per tracked object
#
# ── Stage 1: Load Model ─────────────────────────────────────────────────────
def load_model(model_name: str = "yolov8n.pt", use_gpu: bool = False):
    """
    Load a pretrained YOLOv8 model (PyTorch .pt or ONNX .onnx).

    Model size options (speed vs accuracy trade-off):
      yolov8n  — nano    fastest  ~3ms/frame   mAP 37.3   <- good for webcam
      yolov8s  — small           ~6ms/frame   mAP 44.9
      yolov8m  — medium          ~12ms/frame  mAP 50.2
      yolov8l  — large           ~20ms/frame  mAP 52.9
      yolov8x  — xlarge slowest  ~40ms/frame  mAP 53.9   <- most accurate

    ONNX models:
      Export first with --export-onnx, then pass model.onnx as --model.
      ONNX uses onnxruntime for inference — no PyTorch needed at deploy time.
      Typically 1.5-3x faster than PyTorch on CPU.

    mAP = mean Average Precision = standard accuracy benchmark for detection.
    Higher mAP = model misses fewer objects and has fewer wrong detections.

    The model file (e.g. yolov8n.pt) is downloaded automatically on first run.
    It was pretrained on the COCO dataset: 80 common object classes.

    Returns:
      model  — the loaded YOLO model, ready to run
      colors — one unique color per class (for drawing boxes)
    """
    model_name = normalize_model_name(model_name)
    is_onnx = model_name.endswith(".onnx")

    model = YOLO(model_name)

    if is_onnx:
        # ONNX models don't support .to(device) — device is set at inference time
        print(f"[INFO] ONNX model loaded: {model_name} (onnxruntime backend)")
    else:
        if use_gpu and not torch.cuda.is_available():
            print("[WARN] CUDA GPU requested, but this PyTorch build has no CUDA support.")
            print("[WARN] Falling back to CPU. Install CUDA-enabled PyTorch to use --gpu.")
            use_gpu = False

        device = "cuda" if use_gpu else "cpu"
        model.to(device)
        print(f"[INFO] YOLOv8 loaded: {model_name} | device={device.upper()} | {len(model.names)} classes")

    # Assign a fixed, reproducible color to each of the 80 classes
    rng    = np.random.default_rng(seed=42)
    colors = rng.integers(50, 255, size=(len(model.names), 3)).tolist()

    return model, colors


# ── Stage 2: Draw Bounding Boxes ─────────────────────────────────────────────
def draw_boxes(frame: np.ndarray, results, colors: list, mode: int):
    """
    Draw bounding boxes on the frame for both modes.

    MODE 1 (tracking): label shows  "ID:3  person  0.91"
    MODE 2 (detection): label shows "person  0.91"

    results.boxes fields:
      .xyxy  -- [x1, y1, x2, y2] corner pixel coordinates
      .conf  -- confidence score (0.0 to 1.0)
      .cls   -- class index (0-79 for COCO)
      .id    -- track ID (only set in tracking mode, else None)
    """
    detected = []
    font     = cv2.FONT_HERSHEY_SIMPLEX

    if results.boxes is None or len(results.boxes) == 0:
        return frame, detected

    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        conf     = float(box.conf[0])
        class_id = int(box.cls[0])
        label    = results.names.get(class_id, f"class_{class_id}")
        color    = colors[class_id % len(colors)]
        track_id = int(box.id[0]) if mode == 1 and box.id is not None else None
        center_x = int((x1 + x2) / 2)
        center_y = int((y1 + y2) / 2)

        # Include Track ID in label for mode 1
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
            "x1": x1,
            "y1": y1,
            "x2": x2,
            "y2": y2,
        })

    return frame, detected


# ── Stage 3: Heads-Up Display ────────────────────────────────────────────────
def draw_hud(frame, fps: float, inf_ms: float, n_objects: int, conf_thresh: float, mode: int, stats: dict | None = None, class_counts: dict | None = None):
    """
    Draw a HUD (Heads-Up Display) box in the top-left corner.
    Shows mode, FPS, inference time, confidence threshold, object count.
    Optionally draws a class-wise counter panel in the top-right corner.

    cv2.addWeighted blends a dark rectangle with the live frame at 45/55 ratio
    to create the semi-transparent effect.
    """
    overlay = frame.copy()
    hud_height = 170 if stats else 130
    cv2.rectangle(overlay, (0, 0), (320, hud_height), (0, 0, 0), -1)

    # Class-wise counter panel (top-right corner)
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

    # Draw per-class counts on the right panel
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


# ── Stage 4: ROI Counting Line ──────────────────────────────────────────────

def draw_counting_line(frame, y_position: int):
    """Draw the virtual ROI line used for line-crossing analytics."""
    cv2.line(frame, (0, y_position), (frame.shape[1], y_position), (255, 180, 0), 2)
    cv2.putText(frame, "ROI / Count Line", (10, max(20, y_position - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 180, 0), 1)
    return frame


# ── Stage 5: Polygon Zone Intrusion ─────────────────────────────────────────

def parse_zone_points(zone_str: str, frame_w: int, frame_h: int) -> np.ndarray | None:
    """
    Parse a zone polygon from CLI string into absolute pixel coordinates.

    Accepts fractional (0.0-1.0) or absolute coordinates as pairs:
      "0.2,0.3 0.8,0.3 0.8,0.8 0.2,0.8"  -> rectangle in center of frame
      "100,150 500,150 500,400 100,400"    -> absolute pixels

    Returns np.ndarray of shape (N, 2) suitable for cv2.pointPolygonTest,
    or None if the string is empty/invalid.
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
            continue  # skip malformed coordinate pairs
        # Treat values <= 1.0 as fractions of frame dimensions
        if x <= 1.0:
            x *= frame_w
        if y <= 1.0:
            y *= frame_h
        points.append([int(x), int(y)])

    if len(points) < 3:
        return None
    return np.array(points, dtype=np.int32)


def draw_zone(frame: np.ndarray, zone_pts: np.ndarray, zone_count: int):
    """
    Draw the polygon zone on the frame as a semi-transparent overlay.

    Uses cv2.fillPoly on an overlay + addWeighted for the see-through effect,
    then draws the polygon outline and the count of objects currently inside.
    """
    overlay = frame.copy()
    cv2.fillPoly(overlay, [zone_pts], (0, 120, 255))
    cv2.addWeighted(overlay, 0.2, frame, 0.8, 0, frame)
    cv2.polylines(frame, [zone_pts], isClosed=True, color=(0, 180, 255), thickness=2)

    # Label at top of polygon
    cx = int(zone_pts[:, 0].mean())
    cy = int(zone_pts[:, 1].min()) - 10
    cv2.putText(frame, f"ZONE: {zone_count} inside",
                (max(5, cx - 60), max(20, cy)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 2)
    return frame


def point_in_zone(cx: int, cy: int, zone_pts: np.ndarray) -> bool:
    """Check if a point (object center) is inside the polygon zone.

    cv2.pointPolygonTest returns:
      +1 if inside, 0 if on edge, -1 if outside.
    """
    return cv2.pointPolygonTest(zone_pts.astype(np.float32), (float(cx), float(cy)), False) >= 0


# ── Stage 6: Motion Trails ──────────────────────────────────────────────────

def draw_trails(frame: np.ndarray, track_positions: dict, colors: list, names: dict):
    """
    Draw motion trails for tracked objects.

    Each tracked ID gets a polyline connecting its recent center positions.
    The trail fades from thin+dim (oldest) to thick+bright (newest) using
    graduated line segments.  This visually communicates object motion
    direction and speed without cluttering the frame.

    track_positions: {track_id: deque([(cx, cy, class_id), ...])}
    """
    for track_id, points in track_positions.items():
        if len(points) < 2:
            continue
        pts = [(p[0], p[1]) for p in points]
        class_id = points[-1][2]
        base_color = colors[class_id % len(colors)]

        n = len(pts)
        for i in range(1, n):
            # Fade alpha and thickness: oldest=thin/dim, newest=thick/bright
            alpha = i / n
            thickness = max(1, int(alpha * 4))
            color = tuple(int(c * (0.3 + 0.7 * alpha)) for c in base_color)
            cv2.line(frame, pts[i - 1], pts[i], color, thickness, cv2.LINE_AA)

    return frame


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 5: ANALYTICS  (post-processing after frame loop ends)
# ══════════════════════════════════════════════════════════════════════════════
#
# These run after the main loop exits to summarize the session.
#   save_chart()    — 2-panel Matplotlib chart (class frequency + confidence dist.)
#   print_summary() — Console table of session stats using Pandas
def save_chart(df: pd.DataFrame, path: str):
    """
    Save a 2-panel analytics chart to disk using Matplotlib.

    Panel 1 — Bar chart: top 10 most detected object classes.
    Panel 2 — Histogram: distribution of confidence scores.

    Why is this useful?
      - Bar chart shows if the model is biased toward certain classes.
      - Histogram shows if detections are confident (scores near 1.0)
        or uncertain (scores spread across 0.5-0.7).
    """
    if df.empty:
        print("[WARN] No detections to chart.")
        return

    counts = df["class"].value_counts().head(10)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("YOLOv8 Detection Analytics", fontsize=15, fontweight="bold")

    # Left: class frequency
    axes[0].bar(counts.index, counts.values, color=plt.cm.tab10.colors[:len(counts)])
    axes[0].set_title("Top Detected Classes")
    axes[0].set_xlabel("Class")
    axes[0].set_ylabel("Count")
    axes[0].tick_params(axis="x", rotation=30)

    # Right: confidence score distribution
    axes[1].hist(df["confidence"].values, bins=20, color="steelblue", edgecolor="black")
    axes[1].set_title("Confidence Score Distribution")
    axes[1].set_xlabel("Confidence")
    axes[1].set_ylabel("Frequency")

    plt.tight_layout()
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"[INFO] Chart saved -> {path}")


def print_summary(df: pd.DataFrame):
    """Print a session summary using Pandas statistics."""
    if df.empty:
        print("[INFO] No detections this session.")
        return

    print("\n" + "=" * 48)
    print("  SESSION SUMMARY")
    print("=" * 48)
    print(f"  Total detections : {len(df)}")
    print(f"  Unique classes   : {df['class'].nunique()}")
    print(f"  Mean confidence  : {df['confidence'].mean():.3f}")
    print(f"  Max confidence   : {df['confidence'].max():.3f}")
    print("\n  Top detected objects:")
    print(df["class"].value_counts().head(10).to_string(header=False))
    print("=" * 48 + "\n")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 6: EXECUTION LOOP
# ══════════════════════════════════════════════════════════════════════════════
#
# The main frame-by-frame loop that ties everything together:
#
#   while True:
#     1. Read frame (threaded capture)
#     2. Run inference (model.track or model.predict)
#     3. Draw boxes + labels + track IDs
#     4. Track speed, line crossings, zone intrusion
#     5. Optionally: draw trails, zone overlay, speed labels
#     6. Build per-class counts → draw HUD
#     7. Write frame to video (threaded writer)
#     8. Display frame → handle keyboard input
#   On exit:
#     9. Save CSV log, analytics chart, session summary
#    10. Save best-frame crops and low-confidence logs
def _run_loop(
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
    MODE 1: uses model.track() with persist=True  -> ByteTrack tracking
    MODE 2: uses model.predict()                  -> per-frame detection only
    """
    fps_buffer    = deque(maxlen=FPS_WINDOW)
    detection_log = []
    timestamp     = datetime.now().strftime("%Y%m%d_%H%M%S")
    total_frames  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))  # 0 for webcam
    frame_num     = 0
    unique_ids    = set()
    unique_ids_by_class = defaultdict(set)
    line_cross_ids = set()
    line_cross_count = 0
    track_history = {}
    # track_positions stores a deque of (center_x, center_y, class_id) per
    # track ID, used to draw motion trails on the frame.
    track_positions = defaultdict(lambda: deque(maxlen=max(trail_length, 2)))
    line_y_position = None
    auto_snapshot_classes = auto_snapshot_classes or set()
    snapshot_ids = set()
    snapshots_dir = os.path.join(OUTPUT_DIR, "snapshots")
    if auto_snapshot_classes:
        os.makedirs(snapshots_dir, exist_ok=True)
    # best_frames: for each track ID, store the highest-confidence detection
    # crop so we can save the clearest image of each unique object on exit.
    best_frames = {}  # {track_id: {"conf": float, "crop": np.ndarray, "class": str}}
    # low_conf_log: borderline detections (between low_conf_threshold and conf_thresh)
    # that the model is unsure about — useful for reviewing false positives/negatives
    low_conf_log = []
    # zone_pts is initialized on first frame when we know frame dimensions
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

            # Initialize polygon zone on first frame (needs frame dimensions)
            if not zone_initialized:
                zone_pts = parse_zone_points(zone_points_str, frame.shape[1], frame.shape[0])
                zone_initialized = True
                if zone_pts is not None:
                    print(f"[INFO] Zone polygon: {len(zone_pts)} vertices")

            # MODE 1: model.track() — detect + assign/maintain Track IDs via ByteTrack
            # persist=True tells the tracker to remember IDs between frames
            # MODE 2: model.predict() — standard per-frame detection, no tracking
            #
            # Low-conf optimization: every 5th frame, run inference at the lower
            # threshold so we capture borderline detections in a single pass instead
            # of running model.predict() twice (which would halve throughput).
            use_low_conf = log_low_conf and frame_num % 5 == 0
            effective_conf = low_conf_threshold if use_low_conf else conf_thresh

            t_inf = time.perf_counter()
            if mode == 1:
                results = model.track(
                    frame,
                    conf=effective_conf,
                    persist=True,
                    verbose=False,
                    classes=class_ids,
                    imgsz=imgsz,
                )[0]
            else:
                results = model.predict(
                    frame,
                    conf=effective_conf,
                    verbose=False,
                    classes=class_ids,
                    imgsz=imgsz,
                )[0]
            inf_ms = (time.perf_counter() - t_inf) * 1000

            # When low-conf logging is active, extract borderline detections before
            # filtering. These are detections the model is unsure about — useful for
            # reviewing false positives and improving model performance.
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
                # Filter results back to conf_thresh for drawing
                if results.boxes is not None and len(results.boxes):
                    mask = results.boxes.conf >= conf_thresh
                    results.boxes = results.boxes[mask]

            frame, detected = draw_boxes(frame, results, colors, mode)
            if mode == 1 and line_y_position is not None:
                frame = draw_counting_line(frame, line_y_position)

            # Store every detection so we can create CSV logs and analytics charts later.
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

                    # Record position for motion trail drawing
                    if trail_length > 0:
                        track_positions[track_id].append(
                            (item["center_x"], item["center_y"], item["class_id"])
                        )

                    # Keep the highest-confidence crop per tracked object (capped)
                    if mode == 1:
                        prev_best = best_frames.get(track_id)
                        should_store = (
                            prev_best is not None  # already tracking this ID
                            or len(best_frames) < MAX_BEST_FRAMES  # still have room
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
                # Check if this detection is inside the polygon zone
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

            # FPS is computed over a rolling window so the number is stable instead of
            # jumping wildly frame-to-frame.
            fps_buffer.append(1.0 / max(time.perf_counter() - t_frame, 1e-6))
            fps = float(np.mean(fps_buffer))

            # Print video progress every 30 frames (mode 2 only)
            if mode == 2 and frame_num % 30 == 0 and total_frames > 0:
                pct = frame_num / total_frames * 100
                print(f"\r[INFO] {frame_num}/{total_frames} ({pct:.1f}%)  FPS:{fps:.1f}  Objects:{len(detected)}", end="")

            if show_speed and mode == 1:
                for item in detected:
                    if item["track_id"] is None or item["speed_px_s"] is None:
                        continue
                    # Convert to real-world units if ppm (pixels-per-meter) is set
                    if ppm > 0:
                        speed_mps = item["speed_px_s"] / ppm  # meters/second
                        speed_kmh = speed_mps * 3.6
                        speed_text = f"{speed_kmh:.1f}km/h"
                    else:
                        speed_text = f"{item['speed_px_s']:.0f}px/s"
                    cv2.putText(
                        frame,
                        speed_text,
                        (item["x1"], max(15, item["y1"] - 24)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        (255, 255, 255),
                        1,
                        cv2.LINE_AA,
                    )

            stats = None
            if mode == 1:
                stats = {
                    "unique_ids": len(unique_ids),
                    "line_cross_count": line_cross_count,
                }

            # Draw motion trails before HUD so trails appear behind the overlay
            if trail_length > 0 and mode == 1:
                frame = draw_trails(frame, track_positions, colors, model.names)

            # Draw polygon zone and count objects inside
            if zone_pts is not None:
                zone_count = sum(1 for d in detected if d.get("zone_inside"))
                frame = draw_zone(frame, zone_pts, zone_count)

            # Build per-class count from this frame's detections for the live HUD
            class_counts = {}
            for item in detected:
                class_counts[item["class"]] = class_counts.get(item["class"], 0) + 1

            frame = draw_hud(frame, fps, inf_ms, len(detected), conf_thresh, mode, stats=stats, class_counts=class_counts)

            # Video writing is optional and happens on a background thread when enabled.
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

    # Save CSV log + chart on exit
    if detection_log:
        df       = pd.DataFrame(detection_log)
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

    # Save best-frame crops for each tracked object (Mode 1 only)
    if best_frames:
        best_dir = os.path.join(OUTPUT_DIR, "best_frames", f"session_{timestamp}")
        os.makedirs(best_dir, exist_ok=True)
        saved = 0
        for tid, info in best_frames.items():
            fname = f"id{tid}_{info['class'].replace(' ', '_')}_conf{info['conf']:.2f}.jpg"
            if cv2.imwrite(os.path.join(best_dir, fname), info["crop"]):
                saved += 1
        print(f"[INFO] Best-frame crops saved -> {best_dir}/ ({saved}/{len(best_frames)} objects)")

    # Save low-confidence / borderline detections to a separate CSV for review
    if low_conf_log:
        lc_path = os.path.join(OUTPUT_DIR, "logs", f"low_conf_log_{timestamp}.csv")
        try:
            pd.DataFrame(low_conf_log).to_csv(lc_path, index=False)
            print(f"[INFO] Low-confidence log saved -> {lc_path} ({len(low_conf_log)} borderline detections)")
        except OSError as e:
            print(f"[WARN] Failed to save low-conf log: {e}")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 7: CLI ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════
#
# load_config() — reads a YAML file so users don't have to type long CLI commands.
# main()        — parses argparse flags, validates input, loads model, starts loop.
def load_config(config_path: str) -> dict:
    """
    Load a YAML config file and return it as a flat dict of CLI argument names
    to values. This lets users save their preferred settings instead of typing
    long CLI commands every time.

    Example config.yaml:
        mode: 1
        model: yolov8m
        conf: 0.4
        trails: true
        trail_length: 50
        preset: everyday
    """
    with open(config_path, "r") as f:
        raw = yaml.safe_load(f) or {}
    # Normalize keys: YAML uses underscores, argparse uses hyphens
    return {k.replace("_", "-"): v for k, v in raw.items()}


# ── Entry-point controller ───────────────────────────────────────────────────
# Parses CLI arguments, validates mode/source, handles early-exit flags
# (--export-onnx, --evaluate), loads the model, and starts the main loop.
def main():
    parser = argparse.ArgumentParser(
        description="YOLOv8 Object Detection -- Two Modes",
        formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument(
        "--mode", type=int, default=1, choices=[1, 2],
        help="1 = Webcam + ByteTrack Tracking (default)\n2 = Video file detection"
    )
    parser.add_argument(
        "--source", default="0",
        help="Mode 1: 0 = default webcam\nMode 2: path to video file (e.g. video.mp4)"
    )
    parser.add_argument(
        "--conf", type=float, default=DEFAULT_CONF,
        help=f"Confidence threshold 0.0-1.0 (default: {DEFAULT_CONF})"
    )
    parser.add_argument(
        "--model", default="yolov8n",
        help="Model name or path, e.g. yolov8n, yolov8m.pt, best.pt, model.onnx"
    )
    parser.add_argument("--imgsz", type=int, default=640, help="Inference/training image size")
    parser.add_argument(
        "--classes", default="",
        help="Comma-separated classes to detect, e.g. person,cell phone,bottle,car"
    )
    parser.add_argument(
        "--preset", default="",
        choices=["", "everyday", "traffic", "desk"],
        help="Focus on a built-in class group for better practical results"
    )
    parser.add_argument("--line-y", type=float, default=0.6, help="ROI line position as a fraction of frame height")
    parser.add_argument("--snapshot-classes", default="", help="Auto-save snapshots for these classes, e.g. person,car")
    parser.add_argument("--show-speed", action="store_true", help="Overlay estimated speed in pixels/second for tracked IDs")
    parser.add_argument("--ppm", type=float, default=0.0, help="Pixels per meter for calibrated speed (0 = show px/s)")
    parser.add_argument("--zone-points", default="", help='Polygon zone vertices as "x1,y1 x2,y2 x3,y3 ..." (fractions 0-1 or pixels)')
    parser.add_argument("--trails", action="store_true", help="Draw motion trails behind tracked objects (Mode 1 only)")
    parser.add_argument("--trail-length", type=int, default=40, help="Number of past positions per trail (default: 40)")
    parser.add_argument("--export-onnx", action="store_true", help="Export the chosen model to ONNX and exit")
    parser.add_argument("--evaluate", action="store_true", help="Run model validation (mAP, precision, recall) and exit")
    parser.add_argument("--eval-data", default="", help="Path to data.yaml for evaluation (required with --evaluate)")
    parser.add_argument("--log-low-conf", action="store_true", help="Log borderline/low-confidence detections to separate CSV")
    parser.add_argument("--low-conf-thresh", type=float, default=0.15, help="Threshold for low-confidence logging (default: 0.15)")
    parser.add_argument("--threads", type=int, default=0, help="CPU thread count (0 = auto)")
    parser.add_argument("--io-queue", type=int, default=8, help="Frame queue size for threaded I/O")
    parser.add_argument("--gpu", action="store_true", help="Use GPU if available")
    parser.add_argument("--save-video", action="store_true", help="Save output as mp4")
    parser.add_argument("--output-dir", default="", help="Custom output directory (default: ./output/)")
    parser.add_argument("--config", default="", help="Path to YAML config file (CLI flags override config values)")
    args = parser.parse_args()

    # Merge YAML config (if provided) — CLI flags take precedence over config file
    if args.config and os.path.exists(args.config):
        cfg = load_config(args.config)
        # Set defaults from config, then re-parse so CLI args override
        parser.set_defaults(**cfg)
        args = parser.parse_args()
        print(f"[INFO] Loaded config from {args.config}")

    # Override output directory if --output-dir is specified
    global OUTPUT_DIR
    if args.output_dir:
        OUTPUT_DIR = os.path.abspath(args.output_dir)
        _ensure_output_dirs(OUTPUT_DIR)
        print(f"[INFO] Output directory: {OUTPUT_DIR}")

    if args.export_onnx:
        export_onnx_model(args.model, args.imgsz, args.gpu)
        return

    if args.evaluate:
        if not args.eval_data:
            print("[ERROR] --evaluate requires --eval-data path/to/data.yaml")
            return
        evaluate_model(args.model, args.eval_data, args.imgsz, args.gpu)
        return

    # Validate mode 2 source
    if args.mode == 2 and args.source == "0":
        print("[ERROR] Mode 2 requires a video file: --source path/to/video.mp4")
        return
    if args.mode == 2 and not os.path.exists(args.source):
        print(f"[ERROR] File not found: {args.source}")
        return

    configured_threads = configure_runtime_threads(use_gpu=args.gpu, requested_threads=args.threads or None)
    model, colors = load_model(args.model, use_gpu=args.gpu)
    class_ids, unresolved = resolve_class_ids(model, args.classes, args.preset or None)
    snapshot_classes, snapshot_unresolved = resolve_class_names(model, args.snapshot_classes)

    if unresolved:
        print("[WARN] These classes are not in COCO and will be ignored:")
        print("       " + ", ".join(unresolved))
        print("       For example, 'notes' needs custom training.")
    if snapshot_unresolved:
        print("[WARN] These snapshot classes are not in COCO and will be ignored:")
        print("       " + ", ".join(snapshot_unresolved))

    try:
        source = int(args.source)
    except ValueError:
        source = args.source
    cap    = ThreadedVideoCapture(source, queue_size=max(2, args.io_queue)).start()
    if not cap.isOpened():
        print(f"[ERROR] Cannot open source: {args.source}")
        return

    mode_name = "Webcam + Tracking" if args.mode == 1 else f"Video: {args.source}"
    print(f"\n[INFO] MODE {args.mode} -- {mode_name}")
    print(f"[INFO] Model: {normalize_model_name(args.model)} | Conf: {args.conf} | GPU: {args.gpu}")
    print(f"[INFO] IO queue: {max(2, args.io_queue)} | Threads: {configured_threads}")
    print(f"[INFO] Image size: {args.imgsz} | ROI line: {args.line_y:.2f}")
    if class_ids is None:
        print("[INFO] Classes: all COCO classes")
    else:
        chosen = ", ".join(model.names[idx] for idx in class_ids)
        print(f"[INFO] Classes: {chosen}")
    if snapshot_classes:
        print(f"[INFO] Auto snapshots: {', '.join(sorted(snapshot_classes))}")
    print("[INFO] Press Q to quit.\n")

    writer = None
    if args.save_video or args.mode == 2:
        fourcc   = cv2.VideoWriter_fourcc(*"mp4v")
        fps_raw  = cap.get(cv2.CAP_PROP_FPS)
        if not fps_raw:
            fps_raw = 25.0
            print("[WARN] Could not read video FPS — defaulting to 25.0")
        fps_src  = fps_raw
        w, h     = int(cap.get(3)), int(cap.get(4))
        out_path = os.path.join(OUTPUT_DIR, "videos", f"output_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4")
        writer   = ThreadedVideoWriter(out_path, fourcc, fps_src, (w, h))
        print(f"[INFO] Output video -> {out_path}")

    _run_loop(
        cap,
        model,
        colors,
        args.conf,
        args.mode,
        writer,
        class_ids=class_ids,
        imgsz=args.imgsz,
        line_y_ratio=args.line_y,
        auto_snapshot_classes=snapshot_classes,
        show_speed=args.show_speed,
        trail_length=args.trail_length if args.trails else 0,
        log_low_conf=args.log_low_conf,
        low_conf_threshold=args.low_conf_thresh,
        zone_points_str=args.zone_points,
        ppm=args.ppm,
    )


if __name__ == "__main__":
    main()

