#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
main.py — CLI Entry Point for YOLOv8 Object Detection
======================================================

Usage:
  python main.py --mode 1                              # webcam + tracking
  python main.py --mode 2 --source video.mp4           # video file
  python main.py --mode 1 --preset everyday --conf 0.4 # filtered classes
  python main.py --config config.yaml                  # load from YAML
  python main.py --evaluate --eval-data data.yaml      # compute mAP
  python main.py --export-onnx --model yolov8m         # export to ONNX

Live keyboard controls:
  Q / ESC  — quit
  S        — save snapshot
  G        — save analytics chart
  +  /  =  — raise confidence by 0.05
  -        — lower confidence by 0.05
"""

import argparse
import os
import sys
from datetime import datetime

import cv2

from core.config import DEFAULT_CONF, OUTPUT_DIR, _ensure_output_dirs, load_config
from core.detection import resolve_class_ids, resolve_class_names
from core.engine import run_loop
from core.model import evaluate_model, export_onnx_model, load_model, normalize_model_name
from core.video import ThreadedVideoCapture, ThreadedVideoWriter, configure_runtime_threads

# Allow overriding OUTPUT_DIR at runtime
import core.config as _cfg


def main():
    parser = argparse.ArgumentParser(
        description="YOLOv8 Object Detection -- Two Modes",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "--mode", type=int, default=1, choices=[1, 2],
        help="1 = Webcam + ByteTrack Tracking (default)\n2 = Video file detection",
    )
    parser.add_argument(
        "--source", default="0",
        help="Mode 1: 0 = default webcam\nMode 2: path to video file",
    )
    parser.add_argument("--conf", type=float, default=DEFAULT_CONF, help=f"Confidence threshold (default: {DEFAULT_CONF})")
    parser.add_argument("--model", default="yolov8n", help="Model name or path")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size")
    parser.add_argument("--classes", default="", help="Comma-separated classes to detect")
    parser.add_argument("--preset", default="", choices=["", "everyday", "traffic", "desk"], help="Built-in class group")
    parser.add_argument("--line-y", type=float, default=0.6, help="ROI line position (fraction of height)")
    parser.add_argument("--snapshot-classes", default="", help="Auto-save snapshots for these classes")
    parser.add_argument("--show-speed", action="store_true", help="Overlay speed for tracked objects")
    parser.add_argument("--ppm", type=float, default=0.0, help="Pixels per meter for speed calibration")
    parser.add_argument("--zone-points", default="", help='Polygon zone vertices as "x1,y1 x2,y2 ..."')
    parser.add_argument("--trails", action="store_true", help="Draw motion trails (Mode 1)")
    parser.add_argument("--trail-length", type=int, default=40, help="Trail history length (default: 40)")
    parser.add_argument("--export-onnx", action="store_true", help="Export model to ONNX and exit")
    parser.add_argument("--evaluate", action="store_true", help="Run mAP evaluation and exit")
    parser.add_argument("--eval-data", default="", help="data.yaml path for evaluation")
    parser.add_argument("--log-low-conf", action="store_true", help="Log borderline detections to CSV")
    parser.add_argument("--low-conf-thresh", type=float, default=0.15, help="Low-confidence threshold")
    parser.add_argument("--threads", type=int, default=0, help="CPU thread count (0 = auto)")
    parser.add_argument("--io-queue", type=int, default=8, help="Frame queue size for threaded I/O")
    parser.add_argument("--gpu", action="store_true", help="Use GPU if available")
    parser.add_argument("--save-video", action="store_true", help="Save output as mp4")
    parser.add_argument("--output-dir", default="", help="Custom output directory")
    parser.add_argument("--config", default="", help="Path to YAML config file")
    args = parser.parse_args()

    # Merge YAML config if provided
    if args.config and os.path.exists(args.config):
        cfg = load_config(args.config)
        parser.set_defaults(**cfg)
        args = parser.parse_args()
        print(f"[INFO] Loaded config from {args.config}")

    # Override output directory
    if args.output_dir:
        _cfg.OUTPUT_DIR = os.path.abspath(args.output_dir)
        _ensure_output_dirs(_cfg.OUTPUT_DIR)
        print(f"[INFO] Output directory: {_cfg.OUTPUT_DIR}")

    if args.export_onnx:
        export_onnx_model(args.model, args.imgsz, args.gpu)
        return

    if args.evaluate:
        if not args.eval_data:
            print("[ERROR] --evaluate requires --eval-data path/to/data.yaml")
            sys.exit(1)
        evaluate_model(args.model, args.eval_data, args.imgsz, args.gpu)
        return

    # Validate mode 2 source
    if args.mode == 2 and args.source == "0":
        print("[ERROR] Mode 2 requires a video file: --source path/to/video.mp4")
        sys.exit(1)
    if args.mode == 2 and not os.path.exists(args.source):
        print(f"[ERROR] File not found: {args.source}")
        sys.exit(1)

    configured_threads = configure_runtime_threads(use_gpu=args.gpu, requested_threads=args.threads or None)
    model, colors = load_model(args.model, use_gpu=args.gpu)
    class_ids, unresolved = resolve_class_ids(model, args.classes, args.preset or None)
    snapshot_classes, snapshot_unresolved = resolve_class_names(model, args.snapshot_classes)

    if unresolved:
        print("[WARN] These classes are not in COCO and will be ignored:")
        print("       " + ", ".join(unresolved))
    if snapshot_unresolved:
        print("[WARN] These snapshot classes are not in COCO and will be ignored:")
        print("       " + ", ".join(snapshot_unresolved))

    try:
        source = int(args.source)
    except ValueError:
        source = args.source
    cap = ThreadedVideoCapture(source, queue_size=max(2, args.io_queue)).start()
    if not cap.isOpened():
        print(f"[ERROR] Cannot open source: {args.source}")
        sys.exit(1)

    mode_name = "Webcam + Tracking" if args.mode == 1 else f"Video: {args.source}"
    print(f"\n[INFO] MODE {args.mode} -- {mode_name}")
    print(f"[INFO] Model: {normalize_model_name(args.model)} | Conf: {args.conf} | GPU: {args.gpu}")
    print(f"[INFO] IO queue: {max(2, args.io_queue)} | Threads: {configured_threads}")
    print(f"[INFO] Image size: {args.imgsz} | ROI line: {args.line_y:.2f}")
    if class_ids is None:
        print("[INFO] Classes: all COCO classes")
    else:
        chosen = ", ".join(model.names[idx] for idx in class_ids if idx in model.names)
        print(f"[INFO] Classes: {chosen}")
    if snapshot_classes:
        print(f"[INFO] Auto snapshots: {', '.join(sorted(snapshot_classes))}")
    print("[INFO] Press Q to quit.\n")

    writer = None
    if args.save_video or args.mode == 2:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        fps_raw = cap.get(cv2.CAP_PROP_FPS)
        if not fps_raw:
            fps_raw = 25.0
            print("[WARN] Could not read video FPS -- defaulting to 25.0")
        fps_src = fps_raw
        w, h = int(cap.get(3)), int(cap.get(4))
        out_path = os.path.join(
            _cfg.OUTPUT_DIR, "videos",
            f"output_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4",
        )
        writer = ThreadedVideoWriter(out_path, fourcc, fps_src, (w, h))
        print(f"[INFO] Output video -> {out_path}")

    run_loop(
        cap, model, colors, args.conf, args.mode, writer,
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
