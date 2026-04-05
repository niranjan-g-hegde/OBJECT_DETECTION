#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Simple Streamlit UI for the YOLOv8 object detection project.

Usage:
  streamlit run app_streamlit.py
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import cv2
import streamlit as st

import YOLO_object_detection_using_opencv_and_python_in_real_time as detector


def process_video(video_path: str, model_name: str, conf: float, imgsz: int, preset: str, use_tracking: bool) -> Path:
    cap = None
    writer = None
    out_dir = None
    try:
        model, colors = detector.load_model(model_name, use_gpu=False)
        class_ids, _ = detector.resolve_class_ids(model, "", preset or None)

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open uploaded video: {video_path}")

        fps_src = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        out_dir = Path(tempfile.mkdtemp(prefix="cv-ui-output-"))
        out_path = out_dir / "processed.mp4"
        writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps_src, (width, height))
        if not writer.isOpened():
            raise RuntimeError("Failed to open video writer — codec may be unavailable.")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if use_tracking:
                results = model.track(frame, conf=conf, persist=True, verbose=False, classes=class_ids, imgsz=imgsz)[0]
            else:
                results = model.predict(frame, conf=conf, verbose=False, classes=class_ids, imgsz=imgsz)[0]

            frame, detected = detector.draw_boxes(frame, results, colors, 1 if use_tracking else 2)

            # Build per-class counts for the HUD
            class_counts = {}
            for d in detected:
                name = d.get("class", "unknown")
                class_counts[name] = class_counts.get(name, 0) + 1

            frame = detector.draw_hud(
                frame, fps=0.0, inf_ms=0.0,
                n_objects=len(detected), conf_thresh=conf,
                mode=1 if use_tracking else 2,
                class_counts=class_counts,
            )
            writer.write(frame)

        return out_path

    except Exception:
        # Clean up temp directory on failure
        if out_dir and out_dir.exists():
            import shutil
            shutil.rmtree(out_dir, ignore_errors=True)
        raise

    finally:
        if cap is not None:
            cap.release()
        if writer is not None:
            writer.release()


def main():
    st.set_page_config(page_title="YOLOv8 Detector", layout="wide")
    st.title("YOLOv8 Object Detection Demo")
    st.write("Upload a video, choose options, and generate a processed output video.")

    uploaded = st.file_uploader("Upload video", type=["mp4", "avi", "mov", "mkv"])
    model_name = st.selectbox("Model", ["yolov8n", "yolov8s", "yolov8m"])
    preset = st.selectbox("Class preset", ["", "everyday", "traffic", "desk"], format_func=lambda x: x or "all COCO classes")
    conf = st.slider("Confidence threshold", 0.1, 0.9, 0.5, 0.05)
    imgsz = st.select_slider("Image size", options=[416, 512, 640, 768], value=640)
    use_tracking = st.checkbox("Enable tracking", value=True)

    if uploaded and st.button("Run detection"):
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded.name).suffix) as tmp:
                tmp.write(uploaded.read())
                tmp_path = tmp.name

            with st.spinner("Processing video..."):
                output_path = process_video(tmp_path, model_name, conf, imgsz, preset, use_tracking)

            st.success("Done")
            st.video(str(output_path))
            st.caption(f"Saved output: {output_path}")
        except Exception as e:
            st.error(f"Processing failed: {e}")
        finally:
            if tmp_path and Path(tmp_path).exists():
                Path(tmp_path).unlink(missing_ok=True)


if __name__ == "__main__":
    main()
