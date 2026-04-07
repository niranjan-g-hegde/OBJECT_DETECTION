"""
core/model.py — Model Loading & Management
===========================================
Handles YOLOv8 model loading (.pt and .onnx), name normalization,
ONNX export, and evaluation metrics (mAP, precision, recall).

Interview explanation:
  "Model management is separated so the API server, Streamlit app,
   and CLI all load models the same way — no code duplication."
"""

import os
from datetime import datetime

import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO

from .config import OUTPUT_DIR


# ── Name Normalization ────────────────────────────────────────────────────────
# Users can pass "yolov8m" without extension; we auto-append ".pt"

def normalize_model_name(model_name: str) -> str:
    """Append `.pt` when the user passes a bare YOLO model name like `yolov8m`."""
    root, ext = os.path.splitext(model_name)
    return model_name if ext else f"{root}.pt"


# ── Model Loading ────────────────────────────────────────────────────────────
# Supports both .pt (PyTorch) and .onnx (ONNX Runtime) model files.
# Returns (model, colors) — colors are consistent per class for drawing.

def load_model(model_name: str = "yolov8n.pt", use_gpu: bool = False):
    """
    Load a pretrained YOLOv8 model (PyTorch .pt or ONNX .onnx).

    Model size options (speed vs accuracy trade-off):
      yolov8n  — nano    fastest  ~3ms/frame   mAP 37.3
      yolov8s  — small           ~6ms/frame   mAP 44.9
      yolov8m  — medium          ~12ms/frame  mAP 50.2
      yolov8l  — large           ~20ms/frame  mAP 52.9
      yolov8x  — xlarge slowest  ~40ms/frame  mAP 53.9

    Returns:
      model  — the loaded YOLO model, ready to run
      colors — one unique color per class (for drawing boxes)
    """
    model_name = normalize_model_name(model_name)
    is_onnx = model_name.endswith(".onnx")

    # Validate model file exists before attempting to load
    if os.path.sep in model_name or os.path.exists(model_name):
        if not os.path.isfile(model_name):
            raise FileNotFoundError(
                f"Model file not found: {model_name}\n"
                f"  Download with: yolo detect predict model={os.path.basename(model_name)}"
            )

    # Ultralytics YOLO() auto-detects .pt vs .onnx and loads the right backend
    try:
        model = YOLO(model_name)
    except Exception as e:
        raise RuntimeError(f"Failed to load model '{model_name}': {e}") from e

    if is_onnx:
        # ONNX models use onnxruntime — typically 1.5-3x faster on CPU
        print(f"[INFO] ONNX model loaded: {model_name} (onnxruntime backend)")
    else:
        # PyTorch models: check GPU availability, fallback to CPU if needed
        if use_gpu and not torch.cuda.is_available():
            print("[WARN] CUDA GPU requested, but this PyTorch build has no CUDA support.")
            print("[WARN] Falling back to CPU. Install CUDA-enabled PyTorch to use --gpu.")
            use_gpu = False

        device = "cuda" if use_gpu else "cpu"
        model.to(device)
        print(f"[INFO] YOLOv8 loaded: {model_name} | device={device.upper()} | {len(model.names)} classes")

    # Generate a unique, reproducible color per class for bounding box drawing
    rng = np.random.default_rng(seed=42)
    colors = rng.integers(50, 255, size=(len(model.names), 3)).tolist()

    return model, colors


# ── ONNX Export ──────────────────────────────────────────────────────────────
# Converts a .pt model to ONNX format for faster CPU inference in production.
# Dynamic shapes allow variable input sizes without re-exporting.

def export_onnx_model(model_name: str, imgsz: int, use_gpu: bool):
    """Export the selected YOLO model to ONNX format for deployment."""
    model_path = normalize_model_name(model_name)
    try:
        export_model = YOLO(model_path)
    except Exception as e:
        raise RuntimeError(f"Failed to load model for ONNX export '{model_path}': {e}") from e
    half = use_gpu and torch.cuda.is_available()  # FP16 only on GPU
    print(f"[INFO] Exporting {model_path} -> ONNX | imgsz={imgsz} | half={half}")
    try:
        onnx_path = export_model.export(format="onnx", imgsz=imgsz, dynamic=True, half=half)
    except Exception as e:
        raise RuntimeError(f"ONNX export failed for '{model_path}': {e}") from e
    print(f"[INFO] ONNX export complete -> {onnx_path}")


# ── Model Evaluation ─────────────────────────────────────────────────────────
# Runs the model against a validation dataset and computes standard
# object detection metrics: mAP@0.5, mAP@0.5:0.95, Precision, Recall.
# Results are printed to console AND saved to CSV for later comparison.

def evaluate_model(model_name: str, data_yaml: str, imgsz: int, use_gpu: bool):
    """
    Run model validation to compute standard object detection metrics:
      mAP@0.5, mAP@0.5:0.95, Precision, Recall, F1-Score, Fitness.

    Per-class AP@0.5 and AP@0.5:0.95 are also reported and saved when
    the dataset provides named class annotations.

    Returns a dict with keys: model, dataset, mAP50, mAP50_95,
    precision, recall, f1_score, fitness, per_class.
    """
    model_path = normalize_model_name(model_name)
    try:
        model = YOLO(model_path)
    except Exception as e:
        raise RuntimeError(f"Failed to load model for evaluation '{model_path}': {e}") from e
    device = "cuda" if use_gpu and torch.cuda.is_available() else "cpu"

    # Ultralytics .val() runs the full COCO-style evaluation pipeline
    print(f"[INFO] Evaluating {model_path} on {data_yaml} | device={device} | imgsz={imgsz}")
    results = model.val(data=data_yaml, imgsz=imgsz, device=device, verbose=True)

    # Extract core metrics from the results object
    precision = float(results.box.mp)
    recall = float(results.box.mr)
    map50 = float(results.box.map50)
    map50_95 = float(results.box.map)

    # F1-score: harmonic mean of precision and recall
    f1_score = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    # Fitness score: Ultralytics' weighted composite (0.1 * mAP50 + 0.9 * mAP50:95)
    fitness = 0.1 * map50 + 0.9 * map50_95

    metrics = {
        "model": model_path,
        "dataset": data_yaml,
        "mAP50": map50,           # mAP at IoU=0.5
        "mAP50_95": map50_95,     # mAP averaged over IoU 0.5-0.95
        "precision": precision,    # mean precision across classes
        "recall": recall,          # mean recall across classes
        "f1_score": f1_score,      # harmonic mean of precision and recall
        "fitness": fitness,        # weighted composite: 0.1*mAP50 + 0.9*mAP50_95
    }

    # Per-class metrics (available when the dataset has named classes)
    per_class_rows = []
    try:
        ap50_list = results.box.ap50.tolist() if hasattr(results.box.ap50, "tolist") else list(results.box.ap50)
        maps_list = results.box.maps.tolist() if hasattr(results.box.maps, "tolist") else list(results.box.maps)
        class_indices = (
            results.box.ap_class_index.tolist()
            if hasattr(results.box.ap_class_index, "tolist")
            else list(results.box.ap_class_index)
        )
        class_names_map = model.names if hasattr(model, "names") else {}
        for idx, cls_idx in enumerate(class_indices):
            cls_name = class_names_map.get(int(cls_idx), f"class_{cls_idx}")
            row = {
                "model": model_path,
                "dataset": data_yaml,
                "class": cls_name,
                "AP50": round(float(ap50_list[idx]), 4) if idx < len(ap50_list) else None,
                "AP50_95": round(float(maps_list[idx]), 4) if idx < len(maps_list) else None,
            }
            per_class_rows.append(row)
    except (AttributeError, IndexError, TypeError):
        pass  # per-class data not available for this model/dataset combination

    print("\n" + "=" * 50)
    print("  EVALUATION RESULTS")
    print("=" * 50)
    print(f"  Model       : {metrics['model']}")
    print(f"  Dataset     : {metrics['dataset']}")
    print(f"  mAP@0.5     : {metrics['mAP50']:.4f}")
    print(f"  mAP@0.5:0.95: {metrics['mAP50_95']:.4f}")
    print(f"  Precision   : {metrics['precision']:.4f}")
    print(f"  Recall      : {metrics['recall']:.4f}")
    print(f"  F1-Score    : {metrics['f1_score']:.4f}")
    print(f"  Fitness     : {metrics['fitness']:.4f}")
    if per_class_rows:
        print("\n  Per-class AP:")
        print(f"  {'Class':<20} {'AP@0.5':>8} {'AP@0.5:0.95':>12}")
        print("  " + "-" * 42)
        for row in per_class_rows:
            ap50_val = f"{row['AP50']:.4f}" if row['AP50'] is not None else "  N/A"
            ap5095_val = f"{row['AP50_95']:.4f}" if row['AP50_95'] is not None else "        N/A"
            print(f"  {row['class']:<20} {ap50_val:>8} {ap5095_val:>12}")
    print("=" * 50)

    # Save aggregate metrics to CSV so multiple evaluations can be compared over time
    csv_path = os.path.join(OUTPUT_DIR, "eval", f"eval_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
    pd.DataFrame([metrics]).to_csv(csv_path, index=False)
    print(f"[INFO] Evaluation results saved -> {csv_path}")

    # Save per-class metrics to a separate CSV when available
    if per_class_rows:
        per_class_csv = csv_path.replace("eval_results_", "eval_per_class_", 1)
        pd.DataFrame(per_class_rows).to_csv(per_class_csv, index=False)
        print(f"[INFO] Per-class results saved  -> {per_class_csv}")

    metrics["per_class"] = per_class_rows
    return metrics
