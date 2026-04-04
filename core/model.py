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


def normalize_model_name(model_name: str) -> str:
    """Append `.pt` when the user passes a bare YOLO model name like `yolov8m`."""
    root, ext = os.path.splitext(model_name)
    return model_name if ext else f"{root}.pt"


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

    model = YOLO(model_name)

    if is_onnx:
        print(f"[INFO] ONNX model loaded: {model_name} (onnxruntime backend)")
    else:
        if use_gpu and not torch.cuda.is_available():
            print("[WARN] CUDA GPU requested, but this PyTorch build has no CUDA support.")
            print("[WARN] Falling back to CPU. Install CUDA-enabled PyTorch to use --gpu.")
            use_gpu = False

        device = "cuda" if use_gpu else "cpu"
        model.to(device)
        print(f"[INFO] YOLOv8 loaded: {model_name} | device={device.upper()} | {len(model.names)} classes")

    rng = np.random.default_rng(seed=42)
    colors = rng.integers(50, 255, size=(len(model.names), 3)).tolist()

    return model, colors


def export_onnx_model(model_name: str, imgsz: int, use_gpu: bool):
    """Export the selected YOLO model to ONNX format for deployment."""
    model_path = normalize_model_name(model_name)
    export_model = YOLO(model_path)
    half = use_gpu and torch.cuda.is_available()
    print(f"[INFO] Exporting {model_path} -> ONNX | imgsz={imgsz} | half={half}")
    onnx_path = export_model.export(format="onnx", imgsz=imgsz, dynamic=True, half=half)
    print(f"[INFO] ONNX export complete -> {onnx_path}")


def evaluate_model(model_name: str, data_yaml: str, imgsz: int, use_gpu: bool):
    """
    Run model validation to compute standard object detection metrics:
      mAP@0.5, mAP@0.5:0.95, Precision, Recall.

    Results are printed and saved to CSV.
    """
    model_path = normalize_model_name(model_name)
    model = YOLO(model_path)
    device = "cuda" if use_gpu and torch.cuda.is_available() else "cpu"

    print(f"[INFO] Evaluating {model_path} on {data_yaml} | device={device} | imgsz={imgsz}")
    results = model.val(data=data_yaml, imgsz=imgsz, device=device, verbose=True)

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

    csv_path = os.path.join(OUTPUT_DIR, "eval", f"eval_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
    pd.DataFrame([metrics]).to_csv(csv_path, index=False)
    print(f"[INFO] Evaluation results saved -> {csv_path}")
    return metrics
