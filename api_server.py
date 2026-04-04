"""
FastAPI REST API for YOLOv8 Object Detection.

Provides a simple HTTP endpoint for running inference on uploaded images.

Usage:
    uvicorn api_server:app --host 0.0.0.0 --port 8000

Endpoints:
    POST /detect   — Upload an image, receive JSON detections
    GET  /health   — Health check
    GET  /classes  — List available COCO class names
"""

import io
import os
import time

import cv2
import numpy as np
from fastapi import FastAPI, File, Query, UploadFile
from fastapi.responses import JSONResponse

from YOLO_object_detection_using_opencv_and_python_in_real_time import load_model

# ---------------------------------------------------------------------------
# Startup: load the model once when the server starts
# ---------------------------------------------------------------------------
MODEL_NAME = os.getenv("YOLO_MODEL", "yolov8n.pt")
CONFIDENCE = float(os.getenv("YOLO_CONF", "0.45"))

model, colors = load_model(MODEL_NAME, use_gpu=False)
class_names = model.names  # {0: 'person', 1: 'bicycle', ...}

app = FastAPI(
    title="YOLOv8 Detection API",
    description="Upload an image and get object detection results.",
    version="1.0.0",
)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/health")
def health():
    """Simple health check."""
    return {"status": "ok", "model": MODEL_NAME}


@app.get("/classes")
def list_classes():
    """Return all class names the model can detect."""
    return {"classes": class_names}


@app.post("/detect")
async def detect(
    file: UploadFile = File(..., description="Image file (JPEG/PNG)"),
    conf: float = Query(CONFIDENCE, ge=0.05, le=1.0, description="Confidence threshold"),
):
    """
    Run YOLOv8 inference on an uploaded image.

    Returns a JSON list of detections with bounding boxes, class names,
    and confidence scores.
    """
    # Read image bytes and decode with OpenCV
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if frame is None:
        return JSONResponse(
            status_code=400,
            content={"error": "Could not decode image. Send a valid JPEG or PNG."},
        )

    h, w = frame.shape[:2]
    t0 = time.perf_counter()

    # Run inference
    results = model.predict(frame, conf=conf, verbose=False)
    inference_ms = (time.perf_counter() - t0) * 1000

    detections = []
    for r in results:
        boxes = r.boxes
        for i in range(len(boxes)):
            x1, y1, x2, y2 = boxes.xyxy[i].tolist()
            cls_id = int(boxes.cls[i])
            score = float(boxes.conf[i])
            detections.append({
                "class_id": cls_id,
                "class_name": class_names[cls_id],
                "confidence": round(score, 4),
                "bbox": {
                    "x1": int(x1), "y1": int(y1),
                    "x2": int(x2), "y2": int(y2),
                },
            })

    return {
        "image_size": {"width": w, "height": h},
        "inference_ms": round(inference_ms, 1),
        "num_detections": len(detections),
        "detections": detections,
    }
