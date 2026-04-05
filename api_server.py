"""
FastAPI REST API for YOLOv8 Object Detection.

Provides HTTP endpoints for running inference on uploaded images.
Includes bearer-token authentication, file-size validation, CORS,
request logging, and audit trails.

Usage:
    uvicorn api_server:app --host 0.0.0.0 --port 8000

Endpoints:
    POST /detect   — Upload an image, receive JSON detections (auth required)
    GET  /health   — Health check (public)
    GET  /classes  — List available COCO class names (auth required)

Environment variables:
    YOLO_MODEL     — Model file (default: yolov8n.pt)
    YOLO_CONF      — Confidence threshold (default: 0.45)
    MAX_FILE_MB    — Max upload size in MB (default: 50)
    API_TOKEN      — Bearer token for authentication (required in production)
"""

import logging
import os
import time

import cv2
import numpy as np
from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from YOLO_object_detection_using_opencv_and_python_in_real_time import load_model

# ---------------------------------------------------------------------------
# Logging — audit trail for all API requests (important for surveillance)
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("yolov8-api")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
MODEL_NAME   = os.getenv("YOLO_MODEL", "yolov8n.pt")
CONFIDENCE   = float(os.getenv("YOLO_CONF", "0.45"))
MAX_FILE_MB  = int(os.getenv("MAX_FILE_MB", "50"))
MAX_FILE_SIZE = MAX_FILE_MB * 1024 * 1024  # bytes
API_TOKEN    = os.getenv("API_TOKEN", "")  # empty = auth disabled (dev mode)
if not API_TOKEN:
    logger.warning("API_TOKEN not set — authentication disabled. Set API_TOKEN env var in production.")

# ---------------------------------------------------------------------------
# Authentication — bearer token via Authorization header
# ---------------------------------------------------------------------------
security = HTTPBearer(auto_error=False)


def verify_token(creds: HTTPAuthorizationCredentials = Depends(security)):
    """Reject requests when API_TOKEN is set and the bearer token doesn't match."""
    if not API_TOKEN:
        return  # auth disabled in dev mode
    if creds is None or creds.credentials != API_TOKEN:
        raise HTTPException(status_code=401, detail="Invalid or missing API token")

# ---------------------------------------------------------------------------
# Startup: load the model once when the server starts
# ---------------------------------------------------------------------------
try:
    model, colors = load_model(MODEL_NAME, use_gpu=False)
    class_names = model.names  # {0: 'person', 1: 'bicycle', ...}
    logger.info("Model loaded: %s (%d classes)", MODEL_NAME, len(class_names))
except Exception as e:
    logger.error("Failed to load model '%s': %s", MODEL_NAME, e)
    raise SystemExit(1)

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------
app = FastAPI(
    title="YOLOv8 Detection API",
    description="Upload an image and get object detection results.",
    version="1.0.0",
)

# CORS — allows browser-based clients (dashboards, web UIs) to call the API
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ORIGINS", "*").split(","),
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/health")
def health():
    """Simple health check."""
    return {"status": "ok", "model": MODEL_NAME}


@app.get("/classes", dependencies=[Depends(verify_token)])
def list_classes():
    """Return all class names the model can detect."""
    return {"classes": class_names}


@app.post("/detect", dependencies=[Depends(verify_token)])
async def detect(
    request: Request,
    file: UploadFile = File(..., description="Image file (JPEG/PNG)"),
    conf: float = Query(CONFIDENCE, ge=0.05, le=1.0, description="Confidence threshold"),
):
    """
    Run YOLOv8 inference on an uploaded image.

    Returns a JSON list of detections with bounding boxes, class names,
    and confidence scores.
    """
    client_ip = request.client.host if request.client else "unknown"
    safe_filename = os.path.basename(file.filename or "unknown") if file.filename else "unknown"
    logger.info("[DETECT] ip=%s file=%s conf=%.2f", client_ip, safe_filename, conf)

    # Read image bytes and enforce file size limit
    contents = await file.read()
    if len(contents) > MAX_FILE_SIZE:
        logger.warning("[REJECT] ip=%s file too large (%d bytes)", client_ip, len(contents))
        return JSONResponse(
            status_code=413,
            content={"error": f"File too large. Max allowed: {MAX_FILE_MB}MB."},
        )

    nparr = np.frombuffer(contents, np.uint8)
    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if frame is None:
        logger.warning("[REJECT] ip=%s could not decode image", client_ip)
        return JSONResponse(
            status_code=400,
            content={"error": "Could not decode image. Send a valid JPEG or PNG."},
        )

    # Validate decoded image has expected format (3-channel, 8-bit)
    if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
        logger.warning("[REJECT] ip=%s unexpected image format: shape=%s dtype=%s", client_ip, frame.shape, frame.dtype)
        return JSONResponse(
            status_code=400,
            content={"error": "Invalid image format. Expected 3-channel 8-bit image."},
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
                "class_name": class_names.get(cls_id, f"class_{cls_id}"),
                "confidence": round(score, 4),
                "bbox": {
                    "x1": int(x1), "y1": int(y1),
                    "x2": int(x2), "y2": int(y2),
                },
            })

    logger.info(
        "[RESULT] ip=%s %dx%d %d detections in %.0fms",
        client_ip, w, h, len(detections), inference_ms,
    )

    return {
        "image_size": {"width": w, "height": h},
        "inference_ms": round(inference_ms, 1),
        "num_detections": len(detections),
        "detections": detections,
    }
