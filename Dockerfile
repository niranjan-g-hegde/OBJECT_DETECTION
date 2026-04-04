# ---- YOLOv8 Object Detection API ----
# Multi-stage build: keep final image lean (~1.2 GB)
#
# Build & run:
#   docker build -t yolov8-api .
#   docker run -p 8000:8000 yolov8-api
#
# Environment variables:
#   YOLO_MODEL  — model file name (default: yolov8n.pt)
#   YOLO_CONF   — confidence threshold (default: 0.45)

FROM python:3.12-slim AS base

# Prevent Python from writing .pyc and enable unbuffered output for logs
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# System deps for OpenCV headless
RUN apt-get update && \
    apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python deps first (layer caching)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY YOLO_object_detection_using_opencv_and_python_in_real_time.py .
COPY api_server.py .
COPY config.yaml .

# Download the default model at build time so startup is instant
RUN python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')"

EXPOSE 8000

# Health check: hit /health every 30s
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["uvicorn", "api_server:app", "--host", "0.0.0.0", "--port", "8000"]
