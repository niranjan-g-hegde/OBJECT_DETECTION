# ---- YOLOv8 Object Detection API ----
#
# Build & run:
#   docker build -t yolov8-api .
#   docker run -p 8000:8000 yolov8-api
#
# Environment variables:
#   YOLO_MODEL   — model file name (default: yolov8n.pt)
#   YOLO_CONF    — confidence threshold (default: 0.45)
#   MAX_FILE_MB  — max upload size in MB (default: 50)
#   CORS_ORIGINS — comma-separated allowed origins (default: *)

FROM python:3.12-slim AS base

LABEL maintainer="niran" \
      version="1.0" \
      description="YOLOv8 real-time object detection REST API"

# Prevent Python from writing .pyc and enable unbuffered output for logs
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# System deps for OpenCV headless
RUN apt-get update && \
    apt-get install -y --no-install-recommends libgl1 libglib2.0-0 curl && \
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

# Security: run as non-root user
RUN useradd -m -u 1000 appuser && \
    chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

# Health check using curl (faster than Python subprocess)
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

CMD ["uvicorn", "api_server:app", "--host", "0.0.0.0", "--port", "8000"]
