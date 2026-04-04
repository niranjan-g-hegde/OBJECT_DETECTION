# Real-Time Object Detection and Tracking with YOLOv8

This project is a production-style YOLOv8 demo built for interview discussion and practical CV experimentation.

It supports:
- live webcam detection with **ByteTrack-based object tracking**
- video-file detection mode
- **unique object counting** with live per-class HUD
- **line crossing / ROI counting**
- **polygon zone intrusion detection**
- **motion trails** with fading polylines
- **speed estimation** (px/s or calibrated km/h)
- **best-frame capture** per tracked object
- **low-confidence / false-positive logging**
- **track ID logging** in CSV with zone and speed fields
- optional **auto snapshots** for selected classes
- analytics charts and session summaries
- **evaluation metrics** (mAP, precision, recall)
- **ONNX export and inference** (onnxruntime backend)
- **YAML config file** for all settings
- **FastAPI REST API** for HTTP-based inference
- **Docker** deployment with health checks
- **47 pytest unit tests**
- a simple Streamlit UI for uploaded videos

## Main capabilities

| Feature | What it does | Why it matters |
|---|---|---|
| YOLOv8 detection | Detects common COCO objects in real time | Core CV pipeline |
| ByteTrack tracking | Assigns persistent IDs across frames | Makes analytics possible |
| Unique ID counting | Counts how many different tracked objects appeared | Useful for people/vehicle counting |
| Per-class HUD | Shows live class-wise counts on frame | At-a-glance awareness |
| ROI line crossing | Counts tracked objects that cross a virtual line | Common traffic/security use case |
| Zone intrusion | Counts objects inside a polygon region | Area-based monitoring |
| Motion trails | Draws fading polyline per track ID | Visual motion history |
| Speed estimation | px/s default, km/h with `--ppm` calibration | Real-world speed measurement |
| Best frame capture | Saves highest-confidence crop per track ID | Evidence / analytics |
| Low-conf logging | Logs borderline detections to separate CSV | False-positive analysis |
| CSV logging | Saves frame, class, confidence, center, track ID, line-cross, speed, zone | Real analytics output |
| Snapshot automation | Saves images when specific classes are detected | Useful for alerts/evidence |
| Class presets / filters | Focus on selected classes only | Cleaner demos and better speed |
| Thread tuning | Uses CPU resources more effectively | Better practical performance |
| Eval metrics | Computes mAP@0.5, mAP@0.5:0.95, precision, recall | Model benchmarking |
| ONNX export & inference | Export to ONNX; load `.onnx` directly for faster CPU inference | Deployment readiness |
| Config file | YAML config for all settings; CLI overrides | Reproducible experiments |
| FastAPI server | POST `/detect` endpoint for HTTP inference | Microservice deployment |
| Docker | Dockerfile + docker-compose for containerized API | Production deployment |
| Streamlit UI | Upload video and process it through a browser UI | Better demo experience |
| Pytest suite | 47 tests covering all major functions | Code reliability |

## Project modes

### Mode 1: Webcam + Tracking

- Opens the webcam (live feed)
- Runs `model.track(..., persist=True)` — ByteTrack assigns persistent IDs
- Each object keeps the same Track ID across frames
- Supports: unique counting, line crossing, zone intrusion, trails, speed estimation
- Output video saved only if `--save-video` is passed

```powershell
C:\Users\niran\.local\bin\python3.12.exe YOLO_object_detection_using_opencv_and_python_in_real_time.py --mode 1 --model yolov8m --preset everyday
```

### Mode 2: Video File Detection

- Reads a video file (mp4, avi, mkv) frame-by-frame
- Runs `model.predict(...)` — standard per-frame detection, no tracking
- **Automatically saves** annotated output video (`output_*.mp4`)
- Shows progress in console: `[INFO] 150/3000 (5.0%) FPS:25.0`
- Saves CSV log + analytics chart on exit

```powershell
C:\Users\niran\.local\bin\python3.12.exe YOLO_object_detection_using_opencv_and_python_in_real_time.py --mode 2 --source "C:\path\to\video.mp4" --model yolov8m --preset everyday
```

### Mode comparison

| | Mode 1 (Webcam) | Mode 2 (Video File) |
|---|---|---|
| Source | Webcam (live) | Video file (mp4/avi/mkv) |
| Inference | `model.track()` | `model.predict()` |
| Track IDs | ✅ Persistent IDs | ❌ No tracking |
| Line crossing | ✅ | ❌ (no IDs to track) |
| Zone intrusion | ✅ | ✅ |
| Trails | ✅ | ❌ (no IDs) |
| Speed estimation | ✅ | ❌ (no IDs) |
| Auto-save video | Only with `--save-video` | **Always** |
| CSV + Chart | ✅ On exit | ✅ On exit |

## Core pipeline

```text
frame input
  ->
YOLOv8 model load
  ->
detection / tracking
  ->
draw boxes + labels + IDs
  ->
draw ROI line + HUD
  ->
log detections to CSV
  ->
save analytics chart + session summary
```

## Important files

| File | Purpose |
|---|---|
| `YOLO_object_detection_using_opencv_and_python_in_real_time.py` | Main runtime script |
| `api_server.py` | FastAPI REST API server |
| `app_streamlit.py` | Simple web UI |
| `config.yaml` | Default YAML configuration |
| `Dockerfile` | Container build for API server |
| `docker-compose.yml` | Docker Compose for one-command deployment |
| `tests/test_detection.py` | 47 pytest tests |
| `train_custom_yolov8.py` | Fine-tuning entry point |
| `prepare_coco_subset.py` | Downloads a COCO subset and prepares YOLO-format data |
| `datasets/custom_objects/data.yaml` | Training dataset config |

## Install

```powershell
cd C:\Users\niran\OBJECT_DETECTION
C:\Users\niran\.local\bin\python3.12.exe -m pip install --break-system-packages -r requirements.txt
```

## Run the main project

### Webcam tracking

```powershell
C:\Users\niran\.local\bin\python3.12.exe YOLO_object_detection_using_opencv_and_python_in_real_time.py --mode 1 --model yolov8m --preset everyday
```

### Video detection

```powershell
C:\Users\niran\.local\bin\python3.12.exe YOLO_object_detection_using_opencv_and_python_in_real_time.py --mode 2 --source myvideo.mp4 --model yolov8m --preset everyday
```

## Useful runtime options

| Flag | Example | Purpose |
|---|---|---|
| `--mode` | `--mode 1` | `1` = webcam tracking, `2` = video file |
| `--model` | `--model yolov8m` | Choose model size, custom checkpoint, or `.onnx` file |
| `--conf` | `--conf 0.4` | Detection confidence threshold |
| `--imgsz` | `--imgsz 512` | Lower/higher inference image size |
| `--preset` | `--preset everyday` | Focus on common classes |
| `--classes` | `--classes "person,cell phone,bottle"` | Detect only selected classes |
| `--line-y` | `--line-y 0.6` | ROI line position as fraction of frame height |
| `--zone-points` | `--zone-points "0.1,0.1 0.9,0.1 0.9,0.9 0.1,0.9"` | Polygon zone for intrusion detection |
| `--trails` | `--trails` | Draw motion trails behind tracked objects |
| `--trail-length` | `--trail-length 60` | Trail history length (positions) |
| `--show-speed` | `--show-speed` | Overlay estimated speed |
| `--ppm` | `--ppm 25` | Pixels per meter (converts speed to km/h) |
| `--snapshot-classes` | `--snapshot-classes "person,car"` | Auto-save snapshots for selected classes |
| `--log-low-conf` | `--log-low-conf` | Log borderline detections to separate CSV |
| `--low-conf-thresh` | `--low-conf-thresh 0.2` | Low-confidence logging threshold |
| `--evaluate` | `--evaluate --eval-data data.yaml` | Run model evaluation (mAP) and exit |
| `--export-onnx` | `--export-onnx` | Export selected model to ONNX and exit |
| `--config` | `--config config.yaml` | Load settings from YAML config file |
| `--threads` | `--threads 16` | CPU thread count |
| `--io-queue` | `--io-queue 16` | Threaded capture/writer queue size |
| `--save-video` | `--save-video` | Save annotated output video |

## Example commands

### Count and track common objects on webcam

```powershell
C:\Users\niran\.local\bin\python3.12.exe YOLO_object_detection_using_opencv_and_python_in_real_time.py --mode 1 --model yolov8m --preset everyday --threads 16 --io-queue 16
```

### Webcam with trails + speed + zone intrusion (full demo)

```powershell
C:\Users\niran\.local\bin\python3.12.exe YOLO_object_detection_using_opencv_and_python_in_real_time.py --mode 1 --model yolov8m --preset everyday --trails --show-speed --ppm 25 --zone-points "0.2,0.3 0.8,0.3 0.8,0.8 0.2,0.8"
```

### Webcam with trails + speed (no zone)

```powershell
C:\Users\niran\.local\bin\python3.12.exe YOLO_object_detection_using_opencv_and_python_in_real_time.py --mode 1 --model yolov8m --preset everyday --trails --show-speed
```

### Load settings from config file

```powershell
C:\Users\niran\.local\bin\python3.12.exe YOLO_object_detection_using_opencv_and_python_in_real_time.py --config config.yaml
```

### Detect only people and vehicles

```powershell
C:\Users\niran\.local\bin\python3.12.exe YOLO_object_detection_using_opencv_and_python_in_real_time.py --mode 1 --classes "person,car,bus,truck,motorcycle,bicycle"
```

### Auto-save person snapshots

```powershell
C:\Users\niran\.local\bin\python3.12.exe YOLO_object_detection_using_opencv_and_python_in_real_time.py --mode 1 --preset traffic --snapshot-classes "person"
```

### Log low-confidence / borderline detections

```powershell
C:\Users\niran\.local\bin\python3.12.exe YOLO_object_detection_using_opencv_and_python_in_real_time.py --mode 1 --model yolov8m --preset everyday --log-low-conf --low-conf-thresh 0.2
```

### Export to ONNX

```powershell
C:\Users\niran\.local\bin\python3.12.exe YOLO_object_detection_using_opencv_and_python_in_real_time.py --model yolov8n --imgsz 640 --export-onnx
```

### Evaluate model (mAP, precision, recall)

```powershell
C:\Users\niran\.local\bin\python3.12.exe YOLO_object_detection_using_opencv_and_python_in_real_time.py --evaluate --eval-data datasets/custom_objects/data.yaml --model yolov8n
```

### Run tests (59 tests)

```powershell
C:\Users\niran\.local\bin\python3.12.exe -m pytest tests/ -v
```

### Start REST API server

```powershell
C:\Users\niran\.local\bin\python3.12.exe -m uvicorn api_server:app --host 0.0.0.0 --port 8000
```

### Test API with curl

```powershell
curl -X POST http://localhost:8000/detect -F "file=@photo.jpg"
curl http://localhost:8000/health
curl http://localhost:8000/classes
```

## Output artifacts

All outputs are organized under the `output/` directory:

```
output/
├── videos/          output_<ts>.mp4          annotated video
├── logs/            detection_log_<ts>.csv   detection log with IDs, speed, zone
│                    low_conf_log_<ts>.csv    borderline/low-confidence detections
├── charts/          detection_chart_<ts>.png summary chart
├── snapshots/       <class>_id<N>_<ts>.jpg   auto-saved evidence frames
├── best_frames/     session_<ts>/*.jpg       highest-confidence crop per track ID
└── eval/            eval_results_<ts>.csv    mAP, precision, recall metrics
```

## REST API (FastAPI)

Start the API server:

```powershell
C:\Users\niran\.local\bin\python3.12.exe -m uvicorn api_server:app --host 0.0.0.0 --port 8000
```

Send an image for detection:

```powershell
curl -X POST http://localhost:8000/detect -F "file=@photo.jpg"
```

Endpoints:
- `POST /detect` — Upload image, get JSON detections
- `GET /health` — Health check
- `GET /classes` — List COCO class names

## Docker

Build and run:

```powershell
docker build -t yolov8-api .
docker run -p 8000:8000 yolov8-api
```

Or with Docker Compose:

```powershell
docker-compose up --build
```

Environment variables: `YOLO_MODEL` (default: yolov8n.pt), `YOLO_CONF` (default: 0.45).

## Training support

Prepare a downloadable COCO subset:

```powershell
C:\Users\niran\.local\bin\python3.12.exe prepare_coco_subset.py --train-samples 1500 --val-samples 300
```

Train a custom model:

```powershell
C:\Users\niran\.local\bin\python3.12.exe train_custom_yolov8.py --data datasets/custom_objects/data.yaml --model yolov8s.pt --epochs 30
```

## Simple web UI

```powershell
C:\Users\niran\.local\bin\python3.12.exe -m streamlit run app_streamlit.py
```

## Interview talking points

- YOLOv8 is used for one-pass real-time object detection.
- ByteTrack adds persistent object identity across frames.
- Counting, line crossing, and zone intrusion convert raw detection into business logic.
- Speed estimation demonstrates real-world measurement calibration (pixels-per-meter).
- Motion trails provide visual context for object movement patterns.
- Best-frame capture and low-confidence logging support forensic analysis.
- CSV logs, charts, and snapshots make the system analytics-friendly.
- ONNX export and inference show deployment-ready thinking (1.5–3x faster on CPU).
- FastAPI + Docker demonstrate production microservice deployment.
- YAML config file enables reproducible experiments.
- 47 pytest tests ensure code reliability across changes.

## Run tests

```powershell
C:\Users\niran\.local\bin\python3.12.exe -m pytest tests/ -v
```

## Security

| Layer | Detail |
|---|---|
| **API authentication** | Set `API_TOKEN` env var → all `/detect` and `/classes` calls require `Authorization: Bearer <token>` header. Leave empty for dev mode (no auth). |
| **File size limit** | Uploads larger than `MAX_FILE_MB` (default 50 MB) are rejected with HTTP 413. |
| **CORS** | Controlled via `CORS_ORIGINS` env var (default `*`). In production, restrict to your dashboard domain. |
| **Docker** | Runs as non-root `appuser`. Resource limits (4 GB RAM, 2 CPUs) in `docker-compose.yml`. |
| **Audit logging** | Every API request is logged with client IP, filename, timing, and detection count. |

## Troubleshooting

| Problem | Fix |
|---|---|
| `cv2.error: The function is not implemented` (GUI crash) | Ultralytics installed headless OpenCV. Fix: `pip install opencv-python --force-reinstall` |
| `ModuleNotFoundError: onnxruntime` when using `.onnx` model | Install: `pip install onnxruntime` |
| Webcam shows black/frozen | Try `--source 1` (second camera) or check camera permissions |
| Low FPS on CPU | Use a smaller model (`yolov8n`), reduce `--imgsz 416`, or limit `--classes` |
| `CUDA out of memory` | Reduce `--imgsz` or switch to a smaller model |
| Docker build fails on Windows | Ensure Docker Desktop uses Linux containers, not Windows containers |
| API returns 401 Unauthorized | Set `API_TOKEN` env var and send `Authorization: Bearer <token>` header |
| Dropped frames warning | Increase `--io-queue` (default 8) or use a faster disk |
| Zone intrusion not working | Provide at least 3 zone points: `--zone-points "0.2,0.3 0.8,0.3 0.8,0.9 0.2,0.9"` |
| Speed shows px/s instead of km/h | Set `--ppm <pixels_per_meter>` to enable real-world speed calibration |
