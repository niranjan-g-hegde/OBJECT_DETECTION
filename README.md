# Real-Time Object Detection and Tracking with YOLOv8

A production-style, modular YOLOv8 object detection system built for interview discussion at Staqu Technologies and practical CV experimentation.

## Features

- **Live webcam detection** with ByteTrack multi-object tracking
- **Video file processing** with automatic output saving
- **Unique object counting** with live per-class HUD overlay
- **Line crossing / ROI counting** for traffic and security analytics
- **Polygon zone intrusion detection** for area-based monitoring
- **Motion trails** with fading polylines per tracked object
- **Speed estimation** (px/s or calibrated km/h via `--ppm`)
- **Best-frame capture** — saves highest-confidence crop per track ID
- **Low-confidence logging** — borderline detections to CSV for analysis
- **Class presets & aliases** — filter by `everyday`, `traffic`, `desk` groups
- **ONNX export & inference** for deployment-ready models
- **YAML config file** for reproducible experiments
- **FastAPI REST API** + **Docker** for microservice deployment
- **Streamlit UI** for browser-based video processing
- **59 pytest unit tests** for code reliability
- **Custom training pipeline** with 3000-image COCO subset (12 classes)

## Architecture

```
OBJECT_DETECTION/
├── main.py                  # CLI entry point (argparse + orchestration)
├── core/                    # Modular detection package (6 modules)
│   ├── __init__.py          #   Re-exports all 28 public symbols
│   ├── config.py            #   Settings, paths, class presets, YAML loader
│   ├── model.py             #   Model loading, ONNX export, mAP evaluation
│   ├── video.py             #   Threaded video capture/writer, thread tuning
│   ├── detection.py         #   Class resolution, drawing (boxes, HUD, zones, trails)
│   ├── analytics.py         #   Charts, session summaries, timestamp utils
│   └── engine.py            #   Main detection/tracking loop (ties it all together)
├── api_server.py            # FastAPI REST API for HTTP inference
├── app_streamlit.py         # Streamlit browser UI
├── train_custom_yolov8.py   # Custom model fine-tuning script
├── prepare_coco_subset.py   # Download COCO dataset (Step 1)
├── expand_dataset.py        # Expand dataset with more images (Step 2)
├── config.yaml              # Default YAML configuration
├── .env.example             # Environment template for API / Docker usage
├── YOLO_object_detection_using_opencv_and_python_in_real_time.py  # Backward-compatible re-export layer
├── tests/test_detection.py  # 59 pytest unit tests
├── Dockerfile               # Container build for API server
├── docker-compose.yml       # One-command Docker deployment
├── datasets/                # Training data (3000 train / 600 val images)
├── runs/                    # Ultralytics training outputs
├── output/                  # Runtime outputs (videos, logs, charts, snapshots)
└── .gitignore               # Keeps generated assets and secrets out of git
```

### Module responsibilities

| Module | What it does | Key symbols |
|---|---|---|
| `config.py` | All constants, output paths, class presets/aliases, YAML loading | `OUTPUT_DIR`, `CLASS_PRESETS`, `load_config()` |
| `model.py` | Load YOLOv8 (.pt/.onnx), export ONNX, compute mAP | `load_model()`, `export_onnx_model()`, `evaluate_model()` |
| `video.py` | Background-threaded video I/O, CPU/GPU thread tuning | `ThreadedVideoCapture`, `ThreadedVideoWriter` |
| `detection.py` | Class filtering, bounding boxes, HUD, zones, trails | `resolve_class_ids()`, `draw_boxes()`, `draw_hud()` |
| `analytics.py` | Post-session charts and session summaries | `save_chart()`, `print_summary()` |
| `engine.py` | Frame-by-frame detection loop — the runtime heart | `run_loop()` |

### Data flow

```
main.py  (parse CLI args, load config, set up model/capture)
  └─> engine.run_loop()
        ├─ video.ThreadedVideoCapture.read()     # grab frame (background thread)
        ├─ model.track() / model.predict()       # YOLOv8 inference
        ├─ detection.draw_boxes()                 # annotate frame
        ├─ detection.draw_hud() / draw_zone()     # overlays
        ├─ video.ThreadedVideoWriter.write()      # save frame (background thread)
        └─ analytics.save_chart() + print_summary()  # on exit
```

## Two detection modes

### Mode 1: Webcam + Tracking

Runs `model.track(persist=True)` with ByteTrack — each object gets a persistent Track ID across frames. Supports unique counting, line crossing, zone intrusion, trails, speed estimation.

```powershell
python main.py --mode 1 --model yolov8m --preset everyday
```

### Mode 2: Video File Detection

Runs `model.predict()` per frame. Automatically saves annotated output video. Shows console progress.

```powershell
python main.py --mode 2 --source "C:\path\to\video.mp4" --model yolov8m --preset everyday
```

### Mode comparison

| | Mode 1 (Webcam) | Mode 2 (Video File) |
|---|---|---|
| Source | Webcam (live) | Video file (mp4/avi/mkv) |
| Inference | `model.track()` | `model.predict()` |
| Track IDs | Yes | No |
| Line crossing | Yes | No (no IDs) |
| Zone intrusion | Yes | Yes |
| Trails / Speed | Yes | No (no IDs) |
| Auto-save video | Only with `--save-video` | Always |
| CSV + Chart | On exit | On exit |

## Quick start

```powershell
# Install dependencies
pip install -r requirements.txt

# Run webcam with common-object tracking
python main.py --mode 1 --model yolov8m --preset everyday

# Process a video file
python main.py --mode 2 --source video.mp4 --model yolov8m

# Load settings from config file
python main.py --config config.yaml

# Full demo: trails + speed + zone intrusion
python main.py --mode 1 --model yolov8m --preset everyday --trails --show-speed --ppm 25 --zone-points "0.2,0.3 0.8,0.3 0.8,0.8 0.2,0.8"

# Detect only people and vehicles
python main.py --mode 1 --classes "person,car,bus,truck,motorcycle,bicycle"

# Export to ONNX
python main.py --model yolov8n --export-onnx

# Evaluate model (mAP, precision, recall)
python main.py --evaluate --eval-data datasets/custom_objects/data.yaml --model yolov8n

# Run tests
python -m pytest tests/ -v
```

For API or Docker usage, copy `.env.example` to `.env` and set `API_TOKEN` before exposing the service.

## CLI options

| Flag | Example | Purpose |
|---|---|---|
| `--mode` | `--mode 1` | `1` = webcam tracking, `2` = video file |
| `--model` | `--model yolov8m` | Model size, custom checkpoint, or `.onnx` |
| `--conf` | `--conf 0.4` | Detection confidence threshold |
| `--imgsz` | `--imgsz 512` | Inference image size |
| `--preset` | `--preset everyday` | Class group: `everyday`, `traffic`, `desk` |
| `--classes` | `--classes "person,mobile"` | Comma-separated classes (aliases supported) |
| `--line-y` | `--line-y 0.6` | ROI line position (fraction of height) |
| `--zone-points` | `--zone-points "0.1,0.1 ..."` | Polygon zone for intrusion detection |
| `--trails` | `--trails` | Draw motion trails (Mode 1) |
| `--show-speed` | `--show-speed` | Overlay speed for tracked objects |
| `--ppm` | `--ppm 25` | Pixels per meter (enables km/h) |
| `--snapshot-classes` | `--snapshot-classes "person"` | Auto-save snapshots for classes |
| `--log-low-conf` | `--log-low-conf` | Log borderline detections to CSV |
| `--evaluate` | `--evaluate --eval-data data.yaml` | Run mAP evaluation |
| `--export-onnx` | `--export-onnx` | Export model to ONNX |
| `--config` | `--config config.yaml` | Load settings from YAML file |
| `--threads` | `--threads 16` | CPU thread count |
| `--save-video` | `--save-video` | Force save output video |
| `--output-dir` | `--output-dir results/` | Custom output directory |

## Output artifacts

```
output/
├── videos/       output_<ts>.mp4           annotated video
├── logs/         detection_log_<ts>.csv    detection log (IDs, speed, zone)
│                 low_conf_log_<ts>.csv     borderline detections
├── charts/       detection_chart_<ts>.png  summary chart
├── snapshots/    <class>_id<N>_<ts>.jpg    auto-saved evidence frames
├── best_frames/  session_<ts>/*.jpg        best crop per track ID
└── eval/         eval_results_<ts>.csv     mAP, precision, recall
```

## Training

Custom model fine-tuning on a 12-class COCO subset (person, cell phone, mouse, bottle, cup, car, bicycle, motorcycle, bus, truck, book, laptop).

### Step 1: Download initial dataset

```powershell
python prepare_coco_subset.py --train-samples 1500 --val-samples 300
```

This downloads COCO images via fiftyone and exports them in YOLO format to `datasets/custom_objects/`.

### Step 2: Expand dataset (optional, for better accuracy)

```powershell
python expand_dataset.py --extra-train 1500 --extra-val 300
```

Adds more images on top of existing ones. Larger datasets = better model accuracy.

### Step 3: Train the model

```powershell
python train_custom_yolov8.py --data datasets/custom_objects/data.yaml --model yolov8s.pt --epochs 100
```

Training outputs go to `runs/train/<run-name>/`. YOLOv8 auto-increments the run name if that folder already exists, and built-in early stopping (`patience=50`) keeps longer runs safe.

### Step 4: Use the trained model

```powershell
python main.py --mode 1 --model runs/train/custom_objects/weights/best.pt --preset everyday
```

### Training files

| File | Purpose |
|---|---|
| `prepare_coco_subset.py` | Download initial COCO dataset (1500 train / 300 val) |
| `expand_dataset.py` | Add more images to grow the dataset |
| `train_custom_yolov8.py` | Fine-tune YOLOv8 on the custom dataset |
| `datasets/custom_objects/data.yaml` | Dataset config (12 classes, paths) |

## REST API (FastAPI)

```powershell
# Start server
python -m uvicorn api_server:app --host 0.0.0.0 --port 8000

# Health check
curl http://localhost:8000/health

# Detect objects in an image
curl -X POST http://localhost:8000/detect -H "Authorization: Bearer YOUR_TOKEN" -F "file=@photo.jpg"

# List classes
curl http://localhost:8000/classes -H "Authorization: Bearer YOUR_TOKEN"
```

## Docker

```powershell
docker-compose up --build
# or
docker build -t yolov8-api . && docker run -p 8000:8000 yolov8-api
```

| Variable | Default | Purpose |
|---|---|---|
| `YOLO_MODEL` | `yolov8n.pt` | Model file |
| `YOLO_CONF` | `0.45` | Confidence threshold |
| `API_TOKEN` | *(empty)* | Bearer token for auth |
| `MAX_FILE_MB` | `50` | Max upload size (MB) |
| `CORS_ORIGINS` | `*` | Allowed CORS origins |

## Streamlit UI

```powershell
python -m streamlit run app_streamlit.py
```

## Interview talking points

1. **Architecture** — Modular `core/` package with 6 modules following Single Responsibility Principle. Each module is independently testable.
2. **YOLOv8** — One-pass anchor-free detector, using CSPDarknet + PAN-FPN backbone. Runs on CPU or GPU.
3. **ByteTrack** — Multi-object tracker that assigns persistent IDs across frames using Kalman filter + Hungarian matching.
4. **Threading** — Producer-consumer pattern for video I/O — capture and write happen in background threads so inference never waits on I/O.
5. **Business logic** — Line crossing, zone intrusion, speed estimation convert raw detections into real analytics (people counting, traffic monitoring).
6. **Best-frame capture** — Keeps the highest-confidence crop per tracked object — useful for forensic evidence in surveillance.
7. **ONNX export** — Shows deployment thinking: 1.5-3x faster CPU inference with onnxruntime backend.
8. **Custom training** — Fine-tuned on 12-class COCO subset (3000 images) to improve accuracy for target use cases.
9. **Production deployment** — FastAPI + Docker + CORS + auth token + audit logging = production-ready microservice.
10. **Testing** — 59 pytest tests cover model loading, drawing, config, analytics, and edge cases.

## Security

| Layer | Detail |
|---|---|
| **Auth** | `API_TOKEN` env var enables Bearer token auth for API |
| **File limit** | `MAX_FILE_MB` rejects oversized uploads (HTTP 413) |
| **CORS** | `CORS_ORIGINS` restricts cross-origin access |
| **Docker** | Non-root `appuser`, resource limits in compose |
| **Audit** | Every API request logged with IP, file, timing |

## Troubleshooting

| Problem | Fix |
|---|---|
| `cv2.error: The function is not implemented` | `pip install opencv-python --force-reinstall` |
| `ModuleNotFoundError: onnxruntime` | `pip install onnxruntime` |
| Webcam black/frozen | Try `--source 1` or check permissions |
| Low FPS on CPU | Use `yolov8n`, `--imgsz 416`, or limit `--classes` |
| Dropped frames warning | Increase `--io-queue` or use faster disk |
| Speed shows px/s not km/h | Set `--ppm <pixels_per_meter>` |
