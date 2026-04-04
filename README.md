# Real-Time Object Detection and Tracking with YOLOv8

This project is a production-style YOLOv8 demo built for interview discussion and practical CV experimentation.

It supports:
- live webcam detection with **ByteTrack-based object tracking**
- video-file detection mode
- **unique object counting**
- **line crossing / ROI counting**
- **track ID logging** in CSV
- optional **auto snapshots** for selected classes
- analytics charts and session summaries
- ONNX export
- a simple Streamlit UI for uploaded videos

## Main capabilities

| Feature | What it does | Why it matters |
|---|---|---|
| YOLOv8 detection | Detects common COCO objects in real time | Core CV pipeline |
| ByteTrack tracking | Assigns persistent IDs across frames | Makes analytics possible |
| Unique ID counting | Counts how many different tracked objects appeared | Useful for people/vehicle counting |
| ROI line crossing | Counts tracked objects that cross a virtual line | Common traffic/security use case |
| CSV logging | Saves frame, class, confidence, center, track ID, line-cross flag, speed | Real analytics output |
| Snapshot automation | Saves images when specific classes are detected | Useful for alerts/evidence |
| Class presets / filters | Focus on selected classes only | Cleaner demos and better speed |
| Thread tuning | Uses CPU resources more effectively | Better practical performance |
| ONNX export | Exports model for deployment workflows | Shows MLOps/deployment awareness |
| Streamlit UI | Upload video and process it through a browser UI | Better demo experience |

## Project modes

### Mode 1: Webcam + Tracking

- opens the webcam
- runs `model.track(..., persist=True)`
- gives each object a stable `track_id`
- counts unique tracked IDs
- counts line crossings

### Mode 2: Video File Detection

- reads a video file frame-by-frame
- runs standard `model.predict(...)`
- saves annotated output video automatically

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
| `train_custom_yolov8.py` | Fine-tuning entry point |
| `prepare_coco_subset.py` | Downloads a COCO subset and prepares YOLO-format data |
| `app_streamlit.py` | Simple web UI |
| `datasets\custom_objects\data.yaml` | Training dataset config |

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
| `--model` | `--model yolov8m` | Choose model size or custom checkpoint |
| `--imgsz` | `--imgsz 512` | Lower/higher inference image size |
| `--preset` | `--preset everyday` | Focus on common classes |
| `--classes` | `--classes "person,cell phone,bottle"` | Detect only selected classes |
| `--line-y` | `--line-y 0.6` | ROI line position as fraction of frame height |
| `--snapshot-classes` | `--snapshot-classes "person,car"` | Auto-save snapshots for selected classes |
| `--show-speed` | `--show-speed` | Overlay estimated speed in px/s |
| `--threads` | `--threads 16` | CPU thread count |
| `--io-queue` | `--io-queue 16` | Threaded capture/writer queue size |
| `--save-video` | `--save-video` | Save annotated output video |
| `--export-onnx` | `--export-onnx` | Export selected model to ONNX and exit |

## Example commands

### Count and track common objects on webcam

```powershell
C:\Users\niran\.local\bin\python3.12.exe YOLO_object_detection_using_opencv_and_python_in_real_time.py --mode 1 --model yolov8m --preset everyday --threads 16 --io-queue 16
```

### Detect only people and vehicles

```powershell
C:\Users\niran\.local\bin\python3.12.exe YOLO_object_detection_using_opencv_and_python_in_real_time.py --mode 1 --classes "person,car,bus,truck,motorcycle,bicycle"
```

### Auto-save person snapshots

```powershell
C:\Users\niran\.local\bin\python3.12.exe YOLO_object_detection_using_opencv_and_python_in_real_time.py --mode 1 --preset traffic --snapshot-classes "person"
```

### Export to ONNX

```powershell
C:\Users\niran\.local\bin\python3.12.exe YOLO_object_detection_using_opencv_and_python_in_real_time.py --model yolov8n --imgsz 640 --export-onnx
```

## Output artifacts

| Output | Description |
|---|---|
| `output_<timestamp>.mp4` | Saved annotated video |
| `detection_log_<timestamp>.csv` | Detection log with IDs and analytics fields |
| `detection_chart_<timestamp>.png` | Detection summary chart |
| `snapshots\*.jpg` | Auto-saved evidence frames for selected classes |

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
- Counting and line crossing convert raw detection into business logic.
- CSV logs, charts, and snapshots make the system analytics-friendly.
- ONNX export shows deployment awareness beyond just model inference.
