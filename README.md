# Real-Time Object Detection — YOLOv3 + YOLOv8

A production-style real-time object detection pipeline supporting both **YOLOv3** (OpenCV DNN) and **YOLOv8** (Ultralytics), with live analytics powered by NumPy, Pandas, and Matplotlib.

---

## Features

| Capability | Tech Used | JD Skill |
|---|---|---|
| Real-time object detection | YOLOv3 / YOLOv8 | YOLO models |
| Inference pipeline (blob -> forward -> NMS) | OpenCV DNN | OpenCV, CNN architectures |
| YOLOv8 (nano to xlarge variants) | Ultralytics | YOLO training & fine-tuning |
| GPU / CPU backend selection | OpenCV CUDA / PyTorch | Model optimization |
| Detection logging to CSV | Pandas | NumPy, Pandas |
| Analytics charts on exit | Matplotlib | Matplotlib |
| FPS + inference-time HUD | NumPy rolling mean | Inference pipeline |
| Configurable confidence threshold (live) | Keyboard +/- | YOLO evaluation |
| Snapshot save, video file input | OpenCV | Image/video processing |
| Non-Maximum Suppression (NMS) | OpenCV DNN | Object detection theory |
| Modular, testable code structure | Python | Python proficiency |

---

## Sample Output

```
[INFO] YOLOv3 loaded -- 80 classes
[INFO] Running YOLOV3 detection. Press Q or ESC to quit.
[INFO] Snapshot saved -> snapshot_20260401_173512.jpg
[INFO] Chart saved -> detection_chart_final.png

==================================================
  SESSION SUMMARY
==================================================
  Total detections : 342
  Unique classes   : 7
  Mean confidence  : 0.731
  Max confidence   : 0.967

  Top detected objects:
person    198
chair      61
laptop     34
cup        21
book       16
==================================================
```

**Detection chart** (auto-saved on exit):

![Detection Chart](detection_chart_final.png)

---

## Setup

### 1. Clone & install dependencies

```bash
git clone <your-repo-url>
cd OBJECT_DETECTION
pip install -r requirements.txt
```

### 2. Download YOLOv3 weights

```bash
# ~248 MB -- download once
curl -L https://github.com/AlexeyAB/darknet/releases/download/darknet_yolo_v3_optimal/yolov3.weights -o yolov3.weights
```

> `yolov3.cfg` and `coco.names` are already included in this repo.

### 3. (Optional) YOLOv8 weights

YOLOv8 weights are **auto-downloaded** on first run via Ultralytics.

---

## Usage

```bash
# YOLOv3 -- webcam (default)
python YOLO_object_detection_using_opencv_and_python_in_real_time.py

# YOLOv8 nano -- webcam (fastest)
python YOLO_object_detection_using_opencv_and_python_in_real_time.py --model yolov8n

# YOLOv8 medium on a video file
python YOLO_object_detection_using_opencv_and_python_in_real_time.py --model yolov8m --source video.mp4

# Save output video
python YOLO_object_detection_using_opencv_and_python_in_real_time.py --save-video

# GPU (requires CUDA)
python YOLO_object_detection_using_opencv_and_python_in_real_time.py --model yolov8n --gpu

# Lower confidence threshold (detect more objects)
python YOLO_object_detection_using_opencv_and_python_in_real_time.py --conf 0.3
```

### Available models

| Flag | Model | Speed | Accuracy |
|---|---|---|---|
| `--model yolov3` | YOLOv3 (OpenCV DNN) | Medium | Good |
| `--model yolov8n` | YOLOv8 Nano | Fastest | Moderate |
| `--model yolov8s` | YOLOv8 Small | Fast | Good |
| `--model yolov8m` | YOLOv8 Medium | Medium | Better |
| `--model yolov8l` | YOLOv8 Large | Slow | High |
| `--model yolov8x` | YOLOv8 XLarge | Slowest | Highest |

---

## Keyboard Controls

| Key | Action |
|---|---|
| `Q` / `ESC` | Quit |
| `S` | Save snapshot as `.jpg` |
| `G` | Save analytics chart (mid-session) |
| `+` / `=` | Raise confidence threshold +0.05 |
| `-` | Lower confidence threshold -0.05 |

---

## Output Files

| File | Description |
|---|---|
| `snapshot_<timestamp>.jpg` | Saved frame (press S) |
| `detection_log_<timestamp>.csv` | All detections with timestamps + confidence |
| `detection_chart_final.png` | Bar chart + confidence histogram (auto on quit) |
| `output_<timestamp>.mp4` | Recorded video (`--save-video`) |

---

## Architecture

```
frame
  |
  v
preprocess()         -- blobFromImage: resize to 416x416, normalize [0,1], BGR->RGB
  |
  v
run_inference()      -- net.forward() through 3 YOLO output layers
  |
  v
postprocess()        -- decode boxes, apply NMS to remove duplicates
  |
  v
draw_detections()    -- bounding boxes + confidence labels on frame
  |
  v
draw_hud()           -- FPS, inference time, object count overlay
  |
  v
Pandas logging       -- every detection -> DataFrame -> CSV on exit
  |
  v
Matplotlib chart     -- top classes bar chart + confidence histogram
```

---

## Key Concepts (Interview Reference)

**Non-Maximum Suppression (NMS):**
YOLO produces many overlapping boxes for the same object. NMS keeps only the box with highest confidence when IOU (Intersection over Union) exceeds a threshold (default 0.4 here).

**Anchor Boxes:**
YOLOv3 uses 9 predefined anchor sizes (3 per scale) learned from COCO dataset via k-means clustering. YOLOv8 moves to anchor-free detection for simpler training.

**Input Normalisation:**
Pixel values divided by 255.0 to map [0, 255] -> [0, 1]. Speeds up gradient descent during training and ensures consistent scale.

**YOLOv3 vs YOLOv8:**
YOLOv3 uses Darknet backbone + OpenCV DNN (no PyTorch needed). YOLOv8 uses PyTorch, supports training/fine-tuning/export to ONNX/TensorRT in one library.

---

## Tech Stack

- **Python 3.12**
- **OpenCV 4.13** -- DNN inference, image processing
- **NumPy 2.4** -- array ops, NMS, FPS calculation
- **Pandas 3.0** -- detection logging, CSV I/O, aggregation
- **Matplotlib 3.10** -- analytics charts
- **Ultralytics YOLOv8** -- state-of-the-art detection

---

## Project Structure

```
OBJECT_DETECTION/
├── YOLO_object_detection_using_opencv_and_python_in_real_time.py  # Main script
├── YOLO_object_detection_WORKING_BACKUP.py                        # Stable backup
├── yolov3.weights          # YOLOv3 weights (248 MB, not in git)
├── yolov3.cfg              # YOLOv3 architecture config
├── coco.names              # 80 COCO class names
├── requirements.txt        # Python dependencies
├── detection_chart_final.png  # Latest analytics chart
└── README.md
```

