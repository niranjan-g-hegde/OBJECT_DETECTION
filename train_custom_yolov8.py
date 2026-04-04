#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
Fine-tune YOLOv8 on a custom dataset.

This script is intentionally simple:
  1. Prepare a YOLO-format dataset
  2. Update datasets/custom_objects/data.yaml
  3. Run this script

Example:
  python train_custom_yolov8.py --data datasets/custom_objects/data.yaml --model yolov8s.pt --epochs 50
"""

import argparse
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description="Fine-tune YOLOv8 on a custom dataset")
    parser.add_argument("--data", default="datasets/custom_objects/data.yaml", help="Path to data.yaml")
    parser.add_argument("--model", default="yolov8s.pt", help="Base model to fine-tune")
    parser.add_argument("--epochs", type=int, default=50, help="Training epochs")
    parser.add_argument("--imgsz", type=int, default=640, help="Training image size")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--device", default="cpu", help="cpu, 0, 0,1 etc.")
    parser.add_argument("--project", default="runs/train", help="Output folder")
    parser.add_argument("--name", default="custom_objects", help="Run name")
    args = parser.parse_args()

    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=args.project,
        name=args.name,
    )


if __name__ == "__main__":
    main()
