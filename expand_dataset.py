#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
expand_dataset.py — Download Additional COCO Images to Grow the Training Dataset
=================================================================================

This script downloads MORE images from COCO-2017 and merges them into the
existing datasets/custom_objects/ directory. Use it when you want to increase
dataset size without re-downloading everything.

How it works:
  1. Loads additional COCO samples (skipping images already downloaded)
  2. Exports them in YOLO format to the same dataset directory
  3. Images are appended — existing images are NOT overwritten

Example:
  C:\Users\niran\.local\bin\python3.12.exe expand_dataset.py --extra-train 1500 --extra-val 300

This would add ~1500 more training images and ~300 more validation images
on top of whatever is already in datasets/custom_objects/.

After expanding, retrain with:
  C:\Users\niran\.local\bin\python3.12.exe train_custom_yolov8.py \
      --data datasets/custom_objects/data.yaml --model yolov8s.pt --epochs 100
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path


# Same 12 classes used throughout the project
TARGET_CLASSES = [
    "person", "cell phone", "mouse", "bottle", "cup",
    "car", "bicycle", "motorcycle", "bus", "truck", "book", "laptop",
]


def count_images(folder: Path) -> int:
    """Count image files in a directory (jpg, jpeg, png)."""
    if not folder.exists():
        return 0
    return sum(1 for f in folder.iterdir()
               if f.suffix.lower() in (".jpg", ".jpeg", ".png"))


def expand_split(split_name: str, extra_samples: int, export_dir: Path) -> int:
    """
    Download additional COCO images for one split and export to YOLO format.

    Uses fiftyone to fetch from COCO-2017. The dataset_name includes 'expand'
    to avoid conflicts with the original download session.

    Returns the number of new images added.
    """
    try:
        import fiftyone as fo
        import fiftyone.zoo as foz
    except ImportError as exc:
        raise SystemExit(
            "Missing dependency: fiftyone\n"
            "Install: python -m pip install fiftyone"
        ) from exc

    # Count existing images before expansion
    images_dir = export_dir / "images" / split_name
    before = count_images(images_dir)
    print(f"[INFO] {split_name}: {before} images before expansion")

    # Download additional samples from COCO
    # fiftyone handles deduplication internally within a session
    dataset = foz.load_zoo_dataset(
        "coco-2017",
        split=split_name,
        label_types=["detections"],
        classes=TARGET_CLASSES,
        only_matching=True,
        max_samples=extra_samples,
        shuffle=True,
        dataset_name=f"cv-expand-{split_name}",
    )

    # Export in YOLO format — appends to existing directory
    dataset.export(
        export_dir=str(export_dir),
        dataset_type=fo.types.YOLOv5Dataset,
        label_field="ground_truth",
        split=split_name,
        classes=TARGET_CLASSES,
    )

    after = count_images(images_dir)
    added = after - before
    print(f"[INFO] {split_name}: {after} images after expansion (+{added} new)")
    return added


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Expand the COCO training dataset with additional images",
    )
    parser.add_argument(
        "--extra-train", type=int, default=1500,
        help="Additional training images to download (default: 1500)",
    )
    parser.add_argument(
        "--extra-val", type=int, default=300,
        help="Additional validation images to download (default: 300)",
    )
    args = parser.parse_args()

    export_dir = Path("datasets") / "custom_objects"
    if not export_dir.exists():
        print("[ERROR] Dataset directory not found. Run prepare_coco_subset.py first.")
        return

    print(f"[INFO] Expanding dataset in {export_dir}")
    print(f"[INFO] Requesting +{args.extra_train} train, +{args.extra_val} val images\n")

    train_added = expand_split("train", args.extra_train, export_dir)
    val_added = expand_split("validation", args.extra_val, export_dir)

    # Delete fiftyone cache files to avoid stale data on next training run
    for split in ("train", "validation"):
        cache = export_dir / "labels" / split / ".cache"
        if cache.exists():
            cache.unlink()
            print(f"[INFO] Cleared label cache: {cache}")

    print(f"\n[INFO] Expansion complete: +{train_added} train, +{val_added} val images")
    print("[INFO] Ready to retrain:")
    print(r"  python train_custom_yolov8.py --data datasets/custom_objects/data.yaml --epochs 100")


if __name__ == "__main__":
    main()
