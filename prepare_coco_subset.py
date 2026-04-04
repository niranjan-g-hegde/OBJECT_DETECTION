#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
Download a COCO subset for the interview project and export it in YOLO format.

This runs on YOUR machine with internet access.

What it does:
1. Downloads only the requested COCO classes
2. Exports them to datasets/custom_objects in YOLO format
3. Creates train/val image and label folders

Example:
  C:\Users\niran\.local\bin\python3.12.exe prepare_coco_subset.py --train-samples 1500 --val-samples 300

Optional install if needed:
  C:\Users\niran\.local\bin\python3.12.exe -m pip install fiftyone
"""

from __future__ import annotations

import argparse
from pathlib import Path
import textwrap


TARGET_CLASSES = [
    "person",
    "cell phone",
    "mouse",
    "bottle",
    "cup",
    "car",
    "bicycle",
    "motorcycle",
    "bus",
    "truck",
    "book",
    "laptop",
]


def _load_and_export(split_name: str, max_samples: int, export_dir: Path) -> None:
    try:
        import fiftyone as fo
        import fiftyone.zoo as foz
    except ImportError as exc:
        raise SystemExit(
            "Missing dependency: fiftyone\n"
            "Install it with:\n"
            r"  C:\Users\niran\.local\bin\python3.12.exe -m pip install fiftyone"
        ) from exc

    dataset = foz.load_zoo_dataset(
        "coco-2017",
        split=split_name,
        label_types=["detections"],
        classes=TARGET_CLASSES,
        only_matching=True,
        max_samples=max_samples,
        shuffle=True,
        dataset_name=f"cv-interview-{split_name}",
    )

    dataset.export(
        export_dir=str(export_dir),
        dataset_type=fo.types.YOLOv5Dataset,
        label_field="ground_truth",
        split=split_name,
        classes=TARGET_CLASSES,
    )

    print(f"[INFO] Exported {split_name} split -> {export_dir}")


def _write_data_yaml(export_dir: Path) -> None:
    lines = [
        "path: datasets/custom_objects",
        "train: images/train",
        "val: images/validation",
        "",
        "# 'notes' is not in COCO. Collect a custom dataset later if you need it.",
        "names:",
    ]
    for idx, name in enumerate(TARGET_CLASSES):
        lines.append(f"  {idx}: {name}")

    yaml_path = export_dir / "data.yaml"
    yaml_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[INFO] Wrote dataset config -> {yaml_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download a COCO subset and export it as YOLO data",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent(
            """\
            Recommended:
              --train-samples 1500 --val-samples 300

            After download:
              C:\\Users\\niran\\.local\\bin\\python3.12.exe train_custom_yolov8.py --data datasets/custom_objects/data.yaml --model yolov8s.pt --epochs 30
            """
        ),
    )
    parser.add_argument("--train-samples", type=int, default=1500, help="Max training images to download")
    parser.add_argument("--val-samples", type=int, default=300, help="Max validation images to download")
    args = parser.parse_args()

    export_dir = Path("datasets") / "custom_objects"
    export_dir.mkdir(parents=True, exist_ok=True)

    _load_and_export("train", args.train_samples, export_dir)
    _load_and_export("validation", args.val_samples, export_dir)
    _write_data_yaml(export_dir)

    print("[INFO] Dataset preparation complete.")


if __name__ == "__main__":
    main()
