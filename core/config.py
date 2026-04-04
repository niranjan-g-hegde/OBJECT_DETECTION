"""
core/config.py — Settings, Constants & Configuration
=====================================================
All project-wide settings live here: output paths, confidence thresholds,
class presets/aliases, and YAML config loading.

Interview explanation:
  "I centralized all configuration in one module so any part of the
   system can import settings without circular dependencies."
"""

import os

import yaml

# ── Paths & Defaults ─────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
DEFAULT_CONF = 0.5
FPS_WINDOW = 30
MAX_BEST_FRAMES = 500


def _ensure_output_dirs(output_dir: str) -> None:
    """Create the output directory tree (videos, logs, charts, snapshots, etc.)."""
    for sub in ("videos", "logs", "charts", "snapshots", "best_frames", "eval"):
        os.makedirs(os.path.join(output_dir, sub), exist_ok=True)


_ensure_output_dirs(OUTPUT_DIR)

# ── Class Presets & Aliases ──────────────────────────────────────────────────
CLASS_PRESETS = {
    "everyday": [
        "person", "cell phone", "mouse", "bottle", "cup",
        "car", "motorcycle", "bicycle", "bus", "truck", "book", "laptop"
    ],
    "traffic": ["person", "car", "motorcycle", "bicycle", "bus", "truck"],
    "desk": ["cell phone", "mouse", "bottle", "cup", "book", "laptop"],
}

CLASS_ALIASES = {
    "mobile": "cell phone",
    "phone": "cell phone",
    "mobile phone": "cell phone",
    "bike": "bicycle",
    "motorbike": "motorcycle",
}


def load_config(config_path: str) -> dict:
    """
    Load a YAML config file and return it as a flat dict of CLI argument
    names to values.  Keys are normalized from underscores to hyphens so
    argparse can merge them directly.

    Example config.yaml:
        mode: 1
        model: yolov8m
        conf: 0.4
        preset: everyday
    """
    with open(config_path, "r") as f:
        raw = yaml.safe_load(f) or {}
    return {k.replace("_", "-"): v for k, v in raw.items()}
