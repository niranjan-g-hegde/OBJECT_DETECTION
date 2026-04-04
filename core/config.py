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
# BASE_DIR is the project root (parent of core/). All output goes under OUTPUT_DIR.
# These are module-level so any part of the system can import them.

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
DEFAULT_CONF = 0.5          # minimum confidence to show a detection
FPS_WINDOW = 30             # rolling average window size for FPS calculation
MAX_BEST_FRAMES = 500       # cap on stored best-frame crops (memory safety)


def _ensure_output_dirs(output_dir: str) -> None:
    """Create the output directory tree (videos, logs, charts, snapshots, etc.)."""
    for sub in ("videos", "logs", "charts", "snapshots", "best_frames", "eval"):
        os.makedirs(os.path.join(output_dir, sub), exist_ok=True)


# Create output dirs on import so they're always ready
_ensure_output_dirs(OUTPUT_DIR)

# ── Class Presets & Aliases ──────────────────────────────────────────────────
# Presets are named groups of COCO classes for quick filtering.
# Users pick a preset via --preset instead of listing classes manually.
# Aliases map common informal names to official COCO class names.

CLASS_PRESETS = {
    "everyday": [                                  # common indoor + outdoor objects
        "person", "cell phone", "mouse", "bottle", "cup",
        "car", "motorcycle", "bicycle", "bus", "truck", "book", "laptop"
    ],
    "traffic": ["person", "car", "motorcycle", "bicycle", "bus", "truck"],
    "desk": ["cell phone", "mouse", "bottle", "cup", "book", "laptop"],
}

CLASS_ALIASES = {
    "mobile": "cell phone",      # user says "mobile" → we map to COCO "cell phone"
    "phone": "cell phone",
    "mobile phone": "cell phone",
    "bike": "bicycle",
    "motorbike": "motorcycle",
}


# ── YAML Config Loader ──────────────────────────────────────────────────────
# Allows users to store all settings in a YAML file instead of long CLI commands.
# Keys are normalized (underscores → hyphens) so argparse merges them directly.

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
