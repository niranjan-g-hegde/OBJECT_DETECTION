#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Backward-Compatibility Layer
=============================
This file re-exports all public symbols from the ``core/`` package so that
existing imports (tests, api_server, app_streamlit) continue to work
unchanged.

The actual implementation now lives in:
  core/config.py     — Settings, constants, class presets
  core/model.py      — Model loading, ONNX export, evaluation
  core/video.py      — Threaded video I/O, CPU/GPU thread config
  core/detection.py  — Class resolution, drawing, zones, trails
  core/analytics.py  — Charts, summaries, timestamps
  core/engine.py     — Main detection/tracking loop

New entry point:  python main.py --mode 1
"""

# Re-export everything from core so `import YOLO_object_... as det` still works
from core.config import (
    BASE_DIR,
    CLASS_ALIASES,
    CLASS_PRESETS,
    DEFAULT_CONF,
    FPS_WINDOW,
    MAX_BEST_FRAMES,
    OUTPUT_DIR,
    _ensure_output_dirs,
    load_config,
)
from core.model import (
    evaluate_model,
    export_onnx_model,
    load_model,
    normalize_model_name,
)
from core.video import (
    ThreadedVideoCapture,
    ThreadedVideoWriter,
    configure_runtime_threads,
)
from core.detection import (
    draw_boxes,
    draw_counting_line,
    draw_hud,
    draw_trails,
    draw_zone,
    parse_zone_points,
    point_in_zone,
    resolve_class_ids,
    resolve_class_names,
)
from core.analytics import (
    print_summary,
    save_chart,
    ts_to_seconds,
)
from core.engine import run_loop as _run_loop

# main() is available via main.py; keep a stub here for backward compat
from main import main


if __name__ == "__main__":
    main()

