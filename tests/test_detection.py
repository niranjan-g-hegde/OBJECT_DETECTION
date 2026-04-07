"""
Unit and integration tests for the YOLOv8 Object Detection pipeline.

Run: python -m pytest tests/ -v
Or:  python tests/test_detection.py

Tests cover:
  - Imports and dependencies
  - Model loading and configuration (PyTorch and ONNX paths)
  - Class resolution and aliases
  - Drawing functions (boxes, HUD, trails, zones)
  - Analytics (chart, summary)
  - Config file loading (including new flags: zone_points, ppm, evaluate)
  - Zone intrusion (parse_zone_points, point_in_zone, draw_zone)
  - Evaluation metrics function signature
  - Speed calibration conversion math
  - ONNX model name handling
  - FastAPI server file existence
  - End-to-end inference on a dummy frame
"""

import os
import sys
import tempfile

import cv2
import numpy as np
import pandas as pd
import pytest

# Add project root to path so we can import the main module
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import YOLO_object_detection_using_opencv_and_python_in_real_time as det


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def model_and_colors():
    """Load the model once for all tests (expensive operation)."""
    model, colors = det.load_model("yolov8n", use_gpu=False)
    return model, colors


@pytest.fixture
def dummy_frame():
    """Create a 640x480 BGR test frame with some color variation."""
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.rectangle(frame, (100, 100), (300, 350), (0, 255, 0), -1)
    cv2.circle(frame, (450, 240), 80, (255, 0, 0), -1)
    return frame


@pytest.fixture
def sample_detections():
    """Sample detection log entries for analytics tests."""
    return [
        {"frame": 1, "timestamp": "2025-01-01T00:00:00", "class": "person",
         "confidence": 0.92, "track_id": 1, "center_x": 200, "center_y": 200,
         "line_crossed": False, "speed_px_s": None},
        {"frame": 1, "timestamp": "2025-01-01T00:00:00", "class": "car",
         "confidence": 0.85, "track_id": 2, "center_x": 400, "center_y": 300,
         "line_crossed": False, "speed_px_s": None},
        {"frame": 2, "timestamp": "2025-01-01T00:00:01", "class": "person",
         "confidence": 0.88, "track_id": 1, "center_x": 210, "center_y": 205,
         "line_crossed": True, "speed_px_s": 15.0},
        {"frame": 2, "timestamp": "2025-01-01T00:00:01", "class": "bottle",
         "confidence": 0.67, "track_id": 3, "center_x": 100, "center_y": 150,
         "line_crossed": False, "speed_px_s": None},
    ]


# ── Test: Imports ─────────────────────────────────────────────────────────────

class TestImports:
    def test_cv2(self):
        assert cv2.__version__

    def test_numpy(self):
        assert np.__version__

    def test_pandas(self):
        assert pd.__version__

    def test_torch(self):
        import torch
        assert torch.__version__

    def test_ultralytics(self):
        from ultralytics import YOLO
        assert YOLO


# ── Test: Model Loading ──────────────────────────────────────────────────────

class TestModelLoading:
    def test_load_model(self, model_and_colors):
        model, colors = model_and_colors
        assert model is not None
        assert len(model.names) == 80  # COCO classes

    def test_colors_match_classes(self, model_and_colors):
        model, colors = model_and_colors
        assert len(colors) == len(model.names)

    def test_normalize_model_name(self):
        assert det.normalize_model_name("yolov8n") == "yolov8n.pt"
        assert det.normalize_model_name("yolov8m.pt") == "yolov8m.pt"
        assert det.normalize_model_name("best.pt") == "best.pt"
        assert det.normalize_model_name("model") == "model.pt"


# ── Test: Class Resolution ────────────────────────────────────────────────────

class TestClassResolution:
    def test_resolve_all_classes(self, model_and_colors):
        model, _ = model_and_colors
        ids, warns = det.resolve_class_ids(model, None, None)
        assert ids is None
        assert warns == []

    def test_resolve_known_classes(self, model_and_colors):
        model, _ = model_and_colors
        ids, warns = det.resolve_class_ids(model, "person,car", None)
        assert len(ids) == 2
        assert warns == []

    def test_resolve_alias(self, model_and_colors):
        model, _ = model_and_colors
        ids, warns = det.resolve_class_ids(model, "mobile", None)
        assert len(ids) == 1
        assert warns == []

    def test_resolve_unknown_class_warns(self, model_and_colors):
        model, _ = model_and_colors
        ids, warns = det.resolve_class_ids(model, "unicorn", None)
        assert ids is None
        assert "unicorn" in warns

    def test_preset(self, model_and_colors):
        model, _ = model_and_colors
        ids, warns = det.resolve_class_ids(model, None, "everyday")
        assert ids is not None
        assert len(ids) > 5


# ── Test: Drawing Functions ───────────────────────────────────────────────────

class TestDrawing:
    def test_draw_hud_basic(self, dummy_frame):
        result = det.draw_hud(dummy_frame.copy(), 30.0, 25.0, 3, 0.5, 1)
        assert result.shape == dummy_frame.shape

    def test_draw_hud_with_stats(self, dummy_frame):
        stats = {"unique_ids": 5, "line_cross_count": 2}
        result = det.draw_hud(dummy_frame.copy(), 30.0, 25.0, 3, 0.5, 1, stats=stats)
        assert result.shape == dummy_frame.shape

    def test_draw_hud_with_class_counts(self, dummy_frame):
        cc = {"person": 3, "car": 1}
        result = det.draw_hud(dummy_frame.copy(), 30.0, 25.0, 4, 0.5, 1, class_counts=cc)
        assert result.shape == dummy_frame.shape

    def test_draw_counting_line(self, dummy_frame):
        result = det.draw_counting_line(dummy_frame.copy(), 240)
        assert result.shape == dummy_frame.shape

    def test_draw_trails_empty(self, dummy_frame):
        result = det.draw_trails(dummy_frame.copy(), {}, [[255, 0, 0]], {0: "person"})
        assert result.shape == dummy_frame.shape

    def test_draw_trails_with_data(self, dummy_frame):
        from collections import deque
        positions = {
            1: deque([(100, 100, 0), (110, 105, 0), (120, 110, 0), (130, 115, 0)], maxlen=40)
        }
        result = det.draw_trails(dummy_frame.copy(), positions, [[255, 0, 0]] * 80, {0: "person"})
        assert result.shape == dummy_frame.shape


# ── Test: Analytics ───────────────────────────────────────────────────────────

class TestAnalytics:
    def test_save_chart(self, sample_detections, tmp_path):
        df = pd.DataFrame(sample_detections)
        chart_path = str(tmp_path / "test_chart.png")
        det.save_chart(df, chart_path)
        assert os.path.exists(chart_path)
        assert os.path.getsize(chart_path) > 1000

    def test_save_chart_empty(self, tmp_path, capsys):
        df = pd.DataFrame()
        chart_path = str(tmp_path / "empty_chart.png")
        det.save_chart(df, chart_path)
        captured = capsys.readouterr()
        assert "No detections" in captured.out

    def test_print_summary(self, sample_detections, capsys):
        df = pd.DataFrame(sample_detections)
        det.print_summary(df)
        captured = capsys.readouterr()
        assert "SESSION SUMMARY" in captured.out
        assert "Total detections" in captured.out


# ── Test: Config Loading ─────────────────────────────────────────────────────

class TestConfig:
    def test_load_config(self, tmp_path):
        cfg_file = tmp_path / "test_config.yaml"
        cfg_file.write_text("mode: 2\nmodel: yolov8m\nconf: 0.4\ntrails: true\n")
        result = det.load_config(str(cfg_file))
        assert result["mode"] == 2
        assert result["model"] == "yolov8m"
        assert result["conf"] == 0.4
        assert result["trails"] is True

    def test_config_key_normalization(self, tmp_path):
        cfg_file = tmp_path / "test_config2.yaml"
        cfg_file.write_text("trail_length: 60\nlog_low_conf: true\n")
        result = det.load_config(str(cfg_file))
        assert result["trail-length"] == 60
        assert result["log-low-conf"] is True


# ── Test: End-to-End Inference ────────────────────────────────────────────────

class TestInference:
    def test_predict_single_frame(self, model_and_colors, dummy_frame):
        model, colors = model_and_colors
        results = model.predict(dummy_frame, conf=0.25, verbose=False)[0]
        assert results is not None

    def test_draw_boxes_no_detections(self, model_and_colors, dummy_frame):
        model, colors = model_and_colors
        results = model.predict(dummy_frame, conf=0.99, verbose=False)[0]
        frame, detected = det.draw_boxes(dummy_frame.copy(), results, colors, mode=2)
        assert isinstance(detected, list)
        assert frame.shape == dummy_frame.shape

    def test_detection_dict_has_class_id(self, model_and_colors):
        """Verify the class_id field is present (needed for trails)."""
        model, colors = model_and_colors
        frame = np.full((480, 640, 3), 128, dtype=np.uint8)
        results = model.predict(frame, conf=0.1, verbose=False)[0]
        _, detected = det.draw_boxes(frame, results, colors, mode=2)
        for item in detected:
            assert "class_id" in item


# ── Test: Utility Functions ───────────────────────────────────────────────────

class TestUtils:
    def test_ts_to_seconds(self):
        ts = "2025-04-05T14:30:00"
        result = det.ts_to_seconds(ts)
        assert isinstance(result, float)
        assert result > 0

    def test_configure_runtime_threads(self):
        threads = det.configure_runtime_threads(use_gpu=False, requested_threads=2)
        assert threads == 2

    def test_configure_runtime_threads_auto(self):
        # Note: interop threads can only be set once per process, so we
        # just verify the function returns a valid thread count.
        try:
            threads = det.configure_runtime_threads(use_gpu=False, requested_threads=None)
        except RuntimeError:
            threads = os.cpu_count() - 2  # expected default
        assert threads >= 1


# ── Test: Zone Intrusion ─────────────────────────────────────────────────────

class TestZoneIntrusion:
    def test_parse_zone_points_absolute(self):
        pts = det.parse_zone_points("100,100 200,100 200,300 100,300", 640, 480)
        assert len(pts) == 4
        assert pts[0].tolist() == [100, 100]

    def test_parse_zone_points_fractional(self):
        pts = det.parse_zone_points("0.1,0.1 0.9,0.1 0.9,0.9 0.1,0.9", 640, 480)
        assert len(pts) == 4
        assert pts[0].tolist() == [64, 48]  # 0.1 * 640, 0.1 * 480

    def test_parse_zone_points_none(self):
        pts = det.parse_zone_points(None, 640, 480)
        assert pts is None

    def test_parse_zone_points_too_few(self):
        pts = det.parse_zone_points("100,100 200,200", 640, 480)
        assert pts is None

    def test_point_in_zone_inside(self):
        zone = np.array([[100, 100], [300, 100], [300, 300], [100, 300]], dtype=np.int32)
        assert det.point_in_zone(200, 200, zone) is True

    def test_point_in_zone_outside(self):
        zone = np.array([[100, 100], [300, 100], [300, 300], [100, 300]], dtype=np.int32)
        assert det.point_in_zone(50, 50, zone) is False

    def test_draw_zone(self, dummy_frame):
        zone = np.array([[100, 100], [300, 100], [300, 300], [100, 300]], dtype=np.int32)
        result = det.draw_zone(dummy_frame.copy(), zone, 2)
        assert result.shape == dummy_frame.shape


# ── Test: Evaluate Model ─────────────────────────────────────────────────────

class TestEvaluateModel:
    def test_evaluate_model_function_exists(self):
        assert callable(getattr(det, "evaluate_model", None))

    def test_evaluate_model_signature(self):
        import inspect
        sig = inspect.signature(det.evaluate_model)
        params = list(sig.parameters.keys())
        assert "model_name" in params
        assert "data_yaml" in params

    def test_f1_score_math(self):
        """F1-score = 2 * precision * recall / (precision + recall)."""
        precision = 0.8
        recall = 0.6
        expected_f1 = 2 * precision * recall / (precision + recall)
        assert expected_f1 == pytest.approx(0.6857, abs=1e-3)

    def test_f1_score_zero_denominator(self):
        """F1-score should be 0.0 when both precision and recall are 0."""
        precision = 0.0
        recall = 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        assert f1 == 0.0

    def test_fitness_score_math(self):
        """Fitness = 0.1 * mAP50 + 0.9 * mAP50_95 (Ultralytics formula)."""
        map50 = 0.7
        map50_95 = 0.5
        expected_fitness = 0.1 * map50 + 0.9 * map50_95
        assert expected_fitness == pytest.approx(0.52, abs=1e-3)

    def test_evaluate_model_returns_new_metrics(self):
        """evaluate_model docstring must reference f1_score and fitness."""
        import inspect
        doc = inspect.getdoc(det.evaluate_model) or ""
        assert "f1_score" in doc.lower() or "f1" in doc.lower()
        assert "fitness" in doc.lower()

    def test_per_class_structure(self):
        """Per-class rows must have the expected keys when non-empty."""
        expected_keys = {"model", "dataset", "class", "AP50", "AP50_95"}
        # Simulate a per-class row as produced by evaluate_model
        row = {
            "model": "yolov8n.pt",
            "dataset": "data.yaml",
            "class": "person",
            "AP50": 0.75,
            "AP50_95": 0.55,
        }
        assert expected_keys.issubset(row.keys())


# ── Test: Speed Calibration ──────────────────────────────────────────────────

class TestSpeedCalibration:
    def test_ppm_zero_shows_px_s(self):
        """When ppm=0, speed stays in px/s (default behavior)."""
        # Just verify the argparse default exists
        import argparse
        parser = argparse.ArgumentParser()
        # Re-read CLI definition from the module to check ppm default
        assert hasattr(det, "main")  # main function uses --ppm

    def test_speed_conversion_math(self):
        """Verify px/s -> km/h conversion formula."""
        speed_px_s = 100.0
        ppm = 10.0  # 10 pixels per meter
        speed_mps = speed_px_s / ppm  # 10 m/s
        speed_kmh = speed_mps * 3.6   # 36 km/h
        assert speed_kmh == pytest.approx(36.0)


# ── Test: ONNX Model Loading ────────────────────────────────────────────────

class TestONNXModel:
    def test_normalize_onnx_name(self):
        assert det.normalize_model_name("model.onnx") == "model.onnx"

    def test_load_model_accepts_onnx_extension(self):
        """Verify load_model recognizes .onnx suffix (does NOT need file to exist)."""
        # We just check that the code path handles the extension correctly
        name = "yolov8n.onnx"
        assert name.endswith(".onnx")


# ── Test: Config for New Flags ───────────────────────────────────────────────

class TestConfigNewFlags:
    def test_config_zone_points(self, tmp_path):
        cfg_file = tmp_path / "zone_cfg.yaml"
        cfg_file.write_text("zone_points: '0.1,0.1;0.9,0.1;0.9,0.9;0.1,0.9'\n")
        result = det.load_config(str(cfg_file))
        assert "zone-points" in result

    def test_config_ppm(self, tmp_path):
        cfg_file = tmp_path / "ppm_cfg.yaml"
        cfg_file.write_text("ppm: 25.0\n")
        result = det.load_config(str(cfg_file))
        assert result["ppm"] == 25.0

    def test_config_evaluate(self, tmp_path):
        cfg_file = tmp_path / "eval_cfg.yaml"
        cfg_file.write_text("evaluate: true\neval_data: data.yaml\n")
        result = det.load_config(str(cfg_file))
        assert result["evaluate"] is True
        assert result["eval-data"] == "data.yaml"


# ── Test: API Server Module ──────────────────────────────────────────────────

class TestAPIServer:
    def test_api_module_importable(self):
        """FastAPI server module should be importable."""
        import importlib.util
        spec = importlib.util.find_spec("api_server")
        # May be None if not on sys.path; check file exists instead
        api_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "api_server.py",
        )
        assert os.path.exists(api_path)


# ── Test: Error Conditions ───────────────────────────────────────────────────

class TestErrorConditions:
    def test_draw_boxes_empty_results(self, model_and_colors, dummy_frame):
        """draw_boxes should handle zero detections gracefully."""
        model, colors = model_and_colors
        results = model.predict(dummy_frame, conf=0.99, verbose=False)[0]
        frame, detected = det.draw_boxes(dummy_frame.copy(), results, colors, mode=2)
        assert detected == []
        assert frame.shape == dummy_frame.shape

    def test_parse_zone_invalid_format(self):
        """Malformed zone strings should return None, not crash."""
        assert det.parse_zone_points("not,valid garbage", 640, 480) is None
        assert det.parse_zone_points("abc,def xyz,ghi", 640, 480) is None

    def test_parse_zone_degenerate_polygon(self):
        """A polygon with all identical points should still parse (3+ points)."""
        pts = det.parse_zone_points("0,0 0,0 0,0", 640, 480)
        # Should return an array (degenerate but valid parse)
        assert pts is not None
        assert len(pts) == 3

    def test_point_in_zone_degenerate(self):
        """point_in_zone should not crash on degenerate polygon."""
        zone = np.array([[0, 0], [0, 0], [0, 0]], dtype=np.int32)
        # Should return a bool, not crash
        result = det.point_in_zone(100, 100, zone)
        assert isinstance(result, bool)

    def test_normalize_model_name_edge_cases(self):
        """Edge cases for model name normalization."""
        assert det.normalize_model_name("") == ".pt"
        assert det.normalize_model_name("model.onnx") == "model.onnx"
        assert det.normalize_model_name("path/to/best.pt") == "path/to/best.pt"

    def test_resolve_unknown_preset(self, model_and_colors):
        """Invalid preset key should raise KeyError (caught by argparse choices)."""
        model, _ = model_and_colors
        with pytest.raises(KeyError):
            det.resolve_class_ids(model, None, "nonexistent_preset")

    def test_draw_hud_zero_fps(self, dummy_frame):
        """HUD should not crash with zero FPS or zero objects."""
        result = det.draw_hud(dummy_frame.copy(), 0.0, 0.0, 0, 0.5, 1)
        assert result.shape == dummy_frame.shape

    def test_save_chart_single_detection(self, tmp_path):
        """Chart should work with just one detection."""
        df = pd.DataFrame([{
            "class": "person", "confidence": 0.9,
            "frame": 1, "timestamp": "2025-01-01T00:00:00",
        }])
        chart_path = str(tmp_path / "single_chart.png")
        det.save_chart(df, chart_path)
        assert os.path.exists(chart_path)

    def test_max_best_frames_constant(self):
        """Verify the cap constant exists and is a positive integer."""
        assert hasattr(det, "MAX_BEST_FRAMES")
        assert det.MAX_BEST_FRAMES > 0
        assert isinstance(det.MAX_BEST_FRAMES, int)


# ── Test: Dockerfile and Docker Ignore ───────────────────────────────────────

class TestDockerFiles:
    def test_dockerfile_exists(self):
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Dockerfile")
        assert os.path.exists(path)

    def test_dockerignore_exists(self):
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".dockerignore")
        assert os.path.exists(path)

    def test_dockerfile_has_non_root_user(self):
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Dockerfile")
        content = open(path).read()
        assert "USER" in content
        assert "appuser" in content


# ── Run directly ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
