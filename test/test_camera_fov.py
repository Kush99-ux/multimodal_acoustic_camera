"""C-32: projection FOV per camera source, separate from the MUSIC grid.

Synthetic images only. These tests do not validate any physical FOV.
"""

from __future__ import annotations

import ast
import importlib
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from .pipeline_support import pipeline_types
from .test_overlay_projection import AcousticHeatmapVisualizer, build_angular_axes
from .test_runner_result_freshness import DemoPipelineRunner, _projection_module

_ROOT = Path(__file__).resolve().parents[1]


def _literal(name):
    tree = ast.parse((_ROOT / "config" / "settings.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == name:
            return ast.literal_eval(node.value)
    raise AssertionError(name)


def _visualizer(fov_h=50.0, fov_v=37.5):
    return AcousticHeatmapVisualizer(horizontal_fov_deg=fov_h, vertical_fov_deg=fov_v)


def _runner(fov_by_source):
    runner = object.__new__(DemoPipelineRunner)
    runner.localizer = None  # default grid axes
    runner.visualizer = _visualizer()
    runner.projections = _projection_module.ProjectionSelector(
        runner.visualizer, (50.0, 37.5), fov_by_source, _visualizer)
    return runner


def _telemetry(source):
    return {
        "camera_source_id": source, "peak_direction_available": True, "peak_valid": True,
        "azimuth_deg": 100.0, "elevation_deg": -1.0,
    }


class CameraFovTests(unittest.TestCase):
    def test_settings_keep_esp32_and_grid_values_and_leave_the_phone_unset(self):
        fov = _literal("CAMERA_FOV_BY_SOURCE")
        self.assertEqual(fov["esp32"], (50.0, 37.5))
        self.assertIsNone(fov["mobile"])
        self.assertIsNone(fov["custom"])
        self.assertEqual((_literal("CAMERA_FOV_H"), _literal("CAMERA_FOV_V")), (50.0, 37.5))
        self.assertEqual(_literal("ACOUSTIC_OVERLAY_ELEVATION_CENTER_DEG"), -6.0)

    def test_search_grid_does_not_depend_on_the_camera_fov(self):
        for path in (_ROOT / "acoustic").glob("*.py"):
            self.assertNotIn("CAMERA_FOV_BY_SOURCE", path.read_text(encoding="utf-8"), path.name)
        azimuth, elevation = build_angular_axes()
        _runner({"mobile": (70.0, 40.0)}).projections.select("mobile")
        again = build_angular_axes()
        np.testing.assert_array_equal(azimuth, again[0])
        np.testing.assert_array_equal(elevation, again[1])
        self.assertEqual((azimuth[0], elevation[0]), (65.0, -18.75))

    def test_marker_and_error_use_the_displayed_source(self):
        runner = _runner({"esp32": (50.0, 37.5), "mobile": (70.0, 40.0), "custom": None})
        results = {}
        for source, (fov_h, fov_v), status in (
            ("esp32", (50.0, 37.5), "configured"), ("mobile", (70.0, 40.0), "configured"),
            ("custom", (50.0, 37.5), "unconfigured"), ("unknown", (50.0, 37.5), "unconfigured"),
        ):
            telemetry = _telemetry(source)
            runner.annotate_projection(telemetry, 640, 480, (100, 100))
            u, v = _visualizer(fov_h, fov_v).angle_to_image(100.0, -1.0, 640, 480)
            with self.subTest(source=source):
                self.assertEqual(
                    (telemetry["camera_fov_h_deg"], telemetry["camera_fov_v_deg"],
                     telemetry["camera_fov_status"]), (fov_h, fov_v, status))
                self.assertAlmostEqual(
                    telemetry["pixel_error_gt"], float(np.hypot(u - 100, v - 100)), places=3)
            results[source] = telemetry["pixel_error_gt"]
        self.assertNotAlmostEqual(results["esp32"], results["mobile"])
        self.assertEqual(results["esp32"], results["custom"])

    def test_heatmap_and_marker_share_the_selected_projection(self):
        azimuth, elevation = build_angular_axes()
        heatmap = np.zeros((elevation.size, azimuth.size))
        heatmap[40:44, 60:64] = 1.0
        frame = np.zeros((480, 640, 3), np.uint8)
        overlays = {}
        for name, fov in (("wide", (70.0, 40.0)), ("default", None)):
            runner = _runner({"mobile": fov})
            used = []
            for visualizer in {id(v): v for v in (
                runner.visualizer, runner.projections.select("mobile")[0])}.values():
                original = visualizer.heatmap_to_image
                visualizer.heatmap_to_image = (
                    lambda *a, _o=original, _v=visualizer, **k: (used.append(_v), _o(*a, **k))[1])
            telemetry = _telemetry("mobile")
            runner.annotate_projection(telemetry, 640, 480, None)
            overlays[name] = runner.render_overlay(telemetry, frame, (), heatmap)
            self.assertEqual(used, [runner.projections.select("mobile")[0]])
        self.assertFalse(np.array_equal(overlays["wide"], overlays["default"]))

    def test_esp32_overlay_is_identical_to_the_previous_projection(self):
        azimuth, elevation = build_angular_axes()
        heatmap = np.random.default_rng(1).random((elevation.size, azimuth.size))
        frame = np.full((240, 320, 3), 60, np.uint8)
        runner = _runner(_literal("CAMERA_FOV_BY_SOURCE"))
        previous = object.__new__(DemoPipelineRunner)
        previous.localizer = None
        previous.visualizer = _visualizer()
        images = []
        for subject in (runner, previous):
            telemetry = _telemetry("esp32")
            subject.annotate_projection(telemetry, 320, 240, (50, 60))
            images.append(subject.render_overlay(telemetry, frame, (), heatmap))
            self.assertTrue(telemetry["heatmap_overlay_rendered"])
        self.assertGreater(int(np.abs(images[0].astype(int) - 60).max()), 0)
        np.testing.assert_array_equal(images[0], images[1])

    def test_no_displayed_frame_has_no_fov(self):
        telemetry = _telemetry(None)
        _runner({}).annotate_projection(telemetry, 640, 480, None)
        self.assertIsNone(telemetry["camera_fov_h_deg"])
        self.assertEqual(telemetry["camera_fov_status"], "no_camera")
        snapshot = pipeline_types.PipelineSnapshot(
            snapshot_id=1, timestamp=0.0,
            telemetry={"camera_fov_h_deg": 50.0, "camera_fov_status": "configured"},
            view_telemetry={},
        ).without_camera({})
        self.assertIsNone(snapshot.telemetry["camera_fov_h_deg"])
        self.assertEqual(snapshot.telemetry["camera_fov_status"], "no_camera")

    def test_invalid_fov_values_are_rejected(self):
        for bad in ((0.0, 30.0), (50.0, float("nan")), (200.0, 30.0), (50.0,), "x", 50.0):
            with self.subTest(value=bad), self.assertRaises(ValueError):
                _runner({"mobile": bad})

    def test_unconfigured_fov_is_labelled_in_live_fusion(self):
        package = types.ModuleType("demo.panels")
        package.__path__ = [str(_ROOT / "demo" / "panels")]
        with patch.dict(sys.modules, {"demo.panels": package}):
            module = importlib.import_module("demo.panels.multimodal_panel")
        panel = module.MultimodalPanel(0, 0, 1200, 700)
        image = np.zeros((480, 640, 3), np.uint8)
        for status, expected in (("unconfigured", True), ("configured", False)):
            texts = []
            with patch.object(module.cv2, "putText", lambda _c, text, *_a, **_k: texts.append(text)):
                panel.render(np.zeros((720, 1280, 3), np.uint8), image,
                             {"camera_connected": True, "camera_fov_status": status})
            self.assertEqual("camera FOV not configured" in " ".join(texts), expected)


if __name__ == "__main__":
    unittest.main()
