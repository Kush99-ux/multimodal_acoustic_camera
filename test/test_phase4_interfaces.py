"""C-14/C-28, trace schema, panel wording and app wiring for Phase 4.

YOLO, PyTorch and the application itself are never imported: the segmenter is
loaded with stub modules and demo/app.py is only parsed.
"""

from __future__ import annotations

import ast
import importlib
import importlib.util
import json
import sys
import types
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np

from .pipeline_support import diagnostic_recorder, render_pacer, trace_reader

_ROOT = Path(__file__).resolve().parents[1]


def _load_segmentation():
    settings = types.ModuleType("config.settings")
    for name, value in {
        "MODEL_PATH": "stub.pt", "CONFIDENCE_THRESHOLD": 0.25, "IOU_THRESHOLD": 0.45,
        "YOLO_DEVICE": "cpu", "YOLO_VERBOSE": False, "YOLO_TORCH_NUM_THREADS": None,
    }.items():
        setattr(settings, name, value)
    torch = types.ModuleType("torch")
    torch.threads = 8
    torch.get_num_threads = lambda: torch.threads
    torch.set_num_threads = Mock(side_effect=lambda n: setattr(torch, "threads", n))
    ultralytics = types.ModuleType("ultralytics")
    ultralytics.YOLO = Mock()
    spec = importlib.util.spec_from_file_location(
        "_phase4_segmentation", _ROOT / "vision" / "segmentation.py")
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {
        "config.settings": settings, "torch": torch, "ultralytics": ultralytics,
    }):
        spec.loader.exec_module(module)
    return module, torch


class _Tensor:
    def __init__(self, value):
        self.value = value

    def item(self):
        return self.value

    def tolist(self):
        return list(self.value)

    def detach(self):
        return self

    cpu = detach

    def numpy(self):
        return self.value


def _yolo_results():
    box = types.SimpleNamespace(
        cls=_Tensor(0), conf=_Tensor(0.8), xyxy=[_Tensor((2.0, 2.0, 10.0, 8.0))])
    return types.SimpleNamespace(
        boxes=[box], names={0: "person"},
        masks=types.SimpleNamespace(data=[_Tensor(np.ones((4, 4), np.float32))]),
    )


class SegmenterOptionTests(unittest.TestCase):
    def setUp(self):
        self.module, self.torch = _load_segmentation()
        self.frame = np.zeros((12, 16, 3), np.uint8)

    def segmenter(self, **kwargs):
        segmenter = self.module.YOLOSegmenter(**kwargs)
        segmenter.model.predict = Mock(return_value=[_yolo_results()])
        return segmenter

    def test_boxes_are_identical_with_and_without_masks(self):
        segmenter = self.segmenter()
        full = segmenter.detect(self.frame)[0]
        light = segmenter.detect(self.frame, with_masks=False)[0]
        self.assertEqual(full.mask.shape, (12, 16))  # default behaviour unchanged
        self.assertIsNotNone(full.mask_centroid)
        self.assertIsNone(light.mask)
        self.assertIsNone(light.mask_centroid)
        for name in ("class_id", "class_name", "confidence", "bbox", "bbox_centroid"):
            self.assertEqual(getattr(full, name), getattr(light, name))

    def test_thread_limit_is_off_by_default(self):
        self.segmenter().detect(self.frame)
        self.torch.set_num_threads.assert_not_called()

    def test_thread_limit_is_restored_after_ultralytics_resets_it(self):
        segmenter = self.segmenter(torch_num_threads=2)
        segmenter.detect(self.frame)
        self.assertEqual(self.torch.threads, 2)
        self.torch.threads = 8  # what Ultralytics does on first use
        segmenter.detect(self.frame)
        self.assertEqual(self.torch.threads, 2)
        with self.assertRaises(ValueError):
            self.module.YOLOSegmenter(torch_num_threads=0)


class RenderPacerTests(unittest.TestCase):
    def simulate(self, pacer, snapshot_rate, seconds=10.0, step=0.001):
        renders = 0
        for tick in range(int(seconds / step)):
            now = tick * step
            version = int(now * snapshot_rate)
            if pacer.due(now, version):
                pacer.rendered(now, version)
                renders += 1
        return renders / seconds

    def test_redraw_rate_is_capped_and_has_a_floor(self):
        self.assertLessEqual(self.simulate(render_pacer.RenderPacer(30, 5), 500.0), 30.0)
        self.assertGreaterEqual(self.simulate(render_pacer.RenderPacer(30, 5), 500.0), 28.0)
        self.assertAlmostEqual(self.simulate(render_pacer.RenderPacer(30, 5), 0.0), 5.0, delta=0.2)
        self.assertAlmostEqual(self.simulate(render_pacer.RenderPacer(30, 5), 12.0), 12.0, delta=0.5)

    def test_input_is_polled_often_and_redraws_at_the_next_permitted_time(self):
        pacer = render_pacer.RenderPacer(30, 5)
        pacer.rendered(1.0, 1)
        self.assertFalse(pacer.due(1.034, 1))
        pacer.request()
        self.assertFalse(pacer.due(1.010, 1))
        self.assertTrue(pacer.due(1.034, 1))
        for offset in (0.0, 0.01, 0.0333, 0.1, 5.0):
            self.assertTrue(1 <= pacer.wait_ms(1.0 + offset) <= 10)

    def test_invalid_rates_are_rejected(self):
        for rates in ((30, 0), (5, 30)):
            with self.assertRaises(ValueError):
                render_pacer.RenderPacer(*rates)


class TraceSchemaTests(unittest.TestCase):
    V1 = [
        {"event": "recording_started", "schema_version": 1},
        {"event": "runner_iteration", "timestamp_monotonic": 5.0, "runner_iteration_id": 3,
         "audio_read_duration_ms": 1.2, "localization_sequence_id": 8, "azimuth_deg": 91.0,
         "camera_frame_id": 12, "camera_status": "frame_available", "sync_delta_ms": 4.0,
         "synchronized": True, "yolo_inference_duration_ms": 110.0, "total_runner_step_ms": 137.0},
        {"event": "snapshot_published", "snapshot_publication_id": 1},
        {"event": "recording_stopped", "dropped_event_count": 0},
    ]

    def write(self, directory, rows, tail=""):
        path = Path(directory) / "trace.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows) + tail, encoding="utf-8")
        return path

    def test_version_1_trace_is_read_in_the_version_2_layout(self):
        with TemporaryDirectory() as directory:
            path = self.write(directory, self.V1)
            before = path.read_bytes()
            version, rows = trace_reader.read_trace(path)
            self.assertEqual(path.read_bytes(), before)
        self.assertEqual(version, 1)
        by_event = {row["event"]: row for row in rows}
        acoustic = by_event["runner_iteration"]
        self.assertEqual(acoustic["azimuth_deg"], 91.0)
        self.assertEqual(acoustic["total_runner_step_ms"], 137.0)
        self.assertNotIn("camera_frame_id", acoustic)
        self.assertEqual(by_event["composition"]["sync_delta_ms"], 4.0)
        self.assertEqual(by_event["composition"]["localization_sequence_id"], 8)
        self.assertEqual(by_event["vision_inference"]["yolo_inference_duration_ms"], 110.0)
        self.assertEqual(by_event["vision_inference"]["camera_frame_id"], 12)
        self.assertIn("snapshot_published", by_event)
        # Every original value is still present somewhere.
        merged = {}
        for name in ("vision_inference", "composition", "runner_iteration"):
            merged.update(by_event[name])
        for key, value in self.V1[1].items():
            self.assertEqual(merged[key], value, key)

    def test_version_1_step_without_inference_has_no_vision_row(self):
        row = dict(self.V1[1], yolo_inference_duration_ms=0.0)
        events = [r["event"] for r in trace_reader.convert_v1_iteration(row)]
        self.assertEqual(events, ["runner_iteration", "composition"])

    def test_new_traces_are_version_2_and_keep_every_version_1_field(self):
        with TemporaryDirectory() as directory:
            recorder = diagnostic_recorder.DiagnosticRecorder(directory)
            path = recorder.start()
            recorder.record_event("vision_inference", {
                "vision_inference_id": 1, "camera_frame_id": 4, "image": "never"})
            recorder.record_event("composition", {
                "view_camera_frame_id": 4, "acoustic_result_state": "fresh", "camera_url": "never"})
            recorder.stop()
            version, rows = trace_reader.read_trace(path)
        self.assertEqual(version, 2)
        self.assertEqual([r["event"] for r in rows], [
            "recording_started", "vision_inference", "composition", "recording_stopped"])
        self.assertNotIn("image", rows[1])
        self.assertNotIn("camera_url", rows[2])
        fields = diagnostic_recorder._EVENT_FIELDS
        self.assertTrue(set(self.V1[1]) - {"event", "timestamp_monotonic"}
                        <= fields["runner_iteration"])
        moved = {name for name in fields["runner_iteration"]
                 if trace_reader._is_composition_field(name)}
        self.assertEqual(moved - fields["composition"], set())

    def test_interrupted_last_line_and_unknown_version(self):
        with TemporaryDirectory() as directory:
            version, rows = trace_reader.read_trace(self.write(directory, self.V1, '{"event": "gui'))
            self.assertEqual((version, rows[-1]["event"]), (1, "recording_stopped"))
        with self.assertRaises(ValueError):
            trace_reader.convert_rows([{"event": "recording_started", "schema_version": 3}])


class PanelWordingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        package = types.ModuleType("demo.panels")
        package.__path__ = [str(_ROOT / "demo" / "panels")]
        with patch.dict(sys.modules, {"demo.panels": package}):
            cls.vision = importlib.import_module("demo.panels.vision_panel")
            cls.fusion = importlib.import_module("demo.panels.multimodal_panel")

    def status(self, **telemetry):
        values = {"camera_connected": True, "yolo_running": True, "yolo_enabled": True,
                  "yolo_object": "NONE", "yolo_confidence": 0.0}
        values.update(telemetry)
        panel = self.vision.VisionPanel(x=10, y=68, w=1580, h=790)
        canvas = np.zeros((900, 1600, 3), np.uint8)
        frame = np.zeros((48, 64, 3), np.uint8)
        frame.flags.writeable = False  # snapshots are read-only
        with patch.object(self.vision, "draw_metric_row") as rows:
            panel.render(canvas, frame, values)
        return rows.call_args_list[0].args[4]

    def test_vision_panel_explains_live_video_without_detections(self):
        self.assertIn("Inference error", self.status(yolo_status="error", yolo_object="ERROR"))
        self.assertIn("not responding", self.status(yolo_status="stale"))
        self.assertIn("Waiting", self.status(yolo_status="waiting"))
        self.assertEqual(self.status(yolo_status="ready"), "No detection")
        self.assertEqual(self.status(
            yolo_status="ready", yolo_object="person", yolo_confidence=0.9,
            yolo_box=(1, 1, 9, 9), yolo_center=(5, 5)), "person detected")

    def test_fusion_panel_accepts_a_read_only_overlay(self):
        panel = self.fusion.MultimodalPanel(x=10, y=68, w=1580, h=790)
        canvas = np.zeros((900, 1600, 3), np.uint8)
        overlay = np.zeros((48, 64, 3), np.uint8)
        overlay.flags.writeable = False
        with patch.object(self.fusion.cv2, "putText", wraps=self.fusion.cv2.putText) as text:
            panel.render(canvas, overlay, {
                "camera_connected": True, "yolo_enabled": True, "yolo_status": "stale",
                "acoustic_result_state": "expired", "localization_status": "no_audio_frame"})
        drawn = " ".join(str(call.args[1]) for call in text.call_args_list)
        self.assertIn("last result expired", drawn)
        self.assertIn("YOLO: stale (live video)", drawn)


class AppWiringTests(unittest.TestCase):
    """demo/app.py is parsed, never imported."""

    @classmethod
    def setUpClass(cls):
        tree = ast.parse((_ROOT / "demo" / "app.py").read_text(encoding="utf-8"))
        cls.app = next(n for n in tree.body
                       if isinstance(n, ast.ClassDef) and n.name == "ProfessorDemoApp")

    def test_gui_reads_images_only_from_the_snapshot(self):
        names = {n.attr for n in ast.walk(self.app) if isinstance(n, ast.Attribute)}
        self.assertEqual({n for n in names if n.startswith(("latest_", "_latest_"))},
                         {"latest_snapshot", "latest_telemetry"} & names)
        run = next(n for n in self.app.body if isinstance(n, ast.FunctionDef) and n.name == "run")
        reads = [n for n in ast.walk(run)
                 if isinstance(n, ast.Attribute) and n.attr == "latest_snapshot"]
        self.assertEqual(len(reads), 1)

    def test_gui_never_calls_the_runner_stages(self):
        called = {n.func.attr for n in ast.walk(self.app)
                  if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)}
        self.assertEqual(called & {"step", "acoustic_step", "detect", "read"}, set())

    def test_configured_defaults(self):
        tree = ast.parse((_ROOT / "config" / "settings.py").read_text(encoding="utf-8"))
        values = {}
        for node in tree.body:
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant):
                values[node.targets[0].id] = node.value.value
        self.assertEqual(values["ACOUSTIC_RESULT_MAX_AGE_MS"], 256.0)
        self.assertIsNone(values["YOLO_TORCH_NUM_THREADS"])
        self.assertEqual((values["DISPLAY_MAX_FPS"], values["DISPLAY_MIN_REFRESH_FPS"]), (30.0, 5.0))
        self.assertEqual(values["YOLO_DEVICE"], "cpu")


if __name__ == "__main__":
    unittest.main()
