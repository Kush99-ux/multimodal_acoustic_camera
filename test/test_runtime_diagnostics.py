"""Isolated tests for the bounded runtime diagnostic JSONL recorder."""

from __future__ import annotations

import json
import importlib.util
import queue
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

_recorder_path = Path(__file__).resolve().parents[1] / "demo" / "core" / "diagnostic_recorder.py"
_recorder_spec = importlib.util.spec_from_file_location("_phase34b_diagnostic_recorder", _recorder_path)
_recorder_module = importlib.util.module_from_spec(_recorder_spec)
sys.modules[_recorder_spec.name] = _recorder_module
_recorder_spec.loader.exec_module(_recorder_module)
DiagnosticRecorder = _recorder_module.DiagnosticRecorder


class DiagnosticRecorderTests(unittest.TestCase):
    def test_trace_flushes_correlated_events_on_stop_and_filters_sensitive_fields(self):
        with TemporaryDirectory() as directory:
            recorder = DiagnosticRecorder(directory)
            path = Path(recorder.start())
            recorder.record_event("snapshot_published", {
                "snapshot_publication_id": 12,
                "runner_iteration_id": 9,
                "result_sequence_id": 8,
                "heatmap_available": True,
                "raw_audio": [1, 2, 3],
                "camera_url": "http://private.invalid/video",
            })
            recorder.record_event("gui_render", {
                "gui_render_sequence": 25,
                "snapshot_publication_id": 12,
                "runner_iteration_id": 9,
                "displayed_result_sequence_id": 8,
                "heatmap_rendered": True,
            })
            recorder.stop()

            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            publication = next(row for row in rows if row["event"] == "snapshot_published")
            render = next(row for row in rows if row["event"] == "gui_render")
            self.assertEqual(publication["snapshot_publication_id"], render["snapshot_publication_id"])
            self.assertEqual(publication["result_sequence_id"], render["displayed_result_sequence_id"])
            self.assertNotIn("raw_audio", publication)
            self.assertNotIn("camera_url", publication)
            self.assertEqual(rows[-1]["event"], "recording_stopped")
            self.assertEqual(rows[-1]["writer_error_count"], 0)

    def test_nonfinite_measurement_is_serialized_as_null(self):
        with TemporaryDirectory() as directory:
            recorder = DiagnosticRecorder(directory)
            path = Path(recorder.start())
            recorder.record_event("gui_render", {"render_duration_ms": float("nan")})
            recorder.stop()
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            row = next(item for item in rows if item["event"] == "gui_render")
            self.assertIsNone(row["render_duration_ms"])

    def test_bounded_queue_reports_dropped_events_without_blocking(self):
        with TemporaryDirectory() as directory:
            recorder = DiagnosticRecorder(directory, queue_capacity=1)
            recorder.start()
            with patch.object(recorder._queue, "put_nowait", side_effect=queue.Full):
                accepted = recorder.record_event("runner_iteration", {"runner_iteration_id": 1})
            self.assertFalse(accepted)
            self.assertEqual(recorder._dropped_event_count, 1)
            recorder.stop()

    def test_unknown_event_and_fields_are_not_written(self):
        with TemporaryDirectory() as directory:
            recorder = DiagnosticRecorder(directory)
            path = Path(recorder.start())
            self.assertFalse(recorder.record_event("unlisted_event", {"value": 1}))
            recorder.record_event("runner_iteration", {
                "runner_iteration_id": 3,
                "audio_read_wait_duration_ms": 50.2,
                "audio_callback_interval_ms": 42.7,
                "audio_eligible_window_sequence": 17,
                "unlisted_secret": "must not persist",
            })
            recorder.stop()
            content = path.read_text(encoding="utf-8")
            self.assertNotIn("unlisted_event", content)
            self.assertNotIn("unlisted_secret", content)
            row = next(
                item for item in map(json.loads, content.splitlines())
                if item["event"] == "runner_iteration"
            )
            self.assertEqual(row["audio_read_wait_duration_ms"], 50.2)
            self.assertEqual(row["audio_callback_interval_ms"], 42.7)
            self.assertEqual(row["audio_eligible_window_sequence"], 17)

    def test_writer_open_failure_is_reported_when_stopping(self):
        with TemporaryDirectory() as directory:
            recorder = DiagnosticRecorder(directory)
            with patch("builtins.open", side_effect=PermissionError):
                recorder.start()
                with self.assertRaisesRegex(OSError, "Diagnostic trace writer failed"):
                    recorder.stop()

    def test_stage_timing_camera_identity_and_reader_fields_are_recorded(self):
        with TemporaryDirectory() as directory:
            recorder = DiagnosticRecorder(directory)
            path = Path(recorder.start())
            recorder.record_event("runner_iteration", {
                "runner_iteration_id": 4,
                "camera_source_id": "mobile",
                "camera_generation_id": 2,
                "camera_retrieval_duration_ms": 0.2,
                "yolo_inference_duration_ms": 61.5,
                "audio_age_at_music_start_ms": 3.1,
                "audio_window_interval_ms": 42.7,
                "music_update_interval_ms": 43.0,
                "camera_reader_exit_reason": "read_failure_timeout",
                "camera_reader_exit_unexpected": True,
                "camera_reader_read_failures": 7,
                "camera_reader_max_decode_interval_ms": 305.5,
                "sync_delta_ms": None,
                "camera_url": "http://private.invalid/video",
            })
            recorder.stop()
            row = next(
                item for item in map(json.loads, path.read_text(encoding="utf-8").splitlines())
                if item["event"] == "runner_iteration"
            )
            self.assertEqual(row["camera_source_id"], "mobile")
            self.assertEqual(row["camera_generation_id"], 2)
            self.assertEqual(row["yolo_inference_duration_ms"], 61.5)
            self.assertEqual(row["camera_reader_exit_reason"], "read_failure_timeout")
            self.assertTrue(row["camera_reader_exit_unexpected"])
            self.assertEqual(row["camera_reader_max_decode_interval_ms"], 305.5)
            self.assertIsNone(row["sync_delta_ms"])
            self.assertNotIn("camera_url", row)

    def test_gui_rate_fields_are_recorded_and_unavailable_rates_stay_null(self):
        with TemporaryDirectory() as directory:
            recorder = DiagnosticRecorder(directory)
            path = Path(recorder.start())
            recorder.record_event("gui_render", {
                "gui_render_sequence": 1,
                "gui_loop_interval_ms": 16.4,
                "new_snapshot_presented": True,
                "gui_loop_rate_hz": 60.2,
                "presented_snapshot_rate_hz": 23.4,
                "presented_camera_frame_rate_hz": 19.6,
                "camera_frame_rate_hz": None,
                "runner_step_rate_hz": 23.4,
                "music_update_rate_hz": 23.4,
            })
            recorder.stop()
            row = next(
                item for item in map(json.loads, path.read_text(encoding="utf-8").splitlines())
                if item["event"] == "gui_render"
            )
            self.assertEqual(row["presented_snapshot_rate_hz"], 23.4)
            self.assertEqual(row["presented_camera_frame_rate_hz"], 19.6)
            self.assertIsNone(row["camera_frame_rate_hz"])
            self.assertTrue(row["new_snapshot_presented"])


if __name__ == "__main__":
    unittest.main()
