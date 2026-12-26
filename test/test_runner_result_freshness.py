"""Runner publication tests with stubbed services and no app or hardware."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import sys
import time
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np


def _module(name, **attributes):
    value = types.ModuleType(name)
    for key, item in attributes.items():
        setattr(value, key, item)
    return value


class _AcousticResult:
    def __init__(self, metadata):
        self.metadata = metadata


class _CameraPacket:
    def __init__(self):
        self.frame = np.zeros((8, 12, 3), dtype=np.uint8)
        self.timestamp = time.perf_counter()
        self.frame_id = 11
        self.source_id = "test"
        self.source_generation = 0


_settings = _module(
    "config.settings",
    STREAM_URL="http://camera.invalid/stream",
    CAMERA_FOV_H=50.0,
    CAMERA_FOV_V=37.5,
    CAMERA_FOV_BY_SOURCE={"esp32": (50.0, 37.5), "mobile": None, "custom": None},
    SESSION_RECORDING_QUEUE_CAPACITY=16,
    SESSION_RECORDING_MAX_BYTES=None,
    SAMPLE_RATE=48000,
    FRAME_SIZE=4,
    SYNC_TOLERANCE_MS=100.0,
    NOISE_THRESHOLD_DB=15.0,
    AUDIO_RECOVERY_MAX_ATTEMPTS=3,
    AUDIO_RECOVERY_INITIAL_DELAY_SEC=1.0,
    AUDIO_RECOVERY_MAX_DELAY_SEC=4.0,
)
_audio_module = _module(
    "acoustic.audio",
    AudioAcquisition=object,
    AudioFrame=object,
)

# Loaded by path: importing it as demo.core.projection would first run
# demo/core/__init__.py, which imports the live runner.
_projection_spec = importlib.util.spec_from_file_location(
    "_runner_projection", Path(__file__).resolve().parents[1] / "demo" / "core" / "projection.py"
)
_projection_module = importlib.util.module_from_spec(_projection_spec)
_projection_spec.loader.exec_module(_projection_module)

_runner_dependencies = {
    "demo.core.projection": _projection_module,
    "config.settings": _settings,
    "acoustic.audio": _audio_module,
    "acoustic.music": _module("acoustic.music", MusicLocalizer=object),
    "acoustic.models": _module("acoustic.models", AcousticFrame=_AcousticResult),
    "vision.camera": _module(
        "vision.camera", CameraAcquisition=object, CameraFrame=_CameraPacket
    ),
    "vision.segmentation": _module("vision.segmentation", YOLOSegmenter=object),
    "vision.models": _module("vision.models", VisionFrame=object),
    "fusion.synchronization": _module("fusion.synchronization", TimestampSynchronizer=object),
    "fusion.visualization": _module("fusion.visualization", AcousticHeatmapVisualizer=object),
    "demo.core.diagnostics": _module("demo.core.diagnostics", StreamDiagnostics=object),
    "demo.core.logger": _module("demo.core.logger", DemoLogger=object),
    "hardware.devices": _module(
        "hardware.devices",
        AudioDeviceInfo=object,
        find_uma16_device=Mock(),
        resolve_camera_stream=Mock(),
    ),
}
_runner_path = Path(__file__).resolve().parents[1] / "demo" / "core" / "runner.py"
with patch.dict(sys.modules, _runner_dependencies):
    _spec = importlib.util.spec_from_file_location("_phase32_runner_subject", _runner_path)
    _runner_module = importlib.util.module_from_spec(_spec)
    sys.modules[_spec.name] = _runner_module
    _spec.loader.exec_module(_runner_module)
    DemoPipelineRunner = _runner_module.DemoPipelineRunner


class _AudioStub:
    def __init__(self, frames, events=None):
        self.frames = iter(frames)
        self.events = events if events is not None else []
        self.timeouts = []

    def read(self, timeout):
        self.events.append("audio")
        self.timeouts.append(timeout)
        return next(self.frames)


def _audio_frame(frame_id, read_timeout_count=0):
    return types.SimpleNamespace(
        data=np.ones((4, 1), dtype=np.float32),
        timestamp=time.perf_counter() - 0.01,
        frame_id=frame_id,
        callback_block_sequence=5,
        sample_count=4,
        buffer_occupancy=6,
        buffer_capacity=12,
        skipped_windows=0,
        total_skipped_windows=0,
        overflow_count=0,
        input_samples_received=100,
        ring_overwrite_samples=0,
        read_timeout_count=read_timeout_count,
        read_wait_duration_ms=2.0,
        eligible_window_sequence=frame_id,
    )


def _runner(audio_frames, localize, events=None):
    events = events if events is not None else []
    runner = object.__new__(DemoPipelineRunner)
    runner.simulate = False
    runner._sim_audio_frames = None
    runner._sim_image = None
    runner._sim_frame_idx = 0
    runner.audio = _AudioStub(audio_frames, events)
    runner.audio_connected = True
    runner.camera = types.SimpleNamespace(read=lambda: (events.append("camera") or _CameraPacket()))
    runner.camera_connected = True
    runner.localizer = types.SimpleNamespace(
        localize_audio_frame=lambda frame: (events.append("music") or localize(frame))
    )
    runner.segmenter = types.SimpleNamespace(
        detect=lambda _image: (events.append("yolo") or [])
    )
    runner.yolo_enabled = True
    runner.yolo_running = True
    runner.music_running = True
    runner.diagnostics_enabled = False
    runner.diagnostics = types.SimpleNamespace(
        get_sync_stats=lambda: {}, record_sync_delta=Mock()
    )
    runner.visualizer = types.SimpleNamespace(
        angle_to_image=lambda *_args: (6, 4),
        heatmap_to_image=Mock(
            side_effect=lambda _heatmap, width, height, **_kw: np.full(
                (height, width), 0.5, dtype=np.float32
            )
        ),
    )
    runner.logger = types.SimpleNamespace(record_frame=Mock())
    runner.gt_click = None
    runner.latest_heatmap = None
    runner.latest_camera_frame = None
    runner.latest_overlaid_frame = None
    runner.latest_raw_audio = None
    runner.latest_telemetry = {}
    runner._localization_sequence_id = 0
    runner._last_processed_audio_timestamp = None
    runner._last_music_processing_start = None
    runner.stream_url = "test"
    return runner


class RunnerResultFreshnessTests(unittest.TestCase):
    def test_audio_read_timeout_allows_one_configured_hop_with_margin(self):
        runner = _runner([_audio_frame(1)], Mock(return_value=_AcousticResult({
            "heatmap": None,
            "valid": False,
            "music_status": "noise_gated",
        })))

        runner.step()

        self.assertEqual(runner.audio.timeouts, [0.05])

    def test_successful_audio_telemetry_keeps_cumulative_timeout_count(self):
        runner = _runner([_audio_frame(1, read_timeout_count=3)], Mock(return_value=_AcousticResult({
            "heatmap": None,
            "valid": False,
            "music_status": "noise_gated",
        })))

        telemetry = runner.step()

        self.assertEqual(telemetry["audio_read_outcome"], "frame_returned")
        self.assertEqual(telemetry["audio_read_timeout_count"], 3)
        self.assertEqual(telemetry["audio_read_wait_duration_ms"], 2.0)
        self.assertEqual(telemetry["audio_eligible_window_sequence"], 1)

    def test_timeout_telemetry_keeps_outcome_and_cumulative_diagnostics(self):
        runner = _runner([None], Mock())
        runner.audio.get_diagnostics = lambda: {
            "last_read_outcome": "timeout_no_new_eligible_frame",
            "read_timeout_count": 4,
            "last_read_wait_duration_ms": 50.2,
            "callback_count": 12,
            "callback_interval_ms": 42.7,
            "eligible_window_sequence": 9,
            "portaudio_overflow_count": 0,
        }

        telemetry = runner.step()

        self.assertEqual(
            telemetry["audio_read_outcome"], "timeout_no_new_eligible_frame"
        )
        self.assertEqual(telemetry["audio_read_timeout_count"], 4)
        self.assertEqual(telemetry["audio_read_wait_duration_ms"], 50.2)
        self.assertEqual(telemetry["audio_callback_interval_ms"], 42.7)
        self.assertEqual(telemetry["audio_eligible_window_sequence"], 9)
        self.assertEqual(telemetry["music_processing_status"], "no_audio_frame")

    def test_close_stops_audio_stream_after_audio_was_marked_disconnected(self):
        runner = _runner([], Mock())
        stop = Mock()
        runner.audio.stop = stop
        runner.audio_connected = False
        runner.camera_connected = False

        runner.close()

        stop.assert_called_once_with()

    def test_iteration_ids_are_sequential_and_zero_map_is_available(self):
        localize = Mock(return_value=_AcousticResult({
            "heatmap": np.zeros((2, 2), dtype=np.float64),
            "azimuth_deg": None,
            "elevation_deg": None,
            "db_level": 5.0,
            "valid": False,
            "music_status": "noise_gated",
            "spectrum_flat": True,
        }))
        runner = _runner([_audio_frame(1), _audio_frame(2)], localize)
        first = runner.step()
        second = runner.step()
        self.assertEqual((first["runner_iteration_id"], second["runner_iteration_id"]), (1, 2))
        self.assertEqual(first["music_processing_status"], "noise_gated")
        self.assertTrue(first["heatmap_available"])
        self.assertTrue(first["heatmap_all_zero"])
        self.assertFalse(first["peak_direction_available"])

    def test_missing_heatmap_is_distinct_from_zero_heatmap(self):
        runner = _runner([_audio_frame(1), _audio_frame(2)], Mock(side_effect=[
            _AcousticResult({"heatmap": np.zeros((2, 2)), "valid": False, "music_status": "noise_gated"}),
            _AcousticResult({"heatmap": None, "valid": False, "music_status": "noise_gated"}),
        ]))
        zero_map = runner.step()
        missing_map = runner.step()
        self.assertTrue(zero_map["heatmap_available"])
        self.assertTrue(zero_map["heatmap_all_zero"])
        self.assertFalse(missing_map["heatmap_available"])
        self.assertIsNone(missing_map["heatmap_all_zero"])

    def test_camera_unavailability_does_not_change_acoustic_status(self):
        result = _AcousticResult({
            "heatmap": np.ones((2, 2)), "azimuth_deg": 90.0,
            "elevation_deg": 0.0, "db_level": 50.0, "valid": True,
        })
        runner = _runner([_audio_frame(1)], Mock(return_value=result))
        runner.camera = types.SimpleNamespace(read=lambda: None)
        telemetry = runner.step()
        self.assertEqual(telemetry["camera_status"], "no_camera_frame")
        self.assertEqual(telemetry["music_processing_status"], "valid")
        self.assertEqual(telemetry["sync_status"], "sync_unavailable")

    def test_runner_iteration_event_carries_audio_and_result_identity(self):
        recorder = Mock()
        runner = _runner([_audio_frame(7)], Mock(return_value=_AcousticResult({
            "heatmap": np.ones((2, 2)), "azimuth_deg": 90.0,
            "elevation_deg": 0.0, "db_level": 50.0, "valid": True,
        })))
        runner.diagnostic_recorder = recorder
        telemetry = runner.step()
        recorder.record_event.assert_called_once_with("runner_iteration", telemetry)
        self.assertEqual(telemetry["audio_frame_id"], 7)
        self.assertEqual(telemetry["localization_sequence_id"], 1)

    def test_missing_audio_clears_map_and_current_localization_fields(self):
        heatmap = np.ones((2, 2), dtype=np.float64)
        localize = Mock(return_value=_AcousticResult({
            "heatmap": heatmap,
            "azimuth_deg": 101.0,
            "elevation_deg": 2.0,
            "db_level": 55.0,
            "valid": True,
            "peak_response_normalized": 1.0,
            "peak_separation_normalized": 0.4,
        }))
        events = []
        runner = _runner([_audio_frame(1), None], localize, events)

        first = runner.step()
        self.assertIs(runner.latest_heatmap, heatmap)
        self.assertEqual(first["audio_frame_id"], 1)
        self.assertEqual(first["localization_sequence_id"], 1)
        self.assertEqual(first["localization_status"], "valid")
        for key in (
            "audio_read_duration_ms",
            "music_processing_duration_ms",
            "camera_retrieval_duration_ms",
            "yolo_inference_duration_ms",
            "total_runner_step_ms",
        ):
            self.assertGreaterEqual(first[key], 0.0)
        self.assertEqual(events[:4], ["audio", "music", "camera", "yolo"])

        second = runner.step()
        self.assertIsNone(runner.latest_heatmap)
        self.assertEqual(second["localization_status"], "no_audio_frame")
        self.assertIsNone(second["localization_sequence_id"])
        self.assertIsNone(second["azimuth_deg"])
        self.assertFalse(second["peak_valid"])
        localize.assert_called_once()

    def test_localization_exception_publishes_error_without_old_peak(self):
        def fail(_frame):
            raise ArithmeticError("synthetic failure")

        runner = _runner([_audio_frame(2)], fail)
        runner.latest_heatmap = np.ones((2, 2), dtype=np.float64)
        telemetry = runner.step()

        self.assertIsNone(runner.latest_heatmap)
        self.assertEqual(telemetry["localization_status"], "processing_error")
        self.assertEqual(telemetry["localization_error_type"], "ArithmeticError")
        self.assertEqual(telemetry["audio_frame_id"], 2)
        self.assertEqual(telemetry["localization_sequence_id"], 1)
        self.assertIsNone(telemetry["azimuth_deg"])
        self.assertFalse(telemetry["peak_valid"])

    # ---- Phase 0: C-06 / C-05 / C-16 ------------------------------------

    @staticmethod
    def _valid_result():
        return _AcousticResult({
            "heatmap": np.ones((2, 2)), "azimuth_deg": 90.0,
            "elevation_deg": 0.0, "db_level": 50.0, "valid": True,
        })

    def test_unavailable_sync_is_none_not_zero(self):
        runner = _runner([_audio_frame(1)], Mock(return_value=self._valid_result()))
        runner.camera = types.SimpleNamespace(read=lambda: None)
        telemetry = runner.step()
        self.assertEqual(telemetry["sync_status"], "sync_unavailable")
        self.assertIsNone(telemetry["sync_delta_ms"])
        self.assertFalse(telemetry["synchronized"])
        runner.diagnostics.record_sync_delta.assert_not_called()

    def test_missing_audio_frame_leaves_sync_unmeasured(self):
        runner = _runner([None], Mock())
        telemetry = runner.step()
        self.assertIsNone(telemetry["sync_delta_ms"])
        self.assertEqual(telemetry["sync_unavailable_reason"], "no_audio_frame")

    def test_measured_sync_is_a_float(self):
        runner = _runner([_audio_frame(1)], Mock(return_value=self._valid_result()))
        telemetry = runner.step()
        self.assertEqual(telemetry["sync_status"], "synchronized")
        self.assertIsInstance(telemetry["sync_delta_ms"], float)
        self.assertGreaterEqual(telemetry["sync_delta_ms"], 0.0)

    def test_heatmap_overlay_uses_shared_projection_with_grid_axes(self):
        runner = _runner([_audio_frame(1)], Mock(return_value=self._valid_result()))
        runner.localizer.az_values = np.asarray([80.0, 100.0])
        runner.localizer.el_values = np.asarray([-5.0, 5.0])
        telemetry = runner.step()
        self.assertTrue(telemetry["heatmap_overlay_rendered"])
        call = runner.visualizer.heatmap_to_image.call_args
        self.assertEqual(call.args[1:], (12, 8))
        np.testing.assert_array_equal(call.kwargs["az_values"], [80.0, 100.0])
        np.testing.assert_array_equal(call.kwargs["el_values"], [-5.0, 5.0])

    def test_overlay_outside_grid_coverage_keeps_camera_pixels(self):
        runner = _runner([_audio_frame(1)], Mock(return_value=self._valid_result()))
        packet = _CameraPacket()
        packet.frame = np.zeros((100, 100, 3), dtype=np.uint8)
        runner.camera = types.SimpleNamespace(read=lambda: packet)
        projected = np.full((100, 100), 0.5, dtype=np.float32)
        projected[70:, :] = np.nan  # no acoustic data in the bottom rows
        runner.visualizer.heatmap_to_image = Mock(return_value=projected)
        runner.step()
        overlaid = runner.latest_overlaid_frame
        # The camera frame is all zeros. Rows without acoustic data must stay
        # untouched (the marker, crosshair and labels are drawn far above).
        self.assertTrue(np.all(overlaid[90, :] == 0))
        self.assertTrue(np.any(overlaid[30, 80] != 0))

    def test_camera_reader_diagnostics_are_published(self):
        runner = _runner([_audio_frame(1)], Mock(return_value=self._valid_result()))
        runner.camera = types.SimpleNamespace(
            read=lambda: _CameraPacket(),
            get_reader_diagnostics=lambda: {
                "state": "running",
                "exit_reason": None,
                "read_failures": 2,
                "max_read_duration_ms": 41.0,
            },
        )
        telemetry = runner.step()
        self.assertEqual(telemetry["camera_reader_state"], "running")
        self.assertEqual(telemetry["camera_reader_read_failures"], 2)
        self.assertEqual(telemetry["camera_reader_max_read_duration_ms"], 41.0)
        self.assertEqual(telemetry["camera_source_id"], "test")
        self.assertIn("camera_retrieval_duration_ms", telemetry)


class _ScriptedAudio:
    """Audio stub: each read() consumes one scripted outcome."""

    def __init__(self, script, start_raises=False):
        self.script = list(script)
        self.start_raises = start_raises
        self.events = []

    def read(self, timeout):
        self.events.append("read")
        outcome = self.script.pop(0) if self.script else None
        if outcome == "raise":
            raise RuntimeError("Audio callback failed: synthetic")
        if outcome == "frame":
            return _audio_frame(len(self.events))
        return None

    def stop(self):
        self.events.append("stop")

    def start(self):
        self.events.append("start")
        if self.start_raises:
            raise RuntimeError("PortAudio error: synthetic")


class AudioRecoveryTests(unittest.TestCase):
    """C-17: bounded recovery that never restarts a healthy stream."""

    def _runner(self, audio):
        runner = _runner([], Mock(return_value=_AcousticResult({
            "heatmap": None, "valid": False, "music_status": "noise_gated",
        })))
        runner.audio = audio
        self.now = [100.0]
        runner._clock = lambda: self.now[0]
        return runner

    def test_healthy_stream_is_never_restarted(self):
        audio = _ScriptedAudio(["frame", None, "frame", "frame", None])
        runner = self._runner(audio)
        for _ in range(5):
            telemetry = runner.step()
            self.now[0] += 1.0
        self.assertNotIn("stop", audio.events)
        self.assertNotIn("start", audio.events)
        self.assertEqual(telemetry["audio_recovery_state"], "healthy")
        self.assertFalse(runner.request_audio_recovery())  # manual request ignored when healthy
        runner.step()
        self.assertNotIn("start", audio.events)

    def test_failure_schedules_bounded_restart_then_recovers(self):
        audio = _ScriptedAudio(["raise", "frame"])
        runner = self._runner(audio)
        failed = runner.step()
        self.assertFalse(runner.audio_connected)
        self.assertEqual(failed["audio_recovery_state"], "pending")
        self.assertAlmostEqual(failed["audio_recovery_next_attempt_in_s"], 1.0)
        self.assertEqual(failed["localization_status"], "audio_read_error")

        self.now[0] += 0.5
        waiting = runner.step()  # not due yet: no restart
        self.assertNotIn("start", audio.events)
        self.assertEqual(waiting["audio_recovery_state"], "pending")

        self.now[0] += 0.6
        recovered = runner.step()  # due: stop + start, then the read returns a frame
        self.assertEqual(audio.events[-3:], ["stop", "start", "read"])
        self.assertTrue(runner.audio_connected)
        self.assertEqual(recovered["audio_recovery_state"], "healthy")
        self.assertEqual(recovered["audio_recovery_succeeded_count"], 1)
        self.assertEqual(recovered["audio_recovery_attempts"], 0)

    def test_restart_failures_are_bounded_until_manual_request(self):
        audio = _ScriptedAudio(["raise"], start_raises=True)
        runner = self._runner(audio)
        runner.step()
        for _ in range(10):
            self.now[0] += 10.0
            telemetry = runner.step()
        self.assertEqual(audio.events.count("start"), 3)
        self.assertEqual(telemetry["audio_recovery_state"], "failed")
        self.assertEqual(telemetry["audio_recovery_attempts"], 3)
        self.assertEqual(telemetry["audio_recovery_last_error_type"], "RuntimeError")

        audio.start_raises = False
        audio.script = ["frame"]
        self.assertTrue(runner.request_audio_recovery())
        telemetry = runner.step()
        self.assertEqual(audio.events.count("start"), 4)
        self.assertEqual(telemetry["audio_recovery_state"], "healthy")

    def test_simulation_and_missing_device_report_no_recovery(self):
        runner = self._runner(None)
        runner.audio = None
        runner.audio_connected = False
        telemetry = runner.step()
        self.assertEqual(telemetry["audio_recovery_state"], "no_device")
        self.assertFalse(runner.request_audio_recovery())


class StageIsolationTests(unittest.TestCase):
    """C-20: vision/overlay/recording failures keep the acoustic result."""

    @staticmethod
    def _valid_result():
        return _AcousticResult({
            "heatmap": np.ones((2, 2)), "azimuth_deg": 101.0,
            "elevation_deg": 3.0, "db_level": 50.0, "valid": True,
        })

    def _assert_acoustic_result_kept(self, telemetry, runner):
        self.assertEqual(telemetry["localization_status"], "valid")
        self.assertEqual(telemetry["azimuth_deg"], 101.0)
        self.assertEqual(telemetry["elevation_deg"], 3.0)
        self.assertTrue(telemetry["peak_direction_available"])
        self.assertIsNotNone(runner.latest_heatmap)

    def test_yolo_failure_keeps_acoustic_result(self):
        runner = _runner([_audio_frame(1)], Mock(return_value=self._valid_result()))
        runner.segmenter = types.SimpleNamespace(
            detect=Mock(side_effect=RuntimeError("synthetic YOLO failure"))
        )
        telemetry = runner.step()
        self._assert_acoustic_result_kept(telemetry, runner)
        self.assertEqual(telemetry["yolo_error_type"], "RuntimeError")
        self.assertEqual(telemetry["yolo_object"], "ERROR")
        self.assertIsNotNone(runner.latest_overlaid_frame)

    def test_overlay_failure_keeps_acoustic_result_and_raw_frame(self):
        runner = _runner([_audio_frame(1)], Mock(return_value=self._valid_result()))
        runner.visualizer = types.SimpleNamespace(
            angle_to_image=Mock(side_effect=ValueError("synthetic projection failure")),
            heatmap_to_image=Mock(),
        )
        telemetry = runner.step()
        self._assert_acoustic_result_kept(telemetry, runner)
        self.assertEqual(telemetry["overlay_error_type"], "ValueError")
        np.testing.assert_array_equal(runner.latest_overlaid_frame, runner.latest_camera_frame)

    def test_recording_failures_keep_the_step_result(self):
        runner = _runner([_audio_frame(1)], Mock(return_value=self._valid_result()))
        runner.diagnostic_recorder = types.SimpleNamespace(
            record_event=Mock(side_effect=OSError("disk full"))
        )
        runner.logger = types.SimpleNamespace(record_frame=Mock(side_effect=OSError("disk full")))
        telemetry = runner.step()
        self._assert_acoustic_result_kept(telemetry, runner)
        self.assertEqual(telemetry["session_record_error_type"], "OSError")

    def test_camera_read_error_is_reported_for_the_lifecycle_owner(self):
        runner = _runner([_audio_frame(1)], Mock(return_value=self._valid_result()))
        runner.camera = types.SimpleNamespace(
            read=Mock(side_effect=RuntimeError("Camera stopped returning decoded frames."))
        )
        telemetry = runner.step()
        self._assert_acoustic_result_kept(telemetry, runner)
        self.assertEqual(telemetry["camera_read_error_type"], "RuntimeError")
        self.assertFalse(runner.camera_connected)
        self.assertEqual(telemetry["camera_status"], "camera_unavailable")

    def test_hardware_connection_reports_without_private_addresses(self):
        url = "http://user:pw@secret.invalid:81/stream"
        failing = Mock(side_effect=RuntimeError(f"cannot open {url}"))
        working = Mock()
        device = types.SimpleNamespace(
            index=3, name="UMA16", max_input_channels=16, hostapi_name="test")
        for online, cameras, audio, expected in (
            (True, working, working, (True, True)),
            (True, failing, failing, (False, False)),
            (False, working, working, (False, True)),
        ):
            runner = object.__new__(DemoPipelineRunner)
            runner.stream_url, runner.audio_device = url, None
            info = types.SimpleNamespace(
                is_online=online, resolution=(320, 240), latency_ms=1.0, error_message="timeout")
            with self.subTest(expected=expected), patch.multiple(
                _runner_module, resolve_camera_stream=Mock(return_value=(url, info)),
                find_uma16_device=Mock(return_value=(device, "found")),
                CameraAcquisition=cameras, AudioAcquisition=audio,
            ), contextlib.redirect_stdout(io.StringIO()) as out:
                runner._connect_hardware()
                self.assertEqual((runner.camera_connected, runner.audio_connected), expected)
                self.assertNotIn("secret", out.getvalue())
                self.assertNotIn("pw", out.getvalue())


if __name__ == "__main__":
    unittest.main()
