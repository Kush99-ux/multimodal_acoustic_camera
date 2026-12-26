"""Mocked camera lifecycle tests; never opens a real stream or app services."""

from __future__ import annotations

import sys
import threading
import time
import types
import unittest
from unittest.mock import Mock, patch

import numpy as np


# Avoid importing the ignored local configuration module in this test process.
_settings = types.ModuleType("config.settings")
_settings.MOBILE_CAMERA_URL = "http://mobile.invalid/video"
_settings.STREAM_URL = "http://camera.invalid/stream"
_settings.FRAME_WIDTH = 320
_settings.FRAME_HEIGHT = 240
_settings.CAMERA_MODEL = "ESP32-CAM"
_settings.CAMERA_OPEN_TIMEOUT_MS = 3000
_settings.CAMERA_READ_TIMEOUT_MS = 1000
_settings.CAMERA_STOP_TIMEOUT_SEC = 1.5
_settings.CAMERA_READ_FAILURE_TIMEOUT_SEC = 1.0
_settings.CAMERA_FIRST_FRAME_TIMEOUT_SEC = 4.0
with patch.dict(sys.modules, {"config.settings": _settings}):
    from vision import camera as camera_module
    from vision.camera_switcher import CameraSourceSwitcher, CameraSwitchError


class FakeCapture:
    def __init__(self, frames=None, block_read=False):
        self.frames = list(frames or [])
        self.block_read = block_read
        self.read_entered = threading.Event()
        self.release_read = threading.Event()
        self.release_called = False
        self.opened = True
        self.params = None

    def isOpened(self):
        return self.opened

    def set(self, _prop, _value):
        return True

    def read(self):
        self.read_entered.set()
        if self.block_read:
            self.release_read.wait()
        if self.frames:
            return True, self.frames.pop(0)
        return False, None

    def release(self):
        self.release_called = True


class FakeCamera:
    active_workers = 0
    max_active_workers = 0
    events = []

    def __init__(self, *, stream_url, source_id, source_generation, generation_validator=None, frames=True, stop_raises=False):
        self.stream_url = stream_url
        self.source_id = source_id
        self.source_generation = source_generation
        self.generation_validator = generation_validator
        self.camera_model = source_id
        self.frames = frames
        self.stop_raises = stop_raises
        self.accept_frames = False
        self.running = False
        self.stop_calls = 0

    def start(self):
        self.running = True
        self.accept_frames = True
        type(self).active_workers += 1
        type(self).max_active_workers = max(type(self).max_active_workers, type(self).active_workers)
        type(self).events.append(("start", self.source_id))

    def invalidate(self):
        self.accept_frames = False

    def read(self):
        if (
            self.frames
            and self.accept_frames
            and (self.generation_validator is None or self.generation_validator(self.source_generation))
        ):
            return camera_module.CameraFrame(
                np.zeros((2, 2, 3), dtype=np.uint8),
                time.perf_counter(),
                1,
                source_id=self.source_id,
                source_generation=self.source_generation,
            )
        return None

    def stop(self):
        self.stop_calls += 1
        type(self).events.append(("stop", self.source_id))
        if self.stop_raises:
            raise TimeoutError("fake reader still active")
        if self.running:
            type(self).active_workers -= 1
        self.running = False
        self.accept_frames = False


class CameraLifecycleTests(unittest.TestCase):
    def setUp(self):
        FakeCamera.active_workers = 0
        FakeCamera.max_active_workers = 0
        FakeCamera.events = []

    def _wait_for_packet(self, camera):
        deadline = time.monotonic() + 0.5
        while time.monotonic() < deadline:
            packet = camera.read()
            if packet is not None:
                return packet
            time.sleep(0.005)
        self.fail("camera did not publish a mock frame")

    def test_open_uses_explicit_timeouts_and_frame_identity(self):
        capture = FakeCapture(frames=[np.zeros((2, 2, 3), dtype=np.uint8)])
        with patch.object(camera_module.cv2, "VideoCapture", return_value=capture) as factory:
            camera = camera_module.CameraAcquisition(
                stream_url=_settings.MOBILE_CAMERA_URL,
                source_generation=7,
            )
            camera.start()
            packet = self._wait_for_packet(camera)
            self.assertEqual(packet.source_id, "mobile")
            self.assertEqual(packet.source_generation, 7)
            args = factory.call_args.args
            self.assertEqual(args[1], camera_module.cv2.CAP_FFMPEG)
            self.assertEqual(args[2][1], camera_module.CAMERA_OPEN_TIMEOUT_MS)
            self.assertEqual(args[2][3], camera_module.CAMERA_READ_TIMEOUT_MS)
            camera.stop()
            self.assertTrue(capture.release_called)

    def test_failed_open_releases_capture_without_logging_url(self):
        capture = FakeCapture()
        capture.opened = False
        with patch.object(camera_module.cv2, "VideoCapture", return_value=capture), patch(
            "builtins.print"
        ) as printer:
            camera = camera_module.CameraAcquisition(
                stream_url=_settings.MOBILE_CAMERA_URL,
            )
            with self.assertRaisesRegex(RuntimeError, "Unable to open Mobile IP Webcam"):
                camera.start()
        self.assertTrue(capture.release_called)
        self.assertNotIn(_settings.MOBILE_CAMERA_URL, repr(printer.call_args_list))

    def test_invalidated_delayed_read_cannot_publish(self):
        capture = FakeCapture(block_read=True)
        with patch.object(camera_module.cv2, "VideoCapture", return_value=capture):
            camera = camera_module.CameraAcquisition(source_generation=3)
            camera.start()
            self.assertTrue(capture.read_entered.wait(0.5))
            camera.invalidate()
            capture.frames.append(np.ones((2, 2, 3), dtype=np.uint8))
            capture.release_read.set()
            camera._reader_thread.join(0.5)
            self.assertFalse(camera._reader_thread.is_alive())
            self.assertIsNone(camera.read())
            camera.stop()
            self.assertTrue(capture.release_called)

    def test_stop_timeout_does_not_release_capture_under_active_read(self):
        capture = FakeCapture(block_read=True)
        with patch.object(camera_module.cv2, "VideoCapture", return_value=capture), patch.object(
            camera_module, "CAMERA_STOP_TIMEOUT_SEC", 0.02
        ):
            camera = camera_module.CameraAcquisition()
            camera.start()
            self.assertTrue(capture.read_entered.wait(0.5))
            with self.assertRaises(TimeoutError):
                camera.stop()
            self.assertFalse(capture.release_called)
            self.assertTrue(camera._reader_thread.is_alive())
            capture.release_read.set()
            camera._reader_thread.join(0.5)
            camera.stop()
            self.assertTrue(capture.release_called)

    def test_switch_stops_previous_before_start_and_uses_new_generation(self):
        initial = FakeCamera(
            stream_url="old", source_id="esp32", source_generation=0
        )
        initial.start()
        switcher = CameraSourceSwitcher(FakeCamera)
        switcher.attach_initial(initial, "esp32", "old")
        generation = switcher.begin_transition()
        replacement = switcher.switch("mobile", "new", generation, threading.Event())
        self.assertEqual(replacement.source_generation, generation)
        self.assertIs(switcher.active_camera, replacement)
        self.assertEqual(FakeCamera.max_active_workers, 1)
        self.assertLess(FakeCamera.events.index(("stop", "esp32")), FakeCamera.events.index(("start", "mobile")))
        switcher.shutdown()
        self.assertEqual(FakeCamera.active_workers, 0)

    def test_repeated_switches_keep_only_one_active_capture(self):
        initial = FakeCamera(
            stream_url="old", source_id="esp32", source_generation=0
        )
        initial.start()
        switcher = CameraSourceSwitcher(FakeCamera)
        switcher.attach_initial(initial, "esp32", "old")
        mobile_generation = switcher.begin_transition()
        mobile = switcher.switch("mobile", "new", mobile_generation, threading.Event())
        esp_generation = switcher.begin_transition()
        esp = switcher.switch("esp32", "old", esp_generation, threading.Event())
        self.assertEqual(esp.source_generation, esp_generation)
        self.assertIs(switcher.active_camera, esp)
        self.assertEqual(FakeCamera.max_active_workers, 1)
        self.assertEqual(FakeCamera.active_workers, 1)
        switcher.shutdown()
        self.assertEqual(FakeCamera.active_workers, 0)

    def test_failed_first_frame_keeps_source_unpublished_and_cleans_candidate(self):
        created = []

        def factory(**kwargs):
            camera = FakeCamera(**kwargs, frames=False)
            created.append(camera)
            return camera

        switcher = CameraSourceSwitcher(factory, first_frame_timeout_sec=0.04)
        generation = switcher.begin_transition()
        with self.assertRaises(TimeoutError):
            switcher.switch("mobile", "new", generation, threading.Event())
        self.assertIsNone(switcher.active_camera)
        self.assertFalse(created[0].running)
        self.assertEqual(FakeCamera.active_workers, 0)

    def test_stale_generation_is_rejected_before_candidate_creation(self):
        factory = Mock(side_effect=FakeCamera)
        switcher = CameraSourceSwitcher(factory)
        stale = switcher.begin_transition()
        switcher.begin_transition()
        with self.assertRaises(CameraSwitchError):
            switcher.switch("mobile", "new", stale, threading.Event())
        factory.assert_not_called()

    def test_shutdown_cancels_inflight_first_frame_wait(self):
        created = []

        def factory(**kwargs):
            camera = FakeCamera(**kwargs, frames=False)
            created.append(camera)
            return camera

        switcher = CameraSourceSwitcher(factory, first_frame_timeout_sec=1.0)
        generation = switcher.begin_transition()
        stop_event = threading.Event()
        failures = []

        def run_switch():
            try:
                switcher.switch("mobile", "new", generation, stop_event)
            except Exception as exc:
                failures.append(exc)

        worker = threading.Thread(target=run_switch)
        worker.start()
        deadline = time.monotonic() + 0.5
        while not created and time.monotonic() < deadline:
            time.sleep(0.005)
        stop_event.set()
        switcher.invalidate_all()
        worker.join(0.5)
        self.assertFalse(worker.is_alive())
        self.assertTrue(failures)
        self.assertIsNone(switcher.active_camera)
        self.assertEqual(FakeCamera.active_workers, 0)

    def test_unterminated_previous_worker_blocks_replacement(self):
        initial = FakeCamera(
            stream_url="old", source_id="esp32", source_generation=0,
            stop_raises=True,
        )
        initial.start()
        factory = Mock(side_effect=FakeCamera)
        switcher = CameraSourceSwitcher(factory)
        switcher.attach_initial(initial, "esp32", "old")
        generation = switcher.begin_transition()
        with self.assertRaises(CameraSwitchError):
            switcher.switch("mobile", "new", generation, threading.Event())
        factory.assert_not_called()
        self.assertIsNone(switcher.active_camera)
        self.assertEqual(len(switcher._retired), 1)

    # ---- Phase 0 (C-16): low-level reader diagnostics --------------------

    def test_reader_diagnostics_record_unexpected_failure_exit(self):
        frames = [np.zeros((2, 2, 3), dtype=np.uint8) for _ in range(2)]
        capture = FakeCapture(frames=frames)
        with patch.object(camera_module.cv2, "VideoCapture", return_value=capture), patch.object(
            camera_module, "CAMERA_READ_FAILURE_TIMEOUT_SEC", 0.05
        ):
            camera = camera_module.CameraAcquisition(stream_url=_settings.MOBILE_CAMERA_URL)
            self.assertEqual(camera.get_reader_diagnostics()["state"], "not_started")
            camera.start()
            camera._reader_thread.join(1.0)
            self.assertFalse(camera._reader_thread.is_alive())
            diagnostics = camera.get_reader_diagnostics()
            self.assertEqual(diagnostics["state"], "exited")
            self.assertEqual(diagnostics["exit_reason"], "read_failure_timeout")
            self.assertTrue(diagnostics["exit_unexpected"])
            self.assertEqual(diagnostics["frames_published"], 2)
            self.assertGreaterEqual(diagnostics["read_failures"], 1)
            self.assertIsNotNone(diagnostics["last_decode_interval_ms"])
            self.assertIsNotNone(diagnostics["max_read_duration_ms"])
            self.assertNotIn(_settings.MOBILE_CAMERA_URL, repr(diagnostics))
            # Existing behaviour is unchanged: the consumer still sees the error.
            with self.assertRaises(RuntimeError):
                camera.read()
            camera.stop()

    def test_reader_diagnostics_mark_invalidation_as_requested_stop(self):
        capture = FakeCapture(block_read=True)
        with patch.object(camera_module.cv2, "VideoCapture", return_value=capture):
            camera = camera_module.CameraAcquisition(source_generation=4)
            camera.start()
            self.assertTrue(capture.read_entered.wait(0.5))
            camera.invalidate()
            capture.frames.append(np.ones((2, 2, 3), dtype=np.uint8))
            capture.release_read.set()
            camera._reader_thread.join(0.5)
            diagnostics = camera.get_reader_diagnostics()
            self.assertEqual(diagnostics["exit_reason"], "stop_requested")
            self.assertFalse(diagnostics["exit_unexpected"])
            self.assertEqual(diagnostics["frames_published"], 0)
            self.assertEqual(diagnostics["frames_rejected"], 1)
            camera.stop()
            self.assertTrue(capture.release_called)


if __name__ == "__main__":
    unittest.main()
