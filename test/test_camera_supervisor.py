"""Mocked tests for the camera lifecycle supervisor (no streams, no hardware)."""

from __future__ import annotations

import sys
import threading
import time
import types
import unittest
from unittest.mock import patch

import numpy as np


_settings = types.ModuleType("config.settings")
for _name, _value in {
    "MOBILE_CAMERA_URL": "http://mobile.invalid/video",
    "STREAM_URL": "http://camera.invalid/stream",
    "FRAME_WIDTH": 320,
    "FRAME_HEIGHT": 240,
    "CAMERA_MODEL": "ESP32-CAM",
    "CAMERA_OPEN_TIMEOUT_MS": 3000,
    "CAMERA_READ_TIMEOUT_MS": 1000,
    "CAMERA_STOP_TIMEOUT_SEC": 1.5,
    "CAMERA_READ_FAILURE_TIMEOUT_SEC": 1.0,
    "CAMERA_FIRST_FRAME_TIMEOUT_SEC": 4.0,
    "CAMERA_RETRY_MAX_ATTEMPTS": 5,
    "CAMERA_RETRY_INITIAL_DELAY_SEC": 1.0,
    "CAMERA_RETRY_MAX_DELAY_SEC": 8.0,
}.items():
    setattr(_settings, _name, _value)

with patch.dict(sys.modules, {"config.settings": _settings}):
    from vision import camera as camera_module
    from vision.camera_supervisor import (
        CameraSource,
        CameraSupervisor,
        retry_delay_sec,
    )
    from vision.camera_switcher import CameraSourceSwitcher


MOBILE = CameraSource("mobile", "Mobile IP Webcam", "mobile-url")
ESP32 = CameraSource("esp32", "ESP32-CAM", "esp32-url")


class FakeCamera:
    """Behaves like CameraAcquisition for the switcher/supervisor."""

    instances: list = []
    lock = threading.Lock()

    def __init__(self, *, stream_url, source_id, source_generation=0,
                 generation_validator=None, frames=True, start_raises=False,
                 first_frame_gate=None):
        self.stream_url = stream_url
        self.source_id = source_id
        self.source_generation = source_generation
        self.generation_validator = generation_validator
        self.camera_model = source_id
        self.frames = frames
        self.start_raises = start_raises
        self.first_frame_gate = first_frame_gate
        self.accept_frames = False
        self.running = False
        self.stop_calls = 0
        self.stop_threads: list = []
        with FakeCamera.lock:
            FakeCamera.instances.append(self)

    @classmethod
    def active(cls):
        with cls.lock:
            return [camera for camera in cls.instances if camera.running]

    def start(self):
        if self.start_raises:
            raise RuntimeError("Unable to open fake stream.")
        self.running = True
        self.accept_frames = True

    def invalidate(self):
        self.accept_frames = False

    def read(self):
        if self.first_frame_gate is not None and not self.first_frame_gate.is_set():
            return None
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
        self.stop_threads.append(threading.current_thread().name)
        self.running = False
        self.accept_frames = False


def _wait_until(predicate, timeout=2.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.005)
    return False


class CameraSupervisorTests(unittest.TestCase):
    def setUp(self):
        FakeCamera.instances = []
        self.factory_kwargs = {}

    def _factory(self, **kwargs):
        options = dict(self.factory_kwargs)
        options.update(kwargs)
        return FakeCamera(**options)

    def _supervisor(self, *, attempts=3, initial=0.01, maximum=0.04, first_frame_timeout=0.2):
        switcher = CameraSourceSwitcher(self._factory, first_frame_timeout_sec=first_frame_timeout)
        supervisor = CameraSupervisor(
            switcher, max_attempts=attempts, initial_delay_sec=initial, max_delay_sec=maximum
        )
        self.addCleanup(supervisor.shutdown, 2.0)
        return supervisor

    def test_retry_delay_is_exponential_and_bounded(self):
        delays = [retry_delay_sec(n, 1.0, 8.0) for n in range(1, 7)]
        self.assertEqual(delays, [1.0, 2.0, 4.0, 8.0, 8.0, 8.0])

    def test_initial_camera_goes_online_after_first_frame_off_thread(self):
        supervisor = self._supervisor()
        initial = FakeCamera(stream_url="mobile-url", source_id="mobile")
        initial.start()
        supervisor.attach_initial(initial, MOBILE)
        self.assertEqual(supervisor.pipeline_camera(), (None, None))  # not committed yet
        supervisor.start()
        self.assertTrue(_wait_until(lambda: supervisor.status().state == "online"))
        camera, generation = supervisor.pipeline_camera()
        self.assertIs(camera, initial)
        self.assertEqual(generation, 0)

    def test_failed_initial_first_frame_retries_with_a_new_camera(self):
        supervisor = self._supervisor()
        initial = FakeCamera(stream_url="mobile-url", source_id="mobile", frames=False)
        initial.start()
        supervisor.attach_initial(initial, MOBILE)
        supervisor.start()
        self.assertTrue(_wait_until(lambda: supervisor.status().state == "online", 3.0))
        camera, generation = supervisor.pipeline_camera()
        self.assertIsNot(camera, initial)
        self.assertEqual(initial.stop_calls, 1)  # stopped before replacement
        self.assertGreater(generation, 0)
        self.assertEqual(supervisor.status().attempt, 0)  # reset after success

    def test_runtime_failure_is_stopped_and_retried_off_the_pipeline_thread(self):
        supervisor = self._supervisor()
        supervisor.start()
        supervisor.request_switch(MOBILE)
        self.assertTrue(_wait_until(lambda: supervisor.status().state == "online"))
        failed, generation = supervisor.pipeline_camera()

        self.assertTrue(supervisor.report_failure(failed, generation, "RuntimeError"))
        self.assertFalse(failed.accept_frames)            # invalidated immediately
        self.assertEqual(supervisor.pipeline_camera(), (None, None))

        self.assertTrue(_wait_until(lambda: supervisor.status().state == "online"))
        replacement, new_generation = supervisor.pipeline_camera()
        self.assertIsNot(replacement, failed)
        self.assertGreater(new_generation, generation)
        self.assertEqual(failed.stop_calls, 1)
        self.assertEqual(failed.stop_threads, ["CameraLifecycle"])
        self.assertLessEqual(len(FakeCamera.active()), 1)

    def test_retries_are_bounded_then_failed_until_manual_retry(self):
        self.factory_kwargs = {"start_raises": True}
        supervisor = self._supervisor(attempts=3)
        supervisor.schedule_initial_retry(ESP32, "initial_open_failed")
        supervisor.start()
        self.assertTrue(_wait_until(lambda: supervisor.status().state == "failed", 3.0))
        status = supervisor.status()
        self.assertEqual(status.attempt, 3)
        self.assertEqual(status.last_error_type, "RuntimeError")
        self.assertEqual(supervisor.connect_attempts_started, 3)
        time.sleep(0.15)
        self.assertEqual(supervisor.connect_attempts_started, 3)  # no further retries

        self.factory_kwargs = {}
        self.assertTrue(supervisor.request_retry())
        self.assertTrue(_wait_until(lambda: supervisor.status().state == "online"))
        self.assertEqual(supervisor.status().source_id, "esp32")
        self.assertEqual(supervisor.status().attempt, 0)

    def test_status_reports_real_retry_schedule(self):
        self.factory_kwargs = {"start_raises": True}
        supervisor = self._supervisor(attempts=2, initial=5.0, maximum=5.0)
        supervisor.schedule_initial_retry(MOBILE, "initial_open_failed")
        status = supervisor.status()
        self.assertEqual(status.state, "retrying")
        self.assertEqual((status.attempt, status.max_attempts), (1, 2))
        self.assertGreater(status.retry_in_s, 4.0)
        self.assertEqual(supervisor.connect_attempts_started, 0)
        telemetry = status.as_telemetry()
        self.assertEqual(telemetry["camera_lifecycle_state"], "retrying")
        self.assertNotIn("mobile-url", repr(telemetry))

    def test_switch_request_cancels_pending_retry_and_in_flight_connect(self):
        gate = threading.Event()
        self.factory_kwargs = {"first_frame_gate": gate}
        supervisor = self._supervisor(first_frame_timeout=2.0)
        supervisor.start()
        supervisor.request_switch(MOBILE)
        self.assertTrue(_wait_until(lambda: len(FakeCamera.instances) == 1))
        blocked = FakeCamera.instances[0]

        self.factory_kwargs = {}
        supervisor.request_switch(ESP32)   # cancels the blocked first-frame wait
        self.assertTrue(_wait_until(lambda: supervisor.status().state == "online"))
        camera, _generation = supervisor.pipeline_camera()
        self.assertEqual(camera.source_id, "esp32")
        self.assertEqual(blocked.stop_calls, 1)
        self.assertLessEqual(len(FakeCamera.active()), 1)

    def test_stale_failure_reports_are_ignored(self):
        supervisor = self._supervisor()
        supervisor.start()
        supervisor.request_switch(MOBILE)
        self.assertTrue(_wait_until(lambda: supervisor.status().state == "online"))
        camera, generation = supervisor.pipeline_camera()
        self.assertFalse(supervisor.report_failure(camera, generation + 99, "RuntimeError"))
        self.assertFalse(supervisor.report_failure(object(), generation, "RuntimeError"))
        self.assertEqual(supervisor.status().state, "online")

    def test_pipeline_queries_never_block_while_a_connect_is_in_progress(self):
        gate = threading.Event()
        self.factory_kwargs = {"first_frame_gate": gate}
        supervisor = self._supervisor(first_frame_timeout=2.0)
        supervisor.start()
        supervisor.request_switch(MOBILE)
        self.assertTrue(_wait_until(lambda: len(FakeCamera.instances) == 1))
        worst = 0.0
        for _ in range(200):
            started = time.perf_counter()
            self.assertEqual(supervisor.pipeline_camera(), (None, None))
            supervisor.status()
            worst = max(worst, time.perf_counter() - started)
        self.assertLess(worst, 0.05)
        self.assertEqual(supervisor.status().state, "connecting")
        gate.set()
        self.assertTrue(_wait_until(lambda: supervisor.status().state == "online"))

    def test_shutdown_interrupts_backoff_and_stops_every_camera(self):
        self.factory_kwargs = {}
        supervisor = self._supervisor(initial=30.0, maximum=30.0)
        supervisor.start()
        supervisor.request_switch(MOBILE)
        self.assertTrue(_wait_until(lambda: supervisor.status().state == "online"))
        camera, generation = supervisor.pipeline_camera()
        supervisor.report_failure(camera, generation, "RuntimeError")  # 30 s backoff
        started = time.monotonic()
        failures = supervisor.shutdown(timeout=2.0)
        self.assertLess(time.monotonic() - started, 1.0)
        self.assertEqual(failures, [])
        self.assertEqual(supervisor.status().state, "stopped")
        self.assertEqual(FakeCamera.active(), [])
        self.assertFalse(supervisor.request_switch(ESP32))


class CameraReadNonBlockingTests(unittest.TestCase):
    """C-18: CameraAcquisition.read() never joins or releases on failure."""

    class _Capture:
        def __init__(self, frames):
            self.frames = list(frames)
            self.release_called = False

        def isOpened(self):
            return True

        def set(self, *_args):
            return True

        def read(self):
            if self.frames:
                return True, self.frames.pop(0)
            return False, None

        def release(self):
            self.release_called = True

    def test_reader_error_invalidates_without_stopping(self):
        capture = self._Capture([np.zeros((2, 2, 3), dtype=np.uint8)])
        with patch.object(camera_module.cv2, "VideoCapture", return_value=capture), patch.object(
            camera_module, "CAMERA_READ_FAILURE_TIMEOUT_SEC", 0.05
        ):
            camera = camera_module.CameraAcquisition(stream_url=_settings.MOBILE_CAMERA_URL)
            camera.start()
            camera._reader_thread.join(1.0)
            with patch.object(camera, "stop", side_effect=AssertionError("read() must not stop")):
                with self.assertRaises(RuntimeError):
                    camera.read()
                with self.assertRaises(RuntimeError):
                    camera.read()  # keeps reporting until the owner stops it
            self.assertFalse(capture.release_called)
            camera.stop()
            self.assertTrue(capture.release_called)

    def test_stale_frame_invalidates_without_stopping(self):
        capture = self._Capture([])
        with patch.object(camera_module.cv2, "VideoCapture", return_value=capture), patch.object(
            camera_module, "CAMERA_READ_FAILURE_TIMEOUT_SEC", 60.0
        ):
            camera = camera_module.CameraAcquisition(stream_url=_settings.MOBILE_CAMERA_URL)
            camera.start()
            stale = camera_module.CameraFrame(
                np.zeros((2, 2, 3), dtype=np.uint8),
                time.perf_counter() - 10.0,
                1,
                source_id="mobile",
            )
            with camera._frame_lock:
                camera._latest_frame = stale
            with patch.object(camera, "stop", side_effect=AssertionError("read() must not stop")):
                with self.assertRaisesRegex(RuntimeError, "fresh frames"):
                    camera.read()
                with self.assertRaises(RuntimeError):
                    camera.read()
            self.assertEqual(camera.get_reader_diagnostics()["stale_frames_detected"], 1)
            self.assertFalse(capture.release_called)
            camera.stop()
            self.assertTrue(capture.release_called)


if __name__ == "__main__":
    unittest.main()
