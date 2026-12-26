"""
Shared fakes for the Phase 4 pipeline tests (not a test module).

Loads the pipeline modules with a stub ``demo.core`` package, so neither the
live runner module, sounddevice nor the real settings are imported. The runner
under test is the real DemoPipelineRunner code with stubbed devices.
"""

from __future__ import annotations

import importlib
import json  # noqa: F401 - loaded before patch.dict, which would otherwise unload it
import sys
import threading
import time
import types
from pathlib import Path
from unittest.mock import patch

import numpy as np

from .test_runner_result_freshness import _AcousticResult, _audio_frame, _runner

_ROOT = Path(__file__).resolve().parents[1]
_core_package = types.ModuleType("demo.core")
_core_package.__path__ = [str(_ROOT / "demo" / "core")]
with patch.dict(sys.modules, {"demo.core": _core_package}):
    latest_value = importlib.import_module("demo.core.latest_value")
    pipeline_types = importlib.import_module("demo.core.pipeline_types")
    composer = importlib.import_module("demo.core.composer")
    pipeline = importlib.import_module("demo.core.pipeline")
    render_pacer = importlib.import_module("demo.core.render_pacer")
    trace_reader = importlib.import_module("demo.core.trace_reader")
    diagnostic_recorder = importlib.import_module("demo.core.diagnostic_recorder")

# Upper bound for event waits: reached only when a test fails.
WAIT = 5.0


def wait_until(predicate, timeout=WAIT):
    """Poll a condition that has no event of its own."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.002)
    return bool(predicate())


def detection(name="person", confidence=0.9, box=(1.0, 1.0, 4.0, 4.0)):
    return types.SimpleNamespace(
        class_name=name, confidence=confidence, bbox=box, bbox_centroid=(2.5, 2.5),
    )


class FakeAudio:
    """Delivers pushed frames; otherwise read() times out like the real one."""

    def __init__(self):
        self._condition = threading.Condition()
        self._frames = []
        self._error = None
        self.read_started = threading.Event()
        self.timeouts = 0
        self.start_calls = 0
        self.stop_calls = 0
        self.stop_threads = []

    def push(self, frame_id):
        with self._condition:
            self._frames.append(_audio_frame(frame_id))
            self._condition.notify_all()

    def fail(self, error):
        with self._condition:
            self._error = error
            self._condition.notify_all()

    def read(self, timeout):
        self.read_started.set()
        with self._condition:
            self._condition.wait_for(lambda: self._frames or self._error, timeout)
            if self._error is not None:
                error, self._error = self._error, None
                raise error
            if self._frames:
                frame = self._frames.pop(0)
                frame.timestamp = time.perf_counter()
                return frame
            self.timeouts += 1
            return None

    def start(self):
        self.start_calls += 1

    def stop(self):
        self.stop_calls += 1
        self.stop_threads.append(threading.current_thread().name)


class FakeCamera:
    def __init__(self, source_id="test", generation=1):
        self.source_id = source_id
        self.generation = generation
        self.packet = None
        self.error = None

    def show(self, frame_id, value=None, timestamp=None):
        frame = np.full((24, 32, 3), frame_id if value is None else value, dtype=np.uint8)
        self.packet = types.SimpleNamespace(
            frame=frame, frame_id=frame_id,
            timestamp=time.perf_counter() if timestamp is None else timestamp,
            source_id=self.source_id, source_generation=self.generation,
        )

    def read(self):
        if self.error is not None:
            raise self.error
        return self.packet

    def get_reader_diagnostics(self):
        return {"state": "running", "frames_published": 1}


class FakeSupervisor:
    """Same query/report surface as vision.camera_supervisor.CameraSupervisor."""

    def __init__(self, camera=None):
        self._lock = threading.Lock()
        self._committed = (camera, camera.generation) if camera is not None else None
        self.failures = []
        self.start_calls = 0
        self.shutdown_calls = 0
        self.shutdown_block = None

    def commit(self, camera):
        with self._lock:
            self._committed = (camera, camera.generation) if camera is not None else None

    def pipeline_camera(self):
        with self._lock:
            return self._committed if self._committed is not None else (None, None)

    def is_current(self, camera, generation):
        with self._lock:
            return self._committed is not None and self._committed == (camera, generation)

    def report_failure(self, camera, generation, error_type):
        with self._lock:
            if self._committed != (camera, generation):
                return False
            self._committed = None
            self.failures.append(error_type)
            return True

    def status(self):
        with self._lock:
            state = "online" if self._committed is not None else "retrying"
        return types.SimpleNamespace(as_telemetry=lambda: {"camera_lifecycle_state": state})

    def start(self):
        self.start_calls += 1

    def request_stop(self):
        self.commit(None)

    def shutdown(self):
        self.shutdown_calls += 1
        if self.shutdown_block is not None:
            self.shutdown_block.wait()
        return []


class FakeSegmenter:
    """Records every inference; optionally blocks inside detect()."""

    def __init__(self, result=None, block=False):
        self.result = [detection()] if result is None else result
        self.calls = []
        self.entered = threading.Event()
        self.release = threading.Event()
        if not block:
            self.release.set()

    def detect(self, frame, with_masks=True):
        self.calls.append((int(frame[0, 0, 0]), with_masks))
        self.entered.set()
        self.release.wait()
        if isinstance(self.result, Exception):
            raise self.result
        return list(self.result)


class Recorder:
    def __init__(self):
        self._lock = threading.Lock()
        self.rows = []

    def record_event(self, event, fields):
        with self._lock:
            self.rows.append((event, dict(fields)))
        return True

    def of(self, event):
        with self._lock:
            return [fields for name, fields in self.rows if name == event]


def valid_metadata(frame, **overrides):
    metadata = {
        "heatmap": np.ones((2, 2)), "azimuth_deg": float(frame.frame_id),
        "elevation_deg": 3.0, "db_level": 50.0, "valid": True, "music_status": "valid",
    }
    metadata.update(overrides)
    return metadata


def make_runner(localize=None, audio=None, segmenter=None):
    """Real runner code; azimuth equals the audio frame ID for identification."""
    runner = _runner([], localize or (lambda frame: _AcousticResult(valid_metadata(frame))))
    runner.audio = audio or FakeAudio()
    runner.segmenter = segmenter or FakeSegmenter()
    runner.camera = None
    runner.camera_connected = False
    runner.gt_click = None
    runner.latest_telemetry = runner._init_empty_telemetry()
    return runner


def make_limits(**overrides):
    values = dict(
        sync_tolerance_ms=100.0, acoustic_max_age_ms=256.0, vision_max_age_sec=2.0,
        display_max_fps=200.0, display_min_fps=5.0, simulated_hop_sec=0.01,
    )
    values.update(overrides)
    return pipeline.PipelineLimits(**values)


def make_controller(runner=None, supervisor=None, recorder=None, **limits):
    return pipeline.PipelineController(
        runner or make_runner(),
        limits=make_limits(**limits),
        supervisor=supervisor if supervisor is not None else FakeSupervisor(),
        recorder=recorder,
    )


AcousticResult = _AcousticResult
