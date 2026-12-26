"""
vision.camera_supervisor
========================

Camera lifecycle supervisor: the single owner of camera start, stop, retry
and source switching, running on its own thread.

Design
------
* Every blocking lifecycle operation (FFmpeg open, first-frame wait, reader
  join, capture release) runs on the ``CameraLifecycle`` thread through the
  existing ``CameraSourceSwitcher``. Its generation checks, stop-before-start
  ordering and retired-worker handling are reused unchanged.
* The pipeline worker only calls non-blocking methods:
  ``pipeline_camera()`` (lock-protected lookup of the committed camera) and
  ``report_failure()`` (schedules a retry). Audio/MUSIC therefore keep
  running while a camera connects, retries or switches.
* GUI requests (``request_switch`` / ``request_retry``) start a new switcher
  generation immediately, which cancels any in-flight connect or pending
  retry and invalidates the current camera, then wake the lifecycle thread.
* Automatic retry is bounded: retry n waits
  ``min(initial_delay * 2**(n-1), max_delay)`` seconds; after
  ``max_attempts`` failed retries the state is ``failed`` until a new
  request arrives.

States
------
idle        no source selected (for example simulation mode)
connecting  opening a source / waiting for its first frame
online      a camera is committed and available to the pipeline
retrying    waiting for the next automatic retry
failed      automatic retries exhausted
stopped     supervisor shut down
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Callable, Optional, Tuple

from config.settings import (
    CAMERA_RETRY_INITIAL_DELAY_SEC,
    CAMERA_RETRY_MAX_ATTEMPTS,
    CAMERA_RETRY_MAX_DELAY_SEC,
)
from vision.camera import CameraAcquisition
from vision.camera_switcher import CameraSourceSwitcher


def retry_delay_sec(attempt: int, initial_delay_sec: float, max_delay_sec: float) -> float:
    """Delay before retry number ``attempt`` (1-based), exponentially bounded."""
    attempt = max(1, int(attempt))
    return float(min(initial_delay_sec * (2.0 ** (attempt - 1)), max_delay_sec))


@dataclass(frozen=True)
class CameraSource:
    source_id: str
    name: str
    url: str


@dataclass(frozen=True)
class CameraLifecycleStatus:
    state: str
    source_id: Optional[str]
    source_name: Optional[str]
    generation: int
    attempt: int
    max_attempts: int
    retry_in_s: Optional[float]
    last_error_type: Optional[str]

    def as_telemetry(self) -> dict:
        """Flat telemetry fields (labels only, never URLs)."""
        return {
            "camera_lifecycle_state": self.state,
            "camera_lifecycle_source_id": self.source_id,
            "camera_lifecycle_source_name": self.source_name,
            "camera_lifecycle_generation": self.generation,
            "camera_retry_attempt": self.attempt,
            "camera_retry_max_attempts": self.max_attempts,
            "camera_retry_in_s": self.retry_in_s,
            "camera_lifecycle_error_type": self.last_error_type,
        }


class CameraSupervisor:
    """Run camera lifecycle operations off the pipeline thread."""

    def __init__(
        self,
        switcher: Optional[CameraSourceSwitcher] = None,
        *,
        max_attempts: int = CAMERA_RETRY_MAX_ATTEMPTS,
        initial_delay_sec: float = CAMERA_RETRY_INITIAL_DELAY_SEC,
        max_delay_sec: float = CAMERA_RETRY_MAX_DELAY_SEC,
        clock: Callable[[], float] = time.monotonic,
        notify: Optional[Callable[[str], None]] = None,
    ) -> None:
        if max_attempts < 0:
            raise ValueError("max_attempts cannot be negative.")
        if initial_delay_sec < 0.0 or max_delay_sec < initial_delay_sec:
            raise ValueError("Retry delays must satisfy 0 <= initial <= max.")
        self.switcher = switcher if switcher is not None else CameraSourceSwitcher()
        self.max_attempts = int(max_attempts)
        self.initial_delay_sec = float(initial_delay_sec)
        self.max_delay_sec = float(max_delay_sec)
        self._clock = clock
        self._notify = notify

        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self._selected: Optional[CameraSource] = None
        # Pending work: ("connect", generation) | ("first_frame", generation)
        # | ("retry", None). Only the newest request is kept.
        self._pending: Optional[Tuple[str, Optional[int]]] = None
        self._state = "idle"
        self._attempt = 0
        self._next_retry_at: Optional[float] = None
        self._last_error_type: Optional[str] = None
        self._committed: Optional[Tuple[CameraAcquisition, int]] = None
        self.connect_attempts_started = 0  # diagnostics / tests

    # ------------------------------------------------------------------
    # Thread control
    # ------------------------------------------------------------------

    def start(self) -> None:
        with self._lock:
            if self._thread is not None:
                return
            self._thread = threading.Thread(
                target=self._run, name="CameraLifecycle", daemon=True
            )
            self._thread.start()

    def request_stop(self) -> None:
        """Non-blocking: cancel all camera work and stop accepting frames."""
        self._stop.set()
        self.switcher.invalidate_all()
        with self._lock:
            self._pending = None
            self._next_retry_at = None
            self._committed = None
        self._wake.set()

    def shutdown(self, timeout: float = 5.0) -> list[str]:
        """Stop the lifecycle thread, then stop every tracked camera."""
        self.request_stop()
        thread = self._thread
        failures: list[str] = []
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=timeout)
            if thread.is_alive():
                failures.append("camera lifecycle thread still running")
        failures.extend(self.switcher.shutdown())
        with self._lock:
            self._state = "stopped"
        return failures

    # ------------------------------------------------------------------
    # Requests (non-blocking)
    # ------------------------------------------------------------------

    def attach_initial(self, camera: CameraAcquisition, source: CameraSource) -> None:
        """Adopt the camera started by the runner; its first frame is awaited off-thread."""
        self.switcher.attach_initial(camera, source.source_id, source.url)
        with self._lock:
            self._selected = source
            self._state = "connecting"
            self._attempt = 0
            self._next_retry_at = None
            self._last_error_type = None
            self._committed = None
            self._pending = ("first_frame", self.switcher.generation)
        self._wake.set()

    def schedule_initial_retry(self, source: CameraSource, error_type: str) -> None:
        """Select a source that could not be opened at startup and retry it."""
        with self._lock:
            self._selected = source
            self._attempt = 0
            self._committed = None
            self._schedule_retry_locked(error_type)
        self._wake.set()

    def request_switch(self, source: CameraSource) -> bool:
        """Select ``source`` and connect to it; cancels in-flight work."""
        if self._stop.is_set():
            return False
        with self._lock:
            generation = self.switcher.begin_transition()
            self._selected = source
            self._state = "connecting"
            self._attempt = 0
            self._next_retry_at = None
            self._last_error_type = None
            self._committed = None
            self._pending = ("connect", generation)
        self._wake.set()
        return True

    def request_retry(self) -> bool:
        """Retry the currently selected source now, resetting the attempt count."""
        with self._lock:
            source = self._selected
        if source is None:
            return False
        return self.request_switch(source)

    def report_failure(
        self,
        camera: CameraAcquisition,
        generation: Optional[int],
        error_type: str,
    ) -> bool:
        """
        Called by the pipeline when the committed camera failed. Stale reports
        (another camera or generation) are ignored. Never blocks.
        """
        with self._lock:
            committed = self._committed
            if committed is None or committed[0] is not camera or committed[1] != generation:
                return False
            self._committed = None
            try:
                camera.invalidate()
            except Exception:
                pass
            self._schedule_retry_locked(error_type)
        self._wake.set()
        return True

    # ------------------------------------------------------------------
    # Queries (non-blocking)
    # ------------------------------------------------------------------

    def pipeline_camera(self) -> Tuple[Optional[CameraAcquisition], Optional[int]]:
        """Return the committed (camera, generation) or (None, None)."""
        with self._lock:
            if self._state != "online" or self._committed is None:
                return None, None
            return self._committed

    def is_current(self, camera: Optional[CameraAcquisition], generation: Optional[int]) -> bool:
        """True while ``camera``/``generation`` is still the committed pair."""
        with self._lock:
            committed = self._committed
        return (
            committed is not None
            and camera is committed[0]
            and generation == committed[1]
            and self.switcher.is_current(int(generation))
        )

    @property
    def selected_source(self) -> Optional[CameraSource]:
        with self._lock:
            return self._selected

    def status(self) -> CameraLifecycleStatus:
        with self._lock:
            retry_in = None
            if self._state == "retrying" and self._next_retry_at is not None:
                retry_in = max(0.0, self._next_retry_at - self._clock())
            selected = self._selected
            return CameraLifecycleStatus(
                state=self._state,
                source_id=selected.source_id if selected else None,
                source_name=selected.name if selected else None,
                generation=self.switcher.generation,
                attempt=self._attempt,
                max_attempts=self.max_attempts,
                retry_in_s=retry_in,
                last_error_type=self._last_error_type,
            )

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _schedule_retry_locked(self, error_type: Optional[str]) -> None:
        self._last_error_type = error_type
        if self._stop.is_set():
            return
        if self._attempt >= self.max_attempts:
            self._state = "failed"
            self._pending = None
            self._next_retry_at = None
            return
        self._attempt += 1
        self._state = "retrying"
        self._next_retry_at = self._clock() + retry_delay_sec(
            self._attempt, self.initial_delay_sec, self.max_delay_sec
        )
        self._pending = ("retry", None)

    def _say(self, text: str) -> None:
        if self._notify is not None:
            try:
                self._notify(text)
            except Exception:
                pass

    def _run(self) -> None:
        while not self._stop.is_set():
            self._wake.clear()
            with self._lock:
                pending = self._pending
                due = self._next_retry_at
            if pending is None:
                self._wake.wait()
                continue

            kind, generation = pending
            if kind == "retry":
                now = self._clock()
                if due is not None and due > now:
                    self._wake.wait(timeout=due - now)
                    continue
                with self._lock:
                    if self._pending is not pending or self._stop.is_set():
                        continue
                    self._pending = None
                    self._state = "connecting"
                    self._next_retry_at = None
                    generation = self.switcher.begin_transition()
                self._connect(generation)
            elif kind == "connect":
                with self._lock:
                    if self._pending is not pending:
                        continue
                    self._pending = None
                self._connect(generation)
            elif kind == "first_frame":
                with self._lock:
                    if self._pending is not pending:
                        continue
                    self._pending = None
                self._await_initial(generation)
            else:  # pragma: no cover - defensive
                with self._lock:
                    self._pending = None

    def _superseded_locked(self, generation: int) -> bool:
        return self._stop.is_set() or not self.switcher.is_current(generation)

    def _commit(self, camera: CameraAcquisition, generation: int) -> None:
        with self._lock:
            if self._superseded_locked(generation):
                return
            self._committed = (camera, generation)
            self._state = "online"
            self._attempt = 0
            self._next_retry_at = None
            self._last_error_type = None
            source = self._selected
        if source is not None:
            self._say(f"Camera connected: {source.name}.")

    def _fail(self, generation: int, exc: BaseException) -> None:
        with self._lock:
            if self._superseded_locked(generation):
                return
            self._schedule_retry_locked(type(exc).__name__)
            state, attempt = self._state, self._attempt
            source = self._selected
        name = source.name if source else "camera"
        if state == "failed":
            self._say(f"{name} unavailable ({type(exc).__name__}); retries exhausted. Press T to retry or V to switch.")
        else:
            self._say(f"{name} unavailable ({type(exc).__name__}); retry {attempt}/{self.max_attempts} scheduled.")
        self._wake.set()

    def _connect(self, generation: int) -> None:
        with self._lock:
            source = self._selected
        if source is None:
            return
        self.connect_attempts_started += 1
        try:
            camera = self.switcher.switch(source.source_id, source.url, generation, self._stop)
        except Exception as exc:
            self._fail(generation, exc)
            return
        self._commit(camera, generation)

    def _await_initial(self, generation: int) -> None:
        camera = self.switcher.active_camera
        if camera is None:
            self._fail(generation, RuntimeError("no initial camera"))
            return
        try:
            self.switcher.wait_for_first_frame(camera, generation, self._stop)
        except Exception as exc:
            self._fail(generation, exc)
            return
        self._commit(camera, generation)
