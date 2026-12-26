"""Serialized camera source lifecycle management for the desktop demo."""

from __future__ import annotations

import threading
import time
from typing import Callable, Optional

from config.settings import CAMERA_FIRST_FRAME_TIMEOUT_SEC
from vision.camera import CameraAcquisition, CameraFrame


class CameraSwitchError(RuntimeError):
    """A camera transition failed without activating an invalid source."""


class CameraSourceSwitcher:
    """Stop one source before opening another and reject stale generations."""

    def __init__(
        self,
        camera_factory: Callable[..., CameraAcquisition] = CameraAcquisition,
        first_frame_timeout_sec: float = CAMERA_FIRST_FRAME_TIMEOUT_SEC,
    ) -> None:
        if first_frame_timeout_sec <= 0:
            raise ValueError("first_frame_timeout_sec must be positive.")
        self._camera_factory = camera_factory
        self.first_frame_timeout_sec = float(first_frame_timeout_sec)
        self._state_lock = threading.RLock()
        self._switch_lock = threading.Lock()
        self._generation = 0
        self._active_camera: Optional[CameraAcquisition] = None
        self._active_source_id: Optional[str] = None
        self._active_url: Optional[str] = None
        self._candidate: Optional[CameraAcquisition] = None
        self._retired: list[CameraAcquisition] = []

    @property
    def generation(self) -> int:
        with self._state_lock:
            return self._generation

    @property
    def active_camera(self) -> Optional[CameraAcquisition]:
        with self._state_lock:
            return self._active_camera

    @property
    def active_source_id(self) -> Optional[str]:
        with self._state_lock:
            return self._active_source_id

    @property
    def active_url(self) -> Optional[str]:
        with self._state_lock:
            return self._active_url

    def attach_initial(
        self,
        camera: CameraAcquisition,
        source_id: str,
        source_url: str,
    ) -> None:
        """Register the camera already created by the runner at startup."""
        with self._state_lock:
            if self._active_camera is not None:
                raise CameraSwitchError("An initial camera is already registered.")
            if camera.source_generation != self._generation:
                raise CameraSwitchError("Initial camera has an unexpected generation.")
            if camera.source_id != source_id:
                raise CameraSwitchError("Initial camera has an unexpected source identifier.")
            self._active_camera = camera
            self._active_source_id = source_id
            self._active_url = source_url

    def begin_transition(self) -> int:
        """Invalidate the current generation before scheduling a switch."""
        with self._state_lock:
            self._generation += 1
            generation = self._generation
            for camera in (self._active_camera, self._candidate):
                if camera is not None:
                    camera.invalidate()
            return generation

    def invalidate_all(self) -> int:
        """Invalidate all in-flight/current camera frames, typically on exit."""
        return self.begin_transition()

    def is_current(self, generation: int) -> bool:
        with self._state_lock:
            return generation == self._generation

    def wait_for_first_frame(
        self,
        camera: CameraAcquisition,
        generation: int,
        stop_event: threading.Event,
    ) -> CameraFrame:
        deadline = time.monotonic() + self.first_frame_timeout_sec
        while time.monotonic() < deadline:
            if stop_event.is_set() or not self.is_current(generation):
                raise CameraSwitchError("Camera transition was cancelled.")
            frame = camera.read()
            if frame is not None:
                if (
                    frame.frame is None
                    or getattr(frame.frame, "size", 0) <= 0
                    or frame.source_id != camera.source_id
                    or frame.source_generation != generation
                ):
                    raise CameraSwitchError("Camera returned a frame from a different source generation.")
                return frame
            time.sleep(0.02)
        raise TimeoutError("No valid first camera frame arrived before the timeout.")

    def switch(
        self,
        source_id: str,
        source_url: str,
        generation: int,
        stop_event: threading.Event,
    ) -> CameraAcquisition:
        """Perform one serialized, generation-checked source transition."""
        with self._switch_lock:
            if stop_event.is_set() or not self.is_current(generation):
                raise CameraSwitchError("Camera transition was cancelled.")

            self._reap_retired()
            with self._state_lock:
                previous = self._active_camera

            if previous is not None:
                previous.invalidate()
                try:
                    previous.stop()
                except Exception as exc:
                    with self._state_lock:
                        self._active_camera = None
                        self._active_source_id = None
                        self._active_url = None
                        if previous not in self._retired:
                            self._retired.append(previous)
                    raise CameraSwitchError(
                        f"Previous camera shutdown is not confirmed ({type(exc).__name__}); "
                        "replacement was not started."
                    ) from None
                with self._state_lock:
                    if self._active_camera is previous:
                        self._active_camera = None
                        self._active_source_id = None
                        self._active_url = None

            if stop_event.is_set() or not self.is_current(generation):
                raise CameraSwitchError("Camera transition was cancelled.")

            candidate = self._camera_factory(
                stream_url=source_url,
                source_id=source_id,
                source_generation=generation,
                generation_validator=self.is_current,
            )
            with self._state_lock:
                self._candidate = candidate

            try:
                candidate.start()
                self.wait_for_first_frame(candidate, generation, stop_event)
                with self._state_lock:
                    if stop_event.is_set() or generation != self._generation:
                        raise CameraSwitchError("Camera transition was cancelled.")
                    self._active_camera = candidate
                    self._active_source_id = source_id
                    self._active_url = source_url
                    self._candidate = None
                return candidate
            except Exception:
                candidate.invalidate()
                try:
                    candidate.stop()
                except Exception:
                    with self._state_lock:
                        if candidate not in self._retired:
                            self._retired.append(candidate)
                with self._state_lock:
                    if self._candidate is candidate:
                        self._candidate = None
                raise

    def _reap_retired(self) -> None:
        with self._state_lock:
            retired = list(self._retired)
        still_running: list[CameraAcquisition] = []
        for camera in retired:
            try:
                camera.stop()
            except Exception:
                still_running.append(camera)
        with self._state_lock:
            self._retired = still_running
        if still_running:
            raise CameraSwitchError(
                "A previous camera worker is still shutting down; no replacement was started."
            )

    def shutdown(self) -> list[str]:
        """Stop tracked cameras without releasing any capture under an active read."""
        self.invalidate_all()
        with self._switch_lock:
            with self._state_lock:
                cameras = []
                for camera in (self._active_camera, self._candidate, *self._retired):
                    if camera is not None and camera not in cameras:
                        cameras.append(camera)
                self._active_camera = None
                self._active_source_id = None
                self._active_url = None
                self._candidate = None
                self._retired = []

            failures: list[str] = []
            for camera in cameras:
                try:
                    camera.stop()
                except Exception as exc:
                    failures.append(f"{camera.camera_model}: {type(exc).__name__}")
                    with self._state_lock:
                        self._retired.append(camera)
            return failures
