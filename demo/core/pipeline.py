"""
demo.core.pipeline
==================
Independent acoustic, camera-feed, vision and composer threads (C-02).

    AudioAcquisition --> AcousticWorker --> acoustics slot --+
                                                             |
    CameraAcquisition -> CameraFrameFeed -> frames slot -+---+--> ComposerWorker
                                                |        |               |
                                                v        |               v
                                          VisionWorker --+--> vision  snapshots slot --> GUI

* Every arrow between threads is a one-item ``LatestValue`` slot: no FIFO
  queue, and a producer never waits for a consumer.
* The acoustic worker only reads audio, runs MUSIC and publishes.
* The frame slot is read without removing the frame, so the vision worker and
  the composer do not compete for frames.
* ``vision.camera_supervisor`` stays the only owner of camera start, stop,
  retry and switching. The feed only looks up the committed camera, reads its
  latest frame and reports failures.
* The acoustic worker is the only thread that restarts or closes audio.
"""

from __future__ import annotations

import threading
import time
import traceback
from collections import deque
from dataclasses import dataclass, replace
from typing import Any, Deque, List, Mapping, Optional, Tuple

import numpy as np

from demo.core.composer import SnapshotComposer
from demo.core.latest_value import LatestValue, freeze_array
from demo.core.pipeline_types import (
    AcousticOutcome,
    AcousticState,
    CameraUpdate,
    FrameKey,
    PipelineSnapshot,
    VisionUpdate,
    freeze_mapping,
)

ACOUSTIC_HISTORY_SIZE = 16
CAMERA_HISTORY_SIZE = 16

# Poll interval of the non-blocking latest-frame lookup.
_CAMERA_POLL_SEC = 0.005
# Pause when there is no audio to read, and after an unexpected worker error.
_IDLE_PAUSE_SEC = 0.05
_VISION_WAIT_SEC = 0.1

# Telemetry prefixes/names that an acoustic iteration does not measure. They
# are left out of its trace row instead of being written as zeros.
_NON_ACOUSTIC_PREFIXES = ("camera_", "yolo_", "sync_", "overlay_", "heatmap_overlay_")
_NON_ACOUSTIC_FIELDS = frozenset({
    "synchronized", "total_runner_step_ms", "gt_click", "pixel_error_gt",
})


def acoustic_trace_fields(telemetry: Mapping[str, Any]) -> dict:
    return {
        key: value for key, value in telemetry.items()
        if key not in _NON_ACOUSTIC_FIELDS and not key.startswith(_NON_ACOUSTIC_PREFIXES)
    }


@dataclass(frozen=True)
class PipelineLimits:
    """Timing policy, supplied by config/settings.py."""

    sync_tolerance_ms: float
    acoustic_max_age_ms: float
    vision_max_age_sec: float
    display_max_fps: float
    display_min_fps: float
    simulated_hop_sec: float


class _Worker:
    """Thread running ``iterate()`` until stopped; errors are isolated."""

    name = "Worker"

    def __init__(self, stop: threading.Event, recorder: Any = None) -> None:
        self._stop_event = stop
        self._recorder = recorder
        self._thread: Optional[threading.Thread] = None
        self.error_count = 0
        self.last_error_type: Optional[str] = None

    def start(self) -> None:
        # Daemon threads: a native call that never returns (for example a hung
        # inference) cannot keep the process alive.
        self._thread = threading.Thread(target=self._run, name=self.name, daemon=True)
        self._thread.start()

    def join(self, timeout: float) -> bool:
        """Return True when the thread is not running any more."""
        thread = self._thread
        if thread is None:
            return True
        thread.join(timeout=max(0.0, timeout))
        return not thread.is_alive()

    @property
    def started(self) -> bool:
        return self._thread is not None

    def record(self, event: str, fields: Mapping[str, Any]) -> None:
        if self._recorder is None:
            return
        try:
            self._recorder.record_event(event, fields)
        except Exception:
            pass  # tracing must never affect the pipeline

    def iterate(self) -> None:
        raise NotImplementedError

    def on_error(self, exc: Exception) -> None:
        """Hook: publish a failure value."""

    def on_exit(self) -> None:
        """Hook: release what this thread owns."""

    def _run(self) -> None:
        try:
            while not self._stop_event.is_set():
                try:
                    self.iterate()
                except Exception as exc:
                    self._handle_error(exc)
        finally:
            self.on_exit()

    def _handle_error(self, exc: Exception) -> None:
        error_type = type(exc).__name__
        self.error_count += 1
        if error_type != self.last_error_type:
            # Print each kind once instead of on every iteration.
            print(f"[Pipeline] {self.name} error ({error_type}).")
            traceback.print_exc()
        self.last_error_type = error_type
        self.record("pipeline_error", {"worker": self.name, "error_type": error_type})
        try:
            self.on_error(exc)
        except Exception as hook_exc:
            print(f"[Pipeline] {self.name} failure report failed ({type(hook_exc).__name__}).")
        self._stop_event.wait(_IDLE_PAUSE_SEC)


class AcousticWorker(_Worker):
    """Audio read -> MUSIC -> publish. Knows nothing about camera or YOLO."""

    name = "AcousticWorker"

    def __init__(
        self,
        runner: Any,
        output: LatestValue,
        stop: threading.Event,
        recorder: Any = None,
        simulated_hop_sec: float = 0.0,
    ) -> None:
        super().__init__(stop, recorder)
        self._runner = runner
        self._output = output
        self._simulated_hop_sec = float(simulated_hop_sec)
        self._outcome: Optional[AcousticOutcome] = None
        self._raw_audio: Optional[np.ndarray] = None
        self._history: Deque[AcousticOutcome] = deque(maxlen=ACOUSTIC_HISTORY_SIZE)

    def iterate(self) -> None:
        started = time.perf_counter()
        result = self._runner.acoustic_step()
        self.publish(result.telemetry, result.heatmap, result.raw_audio)
        self.record("runner_iteration", acoustic_trace_fields(result.telemetry))
        if self._runner.simulate and result.raw_audio is not None:
            # Recorded audio is available instantly; replay it at one hop per
            # iteration, as the live stream would deliver it.
            self._stop_event.wait(
                max(0.0, self._simulated_hop_sec - (time.perf_counter() - started))
            )
        elif not result.audio_read_attempted or not self._runner.audio_connected:
            self._stop_event.wait(_IDLE_PAUSE_SEC)

    def publish(
        self,
        telemetry: Mapping[str, Any],
        heatmap: Optional[np.ndarray],
        raw_audio: Optional[np.ndarray],
    ) -> None:
        """
        Publish the iteration together with the latest outcome.

        The outcome is retained here, next to its producer, so a later read
        timeout can never overwrite a result the composer has not seen yet.
        """
        # Copy: consumers must never share a mutable dict with this thread.
        frozen = freeze_mapping(telemetry)
        if frozen.get("localization_status") != "no_audio_frame":
            sequence_id = frozen.get("localization_sequence_id")
            completed_at = frozen.get("result_timestamp")
            self._outcome = AcousticOutcome(
                telemetry=frozen,
                heatmap=freeze_array(heatmap),
                sequence_id=sequence_id,
                audio_timestamp=(
                    float(frozen["audio_timestamp"]) if sequence_id is not None else None
                ),
                completed_at=float(
                    completed_at if completed_at is not None else time.perf_counter()
                ),
            )
            self._raw_audio = freeze_array(raw_audio)
            if sequence_id is not None:
                self._history.append(self._outcome)
        self._output.publish(AcousticState(
            iteration_telemetry=frozen,
            outcome=self._outcome,
            history=tuple(self._history),
            raw_audio=self._raw_audio,
        ))

    def on_error(self, exc: Exception) -> None:
        # An unexpected failure is also a newer outcome: it replaces any older
        # valid peak.
        telemetry = self._runner._init_empty_telemetry(include_sync_stats=False)
        telemetry.update(
            localization_status="processing_error",
            music_processing_status="processing_error",
            localization_error_type=type(exc).__name__,
            direction_unavailable_reason="processing_error",
            audio_connected=bool(self._runner.audio_connected),
        )
        self.publish(telemetry, None, None)

    def on_exit(self) -> None:
        # This thread owns the audio stream (reads and recovery restarts), so
        # it is also the one that closes it.
        self._runner.close_audio()


class CameraFrameFeed(_Worker):
    """Copy the newest frame of the committed camera into the frame slot."""

    name = "CameraFrameFeed"

    def __init__(
        self,
        output: LatestValue,
        stop: threading.Event,
        supervisor: Any = None,
        simulated_frame: Optional[np.ndarray] = None,
        simulated_interval_sec: float = 0.0,
        recorder: Any = None,
    ) -> None:
        super().__init__(stop, recorder)
        self._output = output
        self._supervisor = supervisor
        self._simulated_frame = simulated_frame
        self._simulated_interval_sec = float(simulated_interval_sec)
        self._last_key: Optional[FrameKey] = None
        self._generation: Optional[int] = None
        self._recent: Deque[Tuple[FrameKey, float]] = deque(maxlen=CAMERA_HISTORY_SIZE)
        self._unavailable_published = False
        self._simulated_id = 0

    def iterate(self) -> None:
        if self._supervisor is None:
            self._iterate_simulated()
            return
        camera, generation = self._supervisor.pipeline_camera()
        if camera is None:
            self._publish_unavailable()
        else:
            self._read(camera, generation)
        self._stop_event.wait(_CAMERA_POLL_SEC)

    def _read(self, camera: Any, generation: int) -> None:
        started = time.perf_counter()
        try:
            packet = camera.read()
        except Exception as exc:
            error_type = type(exc).__name__
            diagnostics = self._diagnostics(camera)
            # Stop and retry happen on the supervisor's own thread.
            self._supervisor.report_failure(camera, generation, error_type)
            self._unavailable_published = False
            self._publish_unavailable(error_type, diagnostics)
            return
        if packet is None or packet.frame is None:
            return
        key = FrameKey(packet.source_id, int(packet.source_generation), int(packet.frame_id))
        if key == self._last_key:
            return
        if key.generation != generation:
            self.record("snapshot_skipped", {
                "reason": "camera_generation_changed", "camera_generation": generation,
            })
            return
        if generation != self._generation:
            self._recent.clear()
            self._generation = generation
        self._recent.append((key, float(packet.timestamp)))
        update = CameraUpdate(
            key=key,
            frame=freeze_array(packet.frame),
            timestamp=float(packet.timestamp),
            camera=camera,
            generation=generation,
            retrieval_duration_ms=(time.perf_counter() - started) * 1000.0,
            reader_diagnostics=self._diagnostics(camera),
            recent=tuple(self._recent),
        )
        # Source/generation check inside the publication lock.
        _, published = self._output.update(
            lambda _previous, _version: (
                update if self._supervisor.is_current(camera, generation) else None
            )
        )
        if published:
            self._last_key = key
            self._unavailable_published = False

    @staticmethod
    def _diagnostics(camera: Any) -> Mapping[str, Any]:
        reader = getattr(camera, "get_reader_diagnostics", None)
        if not callable(reader):
            return {}
        try:
            return freeze_mapping(reader())
        except Exception as exc:
            return {"diagnostics_error_type": type(exc).__name__}

    def _publish_unavailable(
        self,
        error_type: Optional[str] = None,
        diagnostics: Optional[Mapping[str, Any]] = None,
    ) -> None:
        if self._unavailable_published:
            return
        self._output.publish(CameraUpdate(
            error_type=error_type, reader_diagnostics=diagnostics or {},
        ))
        self._unavailable_published = True

    def _iterate_simulated(self) -> None:
        if self._simulated_frame is None:
            self._publish_unavailable()
            self._stop_event.wait(_IDLE_PAUSE_SEC)
            return
        self._simulated_id += 1
        key = FrameKey("simulation", 0, self._simulated_id)
        timestamp = time.perf_counter()
        self._recent.append((key, timestamp))
        self._output.publish(CameraUpdate(
            key=key, frame=freeze_array(self._simulated_frame), timestamp=timestamp,
            generation=0, recent=tuple(self._recent),
        ))
        self._stop_event.wait(self._simulated_interval_sec)


class VisionWorker(_Worker):
    """Run YOLO on the newest new frame; the only user of the segmenter."""

    name = "VisionWorker"

    def __init__(
        self,
        runner: Any,
        frames: LatestValue,
        output: LatestValue,
        stop: threading.Event,
        camera_is_current: Any,
        recorder: Any = None,
    ) -> None:
        super().__init__(stop, recorder)
        self._runner = runner
        self._frames = frames
        self._output = output
        self._camera_is_current = camera_is_current
        self._seen_version = 0
        self._last_key: Optional[FrameKey] = None
        self._inference_id = 0

    def iterate(self) -> None:
        version, update = self._frames.wait_newer(self._seen_version, _VISION_WAIT_SEC)
        if self._stop_event.is_set() or version <= self._seen_version:
            return
        self._seen_version = version
        runner = self._runner
        if not runner.yolo_enabled or runner.segmenter is None:
            return
        # No frame means no inference: placeholder images never reach YOLO.
        if update is None or not update.available or update.key == self._last_key:
            return
        if not self._camera_is_current(update):
            return
        self._last_key = update.key
        self._inference_id += 1
        detections: Tuple[Any, ...] = ()
        error_type = None
        started = time.perf_counter()
        try:
            # Private writable copy: the published frame is read-only.
            detections = tuple(
                runner.segmenter.detect(update.frame.copy(), with_masks=False) or ()
            )
        except Exception as exc:
            error_type = type(exc).__name__
        completed = time.perf_counter()
        result = VisionUpdate(
            key=update.key,
            frame=update.frame,
            camera_timestamp=update.timestamp,
            inference_id=self._inference_id,
            started_at=started,
            completed_at=completed,
            detections=detections,
            error_type=error_type,
            camera=update.camera,
            generation=update.generation,
        )
        reason = None

        def build(_previous: Optional[VisionUpdate], _version: int) -> Optional[VisionUpdate]:
            nonlocal reason
            if self._stop_event.is_set():
                reason = "pipeline_stopping"
            elif not runner.yolo_enabled:
                reason = "yolo_disabled"
            elif not self._camera_is_current(update):
                reason = "camera_generation_changed"
            return result if reason is None else None

        _, published = self._output.update(build)
        self.record("vision_inference", {
            "vision_inference_id": self._inference_id,
            "camera_source_id": update.key.source_id,
            "camera_generation_id": update.key.generation,
            "camera_frame_id": update.key.frame_id,
            "camera_timestamp": update.timestamp,
            "camera_frame_age_at_start_ms": (started - update.timestamp) * 1000.0,
            "yolo_start_timestamp": started,
            "yolo_end_timestamp": completed,
            "yolo_inference_duration_ms": result.duration_ms,
            "yolo_error_type": error_type,
            "detection_count": len(detections),
            "published": published,
            "discard_reason": reason,
        })


class ComposerWorker(_Worker):
    """Combine the latest values and publish one immutable snapshot."""

    name = "ComposerWorker"

    def __init__(self, controller: "PipelineController") -> None:
        super().__init__(controller.stop_event, controller.recorder)
        self._controller = controller
        self._wake = threading.Event()
        for slot in (controller.frames, controller.acoustics, controller.vision):
            slot.add_listener(self._wake)
        limits = controller.limits
        self._min_interval = 1.0 / limits.display_max_fps
        self._max_interval = 1.0 / limits.display_min_fps
        self._last_started = 0.0
        self._expires_at: Optional[float] = None

    def wake(self) -> None:
        self._wake.set()

    def iterate(self) -> None:
        now = time.perf_counter()
        timeout = self._max_interval
        if self._expires_at is not None and self._expires_at > now:
            # Recompose as soon as the displayed acoustic result expires.
            timeout = min(timeout, self._expires_at - now + 0.001)
        self._wake.wait(timeout)
        pause = self._min_interval - (time.perf_counter() - self._last_started)
        if pause > 0.0:
            self._stop_event.wait(pause)
        if self._stop_event.is_set():
            return
        # Clear before reading the slots, so a later publication wakes again.
        self._wake.clear()
        self._last_started = time.perf_counter()
        controller = self._controller
        _, camera = controller.frames.get()
        _, acoustic = controller.acoustics.get()
        _, vision = controller.vision.get()
        draft = controller.composer.compose(camera, acoustic, vision)
        outcome = draft.acoustic
        self._expires_at = (
            outcome.completed_at + controller.limits.acoustic_max_age_ms / 1000.0
            if outcome is not None else None
        )
        controller.publish_snapshot(draft, camera)

    def on_error(self, exc: Exception) -> None:
        # Never leave an old peak or frame on screen as if it were live.
        telemetry = self._controller.runner._init_empty_telemetry(include_sync_stats=False)
        telemetry.update(self._controller.lifecycle())
        telemetry["composer_error_type"] = type(exc).__name__
        telemetry["direction_unavailable_reason"] = "composer_error"
        frozen = freeze_mapping(telemetry)
        self._controller.publish_snapshot(PipelineSnapshot(
            snapshot_id=0, timestamp=time.perf_counter(),
            telemetry=frozen, view_telemetry=frozen,
        ), None)


class PipelineController:
    """Own the slots and worker threads; start them and shut them down."""

    def __init__(
        self,
        runner: Any,
        *,
        limits: PipelineLimits,
        supervisor: Any = None,
        simulate: bool = False,
        recorder: Any = None,
    ) -> None:
        self.runner = runner
        self.limits = limits
        self.supervisor = supervisor
        self.simulate = bool(simulate)
        self.recorder = recorder
        self.stop_event = threading.Event()
        self.frames: LatestValue[CameraUpdate] = LatestValue()
        self.acoustics: LatestValue[AcousticState] = LatestValue()
        self.vision: LatestValue[VisionUpdate] = LatestValue()
        initial = dict(runner.latest_telemetry)
        initial.update(self.lifecycle())
        frozen = freeze_mapping(initial)
        self.snapshots: LatestValue[PipelineSnapshot] = LatestValue(PipelineSnapshot(
            snapshot_id=0, timestamp=time.perf_counter(),
            telemetry=frozen, view_telemetry=frozen,
        ))
        self.composer = SnapshotComposer(
            runner,
            camera_is_current=self.camera_is_current,
            lifecycle=self.lifecycle,
            sync_tolerance_ms=limits.sync_tolerance_ms,
            acoustic_max_age_ms=limits.acoustic_max_age_ms,
            vision_max_age_sec=limits.vision_max_age_sec,
        )
        self.acoustic_worker = AcousticWorker(
            runner, self.acoustics, self.stop_event, recorder, limits.simulated_hop_sec
        )
        self.camera_feed = CameraFrameFeed(
            self.frames, self.stop_event, supervisor,
            simulated_frame=(
                runner._sim_image
                if self.simulate and getattr(runner, "sim_image_available", False) else None
            ),
            simulated_interval_sec=limits.simulated_hop_sec,
            recorder=recorder,
        )
        self.vision_worker = VisionWorker(
            runner, self.frames, self.vision, self.stop_event, self.camera_is_current, recorder
        )
        self.composer_worker = ComposerWorker(self)
        self._shutdown_done = False

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def lifecycle(self) -> Mapping[str, Any]:
        if self.supervisor is None:
            return {"camera_lifecycle_state": "simulation" if self.simulate else "idle"}
        return self.supervisor.status().as_telemetry()

    def camera_is_current(self, update: Any) -> bool:
        """True while the update's camera and generation are still committed."""
        if update.generation is None:
            return False
        if self.supervisor is None:
            return True
        return self.supervisor.is_current(update.camera, update.generation)

    def request_refresh(self) -> None:
        """Recompose soon (for example after a YOLO toggle or target click)."""
        self.composer_worker.wake()

    def latest_snapshot(self) -> PipelineSnapshot:
        return self.snapshots.get()[1]

    # ------------------------------------------------------------------
    # Publication
    # ------------------------------------------------------------------

    def publish_snapshot(self, draft: PipelineSnapshot, camera: Optional[CameraUpdate]) -> None:
        """Publish a composed snapshot after a final check under the slot lock."""
        dropped = False

        def build(_previous: Optional[PipelineSnapshot], version: int) -> PipelineSnapshot:
            nonlocal dropped
            snapshot = draft
            if snapshot.view_key is not None and not self.camera_is_current(camera):
                dropped = True
                snapshot = snapshot.without_camera(self.lifecycle())
            return replace(snapshot, snapshot_id=version, timestamp=time.perf_counter())

        self.snapshots.update(build)
        snapshot = self.latest_snapshot()
        self.runner.latest_telemetry = dict(snapshot.telemetry)
        self.runner.latest_camera_frame = snapshot.frame
        self.runner.latest_overlaid_frame = snapshot.overlay
        self.runner.latest_heatmap = snapshot.heatmap
        if dropped:
            self._record("snapshot_skipped", {
                "runner_iteration_id": snapshot.telemetry.get("runner_iteration_id"),
                "reason": "camera_generation_changed",
                "camera_generation": camera.generation,
            })
        self._record("composition", {
            **snapshot.telemetry, "snapshot_publication_id": snapshot.snapshot_id,
        })
        self._record_publication(snapshot)
        # Session log: isolated, on the composer thread only.
        try:
            self.runner.logger.record_frame(dict(snapshot.telemetry))
        except Exception as exc:
            self._record("pipeline_error", {
                "worker": "SessionLogger", "error_type": type(exc).__name__,
            })

    def publish_camera_unavailable(self) -> None:
        """Clear camera-derived values at once (GUI switch/retry/exit)."""
        lifecycle = self.lifecycle()
        self.snapshots.update(
            lambda previous, version: replace(
                previous.without_camera(lifecycle),
                snapshot_id=version, timestamp=time.perf_counter(),
            )
        )
        self._record_publication(self.latest_snapshot())

    def _record(self, event: str, fields: Mapping[str, Any]) -> None:
        if self.recorder is None:
            return
        try:
            self.recorder.record_event(event, fields)
        except Exception:
            pass  # tracing must never affect the pipeline

    def _record_publication(self, snapshot: PipelineSnapshot) -> None:
        telemetry = snapshot.telemetry
        heatmap = snapshot.heatmap
        has_heatmap = heatmap is not None and heatmap.size > 0
        result_timestamp = telemetry.get("result_timestamp")
        self._record("snapshot_published", {
            "snapshot_publication_id": snapshot.snapshot_id,
            "snapshot_timestamp": snapshot.timestamp,
            "runner_iteration_id": telemetry.get("runner_iteration_id"),
            "result_sequence_id": telemetry.get("localization_sequence_id"),
            "result_timestamp": result_timestamp,
            "result_age_ms": (
                max(0.0, (time.perf_counter() - float(result_timestamp)) * 1000.0)
                if result_timestamp is not None else None
            ),
            "heatmap_available": has_heatmap,
            "heatmap_all_zero": bool(np.all(heatmap == 0)) if has_heatmap else None,
            "direction_available": bool(telemetry.get("peak_direction_available", False)),
            "camera_status": telemetry.get("camera_status"),
            "sync_available": bool(
                telemetry.get("camera_connected")
                and telemetry.get("audio_connected")
                and telemetry.get("camera_timestamp")
                and telemetry.get("audio_timestamp")
            ),
            "camera_frame_id": telemetry.get("camera_frame_id"),
            "view_camera_frame_id": telemetry.get("view_camera_frame_id"),
            "view_result_sequence_id": telemetry.get("view_result_sequence_id"),
            "vision_inference_id": telemetry.get("vision_inference_id"),
        })

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> None:
        if self.supervisor is not None:
            self.supervisor.start()
        for worker in (
            self.composer_worker, self.acoustic_worker, self.camera_feed, self.vision_worker,
        ):
            worker.start()

    def request_stop(self) -> None:
        """Non-blocking: stop all loops and cancel camera work."""
        self.stop_event.set()
        if self.supervisor is not None:
            self.supervisor.request_stop()
        for slot in (self.frames, self.acoustics, self.vision, self.snapshots):
            slot.close()

    def shutdown(
        self,
        *,
        audio_timeout: float = 5.0,
        worker_timeout: float = 2.0,
        camera_timeout: float = 8.0,
        vision_timeout: float = 2.0,
    ) -> List[str]:
        """
        Stop everything within the given limits; return what did not finish.

        Audio first (closed by its own worker), then the display workers, then
        the cameras (closed by the supervisor), and the vision worker last, so
        a hung inference cannot delay any device.
        """
        self.request_stop()
        if self._shutdown_done:
            return []
        self._shutdown_done = True
        failures: List[str] = []
        if self.acoustic_worker.started:
            if not self.acoustic_worker.join(audio_timeout):
                failures.append("acoustic worker still running; audio close is deferred to it")
        else:
            self.runner.close_audio()
        for worker in (self.camera_feed, self.composer_worker):
            if not worker.join(worker_timeout):
                failures.append(f"{worker.name} still running")
        failures.extend(self._shutdown_cameras(camera_timeout))
        if not self.vision_worker.join(vision_timeout):
            failures.append("vision worker still inside inference; left as a daemon thread")
        return failures

    def _shutdown_cameras(self, timeout: float) -> List[str]:
        if self.supervisor is None:
            return []
        failures: List[str] = []

        def run() -> None:
            try:
                failures.extend(self.supervisor.shutdown())
            except Exception as exc:
                failures.append(f"camera supervisor shutdown failed ({type(exc).__name__})")

        # Bounded: an OpenCV open/read that never returns must not block exit.
        thread = threading.Thread(target=run, name="CameraShutdown", daemon=True)
        thread.start()
        thread.join(timeout=timeout)
        if thread.is_alive():
            return ["camera shutdown still running"]
        return list(failures)
