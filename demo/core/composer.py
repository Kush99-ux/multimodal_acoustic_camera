"""
demo.core.composer
==================
Combine the latest camera, acoustic and vision values into one snapshot.

Rules (C-02)
------------
* Detections are drawn only on the exact frame they were computed from. While
  YOLO results are current, that analysed frame is the displayed frame;
  otherwise the live frame is displayed without detections.
* The displayed frame is paired with the acoustic outcome closest to it in
  time, taken from a short bounded history of outcomes that are still fresh.
* A newer noise-gated or failed outcome replaces an older valid one, and every
  outcome expires after ``acoustic_max_age_ms``.

This class runs on the composer thread only. It receives values; it never
reads a camera, the audio stream or the YOLO model, and it has no camera
lifecycle functions.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, Mapping, Optional, Tuple

from demo.core.latest_value import freeze_array
from demo.core.pipeline_types import (
    AcousticOutcome,
    AcousticState,
    CameraUpdate,
    PipelineSnapshot,
    VisionUpdate,
    freeze_mapping,
)

# Telemetry that describes one acoustic outcome (as opposed to the state of
# the audio stream). These fields always come from a single outcome.
ACOUSTIC_RESULT_FIELDS: Tuple[str, ...] = (
    "audio_frame_id", "audio_timestamp", "audio_frame_age_ms",
    "audio_age_at_music_start_ms", "audio_window_interval_ms",
    "audio_window_sample_count", "music_update_interval_ms",
    "localization_sequence_id", "localization_status", "localization_error_type",
    "result_timestamp", "music_processing_start_timestamp",
    "music_processing_end_timestamp", "music_processing_duration_ms",
    "music_processing_status", "music_diagnostics", "music_input_rms",
    "music_input_db", "noise_threshold_db", "noise_gate_active",
    "normalized_peak_response", "peak_separation_normalized",
    "local_peak_count", "second_local_peak_response_normalized",
    "local_peak_separation_normalized", "peak_to_median_ratio",
    "peak_on_grid_edge", "peak_grid_edges", "spectrum_flat",
    "band_peak_agreement", "band_peak_indices",
    "azimuth_deg", "elevation_deg", "peak_db", "peak_valid",
    "peak_direction_available", "direction_unavailable_reason",
    "heatmap_available", "heatmap_all_zero",
)

# Image size used for the projection when no camera frame exists (the size of
# the serial runner's placeholder image).
_NO_FRAME_SIZE = (640, 480)


class SnapshotComposer:
    """Build PipelineSnapshot drafts; publication is done by the caller."""

    def __init__(
        self,
        runner: Any,
        *,
        camera_is_current: Callable[[Any], bool],
        lifecycle: Callable[[], Mapping[str, Any]],
        sync_tolerance_ms: float,
        acoustic_max_age_ms: float,
        vision_max_age_sec: float,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.runner = runner
        self.camera_is_current = camera_is_current
        self.lifecycle = lifecycle
        self.sync_tolerance_ms = float(sync_tolerance_ms)
        self.acoustic_max_age_ms = float(acoustic_max_age_ms)
        self.vision_max_age_sec = float(vision_max_age_sec)
        self.clock = clock
        self._sync_sequence_id: Optional[int] = None
        self._sync_generation: Optional[int] = None
        self._sync_fields: Dict[str, Any] = {}
        self._channel_sequence_id: Optional[int] = None
        self._channel_fields: Dict[str, Any] = {}

    # ------------------------------------------------------------------
    # Acoustic freshness
    # ------------------------------------------------------------------

    def acoustic_age_ms(self, outcome: Optional[AcousticOutcome], now: float) -> Optional[float]:
        if outcome is None:
            return None
        return max(0.0, (now - outcome.completed_at) * 1000.0)

    def is_fresh(self, outcome: Optional[AcousticOutcome], now: float) -> bool:
        age = self.acoustic_age_ms(outcome, now)
        return age is not None and age <= self.acoustic_max_age_ms

    def _apply_outcome(
        self,
        telemetry: Dict[str, Any],
        outcome: Optional[AcousticOutcome],
        defaults: Mapping[str, Any],
        missing_reason: str,
    ) -> None:
        if outcome is not None:
            for key in ACOUSTIC_RESULT_FIELDS:
                telemetry[key] = outcome.telemetry.get(key, defaults.get(key))
            return
        for key in ACOUSTIC_RESULT_FIELDS:
            telemetry[key] = defaults.get(key)
        telemetry["localization_status"] = "no_audio_frame"
        telemetry["music_processing_status"] = "no_audio_frame"
        telemetry["direction_unavailable_reason"] = missing_reason

    # ------------------------------------------------------------------
    # Composition
    # ------------------------------------------------------------------

    def compose(
        self,
        camera: Optional[CameraUpdate],
        acoustic: Optional[AcousticState],
        vision: Optional[VisionUpdate],
    ) -> PipelineSnapshot:
        """Return an unpublished snapshot (snapshot_id 0)."""
        runner = self.runner
        now = self.clock()
        gt_click = runner.gt_click
        defaults = runner._init_empty_telemetry(include_sync_stats=False)
        telemetry = dict(defaults)
        outcome = None
        if acoustic is not None:
            telemetry.update(acoustic.iteration_telemetry)
            outcome = acoustic.outcome
        telemetry["timestamp"] = time.time()

        # --- acoustic result and explicit freshness ---------------------
        fresh = self.is_fresh(outcome, now)
        current = outcome if fresh else None
        self._apply_outcome(
            telemetry, current, defaults,
            "result_expired" if outcome is not None else "no_audio_frame",
        )
        age_ms = self.acoustic_age_ms(outcome, now)
        telemetry["acoustic_result_state"] = (
            "none" if outcome is None else "fresh" if fresh else "expired"
        )
        telemetry["acoustic_result_age_ms"] = age_ms
        telemetry["acoustic_result_max_age_ms"] = self.acoustic_max_age_ms
        telemetry["acoustic_result_latest_sequence_id"] = (
            outcome.sequence_id if outcome is not None else None
        )
        telemetry["result_age_ms"] = (
            age_ms if fresh and telemetry.get("result_timestamp") is not None else None
        )
        self._apply_channel_diagnostics(telemetry, acoustic, current)

        # --- live camera ------------------------------------------------
        live = (
            camera
            if camera is not None and camera.available and self.camera_is_current(camera)
            else None
        )
        self._apply_camera(telemetry, camera, live, now)
        self._apply_sync(telemetry, current, live)

        # --- vision and choice of the displayed frame -------------------
        analysed = self._apply_vision(telemetry, live, vision, now)
        detections: Tuple[Any, ...] = ()
        frame = view_key = view_timestamp = None
        view_mode = "none"
        if analysed is not None:
            frame, view_key = analysed.frame, analysed.key
            view_timestamp, detections = analysed.camera_timestamp, analysed.detections
            view_mode = "analysed"
        elif live is not None:
            frame, view_key, view_timestamp = live.frame, live.key, live.timestamp
            view_mode = "live"
        telemetry["view_mode"] = view_mode

        # --- acoustic outcome paired with the displayed frame ------------
        view_outcome = self._pair_outcome(acoustic, current, view_timestamp, now)
        view = dict(telemetry)
        if view_outcome is not current:
            self._apply_outcome(view, view_outcome, defaults, "no_audio_frame")
            view["result_age_ms"] = self.acoustic_age_ms(view_outcome, now)
        pair_delta_ms = None
        if view_key is not None:
            view["camera_source_id"] = view_key.source_id
            view["camera_generation_id"] = view_key.generation
            view["camera_frame_id"] = view_key.frame_id
            view["camera_timestamp"] = view_timestamp
            view["camera_frame_age_ms"] = (now - view_timestamp) * 1000.0
            if view_outcome is not None and view_outcome.audio_timestamp is not None:
                pair_delta_ms = abs(view_timestamp - view_outcome.audio_timestamp) * 1000.0
        # In the view, the sync fields describe the pair that is drawn.
        view.update(self._sync_values(pair_delta_ms, view_key is not None))
        view_fields = {
            "view_camera_source_id": view_key.source_id if view_key else None,
            "view_camera_generation_id": view_key.generation if view_key else None,
            "view_camera_frame_id": view_key.frame_id if view_key else None,
            "view_result_sequence_id": (
                view_outcome.sequence_id if view_outcome is not None and view_key else None
            ),
            "view_pair_delta_ms": pair_delta_ms,
        }
        telemetry.update(view_fields)
        view.update(view_fields)

        # --- projection and overlay (isolated, C-20) ---------------------
        if frame is not None:
            height, width = frame.shape[:2]
        else:
            width, height = _NO_FRAME_SIZE
        overlay = None
        try:
            runner.annotate_projection(telemetry, width, height, gt_click)
            runner.annotate_projection(view, width, height, gt_click)
            if frame is not None:
                overlay = runner.render_overlay(
                    view, frame, detections,
                    view_outcome.heatmap if view_outcome is not None else None,
                )
        except Exception as exc:
            telemetry["overlay_error_type"] = view["overlay_error_type"] = type(exc).__name__
            overlay = frame.copy() if frame is not None else None
        for key in ("heatmap_overlay_rendered", "heatmap_overlay_error_type"):
            if key in view:
                telemetry[key] = view[key]

        telemetry["composition_duration_ms"] = (self.clock() - now) * 1000.0
        view["composition_duration_ms"] = telemetry["composition_duration_ms"]
        return PipelineSnapshot(
            snapshot_id=0,
            timestamp=now,
            telemetry=freeze_mapping(telemetry),
            view_telemetry=freeze_mapping(view),
            frame=freeze_array(frame),
            overlay=freeze_array(overlay),
            heatmap=freeze_array(current.heatmap) if current is not None else None,
            view_key=view_key,
            acoustic=current,
            view_acoustic=view_outcome if view_key is not None else None,
            vision=analysed,
        )

    # ------------------------------------------------------------------
    # Parts
    # ------------------------------------------------------------------

    def _pair_outcome(
        self,
        acoustic: Optional[AcousticState],
        current: Optional[AcousticOutcome],
        view_timestamp: Optional[float],
        now: float,
    ) -> Optional[AcousticOutcome]:
        """Fresh outcome closest in time to the displayed frame."""
        if current is None or acoustic is None or view_timestamp is None:
            return current
        if not current.has_direction:
            # The newest outcome is noise-gated or failed: an older valid
            # peak must not be drawn in its place.
            return current
        candidates = [
            item for item in acoustic.history
            if item.audio_timestamp is not None and self.is_fresh(item, now)
        ]
        if not candidates:
            return current
        # Newest first, so equal distances prefer the newer outcome.
        return min(
            reversed(candidates),
            key=lambda item: abs(item.audio_timestamp - view_timestamp),
        )

    def _apply_camera(
        self,
        telemetry: Dict[str, Any],
        camera: Optional[CameraUpdate],
        live: Optional[CameraUpdate],
        now: float,
    ) -> None:
        if camera is not None:
            telemetry["camera_retrieval_duration_ms"] = camera.retrieval_duration_ms
            for key, value in camera.reader_diagnostics.items():
                telemetry[f"camera_reader_{key}"] = value
            if camera.error_type is not None:
                telemetry["camera_read_error_type"] = camera.error_type
        telemetry["camera_connected"] = live is not None
        if live is not None:
            telemetry["camera_status"] = "frame_available"
            telemetry["camera_source_id"] = live.key.source_id
            telemetry["camera_generation_id"] = live.key.generation
            telemetry["camera_frame_id"] = live.key.frame_id
            telemetry["camera_timestamp"] = live.timestamp
            telemetry["camera_frame_age_ms"] = (now - live.timestamp) * 1000.0
        telemetry.update(self.lifecycle())

    def _sync_values(self, delta_ms: Optional[float], camera_available: bool) -> Dict[str, Any]:
        if delta_ms is None:
            return {
                "sync_delta_ms": None,
                "synchronized": False,
                "sync_status": "sync_unavailable",
                "sync_unavailable_reason": (
                    "no_audio_frame" if camera_available else "camera_unavailable"
                ),
            }
        synchronized = bool(delta_ms <= self.sync_tolerance_ms)
        return {
            "sync_delta_ms": float(delta_ms),
            "synchronized": synchronized,
            "sync_status": "synchronized" if synchronized else "outside_tolerance",
            "sync_unavailable_reason": None,
        }

    def _apply_sync(
        self,
        telemetry: Dict[str, Any],
        outcome: Optional[AcousticOutcome],
        live: Optional[CameraUpdate],
    ) -> None:
        """
        Measure sync once per acoustic result.

        As in the serial runner, the result is compared with the newest camera
        frame that existed when MUSIC finished, whatever YOLO is doing.
        """
        fields = self._sync_values(None, live is not None)
        if (
            outcome is not None and outcome.sequence_id is not None
            and outcome.audio_timestamp is not None and live is not None
        ):
            if (outcome.sequence_id, live.generation) != (self._sync_sequence_id, self._sync_generation):
                earlier = [t for _, t in live.recent if t <= outcome.completed_at]
                if earlier:
                    delta_ms = abs(earlier[-1] - outcome.audio_timestamp) * 1000.0
                    self._sync_fields = self._sync_values(delta_ms, True)
                    self.runner.diagnostics.record_sync_delta(delta_ms)
                    self._sync_sequence_id = outcome.sequence_id
                    self._sync_generation = live.generation
                    fields = self._sync_fields
            else:
                fields = self._sync_fields
        telemetry.update(fields)
        telemetry["sync_stats"] = self.runner.diagnostics.get_sync_stats()

    def _apply_vision(
        self,
        telemetry: Dict[str, Any],
        live: Optional[CameraUpdate],
        vision: Optional[VisionUpdate],
        now: float,
    ) -> Optional[VisionUpdate]:
        """Fill the YOLO fields; return the update only if it may be displayed."""
        runner = self.runner
        enabled = bool(runner.yolo_enabled)
        available = runner.segmenter is not None and bool(runner.yolo_running)
        telemetry.update(
            yolo_enabled=enabled,
            yolo_running=available and enabled,
            yolo_object="NONE" if enabled else "DISABLED",
            yolo_confidence=0.0, yolo_box=None, yolo_center=None,
            yolo_latency_ms=0.0, yolo_inference_duration_ms=0.0,
            vision_inference_id=None, vision_camera_frame_id=None,
            vision_result_age_ms=None,
        )
        if not enabled:
            telemetry["yolo_status"] = "disabled"
            return None
        if not available:
            telemetry["yolo_status"] = "unavailable"
            return None
        if live is None:
            telemetry["yolo_status"] = "no_camera"
            return None
        if (
            vision is None
            or vision.key.source_id != live.key.source_id
            or vision.key.generation != live.key.generation
            or not self.camera_is_current(vision)
        ):
            telemetry["yolo_status"] = "waiting"
            return None

        telemetry["vision_inference_id"] = vision.inference_id
        telemetry["vision_camera_frame_id"] = vision.key.frame_id
        telemetry["vision_result_age_ms"] = max(0.0, (now - vision.completed_at) * 1000.0)
        telemetry["yolo_latency_ms"] = vision.duration_ms
        telemetry["yolo_inference_duration_ms"] = vision.duration_ms
        if vision.error_type is not None:
            telemetry["yolo_status"] = "error"
            telemetry["yolo_error_type"] = vision.error_type
            telemetry["yolo_object"] = "ERROR"
            return None
        if now - vision.camera_timestamp > self.vision_max_age_sec:
            telemetry["yolo_status"] = "stale"
            return None
        telemetry["yolo_status"] = "ready"
        if vision.detections:
            best = max(vision.detections, key=lambda d: d.confidence)
            telemetry["yolo_object"] = str(best.class_name)
            telemetry["yolo_confidence"] = float(best.confidence)
            telemetry["yolo_box"] = best.bbox
            telemetry["yolo_center"] = best.bbox_centroid
        return vision

    def _apply_channel_diagnostics(
        self,
        telemetry: Dict[str, Any],
        acoustic: Optional[AcousticState],
        current: Optional[AcousticOutcome],
    ) -> None:
        """Optional mic/band values, computed here so MUSIC never waits for them."""
        runner = self.runner
        telemetry["diagnostics_enabled"] = bool(runner.diagnostics_enabled)
        if (
            not runner.diagnostics_enabled or current is None
            or current.sequence_id is None or acoustic.raw_audio is None
        ):
            return
        if current.sequence_id != self._channel_sequence_id:
            fields: Dict[str, Any] = {}
            runner.compute_audio_diagnostics(fields, acoustic.raw_audio)
            self._channel_fields = fields
            self._channel_sequence_id = current.sequence_id
        telemetry.update(self._channel_fields)
