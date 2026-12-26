"""Bounded, opt-in JSONL recorder for runtime pipeline diagnostics.

Only explicitly allow-listed scalar/list telemetry is written. Audio samples,
images, source URLs, and experiment/database data are never accepted.

The file is written by its own demo.recording.jsonl_writer instance, so a
session-recording failure cannot affect a trace, or the reverse. While
recording, the trace has the suffix ``.partial``.
"""

from __future__ import annotations

import math
import queue
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from demo.recording.jsonl_writer import FAILED, JsonlWriter


# Trace schema history (see demo/core/trace_reader.py, which reads both):
#   1  one serial "runner_iteration" row per audio+camera+YOLO step.
#   2  independent threads: "runner_iteration" is one audio/MUSIC iteration;
#      camera, sync and view values are in "composition"; YOLO timings are in
#      "vision_inference". Field names and meanings are unchanged.
TRACE_SCHEMA_VERSION = 2

_EVENT_FIELDS = {
    "runner_iteration": {
        "runner_iteration_id", "timestamp", "audio_read_outcome",
        "audio_read_duration_ms", "audio_read_wait_duration_ms",
        "audio_callback_count", "audio_callback_interval_min_ms",
        "audio_callback_interval_max_ms", "audio_callback_interval_mean_ms",
        "audio_callback_interval_ms", "audio_callback_input_timestamp",
        "audio_callback_input_interval_ms", "audio_callback_arrival_timestamp",
        "audio_buffer_write_complete_timestamp", "audio_callback_lock_wait_ms",
        "audio_callback_write_duration_ms", "audio_consumer_wake_latency_ms",
        "audio_eligible_window_sequence",
        "audio_read_timeout_count", "audio_frame_id", "audio_timestamp",
        "audio_frames_returned",
        "audio_frame_age_ms", "audio_input_finite_fraction", "audio_rms",
        "audio_channel_rms", "audio_channel_peak", "audio_window_sample_count",
        "audio_callback_block_sequence", "audio_skipped_windows",
        "audio_total_skipped_windows", "audio_ring_overwrite_samples",
        "audio_portaudio_overflow_count", "audio_buffer_occupancy",
        "audio_buffer_capacity", "localization_sequence_id",
        "music_processing_status", "localization_status",
        "localization_error_type", "music_processing_duration_ms",
        "heatmap_overlay_error_type",
        "heatmap_overlay_rendered",
        "music_input_rms", "music_input_db", "noise_threshold_db",
        "noise_gate_active", "heatmap_all_zero",
        "music_processing_start_timestamp", "music_processing_end_timestamp",
        "result_timestamp", "result_age_ms", "heatmap_available",
        "peak_valid", "peak_direction_available",
        "direction_unavailable_reason", "azimuth_deg", "elevation_deg",
        "peak_db", "peak_separation_normalized", "spectrum_flat",
        "band_peak_agreement", "band_peak_indices", "camera_status",
        "camera_frame_id", "camera_timestamp", "camera_frame_age_ms",
        "sync_status", "sync_unavailable_reason", "sync_delta_ms", "synchronized",
        "total_runner_step_ms", "result_publication_status",
        # Stage timing and freshness.
        "audio_age_at_music_start_ms", "audio_window_interval_ms",
        "music_update_interval_ms", "camera_retrieval_duration_ms",
        "yolo_inference_duration_ms",
        # Camera source identity (source IDs are labels, never URLs).
        "camera_source_id", "camera_generation_id",
        # Low-level camera reader counters (vision.camera.get_reader_diagnostics).
        "camera_reader_state", "camera_reader_exit_reason",
        "camera_reader_exit_unexpected", "camera_reader_frames_published",
        "camera_reader_frames_rejected", "camera_reader_read_failures",
        "camera_reader_stale_frames_detected", "camera_read_error_type",
        # Camera lifecycle supervisor (vision.camera_supervisor).
        "camera_lifecycle_state", "camera_lifecycle_source_id",
        "camera_lifecycle_source_name", "camera_lifecycle_generation",
        "camera_retry_attempt", "camera_retry_max_attempts", "camera_retry_in_s",
        "camera_lifecycle_error_type",
        # Audio recovery (demo.core.runner).
        "audio_recovery_state", "audio_recovery_attempts",
        "audio_recovery_max_attempts", "audio_recovery_last_error_type",
        "audio_recovery_next_attempt_in_s", "audio_recovery_succeeded_count",
        # MUSIC peak-validity diagnostics (C-11; reported only).
        "local_peak_count", "second_local_peak_response_normalized",
        "local_peak_separation_normalized", "peak_to_median_ratio",
        "peak_on_grid_edge", "peak_grid_edges",
        # Per-stage isolation (C-20).
        "yolo_error_type", "overlay_error_type", "audio_diagnostics_error_type",
        "session_record_error_type",
        "camera_reader_consecutive_failures", "camera_reader_last_read_duration_ms",
        "camera_reader_max_read_duration_ms", "camera_reader_last_decode_interval_ms",
        "camera_reader_max_decode_interval_ms", "camera_reader_diagnostics_error_type",
        # Schema 2: one audio read + MUSIC iteration (no camera/YOLO work).
        "acoustic_iteration_duration_ms",
    },
    # One YOLO inference, bound to the camera frame it analysed.
    "vision_inference": {
        "vision_inference_id", "camera_source_id", "camera_generation_id",
        "camera_frame_id", "camera_timestamp", "camera_frame_age_at_start_ms",
        "yolo_start_timestamp", "yolo_end_timestamp",
        "yolo_inference_duration_ms", "yolo_error_type", "detection_count",
        "published", "discard_reason",
    },
    # One composed snapshot: camera, sync, YOLO and view identities.
    "composition": {
        "snapshot_publication_id", "runner_iteration_id", "timestamp",
        "composition_duration_ms", "composer_error_type",
        "localization_sequence_id", "audio_frame_id", "audio_timestamp",
        "result_timestamp", "localization_status", "peak_direction_available",
        "acoustic_result_state", "acoustic_result_age_ms",
        "acoustic_result_max_age_ms", "acoustic_result_latest_sequence_id",
        "camera_status", "camera_connected", "camera_source_id",
        "camera_generation_id", "camera_frame_id", "camera_timestamp",
        "camera_frame_age_ms", "camera_retrieval_duration_ms",
        "camera_read_error_type",
        "camera_reader_state", "camera_reader_exit_reason",
        "camera_reader_exit_unexpected", "camera_reader_frames_published",
        "camera_reader_frames_rejected", "camera_reader_read_failures",
        "camera_reader_stale_frames_detected",
        "camera_reader_consecutive_failures", "camera_reader_last_read_duration_ms",
        "camera_reader_max_read_duration_ms", "camera_reader_last_decode_interval_ms",
        "camera_reader_max_decode_interval_ms", "camera_reader_diagnostics_error_type",
        "camera_lifecycle_state", "camera_lifecycle_source_id",
        "camera_lifecycle_source_name", "camera_lifecycle_generation",
        "camera_retry_attempt", "camera_retry_max_attempts", "camera_retry_in_s",
        "camera_lifecycle_error_type",
        "sync_status", "sync_unavailable_reason", "sync_delta_ms", "synchronized",
        "yolo_enabled", "yolo_status", "yolo_error_type",
        "yolo_inference_duration_ms", "vision_inference_id",
        "vision_camera_frame_id", "vision_result_age_ms",
        "camera_fov_h_deg", "camera_fov_v_deg", "camera_fov_status",
        "view_mode", "view_camera_source_id", "view_camera_generation_id",
        "view_camera_frame_id", "view_result_sequence_id", "view_pair_delta_ms",
        "heatmap_overlay_rendered", "heatmap_overlay_error_type",
        "overlay_error_type", "audio_diagnostics_error_type",
    },
    "snapshot_published": {
        "snapshot_publication_id", "snapshot_timestamp",
        "runner_iteration_id", "result_sequence_id", "result_timestamp",
        "result_age_ms", "heatmap_available", "direction_available",
        "sync_available", "heatmap_all_zero", "camera_status", "camera_frame_id",
        "view_camera_frame_id", "view_result_sequence_id", "vision_inference_id",
    },
    "snapshot_skipped": {"runner_iteration_id", "reason", "camera_generation"},
    "pipeline_error": {"runner_iteration_id", "error_type", "worker"},
    "gui_render": {
        "gui_render_sequence", "snapshot_publication_id", "snapshot_timestamp",
        "runner_iteration_id", "displayed_result_sequence_id", "result_age_ms",
        "active_mode", "heatmap_input_available", "heatmap_rendered",
        "direction_displayed", "azimuth_displayed", "elevation_displayed",
        "peak_level_displayed", "sync_displayed", "sync_zero_placeholder_drawn",
        "render_duration_ms", "view_camera_frame_id",
        # Display and pipeline rates (demo.core.rate_meter); None = not available.
        "gui_loop_interval_ms", "new_snapshot_presented",
        "gui_loop_rate_hz", "presented_snapshot_rate_hz",
        "presented_camera_frame_rate_hz",
        "camera_frame_rate_hz", "runner_step_rate_hz", "music_update_rate_hz",
    },
    "recording_stopped": {"dropped_event_count", "writer_error_count"},
}


def _json_value(value: Any) -> Any:
    """Convert small allow-listed telemetry values to JSON-safe primitives."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if hasattr(value, "item"):
        try:
            return _json_value(value.item())
        except (TypeError, ValueError):
            pass
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value[:32]]
    if isinstance(value, dict):
        return {
            str(key): _json_value(item)
            for key, item in list(value.items())[:32]
            if isinstance(key, (str, int))
        }
    return str(value)


class DiagnosticRecorder:
    """Record correlated diagnostic rows without blocking producer threads."""

    def __init__(
        self,
        output_dir: Optional[str] = None,
        queue_capacity: int = 2048,
    ) -> None:
        project_root = Path(__file__).resolve().parents[2]
        self.output_dir = Path(output_dir) if output_dir else project_root / "scratch" / "diagnostics"
        self.queue_capacity = max(1, int(queue_capacity))
        self._lock = threading.Lock()
        self._writer: Optional[JsonlWriter] = None
        self._result_reported = True

    @property
    def _queue(self) -> Optional[queue.Queue]:
        return self._writer.queue if self._writer is not None else None

    @property
    def _dropped_event_count(self) -> int:
        return self._writer.status()["dropped_record_count"] if self._writer is not None else 0

    @property
    def recording(self) -> bool:
        writer = self._writer
        return writer is not None and writer.accepting

    @property
    def path(self) -> Optional[str]:
        """Name of the trace once complete."""
        return self._writer.final_path if self._writer is not None else None

    @property
    def last_error(self) -> Optional[str]:
        return self._writer.status()["error_type"] if self._writer is not None else None

    def start(self) -> str:
        """Start a new JSON Lines trace under scratch/diagnostics/."""
        with self._lock:
            if self._writer is not None and not self._writer.finished:
                if self._writer.accepting:
                    return self._writer.final_path
                raise RuntimeError("The previous trace is still being finalized.")
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
            self._result_reported = False
            self._writer = JsonlWriter(
                str(self.output_dir / f"phase34b_{stamp}.jsonl"),
                header={
                    "event": "recording_started",
                    "timestamp_monotonic": time.perf_counter(),
                    "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
                    "schema_version": TRACE_SCHEMA_VERSION,
                },
                footer=lambda status: {
                    "event": "recording_stopped",
                    "timestamp_monotonic": time.perf_counter(),
                    "dropped_event_count": status["dropped_record_count"],
                    "writer_error_count": status["conversion_error_count"],
                },
                capacity=self.queue_capacity,
                thread_name="RuntimeDiagnosticWriter",
            )
            return self._writer.final_path

    def record_event(self, event: str, fields: Dict[str, Any]) -> bool:
        """Queue an allow-listed event without blocking the caller."""
        allowed = _EVENT_FIELDS.get(event)
        writer = self._writer
        if allowed is None or writer is None or not writer.accepting:
            return False
        row = {
            "event": event,
            "timestamp_monotonic": time.perf_counter(),
        }
        row.update({key: _json_value(value) for key, value in fields.items() if key in allowed})
        return writer.put(row)

    def request_stop(self) -> Optional[str]:
        """Stop accepting events and return at once; see poll_result()."""
        if self._writer is None:
            return None
        self._writer.request_stop()
        return self._writer.final_path

    def poll_result(self) -> Optional[Dict[str, Any]]:
        """Return the final writer status once, after the trace was saved or failed."""
        if self._writer is None or self._result_reported or not self._writer.finished:
            return None
        self._result_reported = True
        return self._writer.status()

    def stop(self, timeout: float = 5.0) -> Optional[str]:
        """
        Stop and wait up to ``timeout`` seconds for the complete trace.

        Raises OSError when the trace failed or did not finish in time; its
        ``.partial`` file is then kept.
        """
        writer = self._writer
        if writer is None:
            return None
        writer.request_stop()
        finished = writer.wait(timeout)
        if finished and self._result_reported:
            return writer.final_path  # already reported; nothing new to raise
        if not finished:
            raise OSError("Diagnostic trace is still being written; the .partial file is kept.")
        self._result_reported = True
        status = writer.status()
        if status["state"] == FAILED or status["error_type"] is not None:
            raise OSError(f"Diagnostic trace writer failed ({status['error_type']}).")
        return writer.final_path
