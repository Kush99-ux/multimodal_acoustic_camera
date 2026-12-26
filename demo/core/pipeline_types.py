"""
demo.core.pipeline_types
========================
Immutable values exchanged between the pipeline threads (C-02).

Identity
--------
* A camera frame is identified by ``FrameKey(source_id, generation,
  frame_id)``. The frame ID alone restarts with every new camera.
* An acoustic result is identified by its localization sequence ID.
* A vision result carries the key of the exact frame it was computed from.

All times are host ``time.perf_counter()`` values. Camera and audio
timestamps are kept separately and are never merged.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any, Mapping, NamedTuple, Optional, Tuple

import numpy as np


def freeze_mapping(values: Mapping[str, Any]) -> Mapping[str, Any]:
    """Read-only view over a private copy (dict(...) of it is writable)."""
    return MappingProxyType(dict(values))


class FrameKey(NamedTuple):
    source_id: Optional[str]
    generation: int
    frame_id: int


@dataclass(frozen=True)
class CameraUpdate:
    """Newest camera frame, or the reason why there is none."""

    key: Optional[FrameKey] = None
    frame: Optional[np.ndarray] = None
    timestamp: Optional[float] = None
    # Committed (camera, generation) pair, used only for currency checks.
    camera: Any = None
    generation: Optional[int] = None
    error_type: Optional[str] = None
    retrieval_duration_ms: float = 0.0
    reader_diagnostics: Mapping[str, Any] = field(default_factory=dict)
    # Bounded (key, timestamp) history of this generation, oldest first.
    recent: Tuple[Tuple[FrameKey, float], ...] = ()

    @property
    def available(self) -> bool:
        return self.key is not None and self.frame is not None


@dataclass(frozen=True)
class AcousticOutcome:
    """
    One completed acoustic outcome: valid, noise-gated, flat or failed.

    A read timeout is not an outcome, so it never replaces one.
    """

    telemetry: Mapping[str, Any]
    heatmap: Optional[np.ndarray]
    sequence_id: Optional[int]
    audio_timestamp: Optional[float]
    completed_at: float

    @property
    def has_direction(self) -> bool:
        return bool(self.telemetry.get("peak_direction_available"))


@dataclass(frozen=True)
class AcousticState:
    """Latest acoustic iteration plus the latest outcome and short history."""

    iteration_telemetry: Mapping[str, Any]
    outcome: Optional[AcousticOutcome] = None
    history: Tuple[AcousticOutcome, ...] = ()
    # Audio window of ``outcome`` (for the optional channel diagnostics).
    raw_audio: Optional[np.ndarray] = None


@dataclass(frozen=True)
class VisionUpdate:
    """YOLO result bound to the exact frame it was computed from."""

    key: FrameKey
    frame: np.ndarray
    camera_timestamp: float
    inference_id: int
    started_at: float
    completed_at: float
    detections: Tuple[Any, ...] = ()
    error_type: Optional[str] = None
    camera: Any = None
    generation: Optional[int] = None

    @property
    def duration_ms(self) -> float:
        return (self.completed_at - self.started_at) * 1000.0


@dataclass(frozen=True)
class PipelineSnapshot:
    """
    Everything one GUI render needs, published as one object.

    ``telemetry``       newest acoustic result and newest camera frame
                        (modes 2 and 4-8, trials, rates).
    ``view_telemetry``  the acoustic result and camera frame that are drawn
                        together in ``overlay`` (modes 1 and 3).
    """

    snapshot_id: int
    timestamp: float
    telemetry: Mapping[str, Any]
    view_telemetry: Mapping[str, Any]
    frame: Optional[np.ndarray] = None
    overlay: Optional[np.ndarray] = None
    heatmap: Optional[np.ndarray] = None
    view_key: Optional[FrameKey] = None
    acoustic: Optional[AcousticOutcome] = None
    view_acoustic: Optional[AcousticOutcome] = None
    vision: Optional[VisionUpdate] = None

    def without_camera(self, lifecycle: Mapping[str, Any]) -> "PipelineSnapshot":
        """Drop every camera-derived value; keep the acoustic result."""
        telemetry = dict(self.telemetry)
        telemetry.update(
            camera_connected=False,
            camera_status="camera_unavailable",
            camera_frame_id=0,
            camera_timestamp=0.0,
            camera_frame_age_ms=None,
            camera_source_id=None,
            camera_generation_id=None,
            camera_fov_h_deg=None,
            camera_fov_v_deg=None,
            camera_fov_status="no_camera",
            sync_delta_ms=None,
            synchronized=False,
            sync_status="sync_unavailable",
            sync_unavailable_reason="camera_unavailable",
            heatmap_overlay_rendered=False,
            view_mode="none",
            view_camera_source_id=None,
            view_camera_generation_id=None,
            view_camera_frame_id=None,
            view_result_sequence_id=None,
            view_pair_delta_ms=None,
        )
        if telemetry.get("yolo_enabled", True):
            telemetry.update(
                yolo_object="NONE", yolo_confidence=0.0, yolo_status="no_camera",
            )
        telemetry.update(
            yolo_box=None, yolo_center=None,
            vision_inference_id=None, vision_camera_frame_id=None,
            vision_result_age_ms=None,
        )
        telemetry.update(lifecycle)
        frozen = freeze_mapping(telemetry)
        return replace(
            self,
            telemetry=frozen,
            view_telemetry=frozen,
            frame=None,
            overlay=None,
            view_key=None,
            view_acoustic=None,
            vision=None,
        )
