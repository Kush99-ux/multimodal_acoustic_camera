"""
demo.core.logger
================
Snapshot and session telemetry data logger for the Professor Demo.
Saves structured JSON and representative images to scratch/demo_results/.
Includes robust serialization for NumPy scalar types and arrays.

Sessions [R] are streamed to a JSON Lines file by a background writer; see
demo.recording.jsonl_writer for the states and the ``.partial`` convention.
"""

from __future__ import annotations
import json
import math
import os
import time
from datetime import datetime
from typing import Any, Dict, Optional, Tuple
import cv2
import numpy as np

from demo.recording.atomic_files import write_bytes, write_json
from demo.recording.jsonl_writer import JsonlWriter
from demo.recording.session_reader import SESSION_SCHEMA_VERSION


def to_json_serializable(obj: Any) -> Any:
    """Recursively convert NumPy data types and collections into standard JSON types."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, (np.floating, float)):
        return float(obj)
    elif isinstance(obj, (np.integer, int)):
        return int(obj)
    elif isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    elif isinstance(obj, dict):
        return {str(k): to_json_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [to_json_serializable(item) for item in obj]
    elif hasattr(obj, "tolist"):
        return obj.tolist()
    return obj


class NumpyJSONEncoder(json.JSONEncoder):
    """JSONEncoder subclass that handles NumPy scalar types and ndarrays."""

    def default(self, obj: Any) -> Any:
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.floating, float)):
            return float(obj)
        elif isinstance(obj, (np.integer, int)):
            return int(obj)
        elif isinstance(obj, (np.bool_, bool)):
            return bool(obj)
        elif hasattr(obj, "tolist"):
            return obj.tolist()
        return super().default(obj)


def _finite(obj: Any) -> Any:
    """Replace NaN/inf with None: JSON has no representation for them."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {key: _finite(value) for key, value in obj.items()}
    if isinstance(obj, list):
        return [_finite(item) for item in obj]
    return obj


def write_jpeg(path: str, image: np.ndarray, *, replace: bool = True) -> None:
    """Encode and publish an image, raising if either step fails."""
    encoded, buffer = cv2.imencode(".jpg", image)
    if not encoded:
        raise OSError("JPEG encoding failed.")
    write_bytes(path, buffer.tobytes(), replace=replace)


class DemoLogger:
    """
    Manages snapshot captures and continuous session recording.

    ``record_frame`` is called by the composer thread and never waits for the
    disk. ``start_session`` and ``stop_session`` are called by the GUI and
    return immediately; completion is reported by ``poll_session_result``.
    """

    def __init__(
        self,
        output_dir: str = "scratch/demo_results",
        session_queue_capacity: int = 1024,
        session_max_bytes: Optional[int] = None,
    ) -> None:
        self.output_dir = os.path.abspath(output_dir)
        os.makedirs(self.output_dir, exist_ok=True)
        self.session_queue_capacity = int(session_queue_capacity)
        self.session_max_bytes = session_max_bytes
        self.session_start_time: float = 0.0
        self.last_snapshot_image_error: Optional[str] = None
        self._session: Optional[JsonlWriter] = None
        self._result_reported = True
        self._drop_reported = True

    # ------------------------------------------------------------------
    # Snapshots
    # ------------------------------------------------------------------

    def save_snapshot(
        self,
        frame_image: Optional[np.ndarray],
        telemetry: Dict[str, Any],
    ) -> str:
        """
        Save a single timestamped snapshot with JSON metadata and optional JPG.

        ``image_path`` is recorded only for an image that was really written;
        otherwise ``last_snapshot_image_error`` names the failure.
        """
        now_str = datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")
        base_name = f"snapshot_{now_str}"
        json_path = os.path.join(self.output_dir, f"{base_name}.json")
        img_path = os.path.join(self.output_dir, f"{base_name}.jpg")

        saved_img = False
        self.last_snapshot_image_error = None
        if frame_image is not None and frame_image.size > 0:
            try:
                write_jpeg(img_path, frame_image, replace=False)
                saved_img = True
            except Exception as e:
                self.last_snapshot_image_error = type(e).__name__
                print(f"[DemoLogger] Warning: Failed to save snapshot image: {type(e).__name__}")

        payload = {
            "record_type": "snapshot",
            "saved_at": datetime.now().isoformat(),
            "image_path": img_path if saved_img else None,
            "telemetry": to_json_serializable(telemetry),
        }
        write_json(json_path, payload, cls=NumpyJSONEncoder, replace=False)

        print(f"[DemoLogger] Snapshot saved to {json_path}")
        return json_path

    # ------------------------------------------------------------------
    # Session recording (C-15)
    # ------------------------------------------------------------------

    @property
    def recording_session(self) -> bool:
        """True while new records are accepted."""
        return self._session is not None and self._session.accepting

    def start_session(self) -> str:
        """Begin a recording and return the name it will have when complete."""
        if self._session is not None and not self._session.finished:
            if self._session.accepting:
                return self._session.final_path
            raise RuntimeError("The previous recording is still being finalized.")
        started = time.perf_counter()
        now = datetime.now()
        path = os.path.join(
            self.output_dir, f"session_{now.strftime('%Y-%m-%d_%H-%M-%S_%f')}.jsonl"
        )

        def footer(status: Dict[str, Any]) -> Dict[str, Any]:
            return {
                "record_type": "session_footer",
                "complete": True,
                "duration_seconds": round(time.perf_counter() - started, 3),
                **{key: status[key] for key in (
                    "stop_reason", "record_count", "dropped_record_count",
                    "conversion_error_count", "discarded_at_stop_count",
                )},
            }

        self.session_start_time = started
        self._result_reported = self._drop_reported = False
        self._session = JsonlWriter(
            path,
            header={
                "record_type": "session_header",
                "schema_version": SESSION_SCHEMA_VERSION,
                "recorded_at": now.isoformat(),
            },
            footer=footer,
            convert=self._session_row,
            capacity=self.session_queue_capacity,
            max_bytes=self.session_max_bytes,
            thread_name="SessionRecordingWriter",
        )
        return path

    @staticmethod
    def _session_row(item: Tuple[float, Dict[str, Any]]) -> Dict[str, Any]:
        """Convert one queued record (runs on the writer thread)."""
        elapsed, telemetry = item
        return {
            "record_type": "frame",
            "elapsed_s": round(elapsed, 4),
            "telemetry": _finite(to_json_serializable(telemetry)),
        }

    def record_frame(self, telemetry: Dict[str, Any]) -> bool:
        """Queue one telemetry record; never blocks. False if not recorded."""
        session = self._session
        if session is None:
            return False
        return session.put((time.perf_counter() - self.session_start_time, dict(telemetry)))

    def stop_session(self, reason: str = "user") -> Optional[str]:
        """Request finalization and return at once; None if not recording."""
        if not self.recording_session:
            return None
        session = self._session
        session.request_stop(reason)
        return session.final_path

    def session_status(self) -> Dict[str, Any]:
        """State of the current or most recent recording ("idle" before the first)."""
        if self._session is None:
            return {"state": "idle"}
        return self._session.status()

    def poll_session_result(self) -> Optional[Dict[str, Any]]:
        """Return the final status once, after the recording was saved or failed."""
        if self._session is None or self._result_reported or not self._session.finished:
            return None
        self._result_reported = True
        return self._session.status()

    def poll_session_drop(self) -> bool:
        """True once per recording, when the first record has been dropped."""
        if self._session is None or self._drop_reported:
            return False
        if not self._session.status()["dropped_record_count"]:
            return False
        self._drop_reported = True
        return True

    def close_session(self, timeout: float = 5.0) -> Optional[Dict[str, Any]]:
        """
        Finalize within ``timeout`` at application exit.

        Returns the status, or None when no recording was open. If the state
        is still "finalizing", the ``.partial`` file stays for recovery.
        """
        session = self._session
        if session is None or (session.finished and self._result_reported):
            return None
        session.request_stop("shutdown")
        session.wait(timeout)
        status = session.status()
        if session.finished:
            self._result_reported = True
        return status
