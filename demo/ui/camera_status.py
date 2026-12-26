"""
demo.ui.camera_status
=====================

Human-readable camera lifecycle text for the header and camera panels.

Every message is derived from the camera supervisor's actual state
(telemetry fields ``camera_lifecycle_*`` / ``camera_retry_*`` published by
vision.camera_supervisor). Nothing claims a retry that is not scheduled or
running.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple


def _attempt_text(telemetry: Dict[str, Any]) -> str:
    attempt = int(telemetry.get("camera_retry_attempt") or 0)
    maximum = int(telemetry.get("camera_retry_max_attempts") or 0)
    return f"{attempt}/{maximum}" if maximum else str(attempt)


def _retry_in_text(telemetry: Dict[str, Any]) -> Optional[str]:
    retry_in = telemetry.get("camera_retry_in_s")
    if retry_in is None:
        return None
    return f"{max(0, int(round(float(retry_in))))}s"


def camera_button_text(
    telemetry: Dict[str, Any],
    label: str,
    simulate: bool = False,
) -> Tuple[str, str]:
    """
    Return (text, tone) for the header camera button.

    tone is "online", "busy" or "error".
    """
    if simulate:
        return f"[V] CAMERA: {label}", "online"
    state = telemetry.get("camera_lifecycle_state")
    attempt = int(telemetry.get("camera_retry_attempt") or 0)
    if state == "online":
        return f"[V] CAMERA: {label}", "online"
    if state == "connecting":
        if attempt:
            return f"[T] RETRYING {label} {_attempt_text(telemetry)}", "busy"
        return f"[V] CONNECTING {label}", "busy"
    if state == "retrying":
        retry_in = _retry_in_text(telemetry)
        suffix = f" IN {retry_in}" if retry_in else ""
        return f"[T] RETRY {label} {_attempt_text(telemetry)}{suffix}", "busy"
    if state == "failed":
        return f"[T] {label} FAILED | [V] SWITCH", "error"
    return f"[V] CAMERA: {label} OFFLINE", "error"


def camera_view_message(telemetry: Dict[str, Any]) -> Tuple[str, str]:
    """Return (heading, secondary) for a camera view without a frame."""
    state = telemetry.get("camera_lifecycle_state")
    name = telemetry.get("camera_lifecycle_source_name") or "camera"
    error = telemetry.get("camera_lifecycle_error_type")
    attempt = int(telemetry.get("camera_retry_attempt") or 0)
    if state == "connecting":
        if attempt:
            return "Camera reconnecting", f"Retry {_attempt_text(telemetry)} for {name} in progress"
        return "Camera connecting", f"Opening {name}"
    if state == "retrying":
        retry_in = _retry_in_text(telemetry) or "0s"
        reason = f" after {error}" if error else ""
        return "Camera unavailable", f"Retry {_attempt_text(telemetry)} for {name} in {retry_in}{reason}"
    if state == "failed":
        return "Camera unavailable", f"Retries exhausted for {name}; press T to retry or V to switch"
    if state == "online":
        return "Waiting for camera frame", f"{name} connected"
    return "Camera unavailable", "No camera source is active; press V to select a source"


def camera_status_line(telemetry: Dict[str, Any]) -> str:
    """Short status for panel footers."""
    if bool(telemetry.get("camera_connected", False)):
        return "Camera connected"
    state = telemetry.get("camera_lifecycle_state")
    if state == "connecting":
        attempt = int(telemetry.get("camera_retry_attempt") or 0)
        return (
            f"Camera reconnecting (retry {_attempt_text(telemetry)})"
            if attempt else "Camera connecting"
        )
    if state == "retrying":
        retry_in = _retry_in_text(telemetry) or "0s"
        return f"Camera unavailable | retry {_attempt_text(telemetry)} in {retry_in}"
    if state == "failed":
        return "Camera unavailable | retries exhausted (T to retry)"
    return "Camera unavailable"
