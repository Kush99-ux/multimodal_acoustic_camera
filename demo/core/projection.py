"""
demo.core.projection
====================
Camera field of view used to draw acoustic directions on an image (C-32).

The projection is chosen from the source of the frame that is displayed. It is
independent of the MUSIC search grid, which never changes with the camera. The
azimuth/elevation reference (including the empirical -6 degrees) is the same
for every source.

Status values:
    configured     the source has its own FOV in CAMERA_FOV_BY_SOURCE
    unconfigured   no FOV was measured for the source; the default projection
                   is used and must not be read as a calibrated position
    no_camera      there is no displayed frame
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, Mapping, Optional, Tuple

CONFIGURED = "configured"
UNCONFIGURED = "unconfigured"
NO_CAMERA = "no_camera"

# Telemetry values when no frame is displayed.
EMPTY_FOV_FIELDS = {
    "camera_fov_h_deg": None, "camera_fov_v_deg": None, "camera_fov_status": NO_CAMERA,
}


def _validated(source_id: str, fov: Any) -> Tuple[float, float]:
    try:
        horizontal, vertical = (float(value) for value in fov)
    except (TypeError, ValueError):
        raise ValueError(f"FOV of camera '{source_id}' must be (horizontal, vertical) degrees.") from None
    if not all(math.isfinite(value) and 0.0 < value < 180.0 for value in (horizontal, vertical)):
        raise ValueError(f"FOV of camera '{source_id}' must be between 0 and 180 degrees.")
    return horizontal, vertical


class ProjectionSelector:
    """Return the visualizer (projection) for a camera source."""

    def __init__(
        self,
        default: Any,
        default_fov: Tuple[float, float],
        fov_by_source: Mapping[str, Optional[Tuple[float, float]]],
        factory: Callable[[float, float], Any],
    ) -> None:
        self._default = default
        self._default_fov = _validated("default", default_fov)
        self._by_source: Dict[str, Tuple[Any, Tuple[float, float]]] = {}
        for source_id, fov in fov_by_source.items():
            if fov is None:
                continue
            fov = _validated(source_id, fov)
            visualizer = default if fov == self._default_fov else factory(*fov)
            self._by_source[source_id] = (visualizer, fov)

    def select(self, source_id: Optional[str]) -> Tuple[Any, Dict[str, Any]]:
        """(visualizer, telemetry fields) for the displayed frame's source."""
        if source_id is None:
            return self._default, dict(EMPTY_FOV_FIELDS)
        visualizer, fov = self._by_source.get(source_id, (self._default, self._default_fov))
        return visualizer, {
            "camera_fov_h_deg": fov[0],
            "camera_fov_v_deg": fov[1],
            "camera_fov_status": CONFIGURED if source_id in self._by_source else UNCONFIGURED,
        }
