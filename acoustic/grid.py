"""
acoustic.grid
=============

Single definition of the active MUSIC angular search grid.

Both the steering-vector factory (acoustic.steering) and the image
projection of the resulting heatmap (fusion.visualization) use this
module, so the grid extent is defined in exactly one place.

The grid is configured by config.settings:

    CAMERA_FOV_H, CAMERA_FOV_V              angular extent (degrees)
    ACOUSTIC_GRID_AZIMUTH_CENTER_DEG        azimuth centre (broadside = 90)
    ACOUSTIC_GRID_ELEVATION_CENTER_DEG      elevation centre
    ACOUSTIC_GRID_STEP_DEG                  grid step

Heatmaps produced by MusicLocalizer have shape (len(elevation), len(azimuth)):
row 0 is the lowest elevation and column 0 is the lowest azimuth.
"""

from __future__ import annotations

import numpy as np

from config.settings import (
    CAMERA_FOV_H,
    CAMERA_FOV_V,
    ACOUSTIC_GRID_AZIMUTH_CENTER_DEG,
    ACOUSTIC_GRID_ELEVATION_CENTER_DEG,
    ACOUSTIC_GRID_STEP_DEG,
)


def build_angular_axes(
    fov_h_deg: float = CAMERA_FOV_H,
    fov_v_deg: float = CAMERA_FOV_V,
    azimuth_center_deg: float = ACOUSTIC_GRID_AZIMUTH_CENTER_DEG,
    elevation_center_deg: float = ACOUSTIC_GRID_ELEVATION_CENTER_DEG,
    step_deg: float = ACOUSTIC_GRID_STEP_DEG,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Return the (azimuth_values, elevation_values) axes in degrees.

    The construction is identical to the one previously inlined in
    acoustic.steering.SteeringFactory:

        np.arange(center - fov / 2, center + fov / 2 + step, step)
    """

    fov_h = float(fov_h_deg)
    fov_v = float(fov_v_deg)
    step = float(step_deg)
    if fov_h <= 0.0 or fov_v <= 0.0:
        raise ValueError("Grid field of view must be positive.")
    if step <= 0.0:
        raise ValueError("Grid step must be positive.")

    az_center = float(azimuth_center_deg)
    el_center = float(elevation_center_deg)

    azimuth_values = np.arange(
        az_center - fov_h / 2.0,
        az_center + fov_h / 2.0 + step,
        step,
        dtype=np.float64,
    )
    elevation_values = np.arange(
        el_center - fov_v / 2.0,
        el_center + fov_v / 2.0 + step,
        step,
        dtype=np.float64,
    )
    return azimuth_values, elevation_values
