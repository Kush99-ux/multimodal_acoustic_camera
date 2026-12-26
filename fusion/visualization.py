"""
fusion.visualization
====================

Acoustic-to-camera visualization.

Projection:
    MUSIC direction (azimuth, elevation)
             ↓
        camera FOV (centered at az=90, el=-6; the latter is empirical)
             ↓
           pixels

This renders the REAL 2D MUSIC pseudo-spectrum heatmap overlaid on the camera
feed along with the acoustic peak crosshair marker.

Camera Orientation:
The ESP32-CAM is outward-facing. By default, no horizontal mirror flip is applied
(`mirror_camera=False`), maintaining 1:1 physical consistency between visual
and acoustic azimuth:
    - azimuth > 90°   -> image Left   (u < width/2)
    - azimuth < 90°   -> image Right  (u > width/2)
    - elevation > -6° -> image Top    (v < height/2)
    - elevation < -6° -> image Bottom (v > height/2)

Author: Kush Sahu
Project: Real-Time Multimodal Acoustic Camera
"""

from __future__ import annotations

import cv2
import numpy as np

from typing import Optional

from acoustic.grid import build_angular_axes
from config.settings import (
    CAMERA_FOV_H,
    CAMERA_FOV_V,
    MIRROR_CAMERA,
    HEATMAP_ALPHA,
    ACOUSTIC_OVERLAY_AZIMUTH_CENTER_DEG,
    ACOUSTIC_OVERLAY_ELEVATION_CENTER_DEG,
)
from fusion.models import MultimodalResult


class AcousticHeatmapVisualizer:
    """
    Overlays the true 2D MUSIC acoustic heatmap and peak marker onto camera frames.
    """

    def __init__(
        self,
        alpha: float = HEATMAP_ALPHA,
        horizontal_fov_deg: float = CAMERA_FOV_H,
        vertical_fov_deg: float = CAMERA_FOV_V,
        marker_size: int = 40,
        mirror_camera: bool = MIRROR_CAMERA,
        colormap: int = cv2.COLORMAP_INFERNO,
        diagnostic: bool = False,
        azimuth_center: float = ACOUSTIC_OVERLAY_AZIMUTH_CENTER_DEG,
        elevation_center: float = ACOUSTIC_OVERLAY_ELEVATION_CENTER_DEG,
    ) -> None:

        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be between 0 and 1.")
        if horizontal_fov_deg <= 0 or vertical_fov_deg <= 0:
            raise ValueError("Camera FOV must be positive.")

        self.alpha = float(alpha)
        self.horizontal_fov_deg = float(horizontal_fov_deg)
        self.vertical_fov_deg = float(vertical_fov_deg)
        self.marker_size = int(marker_size)
        self.mirror_camera = bool(mirror_camera)
        self.colormap = int(colormap)
        self.diagnostic = bool(diagnostic)

        self.azimuth_center = float(azimuth_center)
        self.elevation_center = float(elevation_center)
        self._pixel_angle_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}

    # --------------------------------------------------------
    # Angles -> camera pixels
    # --------------------------------------------------------

    def angle_to_image(
        self,
        azimuth_deg: float,
        elevation_deg: float,
        width: int,
        height: int,
    ) -> tuple[int, int]:
        """
        Convert angular direction (azimuth, elevation in degrees) to pixel coordinates.

        Physical alignment (outward-facing camera, no mirror):
          - Azimuth > 90° (-X) -> Camera Left (x_norm < 0.5 -> u < width/2)
          - Azimuth < 90° (+X) -> Camera Right (x_norm > 0.5 -> u > width/2)
          - Elevation > 0° -> Up (y_norm > 0.5 -> v < height/2)
          - Elevation < 0° -> Down (y_norm < 0.5 -> v > height/2)
        """
        az_min = self.azimuth_center - (self.horizontal_fov_deg / 2.0)
        az_max = self.azimuth_center + (self.horizontal_fov_deg / 2.0)

        el_min = self.elevation_center - (self.vertical_fov_deg / 2.0)
        el_max = self.elevation_center + (self.vertical_fov_deg / 2.0)

        x_norm = (az_max - azimuth_deg) / (az_max - az_min)
        y_norm = (elevation_deg - el_min) / (el_max - el_min)

        u = int(x_norm * width)
        v = int((1.0 - y_norm) * height)

        return (
            int(np.clip(u, 0, width - 1)),
            int(np.clip(v, 0, height - 1)),
        )

    # --------------------------------------------------------
    # Heatmap -> camera pixels (same mapping as angle_to_image)
    # --------------------------------------------------------

    def _pixel_angles(self, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
        """
        Return the azimuth of every pixel column and the elevation of every
        pixel row at the pixel centre, using the inverse of angle_to_image.
        """
        key = (int(width), int(height))
        cached = self._pixel_angle_cache.get(key)
        if cached is not None:
            return cached

        az_min = self.azimuth_center - (self.horizontal_fov_deg / 2.0)
        az_max = self.azimuth_center + (self.horizontal_fov_deg / 2.0)
        el_min = self.elevation_center - (self.vertical_fov_deg / 2.0)
        el_max = self.elevation_center + (self.vertical_fov_deg / 2.0)

        # angle_to_image: u = int(x_norm * width), x_norm = (az_max - az) / range
        x_norm = (np.arange(width, dtype=np.float64) + 0.5) / float(width)
        column_azimuth = az_max - x_norm * (az_max - az_min)
        # angle_to_image: v = int((1 - y_norm) * height), y_norm = (el - el_min) / range
        y_norm = 1.0 - (np.arange(height, dtype=np.float64) + 0.5) / float(height)
        row_elevation = el_min + y_norm * (el_max - el_min)

        self._pixel_angle_cache[key] = (column_azimuth, row_elevation)
        return column_azimuth, row_elevation

    def heatmap_to_image(
        self,
        heatmap: np.ndarray,
        width: int,
        height: int,
        az_values: Optional[np.ndarray] = None,
        el_values: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Resample a MUSIC heatmap into camera-image space.

        Every pixel is mapped to (azimuth, elevation) with the inverse of
        angle_to_image(), so the heatmap and the peak marker share one
        projection. Pixels whose direction lies outside the MUSIC grid are
        returned as NaN (no acoustic data) rather than being painted.

        Parameters
        ----------
        heatmap :
            Array of shape (len(el_values), len(az_values)); row 0 is the
            lowest elevation and column 0 the lowest azimuth.
        az_values, el_values :
            Grid axes in degrees. When omitted, the configured active grid
            from acoustic.grid is used.

        Returns
        -------
        numpy.ndarray
            float32 array of shape (height, width).
        """
        if width <= 0 or height <= 0:
            raise ValueError("width and height must be positive.")
        values = np.asarray(heatmap, dtype=np.float32)
        if values.ndim != 2:
            raise ValueError("heatmap must be 2-dimensional.")

        if az_values is None or el_values is None:
            default_az, default_el = build_angular_axes()
            az_values = default_az if az_values is None else az_values
            el_values = default_el if el_values is None else el_values
        az_axis = np.asarray(az_values, dtype=np.float64)
        el_axis = np.asarray(el_values, dtype=np.float64)
        if values.shape != (el_axis.size, az_axis.size):
            raise ValueError(
                f"heatmap shape {values.shape} does not match grid axes "
                f"({el_axis.size}, {az_axis.size})."
            )
        if az_axis.size < 2 or el_axis.size < 2:
            raise ValueError("Grid axes need at least two values each.")
        az_step = float(az_axis[1] - az_axis[0])
        el_step = float(el_axis[1] - el_axis[0])
        if az_step <= 0.0 or el_step <= 0.0:
            raise ValueError("Grid axes must be strictly increasing.")

        column_azimuth, row_elevation = self._pixel_angles(width, height)
        grid_column = (column_azimuth - az_axis[0]) / az_step
        grid_row = (row_elevation - el_axis[0]) / el_step

        map_x = np.broadcast_to(
            grid_column.astype(np.float32)[None, :], (height, width)
        ).copy()
        map_y = np.broadcast_to(
            grid_row.astype(np.float32)[:, None], (height, width)
        ).copy()

        projected = cv2.remap(
            values,
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0.0,
        )
        outside = (
            (map_x < 0.0)
            | (map_x > float(az_axis.size - 1))
            | (map_y < 0.0)
            | (map_y > float(el_axis.size - 1))
        )
        projected[outside] = np.nan
        return projected

    # --------------------------------------------------------
    # Render
    # --------------------------------------------------------

    def render(
        self,
        image: np.ndarray,
        result: MultimodalResult,
    ) -> np.ndarray:
        """
        Render the real 2-D MUSIC acoustic heatmap and peak crosshair onto the camera image.
        """
        if image is None:
            raise ValueError("image cannot be None.")
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("image must be BGR with shape (H, W, 3).")

        # ESP32-CAM is outward-facing; keep unflipped unless explicitly requested.
        output = cv2.flip(image, 1) if self.mirror_camera else image.copy()

        localization = result.acoustic.localization
        if localization is None or not localization.valid:
            return output

        height, width = output.shape[:2]

        azimuth = float(result.acoustic.metadata.get("azimuth_deg", 90.0))
        elevation = float(result.acoustic.metadata.get("elevation_deg", 0.0))
        center = self.angle_to_image(azimuth, elevation, width, height)
        confidence = float(np.clip(localization.confidence, 0.0, 1.0))

        if self.diagnostic:
            print("MUSIC PEAK")
            print("-----------")
            print(f"azimuth   : {azimuth:+.1f} deg")
            print(f"elevation : {elevation:+.1f} deg")
            print(f"confidence: {confidence:.3f}")
            print("CAMERA PROJECTION")
            print("-----------------")
            print(f"pixel x   : {center[0]}")
            print(f"pixel y   : {center[1]}")
            print(f"mirrored  : {self.mirror_camera}")

        # --- Overlay Real 2D MUSIC Heatmap ---
        raw_heatmap = result.acoustic_heatmap
        if raw_heatmap is None and "heatmap" in result.acoustic.metadata:
            raw_heatmap = result.acoustic.metadata["heatmap"]

        if raw_heatmap is not None and np.any(raw_heatmap > 0):
            # Resample through the same projection as the peak marker
            # (angle_to_image), so heatmap and marker cannot disagree.
            projected = self.heatmap_to_image(raw_heatmap, width, height)
            coverage = np.isfinite(projected)
            heatmap_u8 = (
                np.clip(np.nan_to_num(projected, nan=0.0), 0.0, 1.0) * 255.0
            ).astype(np.uint8)
            colored_heatmap = cv2.applyColorMap(heatmap_u8, self.colormap)

            # Blend with camera image only where the MUSIC grid has data.
            blended = cv2.addWeighted(
                output,
                1.0 - self.alpha,
                colored_heatmap,
                self.alpha,
                0.0,
            )
            output[coverage] = blended[coverage]

        # --- Draw Peak Direction Crosshair ---
        if confidence > 0.0:
            cv2.drawMarker(
                output,
                center,
                (0, 0, 255),
                cv2.MARKER_CROSS,
                self.marker_size,
                3,
                cv2.LINE_AA,
            )

        return output
