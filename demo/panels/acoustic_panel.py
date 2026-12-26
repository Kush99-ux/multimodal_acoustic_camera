"""
demo.panels.acoustic_panel
==========================
Mode 2: 2D MUSIC Spatial Spectrum Heatmap view with angular axes and crosshair.
Upgraded with high-contrast, dual-stroke, non-aliased typography.
"""

from __future__ import annotations
from typing import Any, Dict, Optional
import cv2
import numpy as np

from demo.ui.theme import (
    FONT_BODY, FONT_HEADER, AA, BG_VISUALIZATION, BORDER,
    TEXT_SECONDARY, TEXT_MUTED, TEXT_ACCENT,
    TEXT_SUCCESS,
    ACCENT_AMBER
)
from demo.ui.widgets import draw_panel, draw_measurement_card, draw_note
from acoustic.grid import build_angular_axes


class AcousticPanel:
    """
    Renders Mode 2: 2D MUSIC Spatial Spectrum Heatmap.

    The map is drawn in CAMERA VIEW (C-23), matching Mode 1: azimuth above
    90 degrees (array -X) appears on the left, and higher elevation at the
    top. Axis limits come from the active MUSIC grid (acoustic.grid). Unlike
    the Mode 1 overlay, the vertical axis is the MUSIC grid itself, not the
    camera image, so the -6 degree overlay reference does not apply here.
    """

    def __init__(self, x: int, y: int, w: int, h: int) -> None:
        self.x = x
        self.y = y
        self.w = w
        self.h = h
        self.last_render_diagnostics = {}
        az_values, el_values = build_angular_axes()
        self.az_min, self.az_max = float(az_values[0]), float(az_values[-1])
        self.el_min, self.el_max = float(el_values[0]), float(el_values[-1])
        self.grid_size = (int(az_values.size), int(el_values.size))

    def set_layout(self, x: int, y: int, w: int, h: int) -> None:
        """Update panel position and dimensions (geometry only)."""
        self.x = x
        self.y = y
        self.w = w
        self.h = h

    def render(
        self,
        canvas: np.ndarray,
        heatmap_2d: Optional[np.ndarray],
        telemetry: Dict[str, Any],
    ) -> None:
        """Render the 2D MUSIC spatial spectrum and angular axes."""
        self.last_render_diagnostics = {
            "localization_sequence_id": telemetry.get("localization_sequence_id"),
            "heatmap_rendered": False,
            "direction_displayed": False,
            "azimuth_displayed": False,
            "elevation_displayed": False,
            "peak_level_displayed": False,
        }
        x, y, w, h = self.x, self.y, self.w, self.h
        draw_panel(canvas, x, y, w, h, title="2D MUSIC Spatial Spectrum")

        az = telemetry.get("azimuth_deg")
        el = telemetry.get("elevation_deg")
        peak_db = telemetry.get("peak_db")
        valid = bool(telemetry.get("peak_valid", False))
        direction_available = bool(telemetry.get("peak_direction_available", valid))
        localization_status = telemetry.get("localization_status", "no_audio_frame")
        localization_sequence_id = telemetry.get("localization_sequence_id")
        music_diagnostics = telemetry.get("music_diagnostics") or {}

        draw_note(
            canvas,
            f"Normalized spatial power | {self.grid_size[0]} x {self.grid_size[1]} angular grid | "
            "500-3000 Hz bands | camera view: left = azimuth > 90 deg",
            x + 20,
            y + 51,
            TEXT_SECONDARY,
        )
        card_gap = 12
        card_w = (w - 40 - 2 * card_gap) // 3
        card_y = y + 62
        angle_color = TEXT_SUCCESS if valid else TEXT_MUTED
        peak_color = TEXT_SUCCESS if valid else TEXT_MUTED
        values = (
            ("AZIMUTH", f"{az:+.1f} deg" if direction_available and az is not None else "—", angle_color if direction_available else TEXT_MUTED),
            ("ELEVATION", f"{el:+.1f} deg" if direction_available and el is not None else "—", angle_color if direction_available else TEXT_MUTED),
            ("PEAK LEVEL", f"{peak_db:.1f} dB SPL" if valid and peak_db is not None else "—", peak_color),
        )
        self.last_render_diagnostics["direction_displayed"] = bool(
            direction_available and az is not None and el is not None
        )
        self.last_render_diagnostics["azimuth_displayed"] = bool(
            direction_available and az is not None
        )
        self.last_render_diagnostics["elevation_displayed"] = bool(
            direction_available and el is not None
        )
        for index, (label, value, color) in enumerate(values):
            draw_measurement_card(canvas, x + 20 + index * (card_w + card_gap), card_y, card_w, 56, label, value, color)
        self.last_render_diagnostics["peak_level_displayed"] = bool(valid and peak_db is not None)

        # Keep the chart title above the plot and reserve space for tick labels
        # and the color scale at every panel size.
        px = x + min(110, max(82, int(w * 0.06)))
        py = y + 154
        right_margin = min(180, max(130, int(w * 0.10)))
        pw = max(100, w - (px - x) - right_margin)
        ph = max(80, h - (py - y) - 72)

        has_heatmap = heatmap_2d is not None and heatmap_2d.size > 0
        az_span = self.az_max - self.az_min
        el_span = self.el_max - self.el_min
        if has_heatmap:
            # Camera view (same orientation as the Mode 1 overlay): flip rows
            # so higher elevation is at the top, and flip columns so azimuth
            # above 90 degrees is on the left.
            h_oriented = np.fliplr(np.flipud(heatmap_2d))
            h_norm = (np.clip(h_oriented, 0.0, 1.0) * 255.0).astype(np.uint8)
            h_color = cv2.applyColorMap(h_norm, cv2.COLORMAP_INFERNO)
            h_resized = cv2.resize(h_color, (pw, ph), interpolation=cv2.INTER_LINEAR)

            canvas[py : py + ph, px : px + pw] = h_resized
            self.last_render_diagnostics["heatmap_rendered"] = True

            if direction_available and az is not None and el is not None:
                # Draw a peak marker only with the localization paired to this map.
                norm_az = (self.az_max - az) / az_span
                norm_el = (el - self.el_min) / el_span
                peak_px = int(np.clip(px + norm_az * pw, px, px + pw - 1))
                peak_py = int(np.clip(py + (1.0 - norm_el) * ph, py, py + ph - 1))
                cv2.drawMarker(canvas, (peak_px, peak_py), (255, 255, 255), cv2.MARKER_CROSS, 26, 2, AA)
                cv2.circle(canvas, (peak_px, peak_py), 14, (255, 255, 255), 2, AA)
                cv2.putText(
                    canvas,
                    f"Peak: ({az:.1f} deg, {el:.1f} deg)",
                    (peak_px + 14, peak_py - 12),
                    FONT_BODY,
                    0.48,
                    (255, 255, 255),
                    1,
                    AA,
                )
        else:
            cv2.rectangle(canvas, (px, py), (px + pw, py + ph), BG_VISUALIZATION, -1)

        status_labels = {
            "no_audio_frame": "NO NEW AUDIO FRAME",
            "audio_read_error": "AUDIO INPUT READ ERROR",
            "audio_unavailable": "AUDIO INPUT UNAVAILABLE",
            "invalid_noise_floor": "INVALID LOCALIZATION | BELOW NOISE THRESHOLD",
            "processing_error": "LOCALIZATION PROCESSING ERROR",
            "localizer_unavailable": "MUSIC LOCALIZER UNAVAILABLE",
        }
        status_text = status_labels.get(localization_status)
        if localization_status == "valid_flat_spectrum" or (
            localization_status == "valid" and music_diagnostics.get("spectrum_flat")
        ):
            status_text = "VALID RESULT | FLAT SPATIAL SPECTRUM"
        if status_text:
            if localization_sequence_id is not None:
                status_text = f"#{localization_sequence_id} {status_text}"
            cv2.putText(
                canvas,
                status_text,
                (px + 16, py + 28),
                FONT_BODY,
                0.46,
                ACCENT_AMBER,
                1,
                AA,
            )
        elif localization_status == "valid" and localization_sequence_id is not None:
            cv2.putText(
                canvas,
                f"RESULT #{localization_sequence_id}",
                (px + 16, py + 28),
                FONT_BODY,
                0.42,
                TEXT_SECONDARY,
                1,
                AA,
            )

        cv2.rectangle(canvas, (px, py), (px + pw, py + ph), BORDER, 1)

        # Draw Grid Axes Labels (camera view: azimuth decreases left -> right)
        az_ticks = [float(v) for v in np.linspace(self.az_max, self.az_min, 5)]
        for index, t_az in enumerate(az_ticks):
            frac = (self.az_max - t_az) / az_span
            tx = int(px + frac * pw)
            cv2.line(canvas, (tx, py + ph), (tx, py + ph + 6), TEXT_MUTED, 1, AA)
            offset_x = 16 if index == 0 else (42 if index == len(az_ticks) - 1 else 32)
            cv2.putText(canvas, f"{t_az:.1f} deg", (tx - offset_x, py + ph + 24), FONT_BODY, 0.46, TEXT_SECONDARY, 1, AA)
        cv2.putText(canvas, "Azimuth Angle (theta)", (px + pw // 2 - 95, py + ph + 50), FONT_HEADER, 0.52, TEXT_ACCENT, 2, AA)

        el_ticks = [round(float(v), 2) for v in np.linspace(self.el_max, self.el_min, 5)]
        for t_el in el_ticks:
            frac = (self.el_max - t_el) / el_span
            ty = int(py + frac * ph)
            cv2.line(canvas, (px - 6, ty), (px, ty), TEXT_MUTED, 1, AA)
            cv2.putText(canvas, f"{t_el:+.1f} deg", (px - 82, ty + 5), FONT_BODY, 0.46, TEXT_SECONDARY, 1, AA)
        cv2.putText(canvas, "Elevation (phi)", (px - 82, py - 14), FONT_HEADER, 0.50, TEXT_ACCENT, 2, AA)

        # Colorbar
        cb_x = px + pw + 32
        cb_w = 18
        cb_h = ph
        cv2.rectangle(canvas, (cb_x, py), (cb_x + cb_w, py + cb_h), BORDER, 1)
        grad = np.linspace(255, 0, cb_h, dtype=np.uint8)[:, None]
        grad_color = cv2.applyColorMap(grad, cv2.COLORMAP_INFERNO)
        grad_resized = cv2.resize(grad_color, (cb_w, cb_h))
        canvas[py : py + cb_h, cb_x : cb_x + cb_w] = grad_resized
        cv2.putText(canvas, "1.0", (cb_x + 24, py + 14), FONT_BODY, 0.44, TEXT_SECONDARY, 1, AA)
        cv2.putText(canvas, "0.5", (cb_x + 24, py + cb_h // 2 + 5), FONT_BODY, 0.44, TEXT_SECONDARY, 1, AA)
        cv2.putText(canvas, "0.0", (cb_x + 24, py + cb_h), FONT_BODY, 0.44, TEXT_SECONDARY, 1, AA)
        cv2.putText(canvas, "Power (Norm)", (cb_x - 28, py - 14), FONT_HEADER, 0.46, TEXT_MUTED, 1, AA)
