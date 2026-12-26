"""
demo.panels.multimodal_panel
============================
Mode 1: Real-time fused camera feed with acoustic heatmap overlay,
YOLO11n-seg instance segmentation, and interactive ground-truth click.
Upgraded with high-contrast, dual-stroke, non-aliased typography.
"""

from __future__ import annotations
from typing import Any, Dict, Optional, Tuple
import cv2
import numpy as np

from demo.ui.theme import (
    FONT_BODY, AA, BG_VISUALIZATION, BORDER_ON_DARK,
    TEXT_SECONDARY, TEXT_ON_DARK, TEXT_SECONDARY_ON_DARK, TEXT_MUTED_ON_DARK,
    ACCENT_CYAN, ACCENT_GREEN, ACCENT_RED,
    RADIUS_CARD, RADIUS_BUTTON, SPACE_MD, SPACE_LG
)
from demo.ui.camera_status import camera_status_line, camera_view_message
from demo.ui.widgets import (
    draw_button,
    draw_measurement_card,
    draw_mode_title,
    draw_note,
    draw_rounded_rect,
    rounded_rect_contains,
)


class MultimodalPanel:
    """Renders Mode 1: Live Multimodal Camera & Heatmap Fusion."""

    def __init__(self, x: int, y: int, w: int, h: int) -> None:
        self.x = x
        self.y = y
        self.w = w
        self.h = h
        self.last_render_diagnostics = {}

        self.preserve_aspect = True
        self._source_size = (640, 480)
        self.set_layout(x, y, w, h, preserve_aspect=True)

    def set_layout(self, x: int, y: int, w: int, h: int, preserve_aspect: bool = False) -> None:
        """Update panel position and recalculate viewport & button geometry."""
        self.x = x
        self.y = y
        self.w = w
        self.h = h

        self.vid_x = self.x + SPACE_LG
        self.vid_y = self.y + 62
        self.vid_w = max(1, self.w - 2 * SPACE_LG)
        self.vid_h = max(1, self.h - 184)
        self.preserve_aspect = preserve_aspect
        self._image_rect = self._fit_image_rect(*self._source_size)

        self.btn_yolo_w = 128
        self.btn_yolo_h = 28
        self.btn_yolo_x = self.x + self.w - self.btn_yolo_w - 16
        self.btn_yolo_y = self.y + 10
        self.cards_y = self.y + self.h - 110
        self.status_y = self.y + self.h - SPACE_MD

    def _fit_image_rect(self, source_w: int, source_h: int) -> Tuple[int, int, int, int]:
        """Return the displayed image bounds, letterboxing only when requested."""
        self._source_size = (source_w, source_h)
        if not self.preserve_aspect:
            return (self.vid_x, self.vid_y, self.vid_w, self.vid_h)

        scale = min(self.vid_w / source_w, self.vid_h / source_h)
        image_w = max(1, int(round(source_w * scale)))
        image_h = max(1, int(round(source_h * scale)))
        image_x = self.vid_x + (self.vid_w - image_w) // 2
        image_y = self.vid_y + (self.vid_h - image_h) // 2
        return (image_x, image_y, image_w, image_h)

    def handle_yolo_click(self, px: int, py: int) -> bool:
        """Check if click occurred within the YOLO toggle button."""
        return rounded_rect_contains(
            px,
            py,
            self.btn_yolo_x,
            self.btn_yolo_y,
            self.btn_yolo_w,
            self.btn_yolo_h,
            RADIUS_BUTTON,
        )

    @staticmethod
    def _format_measurement(value: Any, unit: str, signed: bool = False) -> str:
        """Format a telemetry value without inventing a reading when unavailable."""
        if value is None:
            return "—"
        try:
            numeric_value = float(value)
        except (TypeError, ValueError):
            return "—"
        if not np.isfinite(numeric_value):
            return "—"
        number_format = "+.1f" if signed else ".1f"
        return f"{format(numeric_value, number_format)} {unit}"

    def handle_click(self, px: int, py: int) -> Optional[Tuple[int, int]]:
        """
        If a click occurred inside the video viewport, map the canvas
        coordinate (px, py) to native camera coordinate (0..640, 0..480).
        """
        image_x, image_y, image_w, image_h = self._image_rect
        source_w, source_h = self._source_size
        if (image_x <= px < image_x + image_w) and (image_y <= py < image_y + image_h):
            norm_x = (px - image_x) / float(image_w)
            norm_y = (py - image_y) / float(image_h)
            cam_x = int(np.clip(norm_x * source_w, 0, source_w - 1))
            cam_y = int(np.clip(norm_y * source_h, 0, source_h - 1))
            return (cam_x, cam_y)
        return None

    def render(
        self,
        canvas: np.ndarray,
        overlaid_image: Optional[np.ndarray],
        telemetry: Dict[str, Any],
    ) -> None:
        """Render the Live Fusion workspace, camera view, and live measurements."""
        self.last_render_diagnostics = {
            "localization_sequence_id": telemetry.get("localization_sequence_id"),
            "heatmap_rendered": False,
            "direction_displayed": False,
            "azimuth_displayed": False,
            "elevation_displayed": False,
            "sync_displayed": False,
            "sync_zero_placeholder_drawn": False,
        }
        x, y, w, h = self.x, self.y, self.w, self.h
        yolo_on = telemetry.get("yolo_enabled", True)
        draw_mode_title(canvas, "Live Fusion", x + SPACE_LG, y + 28)
        draw_note(canvas, "Acoustic localization | Visual perception", x + SPACE_LG, y + 48, TEXT_SECONDARY)

        if telemetry.get("profile_mode") != "DIAGNOSTIC":
            draw_button(
                canvas,
                "[Y] YOLO: ON" if yolo_on else "[Y] YOLO: OFF",
                self.btn_yolo_x,
                self.btn_yolo_y,
                self.btn_yolo_w,
                self.btn_yolo_h,
                active=yolo_on,
                border_color=ACCENT_GREEN if yolo_on else ACCENT_RED,
                scale=0.42,
            )

        draw_rounded_rect(canvas, self.vid_x, self.vid_y, self.vid_w, self.vid_h, BG_VISUALIZATION, RADIUS_CARD)
        camera_connected = bool(telemetry.get("camera_connected", False))
        has_frame = overlaid_image is not None and overlaid_image.size > 0
        if camera_connected and has_frame:
            self.last_render_diagnostics["heatmap_rendered"] = bool(
                telemetry.get("heatmap_overlay_rendered", False)
            )
            source_h, source_w = overlaid_image.shape[:2]
            self._image_rect = self._fit_image_rect(source_w, source_h)
            image_x, image_y, image_w, image_h = self._image_rect
            resized_video = cv2.resize(overlaid_image, (image_w, image_h), interpolation=cv2.INTER_LINEAR)
            canvas[image_y : image_y + image_h, image_x : image_x + image_w] = resized_video

            az = telemetry.get("azimuth_deg")
            el = telemetry.get("elevation_deg")
            localization_status = telemetry.get("localization_status", "no_audio_frame")
            dt = telemetry.get("sync_delta_ms")
            sync_measured = bool(
                dt is not None
                and telemetry.get("camera_connected")
                and telemetry.get("audio_connected")
                and telemetry.get("camera_timestamp")
                and telemetry.get("audio_timestamp")
            )
            # Never present an unavailable measurement as 0.0 ms.
            sync_text = f"{float(dt):.1f} ms" if sync_measured else "--"
            yolo_object = telemetry.get("yolo_object") or "NONE"
            confidence = telemetry.get("yolo_confidence")
            confidence = 0.0 if confidence is None else confidence
            if telemetry.get("peak_direction_available", telemetry.get("peak_valid")) and az is not None and el is not None:
                self.last_render_diagnostics["direction_displayed"] = True
                self.last_render_diagnostics["azimuth_displayed"] = True
                self.last_render_diagnostics["elevation_displayed"] = True
                result_id = telemetry.get("localization_sequence_id")
                result_label = f"#{result_id} " if result_id is not None else ""
                hud_line_1 = f"Acoustic {result_label}Az = {az:+.1f} deg, El = {el:+.1f} deg"
            elif localization_status == "valid_flat_spectrum":
                hud_line_1 = "Acoustic DoA: flat spectrum; direction unavailable"
            elif localization_status == "processing_error":
                hud_line_1 = "Acoustic DoA: MUSIC processing error"
            elif localization_status == "invalid_noise_floor":
                hud_line_1 = "Acoustic DoA: below noise threshold"
            elif localization_status == "localizer_unavailable":
                hud_line_1 = "Acoustic DoA: MUSIC unavailable"
            elif localization_status in ("audio_read_error", "audio_unavailable"):
                hud_line_1 = "Acoustic DoA: audio input unavailable"
            elif telemetry.get("acoustic_result_state") == "expired":
                hud_line_1 = "Acoustic DoA: last result expired; waiting for audio"
            else:
                hud_line_1 = "Acoustic DoA: waiting for a new audio frame"
            yolo_status = telemetry.get("yolo_status")
            if yolo_on and yolo_status in ("waiting", "stale", "error", "unavailable"):
                hud_line_2 = f"Sync Delta: {sync_text}  |  YOLO: {yolo_status} (live video)"
            elif yolo_on:
                hud_line_2 = f"Sync Delta: {sync_text}  |  YOLO: {yolo_object} ({confidence * 100:.0f}%)"
            else:
                hud_line_2 = f"Sync Delta: {sync_text}  |  YOLO: OFF (Inference Disabled)"
            # The HUD no longer draws a 0.0 ms placeholder for missing sync.
            self.last_render_diagnostics["sync_zero_placeholder_drawn"] = False

            hud_x, hud_y = image_x + 12, image_y + 12
            cv2.rectangle(canvas, (hud_x, hud_y), (hud_x + 428, hud_y + 60), BG_VISUALIZATION, -1)
            cv2.rectangle(canvas, (hud_x, hud_y), (hud_x + 428, hud_y + 60), BORDER_ON_DARK, 1)
            cv2.putText(canvas, hud_line_1, (hud_x + 10, hud_y + 24), FONT_BODY, 0.48, ACCENT_CYAN, 1, AA)
            cv2.putText(canvas, hud_line_2, (hud_x + 10, hud_y + 47), FONT_BODY, 0.46, TEXT_ON_DARK, 1, AA)
        else:
            self._image_rect = self._fit_image_rect(*self._source_size)
            if not camera_connected:
                self._draw_camera_unavailable(canvas, telemetry)
            else:
                self._draw_waiting_for_frame(canvas)

        draw_rounded_rect(canvas, self.vid_x, self.vid_y, self.vid_w, self.vid_h, BORDER_ON_DARK, RADIUS_CARD, 1)

        card_gap = SPACE_MD
        card_w = (w - 2 * SPACE_LG - 2 * card_gap) // 3
        card_h = 78
        peak_valid = bool(telemetry.get("peak_valid", False))
        peak_direction_available = bool(
            telemetry.get("peak_direction_available", peak_valid)
        )
        self.last_render_diagnostics["direction_displayed"] = bool(
            peak_direction_available
            and telemetry.get("azimuth_deg") is not None
            and telemetry.get("elevation_deg") is not None
        )
        self.last_render_diagnostics["azimuth_displayed"] = bool(
            peak_direction_available and telemetry.get("azimuth_deg") is not None
        )
        self.last_render_diagnostics["elevation_displayed"] = bool(
            peak_direction_available and telemetry.get("elevation_deg") is not None
        )
        sync_valid = (
            camera_connected
            and bool(telemetry.get("audio_connected", False))
            and bool(telemetry.get("camera_timestamp"))
            and bool(telemetry.get("audio_timestamp"))
        )
        self.last_render_diagnostics["sync_displayed"] = bool(sync_valid)
        cards = (
            ("AZIMUTH", self._format_measurement(telemetry.get("azimuth_deg") if peak_direction_available else None, "deg", signed=True)),
            ("ELEVATION", self._format_measurement(telemetry.get("elevation_deg") if peak_direction_available else None, "deg", signed=True)),
            ("SYNC ERROR", self._format_measurement(telemetry.get("sync_delta_ms") if sync_valid else None, "ms")),
        )
        for index, (label, value) in enumerate(cards):
            draw_measurement_card(
                canvas,
                x + SPACE_LG + index * (card_w + card_gap),
                self.cards_y,
                card_w,
                card_h,
                label,
                value,
            )

        status = camera_status_line(telemetry)
        localization_status = telemetry.get("localization_status", "no_audio_frame")
        if localization_status == "processing_error":
            status += " | MUSIC error"
        elif localization_status == "valid_flat_spectrum":
            status += " | flat spectrum; direction unavailable"
        elif localization_status == "invalid_noise_floor":
            status += " | localization below threshold"
        elif localization_status == "localizer_unavailable":
            status += " | MUSIC unavailable"
        elif localization_status in ("audio_read_error", "audio_unavailable"):
            status += " | audio input unavailable"
        elif localization_status == "no_audio_frame":
            status += " | no new audio frame"
        if camera_connected and telemetry.get("camera_fov_status") == "unconfigured":
            status += " | camera FOV not configured; overlay position is approximate"
        (status_w, _), _ = cv2.getTextSize(status, FONT_BODY, 0.40, 1)
        cv2.putText(
            canvas,
            status,
            (x + (w - status_w) // 2, self.status_y),
            FONT_BODY,
            0.40,
            TEXT_SECONDARY,
            1,
            AA,
        )

    def _draw_camera_unavailable(
        self,
        canvas: np.ndarray,
        telemetry: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Present the camera lifecycle state without the runner's placeholder frame."""
        center_x = self.vid_x + self.vid_w // 2
        center_y = self.vid_y + self.vid_h // 2
        icon_x, icon_y = center_x - 16, center_y - 32
        cv2.rectangle(canvas, (icon_x - 12, icon_y - 8), (icon_x + 12, icon_y + 8), ACCENT_RED, 2)
        cv2.line(canvas, (icon_x + 12, icon_y - 5), (icon_x + 20, icon_y - 10), ACCENT_RED, 2, AA)
        cv2.line(canvas, (icon_x + 12, icon_y + 5), (icon_x + 20, icon_y + 10), ACCENT_RED, 2, AA)
        cv2.line(canvas, (icon_x - 19, icon_y + 16), (icon_x + 19, icon_y - 16), ACCENT_RED, 2, AA)

        heading, secondary = camera_view_message(telemetry or {})
        (heading_w, _), _ = cv2.getTextSize(heading, FONT_BODY, 0.62, 2)
        (secondary_w, _), _ = cv2.getTextSize(secondary, FONT_BODY, 0.42, 1)
        cv2.putText(canvas, heading, (center_x - heading_w // 2, center_y + 16), FONT_BODY, 0.62, TEXT_ON_DARK, 2, AA)
        cv2.putText(
            canvas,
            secondary,
            (center_x - secondary_w // 2, center_y + 40),
            FONT_BODY,
            0.38,
            TEXT_MUTED_ON_DARK,
            1,
            AA,
        )

    def _draw_waiting_for_frame(self, canvas: np.ndarray) -> None:
        """Show a neutral message if the stream is connected but has no frame yet."""
        text = "Waiting for camera frame"
        (text_w, _), _ = cv2.getTextSize(text, FONT_BODY, 0.52, 1)
        cv2.putText(
            canvas,
            text,
            (self.vid_x + (self.vid_w - text_w) // 2, self.vid_y + self.vid_h // 2),
            FONT_BODY,
            0.52,
            TEXT_SECONDARY_ON_DARK,
            1,
            AA,
        )
