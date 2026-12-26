"""Camera lifecycle UI text must reflect the supervisor's actual state."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

import cv2

_path = Path(__file__).resolve().parents[1] / "demo" / "ui" / "camera_status.py"
_spec = importlib.util.spec_from_file_location("_phase1_camera_status", _path)
_module = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _module
_spec.loader.exec_module(_module)
camera_button_text = _module.camera_button_text
camera_view_message = _module.camera_view_message
camera_status_line = _module.camera_status_line


def _status(state, attempt=0, maximum=5, retry_in=None, error=None, name="ESP32-CAM"):
    return {
        "camera_lifecycle_state": state,
        "camera_lifecycle_source_name": name,
        "camera_retry_attempt": attempt,
        "camera_retry_max_attempts": maximum,
        "camera_retry_in_s": retry_in,
        "camera_lifecycle_error_type": error,
        "camera_connected": state == "online",
    }


class CameraStatusTextTests(unittest.TestCase):
    def test_no_retry_is_claimed_unless_one_is_scheduled_or_running(self):
        for state in ("idle", "online", "failed", "stopped", None):
            telemetry = _status(state)
            texts = [
                camera_button_text(telemetry, "ESP32-CAM")[0],
                *camera_view_message(telemetry),
                camera_status_line(telemetry),
            ]
            for text in texts:
                with self.subTest(state=state, text=text):
                    self.assertNotIn("Retry active", text)
                    self.assertNotIn("retry active", text)
                    if state != "failed":
                        self.assertNotIn("RETRY", text.upper().replace("RETRIES", ""))

    def test_scheduled_retry_shows_attempt_and_countdown(self):
        telemetry = _status("retrying", attempt=2, retry_in=3.6, error="RuntimeError")
        text, tone = camera_button_text(telemetry, "ESP32-CAM")
        self.assertEqual(text, "[T] RETRY ESP32-CAM 2/5 IN 4s")
        self.assertEqual(tone, "busy")
        heading, secondary = camera_view_message(telemetry)
        self.assertEqual(heading, "Camera unavailable")
        self.assertIn("Retry 2/5", secondary)
        self.assertIn("in 4s", secondary)
        self.assertIn("RuntimeError", secondary)
        self.assertEqual(camera_status_line(telemetry), "Camera unavailable | retry 2/5 in 4s")

    def test_retry_in_progress_and_first_connect_are_distinguished(self):
        self.assertEqual(
            camera_button_text(_status("connecting", attempt=0), "MOBILE")[0],
            "[V] CONNECTING MOBILE",
        )
        self.assertEqual(
            camera_button_text(_status("connecting", attempt=3), "MOBILE")[0],
            "[T] RETRYING MOBILE 3/5",
        )

    def test_exhausted_retries_name_the_manual_actions(self):
        text, tone = camera_button_text(_status("failed", attempt=5), "ESP32-CAM")
        self.assertEqual(text, "[T] ESP32-CAM FAILED | [V] SWITCH")
        self.assertEqual(tone, "error")
        self.assertIn("press T to retry or V to switch", camera_view_message(_status("failed"))[1])

    def test_online_and_simulation(self):
        self.assertEqual(camera_button_text(_status("online"), "MOBILE"), ("[V] CAMERA: MOBILE", "online"))
        self.assertEqual(camera_status_line(_status("online")), "Camera connected")
        self.assertEqual(camera_button_text({}, "ESP32-CAM", simulate=True)[1], "online")

    def test_button_text_fits_the_header_button(self):
        # CAMERA_BUTTON is 240 px wide; non-online text is drawn at scale 0.34.
        worst = [
            camera_button_text(_status("retrying", attempt=10, maximum=10, retry_in=99.0), "ESP32-CAM")[0],
            camera_button_text(_status("failed"), "ESP32-CAM")[0],
            camera_button_text(_status("connecting", attempt=10, maximum=10), "ESP32-CAM")[0],
            camera_button_text(_status("idle"), "ESP32-CAM")[0],
        ]
        for text in worst:
            (width, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.34, 1)
            with self.subTest(text=text):
                self.assertLessEqual(width, 240 - 12)


if __name__ == "__main__":
    unittest.main()
