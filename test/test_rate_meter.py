"""Deterministic tests for the GUI rate meters (synthetic timestamps only)."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

_meter_path = Path(__file__).resolve().parents[1] / "demo" / "core" / "rate_meter.py"
_spec = importlib.util.spec_from_file_location("_phase0_rate_meter", _meter_path)
_module = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _module
_spec.loader.exec_module(_module)
EventRateMeter = _module.EventRateMeter
CounterRateMeter = _module.CounterRateMeter
format_primary_rate_label = _module.format_primary_rate_label
format_diagnostic_rate_label = _module.format_diagnostic_rate_label
DIAGNOSTIC_RATE_CHIP_SCALE = _module.DIAGNOSTIC_RATE_CHIP_SCALE


class EventRateMeterTests(unittest.TestCase):
    def test_steady_events_report_their_rate(self):
        meter = EventRateMeter(window_s=1.0)
        for i in range(30):
            meter.tick(10.0 + i * 0.04)  # 25 Hz
        self.assertAlmostEqual(meter.rate(now=10.0 + 29 * 0.04), 25.0, places=6)

    def test_single_event_is_not_a_rate(self):
        meter = EventRateMeter()
        meter.tick(5.0)
        self.assertIsNone(meter.rate(now=5.0))

    def test_rate_becomes_unavailable_when_events_stop(self):
        meter = EventRateMeter(window_s=1.0)
        for i in range(10):
            meter.tick(i * 0.1)
        self.assertIsNotNone(meter.rate(now=0.9))
        self.assertIsNone(meter.rate(now=0.9 + 2.5))

    def test_old_events_leave_the_window(self):
        meter = EventRateMeter(window_s=1.0)
        for i in range(10):
            meter.tick(i * 0.5)  # 2 Hz
        for i in range(1, 21):
            meter.tick(4.5 + i * 0.05)  # then 20 Hz
        self.assertAlmostEqual(meter.rate(now=5.5), 20.0, places=6)

    def test_memory_is_bounded(self):
        meter = EventRateMeter(window_s=1000.0, max_events=8)
        for i in range(100):
            meter.tick(i * 0.001)
        self.assertLessEqual(len(meter._events), 8)


class CounterRateMeterTests(unittest.TestCase):
    def test_counter_rate_counts_events_between_sparse_samples(self):
        meter = CounterRateMeter(window_s=1.0)
        # Producer at 30 Hz, observed only every third frame.
        for frame_id in range(1, 31, 3):
            meter.observe(frame_id, 100.0 + frame_id / 30.0)
        rate = meter.rate(now=100.0 + 28 / 30.0)
        self.assertAlmostEqual(rate, 30.0, places=6)

    def test_repeated_counter_values_are_ignored(self):
        meter = CounterRateMeter()
        meter.observe(1, 1.0)
        meter.observe(1, 1.5)
        meter.observe(2, 2.0)
        self.assertAlmostEqual(meter.rate(now=2.0), 1.0)

    def test_counter_decrease_resets_the_meter(self):
        meter = CounterRateMeter()
        meter.observe(100, 1.0)
        meter.observe(110, 1.5)
        meter.observe(1, 1.6)  # new source restarted its frame IDs
        self.assertIsNone(meter.rate(now=1.6))
        meter.observe(4, 1.7)
        self.assertAlmostEqual(meter.rate(now=1.7), 30.0, places=6)

    def test_stale_counter_has_no_rate(self):
        meter = CounterRateMeter(window_s=1.0)
        meter.observe(1, 0.0)
        meter.observe(2, 0.1)
        self.assertIsNone(meter.rate(now=5.0))

    def test_invalid_window_is_rejected(self):
        with self.assertRaises(ValueError):
            CounterRateMeter(window_s=0.0)
        with self.assertRaises(ValueError):
            EventRateMeter(window_s=-1.0)


class RateLabelTests(unittest.TestCase):
    RATES = {
        "gui_loop_rate_hz": 61.7,
        "presented_snapshot_rate_hz": 23.4,
        "presented_camera_frame_rate_hz": 19.6,
        "camera_frame_rate_hz": 30.1,
        "runner_step_rate_hz": 23.4,
        "music_update_rate_hz": 23.2,
    }

    def test_camera_modes_report_presented_camera_frames_not_producer_rate(self):
        label = format_primary_rate_label(self.RATES, camera_image_shown=True)
        self.assertEqual(label, "VIEW 19.6/s")
        self.assertNotIn("30.1", label)  # decode (producer) rate
        self.assertNotIn("FPS", label)

    def test_other_modes_report_presented_snapshots_with_their_own_label(self):
        self.assertEqual(
            format_primary_rate_label(self.RATES, camera_image_shown=False), "SHOWN 23.4/s"
        )

    def test_unavailable_rates_are_dashes_not_zero(self):
        self.assertEqual(format_primary_rate_label({}, camera_image_shown=True), "VIEW --/s")
        self.assertEqual(
            format_diagnostic_rate_label({}),
            "LOOP --|RUNNER --|DECODE --|MUSIC --/s",
        )

    def test_diagnostic_label_names_every_metric(self):
        self.assertEqual(
            format_diagnostic_rate_label(self.RATES),
            "LOOP 62|RUNNER 23|DECODE 30|MUSIC 23/s",
        )

    def test_labels_fit_the_header_slots(self):
        import cv2

        def chip_width(text, scale=0.40):
            (width, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
            return width + 16  # draw_status_chip padding (2 * SPACE_SM)

        # Primary chip sits at x=1340 and must end before the REC chip at x=1445.
        worst_primary = format_primary_rate_label(
            {"presented_camera_frame_rate_hz": 999.9}, camera_image_shown=True
        )
        self.assertLessEqual(chip_width(worst_primary), 1445 - 1340 - 4)
        # Diagnostic chip must fit between the title (ends x=451) and the
        # camera button (x=760) with 10 px gaps.
        worst_diagnostic = format_diagnostic_rate_label({
            "gui_loop_rate_hz": 999.0, "runner_step_rate_hz": 999.0,
            "camera_frame_rate_hz": 999.0, "music_update_rate_hz": 999.0,
        })
        self.assertLessEqual(
            chip_width(worst_diagnostic, DIAGNOSTIC_RATE_CHIP_SCALE),
            (760 - 10) - (451 + 10),
        )


if __name__ == "__main__":
    unittest.main()
