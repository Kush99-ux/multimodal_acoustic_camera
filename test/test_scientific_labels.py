"""C-08 / C-25 / C-23: honest labelling of static claims and Mode 2 orientation.

Panels are rendered onto in-memory canvases with a mocked repository; the
project database and the live application are never touched.
"""

from __future__ import annotations

import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

_ROOT = Path(__file__).resolve().parents[1]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_settings = types.ModuleType("config.settings")
for _name, _value in {
    "CAMERA_FOV_H": 50.0, "CAMERA_FOV_V": 37.5, "MIRROR_CAMERA": False, "HEATMAP_ALPHA": 0.45,
    "ACOUSTIC_OVERLAY_AZIMUTH_CENTER_DEG": 90.0, "ACOUSTIC_OVERLAY_ELEVATION_CENTER_DEG": -6.0,
    "ACOUSTIC_GRID_AZIMUTH_CENTER_DEG": 90.0, "ACOUSTIC_GRID_ELEVATION_CENTER_DEG": 0.0,
    "ACOUSTIC_GRID_STEP_DEG": 0.5,
}.items():
    setattr(_settings, _name, _value)

_panels_package = types.ModuleType("demo.panels")
_panels_package.__path__ = [str(_ROOT / "demo" / "panels")]
with patch.dict(sys.modules, {"config.settings": _settings, "demo.panels": _panels_package}):
    _validation = _load("_phase2_validation_panel", _ROOT / "demo" / "panels" / "validation_panel.py")
    _acoustic = _load("_phase2_acoustic_panel", _ROOT / "demo" / "panels" / "acoustic_panel.py")
    from acoustic.grid import build_angular_axes
    from fusion.visualization import AcousticHeatmapVisualizer
    from demo.data.models import DatabaseStats
    from demo.ui import theme


class _TextRecorder:
    """Wrap drawing helpers in a module and record every string drawn."""

    def __init__(self, module, names):
        self.module = module
        self.calls = []
        self._patches = []
        for name in names:
            original = getattr(module, name)
            self._patches.append(patch.object(module, name, side_effect=self._wrap(name, original)))

    def _wrap(self, name, original):
        def recorder(*args, **kwargs):
            self.calls.append((name, args, kwargs))
            return original(*args, **kwargs)
        return recorder

    def __enter__(self):
        for item in self._patches:
            item.start()
        return self

    def __exit__(self, *exc):
        for item in self._patches:
            item.stop()

    def texts(self):
        found = []
        for name, args, _kwargs in self.calls:
            if name == "putText":
                found.append(args[1])
            elif name == "draw_metric_row":
                found.extend([args[3], args[4]])
            else:
                found.append(args[1])
        return found


class ValidationPanelLabelTests(unittest.TestCase):
    def _render(self):
        repository = Mock()
        repository.get_recent_experiments.return_value = []
        repository.get_database_stats.return_value = DatabaseStats()
        panel = _validation.ValidationPanel(10, 68, 1580, 782, repository=repository)
        canvas = np.zeros((900, 1600, 3), dtype=np.uint8)
        names = ("draw_metric_row", "draw_section", "draw_note")
        with _TextRecorder(_validation, names) as recorder, \
             _TextRecorder(_validation.cv2, ("putText",)) as text_recorder:
            panel.render(canvas, {})
        return panel, recorder, text_recorder

    def test_no_static_pass_claims_are_drawn(self):
        _panel, recorder, text_recorder = self._render()
        drawn = recorder.texts() + text_recorder.texts()
        offenders = [text for text in drawn if "PASS" in text]
        self.assertEqual(offenders, [])
        self.assertNotIn("12 / 12 PASS", drawn)
        self.assertNotIn("[PASS]", drawn)

    def test_every_static_card_and_milestone_list_is_marked_historical(self):
        _panel, recorder, _text = self._render()
        sections = [args[1] for name, args, _ in recorder.calls if name == "draw_section"]
        self.assertEqual(sum("(historical" in section for section in sections), 4)
        notes = [args[1] for name, args, _ in recorder.calls if name == "draw_note"]
        self.assertTrue(any("earlier criteria" in note for note in notes))
        self.assertEqual(
            sum("not recomputed" in note for note in notes), 2
        )

    def test_relabelled_rows_and_notes_fit_their_cards(self):
        _panel, recorder, _text = self._render()
        card_w = (1580 - 70) // 3
        for name, args, kwargs in recorder.calls:
            if name == "draw_metric_row":
                label, value = args[3], args[4]
                width = kwargs.get("width", 500)
                bold = kwargs.get("bold_value", False)
                (lw, _), _ = cv2.getTextSize(label, theme.FONT_BODY, theme.SCALE_LABEL, 1)
                (vw, _), _ = cv2.getTextSize(
                    value, theme.FONT_BODY,
                    theme.SCALE_VALUE_BOLD if bold else theme.SCALE_VALUE, 2 if bold else 1,
                )
                with self.subTest(label=label):
                    self.assertLessEqual(lw + 12 + vw, width)
            elif name == "draw_section" and "historical" in args[1]:
                (sw, _), _ = cv2.getTextSize(args[1], theme.FONT_HEADER, theme.SCALE_SECTION, 2)
                with self.subTest(section=args[1]):
                    self.assertLessEqual(sw, 1580 - 68 if "Milestones" in args[1] else card_w - 24)
            elif name == "draw_note":
                (nw, _), _ = cv2.getTextSize(args[1], theme.FONT_BODY, theme.SCALE_SMALL, 1)
                limit = 1580 - 68 if "SQLite" in args[1] else card_w - 24
                with self.subTest(note=args[1]):
                    self.assertLessEqual(nw, limit)


class Mode2OrientationTests(unittest.TestCase):
    def setUp(self):
        self.az, self.el = build_angular_axes()
        self.panel = _acoustic.AcousticPanel(10, 96, 1580, 760)

    def _peak_heatmap(self, az_deg, el_deg):
        heatmap = np.zeros((self.el.size, self.az.size))
        row = int(np.argmin(np.abs(self.el - el_deg)))
        column = int(np.argmin(np.abs(self.az - az_deg)))
        heatmap[max(0, row - 2):row + 3, max(0, column - 2):column + 3] = 1.0
        return heatmap

    def test_axis_limits_come_from_the_active_grid(self):
        self.assertEqual((self.panel.az_min, self.panel.az_max), (65.0, 115.0))
        self.assertEqual((self.panel.el_min, self.panel.el_max), (-18.75, 18.75))

    def test_camera_left_source_is_drawn_on_the_left_like_mode_1(self):
        az_deg, el_deg = 105.0, 10.0
        telemetry = {
            "azimuth_deg": az_deg, "elevation_deg": el_deg, "peak_valid": True,
            "peak_direction_available": True, "localization_status": "valid",
        }
        heatmap = self._peak_heatmap(az_deg, el_deg)
        canvas = np.zeros((900, 1600, 3), dtype=np.uint8)
        with _TextRecorder(_acoustic.cv2, ("drawMarker",)) as recorder:
            self.panel.render(canvas, heatmap, telemetry)
        marker_x, marker_y = recorder.calls[0][1][1]

        # Locate the heatmap blob in a render without the (white) marker/label.
        blob_canvas = np.zeros((900, 1600, 3), dtype=np.uint8)
        self.panel.render(blob_canvas, heatmap, dict(telemetry, peak_direction_available=False, peak_valid=False))

        # Plot rectangle as computed by the panel.
        px = 10 + min(110, max(82, int(1580 * 0.06)))
        py = 96 + 154
        pw = max(100, 1580 - (px - 10) - min(180, max(130, int(1580 * 0.10))))
        ph = max(80, 760 - (py - 96) - 72)
        self.assertLess(marker_x, px + pw // 2)   # azimuth > 90 -> left
        self.assertLess(marker_y, py + ph // 2)   # positive elevation -> top

        # Exclude the 1 px plot border (drawn brighter than the heatmap).
        inset = 2
        plot = blob_canvas[py + inset:py + ph - inset, px + inset:px + pw - inset].astype(np.int32).sum(axis=2)
        blob_rows, blob_columns = np.nonzero(plot >= 0.9 * plot.max())
        blob_x = float(np.mean(blob_columns)) + inset
        blob_y = float(np.mean(blob_rows)) + inset
        self.assertLess(blob_x, pw // 2)
        self.assertLess(blob_y, ph // 2)
        # Marker and heatmap blob coincide (within one 5x5-cell blob).
        self.assertLessEqual(abs((px + blob_x) - marker_x), pw / 101 * 3)
        self.assertLessEqual(abs((py + blob_y) - marker_y), ph / 76 * 3)

        # Same side as the Mode 1 camera projection.
        u, _v = AcousticHeatmapVisualizer().angle_to_image(az_deg, el_deg, 640, 480)
        self.assertLess(u, 320)

    def test_azimuth_ticks_decrease_left_to_right(self):
        canvas = np.zeros((900, 1600, 3), dtype=np.uint8)
        with _TextRecorder(_acoustic.cv2, ("putText",)) as recorder:
            self.panel.render(canvas, None, {})
        import re

        tick_pattern = re.compile(r"^\d+\.\d deg$")  # azimuth ticks, e.g. "102.5 deg"
        ticks = [
            (args[2][0], args[1]) for _name, args, _ in recorder.calls
            if isinstance(args[1], str) and tick_pattern.match(args[1])
        ]
        self.assertEqual(len(ticks), 5)
        ordered = [label for _x, label in sorted(ticks)]
        self.assertEqual(ordered[0], "115.0 deg")
        self.assertEqual(ordered[-1], "65.0 deg")


if __name__ == "__main__":
    unittest.main()
