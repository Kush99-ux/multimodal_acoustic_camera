"""Synthetic projection-consistency tests for the acoustic overlay.

These establish that the heatmap overlay and the peak marker use one
mathematical projection. They do NOT establish physical camera-array
alignment, which requires hardware calibration.
"""

from __future__ import annotations

import sys
import types
import unittest
from unittest.mock import patch

import cv2
import numpy as np


_settings = types.ModuleType("config.settings")
for _name, _value in {
    "CAMERA_FOV_H": 50.0,
    "CAMERA_FOV_V": 37.5,
    "MIRROR_CAMERA": False,
    "HEATMAP_ALPHA": 0.45,
    "ACOUSTIC_OVERLAY_AZIMUTH_CENTER_DEG": 90.0,
    "ACOUSTIC_OVERLAY_ELEVATION_CENTER_DEG": -6.0,
    "ACOUSTIC_GRID_AZIMUTH_CENTER_DEG": 90.0,
    "ACOUSTIC_GRID_ELEVATION_CENTER_DEG": 0.0,
    "ACOUSTIC_GRID_STEP_DEG": 0.5,
}.items():
    setattr(_settings, _name, _value)

with patch.dict(sys.modules, {"config.settings": _settings}):
    from acoustic.grid import build_angular_axes
    from fusion.visualization import AcousticHeatmapVisualizer


WIDTH, HEIGHT = 640, 480


def _point_heatmap(az_values, el_values, az_deg, el_deg):
    heatmap = np.zeros((el_values.size, az_values.size), dtype=np.float64)
    row = int(np.argmin(np.abs(el_values - el_deg)))
    column = int(np.argmin(np.abs(az_values - az_deg)))
    heatmap[row, column] = 1.0
    # A small blur gives a smooth peak whose maximum stays on the cell.
    heatmap = cv2.GaussianBlur(heatmap, (5, 5), 1.0)
    return heatmap / heatmap.max(), float(az_values[column]), float(el_values[row])


class OverlayProjectionTests(unittest.TestCase):
    def setUp(self):
        self.az, self.el = build_angular_axes()
        self.visualizer = AcousticHeatmapVisualizer()

    def test_configured_reference_is_preserved(self):
        self.assertEqual(self.visualizer.azimuth_center, 90.0)
        self.assertEqual(self.visualizer.elevation_center, -6.0)

    def test_heatmap_peak_and_marker_share_one_projection(self):
        for az_deg, el_deg in ((100.0, 5.0), (75.0, -10.0), (90.0, -6.0), (110.0, 10.0)):
            with self.subTest(az=az_deg, el=el_deg):
                heatmap, az_cell, el_cell = _point_heatmap(self.az, self.el, az_deg, el_deg)
                projected = self.visualizer.heatmap_to_image(heatmap, WIDTH, HEIGHT, self.az, self.el)
                peak_v, peak_u = np.unravel_index(
                    int(np.nanargmax(projected)), projected.shape
                )
                marker_u, marker_v = self.visualizer.angle_to_image(az_cell, el_cell, WIDTH, HEIGHT)
                self.assertLessEqual(abs(int(peak_u) - marker_u), 2)
                self.assertLessEqual(abs(int(peak_v) - marker_v), 2)

    def test_orientation_matches_marker_convention(self):
        # Azimuth above 90 degrees is drawn on the image left; elevation above
        # the reference is drawn in the upper half.
        heatmap, az_cell, el_cell = _point_heatmap(self.az, self.el, 105.0, 8.0)
        projected = self.visualizer.heatmap_to_image(heatmap, WIDTH, HEIGHT, self.az, self.el)
        peak_v, peak_u = np.unravel_index(int(np.nanargmax(projected)), projected.shape)
        self.assertLess(peak_u, WIDTH // 2)
        self.assertLess(peak_v, HEIGHT // 2)

    def test_elevation_reference_moves_heatmap_and_marker_together(self):
        # The grid has no cell at exactly 0 deg (cells are at +/-0.25 deg), so
        # compare each projection with the marker for the actual grid cell.
        heatmap, az_cell, el_cell = _point_heatmap(self.az, self.el, 90.0, 0.0)
        centred_visualizer = AcousticHeatmapVisualizer(elevation_center=0.0)
        shifted = self.visualizer.heatmap_to_image(heatmap, WIDTH, HEIGHT, self.az, self.el)
        centred = centred_visualizer.heatmap_to_image(heatmap, WIDTH, HEIGHT, self.az, self.el)
        shifted_v = np.unravel_index(int(np.nanargmax(shifted)), shifted.shape)[0]
        centred_v = np.unravel_index(int(np.nanargmax(centred)), centred.shape)[0]
        # Moving the reference from -6 to 0 deg moves the heatmap by
        # 6 / 37.5 * 480 = 76.8 px, exactly as it moves the marker.
        self.assertAlmostEqual(centred_v - shifted_v, 76.8, delta=2.0)
        _u, shifted_marker_v = self.visualizer.angle_to_image(az_cell, el_cell, WIDTH, HEIGHT)
        _u, centred_marker_v = centred_visualizer.angle_to_image(az_cell, el_cell, WIDTH, HEIGHT)
        self.assertLessEqual(abs(shifted_v - shifted_marker_v), 2)
        self.assertLessEqual(abs(centred_v - centred_marker_v), 2)

    def test_directions_outside_the_music_grid_have_no_data(self):
        heatmap = np.ones((self.el.size, self.az.size))
        projected = self.visualizer.heatmap_to_image(heatmap, WIDTH, HEIGHT, self.az, self.el)
        # The image spans -24.75..+12.75 deg elevation; the grid starts at -18.75.
        bottom_row_el = -6.0 - 37.5 / 2.0 + 0.5 * 37.5 / HEIGHT
        self.assertLess(bottom_row_el, self.el[0])
        self.assertTrue(np.all(np.isnan(projected[-1, :])))
        self.assertTrue(np.all(np.isfinite(projected[0, :])))
        self.assertTrue(np.all(np.isfinite(projected[HEIGHT // 2, :])))

    def test_default_axes_match_the_active_grid(self):
        heatmap, _az, _el = _point_heatmap(self.az, self.el, 95.0, 3.0)
        explicit = self.visualizer.heatmap_to_image(heatmap, WIDTH, HEIGHT, self.az, self.el)
        implicit = self.visualizer.heatmap_to_image(heatmap, WIDTH, HEIGHT)
        np.testing.assert_array_equal(np.isnan(explicit), np.isnan(implicit))
        np.testing.assert_allclose(
            np.nan_to_num(explicit), np.nan_to_num(implicit)
        )

    def test_mismatched_axes_are_rejected(self):
        with self.assertRaises(ValueError):
            self.visualizer.heatmap_to_image(
                np.zeros((10, 10)), WIDTH, HEIGHT, self.az, self.el
            )

    def test_centred_reference_preserves_previous_full_grid_orientation(self):
        # With the reference at the grid centre, the image spans exactly the
        # grid, so the old fliplr(flipud(resize)) placement is reproduced.
        visualizer = AcousticHeatmapVisualizer(elevation_center=0.0)
        heatmap, _az, _el = _point_heatmap(self.az, self.el, 80.0, 12.0)
        projected = visualizer.heatmap_to_image(heatmap, WIDTH, HEIGHT, self.az, self.el)
        legacy = np.fliplr(np.flipud(cv2.resize(heatmap.astype(np.float32), (WIDTH, HEIGHT))))
        new_peak = np.unravel_index(int(np.nanargmax(projected)), projected.shape)
        old_peak = np.unravel_index(int(np.argmax(legacy)), legacy.shape)
        self.assertLessEqual(abs(new_peak[0] - old_peak[0]), 4)
        self.assertLessEqual(abs(new_peak[1] - old_peak[1]), 4)
        self.assertFalse(np.any(np.isnan(projected)))


class AngularGridTests(unittest.TestCase):
    def test_grid_matches_previous_hard_coded_construction(self):
        az, el = build_angular_axes()
        legacy_fov_v = 50.0 / (4.0 / 3.0)
        np.testing.assert_array_equal(az, np.arange(65.0, 115.0 + 0.5, 0.5))
        np.testing.assert_array_equal(
            el, np.arange(-legacy_fov_v / 2.0, legacy_fov_v / 2.0 + 0.5, 0.5)
        )
        self.assertEqual((el.size, az.size), (76, 101))

    def test_steering_factory_uses_the_shared_grid_definition(self):
        import ast
        from pathlib import Path

        source = (Path(__file__).resolve().parents[1] / "acoustic" / "steering.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        called = {
            node.func.id
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        }
        self.assertIn("build_angular_axes", called)
        self.assertNotIn("camera_fov_h = 50.0", source)

    def test_invalid_grid_parameters_are_rejected(self):
        with self.assertRaises(ValueError):
            build_angular_axes(fov_h_deg=0.0)
        with self.assertRaises(ValueError):
            build_angular_axes(step_deg=0.0)


if __name__ == "__main__":
    unittest.main()
