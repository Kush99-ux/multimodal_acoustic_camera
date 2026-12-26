"""C-09 / C-27: one authoritative active geometry; legacy geometry isolated.

Static and pure-NumPy checks only (Acoular is stubbed; nothing is computed
against hardware). These tests protect the current active geometry from
accidental change; they do not validate the physical channel mapping.
"""

from __future__ import annotations

import ast
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]

_settings = types.ModuleType("config.settings")
for _name, _value in {
    "FREQ_MIN": 500, "FREQ_MAX": 3000, "FREQ_STEP": 500,
    "FREQ_CENTERS": (500.0, 1000.0, 1500.0, 2000.0, 2500.0, 3000.0),
    "GRID_X_MIN": -1.0, "GRID_X_MAX": 1.0, "GRID_Y_MIN": -1.0, "GRID_Y_MAX": 1.0,
    "GRID_INCREMENT": 0.02, "SPEED_OF_SOUND": 343.0,
    "CAMERA_FOV_H": 50.0, "CAMERA_FOV_V": 37.5,
    "ACOUSTIC_GRID_AZIMUTH_CENTER_DEG": 90.0, "ACOUSTIC_GRID_ELEVATION_CENTER_DEG": 0.0,
    "ACOUSTIC_GRID_STEP_DEG": 0.5,
}.items():
    setattr(_settings, _name, _value)

with patch.dict(sys.modules, {"config.settings": _settings, "acoular": types.ModuleType("acoular")}):
    from acoustic import steering


EXPECTED_ACTIVE_GEOMETRY = np.array([
    [0.021, -0.063, 0.0], [0.063, -0.063, 0.0],
    [0.021, -0.021, 0.0], [0.063, -0.021, 0.0],
    [0.021, 0.021, 0.0], [0.063, 0.021, 0.0],
    [0.021, 0.063, 0.0], [0.063, 0.063, 0.0],
    [-0.063, 0.063, 0.0], [-0.021, 0.063, 0.0],
    [-0.063, 0.021, 0.0], [-0.021, 0.021, 0.0],
    [-0.063, -0.021, 0.0], [-0.021, -0.021, 0.0],
    [-0.063, -0.063, 0.0], [-0.021, -0.063, 0.0],
])


def _settings_constant(name):
    tree = ast.parse((_ROOT / "config" / "settings.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == name for target in node.targets
        ):
            return ast.literal_eval(node.value)
    raise AssertionError(name)


class ActiveGeometryTests(unittest.TestCase):
    def test_active_coordinates_are_unchanged(self):
        np.testing.assert_array_equal(steering.ORIGINAL_MIC_RAW, EXPECTED_ACTIVE_GEOMETRY)

    def test_active_pitch_is_42_mm_and_matches_documented_setting(self):
        xs = np.unique(np.round(steering.ORIGINAL_MIC_RAW[:, 0], 6))
        np.testing.assert_allclose(np.diff(xs), 0.042)
        self.assertAlmostEqual(_settings_constant("MIC_SPACING"), 0.042)

    def test_acoular_axis_remapping_is_unchanged(self):
        positions = steering.build_microphone_positions()
        self.assertEqual(positions.shape, (3, 16))
        np.testing.assert_array_equal(positions[0], EXPECTED_ACTIVE_GEOMETRY[:, 0])
        np.testing.assert_array_equal(positions[1], EXPECTED_ACTIVE_GEOMETRY[:, 2])
        np.testing.assert_array_equal(positions[2], EXPECTED_ACTIVE_GEOMETRY[:, 1])


class LegacyGeometryIsolationTests(unittest.TestCase):
    LIVE_PATHS = (
        "demo", "acoustic/music.py", "acoustic/steering.py", "acoustic/audio.py",
        "acoustic/grid.py", "fusion", "vision", "pipeline",
    )

    def _python_files(self):
        for relative in self.LIVE_PATHS:
            path = _ROOT / relative
            if path.is_file():
                yield path
            else:
                yield from path.rglob("*.py")

    def test_live_code_never_imports_the_legacy_geometry_module(self):
        offenders = []
        for path in self._python_files():
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module and node.module.endswith("geometry"):
                    offenders.append(str(path.relative_to(_ROOT)))
                if isinstance(node, ast.Import) and any(a.name.endswith("acoustic.geometry") for a in node.names):
                    offenders.append(str(path.relative_to(_ROOT)))
        self.assertEqual(offenders, [])

    def test_legacy_module_is_marked_and_values_unchanged(self):
        source = (_ROOT / "acoustic" / "geometry.py").read_text(encoding="utf-8")
        self.assertIn("LEGACY MODULE", source)
        self.assertIn("MIC_SPACING = 0.0235", source)  # kept as-is, not silently "fixed"

    def test_misleading_settings_comment_is_gone(self):
        source = (_ROOT / "config" / "settings.py").read_text(encoding="utf-8")
        self.assertNotIn("The actual geometry module currently uses 23.5 mm", source)
        self.assertIn("AUTHORITATIVE ACTIVE GEOMETRY", source)

    def test_deprecated_aliases_keep_their_values(self):
        self.assertEqual(_settings_constant("MUSIC_SMOOTHING"), _settings_constant("CSM_ALPHA"))
        self.assertEqual(_settings_constant("ATTENUATION_POWER"), _settings_constant("SIGMOID_GAIN"))


if __name__ == "__main__":
    unittest.main()
