"""C-11 peak-validity diagnostics and C-12 NUM_SOURCES, on synthetic data.

The diagnostics must describe peaks without changing ``valid``, the heatmap
or the selected direction (no gating thresholds).
"""

from __future__ import annotations

import sys
import types
import unittest
from unittest.mock import patch

import numpy as np


_settings = types.ModuleType("config.settings")
for _name, _value in {
    "SAMPLE_RATE": 48000, "NUM_CHANNELS": 16, "FRAME_SIZE": 4, "HOP_SIZE": 2,
    "MUSIC_SMOOTHING": 0.3, "CSM_ALPHA": 0.3, "NUM_SOURCES": 1,
    "NOISE_THRESHOLD_DB": -1000.0, "SIGMOID_GAIN": 3.0, "SIGMOID_MIDPOINT": 0.5,
    "FREQ_CENTERS": (500, 1000), "BAND_WIDTH": 500, "BAND_WEIGHTING_MODE": "baseline",
    "FREQ_MIN": 500, "FREQ_MAX": 1000, "FREQ_STEP": 500,
    "GRID_X_MIN": -1.0, "GRID_X_MAX": 1.0, "GRID_Y_MIN": -1.0, "GRID_Y_MAX": 1.0,
    "GRID_INCREMENT": 0.1, "SPEED_OF_SOUND": 343.0,
    "CAMERA_FOV_H": 50.0, "CAMERA_FOV_V": 37.5,
    "ACOUSTIC_GRID_AZIMUTH_CENTER_DEG": 90.0, "ACOUSTIC_GRID_ELEVATION_CENTER_DEG": 0.0,
    "ACOUSTIC_GRID_STEP_DEG": 0.5,
}.items():
    setattr(_settings, _name, _value)

with patch.dict(sys.modules, {
    "config.settings": _settings,
    "acoular": types.ModuleType("acoular"),
    "sounddevice": types.ModuleType("sounddevice"),
}):
    from acoustic.music import MusicLocalizer


def _blob(shape, row, column, sigma=2.0, amplitude=1.0):
    rows, columns = np.indices(shape)
    return amplitude * np.exp(-((rows - row) ** 2 + (columns - column) ** 2) / (2 * sigma ** 2))


class LocalPeakDiagnosticsTests(unittest.TestCase):
    diagnose = staticmethod(MusicLocalizer._local_peak_diagnostics)

    def test_single_lobe_has_no_competing_peak(self):
        heatmap = _blob((30, 40), 15, 20)
        result = self.diagnose(heatmap, 15, 20, heatmap.ravel() + 0.1)
        self.assertEqual(result["local_peak_count"], 1)
        self.assertIsNone(result["second_local_peak_response_normalized"])
        self.assertIsNone(result["local_peak_separation_normalized"])
        self.assertFalse(result["peak_on_grid_edge"])
        self.assertEqual(result["peak_grid_edges"], [])

    def test_second_lobe_is_found_instead_of_an_adjacent_cell(self):
        heatmap = _blob((30, 40), 10, 10) + _blob((30, 40), 20, 30, amplitude=0.6)
        result = self.diagnose(heatmap, 10, 10, heatmap.ravel())
        self.assertEqual(result["local_peak_count"], 2)
        self.assertEqual(result["second_local_peak_grid_index"], [20, 30])
        self.assertAlmostEqual(result["second_local_peak_response_normalized"], heatmap[20, 30])
        self.assertAlmostEqual(
            result["local_peak_separation_normalized"], heatmap[10, 10] - heatmap[20, 30]
        )
        # The legacy "second largest value" is the adjacent cell, nearly equal to the peak.
        legacy_second = np.partition(heatmap.ravel(), -2)[-2]
        self.assertLess(heatmap[10, 10] - legacy_second, result["local_peak_separation_normalized"])

    def test_grid_edge_peaks_are_flagged_with_their_side(self):
        heatmap = _blob((30, 40), 0, 39)
        result = self.diagnose(heatmap, 0, 39, heatmap.ravel())
        self.assertTrue(result["peak_on_grid_edge"])
        self.assertEqual(result["peak_grid_edges"], ["elevation_min", "azimuth_max"])

    def test_peak_to_median_ratio_uses_the_combined_spectrum(self):
        heatmap = _blob((10, 10), 5, 5)
        combined = np.full(100, 2.0)
        combined[5 * 10 + 5] = 8.0
        result = self.diagnose(heatmap, 5, 5, combined)
        self.assertAlmostEqual(result["peak_to_median_ratio"], 4.0)
        result = self.diagnose(heatmap, 5, 5, np.zeros(100))
        self.assertIsNone(result["peak_to_median_ratio"])


def _localizer(grid_shape=(4, 5)):
    localizer = object.__new__(MusicLocalizer)
    localizer.frame_size = 4
    localizer.num_mics = 1
    localizer.noise_threshold_db = -1000.0
    localizer.freq_centers = np.asarray([500.0])
    localizer._band_bins = [(0, 1)]
    localizer.band_weighting_mode = "baseline"
    localizer.steering_factory = types.SimpleNamespace(get_matrix=lambda _f: None)
    localizer.grid_shape = grid_shape
    localizer.az_values = np.linspace(65.0, 115.0, grid_shape[1])
    localizer.el_values = np.linspace(-18.75, 18.75, grid_shape[0])
    localizer.ema_alpha = 0.3
    localizer._smoothed_csms = {500.0: None}
    localizer.sigmoid_gain = 3.0
    localizer.sigmoid_midpoint = 0.5
    localizer.n_sources = 1
    localizer.sample_rate = 48000
    localizer._previous_valid_peak = None
    localizer.processed_localization_updates = 0
    localizer.localization_sequence_id = 0
    localizer._last_diagnostics = {}
    localizer._compute_band_csm = lambda *_args: np.ones((1, 1), dtype=np.complex128)
    localizer._smooth_csm = lambda _freq, csm: csm
    localizer.calculate_db_level = lambda _data: 60.0
    return localizer


class DiagnosticsDoNotGateTests(unittest.TestCase):
    def test_edge_peak_stays_valid_and_heatmap_is_unchanged(self):
        localizer = _localizer()
        spectrum = np.arange(20, dtype=np.float64)  # maximum in the last cell (grid corner)
        localizer._music_band_spectrum = lambda *_args: spectrum.copy()
        heatmap, peak = localizer.localize_with_peak(np.ones((4, 1)))

        expected = (spectrum - spectrum.min()) / (spectrum.max() - spectrum.min())
        expected = (expected - expected.min()) / (expected.max() - expected.min() + 1e-9)
        expected = 1.0 / (1.0 + np.exp(-3.0 * (expected - 0.5)))
        expected = (expected - expected.min()) / (expected.max() - expected.min() + 1e-9)
        np.testing.assert_allclose(heatmap.ravel(), expected)

        self.assertTrue(peak["valid"])                      # not gated
        self.assertEqual((peak["row"], peak["column"]), (3, 4))
        diagnostics = localizer._last_diagnostics
        self.assertTrue(diagnostics["peak_on_grid_edge"])
        self.assertEqual(diagnostics["peak_grid_edges"], ["elevation_max", "azimuth_max"])
        self.assertEqual(diagnostics["music_status"], "valid")
        self.assertIn("peak_separation_normalized", diagnostics)  # legacy field kept

    def test_noise_gated_result_has_empty_local_diagnostics(self):
        localizer = _localizer()
        del localizer.calculate_db_level
        localizer.noise_threshold_db = 15.0
        _heatmap, peak = localizer.localize_with_peak(np.zeros((4, 1)))
        self.assertFalse(peak["valid"])
        diagnostics = localizer._last_diagnostics
        self.assertIsNone(diagnostics["peak_on_grid_edge"])
        self.assertEqual(diagnostics["local_peak_count"], 0)


class NumSourcesTests(unittest.TestCase):
    @staticmethod
    def _expected(csm, steering, n_signal):
        _values, vectors = np.linalg.eigh(csm + 1e-10 * np.eye(csm.shape[0]))
        noise = vectors[:, :-n_signal]
        return 1.0 / (np.sum(np.abs(noise.conj().T @ steering) ** 2, axis=0) + 1e-12)

    def _case(self):
        rng = np.random.default_rng(7)
        mics, points = 6, 25
        steering = np.exp(1j * rng.uniform(0, 2 * np.pi, (mics, points)))
        sources = steering[:, [3, 17]]
        csm = sources @ sources.conj().T + 0.01 * np.eye(mics)
        return csm, steering

    def _localizer(self, n_sources, mics=6):
        localizer = object.__new__(MusicLocalizer)
        localizer.num_mics = mics
        localizer.n_sources = n_sources
        return localizer

    def test_default_single_source_matches_previous_formula(self):
        csm, steering = self._case()
        result = self._localizer(1)._music_band_spectrum(csm, steering)
        np.testing.assert_allclose(result, self._expected(csm, steering, 1))

    def test_two_sources_use_a_smaller_noise_subspace(self):
        csm, steering = self._case()
        result = self._localizer(2)._music_band_spectrum(csm, steering)
        np.testing.assert_allclose(result, self._expected(csm, steering, 2))
        top_two = set(np.argsort(result)[-2:].tolist())
        self.assertEqual(top_two, {3, 17})

    def test_invalid_source_counts_are_rejected(self):
        csm, steering = self._case()
        for bad in (0, 6, 7):
            with self.subTest(n_sources=bad), self.assertRaises(ValueError):
                self._localizer(bad)._music_band_spectrum(csm, steering)
        with self.assertRaises(ValueError):
            MusicLocalizer(n_sources=0)  # rejected before any steering setup


if __name__ == "__main__":
    unittest.main()
