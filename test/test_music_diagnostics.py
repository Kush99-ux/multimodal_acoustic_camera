"""Synthetic checks for read-only MUSIC peak diagnostics."""

from __future__ import annotations

import sys
import types
import unittest
from unittest.mock import patch

import numpy as np


_settings = types.ModuleType("config.settings")
_setting_values = {
    "SAMPLE_RATE": 48000,
    "NUM_CHANNELS": 16,
    "FRAME_SIZE": 4,
    "HOP_SIZE": 2,
    "MUSIC_SMOOTHING": 0.3,
    "CSM_ALPHA": 0.3,
    "NUM_SOURCES": 1,
    "NOISE_THRESHOLD_DB": -1000.0,
    "SIGMOID_GAIN": 3.0,
    "SIGMOID_MIDPOINT": 0.5,
    "FREQ_CENTERS": (500, 1000),
    "BAND_WIDTH": 500,
    "BAND_WEIGHTING_MODE": "baseline",
    "FREQ_MIN": 500,
    "FREQ_MAX": 1000,
    "FREQ_STEP": 500,
    "GRID_X_MIN": -1.0,
    "GRID_X_MAX": 1.0,
    "GRID_Y_MIN": -1.0,
    "GRID_Y_MAX": 1.0,
    "GRID_INCREMENT": 0.1,
    "SPEED_OF_SOUND": 343.0,
    "CAMERA_FOV_H": 50.0,
    "CAMERA_FOV_V": 37.5,
    "ACOUSTIC_GRID_AZIMUTH_CENTER_DEG": 90.0,
    "ACOUSTIC_GRID_ELEVATION_CENTER_DEG": 0.0,
    "ACOUSTIC_GRID_STEP_DEG": 0.5,
}
for _name, _value in _setting_values.items():
    setattr(_settings, _name, _value)

# The localizer is built with object.__new__, so Acoular and PortAudio are
# never needed; stubbing them keeps this test free of audio-device setup.
with patch.dict(sys.modules, {
    "config.settings": _settings,
    "acoular": types.ModuleType("acoular"),
    "sounddevice": types.ModuleType("sounddevice"),
}):
    from acoustic.audio import AudioFrame
    from acoustic.music import MusicLocalizer


class _SteeringStub:
    def get_matrix(self, _frequency):
        return np.ones((1, 4), dtype=np.complex128)


def _localizer():
    localizer = object.__new__(MusicLocalizer)
    localizer.frame_size = 4
    localizer.num_mics = 1
    localizer.noise_threshold_db = -1000.0
    localizer.freq_centers = np.asarray([500.0, 1000.0])
    localizer._band_bins = [(0, 1), (1, 2)]
    localizer.band_weighting_mode = "baseline"
    localizer.steering_factory = _SteeringStub()
    localizer.grid_shape = (2, 2)
    localizer.az_values = np.asarray([70.0, 110.0])
    localizer.el_values = np.asarray([-10.0, 10.0])
    localizer.ema_alpha = 0.3
    localizer._smoothed_csms = {500.0: None, 1000.0: None}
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


class MusicDiagnosticsTests(unittest.TestCase):
    def test_peak_and_band_metrics_do_not_change_heatmap_math(self):
        localizer = _localizer()
        band_spectra = [
            np.asarray([1.0, 2.0, 4.0, 3.0]),
            np.asarray([1.0, 4.0, 2.0, 3.0]),
        ]
        localizer._music_band_spectrum = lambda *_args: band_spectra.pop(0).copy()

        normalized_bands = []
        for spectrum in ([1.0, 2.0, 4.0, 3.0], [1.0, 4.0, 2.0, 3.0]):
            values = np.asarray(spectrum, dtype=np.float64)
            normalized_bands.append((values - values.min()) / (values.max() - values.min()))
        expected = normalized_bands[0] + normalized_bands[1]
        expected = (expected - expected.min()) / (expected.max() - expected.min() + 1e-9)
        expected = 1.0 / (1.0 + np.exp(-3.0 * (expected - 0.5)))
        expected = (expected - expected.min()) / (expected.max() - expected.min() + 1e-9)

        heatmap, peak = localizer.localize_with_peak(np.ones((4, 1), dtype=np.float32))
        np.testing.assert_allclose(heatmap.reshape(-1), expected)
        self.assertEqual(peak["row"], 0)
        self.assertEqual(peak["column"], 1)
        self.assertAlmostEqual(localizer._last_diagnostics["peak_separation_normalized"], 0.0)
        self.assertAlmostEqual(localizer._last_diagnostics["band_peak_agreement"], 0.5)
        self.assertEqual(
            [entry["flat_index"] for entry in localizer._last_diagnostics["band_peak_indices"]],
            [2, 1],
        )

    def test_noise_gate_is_identified_and_resets_peak_tracking(self):
        localizer = _localizer()
        del localizer.calculate_db_level
        localizer._previous_valid_peak = (1, 1)
        localizer.noise_threshold_db = 15.0

        heatmap, peak = localizer.localize_with_peak(np.zeros((4, 1), dtype=np.float32))
        self.assertFalse(peak["valid"])
        self.assertFalse(localizer._last_diagnostics["noise_threshold_passed"])
        self.assertEqual(localizer._last_diagnostics["music_status"], "noise_gated")
        self.assertTrue(localizer._last_diagnostics["csm_history_reset"])
        self.assertIsNone(localizer._previous_valid_peak)
        self.assertTrue(np.all(heatmap == 0.0))

    def test_noise_gated_heatmap_is_zero_and_localizer_failure_is_not_a_gate(self):
        localizer = _localizer()
        del localizer.calculate_db_level
        localizer.noise_threshold_db = 15.0
        heatmap, _peak = localizer.localize_with_peak(np.zeros((4, 1), dtype=np.float32))
        self.assertTrue(np.all(heatmap == 0.0))
        self.assertEqual(localizer._last_diagnostics["music_status"], "noise_gated")

        def fail(_data):
            raise ArithmeticError("synthetic failure")

        localizer.calculate_db_level = fail
        with self.assertRaises(ArithmeticError):
            localizer.localize_with_peak(np.ones((4, 1), dtype=np.float32))

    def test_localized_result_keeps_audio_and_result_identity_together(self):
        localizer = _localizer()
        spectra = [
            np.asarray([1.0, 2.0, 4.0, 3.0]),
            np.asarray([1.0, 4.0, 2.0, 3.0]),
        ]
        localizer._music_band_spectrum = lambda *_args: spectra.pop(0).copy()
        audio_frame = AudioFrame(
            data=np.ones((4, 1), dtype=np.float32),
            timestamp=12.5,
            frame_id=17,
            callback_block_sequence=8,
            sample_start_index=100,
            sample_end_index=104,
            buffer_occupancy=6,
            buffer_capacity=12,
            skipped_windows=2,
            overflow_count=1,
            total_skipped_windows=4,
        )

        result = localizer.localize_audio_frame(audio_frame)
        self.assertEqual(result.frame_id, 17)
        self.assertEqual(result.timestamp, 12.5)
        self.assertEqual(result.metadata["audio_frame_id"], 17)
        self.assertEqual(result.metadata["localization_sequence_id"], 1)
        self.assertEqual(result.metadata["audio_callback_block_sequence"], 8)
        self.assertEqual(result.metadata["audio_skipped_windows"], 2)
        self.assertIsNotNone(result.metadata["result_timestamp"])
        self.assertEqual(result.metadata["heatmap"].shape, (2, 2))


if __name__ == "__main__":
    unittest.main()
