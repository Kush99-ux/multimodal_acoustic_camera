"""
acoustic.music
==============
Real-time MUSIC localization for the miniDSP UMA-16.

This module restores exact behavioral equivalence with the golden reference
implementation (reference_original/uma_live_camera.py).

Signal Processing Pipeline:
  1. STFT: Hann window and rfft
  2. Sub-band selection: 6 center frequencies (500, 1000, 1500, 2000, 2500, 3000 Hz)
     with +-250 Hz bandwidth around each center
  3. CSM: Cross-spectral matrix computed per band and smoothed via EMA (alpha = 0.30)
  4. Regularization and Eigendecomposition: eigh on smoothed CSM
  5. Noise subspace: Minor eigenvectors spanning noise subspace
  6. MUSIC pseudo-spectrum: Steering projection onto noise subspace
  7. Per-band min-max normalization: Ensures all bands contribute equally
  8. Broadband accumulation: Sum of normalized sub-band spectra
  9. Contrast enhancement: Sigmoid shaping (gain = 3.0, center = 0.5)
 10. Peak extraction: Azimuth and elevation corresponding to maximum response

Author: Kush Sahu
Project: Real-Time Multimodal Acoustic Camera
"""

from __future__ import annotations

import time
from typing import Optional
import numpy as np

from acoustic.audio import AudioFrame
from acoustic.models import AcousticFrame, AcousticLocalization
from acoustic.steering import SteeringFactory

from config.settings import (
    SAMPLE_RATE,
    FRAME_SIZE,
    MUSIC_SMOOTHING,
    CSM_ALPHA,
    NUM_SOURCES,
    NOISE_THRESHOLD_DB,
    SIGMOID_GAIN,
    SIGMOID_MIDPOINT,
    FREQ_CENTERS,
    BAND_WIDTH,
    BAND_WEIGHTING_MODE,
)


class MusicLocalizer:
    """Frequency-domain MUSIC localizer for the miniDSP UMA-16 v2."""

    def __init__(
        self,
        sample_rate: int = SAMPLE_RATE,
        frame_size: int = FRAME_SIZE,
        smoothing: float = CSM_ALPHA,
        n_sources: int = NUM_SOURCES,
        noise_threshold_db: float = NOISE_THRESHOLD_DB,
        sigmoid_gain: float = SIGMOID_GAIN,
        sigmoid_midpoint: float = SIGMOID_MIDPOINT,
        band_weighting_mode: str = BAND_WEIGHTING_MODE,
    ) -> None:

        self.sample_rate = int(sample_rate)
        self.frame_size = int(frame_size)
        self.smoothing = float(smoothing)
        self.n_sources = int(n_sources)
        self.noise_threshold_db = float(noise_threshold_db)
        self.sigmoid_gain = float(sigmoid_gain)
        self.sigmoid_midpoint = float(sigmoid_midpoint)
        self.band_weighting_mode = str(band_weighting_mode).lower().strip()

        if self.sample_rate <= 0:
            raise ValueError("sample_rate must be positive.")
        if self.frame_size <= 0:
            raise ValueError("frame_size must be positive.")
        if not 0.0 <= self.smoothing <= 1.0:
            raise ValueError("smoothing must be between 0 and 1.")
        if self.n_sources < 1:
            raise ValueError("n_sources must be at least 1 (signal-subspace dimension).")
        if self.band_weighting_mode not in ("baseline", "energy"):
            raise ValueError(
                f"Unsupported band_weighting_mode: '{band_weighting_mode}'. "
                f"Supported modes: 'baseline', 'energy'."
            )

        # SteeringFactory owns the validated 42 mm UMA-16 geometry.
        self.steering_factory = SteeringFactory()
        self.steering_factory.precompute_matrices()

        self.grid_shape = tuple(self.steering_factory.grid_shape())
        self.az_values = self.steering_factory.get_azimuth_values()
        self.el_values = self.steering_factory.get_elevation_values()

        geometry = self.steering_factory.get_microphone_geometry()
        self.num_mics = int(geometry.pos_total.shape[1])

        if self.num_mics <= 0:
            raise ValueError("Microphone geometry contains no microphones.")
        if self.n_sources >= self.num_mics:
            raise ValueError(
                f"n_sources ({self.n_sources}) must be smaller than the number of "
                f"microphones ({self.num_mics})."
            )

        # Exact 6 center frequencies from golden reference: 500, 1000, 1500, 2000, 2500, 3000 Hz
        self.freq_centers = np.array(FREQ_CENTERS, dtype=np.float64)
        self.band_width = float(BAND_WIDTH)
        self.ema_alpha = self.smoothing

        # Cross-spectral matrix temporal history per center frequency
        self._smoothed_csms: dict[float, Optional[np.ndarray]] = {
            float(f): None for f in self.freq_centers
        }
        self.localization_sequence_id = 0
        self.processed_localization_updates = 0
        self._previous_valid_peak: Optional[tuple[int, int]] = None
        self._last_diagnostics: dict[str, object] = {}

        # Precompute FFT bin boundaries for each sub-band (center +- BAND_WIDTH / 2)
        freqs = np.fft.rfftfreq(self.frame_size, 1.0 / self.sample_rate)
        self._band_bins: list[tuple[int, int]] = []
        for center in self.freq_centers:
            f_min = center - (self.band_width / 2.0)
            f_max = center + (self.band_width / 2.0)
            idx_low = int(np.argmin(np.abs(freqs - f_min)))
            idx_high = int(np.argmin(np.abs(freqs - f_max)))
            if idx_low == idx_high:
                idx_high += 1
            self._band_bins.append((idx_low, idx_high))

        print(f"[MUSIC] Initialized with {self.num_mics} microphones")
        print(f"[MUSIC] Frame size: {self.frame_size} samples @ {self.sample_rate} Hz")
        print(f"[MUSIC] Sub-band centers: {list(self.freq_centers)} Hz (width: {self.band_width} Hz)")
        print(f"[MUSIC] Noise threshold: {self.noise_threshold_db} dB, EMA alpha: {self.ema_alpha}")

    # ------------------------------------------------------------------
    # Signal Level (dB)
    # ------------------------------------------------------------------

    @staticmethod
    def calculate_db_level(signal: np.ndarray) -> float:
        """Calculate RMS sound pressure level in dB offset to positive range."""
        rms = float(np.sqrt(np.mean(signal ** 2)))
        return float(20.0 * np.log10(rms + 1e-9) + 90.0)

    # ------------------------------------------------------------------
    # Frequency / CSM
    # ------------------------------------------------------------------

    def _compute_band_csm(
        self,
        spectrum: np.ndarray,
        idx_low: int,
        idx_high: int,
    ) -> np.ndarray:
        """
        Compute spatial CSM by averaging FFT-bin outer products inside one band.
        spectrum shape: (channels, freq_bins)
        """
        X_band = spectrum[:, idx_low:idx_high]
        bin_count = X_band.shape[1]
        if bin_count == 0:
            return np.zeros((self.num_mics, self.num_mics), dtype=np.complex128)

        # X_band @ X_band^H / N_bins
        csm = (X_band @ X_band.conj().T) / float(bin_count)
        # Enforce exact Hermiticity
        csm = 0.5 * (csm + csm.conj().T)
        return csm

    def _smooth_csm(
        self,
        center_freq: float,
        csm_instant: np.ndarray,
    ) -> np.ndarray:
        """Apply exponential moving average to the cross-spectral matrix."""
        previous = self._smoothed_csms.get(center_freq)
        if previous is None:
            smoothed = csm_instant.copy()
        else:
            smoothed = (
                (1.0 - self.ema_alpha) * previous
                + self.ema_alpha * csm_instant
            )
        self._smoothed_csms[center_freq] = smoothed
        return smoothed

    # ------------------------------------------------------------------
    # State Management
    # ------------------------------------------------------------------

    def reset_csm_state(self) -> None:
        """Clear all per-frequency temporal CSM history."""
        for f in self.freq_centers:
            self._smoothed_csms[float(f)] = None

    # ------------------------------------------------------------------
    # MUSIC Core
    # ------------------------------------------------------------------

    def _music_band_spectrum(
        self,
        csm: np.ndarray,
        steering: np.ndarray,
    ) -> np.ndarray:
        """
        Compute MUSIC pseudo-spectrum for one frequency band.
        csm: (16, 16) smoothed covariance matrix
        steering: (16, N_grid) steering matrix for this center frequency
        Returns: (N_grid,) unnormalized pseudo-spectrum
        """
        # Regularize to avoid singular matrix
        R = csm + 1e-10 * np.eye(self.num_mics)

        # eigh returns eigenvalues in ascending order
        eigvals, eigvecs = np.linalg.eigh(R)

        # Noise subspace: all eigenvectors except the n_sources largest
        # (signal subspace). NUM_SOURCES = 1 gives the original (16, 15).
        n_signal = int(getattr(self, "n_sources", 1))
        if not 1 <= n_signal < eigvecs.shape[1]:
            raise ValueError(
                f"n_sources ({n_signal}) must be in [1, {eigvecs.shape[1] - 1}]."
            )
        noise_subspace = eigvecs[:, : eigvecs.shape[1] - n_signal]

        # Project steering vectors onto noise subspace: (15, 16) @ (16, N_grid) -> (15, N_grid)
        projection = noise_subspace.conj().T @ steering

        # Denominator: sum of squared projections
        denominator = np.sum(np.abs(projection) ** 2, axis=0) + 1e-12

        return 1.0 / denominator

    # ------------------------------------------------------------------
    # Localization
    # ------------------------------------------------------------------

    def localize(self, frame: np.ndarray) -> np.ndarray:
        """
        Compute the normalized 2-D MUSIC heatmap across the angular grid.

        Input:
            frame: shape (FRAME_SIZE, 16)
        Output:
            heatmap: shape (grid_el, grid_az) normalized to [0, 1]
        """
        heatmap, _ = self.localize_with_peak(frame)
        return heatmap

    def localize_with_peak(
        self,
        frame: np.ndarray,
    ) -> tuple[np.ndarray, dict[str, float | int | bool]]:
        """
        Execute the complete MUSIC localization pipeline with noise-gating,
        per-band min-max normalization, sigmoid contrast enhancement, and peak extraction.
        """
        data = np.asarray(frame, dtype=np.float64)
        if data.ndim == 1:
            data = data[:, None]

        if data.shape[0] != self.frame_size:
            raise ValueError(
                f"Expected {self.frame_size} samples, received {data.shape[0]}."
            )
        if data.shape[1] != self.num_mics:
            raise ValueError(
                f"Expected {self.num_mics} microphones, received {data.shape[1]}."
            )

        current_db = self.calculate_db_level(data)
        input_finite_fraction = float(np.isfinite(data).mean()) if data.size else 0.0

        # Noise floor gating: below threshold, skip MUSIC and reset CSM history
        if current_db < self.noise_threshold_db:
            self.reset_csm_state()
            self._previous_valid_peak = None
            self.processed_localization_updates += 1
            empty_heatmap = np.zeros(self.grid_shape, dtype=np.float64)
            center_col = len(self.az_values) // 2
            center_row = len(self.el_values) // 2
            self._last_diagnostics = {
                "processed_localization_updates": self.processed_localization_updates,
                "noise_threshold_passed": False,
                "music_status": "noise_gated",
                "noise_threshold_db": float(self.noise_threshold_db),
                "input_finite_fraction": input_finite_fraction,
                "csm_history_reset": True,
                "spectrum_flat": True,
                "combined_spectrum_before_global_normalization_min": 0.0,
                "combined_spectrum_before_global_normalization_max": 0.0,
                "normalized_spectrum_min": 0.0,
                "normalized_spectrum_max": 0.0,
                "peak_grid_index": [center_row, center_col],
                "peak_response_normalized": 0.0,
                "second_peak_response_normalized": 0.0,
                "peak_separation_normalized": 0.0,
                "peak_ratio_normalized": 0.0,
                "band_peak_indices": [],
                "band_peak_agreement": None,
                "previous_valid_peak_available": False,
                "peak_movement_grid_cells": None,
                "peak_movement_degrees": None,
                **self._empty_local_peak_diagnostics(),
            }
            peak = {
                "azimuth": float(self.az_values[center_col]),
                "elevation": float(self.el_values[center_row]),
                "value": 0.0,
                "row": center_row,
                "column": center_col,
                "db": current_db,
                "valid": False,
            }
            return empty_heatmap, peak

        # Step 1: STFT with Hann window
        window = np.hanning(self.frame_size)[:, None]
        windowed = data * window
        fft_out = np.fft.rfft(windowed, axis=0)  # (bins, channels)
        spectrum = fft_out.T  # (channels, bins)

        n_grid_points = self.grid_shape[0] * self.grid_shape[1]
        total_spectrum = np.zeros(n_grid_points, dtype=np.float64)
        band_peak_indices: list[dict[str, float | int]] = []

        # Step 2: Accumulate across 6 sub-bands
        if self.band_weighting_mode == "baseline":
            # Golden Reference Baseline: unweighted sum of normalized sub-band spectra
            for i, center in enumerate(self.freq_centers):
                idx_low, idx_high = self._band_bins[i]
                if idx_high <= idx_low:
                    continue

                csm_inst = self._compute_band_csm(spectrum, idx_low, idx_high)
                csm_smooth = self._smooth_csm(float(center), csm_inst)

                # Steering matrix precomputed for this exact center frequency
                steering = self.steering_factory.get_matrix(float(center))

                # MUSIC pseudo-spectrum for this band
                spectrum_band = self._music_band_spectrum(csm_smooth, steering)

                band_peak_index = int(np.argmax(spectrum_band))
                band_spectrum_min = float(np.min(spectrum_band))
                band_spectrum_max = float(np.max(spectrum_band))
                band_row, band_column = np.unravel_index(band_peak_index, self.grid_shape)
                band_peak_indices.append({
                    "frequency_hz": float(center),
                    "flat_index": band_peak_index,
                    "row": int(band_row),
                    "column": int(band_column),
                    "raw_peak_value": float(spectrum_band[band_peak_index]),
                    "raw_spectrum_min": band_spectrum_min,
                    "raw_spectrum_max": band_spectrum_max,
                })

                # EXACT PER-BAND MIN-MAX NORMALIZATION (Golden Reference)
                s_min = float(np.min(spectrum_band))
                s_max = float(np.max(spectrum_band))
                if s_max > s_min:
                    spectrum_band = (spectrum_band - s_min) / (s_max - s_min)

                total_spectrum += spectrum_band

        elif self.band_weighting_mode == "energy":
            # Candidate Variant: physical spectral energy-weighted accumulation
            band_energies = []
            band_spectra = []
            for i, center in enumerate(self.freq_centers):
                idx_low, idx_high = self._band_bins[i]
                if idx_high <= idx_low:
                    continue

                x_b = spectrum[:, idx_low:idx_high]
                energy = float(np.sum(np.abs(x_b) ** 2))
                band_energies.append(energy)

                csm_inst = self._compute_band_csm(spectrum, idx_low, idx_high)
                csm_smooth = self._smooth_csm(float(center), csm_inst)

                steering = self.steering_factory.get_matrix(float(center))
                spectrum_band = self._music_band_spectrum(csm_smooth, steering)

                band_peak_index = int(np.argmax(spectrum_band))
                band_spectrum_min = float(np.min(spectrum_band))
                band_spectrum_max = float(np.max(spectrum_band))
                band_row, band_column = np.unravel_index(band_peak_index, self.grid_shape)
                band_peak_indices.append({
                    "frequency_hz": float(center),
                    "flat_index": band_peak_index,
                    "row": int(band_row),
                    "column": int(band_column),
                    "raw_peak_value": float(spectrum_band[band_peak_index]),
                    "raw_spectrum_min": band_spectrum_min,
                    "raw_spectrum_max": band_spectrum_max,
                })

                s_min = float(np.min(spectrum_band))
                s_max = float(np.max(spectrum_band))
                if s_max > s_min:
                    norm_spec = (spectrum_band - s_min) / (s_max - s_min + 1e-12)
                else:
                    norm_spec = spectrum_band
                band_spectra.append(norm_spec)

            tot_energy = sum(band_energies) + 1e-12
            for i in range(len(band_spectra)):
                weight = band_energies[i] / tot_energy
                total_spectrum += weight * band_spectra[i]

        # Read-only diagnostics are measured before global normalization.
        raw_combined_min = float(np.min(total_spectrum))
        raw_combined_max = float(np.max(total_spectrum))
        combined_before_normalization = total_spectrum.copy()

        # Step 3: Global min-max normalization to [0, 1]
        t_min = float(np.min(total_spectrum))
        t_max = float(np.max(total_spectrum))
        if t_max > t_min:
            total_spectrum = (total_spectrum - t_min) / (t_max - t_min + 1e-9)

        # Step 4: Sigmoid contrast enhancement (gain=3.0, center=0.5)
        total_spectrum = 1.0 / (
            1.0 + np.exp(-self.sigmoid_gain * (total_spectrum - self.sigmoid_midpoint))
        )

        # Re-normalize to [0, 1]
        f_min = float(np.min(total_spectrum))
        f_max = float(np.max(total_spectrum))
        if f_max > f_min:
            total_spectrum = (total_spectrum - f_min) / (f_max - f_min + 1e-9)
        normalized_spectrum_min = float(np.min(total_spectrum))
        normalized_spectrum_max = float(np.max(total_spectrum))

        # Reshape to 2D grid: (76 rows elevation, 101 cols azimuth)
        heatmap = total_spectrum.reshape(self.grid_shape)
        heatmap = np.nan_to_num(heatmap, nan=0.0, posinf=0.0, neginf=0.0)

        # Peak extraction
        peak_idx = int(np.argmax(total_spectrum))
        row, column = np.unravel_index(peak_idx, self.grid_shape)
        value = float(heatmap[row, column])
        azimuth = float(self.az_values[column])
        elevation = float(self.el_values[row])

        peak = {
            "azimuth": azimuth,
            "elevation": elevation,
            "value": value,
            "row": int(row),
            "column": int(column),
            "db": current_db,
            "valid": True,
        }

        # Legacy fields (kept for trace compatibility): the second-largest grid
        # VALUE, which is usually the cell next to the peak, so this
        # "separation" is not a peak-discrimination measure. See the
        # local_peak_* diagnostics below for that.
        second_peak_value = (
            float(np.partition(total_spectrum, -2)[-2])
            if total_spectrum.size > 1
            else value
        )
        peak_separation = float(value - second_peak_value)
        local_peak_diagnostics = self._local_peak_diagnostics(
            heatmap, int(row), int(column), combined_before_normalization
        )
        band_agreement = (
            sum(item["flat_index"] == peak_idx for item in band_peak_indices)
            / len(band_peak_indices)
            if band_peak_indices
            else None
        )
        previous_peak = self._previous_valid_peak
        movement_cells = None
        movement_degrees = None
        if previous_peak is not None:
            movement_cells = float(np.hypot(row - previous_peak[0], column - previous_peak[1]))
            movement_degrees = float(np.hypot(
                self.el_values[row] - self.el_values[previous_peak[0]],
                self.az_values[column] - self.az_values[previous_peak[1]],
            ))
        self._previous_valid_peak = (int(row), int(column))
        self.processed_localization_updates += 1
        self._last_diagnostics = {
            "processed_localization_updates": self.processed_localization_updates,
            "music_status": "flat_spectrum" if normalized_spectrum_max <= normalized_spectrum_min else "valid",
            "noise_threshold_db": float(self.noise_threshold_db),
            "input_finite_fraction": input_finite_fraction,
            "noise_threshold_passed": True,
            "csm_history_reset": False,
            "spectrum_flat": bool(normalized_spectrum_max <= normalized_spectrum_min),
            "combined_spectrum_before_global_normalization_min": raw_combined_min,
            "combined_spectrum_before_global_normalization_max": raw_combined_max,
            "normalized_spectrum_min": normalized_spectrum_min,
            "normalized_spectrum_max": normalized_spectrum_max,
            "peak_grid_index": [int(row), int(column)],
            "peak_response_normalized": value,
            "second_peak_response_normalized": second_peak_value,
            "peak_separation_normalized": peak_separation,
            "peak_ratio_normalized": float(value / max(second_peak_value, 1e-12)),
            "band_peak_indices": band_peak_indices,
            "band_peak_agreement": band_agreement,
            "previous_valid_peak_available": previous_peak is not None,
            "peak_movement_grid_cells": movement_cells,
            "peak_movement_degrees": movement_degrees,
            **local_peak_diagnostics,
        }

        return heatmap, peak

    # ------------------------------------------------------------------
    # Peak-validity diagnostics (C-11) -- reported only, never gating
    # ------------------------------------------------------------------

    @staticmethod
    def _empty_local_peak_diagnostics() -> dict:
        return {
            "local_peak_count": 0,
            "second_local_peak_response_normalized": None,
            "second_local_peak_grid_index": None,
            "local_peak_separation_normalized": None,
            "peak_to_median_ratio": None,
            "peak_on_grid_edge": None,
            "peak_grid_edges": [],
        }

    @staticmethod
    def _local_peak_diagnostics(
        heatmap: np.ndarray,
        peak_row: int,
        peak_column: int,
        combined_spectrum: np.ndarray,
    ) -> dict:
        """
        Describe how distinct the selected peak is. These values do NOT
        change ``valid``, the heatmap or the selected direction; no
        thresholds are applied.

        local_peak_count
            Number of 8-neighbour local maxima (including the global peak).
        second_local_peak_*
            Strongest local maximum other than the global peak (a genuine
            competing lobe, unlike the legacy second-largest-cell value).
        local_peak_separation_normalized
            Global peak minus second local peak, on the normalized heatmap.
        peak_to_median_ratio
            Peak / median of the combined spectrum before global
            normalization (None if the median is not positive).
        peak_on_grid_edge / peak_grid_edges
            Whether the peak lies on the search-grid boundary, where the
            true direction may be outside the searched field of view.
        """
        values = np.asarray(heatmap, dtype=np.float64)
        rows, columns = values.shape
        padded = np.pad(values, 1, mode="constant", constant_values=-np.inf)
        neighbour_max = np.full(values.shape, -np.inf)
        for d_row in (-1, 0, 1):
            for d_column in (-1, 0, 1):
                if d_row == 0 and d_column == 0:
                    continue
                neighbour_max = np.maximum(
                    neighbour_max,
                    padded[1 + d_row : 1 + d_row + rows, 1 + d_column : 1 + d_column + columns],
                )
        local_maxima = values >= neighbour_max
        local_peak_count = int(np.count_nonzero(local_maxima))

        others = local_maxima.copy()
        others[peak_row, peak_column] = False
        if np.any(others):
            second_index = int(np.argmax(np.where(others, values, -np.inf)))
            second_row, second_column = np.unravel_index(second_index, values.shape)
            second_value = float(values[second_row, second_column])
            second_grid_index = [int(second_row), int(second_column)]
            separation = float(values[peak_row, peak_column] - second_value)
        else:
            second_value = None
            second_grid_index = None
            separation = None

        combined = np.asarray(combined_spectrum, dtype=np.float64).ravel()
        median = float(np.median(combined)) if combined.size else 0.0
        peak_combined = float(combined[peak_row * columns + peak_column]) if combined.size else 0.0
        ratio = float(peak_combined / median) if median > 0.0 else None

        edges = []
        if peak_row == 0:
            edges.append("elevation_min")
        if peak_row == rows - 1:
            edges.append("elevation_max")
        if peak_column == 0:
            edges.append("azimuth_min")
        if peak_column == columns - 1:
            edges.append("azimuth_max")

        return {
            "local_peak_count": local_peak_count,
            "second_local_peak_response_normalized": second_value,
            "second_local_peak_grid_index": second_grid_index,
            "local_peak_separation_normalized": separation,
            "peak_to_median_ratio": ratio,
            "peak_on_grid_edge": bool(edges),
            "peak_grid_edges": edges,
        }

    def get_peak_position(
        self,
        heatmap: np.ndarray,
    ) -> dict[str, float | int | bool]:
        """Return the strongest MUSIC position from an existing heatmap."""
        heatmap = np.asarray(heatmap)
        if heatmap.ndim != 2:
            raise ValueError("Heatmap must be 2-dimensional.")
        if heatmap.shape != self.grid_shape:
            raise ValueError(
                f"Expected heatmap shape {self.grid_shape}, received {heatmap.shape}."
            )

        peak_idx = int(np.argmax(heatmap))
        row, column = np.unravel_index(peak_idx, heatmap.shape)
        value = float(heatmap[row, column])

        return {
            "azimuth": float(self.az_values[column]),
            "elevation": float(self.el_values[row]),
            "value": value,
            "row": int(row),
            "column": int(column),
            "valid": value > 0.0,
        }

    # ------------------------------------------------------------------
    # AudioFrame Integration
    # ------------------------------------------------------------------

    def localize_audio_frame(
        self,
        audio_frame: AudioFrame,
    ) -> AcousticFrame:
        """Convert one AudioFrame into a project AcousticFrame."""
        if not isinstance(audio_frame, AudioFrame):
            raise TypeError("localize_audio_frame expects an AudioFrame.")

        self.localization_sequence_id += 1
        sequence_id = self.localization_sequence_id
        processing_start = time.perf_counter()

        data = np.asarray(audio_frame.data)
        if data.ndim != 2:
            raise ValueError("AudioFrame data must be 2-dimensional.")
        if data.shape != (self.frame_size, self.num_mics):
            raise ValueError(
                f"Expected audio shape ({self.frame_size}, {self.num_mics}), received {data.shape}."
            )

        heatmap, peak = self.localize_with_peak(data)
        processing_end = time.perf_counter()
        processing_time = processing_end - processing_start

        confidence = float(np.clip(peak["value"], 0.0, 1.0))
        is_valid = bool(peak["valid"])

        localization = AcousticLocalization(
            x=0.0,
            y=0.0,
            z=0.0,
            response=float(peak["value"]),
            frequency=None,
            confidence=confidence,
            valid=is_valid,
            source_count=self.n_sources,
        )

        return AcousticFrame(
            frame_id=audio_frame.frame_id,
            timestamp=audio_frame.timestamp,
            localization=localization,
            sample_rate=float(self.sample_rate),
            frame_size=int(self.frame_size),
            processing_time=processing_time,
            heatmap=heatmap,
            metadata={
                "source": "MusicLocalizer",
                "peak_row": int(peak["row"]),
                "peak_column": int(peak["column"]),
                "azimuth_deg": float(peak["azimuth"]),
                "elevation_deg": float(peak["elevation"]),
                "heatmap_shape": tuple(int(v) for v in heatmap.shape),
                "heatmap": heatmap,
                "num_microphones": self.num_mics,
                "num_frequencies": len(self.freq_centers),
                "db_level": float(peak.get("db", 0.0)),
                "valid": is_valid,
                "audio_frame_id": int(audio_frame.frame_id),
                "localization_sequence_id": sequence_id,
                "result_timestamp": processing_end,
                "music_processing_start_timestamp": processing_start,
                "music_processing_end_timestamp": processing_end,
                "music_processing_duration_ms": processing_time * 1000.0,
                "audio_callback_arrival_timestamp": float(audio_frame.timestamp),
                "audio_callback_block_sequence": int(audio_frame.callback_block_sequence),
                "audio_sample_start_index": int(audio_frame.sample_start_index),
                "audio_sample_end_index": int(audio_frame.sample_end_index),
                "audio_window_sample_count": int(audio_frame.sample_count),
                "audio_input_samples_received": int(audio_frame.input_samples_received),
                "audio_buffer_occupancy": int(audio_frame.buffer_occupancy),
                "audio_buffer_capacity": int(audio_frame.buffer_capacity),
                "audio_skipped_windows": int(audio_frame.skipped_windows),
                "audio_total_skipped_windows": int(audio_frame.total_skipped_windows),
                "audio_ring_overwrite_samples": int(audio_frame.ring_overwrite_samples),
                "audio_portaudio_overflow_count": int(audio_frame.overflow_count),
                **self._last_diagnostics,
            },
        )
