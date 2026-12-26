"""Deterministic tests for the bounded active-demo audio buffer."""

from __future__ import annotations

import sys
import threading
import time
import types
import unittest
from unittest.mock import patch

import numpy as np


# Keep import-time configuration independent of a developer's ignored settings.
_settings = types.ModuleType("config.settings")
_settings.SAMPLE_RATE = 48000
_settings.NUM_CHANNELS = 16
_settings.FRAME_SIZE = 4096
_settings.HOP_SIZE = 2048
# The ring-buffer tests never open a stream (the stream is a stub), so the
# real sounddevice/PortAudio library is not needed and is never initialised.
with patch.dict(sys.modules, {
    "config.settings": _settings,
    "sounddevice": types.ModuleType("sounddevice"),
}):
    from acoustic.audio import AudioAcquisition
    # Keep the stubbed module: patching it later by its dotted name would import
    # the real acoustic.audio, with the real settings and sounddevice.
    _audio_module = sys.modules["acoustic.audio"]


class _InputStreamStub:
    def stop(self):
        pass

    def close(self):
        pass


def _audio(frame_size=4, hop_size=2, capacity=8, sample_rate=48000):
    audio = AudioAcquisition(
        sample_rate=sample_rate,
        channels=1,
        frame_size=frame_size,
        hop_size=hop_size,
        buffer_capacity_samples=capacity,
    )
    audio.stream = _InputStreamStub()
    audio.started = True
    return audio


def _feed(audio, values, *, overflow=False, input_timestamp=None):
    status = types.SimpleNamespace(input_overflow=overflow)
    block = np.asarray(values, dtype=np.float32).reshape(-1, 1)
    time_info = (
        types.SimpleNamespace(inputBufferAdcTime=input_timestamp)
        if input_timestamp is not None else None
    )
    audio._audio_callback(block, len(block), time_info, status)


class AudioRingBufferTests(unittest.TestCase):
    def test_read_waits_for_a_new_window_arriving_on_the_next_hop(self):
        # 2 / 48 samples per second has the same hop duration as 2048 / 48 kHz.
        audio = _audio(sample_rate=48)
        _feed(audio, [0, 1, 2, 3])
        first = audio.read(timeout=0)
        self.assertEqual(first.frame_id, 1)
        reader_waiting = threading.Event()
        read_results = []
        condition_wait = audio._buffer_condition.wait

        def observed_wait(timeout=None):
            reader_waiting.set()
            return condition_wait(timeout)

        with patch.object(audio._buffer_condition, "wait", side_effect=observed_wait), \
             patch.object(_audio_module.time, "sleep", side_effect=AssertionError("read must not poll")):
            reader = threading.Thread(
                target=lambda: read_results.append(audio.read(timeout=0.05))
            )
            reader.start()
            self.assertTrue(reader_waiting.wait(timeout=0.5))
            _feed(audio, [4, 5])
            reader.join(timeout=0.5)

        self.assertFalse(reader.is_alive())
        frame = read_results[0]
        self.assertIsNotNone(frame)
        self.assertEqual(frame.frame_id, 2)
        self.assertEqual(frame.data[:, 0].tolist(), [2.0, 3.0, 4.0, 5.0])
        self.assertEqual(frame.sample_end_index, 6)
        self.assertEqual(frame.eligible_window_sequence, 2)
        self.assertGreaterEqual(frame.consumer_wake_latency_ms, 0.0)
        self.assertEqual(audio.get_diagnostics()["read_timeout_count"], 0)

    def test_read_timeout_records_no_callback_outcome(self):
        audio = _audio()
        self.assertIsNone(audio.read(timeout=0))
        diagnostics = audio.get_diagnostics()
        self.assertEqual(diagnostics["last_read_outcome"], "timeout_no_callback")
        self.assertEqual(diagnostics["read_timeout_no_callback_count"], 1)
        _feed(audio, [0, 1, 2, 3])
        frame = audio.read(timeout=0)
        self.assertEqual(frame.read_timeout_count, 1)

    def test_unbounded_read_wait_is_woken_by_stream_shutdown(self):
        audio = _audio()
        reader_waiting = threading.Event()
        outcomes = []
        condition_wait = audio._buffer_condition.wait

        def observed_wait(timeout=None):
            reader_waiting.set()
            return condition_wait(timeout)

        def read_frame():
            outcomes.append(audio.read(timeout=None))

        with patch.object(audio._buffer_condition, "wait", side_effect=observed_wait):
            reader = threading.Thread(target=read_frame)
            reader.start()
            self.assertTrue(reader_waiting.wait(timeout=0.5))
            audio.stop()
            reader.join(timeout=0.2)

        self.assertFalse(reader.is_alive())
        self.assertEqual(outcomes, [None])
        _feed(audio, [0, 1, 2, 3])
        self.assertEqual(audio.get_diagnostics()["callback_count"], 0)

    def test_pending_complete_window_is_not_delivered_after_shutdown(self):
        audio = _audio()
        _feed(audio, [0, 1, 2, 3])
        audio.stop()

        with self.assertRaisesRegex(RuntimeError, "stream is not started"):
            audio.read(timeout=0)

        self.assertEqual(audio.get_diagnostics()["frames_returned"], 0)

    def test_callback_error_notifies_waiting_consumer(self):
        audio = _audio()
        reader_waiting = threading.Event()
        errors = []
        condition_wait = audio._buffer_condition.wait

        def observed_wait(timeout=None):
            reader_waiting.set()
            return condition_wait(timeout)

        def read_frame():
            try:
                audio.read(timeout=None)
            except RuntimeError as exc:
                errors.append(str(exc))

        with patch.object(audio._buffer_condition, "wait", side_effect=observed_wait):
            reader = threading.Thread(target=read_frame)
            reader.start()
            self.assertTrue(reader_waiting.wait(timeout=0.5))
            audio._audio_callback(np.zeros((2, 2), dtype=np.float32), 2, None, None)
            reader.join(timeout=0.5)

        self.assertFalse(reader.is_alive())
        self.assertEqual(len(errors), 1)
        self.assertIn("expected 1", errors[0])
        self.assertEqual(audio.get_diagnostics()["last_read_outcome"], "callback_error")

    def test_successful_frame_records_callback_and_signal_metrics(self):
        audio = _audio(frame_size=4, hop_size=2, capacity=8)
        _feed(audio, [[3.0], [4.0], [0.0], [0.0]])
        frame = audio.read(timeout=0)
        self.assertEqual(frame.read_outcome, "frame_returned")
        self.assertEqual(frame.callback_count, 1)
        self.assertEqual(audio.get_diagnostics()["frames_returned"], 1)
        self.assertAlmostEqual(frame.rms, 2.5)
        self.assertEqual(frame.channel_rms, (2.5,))
        self.assertEqual(frame.channel_peak, (4.0,))
        self.assertEqual(frame.input_finite_fraction, 1.0)
        self.assertEqual(frame.eligible_window_sequence, 1)
        self.assertEqual(frame.read_timeout_count, 0)
        self.assertLessEqual(
            frame.callback_arrival_timestamp,
            frame.buffer_write_complete_timestamp,
        )
        self.assertGreaterEqual(frame.callback_lock_wait_ms, 0.0)
        self.assertGreaterEqual(frame.callback_write_duration_ms, 0.0)

    def test_portaudio_input_clock_interval_is_recorded_separately(self):
        audio = _audio(frame_size=4, hop_size=2, capacity=8, sample_rate=48000)
        _feed(audio, [0, 1, 2, 3], input_timestamp=12.0)
        first = audio.read(timeout=0)
        self.assertIsNone(first.callback_input_interval_ms)

        expected_interval = audio.hop_size / audio.sample_rate
        _feed(audio, [4, 5], input_timestamp=12.0 + expected_interval)
        second = audio.read(timeout=0)

        self.assertAlmostEqual(
            second.callback_input_interval_ms,
            expected_interval * 1000.0,
            places=6,
        )

    def test_portaudio_overflow_is_counted_separately_from_timeout(self):
        audio = _audio(frame_size=4, hop_size=2, capacity=8)
        _feed(audio, [1, 2])
        _feed(audio, [3, 4], overflow=True)
        self.assertIsNone(audio.read(timeout=0))
        diagnostics = audio.get_diagnostics()
        self.assertEqual(diagnostics["last_read_outcome"], "timeout_insufficient_samples")
        self.assertEqual(diagnostics["read_timeout_count"], 1)
        self.assertEqual(diagnostics["portaudio_overflow_count"], 1)

    def test_capacity_must_allow_a_full_window_and_one_hop(self):
        with self.assertRaisesRegex(ValueError, r"frame_size \+ hop_size"):
            AudioAcquisition(
                sample_rate=48000,
                channels=1,
                frame_size=4,
                hop_size=2,
                buffer_capacity_samples=5,
            )

    def test_capacity_and_newest_window_with_overlap(self):
        audio = _audio(capacity=8)
        _feed(audio, range(6))

        first = audio.read(timeout=0)
        self.assertEqual(first.frame_id, 1)
        self.assertEqual(first.data[:, 0].tolist(), [2.0, 3.0, 4.0, 5.0])
        self.assertEqual(first.sample_start_index, 2)
        self.assertEqual(first.sample_end_index, 6)
        self.assertEqual(first.callback_block_sequence, 1)
        self.assertEqual(first.input_samples_received, 6)
        self.assertEqual(first.buffer_capacity, 8)
        self.assertEqual(audio.get_buffered_samples(), 6)
        self.assertEqual(audio.buffer_capacity, 8)
        self.assertIsNone(audio.read(timeout=0))

        _feed(audio, [6, 7])
        second = audio.read(timeout=0)
        self.assertEqual(second.frame_id, 2)
        self.assertEqual(second.data[:, 0].tolist(), [4.0, 5.0, 6.0, 7.0])
        self.assertEqual(second.sample_start_index, 4)
        self.assertEqual(second.sample_end_index, 8)
        self.assertEqual(second.skipped_windows, 0)

    def test_wraparound_preserves_chronological_order(self):
        audio = _audio(capacity=6)
        _feed(audio, [0, 1, 2, 3])
        first = audio.read(timeout=0)
        self.assertEqual(first.data[:, 0].tolist(), [0.0, 1.0, 2.0, 3.0])

        _feed(audio, [4, 5, 6, 7, 8, 9])
        wrapped = audio.read(timeout=0)
        self.assertEqual(wrapped.data[:, 0].tolist(), [6.0, 7.0, 8.0, 9.0])
        self.assertEqual(audio.get_ring_overwrite_samples(), 4)

    def test_superseded_windows_are_counted_and_memory_stays_bounded(self):
        audio = _audio(capacity=8)
        _feed(audio, range(20))
        newest = audio.read(timeout=0)
        self.assertEqual(newest.data[:, 0].tolist(), [16.0, 17.0, 18.0, 19.0])
        self.assertEqual(newest.skipped_windows, 8)
        self.assertEqual(newest.total_skipped_windows, 8)
        self.assertEqual(newest.eligible_window_sequence, 9)
        self.assertEqual(audio.get_buffered_samples(), 8)
        self.assertLessEqual(audio.get_buffered_samples(), audio.buffer_capacity)

    def test_shutdown_racing_active_producer_does_not_leak_thread(self):
        audio = _audio(capacity=8)
        callback_pending = threading.Event()
        allow_callback_to_finish = threading.Event()
        callback = audio._audio_callback

        def delayed_callback(*args):
            callback_pending.set()
            allow_callback_to_finish.wait(timeout=0.5)
            callback(*args)

        audio._audio_callback = delayed_callback

        def producer():
            _feed(audio, [1, 2])

        worker = threading.Thread(target=producer)
        worker.start()
        self.assertTrue(callback_pending.wait(timeout=0.5))
        audio.stop()
        allow_callback_to_finish.set()
        worker.join(timeout=0.5)

        self.assertFalse(worker.is_alive())
        self.assertFalse(audio.started)
        self.assertEqual(audio.get_diagnostics()["callback_count"], 0)

    def test_input_overflow_breaks_window_continuity(self):
        audio = _audio(capacity=8)
        _feed(audio, [0, 1, 2, 3])
        self.assertIsNotNone(audio.read(timeout=0))

        _feed(audio, [10, 11], overflow=True)
        self.assertIsNone(audio.read(timeout=0))
        _feed(audio, [12, 13])
        fresh = audio.read(timeout=0)
        self.assertEqual(fresh.data[:, 0].tolist(), [10.0, 11.0, 12.0, 13.0])
        self.assertEqual(fresh.overflow_count, 1)
        self.assertEqual(fresh.input_samples_received, 8)

    def test_concurrent_callback_and_reader_never_return_torn_windows(self):
        audio = _audio(frame_size=8, hop_size=2, capacity=32)
        producer_done = threading.Event()
        observed = []

        def producer():
            for start in range(0, 1000, 2):
                _feed(audio, [start, start + 1])
                time.sleep(0.0001)
            producer_done.set()

        worker = threading.Thread(target=producer)
        worker.start()
        while not producer_done.is_set():
            packet = audio.read(timeout=0.002)
            if packet is not None:
                observed.append(packet.data[:, 0].copy())
        worker.join(timeout=1.0)
        self.assertFalse(worker.is_alive())
        self.assertTrue(observed)
        for window in observed:
            self.assertTrue(np.all(np.diff(window) == 1.0))


if __name__ == "__main__":
    unittest.main()
