"""
acoustic.audio
==============

UMA-16 v2 audio acquisition interface for the
Multimodal Acoustic Camera project.

This module uses a callback-based PortAudio stream because
the Windows WDM-KS backend used by the UMA-16 does not reliably
support blocking InputStream.read() operation.

Responsibilities
----------------
- Open the UMA-16 USB audio interface
- Configure multichannel audio acquisition
- Receive audio through a PortAudio callback
- Buffer incoming samples
- Return fixed-size timestamped audio frames
- Provide basic stream statistics
- Cleanly start and stop the stream

This module intentionally does NOT perform:
- MUSIC localization
- FFT processing
- beamforming
- steering-vector calculation
- acoustic localization
- synchronization
- multimodal fusion

Author: Kush Sahu
Project: Real-Time Multimodal Acoustic Camera
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np
import sounddevice as sd

from config.settings import (
    SAMPLE_RATE,
    NUM_CHANNELS,
    FRAME_SIZE,
    HOP_SIZE,
)


# ============================================================
# Audio Frame
# ============================================================


@dataclass
class AudioFrame:
    """
    Container for one acquired UMA-16 audio frame.

    data
        Audio samples with shape:

            (frame_size, channels)

    timestamp
        Host callback-arrival timestamp from the local monotonic clock.
        This is not an exact hardware sample timestamp.

    frame_id
        Sequential audio frame identifier.
    """

    data: np.ndarray
    timestamp: float
    frame_id: int
    callback_block_sequence: int = 0
    sample_start_index: int = 0
    sample_end_index: int = 0
    buffer_occupancy: int = 0
    buffer_capacity: int = 0
    skipped_windows: int = 0
    overflow_count: int = 0
    total_skipped_windows: int = 0
    input_samples_received: int = 0
    ring_overwrite_samples: int = 0
    callback_count: int = 0
    callback_interval_min_ms: Optional[float] = None
    callback_interval_max_ms: Optional[float] = None
    callback_interval_mean_ms: Optional[float] = None
    callback_interval_ms: Optional[float] = None
    callback_input_timestamp: Optional[float] = None
    callback_input_interval_ms: Optional[float] = None
    callback_arrival_timestamp: Optional[float] = None
    buffer_write_complete_timestamp: Optional[float] = None
    callback_lock_wait_ms: Optional[float] = None
    callback_write_duration_ms: Optional[float] = None
    consumer_wake_latency_ms: Optional[float] = None
    eligible_window_sequence: int = 0
    read_wait_duration_ms: float = 0.0
    read_timeout_count: int = 0
    read_outcome: str = "frame_returned"
    input_finite_fraction: float = 1.0
    rms: float = 0.0
    channel_rms: tuple[float, ...] = ()
    channel_peak: tuple[float, ...] = ()

    @property
    def sample_count(self) -> int:
        """Return number of samples per channel."""

        return self.data.shape[0]

    @property
    def channel_count(self) -> int:
        """Return number of channels."""

        return self.data.shape[1]


# ============================================================
# Audio Acquisition
# ============================================================


class AudioAcquisition:
    """
    Callback-based UMA-16 multichannel audio acquisition.

    Example
    -------

    audio = AudioAcquisition(device=28)

    audio.start()

    packet = audio.read(timeout=5.0)

    if packet is not None:
        samples = packet.data

    audio.stop()
    """

    def __init__(
        self,
        device: Optional[int | str] = None,
        sample_rate: int = SAMPLE_RATE,
        channels: int = NUM_CHANNELS,
        frame_size: int = FRAME_SIZE,
        hop_size: int = HOP_SIZE,
        buffer_capacity_samples: Optional[int] = None,
    ) -> None:

        if sample_rate <= 0:
            raise ValueError(
                "sample_rate must be positive."
            )

        if channels <= 0:
            raise ValueError(
                "channels must be positive."
            )

        if frame_size <= 0:
            raise ValueError(
                "frame_size must be positive."
            )

        if hop_size <= 0:
            raise ValueError(
                "hop_size must be positive."
            )

        self.device = device
        self.sample_rate = int(sample_rate)
        self.channels = int(channels)
        self.frame_size = int(frame_size)
        self.hop_size = int(hop_size)
        default_capacity = self.frame_size + 8 * self.hop_size
        self.buffer_capacity = int(
            default_capacity if buffer_capacity_samples is None else buffer_capacity_samples
        )
        if self.buffer_capacity < self.frame_size + self.hop_size:
            raise ValueError("buffer_capacity_samples must be at least frame_size + hop_size.")

        self.stream: Optional[sd.InputStream] = None

        self.started = False

        self.frame_count = 0

        self.start_time: Optional[float] = None

        # ----------------------------------------------------
        # Internal sample buffer
        # ----------------------------------------------------

        self._buffer = np.empty((self.buffer_capacity, self.channels), dtype=np.float32)
        self._write_index = 0
        self._buffered_samples = 0
        self._samples_written = 0
        self._segment_start_sample = 0
        self._last_delivered_window_end = self.frame_size - self.hop_size
        self._latest_eligible_window_end = self.frame_size - self.hop_size
        self._eligible_window_sequence = 0
        self._callback_block_sequence = 0
        self._ring_overwrite_samples = 0
        self._skipped_windows = 0

        self._buffer_lock = threading.Lock()
        self._buffer_condition = threading.Condition(self._buffer_lock)
        self._stopping = False
        self._stream_generation = 0

        # ----------------------------------------------------
        # Callback state
        # ----------------------------------------------------

        self._callback_error: Optional[Exception] = None

        self._input_samples_received = 0

        self._overflow_count = 0

        self._latest_capture_time: Optional[float] = None
        self._callback_count = 0
        self._last_callback_time: Optional[float] = None
        self._callback_interval_min_sec: Optional[float] = None
        self._callback_interval_max_sec: Optional[float] = None
        self._callback_interval_mean_sec: Optional[float] = None
        self._latest_callback_interval_sec: Optional[float] = None
        self._last_callback_input_timestamp: Optional[float] = None
        self._latest_callback_input_timestamp: Optional[float] = None
        self._latest_callback_input_interval_sec: Optional[float] = None
        self._latest_callback_arrival_time: Optional[float] = None
        self._latest_buffer_write_complete_time: Optional[float] = None
        self._latest_callback_lock_wait_sec: Optional[float] = None
        self._latest_callback_write_duration_sec: Optional[float] = None
        self._last_read_wait_duration_sec = 0.0
        self._read_timeout_count = 0
        self._read_timeout_no_callback_count = 0
        self._read_timeout_insufficient_samples_count = 0
        self._read_timeout_no_new_window_count = 0
        self._frames_returned = 0
        self._last_read_outcome = "not_started"

    # ========================================================
    # PortAudio callback
    # ========================================================

    def _audio_callback(
        self,
        indata: np.ndarray,
        frames: int,
        time_info,
        status,
    ) -> None:
        """
        PortAudio callback.

        IMPORTANT:
        Do not perform expensive processing here.

        The callback only copies incoming samples into the
        internal buffer. MUSIC and other processing happen
        outside the callback thread.
        """

        callback_time = time.perf_counter()
        try:
            block = np.asarray(indata, dtype=np.float32)
            if block.ndim != 2:
                raise RuntimeError(
                    "UMA-16 callback returned unexpected "
                    f"data dimensions: {block.shape}"
                )
            if block.shape[1] != self.channels:
                raise RuntimeError(
                    f"UMA-16 callback returned {block.shape[1]} channels; "
                    f"expected {self.channels}."
                )

            input_timestamp = None
            if isinstance(time_info, dict):
                input_timestamp = time_info.get("inputBufferAdcTime")
            elif time_info is not None:
                input_timestamp = getattr(time_info, "inputBufferAdcTime", None)
            try:
                input_timestamp = float(input_timestamp)
                if not math.isfinite(input_timestamp):
                    input_timestamp = None
            except (TypeError, ValueError):
                input_timestamp = None

            lock_wait_start = time.perf_counter()
            with self._buffer_condition:
                if self._stopping:
                    return
                lock_acquired = time.perf_counter()
                previous_callback_time = self._last_callback_time
                previous_input_timestamp = self._last_callback_input_timestamp

                if status and getattr(status, "input_overflow", False):
                    self._overflow_count += 1
                    first_window_end = self._segment_start_sample + self.frame_size
                    if self._samples_written >= first_window_end:
                        latest_window_end = first_window_end + (
                            (self._samples_written - first_window_end) // self.hop_size
                        ) * self.hop_size
                        pending_windows = max(
                            0,
                            (latest_window_end - self._last_delivered_window_end)
                            // self.hop_size,
                        )
                        self._skipped_windows += int(pending_windows)
                    # Do not form a MUSIC window across an unknown sample gap.
                    self._buffered_samples = 0
                    self._segment_start_sample = self._samples_written
                    self._last_delivered_window_end = (
                        self._segment_start_sample + self.frame_size - self.hop_size
                    )
                    self._latest_eligible_window_end = self._last_delivered_window_end

                count = int(block.shape[0])
                old_buffered = self._buffered_samples
                if count >= self.buffer_capacity:
                    new_total = self._samples_written + count
                    tail = block[-self.buffer_capacity :]
                    tail_start = (new_total - self.buffer_capacity) % self.buffer_capacity
                    first_count = min(self.buffer_capacity, self.buffer_capacity - tail_start)
                    self._buffer[tail_start : tail_start + first_count] = tail[:first_count]
                    remaining = self.buffer_capacity - first_count
                    if remaining:
                        self._buffer[:remaining] = tail[first_count:]
                    self._write_index = new_total % self.buffer_capacity
                    self._buffered_samples = self.buffer_capacity
                elif count:
                    first_count = min(count, self.buffer_capacity - self._write_index)
                    self._buffer[self._write_index : self._write_index + first_count] = block[:first_count]
                    remaining = count - first_count
                    if remaining:
                        self._buffer[:remaining] = block[first_count:]
                    self._write_index = (self._write_index + count) % self.buffer_capacity
                    self._buffered_samples = min(self.buffer_capacity, old_buffered + count)

                self._ring_overwrite_samples += max(
                    0, old_buffered + count - self.buffer_capacity
                )
                self._samples_written += count
                self._input_samples_received += count
                first_window_end = self._segment_start_sample + self.frame_size
                if self._samples_written >= first_window_end:
                    latest_window_end = first_window_end + (
                        (self._samples_written - first_window_end) // self.hop_size
                    ) * self.hop_size
                    newly_eligible = max(
                        0,
                        (latest_window_end - self._latest_eligible_window_end)
                        // self.hop_size,
                    )
                    self._eligible_window_sequence += int(newly_eligible)
                    self._latest_eligible_window_end = latest_window_end

                self._latest_capture_time = callback_time
                self._latest_callback_arrival_time = callback_time
                self._latest_callback_lock_wait_sec = max(0.0, lock_acquired - lock_wait_start)
                self._latest_buffer_write_complete_time = time.perf_counter()
                self._latest_callback_write_duration_sec = max(
                    0.0, self._latest_buffer_write_complete_time - lock_acquired
                )
                self._callback_interval_sec(previous_callback_time, callback_time)
                self._callback_count += 1
                self._callback_block_sequence += 1
                self._last_callback_time = callback_time

                if input_timestamp is not None:
                    if previous_input_timestamp is not None:
                        input_interval = input_timestamp - previous_input_timestamp
                        self._latest_callback_input_interval_sec = (
                            input_interval if input_interval >= 0.0 else None
                        )
                    else:
                        self._latest_callback_input_interval_sec = None
                    self._last_callback_input_timestamp = input_timestamp
                else:
                    self._latest_callback_input_interval_sec = None
                    self._last_callback_input_timestamp = None
                self._latest_callback_input_timestamp = input_timestamp
                self._buffer_condition.notify_all()

        except Exception as exc:
            with self._buffer_condition:
                self._callback_error = exc
                self._last_read_outcome = "callback_error"
                # A failed copy cannot be considered a continuous sample span.
                self._buffered_samples = 0
                self._segment_start_sample = self._samples_written
                self._last_delivered_window_end = (
                    self._segment_start_sample + self.frame_size - self.hop_size
                )
                self._latest_eligible_window_end = self._last_delivered_window_end
                self._buffer_condition.notify_all()

    def _callback_interval_sec(self, previous: Optional[float], current: float) -> None:
        """Update callback-arrival interval statistics while holding the buffer lock."""
        if previous is None:
            self._latest_callback_interval_sec = None
            return
        interval = max(0.0, current - previous)
        self._latest_callback_interval_sec = interval
        self._callback_interval_min_sec = (
            interval if self._callback_interval_min_sec is None
            else min(self._callback_interval_min_sec, interval)
        )
        self._callback_interval_max_sec = (
            interval if self._callback_interval_max_sec is None
            else max(self._callback_interval_max_sec, interval)
        )
        interval_count = max(1, self._callback_count)
        if self._callback_interval_mean_sec is None:
            self._callback_interval_mean_sec = interval
        else:
            self._callback_interval_mean_sec += (
                interval - self._callback_interval_mean_sec
            ) / interval_count

    # ========================================================
    # Stream control
    # ========================================================

    def start(self) -> None:
        """
        Start the UMA-16 callback stream.
        """

        if self.started:
            return

        print(
            f"[Audio] Starting UMA-16 stream "
            f"(device {self.device}) "
            f"at {self.sample_rate} Hz"
        )

        with self._buffer_condition:
            self._stopping = False
            self._stream_generation += 1
            self._buffer.fill(0.0)
            self._write_index = 0
            self._buffered_samples = 0
            self._samples_written = 0
            self._segment_start_sample = 0
            self._last_delivered_window_end = self.frame_size - self.hop_size
            self._latest_eligible_window_end = self.frame_size - self.hop_size
            self._eligible_window_sequence = 0
            self._callback_block_sequence = 0
            self._ring_overwrite_samples = 0
            self._skipped_windows = 0
            self._callback_count = 0
            self._last_callback_time = None
            self._callback_interval_min_sec = None
            self._callback_interval_max_sec = None
            self._callback_interval_mean_sec = None
            self._latest_callback_interval_sec = None
            self._last_callback_input_timestamp = None
            self._latest_callback_input_timestamp = None
            self._latest_callback_input_interval_sec = None
            self._latest_callback_arrival_time = None
            self._latest_buffer_write_complete_time = None
            self._latest_callback_lock_wait_sec = None
            self._latest_callback_write_duration_sec = None
            self._last_read_wait_duration_sec = 0.0
            self._read_timeout_count = 0
            self._read_timeout_no_callback_count = 0
            self._read_timeout_insufficient_samples_count = 0
            self._read_timeout_no_new_window_count = 0
            self._frames_returned = 0
            self._last_read_outcome = "waiting_for_callback"

        self.frame_count = 0

        self._callback_error = None

        self._input_samples_received = 0

        self._overflow_count = 0

        self._latest_capture_time = None

        try:

            self.stream = sd.InputStream(
                device=self.device,
                samplerate=self.sample_rate,
                channels=self.channels,
                dtype="float32",
                blocksize=self.hop_size,
                callback=self._audio_callback,
            )

            self.stream.start()

        except Exception:

            if self.stream is not None:

                try:
                    self.stream.close()
                except Exception:
                    pass

            self.stream = None
            with self._buffer_condition:
                self._stopping = True
                self.started = False
                self._buffer_condition.notify_all()

            raise

        with self._buffer_condition:
            self.started = True
            self._buffer_condition.notify_all()

        self.start_time = time.perf_counter()

        print("[Audio] Stream started")

    def stop(self) -> None:
        """
        Stop and release the UMA-16 stream.
        """

        with self._buffer_condition:
            self._stopping = True
            self.started = False
            self._buffer_condition.notify_all()
            stream = self.stream
            self.stream = None

        if stream is not None:

            try:
                stream.stop()
            except Exception:
                pass

            try:
                stream.close()
            except Exception:
                pass

        if stream is not None:

            print("[Audio] Stream stopped")

    # ========================================================
    # Frame acquisition
    # ========================================================

    def read(
        self,
        timeout: Optional[float] = None,
    ) -> Optional[AudioFrame]:
        """
        Return one fixed-size audio frame.

        The callback continuously fills the internal buffer.
        This method waits on a condition notification until a new complete
        window is available or the timeout/shutdown condition is reached.
        If multiple windows are ready, it returns the newest complete window;
        older superseded windows are reported in ``skipped_windows``.

        Returned shape:

            (frame_size, channels)
        """

        start_wait = time.perf_counter()
        deadline = start_wait + timeout if timeout is not None else None
        waited_for_callback = False

        with self._buffer_condition:
            if not self.started or self.stream is None:
                raise RuntimeError(
                    "Audio stream is not started. Call audio.start() first."
                )
            stream_generation = self._stream_generation

            while True:
                now = time.perf_counter()
                if self._stopping or stream_generation != self._stream_generation:
                    self._last_read_outcome = "stream_stopped"
                    self._last_read_wait_duration_sec = max(0.0, now - start_wait)
                    return None

                if self._callback_error is not None:
                    self._last_read_outcome = "callback_error"
                    self._last_read_wait_duration_sec = max(0.0, now - start_wait)
                    raise RuntimeError(f"Audio callback failed: {self._callback_error}")

                first_window_end = self._segment_start_sample + self.frame_size
                if self._samples_written >= first_window_end:
                    window_index = (self._samples_written - first_window_end) // self.hop_size
                    sample_end = first_window_end + window_index * self.hop_size
                    if sample_end > self._last_delivered_window_end:
                        sample_start = sample_end - self.frame_size
                        oldest_available = self._samples_written - self._buffered_samples
                        if sample_start >= oldest_available:
                            read_start = sample_start % self.buffer_capacity
                            first_count = min(self.frame_size, self.buffer_capacity - read_start)
                            frame_data = np.empty(
                                (self.frame_size, self.channels), dtype=np.float32
                            )
                            frame_data[:first_count] = self._buffer[
                                read_start : read_start + first_count
                            ]
                            remaining = self.frame_size - first_count
                            if remaining:
                                frame_data[first_count:] = self._buffer[:remaining]

                            ready_windows = (
                                sample_end - self._last_delivered_window_end
                            ) // self.hop_size
                            skipped_windows = max(0, int(ready_windows) - 1)
                            self._skipped_windows += skipped_windows
                            self._last_delivered_window_end = sample_end
                            self.frame_count += 1
                            capture_timestamp = self._latest_capture_time
                            callback_sequence = self._callback_block_sequence
                            callback_count = self._callback_count
                            callback_interval_min_ms = (
                                self._callback_interval_min_sec * 1000.0
                                if self._callback_interval_min_sec is not None else None
                            )
                            callback_interval_max_ms = (
                                self._callback_interval_max_sec * 1000.0
                                if self._callback_interval_max_sec is not None else None
                            )
                            callback_interval_mean_ms = (
                                self._callback_interval_mean_sec * 1000.0
                                if self._callback_interval_mean_sec is not None else None
                            )
                            callback_interval_ms = (
                                self._latest_callback_interval_sec * 1000.0
                                if self._latest_callback_interval_sec is not None else None
                            )
                            callback_input_timestamp = self._latest_callback_input_timestamp
                            callback_input_interval_ms = (
                                self._latest_callback_input_interval_sec * 1000.0
                                if self._latest_callback_input_interval_sec is not None else None
                            )
                            callback_arrival_timestamp = self._latest_callback_arrival_time
                            buffer_write_complete_timestamp = self._latest_buffer_write_complete_time
                            callback_lock_wait_ms = (
                                self._latest_callback_lock_wait_sec * 1000.0
                                if self._latest_callback_lock_wait_sec is not None else None
                            )
                            callback_write_duration_ms = (
                                self._latest_callback_write_duration_sec * 1000.0
                                if self._latest_callback_write_duration_sec is not None else None
                            )
                            consumer_wake_latency_ms = (
                                max(0.0, now - self._latest_buffer_write_complete_time) * 1000.0
                                if waited_for_callback
                                and self._latest_buffer_write_complete_time is not None
                                else 0.0
                            )
                            eligible_window_sequence = self._eligible_window_sequence
                            occupancy_at_read = self._buffered_samples
                            overflow_count_at_read = self._overflow_count
                            total_skipped_at_read = self._skipped_windows
                            samples_received_at_read = self._input_samples_received
                            overwritten_samples_at_read = self._ring_overwrite_samples
                            read_wait_duration_ms = max(0.0, now - start_wait) * 1000.0
                            break

                if deadline is not None:
                    remaining = deadline - time.perf_counter()
                    if remaining <= 0.0:
                        self._read_timeout_count += 1
                        first_window_end = self._segment_start_sample + self.frame_size
                        if self._callback_count == 0:
                            self._last_read_outcome = "timeout_no_callback"
                            self._read_timeout_no_callback_count += 1
                        elif self._samples_written < first_window_end:
                            self._last_read_outcome = "timeout_insufficient_samples"
                            self._read_timeout_insufficient_samples_count += 1
                        else:
                            self._last_read_outcome = "timeout_no_new_eligible_frame"
                            self._read_timeout_no_new_window_count += 1
                        self._last_read_wait_duration_sec = max(0.0, time.perf_counter() - start_wait)
                        return None
                else:
                    remaining = None

                waited_for_callback = True
                self._buffer_condition.wait(timeout=remaining)

        timestamp = (
            capture_timestamp
            if capture_timestamp is not None
            else time.perf_counter()
        )

        finite_mask = np.isfinite(frame_data)
        finite_count = int(np.count_nonzero(finite_mask))
        total_count = int(frame_data.size)
        finite_fraction = float(finite_count / total_count) if total_count else 0.0
        safe_data = np.where(finite_mask, frame_data, 0.0)
        channel_finite_counts = np.count_nonzero(finite_mask, axis=0)
        channel_rms = []
        channel_peak = []
        for channel in range(self.channels):
            count = int(channel_finite_counts[channel])
            values = safe_data[:, channel]
            channel_rms.append(
                float(np.sqrt(np.sum(values * values) / count)) if count else 0.0
            )
            channel_peak.append(float(np.max(np.abs(values))) if count else 0.0)
        rms = float(np.sqrt(np.sum(safe_data * safe_data) / max(1, finite_count)))
        with self._buffer_condition:
            if self._stopping or stream_generation != self._stream_generation:
                self._last_read_outcome = "stream_stopped"
                self._last_read_wait_duration_sec = max(
                    0.0, time.perf_counter() - start_wait
                )
                return None
            self._frames_returned += 1
            self._last_read_outcome = "frame_returned"
            self._last_read_wait_duration_sec = max(
                0.0, time.perf_counter() - start_wait
            )
            read_timeout_count = self._read_timeout_count

        return AudioFrame(
            data=frame_data,
            timestamp=timestamp,
            frame_id=self.frame_count,
            callback_block_sequence=callback_sequence,
            sample_start_index=sample_start,
            sample_end_index=sample_end,
            buffer_occupancy=occupancy_at_read,
            buffer_capacity=self.buffer_capacity,
            skipped_windows=skipped_windows,
            overflow_count=overflow_count_at_read,
            total_skipped_windows=total_skipped_at_read,
            input_samples_received=samples_received_at_read,
            ring_overwrite_samples=overwritten_samples_at_read,
            callback_count=callback_count,
            callback_interval_min_ms=callback_interval_min_ms,
            callback_interval_max_ms=callback_interval_max_ms,
            callback_interval_mean_ms=callback_interval_mean_ms,
            callback_interval_ms=callback_interval_ms,
            callback_input_timestamp=callback_input_timestamp,
            callback_input_interval_ms=callback_input_interval_ms,
            callback_arrival_timestamp=callback_arrival_timestamp,
            buffer_write_complete_timestamp=buffer_write_complete_timestamp,
            callback_lock_wait_ms=callback_lock_wait_ms,
            callback_write_duration_ms=callback_write_duration_ms,
            consumer_wake_latency_ms=consumer_wake_latency_ms,
            eligible_window_sequence=eligible_window_sequence,
            read_wait_duration_ms=read_wait_duration_ms,
            read_timeout_count=read_timeout_count,
            read_outcome="frame_returned",
            input_finite_fraction=finite_fraction,
            rms=rms,
            channel_rms=tuple(channel_rms),
            channel_peak=tuple(channel_peak),
        )

    # ========================================================
    # Information
    # ========================================================

    def get_frame_count(self) -> int:
        """Return number of successfully acquired frames."""

        return self.frame_count

    def get_elapsed_time(self) -> float:
        """Return elapsed stream time."""

        if self.start_time is None:
            return 0.0

        return (
            time.perf_counter()
            - self.start_time
        )

    def get_fps(self) -> float:
        """Return average acquired frame rate."""

        elapsed = self.get_elapsed_time()

        if elapsed <= 0.0:
            return 0.0

        return self.frame_count / elapsed

    def get_buffered_samples(self) -> int:
        """Return currently buffered samples per channel."""

        with self._buffer_lock:

            return int(self._buffered_samples)

    def get_input_samples_received(self) -> int:
        """Return total samples received from PortAudio."""
        with self._buffer_lock:
            return int(self._input_samples_received)

    def get_overflow_count(self) -> int:
        """Return number of reported input overflows."""
        with self._buffer_lock:
            return int(self._overflow_count)

    def get_ring_overwrite_samples(self) -> int:
        """Return observed samples overwritten by bounded-ring capacity."""
        with self._buffer_lock:
            return int(self._ring_overwrite_samples)

    def get_callback_block_sequence(self) -> int:
        """Return the number of callback blocks accepted since stream start."""
        with self._buffer_lock:
            return int(self._callback_block_sequence)

    def get_diagnostics(self) -> dict:
        """Return a low-cost snapshot of audio buffer and callback counters."""
        with self._buffer_condition:
            return {
                "callback_block_sequence": int(self._callback_block_sequence),
                "callback_count": int(self._callback_count),
                "eligible_window_sequence": int(self._eligible_window_sequence),
                "callback_interval_min_ms": (
                    self._callback_interval_min_sec * 1000.0
                    if self._callback_interval_min_sec is not None else None
                ),
                "callback_interval_max_ms": (
                    self._callback_interval_max_sec * 1000.0
                    if self._callback_interval_max_sec is not None else None
                ),
                "callback_interval_mean_ms": (
                    self._callback_interval_mean_sec * 1000.0
                    if self._callback_interval_mean_sec is not None else None
                ),
                "callback_interval_ms": (
                    self._latest_callback_interval_sec * 1000.0
                    if self._latest_callback_interval_sec is not None else None
                ),
                "callback_input_timestamp": self._latest_callback_input_timestamp,
                "callback_input_interval_ms": (
                    self._latest_callback_input_interval_sec * 1000.0
                    if self._latest_callback_input_interval_sec is not None else None
                ),
                "callback_arrival_timestamp": self._latest_callback_arrival_time,
                "buffer_write_complete_timestamp": self._latest_buffer_write_complete_time,
                "callback_lock_wait_ms": (
                    self._latest_callback_lock_wait_sec * 1000.0
                    if self._latest_callback_lock_wait_sec is not None else None
                ),
                "callback_write_duration_ms": (
                    self._latest_callback_write_duration_sec * 1000.0
                    if self._latest_callback_write_duration_sec is not None else None
                ),
                "last_read_wait_duration_ms": self._last_read_wait_duration_sec * 1000.0,
                "input_samples_received": int(self._input_samples_received),
                "buffer_occupancy": int(self._buffered_samples),
                "buffer_capacity": int(self.buffer_capacity),
                "portaudio_overflow_count": int(self._overflow_count),
                "ring_overwrite_samples": int(self._ring_overwrite_samples),
                "skipped_analysis_windows": int(self._skipped_windows),
                "frames_returned": int(self._frames_returned),
                "read_timeout_count": int(self._read_timeout_count),
                "read_timeout_no_callback_count": int(self._read_timeout_no_callback_count),
                "read_timeout_insufficient_samples_count": int(self._read_timeout_insufficient_samples_count),
                "read_timeout_no_new_window_count": int(self._read_timeout_no_new_window_count),
                "callback_error_type": (
                    type(self._callback_error).__name__
                    if self._callback_error is not None else None
                ),
                "last_read_outcome": self._last_read_outcome,
            }

    def get_device_info(self) -> dict:
        """
        Return acquisition configuration.
        """

        return {
            "device": self.device,
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "frame_size": self.frame_size,
            "hop_size": self.hop_size,
        }

    # ========================================================
    # Context manager
    # ========================================================

    def __enter__(self) -> "AudioAcquisition":

        self.start()

        return self

    def __exit__(
        self,
        exc_type,
        exc,
        tb,
    ) -> None:

        self.stop()
