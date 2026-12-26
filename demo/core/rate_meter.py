"""
demo.core.rate_meter
====================

Sliding-window rate estimators for the GUI performance indicators.

Two kinds of rate are measured:

EventRateMeter
    Events observed directly by the caller, for example one GUI loop
    iteration or one presentation of a new pipeline snapshot.

CounterRateMeter
    A monotonically increasing counter (frame ID, iteration ID, result
    sequence ID) sampled together with the event timestamp that produced
    it. Because the counter itself is differenced, events that happened
    between two samples are still counted, so a slower observer (the GUI)
    does not under-report a faster producer (camera reader, runner).

Both report None when there is not enough recent data, so an unavailable
rate is never shown as a number. All timestamps must come from the same
clock (time.perf_counter in this application).

The meters are not thread-safe; the application updates them from the GUI
thread only.
"""

from __future__ import annotations

from collections import deque
from typing import Deque, Optional, Tuple


# Keep the complete diagnostic metric names inside the fixed header slot.
# Shared with the renderer and layout regression test.
DIAGNOSTIC_RATE_CHIP_SCALE = 0.38


def _format_rate(value: Optional[float], digits: int) -> str:
    return "--" if value is None else f"{value:.{digits}f}"


def format_primary_rate_label(rates: dict, camera_image_shown: bool) -> str:
    """
    Header chip text. Always names the metric it shows:

    VIEW   distinct camera frames presented per second (camera modes only)
    SHOWN  new pipeline snapshots presented per second (other modes)

    Neither is a producer rate: both count presentations by the GUI loop.
    """
    if camera_image_shown:
        return f"VIEW {_format_rate(rates.get('presented_camera_frame_rate_hz'), 1)}/s"
    return f"SHOWN {_format_rate(rates.get('presented_snapshot_rate_hz'), 1)}/s"


def format_diagnostic_rate_label(rates: dict) -> str:
    """
    Diagnostic-profile chip text (whole numbers to fit the header):

    LOOP    GUI loop iterations per second (including imshow/waitKey)
    RUNNER  acoustic worker iterations per second (including read timeouts)
    DECODE  camera frames decoded per second by the reader (producer side)
    MUSIC   MUSIC localization attempts per second (including noise-gated)
    """
    # Compact "|" separators keep the worst case (three digits each) inside
    # the header slot between the title and the camera button.
    return (
        f"LOOP {_format_rate(rates.get('gui_loop_rate_hz'), 0)}|"
        f"RUNNER {_format_rate(rates.get('runner_step_rate_hz'), 0)}|"
        f"DECODE {_format_rate(rates.get('camera_frame_rate_hz'), 0)}|"
        f"MUSIC {_format_rate(rates.get('music_update_rate_hz'), 0)}/s"
    )


class EventRateMeter:
    """Rate of directly observed events over a sliding time window."""

    def __init__(
        self,
        window_s: float = 1.0,
        stale_after_s: Optional[float] = None,
        max_events: int = 4096,
    ) -> None:
        if window_s <= 0.0:
            raise ValueError("window_s must be positive.")
        self.window_s = float(window_s)
        self.stale_after_s = float(stale_after_s) if stale_after_s is not None else 2.0 * self.window_s
        self._events: Deque[float] = deque(maxlen=max(2, int(max_events)))

    def reset(self) -> None:
        self._events.clear()

    def tick(self, timestamp: float) -> None:
        """Record one event at ``timestamp`` (seconds)."""
        timestamp = float(timestamp)
        if self._events and timestamp < self._events[-1]:
            # Clock went backwards (should not happen with perf_counter).
            self._events.clear()
        self._events.append(timestamp)
        self._trim(timestamp)

    def _trim(self, newest: float) -> None:
        cutoff = newest - self.window_s
        while len(self._events) > 2 and self._events[0] < cutoff:
            self._events.popleft()

    def rate(self, now: float) -> Optional[float]:
        """Events per second, or None if fewer than two recent events exist."""
        if len(self._events) < 2:
            return None
        newest = self._events[-1]
        if float(now) - newest > self.stale_after_s:
            return None
        oldest = self._events[0]
        span = newest - oldest
        if span <= 0.0:
            return None
        return (len(self._events) - 1) / span


class CounterRateMeter:
    """Rate of a monotonically increasing counter sampled at event times."""

    def __init__(
        self,
        window_s: float = 1.0,
        stale_after_s: Optional[float] = None,
        max_samples: int = 4096,
    ) -> None:
        if window_s <= 0.0:
            raise ValueError("window_s must be positive.")
        self.window_s = float(window_s)
        self.stale_after_s = float(stale_after_s) if stale_after_s is not None else 2.0 * self.window_s
        self._samples: Deque[Tuple[float, int]] = deque(maxlen=max(2, int(max_samples)))

    def reset(self) -> None:
        self._samples.clear()

    def observe(self, counter: int, timestamp: float) -> None:
        """
        Record that ``counter`` had this value at event time ``timestamp``.

        Repeated observations of the same counter value are ignored. A
        counter that decreases (for example a new camera source restarting
        its frame IDs) resets the meter.
        """
        counter = int(counter)
        timestamp = float(timestamp)
        if self._samples:
            last_time, last_counter = self._samples[-1]
            if counter == last_counter:
                return
            if counter < last_counter or timestamp < last_time:
                self._samples.clear()
        self._samples.append((timestamp, counter))
        cutoff = timestamp - self.window_s
        while len(self._samples) > 2 and self._samples[0][0] < cutoff:
            self._samples.popleft()

    def rate(self, now: float) -> Optional[float]:
        """Counter increments per second, or None if not enough recent data."""
        if len(self._samples) < 2:
            return None
        newest_time, newest_counter = self._samples[-1]
        if float(now) - newest_time > self.stale_after_s:
            return None
        oldest_time, oldest_counter = self._samples[0]
        span = newest_time - oldest_time
        if span <= 0.0:
            return None
        return (newest_counter - oldest_counter) / span
