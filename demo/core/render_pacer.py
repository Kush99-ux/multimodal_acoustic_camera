"""
demo.core.render_pacer
======================
Decide when the GUI redraws (C-28).

Redraw for a new snapshot or user input, at most ``max_fps`` times a second,
and at least ``min_fps`` times a second so ages and countdowns stay current.
Input polling is separate: the GUI loop keeps calling ``cv2.waitKey`` with
``wait_ms()``, which is never longer than ``poll_ms``.
"""

from __future__ import annotations

from typing import Optional


class RenderPacer:
    def __init__(self, max_fps: float, min_fps: float, poll_ms: int = 10) -> None:
        if min_fps <= 0.0 or max_fps < min_fps:
            raise ValueError("Display rates must satisfy 0 < min_fps <= max_fps.")
        self.min_interval = 1.0 / float(max_fps)
        self.max_interval = 1.0 / float(min_fps)
        self.poll_ms = max(1, int(poll_ms))
        self._last_render: Optional[float] = None
        self._last_version: Optional[int] = None
        self._dirty = True

    def request(self) -> None:
        """Ask for a redraw at the next permitted time (input, mode change)."""
        self._dirty = True

    def due(self, now: float, version: int) -> bool:
        if self._last_render is None:
            return True
        elapsed = now - self._last_render
        if elapsed >= self.max_interval:
            return True
        return elapsed >= self.min_interval and (self._dirty or version != self._last_version)

    def rendered(self, now: float, version: int) -> None:
        """Record a redraw that started at ``now``."""
        self._last_render = now
        self._last_version = version
        self._dirty = False

    def wait_ms(self, now: float) -> int:
        """How long cv2.waitKey may wait (1..poll_ms)."""
        if self._last_render is None:
            return 1
        until_allowed = self.min_interval - (now - self._last_render)
        if until_allowed <= 0.0:
            # A redraw is allowed now; poll briskly for the next snapshot.
            return min(self.poll_ms, 5)
        return max(1, min(self.poll_ms, int(until_allowed * 1000.0)))
