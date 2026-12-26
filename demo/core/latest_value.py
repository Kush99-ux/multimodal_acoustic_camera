"""
demo.core.latest_value
======================
Bounded, non-blocking hand-over between pipeline threads (C-02).

``LatestValue`` holds exactly one value. A producer replaces it; it never
waits for a consumer and nothing is ever queued. Consumers *look at* the
value and do not remove it, so several consumers can follow one producer
without competing for items.
"""

from __future__ import annotations

import threading
import time
from typing import Any, Callable, Generic, List, Optional, Tuple, TypeVar

T = TypeVar("T")


class LatestValue(Generic[T]):
    """One-item latest-value slot with a monotonically increasing version."""

    def __init__(self, initial: Optional[T] = None) -> None:
        self._condition = threading.Condition(threading.Lock())
        self._value: Optional[T] = initial
        self._version = 0
        self._closed = False
        self._listeners: List[threading.Event] = []

    def add_listener(self, event: threading.Event) -> None:
        """Set ``event`` on every publication (call before threads start)."""
        with self._condition:
            self._listeners.append(event)

    def publish(self, value: T) -> int:
        """Replace the value unconditionally and return its version."""
        version, _ = self.update(lambda _previous, _version: value)
        return version

    def update(
        self, build: Callable[[Optional[T], int], Optional[T]]
    ) -> Tuple[int, bool]:
        """
        Atomically validate and replace the value.

        ``build(previous, next_version)`` runs while the slot is locked, so a
        source/generation check made inside it cannot be overtaken by another
        publication. Returning None rejects the publication. ``build`` must be
        short and must not touch this slot.
        """
        with self._condition:
            value = build(self._value, self._version + 1)
            if value is None:
                return self._version, False
            self._value = value
            self._version += 1
            version = self._version
            for event in self._listeners:
                event.set()
            self._condition.notify_all()
            return version, True

    def get(self) -> Tuple[int, Optional[T]]:
        """Return ``(version, value)`` without waiting for a producer."""
        with self._condition:
            return self._version, self._value

    def wait_newer(
        self, version: int, timeout: Optional[float] = None
    ) -> Tuple[int, Optional[T]]:
        """Wait until the version exceeds ``version``, the timeout, or close()."""
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._condition:
            while self._version <= version and not self._closed:
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0.0:
                    break
                self._condition.wait(remaining)
            return self._version, self._value

    def close(self) -> None:
        """Release every waiter (shutdown). The last value stays readable."""
        with self._condition:
            self._closed = True
            for event in self._listeners:
                event.set()
            self._condition.notify_all()


def freeze_array(array: Any) -> Any:
    """Return a read-only view of a NumPy array (None passes through)."""
    if array is None:
        return None
    view = array.view()
    view.flags.writeable = False
    return view
