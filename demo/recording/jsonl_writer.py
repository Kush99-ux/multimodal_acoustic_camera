"""
demo.recording.jsonl_writer
===========================
One bounded, non-blocking JSON Lines recording (C-15).

``put()`` never waits: when the queue is full the record is dropped and
counted. A dedicated daemon thread owns the file. It writes to
``<name>.partial`` and renames it to ``<name>`` only after the footer has been
written and flushed to disk, so a file without the suffix is always complete.

States:
    recording    accepting records
    finalizing   no longer accepting; queued records, footer and rename pending
    saved        published under the final name
    failed       not published; any ``.partial`` file is kept for recovery

Every recording is a separate object with its own queue, thread and errors.
"""

from __future__ import annotations

import json
import os
import queue
import threading
import time
from typing import Any, Callable, Dict, Optional

from demo.recording.atomic_files import PARTIAL_SUFFIX, rename_with_retry

RECORDING = "recording"
FINALIZING = "finalizing"
SAVED = "saved"
FAILED = "failed"

# Space kept free for the footer below the size limit.
_FOOTER_RESERVE_BYTES = 2048
_POLL_SEC = 0.1


class JsonlWriter:
    """Write one recording. The constructor only starts the thread."""

    def __init__(
        self,
        final_path: str,
        *,
        header: Dict[str, Any],
        footer: Callable[[Dict[str, Any]], Dict[str, Any]],
        convert: Callable[[Any], Any] = lambda item: item,
        capacity: int = 1024,
        max_bytes: Optional[int] = None,
        flush_interval_sec: float = 1.0,
        thread_name: str = "JsonlWriter",
    ) -> None:
        self.final_path = os.path.abspath(final_path)
        self.partial_path = self.final_path + PARTIAL_SUFFIX
        self.max_bytes = int(max_bytes) if max_bytes else None
        self._header = header
        self._footer = footer
        self._convert = convert
        self._flush_interval_sec = float(flush_interval_sec)
        self.queue: queue.Queue = queue.Queue(maxsize=max(1, int(capacity)))
        self._lock = threading.Lock()  # counters and state; never held during I/O
        self._stop = threading.Event()
        self._finished = threading.Event()
        self._state = RECORDING
        self._stop_reason: Optional[str] = None
        self._record_count = 0
        self._dropped_count = 0
        self._conversion_error_count = 0
        self._discarded_at_stop_count = 0
        self._bytes_written = 0
        self._error_type: Optional[str] = None
        self._thread = threading.Thread(target=self._run, name=thread_name, daemon=True)
        self._thread.start()

    # ------------------------------------------------------------------
    # Any thread; never waits for the disk
    # ------------------------------------------------------------------

    def put(self, item: Any) -> bool:
        """Queue one record without blocking; False if it was not accepted."""
        with self._lock:
            if self._state != RECORDING:
                return False
            try:
                self.queue.put_nowait(item)
            except queue.Full:
                self._dropped_count += 1
                return False
            return True

    def request_stop(self, reason: str = "user") -> None:
        """Stop accepting records and let the writer finalize; returns at once."""
        with self._lock:
            if self._state == RECORDING:
                self._state = FINALIZING
                self._stop_reason = reason
        self._stop.set()

    def wait(self, timeout: Optional[float] = None) -> bool:
        """Wait until the recording is saved or failed."""
        return self._finished.wait(timeout)

    @property
    def accepting(self) -> bool:
        with self._lock:
            return self._state == RECORDING

    @property
    def finished(self) -> bool:
        return self._finished.is_set()

    def status(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "state": self._state,
                "stop_reason": self._stop_reason,
                "path": self.final_path if self._state != FAILED else self.partial_path,
                "record_count": self._record_count,
                "dropped_record_count": self._dropped_count,
                "conversion_error_count": self._conversion_error_count,
                "discarded_at_stop_count": self._discarded_at_stop_count,
                "bytes_written": self._bytes_written,
                "error_type": self._error_type,
            }

    # ------------------------------------------------------------------
    # Writer thread
    # ------------------------------------------------------------------

    def _run(self) -> None:
        try:
            self._write_file()
            rename_with_retry(self.partial_path, self.final_path, replace=False)
            final_state, error_type = SAVED, None
        except Exception as exc:
            final_state, error_type = FAILED, type(exc).__name__
        with self._lock:
            self._state = final_state
            if error_type is not None:
                self._error_type = error_type
                self._stop_reason = self._stop_reason or "write_error"
        self._discard_queue()
        self._finished.set()

    @staticmethod
    def _encode(row: Any) -> bytes:
        return (json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")

    def _write_file(self) -> None:
        os.makedirs(os.path.dirname(self.partial_path), exist_ok=True)
        with open(self.partial_path, "xb") as output:
            self._write(output, self._encode(self._header))
            output.flush()
            last_flush = time.monotonic()
            while True:
                try:
                    item = self.queue.get(timeout=_POLL_SEC)
                except queue.Empty:
                    if self._stop.is_set():
                        break
                else:
                    if not self._write_record(output, item):
                        break
                if time.monotonic() - last_flush >= self._flush_interval_sec:
                    output.flush()
                    last_flush = time.monotonic()
            self._write(output, self._encode(self._footer(self.status())))
            output.flush()
            os.fsync(output.fileno())

    def _write_record(self, output: Any, item: Any) -> bool:
        """Write one record; return False when the size limit ends the recording."""
        try:
            data = self._encode(self._convert(item))
        except Exception as exc:
            # One bad record does not end the recording.
            with self._lock:
                self._conversion_error_count += 1
                self._error_type = type(exc).__name__
            return True
        if (
            self.max_bytes is not None
            and self._bytes_written + len(data) + _FOOTER_RESERVE_BYTES > self.max_bytes
        ):
            with self._lock:
                self._state = FINALIZING
                self._stop_reason = "size_limit"
                self._discarded_at_stop_count += 1
            self._discard_queue()
            return False
        self._write(output, data)
        with self._lock:
            self._record_count += 1
        return True

    def _write(self, output: Any, data: bytes) -> None:
        output.write(data)
        with self._lock:
            self._bytes_written += len(data)

    def _discard_queue(self) -> None:
        discarded = 0
        while True:
            try:
                self.queue.get_nowait()
            except queue.Empty:
                break
            discarded += 1
        with self._lock:
            self._discarded_at_stop_count += discarded
