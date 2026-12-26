"""
vision.camera
=============

Network camera video acquisition interface for the
Multimodal Acoustic Camera project.

This module provides a low-latency abstraction over MJPEG
HTTP camera streams.

Responsibilities
----------------
- Connect to the configured camera MJPEG stream
- Continuously read the camera stream in a background thread
- Keep ONLY the newest frame
- Discard stale buffered frames
- Return OpenCV frames
- Provide frame timestamps
- Handle stream lifecycle safely

Important
---------
The camera reader thread is the ONLY component that calls
cv2.VideoCapture.read().

The public read() method returns the latest already-decoded
frame instead of reading directly from the network stream.

This prevents old camera frames from accumulating and
causing multi-second visual latency.

This module intentionally does NOT perform:
- YOLO inference
- image segmentation
- acoustic processing
- synchronization
- multimodal fusion

Author: Kush Sahu
Project: Real-Time Multimodal Acoustic Camera
"""

from __future__ import annotations

import threading
import time
from typing import Callable, Optional

import cv2

from config.settings import (
    MOBILE_CAMERA_URL,
    STREAM_URL,
    FRAME_WIDTH,
    FRAME_HEIGHT,
    CAMERA_MODEL,
    CAMERA_OPEN_TIMEOUT_MS,
    CAMERA_READ_TIMEOUT_MS,
    CAMERA_STOP_TIMEOUT_SEC,
    CAMERA_READ_FAILURE_TIMEOUT_SEC,
)

FRAME_STALE_TIMEOUT_SEC = 2.0


# ============================================================
# Camera Frame
# ============================================================


class CameraFrame:
    """
    Container for one camera frame.

    Attributes
    ----------
    frame : numpy.ndarray
        OpenCV BGR image.

    timestamp : float
        Host monotonic timestamp recorded when OpenCV returns the decoded
        frame. This is a decode-arrival time, not a camera exposure timestamp.

    frame_id : int
        Sequential frame number.
    """

    def __init__(
        self,
        frame,
        timestamp: float,
        frame_id: int,
        source_id: Optional[str] = None,
        source_generation: Optional[int] = None,
    ) -> None:

        self.frame = frame
        self.timestamp = timestamp
        self.frame_id = frame_id
        self.source_id = source_id
        self.source_generation = int(source_generation or 0)


# ============================================================
# Camera Acquisition
# ============================================================


class CameraAcquisition:
    """
    Low-latency MJPEG camera stream acquisition.

    Architecture
    ------------

        ESP32-CAM
             |
             v
        VideoCapture
             |
             v
       Reader Thread
             |
             v
       Latest Frame
             |
             v
          read()
             |
             v
       Main Pipeline

    Only the newest decoded frame is retained.

    This deliberately avoids a FIFO frame queue because a
    real-time multimodal camera should prefer a slightly newer
    frame over processing an increasingly old frame.

    Example
    -------

    camera = CameraAcquisition()

    camera.start()

    packet = camera.read()

    if packet is not None:
        frame = packet.frame
        timestamp = packet.timestamp

    camera.stop()
    """

    def __init__(
        self,
        stream_url: str = STREAM_URL,
        expected_width: int = FRAME_WIDTH,
        expected_height: int = FRAME_HEIGHT,
        camera_model: Optional[str] = None,
        source_id: Optional[str] = None,
        source_generation: Optional[int] = None,
        generation_validator: Optional[Callable[[int], bool]] = None,
    ) -> None:

        self.stream_url = stream_url
        self.expected_width = expected_width
        self.expected_height = expected_height
        self.source_id = source_id or self._source_id_for_url(stream_url)
        self._managed_generation = source_generation is not None
        self.source_generation = int(source_generation or 0)
        self._generation_validator = generation_validator
        self._started_before = False
        if camera_model is not None:
            self.camera_model = camera_model
        elif stream_url == MOBILE_CAMERA_URL:
            self.camera_model = "Mobile IP Webcam"
        elif stream_url == STREAM_URL:
            self.camera_model = CAMERA_MODEL
        else:
            self.camera_model = "Network Camera"

        # ----------------------------------------------------
        # OpenCV capture
        # ----------------------------------------------------

        self.capture: Optional[cv2.VideoCapture] = None
        self._lifecycle_lock = threading.RLock()

        # ----------------------------------------------------
        # Acquisition state
        # ----------------------------------------------------

        self.frame_count = 0
        self.started = False
        self.start_time: Optional[float] = None

        # ----------------------------------------------------
        # Latest-frame storage
        # ----------------------------------------------------

        self._latest_frame: Optional[CameraFrame] = None

        # Lock only protects the reference to the latest frame.
        # We never perform image processing while holding it.
        self._frame_lock = threading.Lock()
        self._accept_frames = False

        # ----------------------------------------------------
        # Reader thread
        # ----------------------------------------------------

        self._reader_thread: Optional[threading.Thread] = None

        self._reader_running = threading.Event()

        # ----------------------------------------------------
        # Reader status
        # ----------------------------------------------------

        self._reader_error: Optional[Exception] = None

        # Low-level reader counters, updated only by the reader thread under
        # _frame_lock and copied by get_reader_diagnostics().
        self._reader_diag: dict = self._empty_reader_diagnostics()

    @staticmethod
    def _empty_reader_diagnostics() -> dict:
        return {
            "state": "not_started",
            "exit_reason": None,
            "exit_unexpected": None,
            "frames_published": 0,
            "frames_rejected": 0,
            "stale_frames_detected": 0,
            "read_failures": 0,
            "consecutive_failures": 0,
            "last_read_duration_ms": None,
            "max_read_duration_ms": None,
            "last_decode_interval_ms": None,
            "max_decode_interval_ms": None,
        }

    @staticmethod
    def _source_id_for_url(stream_url: str) -> str:
        if stream_url == MOBILE_CAMERA_URL:
            return "mobile"
        if stream_url == STREAM_URL:
            return "esp32"
        return "custom"

    # ========================================================
    # Stream control
    # ========================================================

    def start(self) -> None:
        """
        Connect to the configured camera stream and start the
        background frame reader.
        """

        with self._lifecycle_lock:
            if self.started:
                return
            if self._reader_thread is not None and self._reader_thread.is_alive():
                raise RuntimeError("Previous camera reader has not terminated.")
            if self._started_before and not self._managed_generation:
                self.source_generation += 1

            print(f"[Camera] Connecting to {self.camera_model}...")
            params = [
                cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,
                int(CAMERA_OPEN_TIMEOUT_MS),
                cv2.CAP_PROP_READ_TIMEOUT_MSEC,
                int(CAMERA_READ_TIMEOUT_MS),
            ]
            capture = None
            try:
                capture = cv2.VideoCapture(self.stream_url, cv2.CAP_FFMPEG, params)
                if not capture.isOpened():
                    raise RuntimeError(f"Unable to open {self.camera_model} stream.")
            except Exception as exc:
                if capture is not None:
                    try:
                        capture.release()
                    except Exception:
                        pass
                if isinstance(exc, RuntimeError) and str(exc).startswith("Unable to open"):
                    raise
                raise RuntimeError(
                    f"Unable to open {self.camera_model} stream using bounded FFmpeg timeouts "
                    f"({type(exc).__name__})."
                ) from None

        # ----------------------------------------------------
        # Low-latency capture configuration
        # ----------------------------------------------------
        #
        # These properties are best-effort. MJPEG HTTP streams
        # may ignore them depending on the backend.
        # ----------------------------------------------------

            try:
                capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            except Exception:
                pass

        # ----------------------------------------------------
        # Reset state
        # ----------------------------------------------------

            self.capture = capture

            self.frame_count = 0
            self.start_time = time.perf_counter()

            with self._frame_lock:
                self._latest_frame = None
                self._reader_error = None
                self._accept_frames = True
                self._reader_diag = self._empty_reader_diagnostics()
                self._reader_diag["state"] = "running"

            self.started = True
            self._reader_running.set()

        # ----------------------------------------------------
        # Start ONE reader thread.
        #
        # IMPORTANT:
        # The reader thread is now the ONLY place where
        # capture.read() is called.
        # ----------------------------------------------------

            self._reader_thread = threading.Thread(
                target=self._reader_loop,
                name=f"CameraFrameReader-{self.source_id}-{self.source_generation}",
                daemon=True,
            )
            try:
                self._reader_thread.start()
            except Exception:
                self._reader_thread = None
                self.started = False
                self._reader_running.clear()
                with self._frame_lock:
                    self._accept_frames = False
                try:
                    capture.release()
                except Exception:
                    pass
                self.capture = None
                raise RuntimeError("Camera reader worker could not be started.") from None
            self._started_before = True

            print(f"[Camera] {self.camera_model} connected.")

    # --------------------------------------------------------
    # Stop
    # --------------------------------------------------------

    def stop(self) -> None:
        """
        Stop the camera reader thread and release the stream.

        The reader thread is stopped before VideoCapture is
        released to avoid OpenCV access from two threads.
        """

        with self._lifecycle_lock:
            self.invalidate()
            reader_thread = self._reader_thread
            if (
                reader_thread is not None
                and reader_thread.is_alive()
                and reader_thread is not threading.current_thread()
            ):
                reader_thread.join(timeout=CAMERA_STOP_TIMEOUT_SEC)

            if reader_thread is not None and reader_thread.is_alive():
                raise TimeoutError(
                    f"{self.camera_model} reader did not terminate within "
                    f"{CAMERA_STOP_TIMEOUT_SEC:.1f} seconds; capture retained safely."
                )

            # Never release while a reader could still be inside read().
            capture = self.capture
            if capture is not None:
                try:
                    capture.release()
                except Exception as exc:
                    raise RuntimeError(
                        f"Could not release {self.camera_model} capture ({type(exc).__name__})."
                    ) from None

            self.capture = None
            self._reader_thread = None
            with self._frame_lock:
                self._latest_frame = None
                self._reader_error = None
                self._accept_frames = False
            was_started = self.started
            self.started = False

        if was_started:
            print(f"[Camera] {self.camera_model} stream stopped.")

    def invalidate(self) -> None:
        """Prevent further frame publication and discard the current frame."""
        self._reader_running.clear()
        with self._frame_lock:
            self._accept_frames = False
            self._latest_frame = None

    # ========================================================
    # Background reader
    # ========================================================

    def _reader_loop(self) -> None:
        """
        Continuously read frames from the ESP32-CAM.

        This is the ONLY method allowed to call
        VideoCapture.read().

        The loop intentionally keeps only the newest frame.
        If the processing pipeline is slower than the camera,
        intermediate frames are discarded automatically.
        """

        failure_started: Optional[float] = None
        last_success_time: Optional[float] = None
        exit_reason = "stop_requested"
        capture = self.capture
        while self._reader_running.is_set() and capture is not None:
            read_start = time.perf_counter()
            try:
                success, frame = capture.read()
            except Exception as exc:
                with self._frame_lock:
                    if self._accept_frames:
                        self._reader_error = RuntimeError(
                            f"Camera reader failed ({type(exc).__name__})."
                        )
                    self._reader_diag["read_failures"] += 1
                    self._reader_diag["consecutive_failures"] += 1
                exit_reason = "read_exception"
                break
            read_end = time.perf_counter()
            read_duration_ms = (read_end - read_start) * 1000.0

            if not success or frame is None:
                with self._frame_lock:
                    self._record_read_duration(read_duration_ms)
                    self._reader_diag["read_failures"] += 1
                    self._reader_diag["consecutive_failures"] += 1
                if failure_started is None:
                    failure_started = time.monotonic()
                if time.monotonic() - failure_started >= CAMERA_READ_FAILURE_TIMEOUT_SEC:
                    with self._frame_lock:
                        if self._accept_frames:
                            self._reader_error = RuntimeError(
                                "Camera stopped returning decoded frames."
                            )
                    exit_reason = "read_failure_timeout"
                    break
                time.sleep(0.02)
                continue

            failure_started = None
            decode_interval_ms = (
                (read_end - last_success_time) * 1000.0
                if last_success_time is not None else None
            )
            last_success_time = read_end
            camera_frame = CameraFrame(
                frame=frame,
                timestamp=time.perf_counter(),
                frame_id=self.frame_count + 1,
                source_id=self.source_id,
                source_generation=self.source_generation,
            )
            generation_is_current = (
                self._generation_validator is None
                or self._generation_validator(self.source_generation)
            )
            with self._frame_lock:
                self._record_read_duration(read_duration_ms)
                self._reader_diag["consecutive_failures"] = 0
                if decode_interval_ms is not None:
                    self._reader_diag["last_decode_interval_ms"] = decode_interval_ms
                    previous_max = self._reader_diag["max_decode_interval_ms"]
                    if previous_max is None or decode_interval_ms > previous_max:
                        self._reader_diag["max_decode_interval_ms"] = decode_interval_ms
                # This check is at publication time, so a delayed read from
                # an invalidated source cannot replace the active slot.
                if (
                    generation_is_current
                    and self._accept_frames
                    and self._reader_running.is_set()
                ):
                    self.frame_count += 1
                    self._latest_frame = camera_frame
                    self._reader_diag["frames_published"] += 1
                else:
                    self._reader_diag["frames_rejected"] += 1

        with self._frame_lock:
            self._reader_diag["state"] = "exited"
            self._reader_diag["exit_reason"] = exit_reason
            # Unexpected = the reader stopped on its own while the source was
            # still accepting frames (not an invalidate/stop request).
            self._reader_diag["exit_unexpected"] = bool(
                exit_reason != "stop_requested" and self._accept_frames
            )
        self._reader_running.clear()

    def _record_read_duration(self, duration_ms: float) -> None:
        """Update read-duration counters; caller holds _frame_lock."""
        self._reader_diag["last_read_duration_ms"] = duration_ms
        previous_max = self._reader_diag["max_read_duration_ms"]
        if previous_max is None or duration_ms > previous_max:
            self._reader_diag["max_read_duration_ms"] = duration_ms

    def get_reader_diagnostics(self) -> dict:
        """Return a copy of the low-level reader counters (no URLs)."""
        with self._frame_lock:
            return dict(self._reader_diag)

    # ========================================================
    # Frame acquisition
    # ========================================================

    def read(self) -> Optional[CameraFrame]:
        """
        Return the newest available camera frame.

        IMPORTANT
        ---------
        This method does NOT call cv2.VideoCapture.read().

        The background reader continuously acquires frames and
        discards stale frames. Therefore this method returns
        the newest frame available at the time of the call.

        Returns
        -------
        CameraFrame or None
            Latest decoded frame, or None if no frame has been
            received yet.

        Raises
        ------
        RuntimeError
            If the camera has not been started, the reader failed, or the
            newest frame is stale.

        Failure handling never blocks the caller: the camera is invalidated
        (no further frames are published and the reader is asked to exit)
        but the reader join and capture release are left to the camera
        lifecycle owner (vision.camera_supervisor), which calls stop() on
        its own thread.
        """

        if not self.started:
            raise RuntimeError(
                "Camera is not started. "
                "Call camera.start() first."
            )

        # ----------------------------------------------------
        # Get newest frame.
        # ----------------------------------------------------

        with self._frame_lock:
            camera_frame = self._latest_frame if self._accept_frames else None
            error = self._reader_error

        if error is not None:
            self.invalidate()
            raise RuntimeError(str(error)) from None

        # ----------------------------------------------------
        # No frame received yet.
        # ----------------------------------------------------

        if camera_frame is None:
            return None

        if time.perf_counter() - camera_frame.timestamp > FRAME_STALE_TIMEOUT_SEC:
            stale_error = RuntimeError("Camera stream stopped delivering fresh frames.")
            with self._frame_lock:
                # Keep reporting the failure on later reads until stop().
                if self._reader_error is None:
                    self._reader_error = stale_error
                self._reader_diag["stale_frames_detected"] += 1
            self.invalidate()
            raise RuntimeError(str(stale_error)) from None

        # ----------------------------------------------------
        # Return the latest frame.
        #
        # We intentionally do NOT clear _latest_frame here.
        #
        # If the pipeline temporarily calls read() faster than
        # the camera produces frames, returning the latest frame
        # again is preferable to blocking.
        # ----------------------------------------------------

        return camera_frame

    # ========================================================
    # Camera information
    # ========================================================

    def get_frame_count(self) -> int:
        """
        Return the number of successfully acquired frames.
        """

        return self.frame_count

    # --------------------------------------------------------

    def get_elapsed_time(self) -> float:
        """
        Return elapsed acquisition time in seconds.
        """

        if self.start_time is None:
            return 0.0

        return time.perf_counter() - self.start_time

    # --------------------------------------------------------

    def get_fps(self) -> float:
        """
        Estimate average camera acquisition FPS.
        """

        elapsed = self.get_elapsed_time()

        if elapsed <= 0:
            return 0.0

        return self.frame_count / elapsed

    # --------------------------------------------------------

    def get_resolution(
        self,
    ) -> Optional[tuple[int, int]]:
        """
        Return the actual resolution reported by the stream.

        Returns
        -------
        tuple[int, int] or None
            (width, height)
        """

        capture = self.capture

        if capture is None:
            return None

        try:

            width = int(
                capture.get(
                    cv2.CAP_PROP_FRAME_WIDTH
                )
            )

            height = int(
                capture.get(
                    cv2.CAP_PROP_FRAME_HEIGHT
                )
            )

        except Exception:
            return None

        if width <= 0 or height <= 0:
            return None

        return width, height

    # ========================================================
    # Reader diagnostics
    # ========================================================

    def has_reader_error(self) -> bool:
        """
        Return True if the background reader encountered an error.
        """

        return self._reader_error is not None

    # --------------------------------------------------------

    def get_reader_error(self) -> Optional[Exception]:
        """
        Return the last reader exception, if any.
        """

        return self._reader_error

    # ========================================================
    # Context manager
    # ========================================================

    def __enter__(self) -> "CameraAcquisition":

        self.start()

        return self

    # --------------------------------------------------------

    def __exit__(
        self,
        exc_type,
        exc,
        tb,
    ) -> None:

        self.stop()
