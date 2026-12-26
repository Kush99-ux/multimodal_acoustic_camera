"""
demo.core.runner
================
Robust multimodal pipeline driver with hardware connection management,
graceful error handling, and simulation fallback.
"""

from __future__ import annotations
import os
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple
import cv2
import numpy as np

from config.redaction import redact_text, redact_url
from config.settings import (
    STREAM_URL,
    CAMERA_FOV_H,
    CAMERA_FOV_V,
    CAMERA_FOV_BY_SOURCE,
    SYNC_TOLERANCE_MS,
    AUDIO_RECOVERY_MAX_ATTEMPTS,
    AUDIO_RECOVERY_INITIAL_DELAY_SEC,
    AUDIO_RECOVERY_MAX_DELAY_SEC,
    SESSION_RECORDING_QUEUE_CAPACITY,
    SESSION_RECORDING_MAX_BYTES,
)
from acoustic.audio import AudioAcquisition, AudioFrame
from acoustic.music import MusicLocalizer
from acoustic.models import AcousticFrame
from vision.camera import CameraAcquisition, CameraFrame
from vision.segmentation import YOLOSegmenter
from fusion.synchronization import TimestampSynchronizer
from fusion.visualization import AcousticHeatmapVisualizer
from demo.core.diagnostics import StreamDiagnostics
from demo.core.logger import DemoLogger
from demo.core.projection import EMPTY_FOV_FIELDS, ProjectionSelector
from hardware.devices import AudioDeviceInfo, find_uma16_device, resolve_camera_stream


@dataclass(frozen=True)
class AcousticIteration:
    """Result of one audio read + MUSIC iteration (no camera or YOLO data)."""

    telemetry: Dict[str, Any]
    heatmap: Optional[np.ndarray]
    raw_audio: Optional[np.ndarray]
    audio_read_attempted: bool


class DemoPipelineRunner:

    """
    Orchestrates live acquisition from ESP32-CAM and UMA-16, executes
    MUSIC and YOLO, and produces unified telemetry for the UI panels.

    The live application runs the stages on independent threads (see
    demo.core.pipeline): ``acoustic_step()`` is the acoustic worker's unit of
    work. ``step()`` runs every stage serially and is kept for compatibility.
    """

    def __init__(
        self,
        stream_url: Optional[str] = None,
        simulate: bool = False,
        log_dir: str = "scratch/demo_results",
        audio_device: Optional[int | str] = None,
    ) -> None:
        self.stream_url = stream_url if stream_url is not None else STREAM_URL
        self.simulate = simulate
        self.log_dir = log_dir
        self.audio_device = audio_device
        self.selected_audio_info: Optional[AudioDeviceInfo] = None

        # Subsystems

        self.camera: Optional[CameraAcquisition] = None
        self.audio: Optional[AudioAcquisition] = None
        self.localizer: Optional[MusicLocalizer] = None
        self.segmenter: Optional[YOLOSegmenter] = None
        self.synchronizer = TimestampSynchronizer(tolerance_ms=SYNC_TOLERANCE_MS)
        self.visualizer = AcousticHeatmapVisualizer(alpha=0.45)
        self.projections = ProjectionSelector(
            self.visualizer,
            (CAMERA_FOV_H, CAMERA_FOV_V),
            CAMERA_FOV_BY_SOURCE,
            lambda fov_h, fov_v: AcousticHeatmapVisualizer(
                alpha=0.45, horizontal_fov_deg=fov_h, vertical_fov_deg=fov_v
            ),
        )
        self.diagnostics = StreamDiagnostics()
        self.logger = DemoLogger(
            output_dir=self.log_dir,
            session_queue_capacity=SESSION_RECORDING_QUEUE_CAPACITY,
            session_max_bytes=SESSION_RECORDING_MAX_BYTES,
        )

        # Connection & operational states
        self.camera_connected = False
        self.audio_connected = False
        self.music_running = False
        self.yolo_running = False
        self.yolo_enabled = True
        self.diagnostics_enabled = False
        self.is_synchronized = False

        # Simulation assets if simulate=True
        self._sim_audio_frames: Optional[np.ndarray] = None
        self._sim_image: Optional[np.ndarray] = None
        # False when _sim_image is only the blank fallback image.
        self.sim_image_available = False
        self._sim_frame_idx = 0

        # Ground truth click target
        self.gt_click: Optional[Tuple[int, int]] = None
        self.gt_mode_enabled = False

        # Most recent telemetry snapshot
        self.latest_telemetry: Dict[str, Any] = self._init_empty_telemetry()
        self.latest_camera_frame: Optional[np.ndarray] = None
        self.latest_overlaid_frame: Optional[np.ndarray] = None
        self.latest_heatmap: Optional[np.ndarray] = None
        self.latest_raw_audio: Optional[np.ndarray] = None
        self.diagnostic_recorder = None
        self._runner_iteration_id = 0
        self._localization_sequence_id = 0
        self._last_processed_audio_timestamp: Optional[float] = None
        self._last_music_processing_start: Optional[float] = None

        self._init_subsystems()

    def _init_empty_telemetry(self, include_sync_stats: bool = True) -> Dict[str, Any]:
        # The rolling sync statistics belong to the thread that measures
        # synchronization; the acoustic worker must not read them.
        return {
            "timestamp": time.time(),
            "camera_connected": False,
            "camera_frame_id": 0,
            "camera_timestamp": 0.0,
            "camera_timestamp_kind": "opencv_decode_arrival_monotonic",
            "audio_connected": False,
            "audio_frame_id": 0,
            "audio_timestamp": 0.0,
            "audio_timestamp_kind": "host_callback_arrival_monotonic",
            "audio_read_error_type": None,
            "audio_read_duration_ms": 0.0,
            "audio_read_wait_duration_ms": 0.0,
            "audio_age_at_music_start_ms": None,
            "audio_window_interval_ms": None,
            "music_update_interval_ms": None,
            "audio_window_sample_count": 0,
            "audio_input_samples_received": 0,
            "audio_buffer_occupancy": 0,
            "audio_buffer_capacity": 0,
            "audio_skipped_windows": 0,
            "audio_total_skipped_windows": 0,
            "audio_ring_overwrite_samples": 0,
            "audio_callback_block_sequence": 0,
            "audio_portaudio_overflow_count": 0,
            "localization_sequence_id": None,
            "localization_status": "no_audio_frame",
            "localization_error_type": None,
            "result_timestamp": None,
            "music_processing_start_timestamp": None,
            "music_processing_end_timestamp": None,
            "music_processing_duration_ms": 0.0,
            "music_diagnostics": {},
            "normalized_peak_response": None,
            "peak_separation_normalized": None,
            "audio_frame_age_ms": None,
            "camera_retrieval_duration_ms": 0.0,
            "camera_frame_age_ms": None,
            "camera_source_id": None,
            "camera_generation_id": None,
            **EMPTY_FOV_FIELDS,
            "yolo_inference_duration_ms": 0.0,
            "total_runner_step_ms": 0.0,
            "runner_iteration_id": None,
            "audio_read_outcome": "not_attempted",
            "audio_callback_count": 0,
            "audio_callback_interval_min_ms": None,
            "audio_callback_interval_max_ms": None,
            "audio_callback_interval_mean_ms": None,
            "audio_callback_interval_ms": None,
            "audio_callback_input_timestamp": None,
            "audio_callback_input_interval_ms": None,
            "audio_callback_arrival_timestamp": None,
            "audio_buffer_write_complete_timestamp": None,
            "audio_callback_lock_wait_ms": None,
            "audio_callback_write_duration_ms": None,
            "audio_consumer_wake_latency_ms": None,
            "audio_eligible_window_sequence": 0,
            "audio_read_timeout_count": 0,
            "audio_frames_returned": 0,
            "audio_input_finite_fraction": None,
            "audio_rms": None,
            "audio_channel_rms": None,
            "audio_channel_peak": None,
            "music_processing_status": "not_attempted",
            "heatmap_available": False,
            "heatmap_all_zero": None,
            "heatmap_overlay_rendered": False,
            "direction_unavailable_reason": "not_attempted",
            "result_age_ms": None,
            "result_publication_status": "not_published",
            "camera_status": "camera_unavailable",
            "sync_status": "sync_unavailable",
            "music_running": False,
            "yolo_running": False,
            "yolo_enabled": True,
            "synchronized": False,
            # None means "not measured" (no camera/audio frame pair this step).
            "sync_delta_ms": None,
            "azimuth_deg": None,
            "elevation_deg": None,
            "peak_db": 0.0,
            "peak_valid": False,
            "peak_direction_available": False,
            "overlay_u": None,
            "overlay_v": None,
            "yolo_object": "NONE",
            "yolo_confidence": 0.0,
            "yolo_box": None,
            "yolo_center": None,
            "yolo_latency_ms": 0.0,
            "gt_click": None,
            "pixel_error_gt": None,
            "mic_rms": np.zeros(16, dtype=np.float32),
            "band_energies": [(f, 0.0, -60.0) for f in [500, 1000, 1500, 2000, 2500, 3000]],
            "sync_stats": self.diagnostics.get_sync_stats() if include_sync_stats else {},
        }

    def _init_subsystems(self) -> None:
        """Initialize models and hardware connections with graceful fallbacks."""
        print("[DemoRunner] Loading YOLO11n-seg model...")
        try:
            self.segmenter = YOLOSegmenter()
            self.yolo_running = True
            print("[DemoRunner] YOLO11n-seg initialized.")
        except Exception as e:
            print(f"[DemoRunner] Warning: YOLO initialization failed: {e}")
            self.yolo_running = False

        print("[DemoRunner] Initializing 6-band MUSIC localizer...")
        try:
            self.localizer = MusicLocalizer()
            self.music_running = True
            print("[DemoRunner] MUSIC localizer initialized.")
        except Exception as e:
            print(f"[DemoRunner] Warning: MUSIC localizer initialization failed: {e}")
            self.music_running = False

        if self.simulate:
            self._init_simulation_assets()
        else:
            self._connect_hardware()

    def _init_simulation_assets(self) -> None:
        """Load genuine recorded experimental files for hardware-independent demonstration."""
        print("[DemoRunner] Operating in SIMULATION / REPLAY mode.")
        npy_path = "scratch/moderate_left_audio_frames.npy"
        img_path = "scratch/left_representative.jpg"

        if os.path.exists(npy_path):
            self._sim_audio_frames = np.load(npy_path)
            print(f"[DemoRunner] Loaded {len(self._sim_audio_frames)} simulation audio frames from {npy_path}.")
            self.audio_connected = True
        else:
            print(f"[DemoRunner] Warning: Simulation audio file {npy_path} not found.")

        if os.path.exists(img_path):
            self._sim_image = cv2.imread(img_path)
            self.sim_image_available = self._sim_image is not None
            print(f"[DemoRunner] Loaded simulation image from {img_path}.")
            self.camera_connected = True
        else:
            self._sim_image = np.zeros((480, 640, 3), dtype=np.uint8)

    def _connect_hardware(self) -> None:
        """Attempt connections to ESP32-CAM and miniDSP UMA-16."""
        # 1. Resolve and validate ESP32-CAM stream
        print(f"[DemoRunner] Resolving ESP32-CAM stream URL: {redact_url(self.stream_url)}...")
        resolved_url, stream_info = resolve_camera_stream(explicit_url=self.stream_url)
        self.stream_url = resolved_url

        if stream_info.is_online:
            res_str = f"{stream_info.resolution[0]}x{stream_info.resolution[1]}" if stream_info.resolution else "unknown"
            print(f"[DemoRunner] ESP32-CAM stream verified online ({res_str}, {stream_info.latency_ms:.1f}ms).")
            try:
                self.camera = CameraAcquisition(stream_url=self.stream_url)
                self.camera.start()
                self.camera_connected = True
                print("[DemoRunner] Camera reader thread started.")
            except Exception as e:
                print(f"[DemoRunner] ESP32-CAM connection error: {redact_text(e)}")
                self.camera_connected = False
        else:
            print(f"[DemoRunner] ESP32-CAM offline: {stream_info.error_message}. Deferring connection.")
            self.camera_connected = False

        # 2. Discover and validate miniDSP UMA-16 audio device
        print(f"[DemoRunner] Discovering 16-channel UMA-16 audio device (preference: {self.audio_device})...")
        dev, status_msg = find_uma16_device(preference=self.audio_device)
        self.selected_audio_info = dev

        if dev is not None:
            print(f"[DemoRunner] {status_msg}")
            print(
                f"[DemoRunner] Connecting AudioAcquisition on device [{dev.index}] "
                f"'{dev.name}' ({dev.max_input_channels} ch @ 48000 Hz, {dev.hostapi_name})..."
            )
            try:
                self.audio = AudioAcquisition(device=dev.index)
                self.audio.start()
                self.audio_connected = True
                print("[DemoRunner] UMA-16 audio stream started.")
            except Exception as e:
                print(f"[DemoRunner] UMA-16 audio stream deferred: {redact_text(e)}")
                self.audio_connected = False
        else:
            print(f"[DemoRunner] UMA-16 connection deferred: {status_msg}")
            self.audio_connected = False


    def step(self) -> Dict[str, Any]:
        """
        Execute one acquisition, processing, and fusion iteration.
        Returns the complete updated live telemetry dictionary.
        """
        step_start = time.perf_counter()
        telemetry = self._begin_iteration()
        # Clear the per-iteration output first. Missing audio or a failed
        # localization must never inherit a previous map as a current result.
        self.latest_heatmap = None

        # 1-2. ACQUIRE AUDIO AND LOCALIZE (MUSIC)
        audio_frame, raw_audio_data, _, heatmap = self._acoustic_stage(telemetry)
        self.latest_raw_audio = raw_audio_data
        self.latest_heatmap = heatmap

        # Live audio diagnostics only when enabled (Diagnostic profile or Mode 7)
        if raw_audio_data is not None and self.diagnostics_enabled:
            self.compute_audio_diagnostics(telemetry, raw_audio_data)

        # ----------------------------------------------------
        # 3. ACQUIRE CAMERA
        # ----------------------------------------------------
        cam_frame_obj: Optional[CameraFrame] = None
        raw_cam_img: Optional[np.ndarray] = None
        camera_retrieval_start = time.perf_counter()

        if self.simulate and self._sim_image is not None:
            raw_cam_img = self._sim_image.copy()
            cam_frame_obj = CameraFrame(
                frame=raw_cam_img, timestamp=time.perf_counter(), frame_id=self._sim_frame_idx
            )
            self.camera_connected = True
        elif self.camera is not None and self.camera_connected:
            try:
                cam_frame_obj = self.camera.read()
                if cam_frame_obj is not None:
                    raw_cam_img = cam_frame_obj.frame
            except Exception as exc:
                # The camera lifecycle owner (vision.camera_supervisor) reads
                # this field and schedules the stop/retry off this thread.
                self.camera_connected = False
                telemetry["camera_read_error_type"] = type(exc).__name__
        telemetry["camera_retrieval_duration_ms"] = (
            time.perf_counter() - camera_retrieval_start
        ) * 1000.0

        if raw_cam_img is None:
            # Fallback placeholder frame
            raw_cam_img = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.putText(
                raw_cam_img,
                "[!] CAMERA UNAVAILABLE",
                (80, 240),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (60, 60, 220),
                2,
                cv2.LINE_AA,
            )

        self.latest_camera_frame = raw_cam_img
        h_img, w_img = raw_cam_img.shape[:2]

        if cam_frame_obj is not None:
            telemetry["camera_status"] = "frame_available"
            telemetry["camera_frame_id"] = int(cam_frame_obj.frame_id)
            telemetry["camera_timestamp"] = float(cam_frame_obj.timestamp)
            telemetry["camera_frame_age_ms"] = (
                time.perf_counter() - float(cam_frame_obj.timestamp)
            ) * 1000.0
            telemetry["camera_source_id"] = getattr(cam_frame_obj, "source_id", None)
            telemetry["camera_generation_id"] = getattr(cam_frame_obj, "source_generation", None)
        else:
            telemetry["camera_status"] = "camera_unavailable" if not self.camera_connected else "no_camera_frame"

        # Low-level reader counters (read durations, failures, exit reason).
        # Reported even after the camera was marked disconnected, so the
        # trace records why the reader stopped.
        reader_diagnostics = (
            getattr(self.camera, "get_reader_diagnostics", None)
            if self.camera is not None and not self.simulate
            else None
        )
        if callable(reader_diagnostics):
            try:
                for key, value in reader_diagnostics().items():
                    telemetry[f"camera_reader_{key}"] = value
            except Exception as exc:
                telemetry["camera_reader_diagnostics_error_type"] = type(exc).__name__

        # ----------------------------------------------------
        # 4. VISION (YOLO11n-seg)
        # ----------------------------------------------------
        detections = []
        if self.yolo_enabled and self.segmenter is not None and raw_cam_img is not None and self.camera_connected:
            t_start = time.perf_counter()
            # Isolated stage: a YOLO failure must not discard the acoustic
            # result of this step (C-20).
            try:
                detections = list(self.segmenter.detect(raw_cam_img) or [])
            except Exception as exc:
                detections = []
                telemetry["yolo_error_type"] = type(exc).__name__
            telemetry["yolo_latency_ms"] = float((time.perf_counter() - t_start) * 1000.0)
            telemetry["yolo_inference_duration_ms"] = telemetry["yolo_latency_ms"]

            if telemetry.get("yolo_error_type"):
                telemetry["yolo_object"] = "ERROR"
                telemetry["yolo_confidence"] = 0.0
            elif detections:
                best = max(detections, key=lambda d: d.confidence)
                telemetry["yolo_object"] = str(best.class_name)
                telemetry["yolo_confidence"] = float(best.confidence)
                telemetry["yolo_box"] = best.bbox
                telemetry["yolo_center"] = best.bbox_centroid
            else:
                telemetry["yolo_object"] = "NONE"
                telemetry["yolo_confidence"] = 0.0
        else:
            telemetry["yolo_latency_ms"] = 0.0
            if not self.yolo_enabled:
                telemetry["yolo_object"] = "DISABLED"
                telemetry["yolo_confidence"] = 0.0
                telemetry["yolo_box"] = None
                telemetry["yolo_center"] = None

        # ----------------------------------------------------
        # 5. SYNCHRONIZATION
        # ----------------------------------------------------
        if cam_frame_obj is not None and audio_frame is not None:
            delta_ms = abs(cam_frame_obj.timestamp - audio_frame.timestamp) * 1000.0
            telemetry["sync_delta_ms"] = float(delta_ms)
            telemetry["synchronized"] = bool(delta_ms <= SYNC_TOLERANCE_MS)
            telemetry["sync_status"] = "synchronized" if telemetry["synchronized"] else "outside_tolerance"
            self.diagnostics.record_sync_delta(delta_ms)
        else:
            telemetry["sync_status"] = "sync_unavailable"
            telemetry["sync_unavailable_reason"] = (
                "camera_unavailable" if cam_frame_obj is None
                else "no_audio_frame" if audio_frame is None
                else "incomplete_frame_pair"
            )
        telemetry["sync_stats"] = self.diagnostics.get_sync_stats()

        # ----------------------------------------------------
        # 6. ACOUSTIC PROJECTION & VISUAL OVERLAY
        # ----------------------------------------------------
        # Isolated stage: a projection or drawing failure must not discard
        # the acoustic result of this step (C-20).
        try:
            self.annotate_projection(telemetry, w_img, h_img, self.gt_click)
            overlaid = self.render_overlay(telemetry, raw_cam_img, detections, self.latest_heatmap)
        except Exception as exc:
            telemetry["overlay_error_type"] = type(exc).__name__
            overlaid = raw_cam_img.copy()
        self.latest_overlaid_frame = overlaid

        self._finish_step(telemetry, step_start)
        return telemetry
    def _begin_iteration(self, include_sync_stats: bool = True) -> Dict[str, Any]:
        self._runner_iteration_id = getattr(self, "_runner_iteration_id", 0) + 1
        telemetry = self._init_empty_telemetry(include_sync_stats)
        telemetry["timestamp"] = time.time()
        telemetry["runner_iteration_id"] = self._runner_iteration_id
        return telemetry

    def acoustic_step(self) -> AcousticIteration:
        """
        One audio read + MUSIC iteration, for the acoustic worker (C-02).

        Never touches the camera, YOLO, overlays, recorders or the
        ``latest_*`` attributes, so nothing visual can delay it.
        """
        iteration_start = time.perf_counter()
        telemetry = self._begin_iteration(include_sync_stats=False)
        _, raw_audio, read_attempted, heatmap = self._acoustic_stage(telemetry)
        telemetry["audio_connected"] = self.audio_connected
        telemetry["music_running"] = self.music_running
        self._derive_result_fields(telemetry, heatmap)
        telemetry["acoustic_iteration_duration_ms"] = (
            time.perf_counter() - iteration_start
        ) * 1000.0
        return AcousticIteration(telemetry, heatmap, raw_audio, read_attempted)

    def compute_audio_diagnostics(self, telemetry: Dict[str, Any], raw_audio: np.ndarray) -> None:
        """Optional per-channel and per-band display values (isolated)."""
        try:
            telemetry["mic_rms"] = self.diagnostics.compute_mic_rms(raw_audio)
            telemetry["band_energies"] = self.diagnostics.compute_band_energies(raw_audio)
        except Exception as exc:
            telemetry["audio_diagnostics_error_type"] = type(exc).__name__

    def _acoustic_stage(
        self, telemetry: Dict[str, Any]
    ) -> Tuple[Optional[AudioFrame], Optional[np.ndarray], bool, Optional[np.ndarray]]:
        """
        Read one audio window and localize it.

        Returns (audio_frame, raw_audio, read_attempted, heatmap).
        """
        # ----------------------------------------------------
        # 1. ACQUIRE AUDIO
        # ----------------------------------------------------
        audio_frame: Optional[AudioFrame] = None
        raw_audio_data: Optional[np.ndarray] = None
        heatmap: Optional[np.ndarray] = None
        audio_read_error: Optional[Exception] = None
        audio_read_attempted = False
        # Bounded recovery of a stream that previously failed. A healthy
        # stream is never restarted (see _maybe_recover_audio).
        self._maybe_recover_audio()
        audio_read_start = time.perf_counter()

        if self.simulate and self._sim_audio_frames is not None:
            raw_audio_data = self._sim_audio_frames[self._sim_frame_idx % len(self._sim_audio_frames)]
            self._sim_frame_idx += 1
            audio_frame = AudioFrame(data=raw_audio_data, timestamp=time.perf_counter(), frame_id=self._sim_frame_idx)
            self.audio_connected = True
        elif self.audio is not None and self.audio_connected:
            audio_read_attempted = True
            try:
                # A 2048-sample hop at 48 kHz takes about 42.7 ms. Allow a
                # small scheduling margin so the read does not time out just
                # before the next normally scheduled callback block arrives.
                audio_frame = self.audio.read(timeout=0.05)
                if audio_frame is not None:
                    raw_audio_data = audio_frame.data
            except Exception as exc:
                self.audio_connected = False
                audio_read_error = exc
                telemetry["audio_read_error_type"] = type(exc).__name__
                self._note_audio_failure(type(exc).__name__)
        audio_read_end = time.perf_counter()
        telemetry["audio_read_duration_ms"] = (audio_read_end - audio_read_start) * 1000.0
        if audio_frame is not None and not self.simulate:
            self._note_audio_frame()
        telemetry.update(self._audio_recovery_telemetry())

        if audio_frame is not None:
            telemetry["audio_read_outcome"] = getattr(audio_frame, "read_outcome", "frame_returned")
            telemetry["audio_frames_returned"] = int(audio_frame.frame_id)
            telemetry["audio_read_timeout_count"] = int(
                getattr(audio_frame, "read_timeout_count", 0)
            )
            telemetry["audio_read_wait_duration_ms"] = float(
                getattr(audio_frame, "read_wait_duration_ms", 0.0)
            )
            telemetry["audio_callback_count"] = int(getattr(audio_frame, "callback_count", 0))
            telemetry["audio_callback_interval_min_ms"] = getattr(audio_frame, "callback_interval_min_ms", None)
            telemetry["audio_callback_interval_max_ms"] = getattr(audio_frame, "callback_interval_max_ms", None)
            telemetry["audio_callback_interval_mean_ms"] = getattr(audio_frame, "callback_interval_mean_ms", None)
            telemetry["audio_callback_interval_ms"] = getattr(audio_frame, "callback_interval_ms", None)
            telemetry["audio_callback_input_timestamp"] = getattr(audio_frame, "callback_input_timestamp", None)
            telemetry["audio_callback_input_interval_ms"] = getattr(audio_frame, "callback_input_interval_ms", None)
            telemetry["audio_callback_arrival_timestamp"] = getattr(audio_frame, "callback_arrival_timestamp", None)
            telemetry["audio_buffer_write_complete_timestamp"] = getattr(
                audio_frame, "buffer_write_complete_timestamp", None
            )
            telemetry["audio_callback_lock_wait_ms"] = getattr(audio_frame, "callback_lock_wait_ms", None)
            telemetry["audio_callback_write_duration_ms"] = getattr(
                audio_frame, "callback_write_duration_ms", None
            )
            telemetry["audio_consumer_wake_latency_ms"] = getattr(
                audio_frame, "consumer_wake_latency_ms", None
            )
            telemetry["audio_eligible_window_sequence"] = int(
                getattr(audio_frame, "eligible_window_sequence", 0)
            )
            telemetry["audio_input_finite_fraction"] = float(getattr(audio_frame, "input_finite_fraction", 1.0))
            telemetry["audio_rms"] = float(getattr(audio_frame, "rms", 0.0))
            telemetry["audio_channel_rms"] = list(getattr(audio_frame, "channel_rms", ()))
            telemetry["audio_channel_peak"] = list(getattr(audio_frame, "channel_peak", ()))
        elif audio_read_error is not None:
            telemetry["audio_read_outcome"] = "callback_or_stream_error"
        elif audio_frame is None:
            telemetry["audio_read_outcome"] = "no_audio_frame"

        if audio_frame is None and self.audio is not None and hasattr(self.audio, "get_diagnostics"):
            try:
                audio_diag = self.audio.get_diagnostics()
                if audio_read_attempted and audio_read_error is None:
                    telemetry["audio_read_outcome"] = audio_diag.get(
                        "last_read_outcome", "no_audio_frame"
                    )
                telemetry["audio_callback_count"] = int(audio_diag.get("callback_count", 0))
                telemetry["audio_callback_interval_min_ms"] = audio_diag.get("callback_interval_min_ms")
                telemetry["audio_callback_interval_max_ms"] = audio_diag.get("callback_interval_max_ms")
                telemetry["audio_callback_interval_mean_ms"] = audio_diag.get("callback_interval_mean_ms")
                telemetry["audio_callback_interval_ms"] = audio_diag.get("callback_interval_ms")
                telemetry["audio_callback_input_timestamp"] = audio_diag.get("callback_input_timestamp")
                telemetry["audio_callback_input_interval_ms"] = audio_diag.get("callback_input_interval_ms")
                telemetry["audio_callback_arrival_timestamp"] = audio_diag.get("callback_arrival_timestamp")
                telemetry["audio_buffer_write_complete_timestamp"] = audio_diag.get(
                    "buffer_write_complete_timestamp"
                )
                telemetry["audio_callback_lock_wait_ms"] = audio_diag.get("callback_lock_wait_ms")
                telemetry["audio_callback_write_duration_ms"] = audio_diag.get("callback_write_duration_ms")
                telemetry["audio_read_wait_duration_ms"] = audio_diag.get(
                    "last_read_wait_duration_ms", 0.0
                )
                telemetry["audio_eligible_window_sequence"] = int(
                    audio_diag.get("eligible_window_sequence", 0)
                )
                telemetry["audio_read_timeout_count"] = int(audio_diag.get("read_timeout_count", 0))
                telemetry["audio_frames_returned"] = int(audio_diag.get("frames_returned", 0))
                telemetry["audio_portaudio_overflow_count"] = int(audio_diag.get("portaudio_overflow_count", 0))
                telemetry["audio_total_skipped_windows"] = int(audio_diag.get("skipped_analysis_windows", 0))
                telemetry["audio_ring_overwrite_samples"] = int(audio_diag.get("ring_overwrite_samples", 0))
            except Exception:
                telemetry["audio_read_outcome"] = "audio_diagnostics_error"
        elif audio_frame is None:
            telemetry["audio_read_outcome"] = "no_audio_frame"

        # ----------------------------------------------------
        # 2. LOCALIZATION (MUSIC)
        # ----------------------------------------------------
        acoustic_frame: Optional[AcousticFrame] = None
        if audio_frame is not None and self.localizer is not None:
            self._localization_sequence_id += 1
            result_sequence_id = self._localization_sequence_id
            processing_start = time.perf_counter()
            telemetry["audio_age_at_music_start_ms"] = (
                processing_start - float(audio_frame.timestamp)
            ) * 1000.0
            if self._last_processed_audio_timestamp is not None:
                telemetry["audio_window_interval_ms"] = (
                    float(audio_frame.timestamp) - self._last_processed_audio_timestamp
                ) * 1000.0
            self._last_processed_audio_timestamp = float(audio_frame.timestamp)
            if self._last_music_processing_start is not None:
                telemetry["music_update_interval_ms"] = (
                    processing_start - self._last_music_processing_start
                ) * 1000.0
            self._last_music_processing_start = processing_start
            telemetry["audio_frame_age_ms"] = telemetry["audio_age_at_music_start_ms"]
            telemetry["audio_frame_id"] = int(audio_frame.frame_id)
            telemetry["audio_timestamp"] = float(audio_frame.timestamp)
            telemetry["audio_callback_block_sequence"] = int(audio_frame.callback_block_sequence)
            telemetry["audio_window_sample_count"] = int(audio_frame.sample_count)
            telemetry["audio_input_samples_received"] = int(audio_frame.input_samples_received)
            telemetry["audio_buffer_occupancy"] = int(audio_frame.buffer_occupancy)
            telemetry["audio_buffer_capacity"] = int(audio_frame.buffer_capacity)
            telemetry["audio_skipped_windows"] = int(audio_frame.skipped_windows)
            telemetry["audio_total_skipped_windows"] = int(audio_frame.total_skipped_windows)
            telemetry["audio_ring_overwrite_samples"] = int(audio_frame.ring_overwrite_samples)
            telemetry["audio_portaudio_overflow_count"] = int(audio_frame.overflow_count)
            telemetry["localization_sequence_id"] = result_sequence_id
            telemetry["music_processing_start_timestamp"] = processing_start
            telemetry["localization_status"] = "processing"
            telemetry["music_input_rms"] = float(getattr(audio_frame, "rms", 0.0))
            telemetry["music_input_db"] = None
            telemetry["noise_threshold_db"] = None
            telemetry["noise_gate_active"] = None
            telemetry["spectrum_flat"] = None
            telemetry["band_peak_agreement"] = None
            telemetry["band_peak_indices"] = None
            try:
                acoustic_frame = self.localizer.localize_audio_frame(audio_frame)
                meta = acoustic_frame.metadata
                processing_end = time.perf_counter()
                processing_duration_ms = (processing_end - processing_start) * 1000.0
                # Keep the acoustic result and runner snapshot on one identity
                # and one processing-time basis.
                meta["audio_frame_id"] = int(audio_frame.frame_id)
                meta["localization_sequence_id"] = result_sequence_id
                meta["result_timestamp"] = processing_end
                meta["music_processing_start_timestamp"] = processing_start
                meta["music_processing_end_timestamp"] = processing_end
                meta["music_processing_duration_ms"] = processing_duration_ms
                telemetry["music_processing_end_timestamp"] = processing_end
                telemetry["result_timestamp"] = processing_end
                telemetry["music_processing_duration_ms"] = processing_duration_ms
                telemetry["music_input_db"] = float(meta.get("db_level", 0.0))
                telemetry["noise_threshold_db"] = meta.get("noise_threshold_db")
                telemetry["noise_gate_active"] = meta.get("music_status") == "noise_gated"
                diagnostic_flat = bool(meta.get("spectrum_flat", False))
                result_valid = bool(meta.get("valid", False))
                telemetry["localization_status"] = (
                    "valid_flat_spectrum"
                    if result_valid and diagnostic_flat
                    else "valid" if result_valid
                    else "invalid_noise_floor"
                )
                telemetry["music_processing_status"] = str(
                    meta.get("music_status")
                    or ("flat_spectrum" if diagnostic_flat else "valid" if result_valid else "noise_gated")
                )
                telemetry["localization_sequence_id"] = result_sequence_id
                heatmap = meta.get("heatmap")
                telemetry["azimuth_deg"] = meta.get("azimuth_deg")
                telemetry["elevation_deg"] = meta.get("elevation_deg")
                telemetry["peak_db"] = float(meta.get("db_level", 0.0))
                telemetry["peak_valid"] = result_valid
                telemetry["peak_direction_available"] = result_valid and not diagnostic_flat
                telemetry["normalized_peak_response"] = float(meta.get("peak_response_normalized", meta.get("peak_value", 0.0)))
                telemetry["peak_separation_normalized"] = meta.get("peak_separation_normalized")
                # C-11 peak-validity diagnostics (reported only; never gating).
                for key in (
                    "local_peak_count",
                    "second_local_peak_response_normalized",
                    "local_peak_separation_normalized",
                    "peak_to_median_ratio",
                    "peak_on_grid_edge",
                    "peak_grid_edges",
                ):
                    telemetry[key] = meta.get(key)
                telemetry["spectrum_flat"] = diagnostic_flat
                telemetry["band_peak_agreement"] = meta.get("band_peak_agreement")
                telemetry["band_peak_indices"] = meta.get("band_peak_indices")
                telemetry["music_diagnostics"] = {
                    key: value for key, value in meta.items() if key != "heatmap"
                }
            except Exception as exc:
                heatmap = None
                processing_end = time.perf_counter()
                telemetry["music_processing_end_timestamp"] = processing_end
                telemetry["result_timestamp"] = processing_end
                telemetry["music_processing_duration_ms"] = (processing_end - processing_start) * 1000.0
                telemetry["localization_status"] = "processing_error"
                telemetry["music_processing_status"] = "processing_error"
                telemetry["localization_error_type"] = type(exc).__name__
                telemetry["peak_valid"] = False
                telemetry["peak_direction_available"] = False
                telemetry["azimuth_deg"] = None
                telemetry["elevation_deg"] = None
                telemetry["music_diagnostics"] = {
                    "localization_sequence_id": result_sequence_id,
                    "audio_frame_id": int(audio_frame.frame_id),
                    "error_type": type(exc).__name__,
                }
        elif audio_frame is None:
            telemetry["localization_status"] = (
                "audio_read_error" if audio_read_error is not None
                else "no_audio_frame" if self.audio_connected
                else "audio_unavailable"
            )
            telemetry["music_processing_status"] = (
                "audio_read_error" if audio_read_error is not None else "no_audio_frame"
            )
        else:
            telemetry["localization_status"] = "localizer_unavailable"
            telemetry["music_processing_status"] = "localizer_unavailable"

        return audio_frame, raw_audio_data, audio_read_attempted, heatmap

    def _projection(self, telemetry: Dict[str, Any]) -> Tuple[Any, Dict[str, Any]]:
        """Visualizer and FOV fields for the camera source named in telemetry."""
        selector = getattr(self, "projections", None)
        if selector is None:
            return self.visualizer, {}
        return selector.select(telemetry.get("camera_source_id"))

    def annotate_projection(
        self,
        telemetry: Dict[str, Any],
        w_img: int,
        h_img: int,
        gt_click: Optional[Tuple[int, int]],
    ) -> None:
        """Project the direction to pixels and measure the error to the GT click."""
        telemetry["overlay_u"] = None
        telemetry["overlay_v"] = None
        telemetry["pixel_error_gt"] = None
        telemetry["gt_click"] = None if gt_click is None else (int(gt_click[0]), int(gt_click[1]))
        visualizer, fov_fields = self._projection(telemetry)
        telemetry.update(fov_fields)
        if not telemetry["peak_direction_available"]:
            return
        proj_u, proj_v = visualizer.angle_to_image(
            telemetry["azimuth_deg"],
            telemetry["elevation_deg"],
            w_img,
            h_img,
        )
        telemetry["overlay_u"] = int(proj_u)
        telemetry["overlay_v"] = int(proj_v)
        if gt_click is not None:
            # Distance error is meaningful only for this valid result.
            gx, gy = gt_click
            telemetry["pixel_error_gt"] = float(
                np.sqrt((proj_u - gx) ** 2 + (proj_v - gy) ** 2)
            )

    def render_overlay(
        self,
        telemetry: Dict[str, Any],
        raw_cam_img: np.ndarray,
        detections: Any,
        heatmap: Optional[np.ndarray],
    ) -> np.ndarray:
        """
        Draw YOLO boxes, the acoustic heatmap/marker and the GT target.

        ``telemetry`` must have been through annotate_projection() for the
        same image size. ``raw_cam_img`` is never modified.
        """
        h_img, w_img = raw_cam_img.shape[:2]
        direction_available = bool(
            telemetry["peak_direction_available"] and telemetry.get("overlay_u") is not None
        )
        proj_u, proj_v = telemetry.get("overlay_u"), telemetry.get("overlay_v")

        overlaid = raw_cam_img.copy()

        # Render YOLO masks & boxes
        for det in detections:
            x1, y1, x2, y2 = [int(v) for v in det.bbox]
            cv2.rectangle(overlaid, (x1, y1), (x2, y2), (215, 85, 185), 2)
            label = f"{det.class_name} {det.confidence:.2f}"
            cv2.putText(
                overlaid,
                label,
                (x1, max(18, y1 - 6)),
                cv2.FONT_HERSHEY_DUPLEX,
                0.52,
                (215, 85, 185),
                1,
                cv2.LINE_AA,
            )

        # Render acoustic heatmap if valid. The heatmap is resampled through
        # the same projection as the peak marker (visualizer.angle_to_image),
        # so both use one azimuth/elevation reference. Pixels outside the
        # MUSIC grid are left unblended.
        if heatmap is not None and direction_available:
            try:
                visualizer, _fov_fields = self._projection(telemetry)
                projected = visualizer.heatmap_to_image(
                    heatmap,
                    w_img,
                    h_img,
                    az_values=getattr(self.localizer, "az_values", None),
                    el_values=getattr(self.localizer, "el_values", None),
                )
                coverage = np.isfinite(projected)
                h_u8 = (
                    np.clip(np.nan_to_num(projected, nan=0.0), 0.0, 1.0) * 255.0
                ).astype(np.uint8)
                colored = cv2.applyColorMap(h_u8, cv2.COLORMAP_INFERNO)
                blended = cv2.addWeighted(colored, 0.40, overlaid, 0.60, 0)
                overlaid[coverage] = blended[coverage]
                telemetry["heatmap_overlay_rendered"] = True
            except Exception as exc:
                telemetry["heatmap_overlay_error_type"] = type(exc).__name__

        # Draw optical center crosshair (reference)
        cx, cy = w_img // 2, h_img // 2
        cv2.line(overlaid, (cx - 10, cy), (cx + 10, cy), (140, 140, 140), 1, cv2.LINE_AA)
        cv2.line(overlaid, (cx, cy - 10), (cx, cy + 10), (140, 140, 140), 1, cv2.LINE_AA)

        # Draw acoustic peak marker
        if direction_available:
            cv2.drawMarker(
                overlaid,
                (proj_u, proj_v),
                (0, 240, 255),  # Yellow/amber peak
                cv2.MARKER_CROSS,
                32,
                2,
                cv2.LINE_AA,
            )
            cv2.circle(overlaid, (proj_u, proj_v), 16, (0, 240, 255), 1, cv2.LINE_AA)
            cv2.putText(
                overlaid,
                f"ACOUSTIC ({proj_u}, {proj_v})",
                (proj_u + 14, proj_v - 12),
                cv2.FONT_HERSHEY_DUPLEX,
                0.48,
                (0, 240, 255),
                1,
                cv2.LINE_AA,
            )

        # Ground truth click (error computed in annotate_projection)
        gt_click = telemetry.get("gt_click")
        if gt_click is not None:
            gx, gy = gt_click
            # Draw GT click marker
            cv2.circle(overlaid, (gx, gy), 7, (40, 130, 240), -1, cv2.LINE_AA)
            cv2.putText(
                overlaid,
                f"GT ({gx}, {gy})",
                (gx + 12, gy + 16),
                cv2.FONT_HERSHEY_DUPLEX,
                0.48,
                (40, 130, 240),
                1,
                cv2.LINE_AA,
            )

            # Draw connector line showing error
            if direction_available:
                cv2.line(overlaid, (proj_u, proj_v), (gx, gy), (40, 130, 240), 2, cv2.LINE_AA)

        return overlaid

    @staticmethod
    def _derive_result_fields(telemetry: Dict[str, Any], heatmap: Optional[np.ndarray]) -> None:
        """Heatmap availability, result age and the reason for a missing direction."""
        telemetry["heatmap_available"] = bool(
            heatmap is not None and getattr(heatmap, "size", 0) > 0
        )
        telemetry["heatmap_all_zero"] = (
            bool(np.all(heatmap == 0)) if telemetry["heatmap_available"] else None
        )
        if telemetry["peak_direction_available"]:
            telemetry["direction_unavailable_reason"] = None
        elif telemetry["music_processing_status"] == "noise_gated":
            telemetry["direction_unavailable_reason"] = "noise_gated"
        elif telemetry["music_processing_status"] == "flat_spectrum":
            telemetry["direction_unavailable_reason"] = "flat_spectrum"
        elif telemetry["music_processing_status"] == "processing_error":
            telemetry["direction_unavailable_reason"] = "processing_error"
        elif telemetry["music_processing_status"] == "localizer_unavailable":
            telemetry["direction_unavailable_reason"] = "localizer_unavailable"
        elif telemetry["music_processing_status"] == "audio_read_error":
            telemetry["direction_unavailable_reason"] = "audio_read_error"
        else:
            telemetry["direction_unavailable_reason"] = "no_audio_frame"
        if telemetry.get("result_timestamp") is not None:
            telemetry["result_age_ms"] = max(
                0.0, (time.perf_counter() - float(telemetry["result_timestamp"])) * 1000.0
            )

    def _finish_step(self, telemetry: Dict[str, Any], step_start: float) -> None:
        """Fill state flags and derived fields, then publish telemetry."""
        # Update telemetry state flags
        telemetry["camera_connected"] = self.camera_connected
        telemetry["audio_connected"] = self.audio_connected
        telemetry["music_running"] = self.music_running
        telemetry["yolo_running"] = self.yolo_running and self.yolo_enabled
        telemetry["yolo_enabled"] = self.yolo_enabled
        telemetry["diagnostics_enabled"] = self.diagnostics_enabled

        # Record frame if active session
        telemetry["total_runner_step_ms"] = (time.perf_counter() - step_start) * 1000.0
        self._derive_result_fields(telemetry, self.latest_heatmap)
        telemetry["result_publication_status"] = "runner_step_returned"
        self.latest_telemetry = telemetry
        # Recording is isolated: a trace or session-log failure must not
        # discard this step's result (C-20).
        diagnostic_recorder = getattr(self, "diagnostic_recorder", None)
        if diagnostic_recorder is not None:
            try:
                diagnostic_recorder.record_event("runner_iteration", telemetry)
            except Exception as exc:
                telemetry["session_record_error_type"] = type(exc).__name__
        try:
            self.logger.record_frame(telemetry)
        except Exception as exc:
            telemetry["session_record_error_type"] = type(exc).__name__

    # ------------------------------------------------------------------
    # Audio stream recovery (C-17)
    # ------------------------------------------------------------------
    #
    # States:
    #   healthy     stream running normally (never restarted)
    #   pending     a read/callback error occurred; restart scheduled
    #   recovering  stream restarted; waiting for the first new frame
    #   failed      MAX_ATTEMPTS restarts failed; waiting for manual [A]
    #
    # Recovery reuses AudioAcquisition.stop()/start() only; the acquisition
    # callback, ring buffer, condition wait and MUSIC are unchanged.

    def _audio_recovery(self) -> Dict[str, Any]:
        state = getattr(self, "_audio_recovery_status", None)
        if state is None:
            state = {
                "state": "healthy",
                "attempts": 0,
                "next_attempt_at": None,
                "last_error_type": None,
                "succeeded_count": 0,
                "manual_request": False,
            }
            self._audio_recovery_status = state
        return state

    def _recovery_clock(self) -> float:
        return getattr(self, "_clock", time.monotonic)()

    @staticmethod
    def _audio_retry_delay(attempt: int) -> float:
        attempt = max(1, int(attempt))
        return float(min(
            AUDIO_RECOVERY_INITIAL_DELAY_SEC * (2.0 ** (attempt - 1)),
            AUDIO_RECOVERY_MAX_DELAY_SEC,
        ))

    def _schedule_audio_retry(self, recovery: Dict[str, Any], now: float) -> None:
        if recovery["attempts"] >= AUDIO_RECOVERY_MAX_ATTEMPTS:
            recovery["state"] = "failed"
            recovery["next_attempt_at"] = None
            print(
                f"[DemoRunner] Audio recovery stopped after {recovery['attempts']} attempts "
                f"({recovery['last_error_type']}). Press A to retry."
            )
        else:
            recovery["state"] = "pending"
            recovery["next_attempt_at"] = now + self._audio_retry_delay(recovery["attempts"] + 1)

    def _note_audio_failure(self, error_type: str) -> None:
        recovery = self._audio_recovery()
        recovery["last_error_type"] = error_type
        if self.simulate or self.audio is None or recovery["state"] == "failed":
            return
        self._schedule_audio_retry(recovery, self._recovery_clock())

    def _note_audio_frame(self) -> None:
        recovery = self._audio_recovery()
        if recovery["state"] == "recovering":
            recovery["state"] = "healthy"
            recovery["attempts"] = 0
            recovery["next_attempt_at"] = None
            recovery["succeeded_count"] += 1
            print("[DemoRunner] Audio stream recovered.")

    def _maybe_recover_audio(self) -> None:
        if self.simulate or self.audio is None:
            return
        recovery = self._audio_recovery()
        now = self._recovery_clock()
        if recovery["manual_request"]:
            recovery["manual_request"] = False
            if not self.audio_connected:
                recovery["attempts"] = 0
                recovery["state"] = "pending"
                recovery["next_attempt_at"] = now
        if self.audio_connected or recovery["state"] != "pending":
            return
        if recovery["next_attempt_at"] is not None and now < recovery["next_attempt_at"]:
            return
        recovery["attempts"] += 1
        print(
            f"[DemoRunner] Restarting audio stream (attempt "
            f"{recovery['attempts']}/{AUDIO_RECOVERY_MAX_ATTEMPTS})..."
        )
        try:
            self.audio.stop()
            self.audio.start()
        except Exception as exc:
            recovery["last_error_type"] = type(exc).__name__
            self._schedule_audio_retry(recovery, self._recovery_clock())
            return
        self.audio_connected = True
        recovery["state"] = "recovering"
        recovery["next_attempt_at"] = None

    def request_audio_recovery(self) -> bool:
        """
        Manual [A]: retry a failed or pending audio stream immediately.

        Returns False (and does nothing) for a healthy stream, in simulation,
        or when no audio device was found. The restart itself runs on the
        pipeline thread at the start of the next step.
        """
        if self.simulate or self.audio is None:
            return False
        recovery = self._audio_recovery()
        if self.audio_connected and recovery["state"] in ("healthy", "recovering"):
            return False
        recovery["manual_request"] = True
        return True

    def _audio_recovery_telemetry(self) -> Dict[str, Any]:
        recovery = self._audio_recovery()
        if self.simulate:
            state = "not_applicable"
        elif self.audio is None:
            state = "no_device"
        else:
            state = recovery["state"]
        next_attempt_in = None
        if state == "pending" and recovery["next_attempt_at"] is not None:
            next_attempt_in = max(0.0, recovery["next_attempt_at"] - self._recovery_clock())
        return {
            "audio_recovery_state": state,
            "audio_recovery_attempts": recovery["attempts"],
            "audio_recovery_max_attempts": AUDIO_RECOVERY_MAX_ATTEMPTS,
            "audio_recovery_last_error_type": recovery["last_error_type"],
            "audio_recovery_next_attempt_in_s": next_attempt_in,
            "audio_recovery_succeeded_count": recovery["succeeded_count"],
        }

    def set_diagnostics_enabled(self, enabled: bool) -> None:
        """Enable or disable optional live audio diagnostic computations."""
        self.diagnostics_enabled = bool(enabled)

    def toggle_yolo(self) -> bool:
        """Toggle YOLO inference ON/OFF without stopping camera, audio, or MUSIC."""
        self.yolo_enabled = not self.yolo_enabled
        return self.yolo_enabled

    def set_ground_truth(self, u: int, v: int) -> None:
        """Set ground truth target pixel coordinates."""
        self.gt_click = (int(u), int(v))

    def clear_ground_truth(self) -> None:
        """Clear ground truth target pixel coordinates."""
        self.gt_click = None

    def save_snapshot(
        self,
        custom_image: Optional[np.ndarray] = None,
        telemetry: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        Save a canvas/camera image with its telemetry.

        Pass the telemetry that was rendered in ``custom_image`` so both files
        describe the same snapshot; the newest telemetry is the fallback.
        """
        img = custom_image if custom_image is not None else self.latest_overlaid_frame
        return self.logger.save_snapshot(
            img, telemetry if telemetry is not None else self.latest_telemetry
        )

    def toggle_session_recording(self) -> Tuple[bool, Optional[str]]:
        """
        Toggle continuous session telemetry recording on/off.

        Returns immediately. After a stop the file is still being finalized;
        logger.poll_session_result() reports when it was saved or failed.
        """
        if self.logger.recording_session:
            saved_path = self.logger.stop_session()
            return (False, saved_path)
        else:
            file_path = self.logger.start_session()
            return (True, file_path)

    def close(self) -> None:
        """Safely release camera and audio resources."""
        if self.camera is not None and self.camera_connected:
            try:
                self.camera.stop()
            except Exception:
                pass
        self.close_audio()
        print("[DemoRunner] Resources safely stopped.")

    def close_audio(self) -> bool:
        """
        Close the audio stream exactly once (later calls do nothing).

        Called by the thread that owns the audio stream when its loop ends.
        Returns True when this call performed the close.
        """
        if getattr(self, "_audio_closed", False):
            return False
        self._audio_closed = True
        if self.audio is not None:
            try:
                self.audio.stop()
            except Exception as exc:
                print(f"[DemoRunner] Audio stop failed ({type(exc).__name__}).")
        self.audio_connected = False
        return True

