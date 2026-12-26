"""
demo.app
========
Faculty Presentation Application for the Real-Time Multimodal Acoustic Camera.

Launch with:
    python demo/app.py
or for offline demonstration:
    python demo/app.py --simulate

Features:
- Full 1600x900 Ivory & Navy scientific dashboard
- 8 Interactive Modes:
    1: Live Multimodal Acoustic-Vision Fusion with Ground Truth Target click
    2: 2D MUSIC Spatial Spectrum (7,676 points, 101x76 grid)
    3: YOLO11n-seg Instance Segmentation & Confidence Tracking
    4: Guided Horizontal Localization Test (Left / Center / Right with 20-frame collection)
    5: Guided Vertical Elevation Localization Test (Above / Level / Below)
    6: Cross-Modal Timestamp Synchronization & Hardware Jitter Monitor
    7: 16-Microphone Physical Array Layout & 6 Sub-Band Spectral Power Meters
    8: Scientific Validation Benchmark Tables & Historical Verification Runs
- Destination-specific live measurements and status details
- Snapshot capture [S] and continuous session telemetry recording [R]
"""

from __future__ import annotations
import argparse
from datetime import datetime
import os
import sys
import time
import warnings
from typing import Any, List, Optional, Tuple
import cv2
import numpy as np

# Acoular's start-up notice: NumPy is loaded first, so Acoular runs Numba on one
# thread. That is expected here; only this message is hidden.
warnings.filterwarnings(
    "ignore", message="We detected that Numpy is already loaded", category=UserWarning
)

# Enable Per-Monitor DPI Awareness on Windows to prevent DWM bitmap scaling / blur
if sys.platform == "win32":
    try:
        import ctypes
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)  # Per-Monitor DPI aware
        except Exception:
            ctypes.windll.user32.SetProcessDPIAware()       # System DPI aware fallback
    except Exception:
        pass

# Ensure repository root is on sys.path
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from config.redaction import redact_text, redact_url
from config.settings import (
    ACOUSTIC_RESULT_MAX_AGE_MS,
    DISPLAY_MAX_FPS,
    DISPLAY_MIN_REFRESH_FPS,
    HOP_SIZE,
    MOBILE_CAMERA_URL,
    SAMPLE_RATE,
    STREAM_URL,
    SYNC_TOLERANCE_MS,
    VISION_RESULT_MAX_AGE_SEC,
)
from demo.core.diagnostic_recorder import DiagnosticRecorder
from demo.core.pipeline import PipelineController, PipelineLimits
from demo.core.pipeline_types import PipelineSnapshot
from demo.core.rate_meter import (
    CounterRateMeter,
    EventRateMeter,
    format_diagnostic_rate_label,
    format_primary_rate_label,
)
from demo.core.render_pacer import RenderPacer
from demo.core.runner import DemoPipelineRunner
from vision.camera_supervisor import CameraSource, CameraSupervisor
from vision.camera_switcher import CameraSourceSwitcher
from demo.data import ExperimentDatabase, ExperimentRepository, migrate_historical_records
from demo.data.bootstrap import open_persistence
from demo.core.experiment_manager import ExperimentManager
from demo.ui.camera_status import camera_button_text
from demo.panels import (
    MultimodalPanel,
    AcousticPanel,
    VisionPanel,
    HorizontalTestPanel,
    VerticalTestPanel,
    SynchronizationPanel,
    DiagnosticsPanel,
    ValidationPanel,
)
from demo.ui.theme import (
    CANVAS_WIDTH, CANVAS_HEIGHT, FOOTER_HEIGHT,
    FONT_BODY, AA, SPACE_SM, SPACE_MD, RADIUS_BUTTON,
    BG_CANVAS, BG_PANEL, TEXT_SECONDARY, ACCENT_GREEN, ACCENT_AMBER, ACCENT_RED
)
from demo.ui.widgets import draw_app_title, draw_button, draw_divider, draw_status_chip, rounded_rect_contains


MODE_LABELS = {
    1: "Live Fusion",
    2: "2D MUSIC",
    3: "YOLO Vision",
    4: "Azimuth Test",
    5: "Elevation Test",
    6: "Sync Monitor",
    7: "Array & FFT",
    8: "Benchmarks",
}
NAV_ITEMS = (
    ("Live Fusion", 1),
    ("Acoustics", 2),
    ("Vision", 3),
    ("Sync", 6),
    ("Tests", 8),
)
ACOUSTIC_MODE_ITEMS = (
    (2, "MUSIC"),
    (4, "Azimuth"),
    (5, "Elevation"),
    (7, "Array/FFT"),
)
ACOUSTIC_MODES = tuple(mode for mode, _ in ACOUSTIC_MODE_ITEMS)
# Modes whose main view draws the live camera image (Live Fusion, YOLO Vision).
CAMERA_IMAGE_MODES = (1, 3)
NAV_MARGIN = 16
NAV_GAP = 12
NAV_Y = 36
NAV_HEIGHT = 28
SUBNAV_Y = 68
SUBNAV_HEIGHT = 22
SUBNAV_GAP = 6
SUBNAV_RADIUS = 8
CONTENT_TOP = 68
CONTENT_TOP_WITH_SUBNAV = 96
PROFILE_BUTTON = (1010, 5, 160, 26)
CAMERA_BUTTON = (760, 5, 240, 26)
YOLO_BUTTON = (1182, 5, 142, 26)
FPS_CHIP = (1340, 6)
RECORDING_CHIP = (1445, 6)


def recording_chip(status: dict) -> Tuple[str, str]:
    """Header text and tone for the session recording state."""
    state = status.get("state")
    if state == "recording":
        return ("[REC] DROPS" if status.get("dropped_record_count") else "[REC]"), "error"
    if state == "finalizing":
        return "SAVING...", "neutral"
    if state == "failed":
        return "REC FAILED", "error"
    if state == "saved" and status.get("stop_reason") == "size_limit":
        return "REC LIMIT", "error"
    return "IDLE", "neutral"


def recording_result_text(label: str, status: dict) -> str:
    """One line describing a finished or abandoned recording."""
    name = os.path.basename(str(status.get("path") or ""))
    state = status.get("state")
    if state == "saved":
        text = f"{label} SAVED: {name} ({status['record_count']} records"
        if status["dropped_record_count"]:
            text += f", {status['dropped_record_count']} dropped"
        if status["conversion_error_count"]:
            text += f", {status['conversion_error_count']} unreadable"
        text += ")"
        if status.get("stop_reason") == "size_limit":
            text += "; stopped at the configured file-size limit"
        return text
    if state == "failed":
        return f"{label} FAILED ({status['error_type']}); any partial file is kept as {name}"
    return f"{label} NOT FINISHED; partial file kept for recovery: {name}.partial"


class ProfessorDemoApp:
    """Main Application Controller for the Multimodal Acoustic Camera Faculty Demo."""

    def __init__(
        self,
        stream_url: str = STREAM_URL,
        simulate: bool = False,
        output_dir: str = "scratch/demo_results",
        headless_frames: int = 0,
        audio_device: Optional[int | str] = None,
    ) -> None:
        self.stream_url = stream_url
        self.simulate = simulate
        self.output_dir = os.path.abspath(output_dir)
        self.headless_frames = headless_frames
        self.audio_device = audio_device
        os.makedirs(self.output_dir, exist_ok=True)

        self.current_mode = 1  # 1..8
        self.profile_mode = "PRODUCTION"  # "PRODUCTION" (default) or "DIAGNOSTIC"
        # Canvas layout geometry
        self.main_x_default = 10
        self.main_y_default = CONTENT_TOP
        self.main_h_default = CANVAS_HEIGHT - CONTENT_TOP - FOOTER_HEIGHT

        self.main_x = self.main_x_default
        self.main_y = self.main_y_default
        self.main_w = CANVAS_WIDTH - 20
        self.main_h = self.main_h_default

        # Five balanced conceptual destinations across the available header width.
        self.nav_button_w = (CANVAS_WIDTH - 2 * NAV_MARGIN - (len(NAV_ITEMS) - 1) * NAV_GAP) // len(NAV_ITEMS)
        self.nav_rects = tuple(
            (NAV_MARGIN + i * (self.nav_button_w + NAV_GAP), NAV_Y, self.nav_button_w, NAV_HEIGHT)
            for i in range(len(NAV_ITEMS))
        )
        self.subnav_button_w = (self.nav_button_w - (len(ACOUSTIC_MODE_ITEMS) - 1) * SUBNAV_GAP) // len(ACOUSTIC_MODE_ITEMS)

        # Initialize SQLite database, repository, and experiment manager.
        # A persistence failure is reported and the app continues without it
        # (C-31); nothing here silently opens a different database.
        print("[App] Initializing SQLite Experiment Database & Repository...")
        self.session_id = f"SES-{datetime.now().strftime('%Y-%m-%d-%H%M%S')}"
        self.persistence = open_persistence(
            session_id=self.session_id,
            mode="SIMULATION" if self.simulate else "HARDWARE",
            notes="Faculty presentation demo session",
            database_factory=ExperimentDatabase,
            repository_factory=ExperimentRepository,
            migrate=migrate_historical_records,
            manager_factory=lambda repo, session_id: ExperimentManager(repo, session_id=session_id),
        )
        self.db = self.persistence.database
        self.repo = self.persistence.repository
        self.experiment_manager = self.persistence.experiment_manager

        # Initialize pipeline runner
        print("[App] Initializing Demo Pipeline Runner...")
        self.runner = DemoPipelineRunner(
            stream_url=self.stream_url,
            simulate=self.simulate,
            log_dir=self.output_dir,
            audio_device=self.audio_device,
        )
        self.selected_camera_url = self.runner.stream_url

        # Camera lifecycle (C-03/C-04/C-18/C-19): every start, stop, retry and
        # switch runs on the supervisor's own thread. The pipeline's camera
        # feed only asks for the committed camera and reports read failures.
        self.camera_switcher = CameraSourceSwitcher()
        self.camera_supervisor: Optional[CameraSupervisor] = None
        if not self.simulate:
            self.camera_supervisor = CameraSupervisor(
                self.camera_switcher, notify=self.set_notification
            )
            initial_source = self._camera_source_for_url(self.runner.stream_url)
            if self.runner.camera is not None and self.runner.camera_connected:
                self.camera_supervisor.attach_initial(self.runner.camera, initial_source)
            else:
                # The runner could not open the configured camera at start-up;
                # retry it with the bounded policy instead of giving up.
                self.camera_supervisor.schedule_initial_retry(initial_source, "initial_open_failed")
            # The pipeline must not use the camera until the supervisor
            # commits it (first frame received).
            self.runner.camera = None
            self.runner.camera_connected = False
        self._gui_render_sequence = 0
        self.diagnostic_recorder = DiagnosticRecorder()
        # Acoustic, camera-feed, vision and composer threads (C-02). The GUI
        # only consumes the immutable snapshots the pipeline publishes.
        self.pipeline = PipelineController(
            self.runner,
            limits=PipelineLimits(
                sync_tolerance_ms=SYNC_TOLERANCE_MS,
                acoustic_max_age_ms=ACOUSTIC_RESULT_MAX_AGE_MS,
                vision_max_age_sec=VISION_RESULT_MAX_AGE_SEC,
                display_max_fps=DISPLAY_MAX_FPS,
                display_min_fps=DISPLAY_MIN_REFRESH_FPS,
                simulated_hop_sec=HOP_SIZE / float(SAMPLE_RATE),
            ),
            supervisor=self.camera_supervisor,
            simulate=self.simulate,
            recorder=self.diagnostic_recorder,
        )
        self._render_pacer = RenderPacer(DISPLAY_MAX_FPS, DISPLAY_MIN_REFRESH_FPS)
        self._last_key_code: Optional[int] = None
        self._last_key_seen = 0.0


        # Initialize the eight active mode panels
        self.panel_multimodal = MultimodalPanel(x=self.main_x, y=self.main_y, w=self.main_w, h=self.main_h)
        self.panel_acoustic = AcousticPanel(x=self.main_x, y=self.main_y, w=self.main_w, h=self.main_h)
        self.panel_vision = VisionPanel(x=self.main_x, y=self.main_y, w=self.main_w, h=self.main_h)
        self.panel_horizontal = HorizontalTestPanel(
            x=self.main_x,
            y=self.main_y,
            w=self.main_w,
            h=self.main_h,
            output_dir=self.output_dir,
            experiment_manager=self.experiment_manager,
        )
        self.panel_vertical = VerticalTestPanel(
            x=self.main_x,
            y=self.main_y,
            w=self.main_w,
            h=self.main_h,
            output_dir=self.output_dir,
            experiment_manager=self.experiment_manager,
        )
        self.panel_sync = SynchronizationPanel(x=self.main_x, y=self.main_y, w=self.main_w, h=self.main_h)
        self.panel_diagnostics = DiagnosticsPanel(x=self.main_x, y=self.main_y, w=self.main_w, h=self.main_h)
        self.panel_validation = ValidationPanel(
            x=self.main_x,
            y=self.main_y,
            w=self.main_w,
            h=self.main_h,
            repository=self.repo,
            persistence_error=self.persistence.describe_error() if self.repo is None else None,
        )
        # Performance indicators, updated on the GUI thread only.
        #   gui_loop_rate_hz                GUI redraws (incl. imshow/waitKey; paced, C-28)
        #   presented_snapshot_rate_hz      iterations presenting a NEW pipeline snapshot
        #   presented_camera_frame_rate_hz  iterations presenting a DIFFERENT camera frame
        #   camera_frame_rate_hz            camera decoded-frame counter (reader/producer side)
        #   runner_step_rate_hz             acoustic iteration counter (incl. read timeouts)
        #   music_update_rate_hz            MUSIC localization attempts (incl. noise-gated)
        # Header chip: VIEW (presented camera frames) in camera modes, SHOWN
        # (presented snapshots) elsewhere; see demo.core.rate_meter.
        self._gui_loop_rate = EventRateMeter()
        self._presented_snapshot_rate = EventRateMeter()
        self._presented_camera_frame_rate = EventRateMeter()
        self._last_presented_camera_frame: Optional[Tuple[Any, Any, int]] = None
        self._camera_frame_rate = CounterRateMeter()
        self._runner_step_rate = CounterRateMeter()
        self._music_update_rate = CounterRateMeter()
        self._camera_rate_key: Optional[Tuple[Any, Any]] = None
        self._last_presented_snapshot = -1
        self._last_loop_start: Optional[float] = None
        self.display_rates: dict = {}
        self.fps = 0.0  # presented_snapshot_rate_hz, 0.0 when unavailable

        # Dynamic display scaling & letterboxing tracking (for aspect-ratio preservation)
        self.display_scale = 1.0
        self.display_pad_x = 0
        self.display_pad_y = 0

    def _update_rate_meters(
        self,
        telemetry: dict,
        snapshot_timestamp: float,
        now: float,
    ) -> dict:
        """Update counter-based rate meters from one snapshot and return all rates."""
        camera_frame_id = int(telemetry.get("camera_frame_id", 0) or 0)
        camera_timestamp = telemetry.get("camera_timestamp")
        if telemetry.get("camera_connected") and camera_frame_id > 0 and camera_timestamp:
            key = (telemetry.get("camera_source_id"), telemetry.get("camera_generation_id"))
            if key != self._camera_rate_key:
                self._camera_frame_rate.reset()
                self._camera_rate_key = key
            self._camera_frame_rate.observe(camera_frame_id, float(camera_timestamp))

        runner_iteration_id = telemetry.get("runner_iteration_id")
        if runner_iteration_id is not None and snapshot_timestamp:
            self._runner_step_rate.observe(int(runner_iteration_id), float(snapshot_timestamp))

        sequence_id = telemetry.get("localization_sequence_id")
        result_timestamp = telemetry.get("result_timestamp")
        if sequence_id is not None and result_timestamp is not None:
            self._music_update_rate.observe(int(sequence_id), float(result_timestamp))

        rates = {
            "gui_loop_rate_hz": self._gui_loop_rate.rate(now),
            "presented_snapshot_rate_hz": self._presented_snapshot_rate.rate(now),
            "presented_camera_frame_rate_hz": self._presented_camera_frame_rate.rate(now),
            "camera_frame_rate_hz": self._camera_frame_rate.rate(now),
            "runner_step_rate_hz": self._runner_step_rate.rate(now),
            "music_update_rate_hz": self._music_update_rate.rate(now),
        }
        self.display_rates = rates
        presented = rates["presented_snapshot_rate_hz"]
        self.fps = float(presented) if presented is not None else 0.0
        return rates

    def set_notification(self, text: str) -> None:
        """Log an application notification without adding a persistent UI ticker."""
        print(f"[App Notification] {redact_text(text)}")

    @staticmethod
    def _camera_source_id(source_url: str) -> str:
        if source_url == MOBILE_CAMERA_URL:
            return "mobile"
        if source_url == STREAM_URL:
            return "esp32"
        return "custom"

    @classmethod
    def _camera_source_for_url(cls, source_url: str) -> CameraSource:
        source_id = cls._camera_source_id(source_url)
        name = {
            "mobile": "Mobile IP Webcam",
            "esp32": "ESP32-CAM",
        }.get(source_id, "Network Camera")
        return CameraSource(source_id=source_id, name=name, url=source_url)

    def toggle_camera_source(self) -> bool:
        """[V]: request a switch to the other configured camera (non-blocking)."""
        if self.simulate or self.camera_supervisor is None:
            self.set_notification("Camera source selection is unavailable in simulation mode.")
            return False
        target_url = STREAM_URL if self.selected_camera_url == MOBILE_CAMERA_URL else MOBILE_CAMERA_URL
        source = self._camera_source_for_url(target_url)
        if not self.camera_supervisor.request_switch(source):
            return False
        self.selected_camera_url = source.url
        self.pipeline.publish_camera_unavailable()
        self.set_notification(f"Connecting to {source.name} camera...")
        return True

    def retry_camera_source(self) -> bool:
        """[T]: retry the currently selected camera now, resetting its retry count."""
        if self.simulate or self.camera_supervisor is None:
            self.set_notification("Camera retry is unavailable in simulation mode.")
            return False
        source = self.camera_supervisor.selected_source
        if source is None or not self.camera_supervisor.request_retry():
            self.set_notification("No camera source is selected to retry.")
            return False
        self.pipeline.publish_camera_unavailable()
        self.set_notification(f"Retrying {source.name} camera...")
        return True

    def request_audio_recovery(self) -> bool:
        """[A]: retry a failed audio stream; a healthy stream is never restarted."""
        if self.runner.request_audio_recovery():
            self.set_notification("Audio stream restart requested.")
            return True
        self.set_notification("Audio stream is healthy or unavailable; no restart requested.")
        return False

    def _camera_lifecycle_telemetry(self) -> dict:
        return dict(self.pipeline.lifecycle())

    def _apply_profile_layout(self) -> None:
        """Update layout geometry and resize panels according to active profile."""
        if self.profile_mode == "DIAGNOSTIC":
            self.main_x = 10
            self.main_y = 38
            self.main_w = CANVAS_WIDTH - 20  # 1580 px
            self.main_h = CANVAS_HEIGHT - 38 - 10  # 852 px
        else:
            self.main_x = self.main_x_default
            self.main_y = CONTENT_TOP_WITH_SUBNAV if self.current_mode in ACOUSTIC_MODES else CONTENT_TOP
            self.main_w = CANVAS_WIDTH - 20
            self.main_h = CANVAS_HEIGHT - self.main_y - FOOTER_HEIGHT

        for panel in (
            self.panel_multimodal,
            self.panel_acoustic,
            self.panel_vision,
            self.panel_horizontal,
            self.panel_vertical,
            self.panel_sync,
            self.panel_diagnostics,
            self.panel_validation,
        ):
            if hasattr(panel, "set_layout"):
                if panel is self.panel_multimodal or panel is self.panel_vision:
                    panel.set_layout(
                        self.main_x,
                        self.main_y,
                        self.main_w,
                        self.main_h,
                        preserve_aspect=True,
                    )
                else:
                    panel.set_layout(self.main_x, self.main_y, self.main_w, self.main_h)

    def _select_mode(self, mode: int) -> bool:
        """Select one of the eight active modes and synchronize its layout."""
        if mode not in MODE_LABELS or mode == self.current_mode:
            return False

        self.current_mode = mode
        self.runner.set_diagnostics_enabled(self.profile_mode == "DIAGNOSTIC" or mode == 7)
        self._apply_profile_layout()
        self.set_notification(f"Switched to Mode {mode}: {MODE_LABELS[mode]}")
        return True

    def _navigation_group_index(self) -> int:
        """Return the conceptual navigation destination for the active mode."""
        if self.current_mode == 1:
            return 0
        if self.current_mode in ACOUSTIC_MODES:
            return 1
        if self.current_mode == 3:
            return 2
        if self.current_mode == 6:
            return 3
        return 4

    def toggle_profile_mode(self) -> str:
        """Toggle between PRODUCTION and DIAGNOSTIC execution profiles."""
        if self.profile_mode == "PRODUCTION":
            self.profile_mode = "DIAGNOSTIC"
            self.runner.set_diagnostics_enabled(True)
        else:
            self.profile_mode = "PRODUCTION"
            # In production, diagnostics run only if currently in Mode 7
            self.runner.set_diagnostics_enabled(self.current_mode == 7)
        self._apply_profile_layout()
        self.set_notification(f"Profile switched to [{self.profile_mode} MODE]")
        return self.profile_mode

    def _request_redraw(self) -> None:
        """User input: compose and redraw at the next permitted time."""
        self._render_pacer.request()
        self.pipeline.request_refresh()

    def on_mouse(self, event: int, x: int, y: int, flags: int, param: Any) -> None:
        """Handle mouse clicks on navigation tabs and interactive panels."""
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        self._request_redraw()

        # Map mouse coordinates from window client space back to native 1600x900 canvas space
        if self.display_scale != 1.0 or self.display_pad_x != 0 or self.display_pad_y != 0:
            if self.display_scale > 0:
                x = int(round((x - self.display_pad_x) / self.display_scale))
                y = int(round((y - self.display_pad_y) / self.display_scale))
            if x < 0 or x >= CANVAS_WIDTH or y < 0 or y >= CANVAS_HEIGHT:
                return  # Clicked inside letterbox padding

        # Header profile toggle uses the same geometry as its rendered rounded control.
        px, py, pw, ph = PROFILE_BUTTON
        if rounded_rect_contains(x, y, px, py, pw, ph, RADIUS_BUTTON):
            self.toggle_profile_mode()
            return

        cx, cy, cw, ch = CAMERA_BUTTON
        if rounded_rect_contains(x, y, cx, cy, cw, ch, RADIUS_BUTTON):
            self.toggle_camera_source()
            return

        # Header YOLO toggle is available in DIAGNOSTIC mode only.
        yx, yy, yw, yh = YOLO_BUTTON
        if self.profile_mode == "DIAGNOSTIC" and rounded_rect_contains(x, y, yx, yy, yw, yh, RADIUS_BUTTON):
            new_state = self.runner.toggle_yolo()
            status_str = "ENABLED" if new_state else "DISABLED (Inference Skipped)"
            self.set_notification(f"YOLO Mode switched: {status_str}")
            return

        if self.profile_mode == "PRODUCTION":
            for rect, (_, default_mode) in zip(self.nav_rects, NAV_ITEMS):
                nx, ny, nw, nh = rect
                if rounded_rect_contains(x, y, nx, ny, nw, nh, RADIUS_BUTTON):
                    self._select_mode(default_mode)
                    return

            if self.current_mode in ACOUSTIC_MODES:
                acoustic_x = self.nav_rects[1][0]
                total_subnav_w = len(ACOUSTIC_MODE_ITEMS) * self.subnav_button_w + (len(ACOUSTIC_MODE_ITEMS) - 1) * SUBNAV_GAP
                subnav_x = acoustic_x + (self.nav_button_w - total_subnav_w) // 2
                if SUBNAV_Y <= y <= SUBNAV_Y + SUBNAV_HEIGHT:
                    for i, (mode, _) in enumerate(ACOUSTIC_MODE_ITEMS):
                        sx = subnav_x + i * (self.subnav_button_w + SUBNAV_GAP)
                        if rounded_rect_contains(x, y, sx, SUBNAV_Y, self.subnav_button_w, SUBNAV_HEIGHT, SUBNAV_RADIUS):
                            self._select_mode(mode)
                            return

        # Handle Mode 1: Multimodal ground truth click & YOLO toggle
        if self.current_mode == 1:
            if self.profile_mode == "PRODUCTION" and self.panel_multimodal.handle_yolo_click(x, y):
                new_state = self.runner.toggle_yolo()
                status_str = "ENABLED" if new_state else "DISABLED (Inference Skipped)"
                self.set_notification(f"YOLO Mode switched: {status_str}")
                return

            cam_coords = self.panel_multimodal.handle_click(x, y)
            if cam_coords is not None:
                cx, cy = cam_coords
                self.runner.set_ground_truth(cx, cy)
                self.set_notification(f"Ground Truth Target set at camera coordinate ({cx}, {cy}) px.")
                return

        # Handle Mode 4: Horizontal guided test
        if self.current_mode == 4:
            clicked = self.panel_horizontal.handle_click(x, y, gt_click=self.runner.gt_click)
            if clicked:
                pos = self.panel_horizontal.selected_pos
                running = self.panel_horizontal.test_running
                status_txt = "RUNNING" if running else "READY"
                self.set_notification(f"Horizontal Test: Position [{pos}] ({status_txt})")
                return

        # Handle Mode 5: Vertical guided test
        if self.current_mode == 5:
            clicked = self.panel_vertical.handle_click(x, y, gt_click=self.runner.gt_click)
            if clicked:
                pos = self.panel_vertical.selected_pos
                running = self.panel_vertical.test_running
                status_txt = "RUNNING" if running else "READY"
                self.set_notification(f"Vertical Test: Position [{pos}] ({status_txt})")
                return

    def _render_header(self, canvas: np.ndarray, telemetry: dict) -> None:
        """Render the toolbar, conceptual destinations, and contextual mode navigation."""
        header_h = self.main_y if self.profile_mode == "PRODUCTION" else 34
        cv2.rectangle(canvas, (0, 0), (CANVAS_WIDTH, header_h), BG_CANVAS, -1)
        title_w, _ = draw_app_title(
            canvas,
            "REAL-TIME MULTIMODAL ACOUSTIC CAMERA",
            18,
            26,
        )

        diag_active = (self.profile_mode == "DIAGNOSTIC")
        camera_url = self.selected_camera_url
        camera_label = "MOBILE" if camera_url == MOBILE_CAMERA_URL else "ESP32-CAM"
        if camera_url not in (STREAM_URL, MOBILE_CAMERA_URL):
            camera_label = "CUSTOM"
        cx, cy, cw, ch = CAMERA_BUTTON
        # Text and colour come from the camera supervisor's actual state.
        lifecycle = self._camera_lifecycle_telemetry()
        camera_text, camera_tone = camera_button_text(lifecycle, camera_label, simulate=self.simulate)
        camera_online = camera_tone == "online"
        draw_button(
            canvas,
            camera_text,
            cx,
            cy,
            cw,
            ch,
            active=(camera_online and camera_label == "MOBILE"),
            border_color=(
                ACCENT_RED if camera_tone == "error"
                else ACCENT_AMBER if camera_tone == "busy" or camera_label == "MOBILE"
                else ACCENT_GREEN
            ),
            scale=0.42 if camera_tone == "online" else 0.34,
        )
        px, py, pw, ph = PROFILE_BUTTON
        draw_button(
            canvas,
            "[P] DIAGNOSTIC" if diag_active else "[P] PRODUCTION",
            px,
            py,
            pw,
            ph,
            active=diag_active,
            border_color=ACCENT_AMBER if diag_active else ACCENT_GREEN,
            scale=0.42,
        )

        if self.profile_mode == "DIAGNOSTIC":
            yolo_on = telemetry.get("yolo_enabled", True)
            yx, yy, yw, yh = YOLO_BUTTON
            draw_button(
                canvas,
                "[Y] YOLO ON" if yolo_on else "[Y] YOLO OFF",
                yx,
                yy,
                yw,
                yh,
                active=yolo_on,
                border_color=ACCENT_GREEN if yolo_on else ACCENT_RED,
                scale=0.42,
            )

        # Rate chip: presentation rates only (never a producer rate).
        #   VIEW  = distinct camera frames presented/s (modes showing the camera)
        #   SHOWN = new pipeline snapshots presented/s (all other modes)
        # "--" when unavailable.
        rates = self.display_rates
        fps_x, fps_y = FPS_CHIP
        draw_status_chip(
            canvas, fps_x, fps_y,
            format_primary_rate_label(rates, self.current_mode in CAMERA_IMAGE_MODES),
        )
        if diag_active:
            # LOOP / RUNNER / DECODE / MUSIC: GUI redraws, acoustic
            # iterations, camera reader decode and MUSIC attempt rates.
            rate_text = format_diagnostic_rate_label(rates)
            (rate_w, _), _ = cv2.getTextSize(rate_text, FONT_BODY, 0.40, 1)
            rate_chip_w = rate_w + 2 * SPACE_SM
            rate_x = CAMERA_BUTTON[0] - 10 - rate_chip_w
            if rate_x > 18 + title_w + 10:
                draw_status_chip(canvas, rate_x, fps_y, rate_text)
        rec_status, rec_tone = recording_chip(self.runner.logger.session_status())
        rec_x, rec_y = RECORDING_CHIP
        draw_status_chip(canvas, rec_x, rec_y, rec_status, tone=rec_tone)

        if self.profile_mode == "PRODUCTION":
            active_group = self._navigation_group_index()
            for i, (label, _) in enumerate(NAV_ITEMS):
                nx, ny, nw, nh = self.nav_rects[i]
                draw_button(canvas, label, nx, ny, nw, nh, active=(i == active_group), scale=0.48)

            if self.current_mode in ACOUSTIC_MODES:
                acoustic_x = self.nav_rects[1][0]
                total_subnav_w = len(ACOUSTIC_MODE_ITEMS) * self.subnav_button_w + (len(ACOUSTIC_MODE_ITEMS) - 1) * SUBNAV_GAP
                subnav_x = acoustic_x + (self.nav_button_w - total_subnav_w) // 2
                for i, (mode, label) in enumerate(ACOUSTIC_MODE_ITEMS):
                    sx = subnav_x + i * (self.subnav_button_w + SUBNAV_GAP)
                    draw_button(
                        canvas,
                        label,
                        sx,
                        SUBNAV_Y,
                        self.subnav_button_w,
                        SUBNAV_HEIGHT,
                        active=(self.current_mode == mode),
                        radius=SUBNAV_RADIUS,
                        scale=0.38,
                    )

        draw_divider(canvas, 0, header_h - 1, CANVAS_WIDTH - 1, header_h - 1)

    def _render_footer(self, canvas: np.ndarray) -> None:
        """Render keyboard shortcuts in the footer."""
        fy = CANVAS_HEIGHT - FOOTER_HEIGHT
        cv2.rectangle(canvas, (0, fy), (CANVAS_WIDTH, CANVAS_HEIGHT), BG_PANEL, -1)
        draw_divider(canvas, 0, fy, CANVAS_WIDTH - 1, fy)

        # Hotkeys guide (left)
        guide = "[1-8] Modes   [P] Profile   [V] Camera   [T] Retry Cam   [A] Retry Audio   [Y] YOLO   [S] Snapshot   [E] Export   [R] Record   [D] Trace   [C] Clear Target   [Q] Quit"
        cv2.putText(canvas, guide, (SPACE_MD, fy + 27), FONT_BODY, 0.40, TEXT_SECONDARY, 1, AA)

    def mode_telemetry(self, snapshot: PipelineSnapshot) -> dict:
        """
        Writable copy of the telemetry the active mode must show.

        Camera-image modes use the view telemetry, which describes exactly the
        frame and acoustic result drawn in the snapshot's image.
        """
        return dict(
            snapshot.view_telemetry if self.current_mode in CAMERA_IMAGE_MODES
            else snapshot.telemetry
        )

    def compose_frame(self, snapshot: PipelineSnapshot, telemetry: Optional[dict] = None) -> np.ndarray:
        """Compose the complete 1600x900 GUI canvas from one snapshot."""
        canvas = np.full((CANVAS_HEIGHT, CANVAS_WIDTH, 3), BG_CANVAS, dtype=np.uint8)
        if telemetry is None:
            telemetry = self.mode_telemetry(snapshot)

        # Ensure profile_mode is populated in telemetry for panel-level status
        telemetry["profile_mode"] = self.profile_mode

        # 1. Render top header
        self._render_header(canvas, telemetry)

        # 2. Render active mode panel
        if self.current_mode == 1:
            self.panel_multimodal.render(canvas, snapshot.overlay, telemetry)
        elif self.current_mode == 2:
            self.panel_acoustic.render(canvas, snapshot.heatmap, telemetry)
        elif self.current_mode == 3:
            self.panel_vision.render(canvas, snapshot.frame, telemetry)
        elif self.current_mode == 4:
            self.panel_horizontal.render(canvas, telemetry)
        elif self.current_mode == 5:
            self.panel_vertical.render(canvas, telemetry)
        elif self.current_mode == 6:
            self.panel_sync.render(canvas, telemetry)
        elif self.current_mode == 7:
            self.panel_diagnostics.render(canvas, telemetry)
        elif self.current_mode == 8:
            self.panel_validation.render(canvas, telemetry)
        if self.profile_mode == "PRODUCTION":
            self._render_footer(canvas)

        return canvas

    def _update_trials(self, snapshot: PipelineSnapshot) -> None:
        """Feed one new snapshot to the guided azimuth and elevation tests."""
        telemetry = dict(snapshot.telemetry)
        for panel in (self.panel_horizontal, self.panel_vertical):
            result = panel.update_frame(
                telemetry,
                raw_image=snapshot.frame,
                overlaid_image=snapshot.overlay,
                heatmap=snapshot.heatmap,
            )
            if result:
                error_px = result.get("pixel_error")
                error_text = "no ground truth" if error_px is None else f"Err {error_px:.1f}px"
                self.set_notification(
                    f"Trial {result.get('run_id')} collected: {result.get('outcome_status')} "
                    f"({error_text}); saving..."
                )

    def _report_background_results(self) -> None:
        """Announce recordings and trial saves that finished in the background."""
        logger = self.runner.logger
        if logger.poll_session_drop():
            self.set_notification("Session recording is DROPPING records: the writer cannot keep up.")
        status = logger.poll_session_result()
        if status is not None:
            self.set_notification(recording_result_text("Session recording", status))
        status = self.diagnostic_recorder.poll_result()
        if status is not None:
            self.set_notification(recording_result_text("Diagnostic trace", status))
        if self.experiment_manager is not None:
            for receipt in self.experiment_manager.poll_save_results():
                self.set_notification(f"Trial {receipt.run_id}: {receipt.describe()}")

    def _close_recordings(self) -> List[str]:
        """Finalize recordings at exit within a time limit; return what failed."""
        failures: List[str] = []
        try:
            status = self.runner.logger.close_session(timeout=5.0)
            if status is not None:
                text = recording_result_text("Session recording", status)
                print(f"[App] {text}")
                if status["state"] != "saved":
                    failures.append(text)
        except Exception as e:
            failures.append(f"session recording shutdown failed ({type(e).__name__})")
        # Independent of the session recording.
        try:
            self.diagnostic_recorder.stop(timeout=5.0)
        except Exception as e:
            failures.append(f"diagnostic trace: {e}")
        return failures

    def _handle_key(self, key: int, canvas: np.ndarray, snapshot: PipelineSnapshot) -> bool:
        """
        Handle one polled key; return True to quit.

        ``canvas`` and ``snapshot`` are the image on screen and its source.
        """
        key_now = time.monotonic()
        if key == 0xFF:
            if self._last_key_code is not None and key_now - self._last_key_seen >= 0.18:
                self._last_key_code = None
        elif key != self._last_key_code:
            self._last_key_code = key
            self._last_key_seen = key_now
        else:
            self._last_key_seen = key_now
            key = 0xFF  # Ignore OS key-repeat until the key is released.

        if key == 0xFF:
            return False
        self._request_redraw()

        if key in [ord('q'), ord('Q'), 27]:  # 27 = ESC
            print("[App] Quit key pressed. Exiting...")
            return True
        elif key in [ord('p'), ord('P')]:
            self.toggle_profile_mode()
        elif key in [ord('v'), ord('V')]:
            self.toggle_camera_source()
        elif key in [ord('t'), ord('T')]:
            self.retry_camera_source()
        elif key in [ord('a'), ord('A')]:
            self.request_audio_recovery()
        elif key in [ord('1'), ord('2'), ord('3'), ord('4'), ord('5'), ord('6'), ord('7'), ord('8')]:
            self._select_mode(key - ord('0'))
        elif key in [ord('s'), ord('S')]:
            try:
                saved_path = self.runner.save_snapshot(
                    canvas.copy(), telemetry=self.mode_telemetry(snapshot)
                )
                image_error = self.runner.logger.last_snapshot_image_error
                self.set_notification(
                    f"Snapshot saved: {os.path.basename(saved_path)}" if image_error is None
                    else f"Snapshot telemetry saved, but the IMAGE FAILED ({image_error})"
                )
            except Exception as e:
                print(f"[App] Snapshot error: {redact_text(e)}")
                self.set_notification(f"Snapshot error: {e}")
        elif key in [ord('e'), ord('E')]:
            if self.repo is None:
                self.set_notification(
                    "Export unavailable: experiment database could not be opened "
                    f"({self.persistence.describe_error()})."
                )
                return False
            try:
                csv_path = self.repo.export_csv()
                json_path = self.repo.export_json()
                self.set_notification(f"DB Exported to CSV ({os.path.basename(csv_path)}) & JSON")
            except Exception as e:
                print(f"[App] Export error: {redact_text(e)}")
                self.set_notification(f"Export error: {e}")
        elif key in [ord('r'), ord('R')] and self.profile_mode == "PRODUCTION":
            try:
                is_rec, rec_file = self.runner.toggle_session_recording()
                if is_rec:
                    self.set_notification(f"Session recording STARTED: {os.path.basename(rec_file or '')}")
                else:
                    self.set_notification("Session recording stopped; finalizing the file...")
            except Exception as e:
                print(f"[App] Recording error: {redact_text(e)}")
                self.set_notification(f"Recording error: {e}")
        elif key in [ord('d'), ord('D')]:
            try:
                if self.diagnostic_recorder.recording:
                    self.diagnostic_recorder.request_stop()
                    self.set_notification("Diagnostic trace stopped; finalizing the file...")
                else:
                    trace_path = self.diagnostic_recorder.start()
                    self.set_notification(f"Diagnostic trace started: {os.path.basename(trace_path)}")
            except Exception as e:
                print(f"[App] Diagnostic trace error: {type(e).__name__}")
                self.set_notification(f"Diagnostic trace error: {type(e).__name__}")
        elif key in [ord('c'), ord('C')]:
            self.runner.clear_ground_truth()
            self.set_notification("Cleared Ground Truth Target.")
        elif key in [ord('y'), ord('Y')]:
            new_state = self.runner.toggle_yolo()
            status_str = "ENABLED" if new_state else "DISABLED (Inference Skipped)"
            self.set_notification(f"YOLO Mode switched: {status_str}")

    def run(self) -> None:
        """Main application display loop."""
        window_name = "Real-Time Multimodal Acoustic Camera"

        if not self.headless_frames:
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(window_name, CANVAS_WIDTH, CANVAS_HEIGHT)
            cv2.setMouseCallback(window_name, self.on_mouse)

            # Center window on screen if display dimensions allow
            if sys.platform == "win32":
                try:
                    import ctypes
                    from ctypes import wintypes
                    user32 = ctypes.windll.user32
                    rect_w = wintypes.RECT()
                    user32.SystemParametersInfoW(0x0030, 0, ctypes.byref(rect_w), 0)  # SPI_GETWORKAREA
                    work_w = rect_w.right - rect_w.left
                    work_h = rect_w.bottom - rect_w.top
                    pos_x = max(0, (work_w - CANVAS_WIDTH) // 2)
                    pos_y = max(0, (work_h - CANVAS_HEIGHT) // 2)
                    cv2.moveWindow(window_name, pos_x, pos_y)
                except Exception:
                    pass

        frame_count = 0
        print("\n========================================================")
        print("  REAL-TIME MULTIMODAL ACOUSTIC CAMERA: PROFESSOR DEMO")
        print("========================================================")
        print("Controls:")
        print("  [1-8]       : Switch between presentation modes 1 to 8")
        print("  [P]         : Switch between PRODUCTION and DIAGNOSTIC display")
        print("  [V]         : Switch between ESP32-CAM and mobile camera sources")
        print("  [T]         : Retry the camera connection")
        print("  [A]         : Retry a lost audio stream")
        print("  [Y]         : Enable/disable YOLO")
        print("  Audio/MUSIC, camera, YOLO and display run on independent threads")
        print("  [S]         : Capture high-resolution snapshot & JSON telemetry")
        print("  [E]         : Export experiment database to CSV & JSON")
        print("  [R]         : Start/stop session recording (PRODUCTION display only)")
        print("  [D]         : Start/stop runtime diagnostic trace in scratch/diagnostics/")
        print("  [C]         : Clear ground-truth target point")
        print("  [Q] / [ESC] : Clean shutdown and exit")
        print("========================================================\n")

        last_processed_snapshot = -1

        try:
            self.pipeline.start()
            while True:
                t0 = time.perf_counter()

                # One immutable snapshot: images, results and identities were
                # published together and are only used together.
                snapshot = self.pipeline.latest_snapshot()
                snapshot_id = snapshot.snapshot_id

                # Consume each snapshot once for active test capture,
                # independently of the display pacing.
                if snapshot_id != last_processed_snapshot:
                    last_processed_snapshot = snapshot_id
                    self._update_trials(snapshot)
                self._report_background_results()

                if not self._render_pacer.due(t0, snapshot_id):
                    if self.headless_frames:
                        time.sleep(0.005)
                    elif self._handle_key(
                        cv2.waitKey(self._render_pacer.wait_ms(t0)) & 0xFF, canvas, rendered
                    ):
                        break
                    continue
                self._render_pacer.rendered(t0, snapshot_id)
                telemetry = snapshot.telemetry
                snapshot_timestamp = snapshot.timestamp
                hmap = snapshot.heatmap

                # Rate indicators: the loop interval spans the whole previous
                # iteration, including imshow and waitKey.
                gui_loop_interval_ms = (
                    (t0 - self._last_loop_start) * 1000.0
                    if self._last_loop_start is not None else None
                )
                self._last_loop_start = t0
                self._gui_loop_rate.tick(t0)
                new_snapshot_presented = snapshot_id != self._last_presented_snapshot
                if new_snapshot_presented:
                    self._last_presented_snapshot = snapshot_id
                    self._presented_snapshot_rate.tick(t0)
                # A presented snapshot only shows a new camera image when its
                # displayed frame identity differs from the previous presentation.
                presented_camera_frame = (
                    telemetry.get("view_camera_source_id"),
                    telemetry.get("view_camera_generation_id"),
                    int(telemetry.get("view_camera_frame_id") or 0),
                )
                if (
                    telemetry.get("camera_connected")
                    and presented_camera_frame[2] > 0
                    and presented_camera_frame != self._last_presented_camera_frame
                ):
                    self._last_presented_camera_frame = presented_camera_frame
                    self._presented_camera_frame_rate.tick(t0)
                rates = self._update_rate_meters(telemetry, snapshot_timestamp, t0)

                # 3. Compose full GUI frame
                telemetry = self.mode_telemetry(snapshot)
                canvas = self.compose_frame(snapshot, telemetry)
                rendered = snapshot
                self._gui_render_sequence += 1
                render_diagnostics = {}
                if self.current_mode == 1:
                    render_diagnostics = self.panel_multimodal.last_render_diagnostics
                elif self.current_mode == 2:
                    render_diagnostics = self.panel_acoustic.last_render_diagnostics
                elif self.current_mode == 6:
                    render_diagnostics = self.panel_sync.last_render_diagnostics
                result_timestamp = telemetry.get("result_timestamp")
                result_age_ms = (
                    max(0.0, (time.perf_counter() - float(result_timestamp)) * 1000.0)
                    if result_timestamp is not None else None
                )
                heatmap_available = bool(hmap is not None and getattr(hmap, "size", 0) > 0)
                direction_displayed = bool(render_diagnostics.get("direction_displayed", False))
                self.diagnostic_recorder.record_event("gui_render", {
                    "gui_render_sequence": self._gui_render_sequence,
                    "snapshot_publication_id": snapshot_id,
                    "snapshot_timestamp": snapshot_timestamp,
                    "runner_iteration_id": telemetry.get("runner_iteration_id"),
                    "displayed_result_sequence_id": render_diagnostics.get(
                        "localization_sequence_id", telemetry.get("localization_sequence_id")
                    ),
                    "result_age_ms": result_age_ms,
                    "active_mode": self.current_mode,
                    "heatmap_input_available": heatmap_available,
                    "heatmap_rendered": bool(render_diagnostics.get("heatmap_rendered", False)),
                    "direction_displayed": direction_displayed,
                    "azimuth_displayed": bool(render_diagnostics.get("azimuth_displayed", False)),
                    "elevation_displayed": bool(render_diagnostics.get("elevation_displayed", False)),
                    "peak_level_displayed": bool(render_diagnostics.get("peak_level_displayed", False)),
                    "sync_displayed": bool(render_diagnostics.get("sync_displayed", False)),
                    "sync_zero_placeholder_drawn": bool(
                        render_diagnostics.get("sync_zero_placeholder_drawn", False)
                    ),
                    "view_camera_frame_id": telemetry.get("view_camera_frame_id"),
                    "render_duration_ms": (time.perf_counter() - t0) * 1000.0,
                    "gui_loop_interval_ms": gui_loop_interval_ms,
                    "new_snapshot_presented": new_snapshot_presented,
                    **rates,
                })

                frame_count += 1
                if self.headless_frames and frame_count >= self.headless_frames:
                    print(f"[App Headless] Completed {frame_count} frames successfully.")
                    break

                # 8. Display canvas and handle keyboard input
                if not self.headless_frames:
                    rect = cv2.getWindowImageRect(window_name)
                    win_w, win_h = rect[2], rect[3]

                    if win_w > 0 and win_h > 0 and (win_w != CANVAS_WIDTH or win_h != CANVAS_HEIGHT):
                        # Window size differs from native 1600x900: preserve strict 16:9 aspect ratio
                        scale = min(win_w / CANVAS_WIDTH, win_h / CANVAS_HEIGHT)
                        target_w = int(round(CANVAS_WIDTH * scale))
                        target_h = int(round(CANVAS_HEIGHT * scale))
                        self.display_scale = scale
                        self.display_pad_x = (win_w - target_w) // 2
                        self.display_pad_y = (win_h - target_h) // 2

                        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
                        scaled = cv2.resize(canvas, (target_w, target_h), interpolation=interp)
                        display_frame = np.full((win_h, win_w, 3), BG_CANVAS, dtype=np.uint8)
                        display_frame[
                            self.display_pad_y : self.display_pad_y + target_h,
                            self.display_pad_x : self.display_pad_x + target_w,
                        ] = scaled
                        cv2.imshow(window_name, display_frame)
                    else:
                        self.display_scale = 1.0
                        self.display_pad_x = 0
                        self.display_pad_y = 0
                        cv2.imshow(window_name, canvas)

                    if self._handle_key(cv2.waitKey(1) & 0xFF, canvas, rendered):
                        break

        except KeyboardInterrupt:
            print("\n[App] Interrupted by user.")
        finally:
            print("[App] Shutting down background workers and releasing devices...")
            # Stops all loops and cancels camera work without blocking, then
            # waits (bounded) for audio, display, cameras and finally YOLO.
            self.pipeline.request_stop()
            self.pipeline.publish_camera_unavailable()
            failures = list(self.pipeline.shutdown())
            failures.extend(self._close_recordings())
            if self.experiment_manager is not None:
                try:
                    failures.extend(self.experiment_manager.shutdown(timeout=5.0))
                except Exception as e:
                    failures.append(f"experiment manager shutdown failed ({type(e).__name__})")
            if self.repo is not None:
                try:
                    self.repo.end_session(self.session_id)
                except Exception as e:
                    failures.append(f"session row not closed ({type(e).__name__})")
            if not self.headless_frames:
                cv2.destroyAllWindows()
            for failure in failures:
                print(f"[App] Shutdown incomplete: {failure}")
            print(
                "[App] Shutdown complete." if not failures
                else f"[App] Exiting with {len(failures)} unfinished item(s)."
            )


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Faculty Presentation Application for Real-Time Multimodal Acoustic Camera"
    )
    parser.add_argument(
        "--simulate",
        action="store_true",
        help="Run in offline simulation/replay mode without requiring live ESP32-CAM or UMA-16 hardware",
    )
    parser.add_argument(
        "--stream-url",
        type=str,
        default=STREAM_URL,
        help=f"ESP32-CAM MJPEG stream URL (default: {redact_url(STREAM_URL)})",
    )
    parser.add_argument(
        "--audio-device",
        type=str,
        default=None,
        help="Device index or name substring for miniDSP UMA-16 (default: auto-detect)",
    )
    parser.add_argument(
        "--probe-hardware",
        action="store_true",
        help="Probe audio and camera hardware, print diagnostic report to console, and exit",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="scratch/demo_results",
        help="Directory to save snapshots and session JSON telemetry (default: scratch/demo_results)",
    )
    parser.add_argument(
        "--headless-frames",
        type=int,
        default=0,
        help="Run for N frames without opening an OpenCV GUI window (useful for automated testing)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()

    if args.probe_hardware:
        from hardware.devices import probe_all_hardware
        print("\nProbing hardware components (ESP32-CAM & miniDSP UMA-16)...")
        report = probe_all_hardware(
            audio_preference=args.audio_device,
            camera_url=args.stream_url,
        )
        print()
        print(report.formatted_banner())
        return

    app = ProfessorDemoApp(
        stream_url=args.stream_url,
        simulate=args.simulate,
        output_dir=args.output_dir,
        headless_frames=args.headless_frames,
        audio_device=args.audio_device,
    )
    app.run()


if __name__ == "__main__":
    main()

