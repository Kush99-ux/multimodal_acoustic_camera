"""
config.settings
===============

Centralized configuration for the Multimodal Acoustic Camera project.

All hardware-specific and algorithm-specific configuration values should
be defined here rather than hardcoded inside individual modules.

Project
-------
Real-Time Multimodal Acoustic Camera

Author
------
Kush Sahu
"""

import os

try:
    import config.local_settings as _local_settings
except ImportError:
    _local_settings = None

# Each name is optional: one missing setting must not discard the others (C-10).
_LOCAL_ESP32_IP = getattr(_local_settings, "ESP32_IP", "")
_LOCAL_STREAM_URL = getattr(_local_settings, "STREAM_URL", "")
_LOCAL_MOBILE_CAMERA_URL = getattr(_local_settings, "MOBILE_CAMERA_URL", "")

# ============================================================
# CAMERA CONFIGURATION
# ESP32-CAM AI Thinker + OV2640
# ============================================================

# Configure these through environment variables or the ignored
# config/local_settings.py file. The example template is
# config/local_settings.example.py. Placeholder hosts intentionally do not
# resolve; a public checkout must not inherit a developer's private LAN IP.
ESP32_IP = os.environ.get("ESP32_IP") or _LOCAL_ESP32_IP or "<configure-esp32-host>"
STREAM_URL = (
    os.environ.get("ESP32_STREAM_URL")
    or _LOCAL_STREAM_URL
    or "http://configure-esp32-camera:81/stream"
)
MOBILE_CAMERA_URL = (
    os.environ.get("MOBILE_CAMERA_URL")
    or _LOCAL_MOBILE_CAMERA_URL
    or "http://configure-mobile-camera:8080/video"
)

# ------------------------------------------------------------
# Camera stream resolution
# ------------------------------------------------------------

# The current ESP32 firmware uses:
#
#     FRAMESIZE_QVGA
#
# Therefore the actual streamed image is currently 320 × 240.
FRAME_WIDTH = 320
FRAME_HEIGHT = 240

# Camera hardware identification.
CAMERA_MODEL = "ESP32-CAM AI Thinker"
CAMERA_SENSOR = "OV2640"

# Angular extent (degrees) of the MUSIC search grid (acoustic.grid) and default
# projection. The names are historical. Do not change these values to describe
# a camera: that would change the MUSIC grid. Use CAMERA_FOV_BY_SOURCE instead.
CAMERA_FOV_H = 50.0
CAMERA_FOV_V = 37.5

# Field of view (horizontal, vertical; degrees) of the STREAMED image of each
# camera source, used only to project acoustic directions onto that camera's
# image (C-32). None means "not measured": the default projection above is
# used and the display says that the camera's FOV is not configured.
CAMERA_FOV_BY_SOURCE = {
    "esp32": (50.0, 37.5),
    "mobile": None,
    "custom": None,
}

# Image-space reference used to project acoustic directions onto the camera
# image. The acoustic peak marker and the heatmap overlay must both use these
# values (see fusion.visualization.AcousticHeatmapVisualizer).
#
# The -6 degree elevation centre is an empirical correction retained from
# earlier development. It is NOT a validated camera-array calibration.
ACOUSTIC_OVERLAY_AZIMUTH_CENTER_DEG = 90.0
ACOUSTIC_OVERLAY_ELEVATION_CENTER_DEG = -6.0

# Bounded network-camera lifecycle timeouts (milliseconds unless suffixed).
CAMERA_OPEN_TIMEOUT_MS = 3000
CAMERA_READ_TIMEOUT_MS = 1000
CAMERA_STOP_TIMEOUT_SEC = 1.5
CAMERA_READ_FAILURE_TIMEOUT_SEC = 1.0
CAMERA_FIRST_FRAME_TIMEOUT_SEC = 4.0

# Bounded automatic camera reconnection (vision.camera_supervisor).
# Engineering retry policy, not a hardware calibration: retry n waits
# min(INITIAL * 2**(n-1), MAX) seconds; after MAX_ATTEMPTS failed retries the
# source is marked failed until the operator presses [T] (retry) or [V].
CAMERA_RETRY_MAX_ATTEMPTS = 5
CAMERA_RETRY_INITIAL_DELAY_SEC = 1.0
CAMERA_RETRY_MAX_DELAY_SEC = 8.0

# ESP32-CAM is outward-facing. Do not mirror/flip the image.
MIRROR_CAMERA = False


# ============================================================
# AUDIO CONFIGURATION
# miniDSP UMA-16 v2
# ============================================================

# Device name used for automatic sounddevice/PortAudio discovery.
AUDIO_DEVICE_NAME = "UMA16v2"

# ------------------------------------------------------------
# Audio stream parameters
# ------------------------------------------------------------

# UMA-16 sample rate.
SAMPLE_RATE = 48000

# Number of simultaneous microphone channels.
NUM_CHANNELS = 16

# Audio sample resolution.
#
# The UMA-16 provides 24-bit audio, although the sounddevice
# stream is handled as floating-point samples by the Python
# acquisition layer.
BIT_DEPTH = 24

# ------------------------------------------------------------
# Analysis buffer
# ------------------------------------------------------------

# Number of samples in one MUSIC analysis frame.
#
# 4096 samples at 48 kHz corresponds to approximately:
#
#     4096 / 48000 = 85.33 ms
#
# This is the value currently used by AudioAcquisition.
FRAME_SIZE = 4096

# Number of new samples received between consecutive analysis
# windows.
#
# 2048 samples corresponds to approximately 42.67 ms at 48 kHz.
#
# Therefore the analysis windows overlap by 50%.
HOP_SIZE = 2048

# Bounded audio stream recovery (demo.core.runner). Recovery is attempted
# only after an audio read/callback error, never on a healthy stream.
# Attempt n waits min(INITIAL * 2**(n-1), MAX) seconds; after MAX_ATTEMPTS
# failures recovery stops until the operator presses [A].
AUDIO_RECOVERY_MAX_ATTEMPTS = 3
AUDIO_RECOVERY_INITIAL_DELAY_SEC = 1.0
AUDIO_RECOVERY_MAX_DELAY_SEC = 4.0


# ============================================================
# ACOUSTIC ARRAY CONFIGURATION
# miniDSP UMA-16 v2
# ============================================================

# Array topology.
ARRAY_TYPE = "URA"

# Number of physical microphones.
NUM_MICROPHONES = 16

# Physical microphone arrangement.
ARRAY_ROWS = 4
ARRAY_COLS = 4

# ------------------------------------------------------------
# Physical board dimensions
# ------------------------------------------------------------

# These describe the approximate physical PCB dimensions.
#
# They are metadata and are NOT used directly to generate the
# microphone coordinates.
ARRAY_WIDTH = 0.202
ARRAY_HEIGHT = 0.132

# ------------------------------------------------------------
# Microphone spacing
# ------------------------------------------------------------

# Center-to-center spacing between adjacent microphone elements.
#
# AUTHORITATIVE ACTIVE GEOMETRY (C-09): the live MUSIC pipeline uses the
# explicit microphone coordinates in acoustic.steering.ORIGINAL_MIC_RAW
# (a 4 x 4 grid at +/-21 mm and +/-63 mm, i.e. a 42 mm pitch). This value
# documents that pitch; it is not read by the live pipeline.
#
# acoustic.geometry (23.5 mm, different channel layout) is a LEGACY helper
# used only by test/test_orientation.py; it does not affect localization.
#
# The audio-channel -> microphone mapping is still an unverified identity
# mapping (see APPLY_CHANNEL_MAPPING below).
MIC_SPACING = 0.042


# ============================================================
# SPEED OF SOUND
# ============================================================

# Speed of sound used by the steering-vector calculations.
#
# Units: metres / second
SPEED_OF_SOUND = 343.0


# ============================================================
# MUSIC LOCALIZATION CONFIGURATION
# ============================================================

# Number of acoustic sources currently estimated by MUSIC.
NUM_SOURCES = 1

# Temporal smoothing factor for the CSM.
#
# Used by MusicLocalizer:
#
#     new_CSM =
#         smoothing * current_CSM
#         + (1 - smoothing) * previous_CSM
#
# Higher values respond faster.
# Lower values provide more temporal smoothing.
#
# CSM_ALPHA is the value used by MusicLocalizer. MUSIC_SMOOTHING is a
# deprecated duplicate kept for existing scripts/reports; keep both equal.
MUSIC_SMOOTHING = 0.3
CSM_ALPHA = 0.3

# Minimum dB level before MUSIC is run (matching original NOISE_THRESHOLD_DB = 15).
NOISE_THRESHOLD_DB = 15.0

# Sigmoid sharpness for heatmap contrast (matching original ATTENUATION_POWER = 3.0).
# SIGMOID_GAIN is the value used by MusicLocalizer. ATTENUATION_POWER is a
# deprecated name for the same quantity and is not read by any module.
ATTENUATION_POWER = 3.0
SIGMOID_GAIN = 3.0
SIGMOID_MIDPOINT = 0.5

# ------------------------------------------------------------
# Sub-band accumulation and weighting strategy
# ------------------------------------------------------------
# Controls how the 6 frequency-band pseudo-spectra are accumulated:
#   "baseline" : Unweighted sum of min-max normalized sub-band spectra (Golden Reference)
#   "energy"   : Spectral energy-weighted sum of min-max normalized sub-band spectra
BAND_WEIGHTING_MODE = "baseline"

# ------------------------------------------------------------
# Acoustic frequency range (matching original 500-3000 Hz)
# ------------------------------------------------------------

FREQ_MIN = 500
FREQ_MAX = 3000
BAND_WIDTH = 500
FREQ_STEP = 500

# The exact 6 sub-band center frequencies from the golden reference:
# 500, 1000, 1500, 2000, 2500, 3000 Hz
FREQ_CENTERS = (500.0, 1000.0, 1500.0, 2000.0, 2500.0, 3000.0)

# These aliases describe the same frequency range at the
# higher-level configuration layer. Deprecated: not read by any module.
MIN_FREQUENCY = FREQ_MIN
MAX_FREQUENCY = FREQ_MAX


# ============================================================
# ACOUSTIC LOCALIZATION GRID
# ============================================================

# Legacy Cartesian grid, used by older scripts only. The application searches
# the angular azimuth/elevation grid built by acoustic.grid.
#
# Coordinates are expressed in metres.

# Distance of the localization plane from the microphone array.
GRID_Z = 1.0

# X-axis search range.
GRID_X_MIN = -1.0
GRID_X_MAX = 1.0

# Y-axis search range.
GRID_Y_MIN = -1.0
GRID_Y_MAX = 1.0

# Spatial resolution of the search grid.
#
# 0.02 m = 2 cm.
#
# With the current ±1 m range this produces:
#
#     101 × 101 = 10,201 spatial points.
GRID_INCREMENT = 0.02

# Human-readable equivalent of grid resolution.
GRID_RESOLUTION = GRID_INCREMENT

# NOTE: the GRID_X_*, GRID_Y_*, GRID_Z and GRID_INCREMENT values above describe
# an earlier Cartesian search plane. The active MUSIC search uses the angular
# grid below (acoustic.grid.build_angular_axes).

# ------------------------------------------------------------
# Active MUSIC angular search grid
# ------------------------------------------------------------
# The grid spans CAMERA_FOV_H x CAMERA_FOV_V degrees around these centres,
# with this step. Azimuth 90 degrees is array broadside (+Y).
ACOUSTIC_GRID_AZIMUTH_CENTER_DEG = 90.0
ACOUSTIC_GRID_ELEVATION_CENTER_DEG = 0.0
ACOUSTIC_GRID_STEP_DEG = 0.5


# ============================================================
# VISION / YOLO11 SEGMENTATION CONFIGURATION
# ============================================================

# YOLO11 instance-segmentation model.
MODEL_PATH = "models/yolo11n-seg.pt"

# Minimum detection confidence.
CONFIDENCE_THRESHOLD = 0.25

# Non-maximum suppression IoU threshold.
IOU_THRESHOLD = 0.45

# Inference device.
#
# Current development target is the Windows laptop CPU.
#
# Supported conceptual values:
#
#     "cpu"
#     "cuda"
#     "auto"
YOLO_DEVICE = "cpu"

# Suppress verbose Ultralytics output during normal operation.
YOLO_VERBOSE = False

# Optional limit on PyTorch CPU threads (process-wide), to leave CPU time for
# audio and MUSIC. None keeps the PyTorch/Ultralytics default. Set a positive
# integer only after comparing diagnostic traces on the target computer.
YOLO_TORCH_NUM_THREADS = None

# A YOLO result whose camera frame is older than this is no longer displayed;
# the view falls back to live video without boxes. Same limit as the camera's
# own stale-frame check (vision.camera.FRAME_STALE_TIMEOUT_SEC).
VISION_RESULT_MAX_AGE_SEC = 2.0


# ============================================================
# MULTIMODAL SYNCHRONIZATION
# ============================================================

# Maximum allowed audio/video timestamp difference before a
# fusion result is considered stale.
#
# Units: milliseconds.
SYNC_TOLERANCE_MS = 100

# How long the latest acoustic result stays displayed without a newer outcome.
#
# Units: milliseconds. 256 ms is six HOP_SIZE periods at 48 kHz. It is a
# configurable display policy chosen to ride over single read timeouts, NOT a
# scientifically validated threshold, and it does not affect MUSIC.
ACOUSTIC_RESULT_MAX_AGE_MS = 256.0

# Display pacing (C-28): redraw for new data or input at most MAX times per
# second, and at least MIN times per second so ages stay current.
DISPLAY_MAX_FPS = 30.0
DISPLAY_MIN_REFRESH_FPS = 5.0

# Session recording [R] (C-15). Engineering limits, not measurements: at most
# QUEUE_CAPACITY records wait for the disk (then records are dropped and
# counted), and a recording is finalized when its file reaches MAX_BYTES.
# None disables the size limit.
SESSION_RECORDING_QUEUE_CAPACITY = 1024
SESSION_RECORDING_MAX_BYTES = 1_000_000_000


# ============================================================
# MULTIMODAL PIPELINE
# ============================================================

# Maximum number of localized acoustic frames retained while waiting
# for a matching vision frame. The M20 orchestration layer keeps this
# bounded so live operation cannot accumulate historical audio results.
MULTIMODAL_ACOUSTIC_BUFFER_SIZE = 16

# Upper bound for a single live-loop wait for an audio analysis frame.
# A finite timeout keeps the pipeline responsive when no audio frame is
# currently available.
MULTIMODAL_AUDIO_READ_TIMEOUT_SECONDS = 0.05


# ============================================================
# VISUALIZATION CONFIGURATION
# ============================================================
#
# NOTE (C-27): WINDOW_NAME and the DISPLAY_* flags below are not read by the
# live application (demo/app.py uses its own window title and always draws
# boxes, heatmap and marker). They are kept for existing scripts.
# HEATMAP_ALPHA is used by fusion.visualization.AcousticHeatmapVisualizer.

WINDOW_NAME = "Multimodal Acoustic Camera"

# Display FPS information.
DISPLAY_FPS = True

# Display YOLO segmentation results.
DISPLAY_SEGMENTATION = True

# Display acoustic localization overlay.
DISPLAY_ACOUSTIC_OVERLAY = True

# Display conventional bounding boxes.
#
# Not read by the application, which always draws boxes and no masks.
DISPLAY_BOUNDING_BOXES = False

# Transparency of the acoustic heatmap when overlaid onto video.
#
# Range: 0.0 → 1.0
HEATMAP_ALPHA = 0.45


# ============================================================
# LOGGING / DEBUG CONFIGURATION
# ============================================================

# NOTE (C-27): LOG_LEVEL and the SAVE_* flags are not read by the live
# application; they are reserved and have no effect.

# Application logging level.
LOG_LEVEL = "INFO"

# Save individual debug camera frames.
SAVE_DEBUG_FRAMES = False

# Save raw audio recordings.
SAVE_AUDIO_RECORDINGS = False


# ============================================================
# ORIENTATION CONFIGURATION
# ============================================================

# Current physical orientation of the microphone coordinate model.
#
# IMPORTANT:
# This is intentionally kept at the neutral state.
#
# We have implemented the mathematical rotation utility, but
# the physical orientation of the acoustic coordinate system has
# NOT yet been experimentally validated.
#
# NOTE (C-27): ARRAY_ROTATION_DEGREES, ARRAY_MIRROR_X/Y and
# APPLY_CHANNEL_MAPPING are not read by the live pipeline; changing them
# currently has no effect on MUSIC or the overlay.
ARRAY_ROTATION_DEGREES = 0

# Horizontal mirroring.
#
# Keep disabled until experimentally validated.
ARRAY_MIRROR_X = False

# Vertical mirroring.
#
# Keep disabled until experimentally validated.
ARRAY_MIRROR_Y = False


# ============================================================
# CHANNEL MAPPING CONFIGURATION
# ============================================================

# IMPORTANT:
#
# We have performed microphone/channel calibration experiments,
# but the resulting mappings were physically inconsistent and
# therefore have NOT been accepted as a validated mapping.
#
# Consequently, no channel remapping is currently applied.
#
# The acquisition stream is therefore treated as:
#
#     audio channel 1  -> geometry index 1
#     audio channel 2  -> geometry index 2
#     ...
#     audio channel 16 -> geometry index 16
#
# This is a temporary baseline and MUST NOT be interpreted as
# experimentally validated physical microphone/channel mapping.
APPLY_CHANNEL_MAPPING = False


# ============================================================
# PLATFORM / DEPLOYMENT
# ============================================================

# Current development platform.
TARGET_PLATFORM = "windows"

# Future deployment targets.
#
# These are reserved for later development and are NOT active
# in the current implementation.
SUPPORTED_FUTURE_PLATFORMS = (
    "raspberry_pi",
    "jetson",
)


# ============================================================
# CONFIGURATION SUMMARY
# ============================================================

if __name__ == "__main__":
    print("=" * 60)
    print("Multimodal Acoustic Camera Configuration")
    print("=" * 60)

    print("\n[Camera]")
    print(f"Model       : {CAMERA_MODEL}")
    print(f"Sensor      : {CAMERA_SENSOR}")
    # Addresses are private: report only whether they are configured.
    for _label, _value in (
        ("ESP32 host", ESP32_IP), ("ESP32 URL", STREAM_URL), ("Mobile URL", MOBILE_CAMERA_URL),
    ):
        _configured = "configure-" not in _value and "<" not in _value
        print(f"{_label:<12}: {'configured' if _configured else 'not configured'}")
    print(f"Resolution  : {FRAME_WIDTH} × {FRAME_HEIGHT}")

    print("\n[Audio]")
    print(f"Device      : {AUDIO_DEVICE_NAME}")
    print(f"Sample rate : {SAMPLE_RATE} Hz")
    print(f"Channels    : {NUM_CHANNELS}")
    print(f"Frame size  : {FRAME_SIZE}")
    print(f"Hop size    : {HOP_SIZE}")

    print("\n[Array]")
    print(f"Type        : {ARRAY_TYPE}")
    print(f"Microphones : {NUM_MICROPHONES}")
    print(f"Layout      : {ARRAY_ROWS} × {ARRAY_COLS}")
    print(f"Spacing     : {MIC_SPACING * 1000:.1f} mm")

    print("\n[MUSIC]")
    print(f"Frequency   : {FREQ_MIN}–{FREQ_MAX} Hz")
    print(f"Step        : {FREQ_STEP} Hz")
    print(f"Sources     : {NUM_SOURCES}")
    print(f"Smoothing   : {MUSIC_SMOOTHING}")

    print("\n[Grid]")
    print(f"X range     : {GRID_X_MIN} → {GRID_X_MAX} m")
    print(f"Y range     : {GRID_Y_MIN} → {GRID_Y_MAX} m")
    print(f"Z plane     : {GRID_Z} m")
    print(f"Increment   : {GRID_INCREMENT} m")

    print("\n[Vision]")
    print(f"Model       : {MODEL_PATH}")
    print(f"Confidence  : {CONFIDENCE_THRESHOLD}")
    print(f"IoU         : {IOU_THRESHOLD}")
    print(f"Device      : {YOLO_DEVICE}")

    print("\n[Calibration]")
    print(f"Rotation    : {ARRAY_ROTATION_DEGREES}°")
    print(f"Mirror X    : {ARRAY_MIRROR_X}")
    print(f"Mirror Y    : {ARRAY_MIRROR_Y}")
    print(f"Channel map : {APPLY_CHANNEL_MAPPING}")

    print("\n[Platform]")
    print(f"Target      : {TARGET_PLATFORM}")

    print("=" * 60)
