# Real-Time Multimodal Acoustic Camera

**16-channel acoustic localization • Embedded camera streaming • Audio-visual fusion**

A research prototype that makes direction-of-arrival estimates visible in a live camera scene. The active desktop pipeline uses multiband MUSIC, YOLO11 instance-segmentation inference and independent processing workers to avoid coupling sound localization to video inference.

[Setup](#quick-start) · [ESP32-CAM firmware](docs/hardware/esp32_cam_webserver.md) · [Architecture](docs/architecture/system_architecture.md) · [Validation](#validation-and-current-evidence) · [Manual tests](MANUAL_TESTING.md)

> **Research status:** Phase 0–5 implementation and isolated software verification are complete in the reviewed snapshot. A first physical session on 19 December 2026 demonstrated live audio, camera, YOLO and qualitative heatmap response. Controlled end-to-end measurements and spatial calibration remain open. This is not yet calibrated sound-to-object identification.

## System architecture

```mermaid
flowchart LR
    A["miniDSP UMA-16 v2<br/>16 channels, 48 kHz"] --> B["Audio callback<br/>overlapping analysis frames"]
    B --> C["Acoustic worker<br/>multiband MUSIC"]
    D["ESP32-CAM / phone<br/>HTTP MJPEG"] --> E["Camera acquisition<br/>latest decoded frame"]
    E --> F["Vision worker<br/>YOLO11n-seg"]
    C --> G["Composer worker<br/>timestamp, freshness, projection"]
    E --> G
    F --> G
    G --> H["Immutable snapshot"]
    H --> I["OpenCV desktop views"]
    H --> J["Telemetry & trial persistence"]
```

Each worker publishes its latest result independently. Detections are rendered on the frame on which they were inferred; acoustic results have a freshness limit. Timestamp differences are host-side arrival/read-time diagnostics, not physical-event synchronization. The overlay is an approximate direction projection, not semantic sound-source association.

## Implementation

| Subsystem | Implementation |
|---|---|
| Acoustics | 16-channel capture; 4096-sample window, 2048-sample hop, six frequency bands (500–3000 Hz); steering vectors and MUSIC pseudo-spectrum |
| Camera | AI Thinker ESP32-CAM intended; mobile IP Webcam as temporary alternative; camera supervisor and retries |
| Vision | YOLO11n-seg wrapper, detection identity, boxes, labels and confidence; masks extracted but not composited by the active display |
| Composition | Latest-value worker pipeline, freshness checking, camera-aware projection and immutable snapshots |
| Persistence | Background session recording and guided trials; atomic artifacts, journal-based recovery, explicit failure states |
| Interface | Eight modes, Production/Diagnostic profiles, device recovery, snapshot and export controls |
| Reproducibility | Dependency groups, safe test allowlist, GitHub Actions and documented validation boundaries |

## Quick start

### 1. Prepare the hardware

- miniDSP UMA-16 v2 USB microphone array with its required external power supply and compatible driver; capture is configured for 16 channels at 48 kHz.
- AI Thinker ESP32-CAM (OV2640) on a trusted local 2.4 GHz Wi-Fi network. Set up the recovered CameraWebServer sketch using the [full firmware and flashing guide](docs/hardware/esp32_cam_webserver.md).
- Windows host with Python 3.12, camera/network access and microphone array drivers.

### 2. Set up a separate working copy

```powershell
git clone https://github.com/Kush99-ux/multimodal_acoustic_camera.git
cd multimodal_acoustic_camera
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements-runtime.txt
```

The runtime dependencies are unpinned inputs; this is a setup procedure, not a verified clean-install guarantee. See [dependency management](docs/development/dependency_management.md). The configured vision model is `models/yolo11n-seg.pt`; use the correct model and comply with its separate license.

**Data safety:** Startup, including `--simulate` and `--headless-frames`, initializes/migrates SQLite and records a session. Do not run against the original research database. Use a disposable clone, preserve any original evidence, and keep session output local. See [data management](docs/development/data_management.md).

### 3. Configure the local camera

Use the IP printed by the ESP32 serial monitor. Set device addresses locally (replace placeholders; do not commit them).

```powershell
$env:ESP32_IP = "<camera-host>"
$env:ESP32_STREAM_URL = "http://<camera-host>:81/stream"
$env:MOBILE_CAMERA_URL = "http://<phone-host>:8080/video"
python demo\app.py --stream-url $env:ESP32_STREAM_URL
```

You can alternatively copy `config/local_settings.example.py` to ignored `config/local_settings.py`. The application configuration uses `STREAM_URL` in that file and `ESP32_STREAM_URL` as the environment variable. Run `python demo\app.py --help` for options. `--probe-hardware` contacts the selected devices and should only be used intentionally.

## Desktop controls

| Mode | View | Mode | View |
|---|---|---|---|
| 1 | Live Fusion | 5 | Elevation Test |
| 2 | 2D MUSIC | 6 | Sync Monitor |
| 3 | YOLO Vision | 7 | Array & FFT |
| 4 | Azimuth Test | 8 | Benchmarks |

`P` profile · `V` switch camera · `T` retry camera · `A` recover audio · `Y` YOLO · `S` snapshot · `E` export · `R` record · `D` diagnostic trace · `C` clear target · `Q/Esc` quit.

See the [demo guide](demo/README.md) for mode-specific interaction and limitations.

## Validation and current evidence

| Evidence | Status |
|---|---|
| Phase 0–5 isolated software suite | **287 tests passed** against the reviewed source on Python 3.12.13; mocks, stubs and temporary databases |
| Python source syntax | **179 files parsed successfully** in the review snapshot |
| Historical synthetic MUSIC benchmark | 102 / 128 scenarios successful; median angular error 0.250°; mean 5.013°, P95 28.786°. Synthetic scenarios, not physical end-to-end accuracy. |
| ESP32-CAM firmware | **Compile passed** with ESP32 core 3.3.11, AI Thinker board; 1,059,581 / 3,145,728 bytes (33% program storage), 69,528 / 327,680 bytes (21% dynamic memory). No flash or new hardware test. |
| Physical camera, microphone, YOLO, heatmap | Observed working in first session; qualitative only |
| Quantitative mapping, calibrated projection, event synchronization, sustained rates and latency | Open; no current calibrated end-to-end performance claim |

Evidence and interpretation: [validation methodology](docs/validation/validation_methodology.md), [benchmark interpretation](docs/validation/benchmark_interpretation.md), [first physical session](docs/validation/hardware_validation_log.md), [outstanding checks](docs/validation/phase4_outstanding_validation.md).

Safe automated verification in a separate environment:

```powershell
python -m pip install numpy opencv-python-headless
python -m unittest -v test
```

Only the allowlisted test modules are automatically collected; do not run general discovery or manual hardware scripts blindly. [Test guide](test/README.md).

## Repository layout

```text
acoustic/    Audio capture, array geometry, MUSIC, steering
vision/      Camera acquisition, supervisor, YOLO
demo/        Active desktop app, independent workers, panels, persistence
fusion/      Projection and separate legacy fusion utilities
pipeline/    Alternate orchestration (not active GUI route)
firmware/    Recovered ESP32-CAM CameraWebServer sketch
benchmark/   Synthetic experiment tooling and saved baseline results
test/        Isolated tests and separately invoked hardware scripts
docs/        Architecture, hardware, validation, data and dependency notes
```

- [Acoustic processing](docs/architecture/acoustic_pipeline.md)
- [Vision processing](docs/architecture/vision_pipeline.md)
- [Synchronization and projection](docs/architecture/synchronization_and_fusion.md)
- [Hardware setup](docs/hardware/hardware_setup.md)
- [Hardware test procedures](docs/validation/hardware_test_procedures.md)
- [Data management](docs/development/data_management.md)
- [Release checklist](docs/development/public_release_checklist.md)

## References and licensing

- R. O. Schmidt, “Multiple Emitter Location and Signal Parameter Estimation,” IEEE Transactions on Antennas and Propagation (1986), [DOI](https://doi.org/10.1109/TAP.1986.1143830).
- [miniDSP UMA-16 v2](https://www.minidsp.com/products/usb-audio-interface/uma-16-microphone-array/), [Acoular](https://acoular.org/acoular/), [Ultralytics segmentation](https://docs.ultralytics.com/tasks/segment/), [Espressif Arduino-ESP32](https://github.com/espressif/arduino-esp32).

Original project source: [MIT license](LICENSE). Third-party model weights, software, documentation, and firmware example files have their own terms; see the [firmware notices](firmware/ESP32_CAM_WebServer_Working/THIRD_PARTY_NOTICES.md). Historical artifacts are not new validation measurements.

