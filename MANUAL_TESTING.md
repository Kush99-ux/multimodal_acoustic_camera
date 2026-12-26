# Manual setup and validation guide

This guide describes checks that require an operator or hardware. It is not evidence that any procedure has been performed. Results should be logged with the protocol in [`docs/validation/validation_methodology.md`](docs/validation/validation_methodology.md).

## 1. Environment and safety

The source uses Python 3.10+ syntax. The existing environment documentation assumes Python 3.12, but all dependency combinations have not been validated. See [`docs/development/dependency_management.md`](docs/development/dependency_management.md).

Before launching the app, note that `ProfessorDemoApp` constructs `ExperimentDatabase`, initializes/migrates schema, starts a session, and starts the experiment manager. `--simulate` and `--headless-frames` do not bypass that path. The default database path is `data/experiments.db`. For application verification, use a separate repository copy with an isolated database; the current app CLI does not offer a database override. Never use this guide's app commands against the tracked database when the goal is a harmless smoke test.

Hardware probe and live commands can contact cameras and audio devices. Do not run them in CI or without the intended hardware/network configuration.

## 2. Configuration

Camera source URLs and acquisition values are defined in `config/settings.py`. Configure `ESP32_IP`, `ESP32_STREAM_URL`, and `MOBILE_CAMERA_URL` through environment variables or the ignored `config/local_settings.py` file. The tracked template is `config/local_settings.example.py`. The app accepts `--stream-url` for its initial camera source; the `V` toggle uses the configured ESP32/mobile constants. Keep local network values out of public reports and screenshots.

UMA-16 acquisition is configured for 16 channels at 48 kHz. Confirm the detected device and channel count before interpreting acoustic data. The project currently contains different microphone-spacing declarations; see the [hardware setup note](docs/hardware/hardware_setup.md) and do not treat geometry as calibrated until reconciled.

## 3. Application commands

From the repository root, after installing dependencies and configuring a safe test copy:

```powershell
python demo\app.py
python demo\app.py --stream-url "http://<camera-host>:<port>/<path>"
python demo\app.py --audio-device "<device-name-or-index>"
python demo\app.py --probe-hardware
python demo\app.py --simulate
python demo\app.py --simulate --headless-frames 5
```

`--probe-hardware` probes devices and exits. `--simulate` replays the configured local assets if present but still initializes the app database/session. `--headless-frames 5` limits GUI/render iterations, not necessarily pipeline-worker steps, and still initializes the database/session. Use an isolated test copy for both.

## 4. Current controls and modes

| Key | Action |
|---|---|
| `1`–`8` | Live Fusion, 2D MUSIC, YOLO Vision, Azimuth Test, Elevation Test, Sync Monitor, Array & FFT, Benchmarks/Validation |
| `P` | Toggle Production/Diagnostic profile |
| `V` | Switch camera source |
| `T` | Retry the selected camera now |
| `A` | Restart a failed audio stream (a healthy stream is not restarted) |
| `Y` | Toggle YOLO inference |
| `S` | Save image and telemetry snapshot |
| `E` | Export experiments to CSV/JSON |
| `R` | Start/stop recording in Production; ignored in Diagnostic |
| `D` | Start/stop a diagnostic trace in `scratch/diagnostics/` |
| `C` | Clear ground-truth marker |
| `Q` / `Esc` | Exit |

Production and Diagnostic are display profiles. Source selection does not reload YOLO or MUSIC. `V` stops the current camera, then opens the other configured source and waits for its first decoded frame. The previous source is **not** kept: if the new one fails, no camera is shown, the app retries the new source automatically (`CAMERA_RETRY_MAX_ATTEMPTS`, increasing delay), and `T` retries at once or `V` switches back.

## 5. Suggested manual verification sequence

Use an isolated copy, an isolated database, and explicitly note device/software configuration.

1. Record the stream source, reported source dimensions, phone orientation setting, and actual device model.
2. Confirm a live frame appears in Modes 1 and 3; observe frame age and YOLO state separately from camera connection.
3. Toggle `Y` and verify that inference state/latency changes while the stream remains visible.
4. Toggle `P` to Diagnostic and back. Check that mode selection, streams, YOLO state, tests, and validation views remain intact.
5. Toggle `V` in both directions. Record request time, first decoded frame time, and failed-switch behavior: no camera is shown, retries start, and `T` and `V` work.
6. Test profile controls and keyboard input with the application window focused. Record any OS/window-focus issues.
7. If using a UMA-16, verify device identity, channel count/order, sample rate, channel levels, clipping/overflow, and whether MUSIC reports a valid peak. Do not infer localization validity from default telemetry values.
8. For ground-truth projection, record image coordinates, acoustic estimate validity, camera intrinsics/FOV assumptions, and every sampled frame. Report pixel errors per position, not only a best frame.
9. For synchronization, preserve camera/audio frame IDs and timestamps. The active app's displayed delta is an arrival-timestamp difference, not a matched-event measurement.
10. Start a recording (`R`), stop it and check that `SAVING...` is followed by a saved message. Exit during a second recording and check its footer.
11. Exit normally and record shutdown duration, any `Shutdown incomplete` lines and any surviving process.

All open hardware checks are listed in [open validation items](docs/validation/phase4_outstanding_validation.md).

## 6. Interpretation limits

- The current Mode 3/Live Fusion renderer draws boxes/labels but does not visibly composite segmentation masks.
- A sync delta under the configured threshold does not prove event-level synchronization.
- Historical directional/projection measurements are not current hardware guarantees.
- Synthetic tests do not validate microphone, camera, acoustic-room, or network behavior.
- The application does not currently expose a database-path CLI option; isolate the repository/database before app-level testing.

## 7. Evidence recording

Use one record per test run containing run ID, date, operator, code revision, environment, device models, source settings (redacted in public copies), sample count, procedure, metrics, failures, evidence class, and limitations. Keep hardware trials, synthetic benchmarks, user observations, and unverified claims separate. See [validation methodology](docs/validation/validation_methodology.md).
