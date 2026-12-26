# Demo application

The current desktop application is `demo/app.py`. It runs an OpenCV render/event loop alongside independent acoustic, camera-feed, vision and composer workers (`demo/core/pipeline.py`); the runner and panel code are described in the root README and [`docs/architecture/system_architecture.md`](../docs/architecture/system_architecture.md).

## Modes

Use `1`–`8` to select the active view:

| Key | Mode |
|---|---|
| `1` | Live Fusion |
| `2` | 2D MUSIC |
| `3` | YOLO Vision |
| `4` | Azimuth Test |
| `5` | Elevation Test |
| `6` | Sync Monitor |
| `7` | Array & FFT |
| `8` | Benchmarks / Validation |

Modes 9 and 10 shown in older screenshots/manuals are not dispatched by the current app.

## Controls

| Key | Action |
|---|---|
| `P` | Toggle Production/Diagnostic profile |
| `V` | Switch between the configured ESP32-CAM and mobile camera |
| `T` | Retry the selected camera now |
| `A` | Restart a failed audio stream (a healthy stream is not restarted) |
| `Y` | Toggle YOLO inference |
| `S` | Save a snapshot with telemetry |
| `E` | Export experiment records to CSV and JSON |
| `R` | Start/stop session telemetry recording in Production; ignored in Diagnostic |
| `D` | Start/stop a diagnostic trace in `scratch/diagnostics/` |
| `C` | Clear the Mode 1 ground-truth target |
| `Q` / `Esc` | Exit |

Production exposes the panel-level YOLO control. Diagnostic uses the header control. `V` stops the current camera, then opens the other configured source and waits for its first decoded frame. The previous source is **not** kept: if the new one fails, no camera is shown, the app retries the new source automatically (`CAMERA_RETRY_MAX_ATTEMPTS`, increasing delay), and `T` retries at once or `V` switches back. The selector uses the constants in `config/settings.py`; `--stream-url` sets only the initial stream, while the toggle target URLs come from configuration. Configure `ESP32_STREAM_URL` and `MOBILE_CAMERA_URL` in the process environment or an ignored `config/local_settings.py` file. A tracked placeholder template is available at `config/local_settings.example.py`.

## Launch options

```powershell
python demo\app.py
python demo\app.py --stream-url "http://<camera-host>:<port>/<path>"
python demo\app.py --audio-device "<device-name-or-index>"
python demo\app.py --output-dir "<output-directory>"
python demo\app.py --probe-hardware
```

`--probe-hardware` probes devices and exits. It can contact configured camera/audio devices. `--simulate` replays local files when present, but app construction still initializes the configured SQLite database and session. `--headless-frames N` limits render-loop iterations and suppresses the GUI; it also constructs the database-backed app. Neither option is a database-isolated test mode.

Snapshots and session logs go to `--output-dir` (default `scratch/demo_results`). `E` exports repository records. The application writes/initializes the database at the path resolved by `ExperimentDatabase`; do not use the tracked experiment database for routine smoke tests.

## Display and measurement notes

- Source camera resolution is determined by the stream. Configured ESP32 values currently say 320×240; the GUI canvas is 1600×900. These are different dimensions.
- Mode 3 shows selected detection boxes and labels. The active rendering path does not composite segmentation mask pixels.
- The Sync view reports the difference between camera and audio arrival timestamps, measured once per acoustic result. It is not event matching or hardware clock calibration.
- Detections are drawn only on the frame they were computed from, so Modes 1 and 3 show the last analysed frame while YOLO runs. If YOLO is off, failing, waiting or stale (`VISION_RESULT_MAX_AGE_SEC`), live video is shown without boxes.
- The latest acoustic result stays visible for `ACOUSTIC_RESULT_MAX_AGE_MS` (256 ms by default) unless a newer result, including a noise-gated or failed one, replaces it. This is a display setting, not a validated threshold.
- The window redraws at most `DISPLAY_MAX_FPS` and at least `DISPLAY_MIN_REFRESH_FPS` times per second.
- `YOLO_TORCH_NUM_THREADS` optionally limits PyTorch CPU threads (off by default). Ultralytics resets the value when it first loads, so the limit applies fully from the second inference.
- Diagnostic traces use schema version 2, with separate `runner_iteration`, `vision_inference` and `composition` events. `demo/core/trace_reader.py` reads both version 1 and version 2 files without changing them.
- Results recorded with this version carry `execution_model: independent_cadence_v1` in their configuration metadata. MUSIC's smoothing is applied per update, so trials are not directly comparable with those from the older serial loop.
- `R` streams session telemetry to `session_*.jsonl` on its own thread. The file has the suffix `.partial` until it is complete. See [data management](../docs/development/data_management.md) for limits, states and recovery.
- The header shows `[REC]`, `[REC] DROPS`, `SAVING...`, `REC FAILED` or `REC LIMIT`. Stopping does not block the display.
- A guided test shows its storage state (`Saving...`, `Saved to database`, `Saved; missing files`, `NOT SAVED`). `Saved` appears only after the database commit.
- The overlay uses the field of view of the displayed camera (`CAMERA_FOV_BY_SOURCE`). The phone's is not measured, so Mode 1 shows `camera FOV not configured`. The MUSIC search grid does not depend on the camera.
- Azimuth above 90° is drawn on the image left, below 90° on the right. Elevation −6° (empirical reference) is the vertical image center.
- Ground-truth placement is available in Mode 1 within the displayed camera image bounds.

For controlled setup and hardware procedures, see [`MANUAL_TESTING.md`](../MANUAL_TESTING.md) and [`docs/hardware/hardware_setup.md`](../docs/hardware/hardware_setup.md).
