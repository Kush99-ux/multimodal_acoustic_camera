# System architecture

This page describes the route used by the active desktop demo. Experimental orchestration modules are identified separately; they should not be read as active app components.

## Runtime overview

`demo/app.py` constructs persistence services, the processing runner, and panels. `PipelineController` (`demo/core/pipeline.py`) runs independent acoustic, camera-feed, vision and composer workers; the composer publishes one immutable snapshot. The GUI thread renders the selected panel, handles mouse/keyboard input, and requests operations such as camera switching and exports.

```mermaid
flowchart LR
  subgraph INPUTS[Inputs]
    UMA[UMA-16 intended hardware] --> Audio[AudioAcquisition]
    ESP[ESP32-CAM intended] --> Camera[CameraAcquisition]
    Phone[Mobile IP Webcam temporary development source] --> Camera
  end

  subgraph WORKERS[Independent workers with one-item latest-value slots]
    Audio --> MUSIC[AcousticWorker: read window, MUSIC, publish]
    Camera --> Feed[CameraFrameFeed: newest decoded frame]
    Feed --> YOLO[VisionWorker: YOLO on the newest new frame]
    MUSIC --> Composer[ComposerWorker: pairing, freshness, projection, overlays]
    Feed --> Composer
    YOLO --> Composer
    Composer --> Snapshot[Immutable snapshot: image, results, identities]
  end

  Snapshot --> GUI[OpenCV GUI loop]
  GUI --> Modes[Eight active mode panels]
  GUI --> Persistence[Experiment and artifact services]

  classDef hw fill:#16293d,stroke:#5b8fc1,color:#eef4fb
  classDef proc fill:#222b36,stroke:#8294a8,color:#f3f6fa
  classDef state fill:#293b4d,stroke:#79a5ca,color:#fff
  class UMA,ESP,Phone hw
  class Audio,Camera,Feed,MUSIC,YOLO,Composer proc
  class Snapshot,GUI,Modes,Persistence state
```

The camera reader overwrites a single latest-frame slot; the workers do not retain every camera frame. Audio acquisition buffers samples and emits analysis windows. The composer pairs the displayed frame with the closest acoustic result that is still fresh. This is a live visualization pipeline, not a durable event-matching system.

## Component responsibilities

| Component | Responsibility | Boundary |
|---|---|---|
| `demo/app.py` | Startup, source-selection UI, worker lifecycle, snapshot consumption, panel dispatch, keyboard and mouse controls. | App construction initializes and writes session state through the configured database. |
| `demo/core/runner.py` | Active camera/audio integration, MUSIC and YOLO invocation, timestamps, telemetry, and image overlays. | Protected implementation; this document does not imply calibrated measurement. |
| `vision/camera.py` | OpenCV stream reader and latest `CameraFrame`. | Does not reconnect by itself; see the supervisor. |
| `vision/camera_supervisor.py` | Starts, stops, switches and retries cameras on its own thread. | Retries are limited; `T` starts a new series. |
| `demo/core/projection.py` | Chooses the projection field of view for the displayed camera. | Independent of the MUSIC search grid. |
| `demo/recording/` | Session and diagnostic files, atomic publication, recovery reader. | Bounded queue; drops records instead of waiting. |
| `acoustic/audio.py` | PortAudio callback buffering and fixed-size `AudioFrame` creation. | Device availability and channel map require hardware verification. |
| `acoustic/music.py` and `acoustic/steering.py` | MUSIC computation and cached steering matrices. | Active subspace calculation assumes one dominant source; physical geometry needs validation. |
| `vision/segmentation.py` | YOLO model inference and project detection objects, including extracted mask data. | The active UI does not composite mask pixels. |
| `demo/core/experiment_manager.py` and `demo/data/` | Experiment persistence and queued artifacts. | Must use an isolated database in tests or application verification. |

## Active versus alternate paths

| Path | Status | Notes |
|---|---|---|
| `demo/app.py` → `demo/core/pipeline.py` → `demo/core/runner.py` and `demo/core/composer.py` → panels | Active | The desktop demo's acquisition, processing, and visualization route. |
| `pipeline/multimodal.py` | Alternate orchestration | Separate buffered pipeline, not called by the active GUI route. |
| `fusion/synchronization.py` | Separate matcher utility | Not used for the active runner's displayed synchronization delta. |
| `vision/pipeline.py`, `vision/stream.py` | Alternate/legacy helpers | Not the active app's camera lifecycle. |
| `benchmark/` | Synthetic evaluation | Software-generated benchmark path; not live hardware validation. |
| `reference_original/` | Historical reference | Protected archive, not the current runtime. |

## Thread and persistence boundaries

- The camera reader thread owns `VideoCapture.read()` and publishes the latest frame.
- PortAudio calls the audio callback; the acoustic worker consumes the buffered samples as frames.
- The acoustic worker reads audio, runs MUSIC and closes the audio stream on exit. It never waits for YOLO or drawing.
- The camera feed is the only consumer of the camera reader; the camera supervisor alone starts, stops and switches cameras.
- The vision worker is a daemon thread. An inference that hangs cannot be cancelled, but it does not block audio shutdown or process exit.
- The composer rechecks the camera source and generation while it holds the snapshot slot's lock.
- `runner.step()` remains as a serial compatibility wrapper and is not used by the app.
- The GUI owns rendering and keyboard/mouse handling. Exports and snapshots are still synchronous on that thread; starting and stopping a recording are not.
- Session recording and the diagnostic trace each have their own queue and writer thread, so one can fail without affecting the other.
- Trials are queued to a persistence worker: files are staged, published with one rename, and then committed to SQLite. A trial counts as saved only after the commit. The app also initializes a session at startup.

Shutdown and blocked-I/O behavior depend on the OpenCV, PortAudio and PyTorch backends and still need hardware tests; see [open validation items](../validation/phase4_outstanding_validation.md).

## Persistence safety

`ExperimentDatabase` defaults to `data/experiments.db`; startup constructs the database, migrates historical records, and records a session. See [data management](../development/data_management.md). The current CLI has no database-path option. Normal, simulated, and headless app startup must therefore be isolated from the tracked database during app-level testing.

## Related documentation

- [Acoustic pipeline](acoustic_pipeline.md)
- [Vision pipeline](vision_pipeline.md)
- [Synchronization and fusion](synchronization_and_fusion.md)
- [Hardware setup](../hardware/hardware_setup.md)
- [Validation methodology](../validation/validation_methodology.md)
