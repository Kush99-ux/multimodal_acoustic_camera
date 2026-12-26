# Synchronization and spatial visualization

This page separates the active demo's timing diagnostic from the repository's independent matching utilities. A low displayed delta is not evidence that the same sound event and camera event were paired.

## Active application's timestamp calculation

```mermaid
sequenceDiagram
  participant Cam as Camera reader
  participant Aud as Audio callback/buffer
  participant Run as ComposerWorker
  participant GUI as Telemetry and panel
  Cam->>Cam: Read decoded frame, assign local perf_counter timestamp
  Aud->>Aud: Capture callback block with local perf_counter timestamp
  Cam->>Run: Recent camera frame timestamps
  Aud->>Run: Acoustic result with its audio timestamp
  Run->>Run: If both present, compute abs(t_camera - t_audio) × 1000
  Run->>Run: Compare delta with configured 100 ms threshold
  Run->>GUI: Publish sync_delta_ms and synchronized flag
```

The active runner uses local monotonic timestamps associated with camera reads and audio callback/frame capture. For each acoustic result, the composer takes the closest camera frame that existed when MUSIC finished and calculates, once per result:

$$
\Delta t_{ms}=|t_{camera}-t_{audio}|\times 1000
$$

The boolean indicator compares this value to `SYNC_TOLERANCE_MS` (100 ms). Camera views show the same difference for the displayed frame and the acoustic result drawn on it. The comparison does not consume matched pairs, use sensor clock timestamps, or compensate for drift. Camera frames use a latest-frame slot while audio analysis frames come from buffered samples, so this is a coarse software arrival/read-time diagnostic.

`fusion/synchronization.py` contains a separate timestamp matching utility, and `pipeline/multimodal.py` is an alternate orchestration path. Neither implements the active demo's displayed calculation. Do not conflate those interfaces.

## Spatial projection and what “fusion” means here

The active runner maps an acoustic direction estimate into image coordinates using the field of view of the displayed camera source (`CAMERA_FOV_BY_SOURCE`) and overlays heatmap/markers on a camera frame. It can also draw ground-truth and YOLO detection boxes/labels. The estimate is a spatial visualization; there is no verified semantic association model that determines which visible object produced the sound. Although the YOLO wrapper extracts segmentation masks, the active panels do not composite those mask pixels.

Marker, heatmap and pixel error always use the same projection: azimuth above 90° is on the image left, and elevation −6° (an empirical reference) is the vertical center. Sources without a measured field of view use the default 50° × 37.5° and are labelled `unconfigured`.

Camera field of view, lens distortion, array-camera pose, array coordinates, and channel mapping are not jointly calibrated. Pixel error therefore describes the historical projection procedure under its recorded setup, not an invariant system accuracy.

## Interpreting the timing value

| The displayed delta can indicate | It cannot establish by itself |
|---|---|
| Difference between two local timestamps sampled by the active runner. | Same-event audio/visual correspondence. |
| Whether that difference is below the configured threshold. | Sensor-to-sensor clock accuracy, true capture-time alignment, or drift. |
| A coarse software status for the latest available inputs. | Continuous-operation reliability or an end-to-end latency bound. |

For a defensible synchronization experiment, save camera and audio frame IDs, timestamps, timestamp origin, pairing rule, missing-pair count, sample count, and run conditions. Measure a shared physical event if estimating true event alignment. Report the distribution and failed/missing pairs, not only the fraction below a threshold.

## Related documentation

- [System architecture](system_architecture.md)
- [Vision pipeline](vision_pipeline.md)
- [Validation methodology](../validation/validation_methodology.md)
- [Benchmark interpretation](../validation/benchmark_interpretation.md)
