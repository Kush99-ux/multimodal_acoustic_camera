# Validation methodology

This protocol is intended for future reproducible runs. It does not claim that the procedures have been completed or that the system is currently validated end to end.

## Evidence classes

Assign each result one primary class and cite its run artifact:

| Class | Use when | Does not imply |
|---|---|---|
| Hardware-validated | Identified physical devices produced measurements under a documented, repeatable procedure. | Generalization to other rooms, hardware, positions, or software versions. |
| Software-validated | A deterministic software contract or unit test passed without physical acquisition. | Sensor, room, network, or real-time behavior. |
| Synthetic benchmark | Generated signals/scenarios were evaluated in software. | Physical acoustic or end-to-end application performance. |
| Historical experimental evidence | A saved result from a prior experiment is retained with limited or known context. | Current rerun, calibration, or broad reliability. |
| User-reported observation | An operator reported behavior that has not been independently reproduced in a recorded run. | Independently verified result. |
| Unverified | Evidence, sample scope, or method is missing, conflicting, or insufficient. | A measured result. |

## Evaluation workflow

```mermaid
flowchart LR
  Plan[Define question and pass criteria] --> Setup[Record hardware, software and geometry]
  Setup --> Cal[Check channel health and reference positions]
  Cal --> Capture[Capture raw audio, video and timestamps]
  Capture --> Process[Run named software revision and parameters]
  Process --> Metrics[Compute predeclared metrics]
  Metrics --> Review[Inspect failures, exclusions and uncertainty]
  Review --> Archive[Preserve raw data and derived artifacts]
  Archive --> Class[Assign evidence class and publish scope]

  classDef plan fill:#16293d,stroke:#5b8fc1,color:#eef4fb
  classDef method fill:#222b36,stroke:#8294a8,color:#f3f6fa
  classDef result fill:#293b4d,stroke:#79a5ca,color:#fff
  class Plan,Setup,Cal method
  class Capture,Process,Metrics method
  class Review,Archive,Class result
```

## Experimental objectives and conditions

Choose one primary question per run, for example:

- Does a software MUSIC result follow known synthetic source directions under a defined noise model?
- Does the active estimator preserve directional ordering at measured physical positions?
- What is the active app's local timestamp-difference distribution under a defined source and capture setup?
- What is projection error per annotated position using a fixed camera and calibration procedure?
- What are separate camera decode, YOLO, MUSIC, GUI, and end-to-end rates on a named host?

For physical trials, record source type and position, distance/height, room and reflection treatment, camera stream and resolution, orientation, array mounting, microphone geometry, channel order, device/driver, software revision, model weights, warmup, run duration, sample/frame counts, exclusions, and failures. Availability of a device does not itself validate its configuration.

## Required run record

Each run should preserve:

- Unique run/experiment ID, date/time and timezone, operator, Git revision, and local changes.
- OS, Python, package versions, model-weight identity/checksum, and configuration snapshot with private values redacted from public copies.
- Device models or privacy-safe IDs, firmware/driver, camera source type, audio device, channel map, physical geometry, and calibration version.
- Procedure, environmental conditions, source positions, warmup, recording interval, sample counts, and predeclared success/failure rules.
- Raw frame/audio IDs and timestamps where applicable, metric definitions, units, aggregation method, uncertainty, exclusions, and limitations.
- Evidence class, artifact paths, and a link between derived output and preserved original input.

Never rewrite a historical result to match another run. If results disagree, retain both records and describe the conditions and discrepancy.

## Metrics and reporting definitions

| Metric | Report with | Interpretation limit |
|---|---|---|
| Angular error | Ground-truth direction, angular-distance formula, grid resolution, invalid estimate count, sample distribution (median/mean/P95/max). | Synthetic grid error is not physical localization accuracy. |
| Sync delta | Timestamp origin, frame IDs, whether pairs are matched physical events or same-step latest frames, threshold, missing pairs, sample count, median/P95/max. | The active app reports the absolute local timestamp difference between an acoustic result and the closest camera frame available when MUSIC finished, not event matching. Trials recorded before `execution_model: independent_cadence_v1` used a same-step difference. |
| Projection error | Image dimensions, intrinsics/FOV, transform, annotation method, coordinate convention, per-position sample distribution. | A pixel error from one setup does not establish general calibration. |
| Throughput and latency | Camera decode FPS, inference FPS, MUSIC time, worker cycle, GUI redraw, end-to-end event latency separately; include host, device, resolution, model, warmup and interval. | Do not convert one subsystem timing into end-to-end FPS or latency. |
| Detection/segmentation | Model/weights, classes, confidence rule, dataset and annotation procedure; report box and mask metrics separately. | Extracted mask data are not evidence that the active UI renders masks. |

## Safe execution boundary

Application construction initializes the configured experiment database and starts a session. `--simulate` and `--headless-frames` do not bypass that path. For app-level validation, use a separate checkout and isolated database. Inspect test side effects before running them; keep hardware tests explicit and separate from software-only CI.

## Related documentation

- [Benchmark interpretation](benchmark_interpretation.md)
- [System architecture](../architecture/system_architecture.md)
- [Synchronization and fusion](../architecture/synchronization_and_fusion.md)
- [Hardware setup](../hardware/hardware_setup.md)
