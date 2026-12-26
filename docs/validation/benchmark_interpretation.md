# Interpreting saved benchmarks and historical experiments

This page keeps synthetic benchmark output, historical physical records, and preliminary user reports separate. None of the values below were newly measured for the portfolio revamp.

## Saved synthetic MUSIC baseline

`benchmark/results/baseline/baseline_metadata.json` identifies a standard synthetic suite of 128 scenarios. Its summary reports:

| Metric | Saved value | Scope |
|---|---:|---|
| Scenarios | 128 | Generated benchmark trials. |
| Successful | 102 | Success according to the suite's own criterion. |
| Failure rate | 20.3125% | Must accompany aggregate success claims. |
| Mean angular error | 5.013° | Synthetic benchmark aggregate. |
| Median angular error | 0.250° | Does not represent the high-error tail. |
| P95 angular error | 28.786° | Synthetic benchmark tail. |
| Mean processing time | 10.678 ms | Benchmark-localizer timing, not app latency. |
| P95 processing time | 13.432 ms | Same benchmark-localizer timing scope. |

The low median coexists with a 20.3125% suite failure rate and a large P95 error. Do not substitute older 11/11 or 12/12 results from narrower/unclear test sets for this saved standard-suite result. State the exact suite, pass rule, algorithm variant, revision, and failures with any claim.

## Historical physical experiment artifacts

These records are distinct runs with different sample counts and methods. Their values must not be pooled into a single accuracy or reliability estimate.

| Artifact | Recorded scope/value | Evidence limitation |
|---|---|---|
| `scratch/integrated_multimodal_results.json` | 10 records per horizontal position; median azimuth LEFT 106°, CENTER 90.75°, RIGHT 65°. | Historical positioning run; not a current rerun or calibrated angular error distribution. |
| `scratch/elevation_results.json` | One summarized record per position: ABOVE +12.25°, LEVEL −6°, BELOW −17°. | Very small sample scope and inconsistent with other historical records. |
| `scratch/final_integrated_validation_results.json` | 20 LEFT and 20 CENTER records. LEFT: median azimuth 107.5°, median sync delta 28.52 ms, median projection error 77.34 px. CENTER: median azimuth 68.5°, median projection error 135.23 px; group marked failed. | Position-specific historical result. Acoustic frame IDs are reused across camera records, so the sync delta is not one-to-one event matching. |

## Separately reported historical and preliminary claims

The following values were reported in project history/user-provided context, but cannot be reconciled here to one complete raw-data protocol. They are retained as reported observations, not upgraded to verified results.

| Reported observation | Value | What is missing or limits interpretation |
|---|---:|---|
| Historical audio-visual synchronization success | Approximately 90% | Complete run definition, denominator, event-pairing rule, and relationship to the saved integrated JSON are unclear. |
| Historical synchronization error range | 1.08–76.21 ms | Timestamp origin, sample population, exclusions, and pairing method are not established by this summary. |
| Preliminary latency | Below 200 ms | Timing start/end boundaries, host, run length, and measurement method are not available. |
| Preliminary mobile-stream throughput | About 15 FPS | User-reported development observation using reduced phone-stream resolution; not a current end-to-end measurement. |

Do not combine the approximately 90% report with the saved 28.52 ms median result. They may describe different evaluations. Do not present preliminary latency or FPS as current benchmarks.

## Current verification status

A first session with the UMA-16 and ESP32-CAM took place on 19 December 2026. It produced user-reported, qualitative observations only; see the [hardware validation log](hardware_validation_log.md). The phone camera has been a temporary development source. No current end-to-end latency, synchronization reliability, projection accuracy, or FPS result was measured. The user-reported historical use of the phone stream is not an independent test in this phase.

The active runner's sync value is an absolute difference between latest local camera and audio timestamps sampled in a step. It is not the queue matcher and is not proof of physical event alignment. See [synchronization and fusion](../architecture/synchronization_and_fusion.md) and [validation methodology](validation_methodology.md).

## Reporting rules

- Identify a result as synthetic benchmark, historical experiment, user-reported observation, software validation, or current hardware validation.
- Name the artifact, run, revision, sample count, conditions, metric definition, pass rule, and failures.
- Keep per-position and per-run outcomes separate when conditions differ.
- Preserve source artifacts; do not edit old values to reconcile discrepancies.
- Review private metadata and paths before publishing a separate redacted copy; preserve the original record.
