# Acoustic processing pipeline

This page follows the active demo path from buffered audio to acoustic direction and heatmap output. The hardware described is the intended UMA-16; it is currently unavailable for verification.

## Active data path

```mermaid
flowchart LR
  Input[16-channel USB audio input<br/>UMA-16 intended] --> Callback[sounddevice / PortAudio callback]
  Callback --> Ring[Multichannel sample buffer]
  Ring --> Frames[4096-sample frames<br/>2048-sample hop]
  Frames --> Gate[Level check and noise gate]
  Gate --> Window[Hann window and real FFT]
  Window --> Bands[Configured 500–3000 Hz bands]
  Bands --> CSM[Per-band cross-spectral matrices]
  CSM --> Smooth[Exponential CSM smoothing]
  Smooth --> Eigen[Eigendecomposition and noise subspace]
  Steering[Cached Acoular steering matrices] --> MUSIC[MUSIC pseudo-spectrum]
  Eigen --> MUSIC
  MUSIC --> Estimate[Peak, direction, heatmap, validity]
  Estimate --> Runner[Active demo runner telemetry and image overlay]

  classDef input fill:#16293d,stroke:#5b8fc1,color:#eef4fb
  classDef stage fill:#222b36,stroke:#8294a8,color:#f3f6fa
  classDef result fill:#293b4d,stroke:#79a5ca,color:#fff
  class Input input
  class Callback,Ring,Frames,Gate,Window,Bands,CSM,Smooth,Eigen,Steering,MUSIC stage
  class Estimate,Runner result
```

`AudioAcquisition` gathers callback blocks into a fixed-capacity sample ring and returns timestamped `AudioFrame` windows. The active runner requests an audio frame with a finite wait and passes it to `MusicLocalizer.localize_audio_frame()`. A missing audio window, a noise-gated result, and a processing exception are published as distinct statuses; a previous heatmap is not presented as the current result.

## Live freshness and diagnostics

The active ring capacity defaults to `frame_size + 8 * hop_size` samples (20,480 samples with the current settings). The consumer selects the newest complete analysis window on the configured hop grid. Window overlap remains 50% for the current frame and hop sizes. If the consumer falls behind, intervening windows are superseded and counted rather than queued for later processing. The buffer lock protects the callback's bounded writes and the consumer's frame copy; callback work is limited to counter updates and at most two ring-slice copies. The ring is bounded, but the lock can briefly contend with a consumer copying one frame.

On a PortAudio input-overflow indication, the current sample segment is ended. Windows are withheld until a full frame of subsequent observed samples is available, avoiding a window that crosses an unknown input gap. The overflow counter records reported events; it cannot recover the exact number of hardware samples lost. Ring overwrite and superseded-window counts are separate from PortAudio's overflow count.

`AudioFrame.timestamp` is the host's monotonic callback-arrival time associated with the newest buffered block. It is not a hardware sample clock or an exact timestamp for every sample in the window. `sample_start_index` and `sample_end_index` identify positions in the host-observed sample sequence. The runner measures callback-arrival age at MUSIC start, MUSIC duration, camera retrieval, YOLO duration, and total step duration.

Each localization publication carries the audio frame ID and a localization sequence ID, the returned heatmap, direction, validity, normalized peak response, processing timestamps, and lightweight diagnostic metrics. The peak-to-second-peak separation and per-band peak indices are diagnostic values; the existing normalized peak response is not calibrated confidence. Per-band and global normalization, the noise gate, MUSIC equations, steering matrices, and CSM EMA are unchanged. A camera source switch does not reset the localizer or its CSM history.

These diagnostics identify timing, buffer drops, threshold resets, peak movement, and frequency-band agreement. They do not establish localization accuracy or explain a particular observed flicker without UMA-16 hardware measurements.

## MUSIC implementation

For each accepted frame, the localizer applies a Hann window and real FFT across channels. It forms frequency-band cross-spectral matrices from the FFT bins, smooths each band's matrix over time, and performs an eigendecomposition. The current noise subspace excludes only the largest eigenvector. Steering projections generate a pseudo-spectrum over the configured search directions; the baseline path combines normalized sub-band spectra. An energy-weighted variant also exists in code, but it is not the configured baseline mode.

The steering factory constructs an angular grid, uses Acoular's `ImportGrid` and `SteeringVector` to calculate transfer matrices, transposes and caches those matrices by frequency, and supplies them to the MUSIC calculation. Acoular is therefore part of the active steering path; it does not make the project's physical geometry calibrated.

The noise-subspace construction corresponds to a single dominant-source assumption. The presence of a `n_sources` setting should not be interpreted as active multi-source MUSIC support in this calculation.

## Configured analysis values

| Setting | Configured value | Interpretation |
|---|---:|---|
| Sample rate | 48 kHz | Requested audio stream rate; not current device verification. |
| Channels | 16 | Intended UMA-16 channel count. |
| Frame / hop | 4096 / 2048 samples | 50% overlap; approximately 85.3 ms / 42.7 ms at 48 kHz. |
| Frequency centers | 500, 1000, 1500, 2000, 2500, 3000 Hz | Analysis centers in the configured range. |
| CSM smoothing | 0.30 | Software EMA setting. |
| Noise threshold | 15 dB (software level measure) | Gate setting; not a calibrated SPL threshold. |

## Geometry and measurement limits

The repository contains multiple geometry descriptions: `config/settings.py` declares 42 mm spacing, `acoustic/geometry.py` has a 23.5 mm helper spacing, and `acoustic/steering.py` builds explicit coordinates used by the active steering factory. The coordinate ordering is based on historical project material; channel-to-microphone order has not been physically verified. Confirm all coordinates and mappings against the actual board before interpreting angles as calibrated.

The active `calculate_db_level()` value is a software signal level, not calibrated sound pressure. Room reflections, source distance, mounting, channel health, and noise-gate behavior affect results. Synthetic scenarios validate only the configured software model.

## Related documentation

- [System architecture](system_architecture.md)
- [Hardware setup and geometry](../hardware/hardware_setup.md)
- [Validation methodology](../validation/validation_methodology.md)
- [Acoular documentation](https://acoular.org/acoular/)
