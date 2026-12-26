# Hardware test procedures

Prepared tests for the UMA-16 and ESP32-CAM. **None has been performed yet.** Enter results in the [hardware validation log](hardware_validation_log.md).

No accuracy limits are defined here. Report the measured values; the project owner decides what is acceptable, preferably before the test.

## Common preparation

1. Close the application and back up `data/`. Every start writes to the experiment database, and each guided trial adds a row and a run folder.
2. Fix the array and camera so that they cannot move. Photograph the setup and measure the offset between the camera lens and the array centre.
3. Record room, background noise, source device, signal, volume setting and distance.
4. Keep settings, camera address and source volume unchanged within a test.
5. Let the application run for two minutes before measuring.

**Diagnostic trace:** press `D` to start and `D` again to stop. The file is in `scratch/diagnostics/`. Record one trace per run and note its name. Rows are grouped by the field `event`.

**Directions:** left and right are always from the camera's viewpoint, looking outwards with it.

## Test 1 — Microphone mapping and orientation

**Question:** does channel *n* carry the microphone labelled *n*, for all 16, and which microphones are on the camera's left?

Expected layout, seen when looking at the **front** of the array:

| | Column 1 | Column 2 | Column 3 | Column 4 |
|---|---|---|---|---|
| Top | MIC 8 | MIC 7 | MIC 10 | MIC 9 |
| Row 2 | MIC 6 | MIC 5 | MIC 12 | MIC 11 |
| Row 3 | MIC 4 | MIC 3 | MIC 14 | MIC 13 |
| Bottom | MIC 2 | MIC 1 | MIC 16 | MIC 15 |
| Model X | +63 mm | +21 mm | −21 mm | −63 mm |

MIC *n* is expected on channel *n*, which is entry *n* − 1 of a zero-based list.

Identify microphones from the labels on the board or the manufacturer's drawing, **not** from the application screen; otherwise the test is circular.

1. Open mode 7 (`7`) and start a trace (`D`).
2. Leave the room quiet for 10 seconds as a reference.
3. Use a small, steady source such as an earphone playing noise. Hold it a few millimetres in front of one microphone for 5 seconds, then remove it for 3 seconds. Do not touch the microphone openings or blow on them.
4. Keep the level low enough that no bar is completely full (full means −10 dBFS or more).
5. Test all 16 microphones in random order, then repeat twice in a different order. Write down the order.
6. Stop the trace.
7. Orientation: stand behind the array, looking where the camera looks. Note whether the MIC 4 side or the MIC 13 side is on **your** left, and which edge is up. Photograph it from the front.
8. Orientation check: in mode 1, place a source clearly to the camera's left, then to its right. Note the side of the image where the source appears, the side where the marker appears, and the azimuth. Expected: left is above 90°, right is below 90°.

| MIC | Loudest channel, run 1 / 2 / 3 | Margin to the next channel (dB) | Same as expected? |
|---|---|---|---|
| 1 … 16 | | | |

Data: `audio_channel_rms` (16 values) in `runner_iteration` rows. Margin = 20·log10(largest / second largest).

**Confirmed** if the expected channel is the loudest in all three runs for all 16 microphones. Neighbours may also be loud. Any other result is a finding to record, not a reason to edit the mapping directly.

## Test 2 — Horizontal localization

**Requires** Test 1.

1. Place the source at the height of the array centre and measure its forward distance *d* and sideways offset *s* from the **array centre**.
2. Ground truth: azimuth = 90° + atan(*s* / *d*), with *s* positive towards the camera's left.

| Position | Offset at *d* = 1.0 m | Offset at *d* = 2.0 m | Ground truth |
|---|---|---|---|
| LEFT | +0.268 m | +0.536 m | 105° |
| CENTRE | 0 | 0 | 90° |
| RIGHT | −0.268 m | −0.536 m | 75° |

3. Stay inside the search grid, 65° to 115°. A source outside it cannot be located correctly.
4. Play the same broadband noise (500 to 3000 Hz) for every position.
5. Open mode 4, select the position and start a trace. Start the source, wait 3 seconds, then start the 20-frame test. Wait for `Saved to database`, then stop the trace.
6. Do at least five trials per position. Put the source back with the tape measure each time and vary the order.

Record per trial: run ID, trace name, ground truth, median azimuth, median elevation, standard deviations, number of valid and noise-gated results, saved state.

- Medians and deviations are in `data/runs/<run ID>/summary.json`; every accepted result is in `raw_frames`.
- A trial always contains 20 valid results, so it does **not** show how many were gated. From the trace, count `runner_iteration` rows with a `localization_sequence_id`: gated are those with `noise_gate_active` true, valid those with `peak_direction_available` true.
- Angular error = median azimuth − ground truth. Report it per trial and per position, with its sign.

**Interpretation limits**

- `PASS` in the application only means above 95°, 85° to 95°, or below 85°. It is not an accuracy result.
- Twenty results span about one second. They overlap by half and are smoothed, so they are **not 20 independent measurements**. Repeatability comes from separate trials.
- The database does not store the measured angle. Keep the ground-truth table with the log.

## Test 3 — Vertical localization

**Requires** Test 1. Same method as Test 2, in mode 5, with the source straight ahead (azimuth 90°).

Ground truth: elevation = atan(*h* / *d*), where *h* is the height above the **array centre**.

| Position | Height at *d* = 1.0 m | Height at *d* = 2.0 m | Ground truth |
|---|---|---|---|
| ABOVE | +0.176 m | +0.353 m | +10° |
| LEVEL | 0 | 0 | 0° |
| BELOW | −0.176 m | −0.353 m | −10° |

The search grid covers −18.75° to +18.75°. If the −6° offset is present, BELOW reads about −16°, close to the edge, so do not place it lower.

**The −6° reference.** The software draws elevation −6° at the vertical centre of the image. It is an empirical value whose cause is unknown. To learn more without changing it:

1. Measure the tilt of the array and of the camera with a spirit level or phone inclinometer.
2. Do LEVEL at 1 m and at 2 m.
3. Also place a source at the **vertical centre of the camera image** at both distances and note its height and the elevation reading.
4. Compare:

| Pattern | Suggests |
|---|---|
| Same offset at both distances, equal to the measured tilt | Tilted array or camera |
| Offset roughly halves from 1 m to 2 m | Height difference between camera and array |
| Offset changes when the array is moved away from a table or wall | Reflection |
| About 0° at true level | −6° describes the old mounting, not this one |

Record the same values as in Test 2. The application marks a trial `FLAGGED` when the median lies at the lower grid edge (−18.75° ± 0.25°); keep those trials and report them. Other labels use broad limits (ABOVE: over 0°, LEVEL: −12° to 0°, BELOW: under −12°) and are not accuracy results. A correct BELOW reading of −10° would be labelled `OBSERVED`.

## Test 4 — YOLO on and off

**Question:** what does YOLO slow down?

1. Use mode 1, Production profile, the same scene and a steady sound throughout. Do not open mode 7 or the Diagnostic profile, which add work.
2. Close other programs. Note the CPU model and power mode, and keep the computer plugged in.
3. Record four traces of 5 minutes each, in this order: YOLO **on, off, off, on**. Switch with `Y` and wait 30 seconds before each trace.
4. Note the CPU load in Task Manager once during each trace.

| Measure | How to obtain it |
|---|---|
| MUSIC result rate | Distinct `localization_sequence_id` in `runner_iteration` ÷ trace duration; also report without noise-gated ones |
| MUSIC time | `music_processing_duration_ms`: median, 95th percentile, maximum |
| Skipped audio windows | Last minus first `audio_total_skipped_windows` |
| Audio overflows | Last minus first `audio_portaudio_overflow_count` |
| YOLO inference time | `yolo_inference_duration_ms` in `vision_inference` rows |
| YOLO rate | `vision_inference` rows ÷ duration |
| Age of the newest camera frame | `camera_frame_age_ms` in `composition` rows |
| Age of the **displayed** frame, YOLO on | Where `view_mode` is `analysed`: `timestamp_monotonic` minus the `camera_timestamp` of the `vision_inference` row with the same source, generation and frame ID (`view_camera_frame_id`) |
| VIEW rate | `presented_camera_frame_rate_hz` in `gui_render` rows |
| SHOWN rate | `presented_snapshot_rate_hz` in `gui_render` rows (the header shows VIEW in mode 1) |
| GUI drawing time | `render_duration_ms` in `gui_render` rows |

The counters restart if the audio stream is restarted; note any restart and evaluate each part separately. Use rows, not the trace's file size or the on-screen rate.

| Pattern | Suggests |
|---|---|
| VIEW rate close to the YOLO rate, MUSIC rate unchanged | Expected design: boxes are shown only on the analysed frame |
| MUSIC rate drops or skipped windows grow with YOLO on | Competition for the CPU |
| Lag also with YOLO off, with low frame age | Delay before the software receives the frame (camera, Wi-Fi, buffering). Software timestamps cannot see it |
| High frame age with YOLO off | Irregular delivery by the camera or reader |
| High GUI drawing time | Rendering |

## Test 5 — Audio-video timestamps

**Question:** how far apart are the audio and camera timestamps in normal use?

1. Normal use: ESP32-CAM, YOLO on, mode 1, steady sound.
2. Record one 10-minute trace. Optionally repeat with YOLO off.
3. From `composition` rows, keep one row per `localization_sequence_id`; a result can appear in several.

Report for `sync_delta_ms`: number of results, number unavailable, median, 95th percentile, maximum, and the share within 100 ms (the configured tolerance). Report `camera_frame_age_ms` in the same way, and `view_pair_delta_ms` for the image and sound drawn together. Compare the first and last minute for drift.

**What this is not.** The camera timestamp is taken when the computer has decoded the frame, not when the sensor saw the scene. Delay inside the ESP32-CAM, on Wi-Fi and in buffers is invisible here. A small `sync_delta_ms` proves neither true synchronization nor **sound-to-display latency**.

Measuring that latency needs an external reference, for example a high-speed phone video showing both a clap (or an LED with a buzzer) and the application window. Count the frames between the event and the reaction on screen. This is a separate test.

## After each test

1. Add a session to the [log](hardware_validation_log.md) with trace names and run IDs.
2. Report failures, excluded data and repeated attempts.
3. Change a status only as far as the data supports.
4. Keep traces and run folders unchanged. Back them up: new ones are not tracked by Git.
5. Check images and console output for private addresses before sharing them.
