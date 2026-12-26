# Hardware validation log

Physical test sessions, newest last. Test steps are in [hardware test procedures](hardware_test_procedures.md). Evidence classes are defined in [validation methodology](validation_methodology.md).

| Status | Meaning |
|---|---|
| Observed working | The operator saw it work. No criteria or recorded data. |
| Qualitatively verified | A deliberate physical check gave the expected direction or pattern. No numbers. |
| Quantitatively verified | Measured with ground truth, sample counts and saved data. |
| Not yet tested | No physical evidence. |
| Failed | Did not work, or contradicted the expectation. |

## Current status

| Item | Status | Basis |
|---|---|---|
| ESP32-CAM live image | Observed working | Session 1 |
| UMA-16 audio input | Observed working | Session 1 |
| YOLO detection with live camera | Observed working, with noticeable lag | Session 1 |
| MUSIC heatmap reacts to a real source | Observed working | Session 1 |
| Heatmap direction roughly matches the source | Qualitatively verified, uncontrolled | Session 1 |
| Microphone indicator matches the microphone, for the positions tried | Qualitatively verified; positions not listed | Session 1 |
| All 16 microphone channels | Not yet tested | Test 1 |
| Left/right orientation of the array | Not yet tested; see [open question](#open-question-leftright-caption) | Test 1 |
| Horizontal accuracy | Not yet tested | Test 2 |
| Vertical accuracy and the −6° reference | Not yet tested | Test 3 |
| Cause of the lag | Not yet tested | Test 4 |
| Timestamp synchronization with this hardware | Not yet tested | Test 5 |
| Sound-to-display latency | Not yet tested | Needs an external reference |
| Camera and audio recovery, shutdown, long recordings | Not yet tested | [Outstanding validation](phase4_outstanding_validation.md) |

**Nothing is quantitatively verified yet.**

## Session 1 — 19 December 2026

Evidence class: **user-reported observation**. The operator described the session and transcribed values from a screenshot. No diagnostic trace, guided trial or screenshot file from this session was found in the project folder, so the observations cannot be re-analysed.

### Configuration

| Item | Value | Source |
|---|---|---|
| Microphone array | miniDSP UMA-16 v2 | Operator; hardware probe |
| Audio interface | Windows WDM-KS, 16 input channels. The configured format (16 channels, 48 kHz) was accepted. The probe's 44,100 Hz is the Windows default for the device, not the capture rate | Hardware probe output |
| Camera | ESP32-CAM AI Thinker | Operator |
| Vision model | YOLO11n-seg, running on the CPU | Application start-up output |
| Software | Commit `16f0180` plus uncommitted Phase 0–5 changes | Repository |
| Display | Production profile, Acoustics → Array/FFT (mode 7) at the time of the screenshot | Operator |
| Source signal, level, distance and position; room; array and camera mounting | **Not recorded** | — |

Configured processing, unchanged: 48 kHz, 4096-sample frames, 2048-sample hop, six bands from 500 to 3000 Hz, 42 mm pitch, X-Z array plane with +Y broadside, −6° elevation reference.

### Before the session

- The first hardware probe reported the camera offline (timeout after 1.5 s). The camera worked later in the day.
- The first application start stopped with a missing-import error in `demo/core/runner.py`, introduced in Phase 5. It was corrected and tests were added. The observations below are from after that correction.

### Observations

| | Observation | What it shows | What it does not show |
|---|---|---|---|
| A | The live ESP32-CAM image is displayed; no major failure | The camera path works with the real device | Frame rate, frame age, long-term stability, recovery |
| B | YOLO detects and segments on the live image, with noticeable lag | The vision path works with the real camera | The cause of the lag; detection accuracy. YOLO on and off were not compared |
| C | A source held close to a microphone drives the matching indicator to red | Each channel tried carries the microphone with that number | Positions that were not tried; which side is left |
| D | The heatmap follows the source and looks reasonably aligned | The complete chain gives a plausible direction with real sound | Angular error, repeatability, accuracy away from the positions tried |

### Screen values

The Array/FFT screen mixes measured values with fixed text. This was checked in the source code:

| Shown | Value | Evidence |
|---|---|---|
| Device name | miniDSP UMA-16 v2 (USB Audio) | **Fixed text**, shown with any device |
| Sample rate, bit depth | 48,000 Hz, 24-bit PCM | **Fixed text**. 48 kHz is the configured rate. Samples are read as 32-bit floats; the device's bit depth was not measured |
| Window and hop | 4096 (85.3 ms) / 2048 (42.7 ms) | **Fixed text**, equal to the configured values |
| SHOWN rate | 11.1/s | Live value: new snapshots drawn per second. **Not the MUSIC rate** |
| Band levels | −55.0, −62.5, −65.1, −66.5, −67.9, −68.7 dB for 500 to 3000 Hz | Live values at one moment, averaged over 16 channels. Relative scale, not calibrated and not sound pressure level |

The indicator of a microphone turns red at about −27.5 dBFS RMS and its bar is full at −10 dBFS. Red therefore means "loud on this channel". Neighbouring microphones are only 42 mm away and can turn red as well, so the comparison between channels matters, not the color.

### Open question: left/right caption

Reading the code for this log revealed a contradiction that Session 1 does not resolve:

- The panel draws MIC 8, 6, 4 and 2 in the left column, captioned "Camera Left (MIC 4)".
- `acoustic/steering.py` places the same microphones at +X. The projection draws +X (azimuth below 90°) on the **right** of the camera image.
- `acoustic/geometry.py` describes this layout as seen when **looking at the front** of the array. From there, the array's own left is on the viewer's right.

In a synthetic check with the project's own MUSIC code, a source on the MIC 13 side gave 106° (image left) and a source on the MIC 4 side gave 74° (image right). The localization geometry and the overlay agree with each other, so the likely error is only the **caption**: from the camera's viewpoint, left should be the MIC 13 side. This is an inference from code and simulation, not a physical result. Nothing was changed. Test 1 records the physical side.

### Lag: possible causes

Not diagnosed. Candidates are CPU contention, camera or network buffering, inference time and GUI rendering. One known design effect must be separated from a fault: with YOLO on, modes 1 and 3 show the **last analysed frame**, so that boxes match the image. The picture can then change no faster than YOLO runs, even if the camera, MUSIC and GUI keep up. Test 4 measures these separately.

### Limitations

- One session, one operator, no recorded data, no ground truth and no repetitions.
- The microphone positions tried and the source positions used are not listed.
- Session 1 does not justify any change to geometry, channel mapping, MUSIC settings or the −6° reference.

## Remaining experiments

| Order | Test | Why in this order |
|---|---|---|
| 1 | Complete microphone mapping and orientation | Angles have no physical meaning until channels and sides are confirmed |
| 2 | Horizontal localization | Needs Test 1 |
| 3 | Vertical localization | Needs Test 1; examines the −6° reference |
| 4 | YOLO on/off comparison | Independent of Tests 1 to 3 |
| 5 | Audio-video timestamps | Best after Test 4 explains the lag |

## Template for new sessions

Copy this block and keep earlier sessions unchanged.

```text
## Session N — date
Evidence class:
Operator:
Software (commit, uncommitted changes):
Camera / resolution / orientation:
Array mounting, height, position relative to the camera:
Room, background noise:
Source signal, level setting, distance:
Tests performed:
Trace files / run IDs:
Results (with sample counts and exclusions):
Deviations and failures:
Status changes in the table above:
```
