# Hardware and acquisition setup

The current physical miniDSP UMA-16 v2 and ESP32-CAM are unavailable. The mobile phone stream is a temporary development substitute for video only; it does not replace the multichannel audio array or validate the complete hardware system.

## Components and status

| Component | Interface role | Project status | Verify before interpreting results |
|---|---|---|---|
| miniDSP UMA-16 v2 | Intended 16-channel MEMS microphone array and USB audio source for `sounddevice`/PortAudio acquisition. | Currently unavailable. | Device/driver, host API, channel count/order, sample rate, clipping/overflows, microphone geometry and mounting. |
| ESP32-CAM | Intended embedded HTTP video source. | Currently unavailable. | Stream endpoint, decoded resolution, frame age, orientation, network stability and camera pose. |
| Mobile phone with IP Webcam | Temporary HTTP video source configured as the alternate camera URL. | Used during development; current live operation was not tested in this phase. | Phone app's stream endpoint, resolution, orientation, Wi-Fi conditions and whether frames stay current. |
| Development host | Runs Python app, acoustic processing, YOLO inference and OpenCV display. | Platform-specific dependency setup is not validated by this documentation. | OS/Python/packages, CPU/GPU, model weights and output paths. |

The manufacturer's [UMA-16 v2 product page](https://www.minidsp.com/products/usb-audio-interface/uma-16-microphone-array/) links to the official product datasheet and user manual. Consult those materials for device setup. No pinout, wiring, or power details are specified here.

## Data paths and interface boundaries

```mermaid
flowchart LR
  UMA[UMA-16 intended hardware] --> USB[USB multichannel audio interface]
  USB --> SD[sounddevice / PortAudio callback]
  SD --> Audio[Timestamped audio frames]
  Audio --> MUSIC[MusicLocalizer and steering]
  MUSIC --> Telemetry[Direction, heatmap and audio status]

  ESP[ESP32-CAM intended source] --> URL[Configured HTTP URL]
  Phone[Mobile IP Webcam temporary source] --> URL
  URL --> CV[OpenCV VideoCapture reader]
  CV --> Frame[Latest decoded BGR frame]
  Frame --> YOLO[YOLO11 inference when enabled]
  YOLO --> Results[Detection metadata and extracted masks]
  Frame --> Sync[Composer arrival-timestamp difference]
  Audio --> Sync
  Results --> Render[Boxes, labels and acoustic overlays]
  Telemetry --> Render
  Sync --> Render

  classDef hardware fill:#16293d,stroke:#5b8fc1,color:#eef4fb
  classDef software fill:#222b36,stroke:#8294a8,color:#f3f6fa
  classDef output fill:#293b4d,stroke:#79a5ca,color:#fff
  class UMA,ESP,Phone hardware
  class USB,SD,Audio,MUSIC,URL,CV,Frame,YOLO,Sync software
  class Telemetry,Results,Render output
```

The audio callback and camera reader provide timestamped frames. For each acoustic result, the composer computes the difference between its audio timestamp and the closest camera frame that existed when MUSIC finished. It does not pair a known acoustic event with a corresponding video event. The UI draws boxes and labels but does not composite the extracted segmentation masks.

## Configuration

Set `ESP32_IP`, `ESP32_STREAM_URL`, and `MOBILE_CAMERA_URL` in the process environment, or copy `config/local_settings.example.py` to the ignored `config/local_settings.py` and set local values. Never copy local endpoints into public documentation, issue reports, screenshots, or shared configuration. `--stream-url` selects the initial camera URL; the `V` control toggles between the configured ESP32 and mobile URLs.

The active software requests 48 kHz, 16 audio channels, 4096 samples per analysis frame, and a 2048-sample hop. `config/settings.py` specifies a 320×240 ESP32 frame size; decoded dimensions are obtained from the stream and may differ. These are configuration values, not confirmation of a connected device or actual stream behavior.

## Calibration and operating limits

- The repository contains different geometry declarations: 42 mm in settings, a 23.5 mm helper geometry, and explicit coordinates in the active steering factory. Confirm the active coordinates against the board and channel order before interpreting angle values physically.
- The configured camera field of view (`CAMERA_FOV_BY_SOURCE`) is a projection assumption, set per source. The phone's is not configured until it is measured. Intrinsics, distortion, camera-array transform, mounting, and orientation require calibration.
- Do not treat a camera connection or YOLO detection as evidence that the audio path is working; validate each subsystem separately.
- A phone stream is a practical software-development source, not an ESP32 hardware validation.
- Current image display size is independent of decoded source resolution.

## Safe verification

App startup initializes the experiment database and records a session. For visual or hardware verification, prepare a separate checkout and isolated database first. `--probe-hardware` can contact configured devices; do not run it without intending those probes. For controlled procedures, follow the [manual testing guide](../../MANUAL_TESTING.md) and record conditions with the [validation methodology](../validation/validation_methodology.md).

## Related pages

- [System architecture](../architecture/system_architecture.md)
- [Vision pipeline](../architecture/vision_pipeline.md)
- [Public release checklist](../development/public_release_checklist.md)
