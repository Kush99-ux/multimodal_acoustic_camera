# Vision pipeline

The active desktop demo accepts either configured camera source and sends decoded frames through a single camera and YOLO path. The ESP32-CAM is the intended embedded source. A mobile phone IP Webcam has been used as a temporary development source; neither physical camera is available for current verification.

## Active frame path

```mermaid
flowchart LR
  ESP[ESP32-CAM<br/>intended source] --> Select[Configured source selector]
  Phone[Mobile IP Webcam<br/>temporary development source] --> Select
  Select --> Reader[CameraAcquisition<br/>OpenCV VideoCapture reader]
  Reader --> Latest[Single latest-frame slot<br/>BGR frame and local monotonic timestamp]
  Latest --> Runner[DemoPipelineRunner.step]
  Runner --> Enabled{YOLO enabled<br/>and camera connected?}
  Enabled -->|Yes| Model[Existing YOLOSegmenter<br/>Ultralytics preprocessing and YOLO11 inference]
  Enabled -->|No| Display[Runner output]
  Model --> Results[Classes, confidence, boxes,<br/>centroids and extracted masks]
  Results --> Draw[Active rendering: boxes,<br/>labels and other overlays]
  Draw --> Display
  Display --> Modes[Mode 1 fused frame<br/>Mode 3 camera view]

  classDef source fill:#16293d,stroke:#5b8fc1,color:#eef4fb
  classDef stage fill:#222b36,stroke:#8294a8,color:#f3f6fa
  classDef output fill:#293b4d,stroke:#79a5ca,color:#fff
  class ESP,Phone source
  class Select,Reader,Latest,Runner,Enabled,Model,Draw stage
  class Results,Display,Modes output
```

`CameraAcquisition` reads the selected URL on a background thread. Each decoded frame replaces the latest-frame slot; intermediate frames are not queued for later inference. `V` stops the current camera, then opens the other configured source and waits for its first decoded frame. The previous source is **not** kept: if the new one fails, no camera is shown, the app retries the new source automatically (`CAMERA_RETRY_MAX_ATTEMPTS`, increasing delay), and `T` retries at once or `V` switches back. The camera supervisor thread (`vision/camera_supervisor.py`) is the only code that starts, stops or switches cameras. `--stream-url` selects the initial stream; the `V` toggle still uses the configured source constants.

## YOLO inference and display

The vision worker passes the newest BGR camera frame to the existing `YOLOSegmenter.detect()` when YOLO is enabled and the camera is connected. The wrapper returns per-object class, confidence, bounding box, centroid, and available mask data. This is the only YOLO inference path used by the desktop app.

The composer draws boxes and labels into the Mode 1 overlaid frame, only on the frame they were computed from. The wrapper extracts masks but does not composite mask pixels into the active display. Mode 3 displays the camera image and selected detection details; it likewise does not show filled instance masks. This distinction follows the implementation, not a limitation of the model's output format. See the [Ultralytics segmentation documentation](https://docs.ultralytics.com/tasks/segment/) for the upstream task interface.

## Image dimensions and reliability

The configured ESP32 frame dimensions are 320×240. Actual decoded dimensions come from the stream and can differ, especially for the temporary phone source. The OpenCV window canvas is 1600×900; panel viewports scale the source for display, and this canvas size does not alter the camera's captured resolution. Mode 1 ground-truth clicks are mapped through the displayed image rectangle to source-frame coordinates.

The camera reader marks stale frames disconnected after its configured timeout. The acquisition class itself does not reconnect; the camera supervisor retries a lost or unreachable source a limited number of times. This is covered by tests with simulated cameras. Real stalls, orientation, and shutdown during a blocked OpenCV read still require hardware verification.

## Configuration and related pages

Configure `ESP32_STREAM_URL` and `MOBILE_CAMERA_URL` in the process environment or ignored `config/local_settings.py`. The tracked template is `config/local_settings.example.py`; do not put local addresses in public docs.

- [System architecture](system_architecture.md)
- [Synchronization and fusion](synchronization_and_fusion.md)
- [Hardware setup](../hardware/hardware_setup.md)
- [Manual testing](../../MANUAL_TESTING.md)
